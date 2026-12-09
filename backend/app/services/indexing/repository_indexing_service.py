import logging
from typing import Any
from unittest.mock import NonCallableMock

from app.core.config import settings
from app.schemas.repo_profile import RepositoryProfile
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings.local_embedding_service import LocalEmbeddingService
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.search.bm25_service import BM25IndexService
from app.services.vectorstore.chroma_service import ChromaService

logger = logging.getLogger(__name__)


class IndexingBatchError(RuntimeError):
    """Raised when an embedding or vector persistence batch fails mid-index."""

    def __init__(
        self,
        message: str,
        *,
        repository_id: str,
        failed_batch_index: int,
        batches_completed: int,
        stored_before_failure: int,
        total_chunks: int,
    ) -> None:
        super().__init__(message)
        self.repository_id = repository_id
        self.failed_batch_index = failed_batch_index
        self.batches_completed = batches_completed
        self.stored_before_failure = stored_before_failure
        self.total_chunks = total_chunks


def _has_callable_attr(obj: object, name: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, NonCallableMock):
        mock_methods = object.__getattribute__(obj, "_mock_methods") or ()
        children = object.__getattribute__(obj, "_mock_children")
        return name in vars(obj) or name in children or name in mock_methods
    return callable(getattr(obj, name, None))


def _validate_positive_batch_size(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1), got {value!r}.")
    return value


def _generate_batch_vectors(
    embedding_model: Any,
    texts: list[str],
    embedding_batch_size: int,
) -> list[list[float]]:
    if _has_callable_attr(embedding_model, "generate_embeddings"):
        vectors = embedding_model.generate_embeddings(
            texts,
            batch_size=embedding_batch_size,
        )
    else:
        vectors = [embedding_model.generate_embedding(text) for text in texts]

    if len(vectors) != len(texts):
        raise ValueError(
            f"Embedding batch count mismatch: expected {len(texts)}, got {len(vectors)}."
        )
    return vectors


def _get_existing_vector_ids(chroma_service: Any, repository_id: str) -> set[str]:
    if _has_callable_attr(chroma_service, "get_vector_ids"):
        return set(chroma_service.get_vector_ids(repository_id=repository_id))

    collection = getattr(chroma_service, "collection", None)
    if collection is not None and not isinstance(collection, NonCallableMock):
        if callable(getattr(collection, "get", None)):
            existing = collection.get(where={"repository_id": repository_id}, include=[])
            return set(existing.get("ids") or [])
    return set()


def _upsert_vector_batch(
    chroma_service: Any,
    ids: list[str],
    embeddings: list[list[float]],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    upsert_batch_size: int,
) -> int:
    if _has_callable_attr(chroma_service, "upsert_embeddings"):
        return chroma_service.upsert_embeddings(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            batch_size=upsert_batch_size,
        )

    collection = getattr(chroma_service, "collection", None)
    if collection is not None and not isinstance(collection, NonCallableMock):
        if callable(getattr(collection, "upsert", None)):
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            return len(ids)

    for chunk_id, embedding, doc, meta in zip(ids, embeddings, documents, metadatas):
        chroma_service.add_embedding(
            chunk_id=chunk_id,
            embedding=embedding,
            document=doc,
            metadata=meta,
        )
    return len(ids)


def _delete_stale_ids(
    chroma_service: Any,
    stale_ids: list[str],
    upsert_batch_size: int,
) -> int:
    if not stale_ids:
        return 0

    if _has_callable_attr(chroma_service, "delete_by_ids"):
        return chroma_service.delete_by_ids(stale_ids, batch_size=upsert_batch_size)

    collection = getattr(chroma_service, "collection", None)
    if collection is not None and not isinstance(collection, NonCallableMock):
        if callable(getattr(collection, "delete", None)):
            deleted = 0
            for start in range(0, len(stale_ids), upsert_batch_size):
                batch = stale_ids[start : start + upsert_batch_size]
                collection.delete(ids=batch)
                deleted += len(batch)
            return deleted
    return 0


def format_chunk_for_embedding(chunk: dict[str, Any], metadata: dict[str, Any]) -> str:
    """
    Build a transient metadata-enriched text for dense embedding generation
    without altering the raw `document` stored in ChromaDB (preserving exact
    line numbers and citation verification).
    """
    content = str(chunk.get("content") or "")
    parts: list[str] = []
    file_path = str(metadata.get("file_path") or "").strip()
    if file_path:
        parts.append(f"File: {file_path}")
    language = str(metadata.get("language") or "").strip()
    if language:
        parts.append(f"Language: {language}")
    chunk_type = str(metadata.get("chunk_type") or "").strip()
    if chunk_type:
        parts.append(f"Type: {chunk_type}")
    symbol_name = str(metadata.get("symbol_name") or "").strip()
    if symbol_name:
        parts.append(f"Symbol: {symbol_name}")
    if not parts:
        return content
    return f"{' | '.join(parts)}\n{content}"


def persist_chunks_in_batches(
    *,
    chunks: list[dict],
    repository_name: str,
    repository_id: str,
    embedding_model: Any,
    chroma_service: Any,
    embedding_batch_size: int,
    vector_upsert_batch_size: int,
) -> tuple[int, int, int]:
    """
    Generate embeddings and upsert vectors in bounded batches.

    Returns (stored_count, batches_completed, stale_deleted_count).
    On partial failure, already-upserted batches remain intact, stale vectors are
    not prematurely removed, and IndexingBatchError is raised so the caller does not
    treat the repository as successfully indexed.
    """
    existing_ids = _get_existing_vector_ids(chroma_service, repository_id)
    current_ids: set[str] = set()
    stored = 0
    batches_completed = 0
    total_chunks = len(chunks)

    for start in range(0, total_chunks, vector_upsert_batch_size):
        batch = chunks[start : start + vector_upsert_batch_size]
        ids = [str(chunk["id"]) for chunk in batch]
        docs = [chunk["content"] for chunk in batch]
        metadatas = [ChunkService.build_chroma_metadata(chunk, repository_name) for chunk in batch]
        embedding_texts = [
            format_chunk_for_embedding(chunk, meta) for chunk, meta in zip(batch, metadatas)
        ]

        try:
            embeddings = _generate_batch_vectors(
                embedding_model,
                embedding_texts,
                embedding_batch_size,
            )
            _upsert_vector_batch(
                chroma_service,
                ids=ids,
                embeddings=embeddings,
                documents=docs,
                metadatas=metadatas,
                upsert_batch_size=vector_upsert_batch_size,
            )
        except Exception as exc:
            logger.error(
                "Indexing batch %d failed for repository '%s' "
                "(chunks %d-%d of %d, stored_before_failure=%d): %s",
                batches_completed,
                repository_id,
                start,
                start + len(batch) - 1,
                total_chunks,
                stored,
                exc,
                exc_info=True,
            )
            raise IndexingBatchError(
                f"Batch {batches_completed} failed while indexing '{repository_id}' "
                f"after persisting {stored}/{total_chunks} chunk(s): {exc}",
                repository_id=repository_id,
                failed_batch_index=batches_completed,
                batches_completed=batches_completed,
                stored_before_failure=stored,
                total_chunks=total_chunks,
            ) from exc

        stored += len(batch)
        batches_completed += 1
        current_ids.update(ids)

    stale_ids = sorted(existing_ids - current_ids)
    stale_deleted = _delete_stale_ids(
        chroma_service,
        stale_ids,
        vector_upsert_batch_size,
    )
    if stale_deleted:
        logger.info(
            "Removed %d stale vector(s) for repository '%s'.",
            stale_deleted,
            repository_id,
        )

    return stored, batches_completed, stale_deleted


class RepositoryIndexingService:
    def __init__(
        self,
        *,
        embedding_batch_size: int | None = None,
        vector_upsert_batch_size: int | None = None,
        chunk_service: ChunkService | None = None,
        embedding_service: LocalEmbeddingService | None = None,
        chroma_service: ChromaService | None = None,
        profile_service: RepositoryProfileService | None = None,
        bm25_service: BM25IndexService | None = None,
    ):
        resolved_emb_batch = (
            settings.EMBEDDING_BATCH_SIZE if embedding_batch_size is None else embedding_batch_size
        )
        resolved_upsert_batch = (
            settings.VECTOR_UPSERT_BATCH_SIZE
            if vector_upsert_batch_size is None
            else vector_upsert_batch_size
        )
        self.embedding_batch_size = _validate_positive_batch_size(
            resolved_emb_batch,
            "embedding_batch_size",
        )
        self.vector_upsert_batch_size = _validate_positive_batch_size(
            resolved_upsert_batch,
            "vector_upsert_batch_size",
        )
        self.chunk_service = chunk_service or ChunkService()
        self.embedding_service = embedding_service or LocalEmbeddingService(
            batch_size=self.embedding_batch_size
        )
        self.chroma_service = chroma_service or ChromaService(
            upsert_batch_size=self.vector_upsert_batch_size
        )
        self.profile_service = profile_service or RepositoryProfileService()
        self.bm25_service = bm25_service or BM25IndexService()

    def _get_profile_service(self) -> RepositoryProfileService:
        service = getattr(self, "profile_service", None)
        if service is None:
            service = RepositoryProfileService()
            self.profile_service = service
        return service

    def _get_bm25_service(self) -> BM25IndexService:
        service = getattr(self, "bm25_service", None)
        if service is None:
            service = BM25IndexService()
            self.bm25_service = service
        return service

    def index_repository(
        self,
        repository_path: str,
        repository_id: str | None = None,
    ) -> dict:
        discovery = None
        parser = getattr(self.chunk_service, "parser", None)
        if parser is not None:
            discovery = parser.discover_files(repository_path)

        if discovery is not None:
            result = self.chunk_service.create_chunks(
                repository_path,
                repository_id=repository_id,
                discovery=discovery,
            )
        else:
            result = self.chunk_service.create_chunks(
                repository_path,
                repository_id=repository_id,
            )

        repository_name = result["repository_name"]
        resolved_repo_id = result.get("repository_id") or repository_id or repository_name
        chunks = result["chunks"]

        emb_batch = _validate_positive_batch_size(
            getattr(self, "embedding_batch_size", settings.EMBEDDING_BATCH_SIZE),
            "embedding_batch_size",
        )
        upsert_batch = _validate_positive_batch_size(
            getattr(self, "vector_upsert_batch_size", settings.VECTOR_UPSERT_BATCH_SIZE),
            "vector_upsert_batch_size",
        )

        stored, batches_completed, stale_deleted = persist_chunks_in_batches(
            chunks=chunks,
            repository_name=repository_name,
            repository_id=resolved_repo_id,
            embedding_model=self.embedding_service,
            chroma_service=self.chroma_service,
            embedding_batch_size=emb_batch,
            vector_upsert_batch_size=upsert_batch,
        )

        bm25_path = self._get_bm25_service().build_index(
            repository_id=resolved_repo_id,
            repository_name=repository_name,
            chunks=chunks,
        )

        profile_service = self._get_profile_service()
        profile, profile_path = profile_service.generate_and_save_profile(
            repository_path,
            repository_id=resolved_repo_id,
            discovery=discovery,
            chunks=chunks,
        )
        logger.info(
            "Indexed repository '%s': chunks=%d, stored=%d, batches=%d, "
            "stale_deleted=%d, bm25=%s, profile=%s (files=%d, languages=%d, deps=%d)",
            resolved_repo_id,
            len(chunks),
            stored,
            batches_completed,
            stale_deleted,
            bm25_path,
            profile_path,
            profile.file_statistics.total_files,
            len(profile.languages),
            len(profile.dependencies),
        )

        return {
            "repository": repository_name,
            "repository_id": resolved_repo_id,
            "chunks": len(chunks),
            "stored": stored,
            "batches": batches_completed,
            "stale_deleted": stale_deleted,
            "bm25_indexed": len(chunks),
            "bm25_index_path": str(bm25_path),
            "files_indexed": result.get("files_processed", 0),
            "profile_path": str(profile_path),
        }

    def get_repository_profile(self, repository_id: str) -> RepositoryProfile | None:
        return self._get_profile_service().load_profile(repository_id)

    def delete_repository_profile(self, repository_id: str) -> bool:
        return self._get_profile_service().delete_profile(repository_id)

    def delete_repository_bm25_index(self, repository_id: str) -> bool:
        return self._get_bm25_service().delete_index(repository_id)

    def delete_repository_embeddings(
        self,
        repository_name: str,
        repository_id: str | None = None,
    ) -> bool:
        try:
            if _has_callable_attr(self.chroma_service, "delete_by_repository"):
                self.chroma_service.delete_by_repository(
                    repository_name=repository_name,
                    repository_id=repository_id,
                )
            else:
                where = (
                    {"repository_id": repository_id}
                    if repository_id is not None
                    else {"repository": repository_name}
                )
                self.chroma_service.collection.delete(where=where)
            logger.info(
                "Deleted embeddings for repository '%s'.",
                repository_id or repository_name,
            )
            return True
        except Exception as exc:
            logger.exception(
                "Failed deleting embeddings for repository '%s': %s",
                repository_id or repository_name,
                exc,
            )
            return False
