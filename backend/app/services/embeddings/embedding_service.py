from app.core.config import settings
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings.local_embedding_service import LocalEmbeddingService
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import (
    _validate_positive_batch_size,
    persist_chunks_in_batches,
)
from app.services.search.bm25_service import BM25IndexService
from app.services.vectorstore.chroma_service import ChromaService


class EmbeddingService:
    def __init__(
        self,
        *,
        embedding_batch_size: int | None = None,
        vector_upsert_batch_size: int | None = None,
        chunk_service: ChunkService | None = None,
        embedding_model: LocalEmbeddingService | None = None,
        chroma: ChromaService | None = None,
        profile_service: RepositoryProfileService | None = None,
        bm25_service: BM25IndexService | None = None,
    ):
        resolved_emb_batch = (
            settings.EMBEDDING_BATCH_SIZE
            if embedding_batch_size is None
            else embedding_batch_size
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
        self.embedding_model = embedding_model or LocalEmbeddingService(
            batch_size=self.embedding_batch_size
        )
        self.chroma = chroma or ChromaService(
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

    def create_embeddings(
        self,
        repository_path: str,
        repository_id: str | None = None,
    ):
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

        chunks = result["chunks"]
        repository_name = result["repository_name"]
        resolved_repo_id = result.get("repository_id") or repository_id or repository_name

        emb_batch = _validate_positive_batch_size(
            getattr(self, "embedding_batch_size", settings.EMBEDDING_BATCH_SIZE),
            "embedding_batch_size",
        )
        upsert_batch = _validate_positive_batch_size(
            getattr(self, "vector_upsert_batch_size", settings.VECTOR_UPSERT_BATCH_SIZE),
            "vector_upsert_batch_size",
        )

        stored, _, _ = persist_chunks_in_batches(
            chunks=chunks,
            repository_name=repository_name,
            repository_id=resolved_repo_id,
            embedding_model=self.embedding_model,
            chroma_service=self.chroma,
            embedding_batch_size=emb_batch,
            vector_upsert_batch_size=upsert_batch,
        )

        self._get_bm25_service().build_index(
            repository_id=resolved_repo_id,
            repository_name=repository_name,
            chunks=chunks,
        )

        self._get_profile_service().generate_and_save_profile(
            repository_path,
            repository_id=resolved_repo_id,
            discovery=discovery,
            chunks=chunks,
        )

        return {
            "repository_name": repository_name,
            "chunks_processed": len(chunks),
            "embeddings_created": stored,
            "total_vectors_in_chromadb": self.chroma.count_embeddings(),
        }
