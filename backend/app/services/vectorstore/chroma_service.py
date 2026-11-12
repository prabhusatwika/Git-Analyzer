import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb

from app.core.config import settings

logger = logging.getLogger(__name__)


class ChromaService:
    def __init__(
        self,
        path: str | Path = "storage/chroma",
        collection_name: str = "repository_chunks",
        upsert_batch_size: int | None = None,
        *,
        client: Any = None,
    ):
        resolved_batch_size = (
            settings.VECTOR_UPSERT_BATCH_SIZE
            if upsert_batch_size is None
            else upsert_batch_size
        )
        if (
            isinstance(resolved_batch_size, bool)
            or not isinstance(resolved_batch_size, int)
            or resolved_batch_size < 1
        ):
            raise ValueError(
                f"upsert_batch_size must be a positive integer (>= 1), got {resolved_batch_size!r}."
            )
        self.upsert_batch_size = resolved_batch_size

        self.client = (
            client
            if client is not None
            else chromadb.PersistentClient(path=str(path))
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_embedding(
        self,
        chunk_id: str,
        embedding: list[float],
        document: str,
        metadata: dict[str, Any],
    ) -> int:
        return self.upsert_embeddings(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )

    def upsert_embeddings(
        self,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[dict[str, Any]],
        *,
        batch_size: int | None = None,
    ) -> int:
        effective_batch = (
            getattr(self, "upsert_batch_size", settings.VECTOR_UPSERT_BATCH_SIZE)
            if batch_size is None
            else batch_size
        )
        if (
            isinstance(effective_batch, bool)
            or not isinstance(effective_batch, int)
            or effective_batch < 1
        ):
            raise ValueError(
                f"batch_size must be a positive integer (>= 1), got {effective_batch!r}."
            )

        id_list = list(ids)
        emb_list = [list(e) for e in embeddings]
        doc_list = list(documents)
        meta_list = list(metadatas)

        total = len(id_list)
        if not (total == len(emb_list) == len(doc_list) == len(meta_list)):
            raise ValueError(
                "ChromaDB batch inputs must have identical lengths "
                f"(ids={len(id_list)}, embeddings={len(emb_list)}, "
                f"documents={len(doc_list)}, metadatas={len(meta_list)})."
            )

        if total == 0:
            return 0

        stored = 0
        for start in range(0, total, effective_batch):
            end = start + effective_batch
            self.collection.upsert(
                ids=id_list[start:end],
                embeddings=emb_list[start:end],
                documents=doc_list[start:end],
                metadatas=meta_list[start:end],
            )
            stored += len(id_list[start:end])

        return stored

    def get_vector_ids(
        self,
        *,
        repository_id: str | None = None,
        repository_name: str | None = None,
    ) -> list[str]:
        where: dict[str, str] | None = None
        if repository_id is not None:
            where = {"repository_id": repository_id}
        elif repository_name is not None:
            where = {"repository": repository_name}

        result = self.collection.get(where=where, include=[]) if where else self.collection.get(
            include=[]
        )
        return list(result.get("ids") or [])

    def delete_by_ids(
        self,
        ids: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> int:
        effective_batch = (
            getattr(self, "upsert_batch_size", settings.VECTOR_UPSERT_BATCH_SIZE)
            if batch_size is None
            else batch_size
        )
        if (
            isinstance(effective_batch, bool)
            or not isinstance(effective_batch, int)
            or effective_batch < 1
        ):
            raise ValueError(
                f"batch_size must be a positive integer (>= 1), got {effective_batch!r}."
            )

        id_list = list(ids)
        if not id_list:
            return 0

        deleted = 0
        for start in range(0, len(id_list), effective_batch):
            batch = id_list[start : start + effective_batch]
            self.collection.delete(ids=batch)
            deleted += len(batch)
        return deleted

    def list_indexed_files(
        self,
        *,
        repository_id: str | None = None,
        repository_name: str | None = None,
    ) -> list[str]:
        where: dict[str, str] | None = None
        if repository_id is not None:
            where = {"repository_id": repository_id}
        elif repository_name is not None:
            where = {"repository": repository_name}

        result = (
            self.collection.get(where=where, include=["metadatas"])
            if where
            else self.collection.get(include=["metadatas"])
        )
        metadatas = result.get("metadatas") or []
        paths = sorted(
            {
                str(meta["file_path"]).replace("\\", "/")
                for meta in metadatas
                if isinstance(meta, dict) and meta.get("file_path")
            }
        )
        return paths

    def get_by_file_paths(
        self,
        file_paths: Sequence[str],
        *,
        repository_id: str | None = None,
        repository_name: str | None = None,
    ) -> dict[str, Any]:
        repo_filter: dict[str, str] | None = None
        if repository_id is not None:
            repo_filter = {"repository_id": repository_id}
        elif repository_name is not None:
            repo_filter = {"repository": repository_name}

        ids_out: list[str] = []
        docs_out: list[str] = []
        metas_out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for raw_path in file_paths:
            norm_path = str(raw_path).strip().replace("\\", "/").lstrip("./")
            if not norm_path:
                continue
            where: dict[str, Any] = (
                {"$and": [repo_filter, {"file_path": norm_path}]}
                if repo_filter is not None
                else {"file_path": norm_path}
            )
            result = self.collection.get(where=where, include=["documents", "metadatas"])
            ids = result.get("ids") or []
            docs = result.get("documents") or []
            metas = result.get("metadatas") or []
            for idx, chunk_id in enumerate(ids):
                cid = str(chunk_id)
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                ids_out.append(cid)
                docs_out.append(str(docs[idx]) if idx < len(docs) else "")
                metas_out.append(dict(metas[idx]) if idx < len(metas) and metas[idx] else {})

        return {
            "ids": ids_out,
            "documents": docs_out,
            "metadatas": metas_out,
        }

    def delete_by_repository(
        self,
        repository_name: str,
        repository_id: str | None = None,
    ) -> None:
        where = (
            {"repository_id": repository_id}
            if repository_id is not None
            else {"repository": repository_name}
        )
        self.collection.delete(where=where)

    def count_embeddings(self) -> int:
        return self.collection.count()

    def get_collection(self):
        return self.collection
