
from collections.abc import Sequence
from pathlib import PurePosixPath
from unittest.mock import NonCallableMock

from app.services.embeddings.local_embedding_service import LocalEmbeddingService
from app.services.rag.file_detector import normalize_repo_path
from app.services.vectorstore.chroma_service import ChromaService


def select_matching_file_indices(
    metadatas: Sequence[dict],
    file_name: str | Sequence[str],
    *,
    repository_id: str | None = None,
) -> list[int]:
    """
    Match search result indices against one or more file/path targets using
    normalized path boundaries (exact path, path suffix, or unambiguous basename)
    and optional repository isolation, preventing suffix collisions (`a.py` vs `schema.py`).
    """
    if isinstance(file_name, str):
        raw_targets = [file_name]
    else:
        raw_targets = list(file_name)

    targets = [
        normalize_repo_path(str(t)).lower()
        for t in raw_targets
        if str(t).strip()
    ]
    if not targets:
        return []

    repo_short = (
        repository_id.strip().rstrip("/").split("/")[-1]
        if repository_id is not None
        else None
    )

    eligible_paths: dict[int, str] = {}
    for idx, meta in enumerate(metadatas):
        if not isinstance(meta, dict):
            continue
        if repository_id is not None:
            meta_repo_id = meta.get("repository_id")
            meta_repo = meta.get("repository")
            if meta_repo_id:
                if str(meta_repo_id) != repository_id:
                    continue
            elif meta_repo and str(meta_repo) != repo_short:
                continue

        norm_fp = normalize_repo_path(str(meta.get("file_path") or "")).lower()
        if norm_fp:
            eligible_paths[idx] = norm_fp

    matched_indices: set[int] = set()
    for target in targets:
        if "/" in target:
            exact_hits = [
                idx
                for idx, norm_fp in eligible_paths.items()
                if norm_fp == target or norm_fp.endswith(f"/{target}")
            ]
            matched_indices.update(exact_hits)
            continue

        exact_hits = [
            idx for idx, norm_fp in eligible_paths.items() if norm_fp == target
        ]
        if exact_hits:
            matched_indices.update(exact_hits)
            continue

        base_hits = [
            idx
            for idx, norm_fp in eligible_paths.items()
            if PurePosixPath(norm_fp).name == target
        ]
        distinct_paths = {eligible_paths[idx] for idx in base_hits}
        if len(distinct_paths) == 1:
            matched_indices.update(base_hits)

    return sorted(matched_indices)


def _has_callable_attr(obj: object, name: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, NonCallableMock):
        mock_methods = object.__getattribute__(obj, "_mock_methods") or ()
        children = object.__getattribute__(obj, "_mock_children")
        return name in vars(obj) or name in children or name in mock_methods
    return callable(getattr(obj, name, None))


class SemanticSearchService:
    def __init__(self):
        self.embedding_model = LocalEmbeddingService()
        self.chroma = ChromaService()

    @staticmethod
    def normalize_repository_name(repository_name: str) -> str:
        """
        Normalize owner/repository identifiers to match the
        repository-name format currently stored in ChromaDB.
        """
        return repository_name.strip().rstrip("/").split("/")[-1]

    def search(
        self,
        repository_name: str,
        query: str,
        n_results: int = 5,
        *,
        repository_id: str | None = None,
    ):
        repository_key = self.normalize_repository_name(repository_name)

        print("=" * 60)
        print("SEARCH DEBUG")
        print("Original repository:", repository_name)
        print("Normalized repository:", repository_key)
        print("Question:", query)

        collection_count = self.chroma.collection.count()

        if collection_count == 0:
            print("ChromaDB collection is empty.")
            return {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

        if _has_callable_attr(self.embedding_model, "generate_query_embedding"):
            query_embedding = self.embedding_model.generate_query_embedding(query)
        else:
            query_embedding = self.embedding_model.generate_embedding(query)

        where_filter = (
            {"repository_id": repository_id}
            if repository_id is not None
            else {"repository": repository_key}
        )

        results = self.chroma.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(max(n_results, 1), collection_count),
            where=where_filter,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        print("Documents found:", len(documents))

        if documents:
            print("\nTop Results\n")

            for i, (doc, meta, dist) in enumerate(
                zip(documents, metadatas, distances),
                start=1,
            ):
                print("-" * 60)
                print(f"Result #{i}")
                print("Distance:", dist)
                print("File:", meta.get("file_path"))
                print("Language:", meta.get("language"))
                print("Repository:", meta.get("repository"))
                print("Preview:")
                print(doc[:250])
                print()

        else:
            print("No documents found!")

        print("=" * 60)

        return results

    def filter_results_by_file(
        self,
        search_results,
        file_name: str | Sequence[str],
        *,
        repository_id: str | None = None,
    ):
        """
        Filter search results to include only chunks belonging
        to specific normalized file(s) without suffix collisions.
        """
        documents = search_results.get("documents", [[]])[0]
        metadatas = search_results.get("metadatas", [[]])[0]
        distances = search_results.get("distances", [[]])[0]

        matched = set(
            select_matching_file_indices(
                metadatas,
                file_name,
                repository_id=repository_id,
            )
        )

        filtered_docs = []
        filtered_meta = []
        filtered_dist = []

        for idx, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances)):
            if idx in matched:
                filtered_docs.append(doc)
                filtered_meta.append(meta)
                filtered_dist.append(dist)

        return {
            "documents": [filtered_docs],
            "metadatas": [filtered_meta],
            "distances": [filtered_dist],
        }
