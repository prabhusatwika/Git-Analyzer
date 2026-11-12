from unittest.mock import MagicMock

import chromadb
import numpy as np

from app.core.config import settings
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_BGE_QUERY_PREFIX,
    LocalEmbeddingService,
)
from app.services.search.semantic_search_service import SemanticSearchService


def _build_service_with_mock_collection(count: int, query_result: dict):
    service = SemanticSearchService.__new__(SemanticSearchService)
    service.embedding_model = MagicMock()
    service.embedding_model.generate_embedding.return_value = [0.1, 0.2, 0.3]

    mock_collection = MagicMock()
    mock_collection.count.return_value = count
    mock_collection.query.return_value = query_result

    service.chroma = MagicMock()
    service.chroma.collection = mock_collection
    return service, mock_collection


def test_search_does_not_call_collection_get():
    expected = {
        "documents": [["def foo(): pass"]],
        "metadatas": [[{"file_path": "a.py", "language": ".py", "repository": "demo"}]],
        "distances": [[0.12]],
    }
    service, mock_collection = _build_service_with_mock_collection(count=5, query_result=expected)

    result = service.search("octocat/demo", "where is foo?", n_results=12)

    assert result == expected
    mock_collection.get.assert_not_called()
    mock_collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2, 0.3]],
        n_results=5,
        where={"repository": "demo"},
        include=["documents", "metadatas", "distances"],
    )


def test_search_empty_collection_skips_embedding_and_query():
    service, mock_collection = _build_service_with_mock_collection(count=0, query_result={})

    result = service.search("octocat/demo", "anything", n_results=5)

    assert result == {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    service.embedding_model.generate_embedding.assert_not_called()
    mock_collection.get.assert_not_called()
    mock_collection.query.assert_not_called()


def test_search_with_ephemeral_chromadb_preserves_repo_filtering():
    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("test_semantic_search_repo_filter")
    collection.add(
        ids=["1", "2"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        documents=["alpha code", "beta code"],
        metadatas=[
            {"repository": "repo-a", "file_path": "a.py", "language": ".py"},
            {"repository": "repo-b", "file_path": "b.py", "language": ".py"},
        ],
    )

    service = SemanticSearchService.__new__(SemanticSearchService)
    service.embedding_model = MagicMock()
    service.embedding_model.generate_embedding.return_value = [1.0, 0.0]
    service.chroma = MagicMock()
    service.chroma.collection = collection

    res_a = service.search("owner/repo-a", "alpha", n_results=10)
    assert res_a["documents"] == [["alpha code"]]
    assert res_a["metadatas"][0][0]["repository"] == "repo-a"

    res_missing = service.search("owner/nonexistent", "alpha", n_results=10)
    assert res_missing["documents"] == [[]]


def test_semantic_search_uses_generate_query_embedding_when_present(monkeypatch):
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([1.0, 0.0], dtype=float)
    factory = MagicMock(return_value=fake_model)
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("test_semantic_search_query_prefix")
    collection.add(
        ids=["c1"],
        embeddings=[[1.0, 0.0]],
        documents=["def authenticate(): pass"],
        metadatas=[{"repository": "demo", "file_path": "auth.py", "language": "python"}],
    )

    service = SemanticSearchService.__new__(SemanticSearchService)
    service.embedding_model = LocalEmbeddingService()
    service.chroma = MagicMock()
    service.chroma.collection = collection

    monkeypatch.setattr(settings, "BGE_QUERY_PREFIX_ENABLED", True)
    res = service.search("octocat/demo", "how does login work?", n_results=3)

    assert res["documents"] == [["def authenticate(): pass"]]
    fake_model.encode.assert_called_once_with(
        f"{DEFAULT_BGE_QUERY_PREFIX}how does login work?",
        normalize_embeddings=True,
    )


def test_semantic_search_empty_collection_skips_generate_query_embedding(monkeypatch):
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    factory = MagicMock()
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    mock_collection = MagicMock()
    mock_collection.count.return_value = 0

    service = SemanticSearchService.__new__(SemanticSearchService)
    service.embedding_model = LocalEmbeddingService()
    service.chroma = MagicMock()
    service.chroma.collection = mock_collection

    monkeypatch.setattr(settings, "BGE_QUERY_PREFIX_ENABLED", True)
    res = service.search("octocat/demo", "anything", n_results=5)

    assert res == {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    factory.assert_not_called()
    mock_collection.query.assert_not_called()
