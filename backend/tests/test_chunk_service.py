import logging
from unittest.mock import MagicMock

import chromadb

from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.rag.rag_service import RAGService


def test_chunk_service_processes_more_than_100_files(tmp_path):
    for i in range(125):
        (tmp_path / f"module_{i:03d}.py").write_text(
            f"def fn_{i}():\n    return {i}\n",
            encoding="utf-8",
        )

    service = ChunkService(max_files=500, max_file_size_bytes=100_000, max_total_bytes=1_000_000)
    result = service.create_chunks(str(tmp_path))

    assert result["repository_name"] == tmp_path.name
    assert result["files_processed"] == 125
    assert result["files_skipped"] == 0
    assert result["chunks_created"] == 125
    assert len(result["chunks"]) == 125


def test_chunk_service_enforces_max_files_and_logs_skipped(tmp_path, caplog):
    for i in range(5):
        (tmp_path / f"file_{i}.py").write_text(f"x = {i}\n", encoding="utf-8")

    service = ChunkService(max_files=3, max_file_size_bytes=100_000, max_total_bytes=1_000_000)

    with caplog.at_level(logging.WARNING):
        result = service.create_chunks(str(tmp_path))

    assert result["files_processed"] == 3
    assert result["files_skipped"] == 2
    assert "max_files limit (3)" in caplog.text


def test_chunk_service_skips_oversized_empty_and_budget_exceeded_files(tmp_path, caplog):
    (tmp_path / "a_valid.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "b_empty.py").write_text("   \n\t", encoding="utf-8")
    (tmp_path / "c_oversized.py").write_text("x = 1\n" * 100, encoding="utf-8")
    (tmp_path / "d_budget.py").write_text("y = '1234567890'\n" * 4, encoding="utf-8")

    service = ChunkService(max_files=100, max_file_size_bytes=200, max_total_bytes=80)

    with caplog.at_level(logging.WARNING):
        result = service.create_chunks(str(tmp_path))

    assert result["files_processed"] == 1
    assert result["files_skipped"] == 3
    assert result["chunks"][0]["relative_path"] == "a_valid.py"
    assert result["chunks"][0]["extension"] == ".py"
    assert result["chunks"][0]["category"] == "source_code"
    assert "empty or unreadable" in caplog.text
    assert "exceeds max_file_size_bytes" in caplog.text
    assert "exceed max_total_bytes" in caplog.text


def test_chromadb_metadata_compatibility_and_indexing_roundtrip(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "worker.py").write_text(
        "def run_job(item_id: int) -> int:\n    return item_id * 2\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "# Title\nSummary text.\n",
        encoding="utf-8",
    )

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("test_phase_2b2_indexing")

    from app.services.search.bm25_service import BM25IndexService

    indexing_service = RepositoryIndexingService.__new__(RepositoryIndexingService)
    indexing_service.chunk_service = ChunkService()
    indexing_service.profile_service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    indexing_service.bm25_service = BM25IndexService(storage_dir=tmp_path / "bm25")
    indexing_service.embedding_service = MagicMock()
    indexing_service.embedding_service.generate_embedding.return_value = [0.25, 0.75]
    indexing_service.chroma_service = MagicMock()
    indexing_service.chroma_service.collection = collection
    indexing_service.chroma_service.add_embedding.side_effect = (
        lambda chunk_id, embedding, document, metadata: collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )
    )

    summary = indexing_service.index_repository(str(tmp_path))
    assert summary["chunks"] == 2
    assert summary["stored"] == 2

    stored = collection.get(include=["metadatas", "documents"])
    by_path = {meta["file_path"]: meta for meta in stored["metadatas"]}
    assert set(by_path.keys()) == {"README.md", "src/worker.py"}

    py_meta = by_path["src/worker.py"]
    assert py_meta["language"] == "python"
    assert py_meta["file_category"] == "source_code"
    assert py_meta["file_extension"] == ".py"
    assert py_meta["start_line"] == 1
    assert py_meta["end_line"] == 2
    assert py_meta["chunk_index"] == 0
    assert py_meta["chunk_type"] == "function"
    assert py_meta["symbol_name"] == "run_job"

    md_meta = by_path["README.md"]
    assert md_meta["chunk_type"] == "documentation"
    assert md_meta["symbol_name"] == "Title"


def test_embedding_service_forwards_safe_chroma_metadata(tmp_path):
    (tmp_path / ".env.example").write_text("PORT=8000\n", encoding="utf-8")

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection("test_phase_2b2_embedding")

    from app.services.search.bm25_service import BM25IndexService

    service = EmbeddingService.__new__(EmbeddingService)
    service.chunk_service = ChunkService()
    service.profile_service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    service.bm25_service = BM25IndexService(storage_dir=tmp_path / "bm25")
    service.embedding_model = MagicMock()
    service.embedding_model.generate_embedding.return_value = [0.5, 0.5]
    service.chroma = MagicMock()
    service.chroma.count_embeddings.side_effect = collection.count
    service.chroma.add_embedding.side_effect = (
        lambda chunk_id, embedding, document, metadata: collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[metadata],
        )
    )

    res = service.create_embeddings(str(tmp_path))
    assert res["embeddings_created"] == 1

    stored = collection.get(include=["metadatas"])
    meta = stored["metadatas"][0]
    assert meta["file_path"] == ".env.example"
    assert meta["file_category"] == "configuration"
    assert meta["symbol_name"] == ""
    assert all(isinstance(v, (str, int, float, bool)) for v in meta.values())


def test_rag_service_get_relative_path_preserves_nested_relative_paths():
    assert RAGService._get_relative_path("src/auth/config.ts") == "src/auth/config.ts"
    assert (
        RAGService._get_relative_path("app/repositories/user_repo.py")
        == "app/repositories/user_repo.py"
    )
    assert (
        RAGService._get_relative_path("D:/storage/repositories/myrepo/src/main.py")
        == "src/main.py"
    )
    assert RAGService._get_relative_path("C:/other/foo.py") == "foo.py"
