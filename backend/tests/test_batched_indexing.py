import logging
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings import local_embedding_service
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.embeddings.local_embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    LocalEmbeddingService,
)
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import (
    IndexingBatchError,
    RepositoryIndexingService,
)
from app.services.search.bm25_service import BM25IndexService
from app.services.vectorstore.chroma_service import ChromaService


@pytest.fixture(autouse=True)
def reset_embedding_cache(monkeypatch):
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    yield


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _deterministic_384_model_factory(dim: int = DEFAULT_EMBEDDING_DIMENSION):
    def _encode(texts, batch_size=None, normalize_embeddings=True):
        if isinstance(texts, str):
            base = np.zeros(dim, dtype=float)
            base[len(texts) % dim] = 1.0
            return base
        rows = []
        for text in texts:
            vec = np.zeros(dim, dtype=float)
            seed = sum(ord(ch) for ch in text)
            vec[seed % dim] = 0.8
            vec[(seed * 3 + 7) % dim] += 0.6
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        return np.array(rows, dtype=float)

    fake_model = MagicMock()
    fake_model.encode.side_effect = _encode
    return fake_model


def test_settings_and_service_batch_size_validation():
    defaults = Settings()
    assert defaults.EMBEDDING_BATCH_SIZE == 64
    assert defaults.VECTOR_UPSERT_BATCH_SIZE == 256

    with pytest.raises(ValidationError):
        Settings(EMBEDDING_BATCH_SIZE=0)
    with pytest.raises(ValidationError):
        Settings(VECTOR_UPSERT_BATCH_SIZE=-5)
    with pytest.raises(ValueError):
        LocalEmbeddingService(batch_size=0)
    with pytest.raises(ValueError):
        ChromaService(client=chromadb.EphemeralClient(), upsert_batch_size=0)
    with pytest.raises(ValueError):
        RepositoryIndexingService.__init__(MagicMock(), embedding_batch_size=0)


def test_generate_embeddings_multiple_batches_preserves_order_and_single_model_load(monkeypatch):
    fake_model = _deterministic_384_model_factory(384)
    factory = MagicMock(return_value=fake_model)
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    service = LocalEmbeddingService(batch_size=3)
    texts = [f"chunk text payload number {i}" for i in range(7)]

    vectors = service.generate_embeddings(texts)

    factory.assert_called_once_with("BAAI/bge-small-en-v1.5")
    assert fake_model.encode.call_count == 3
    call_sizes = [len(call.args[0]) for call in fake_model.encode.call_args_list]
    assert call_sizes == [3, 3, 1]
    assert all(
        call.kwargs == {"batch_size": 3, "normalize_embeddings": True}
        for call in fake_model.encode.call_args_list
    )

    assert len(vectors) == 7
    assert all(len(v) == 384 for v in vectors)

    # Verify exact 1-to-1 ordering matches encoding texts individually in sequence
    for idx, text in enumerate(texts):
        single = service.generate_embeddings([text])[0]
        assert vectors[idx] == pytest.approx(single)


def test_generate_embeddings_empty_input_does_not_load_model(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(local_embedding_service, "SentenceTransformer", factory)

    service = LocalEmbeddingService()
    assert service.generate_embeddings([]) == []
    factory.assert_not_called()


def test_generate_embeddings_rejects_invalid_dimension_count_and_nonfinite(monkeypatch):
    bad_dim_model = _deterministic_384_model_factory(dim=128)
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=bad_dim_model),
    )
    service = LocalEmbeddingService(batch_size=2)
    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        service.generate_embeddings(["hello", "world"])

    mismatch_model = MagicMock()
    mismatch_model.encode.return_value = np.ones((1, 384), dtype=float)
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=mismatch_model),
    )
    with pytest.raises(ValueError, match="count mismatch"):
        service.generate_embeddings(["one", "two"])

    nan_model = MagicMock()
    arr = np.ones((1, 384), dtype=float)
    arr[0, 5] = float("nan")
    nan_model.encode.return_value = arr
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=nan_model),
    )
    with pytest.raises(ValueError, match="non-finite"):
        service.generate_embeddings(["bad nan"])


def test_chroma_service_batch_upsert_ids_and_validation():
    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2b4_chroma",
        upsert_batch_size=2,
        client=client,
    )
    spy_upsert = MagicMock(wraps=chroma.collection.upsert)
    chroma.collection.upsert = spy_upsert

    ids = [f"id_{i}" for i in range(5)]
    embeddings = [[float(i), 1.0] for i in range(5)]
    docs = [f"doc {i}" for i in range(5)]
    metas = [{"repository": "r", "repository_id": "org/r", "idx": i} for i in range(5)]

    stored = chroma.upsert_embeddings(ids, embeddings, docs, metas)
    assert stored == 5
    assert spy_upsert.call_count == 3  # 2 + 2 + 1
    assert chroma.count_embeddings() == 5
    assert set(chroma.get_vector_ids(repository_id="org/r")) == set(ids)

    # Re-upserting updated content leaves count unchanged (no duplicates)
    chroma.upsert_embeddings(ids[:2], embeddings[:2], ["new 0", "new 1"], metas[:2])
    assert chroma.count_embeddings() == 5
    got = chroma.collection.get(ids=["id_0"], include=["documents"])
    assert got["documents"] == ["new 0"]

    assert chroma.delete_by_ids(["id_3", "id_4"]) == 2
    assert set(chroma.get_vector_ids(repository_id="org/r")) == {"id_0", "id_1", "id_2"}

    with pytest.raises(ValueError, match="identical lengths"):
        chroma.upsert_embeddings(["a"], [[0.1, 0.2]], ["d1", "d2"], [{"k": "v"}])


def test_deterministic_chunk_ids_and_incremental_fingerprints(tmp_path):
    repo = tmp_path / "fp-repo"
    _write(repo / "src" / "a.py", "def alpha():\n    return 1\n")

    chunker = ChunkService()
    first = chunker.create_chunks(str(repo), repository_id="acme/fp-repo")
    second = chunker.create_chunks(str(repo), repository_id="acme/fp-repo")

    assert first["chunks"][0]["id"] == second["chunks"][0]["id"]
    assert first["chunks"][0]["id"].startswith("chunk_")
    assert first["file_fingerprints"]["src/a.py"]["file_hash"] == second["chunks"][0]["file_hash"]
    orig_file_hash = first["chunks"][0]["file_hash"]
    orig_chunk_hash = first["chunks"][0]["content_hash"]

    _write(repo / "src" / "a.py", "def alpha():\n    return 999\n")
    third = chunker.create_chunks(str(repo), repository_id="acme/fp-repo")
    assert third["chunks"][0]["id"] == first["chunks"][0]["id"]
    assert third["chunks"][0]["file_hash"] != orig_file_hash
    assert third["chunks"][0]["content_hash"] != orig_chunk_hash


def test_reindexing_updates_changed_removes_stale_and_preserves_metadata(tmp_path, monkeypatch):
    fake_model = _deterministic_384_model_factory(384)
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=fake_model),
    )

    repo = tmp_path / "app"
    _write(
        repo / "mod_a.py",
        "def fn_one():\n"
        + "".join(f"    v{i} = {i}\n" for i in range(6))
        + "    return 1\n\n"
        "def fn_two():\n"
        + "".join(f"    w{i} = {i}\n" for i in range(6))
        + "    return 2\n",
    )
    _write(repo / "mod_b.py", "def beta():\n    return 'old'\n")
    _write(repo / "obsolete.py", "def dead():\n    return 0\n")
    _write(repo / "requirements.txt", "fastapi==0.115.0\n")

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2b4_reindex",
        upsert_batch_size=2,
        client=client,
    )
    service = RepositoryIndexingService(
        embedding_batch_size=2,
        vector_upsert_batch_size=2,
        chunk_service=ChunkService(max_chars=180, min_chars=20, overlap_chars=30),
        embedding_service=LocalEmbeddingService(batch_size=2),
        chroma_service=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=BM25IndexService(storage_dir=tmp_path / "bm25"),
    )

    res1 = service.index_repository(str(repo), repository_id="acme/app")
    assert res1["stored"] == res1["chunks"] >= 4
    assert res1["stale_deleted"] == 0
    count1 = chroma.count_embeddings()
    assert count1 == res1["stored"]

    # Re-indexing same unchanged files creates 0 duplicate vectors
    res_repeat = service.index_repository(str(repo), repository_id="acme/app")
    assert chroma.count_embeddings() == count1
    assert res_repeat["stale_deleted"] == 0

    # Verify full Phase 2B.2 + 2B.4 metadata scalar preservation
    sample = chroma.collection.get(where={"repository_id": "acme/app"}, include=["metadatas"])
    required_keys = {
        "repository",
        "repository_id",
        "file_path",
        "file_name",
        "file_extension",
        "file_category",
        "language",
        "start_line",
        "end_line",
        "chunk_index",
        "chunk_type",
        "symbol_name",
        "file_hash",
        "content_hash",
    }
    for meta in sample["metadatas"]:
        assert required_keys.issubset(meta.keys())
        assert all(isinstance(v, (str, int, float, bool)) for v in meta.values())

    # Shrink mod_a.py to 1 chunk, edit mod_b.py, delete obsolete.py, add new_file.py
    _write(repo / "mod_a.py", "def fn_one():\n    return 1\n")
    _write(repo / "mod_b.py", "def beta():\n    return 'updated_value'\n")
    (repo / "obsolete.py").unlink()
    _write(repo / "new_file.py", "def added():\n    return 'hi'\n")

    res2 = service.index_repository(str(repo), repository_id="acme/app")
    assert res2["stale_deleted"] >= 2  # dropped mod_a chunk(s) + obsolete.py
    assert chroma.count_embeddings() == res2["stored"]

    after = chroma.collection.get(
        where={"repository_id": "acme/app"},
        include=["documents", "metadatas"],
    )
    paths_after = {m["file_path"] for m in after["metadatas"]}
    assert "obsolete.py" not in paths_after
    assert "new_file.py" in paths_after
    beta_docs = [
        doc for doc, meta in zip(after["documents"], after["metadatas"])
        if meta["file_path"] == "mod_b.py"
    ]
    assert beta_docs == ["def beta():\n    return 'updated_value'"]

    # Profile also reflects the updated repo layout cleanly
    profile = service.get_repository_profile("acme/app")
    assert profile is not None
    assert "obsolete.py" not in profile.directory_tree.files
    assert "new_file.py" in profile.directory_tree.files


def test_multi_repository_isolation_in_shared_collection_and_disconnect(tmp_path, monkeypatch):
    fake_model = _deterministic_384_model_factory(384)
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=fake_model),
    )

    repo_alice = tmp_path / "alice_work" / "app"
    _write(repo_alice / "main.py", "def alice_fn():\n    return 'alice'\n")
    _write(repo_alice / "extra.py", "def extra():\n    return 1\n")

    repo_bob = tmp_path / "bob_work" / "app"
    _write(repo_bob / "main.py", "def bob_fn():\n    return 'bob'\n")

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2b4_isolation",
        upsert_batch_size=4,
        client=client,
    )
    service = RepositoryIndexingService(
        embedding_batch_size=2,
        vector_upsert_batch_size=2,
        chroma_service=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=BM25IndexService(storage_dir=tmp_path / "bm25"),
    )

    service.index_repository(str(repo_alice), repository_id="alice/app")
    service.index_repository(str(repo_bob), repository_id="bob/app")

    assert len(chroma.get_vector_ids(repository_id="alice/app")) == 2
    assert len(chroma.get_vector_ids(repository_id="bob/app")) == 1

    # Remove file in alice/app and re-index -> bob/app stays intact
    (repo_alice / "extra.py").unlink()
    service.index_repository(str(repo_alice), repository_id="alice/app")
    assert len(chroma.get_vector_ids(repository_id="alice/app")) == 1
    assert len(chroma.get_vector_ids(repository_id="bob/app")) == 1

    # Disconnect alice/app -> bob/app vectors and profile survive
    service.delete_repository_embeddings("app", repository_id="alice/app")
    service.delete_repository_profile("alice/app")
    assert chroma.get_vector_ids(repository_id="alice/app") == []
    assert len(chroma.get_vector_ids(repository_id="bob/app")) == 1
    assert service.get_repository_profile("bob/app") is not None


def test_partial_batch_failure_preserves_prior_batches_collection_and_allows_retry(
    tmp_path,
    monkeypatch,
    caplog,
):
    fake_model = _deterministic_384_model_factory(384)
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=fake_model),
    )

    repo = tmp_path / "retry-repo"
    for idx in range(5):
        _write(repo / f"m{idx}.py", f"def fn_{idx}():\n    return {idx}\n")

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2b4_failure",
        upsert_batch_size=2,
        client=client,
    )
    profile_service = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    service = RepositoryIndexingService(
        embedding_batch_size=2,
        vector_upsert_batch_size=2,
        embedding_service=LocalEmbeddingService(batch_size=2),
        chroma_service=chroma,
        profile_service=profile_service,
        bm25_service=BM25IndexService(storage_dir=tmp_path / "bm25"),
    )

    # First perform a valid index with an extra file that will later be deleted
    _write(repo / "old.py", "def old():\n    return -1\n")
    initial = service.index_repository(str(repo), repository_id="acme/retry-repo")
    assert initial["stored"] == 6
    (repo / "old.py").unlink()

    # Now fail on upsert batch #1 (after batch #0 succeeds)
    real_upsert = chroma.upsert_embeddings
    calls = {"n": 0}

    def flaky_upsert(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated disk full during batch 1")
        return real_upsert(*args, **kwargs)

    monkeypatch.setattr(chroma, "upsert_embeddings", flaky_upsert)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(IndexingBatchError) as exc_info:
            service.index_repository(str(repo), repository_id="acme/retry-repo")

    err = exc_info.value
    assert err.failed_batch_index == 1
    assert err.batches_completed == 1
    assert err.stored_before_failure == 2
    assert err.total_chunks == 5
    assert "Indexing batch 1 failed" in caplog.text

    # Batch #0 remained persisted AND old vectors from untouched chunks weren't wiped
    remaining_ids = chroma.get_vector_ids(repository_id="acme/retry-repo")
    assert len(remaining_ids) == 6

    # Recovery / retry succeeds cleanly with zero duplicates and removes old.py
    monkeypatch.setattr(chroma, "upsert_embeddings", real_upsert)
    recovered = service.index_repository(str(repo), repository_id="acme/retry-repo")
    assert recovered["stored"] == 5
    assert recovered["batches"] == 3  # 2 + 2 + 1
    assert recovered["stale_deleted"] == 1
    assert chroma.count_embeddings() == 5


def test_embedding_service_uses_batched_upserts_and_preserves_contract(tmp_path, monkeypatch):
    fake_model = _deterministic_384_model_factory(384)
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=fake_model),
    )

    repo = tmp_path / "emb-repo"
    for idx in range(5):
        _write(repo / f"f{idx}.py", f"VALUE_{idx} = {idx}\n")

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2b4_emb_svc",
        upsert_batch_size=2,
        client=client,
    )
    emb_service = EmbeddingService(
        embedding_batch_size=2,
        vector_upsert_batch_size=2,
        embedding_model=LocalEmbeddingService(batch_size=2),
        chroma=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=BM25IndexService(storage_dir=tmp_path / "bm25"),
    )

    res = emb_service.create_embeddings(str(repo), repository_id="org/emb-repo")
    assert res == {
        "repository_name": "emb-repo",
        "chunks_processed": 5,
        "embeddings_created": 5,
        "total_vectors_in_chromadb": 5,
    }
    assert emb_service.profile_service.load_profile("org/emb-repo") is not None

    # Repeat call is idempotent (no duplicate vectors)
    res_again = emb_service.create_embeddings(str(repo), repository_id="org/emb-repo")
    assert res_again["total_vectors_in_chromadb"] == 5


def test_api_public_repo_not_marked_connected_on_batch_failure(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.api.v1 import repositories as repo_api
    from app.main import app
    from app.schemas.github_repository import RepositoryResponse
    from app.services.repository.current_repository_service import CurrentRepositoryService

    clone_dir = tmp_path / "clones" / "broken-repo"
    _write(clone_dir / "main.py", "def ok():\n    return 1\n")

    test_current = CurrentRepositoryService()
    monkeypatch.setattr(test_current, "FILE", tmp_path / "current_repository.json")

    fake_github = MagicMock()
    fake_github.get_public_repository.return_value = RepositoryResponse(
        github_id=99,
        name="broken-repo",
        full_name="acme/broken-repo",
        owner="acme",
        description="Fails batch",
        language="Python",
        stars=1,
        forks=0,
        open_issues=0,
        default_branch="main",
        visibility="public",
        html_url="https://github.com/acme/broken-repo",
        clone_url="https://github.com/acme/broken-repo.git",
        updated_at="2026-01-01T00:00:00Z",
    )
    fake_clone = MagicMock()
    fake_clone.clone_repository.return_value = str(clone_dir)
    failing_indexer = MagicMock()
    failing_indexer.index_repository.side_effect = IndexingBatchError(
        "Batch 0 failed",
        repository_id="acme/broken-repo",
        failed_batch_index=0,
        batches_completed=0,
        stored_before_failure=0,
        total_chunks=1,
    )

    monkeypatch.setattr(repo_api, "github_service", fake_github)
    monkeypatch.setattr(repo_api, "clone_service", fake_clone)
    monkeypatch.setattr(repo_api, "current_repository_service", test_current)
    monkeypatch.setattr(repo_api, "indexing_service", failing_indexer)
    monkeypatch.setattr("app.main.init_db", lambda: None)

    with TestClient(app, raise_server_exceptions=False) as api_client:
        resp = api_client.post(
            "/api/v1/repositories/public",
            json={"url": "https://github.com/acme/broken-repo"},
        )
        assert resp.status_code == 500

    assert test_current.load() is None
