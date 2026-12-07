import copy
import math
import subprocess
import sys
import threading
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    LocalEmbeddingService,
)
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import RepositoryIndexingService
from app.services.rag.rag_service import RAGService
from app.services.search import reranker_service
from app.services.search.bm25_service import BM25IndexService, BM25SearchHit
from app.services.search.hybrid_search_service import (
    DenseSearchHit,
    HybridSearchResult,
    HybridSearchService,
    dense_distance_to_similarity,
)
from app.services.search.reranker_service import (
    DEFAULT_RERANKER_DEVICE,
    DEFAULT_RERANKER_MODEL,
    LocalRerankerService,
    clear_reranker_cache,
    format_candidate_for_reranking,
    logit_to_monotonic_distance,
)
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


@pytest.fixture(autouse=True)
def reset_caches(monkeypatch):
    clear_reranker_cache()
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    yield
    clear_reranker_cache()


def _dense(
    chunk_id: str,
    file_path: str,
    distance: float,
    *,
    doc: str = "",
    start_line: int = 1,
    end_line: int = 5,
    chunk_index: int = 0,
    language: str = "python",
    chunk_type: str = "function",
    symbol_name: str = "",
    extra_meta: dict | None = None,
) -> DenseSearchHit:
    meta = {
        "file_path": file_path,
        "language": language,
        "chunk_type": chunk_type,
        "symbol_name": symbol_name,
        "start_line": start_line,
        "end_line": end_line,
        "chunk_index": chunk_index,
        **(extra_meta or {}),
    }
    return DenseSearchHit(
        chunk_id=chunk_id,
        document=doc or f"code for {chunk_id}",
        metadata=meta,
        distance=distance,
        similarity=dense_distance_to_similarity(distance),
    )


def _bm25(
    chunk_id: str,
    file_path: str,
    score: float,
    *,
    doc: str = "",
    start_line: int = 1,
    end_line: int = 5,
    chunk_index: int = 0,
    language: str = "python",
    chunk_type: str = "function",
    symbol_name: str = "",
    extra_meta: dict | None = None,
) -> BM25SearchHit:
    meta = {
        "file_path": file_path,
        "language": language,
        "chunk_type": chunk_type,
        "symbol_name": symbol_name,
        "start_line": start_line,
        "end_line": end_line,
        "chunk_index": chunk_index,
        **(extra_meta or {}),
    }
    return BM25SearchHit(
        chunk_id=chunk_id,
        document=doc or f"code for {chunk_id}",
        metadata=meta,
        score=score,
    )


def _dummy_384_model():
    def _encode(texts, batch_size=None, normalize_embeddings=True):
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for text in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            vec[0 if "auth" in text.lower() else 1] = 1.0
            rows.append(vec)
        arr = np.array(rows, dtype=float)
        return arr[0] if is_single else arr

    fake = MagicMock()
    fake.encode.side_effect = _encode
    return fake


def test_reranker_settings_defaults_and_validation():
    defaults = Settings()
    assert defaults.RERANKER_ENABLED is False
    assert defaults.RERANKER_MODEL == DEFAULT_RERANKER_MODEL
    assert defaults.RERANKER_MODEL == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert defaults.RERANKER_CANDIDATE_COUNT == 20
    assert defaults.RERANKER_BATCH_SIZE == 16
    assert defaults.RERANKER_MAX_LENGTH == 512
    assert defaults.RERANKER_DEVICE == DEFAULT_RERANKER_DEVICE == "cpu"

    assert Settings(RERANKER_DEVICE="  CUDA:0 ").RERANKER_DEVICE == "cuda:0"
    assert Settings(RERANKER_DEVICE="AUTO").RERANKER_DEVICE == "auto"
    assert Settings(RERANKER_DEVICE="mps").RERANKER_DEVICE == "mps"

    with pytest.raises(ValidationError):
        Settings(RERANKER_MODEL="   ")
    with pytest.raises(ValidationError):
        Settings(RERANKER_CANDIDATE_COUNT=0)
    with pytest.raises(ValidationError):
        Settings(RERANKER_CANDIDATE_COUNT=501)
    with pytest.raises(ValidationError):
        Settings(RERANKER_CANDIDATE_COUNT=True)
    with pytest.raises(ValidationError):
        Settings(RERANKER_BATCH_SIZE=0)
    with pytest.raises(ValidationError):
        Settings(RERANKER_BATCH_SIZE=False)
    with pytest.raises(ValidationError):
        Settings(RERANKER_MAX_LENGTH=32)
    with pytest.raises(ValidationError):
        Settings(RERANKER_MAX_LENGTH=9000)
    with pytest.raises(ValidationError):
        Settings(RERANKER_DEVICE="tpu")
    with pytest.raises(ValidationError):
        Settings(RERANKER_DEVICE="")


def test_importing_app_main_and_init_do_not_load_cross_encoder(monkeypatch):
    code = (
        "import sys; "
        "import app.main; "
        "from app.services.search import reranker_service as rs; "
        "assert 'sentence_transformers' not in sys.modules; "
        "assert rs._RERANKER_CACHE == {}; "
        "print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"
    assert "OK" in res.stdout

    factory = MagicMock()
    monkeypatch.setattr(reranker_service, "CrossEncoder", factory)

    svc = LocalRerankerService()
    assert svc.model_name == DEFAULT_RERANKER_MODEL
    assert svc.device == "cpu"
    assert svc.rerank("some query", []) == []
    assert svc.score_pairs("some query", []) == []
    factory.assert_not_called()
    assert reranker_service._RERANKER_CACHE == {}


def test_reranker_model_caching_and_thread_safety(monkeypatch):
    load_count = {"n": 0}
    gate = threading.Event()

    def _slow_factory(model_name, **kwargs):
        gate.wait(timeout=2.0)
        load_count["n"] += 1
        fake = MagicMock()
        fake.predict.return_value = np.array([1.25], dtype=float)
        return fake

    monkeypatch.setattr(reranker_service, "CrossEncoder", _slow_factory)

    svc_a = LocalRerankerService()
    svc_b = LocalRerankerService()

    results: list[list[float]] = []

    def _worker(svc: LocalRerankerService):
        results.append(svc.score_pairs("q", ["doc"]))

    threads = [
        threading.Thread(target=_worker, args=(svc_a if i % 2 == 0 else svc_b,))
        for i in range(6)
    ]
    for t in threads:
        t.start()
    gate.set()
    for t in threads:
        t.join(timeout=5.0)

    assert len(results) == 6
    assert all(r == [1.25] for r in results)
    assert load_count["n"] == 1
    assert len(reranker_service._RERANKER_CACHE) == 1

    # Different max_length creates distinct cache entry
    svc_c = LocalRerankerService(max_length=256)
    svc_c.score_pairs("q", ["doc"])
    assert load_count["n"] == 2
    assert len(reranker_service._RERANKER_CACHE) == 2


def test_format_candidate_for_reranking_and_immutability():
    original_meta = {
        "file_path": "backend/app/api/v1/search.py",
        "language": "python",
        "chunk_type": "function",
        "symbol_name": "semantic_search",
        "start_line": 25,
        "end_line": 58,
    }
    snapshot = copy.deepcopy(original_meta)
    doc = "async def semantic_search(request: SearchRequest): ..."

    formatted = format_candidate_for_reranking(doc, original_meta)
    assert formatted.startswith(
        "File: backend/app/api/v1/search.py | Language: python | "
        "Type: function | Symbol: semantic_search | Lines: 25-58\n"
    )
    assert formatted.endswith(doc)
    assert original_meta == snapshot

    sparse = format_candidate_for_reranking("PLAIN", {"file_path": "README.md", "symbol_name": ""})
    assert sparse == "File: README.md\nPLAIN"
    assert format_candidate_for_reranking("RAW", None) == "RAW"


def test_disabled_reranker_preserves_rrf_without_loading_model(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr(reranker_service, "CrossEncoder", factory)

    semantic = MagicMock()
    semantic.search.return_value = {
        "ids": [["c1", "c2"]],
        "documents": [["doc one", "doc two"]],
        "metadatas": [[{"file_path": "a.py"}, {"file_path": "b.py"}]],
        "distances": [[0.1, 0.2]],
    }
    bm25 = MagicMock()
    bm25.has_index.return_value = True
    bm25.search.return_value = [
        _bm25("c1", "a.py", 5.0),
        _bm25("c2", "b.py", 3.0),
    ]

    assert settings.RERANKER_ENABLED is False
    hybrid = HybridSearchService(semantic_search=semantic, bm25_service=bm25)
    assert hybrid.reranker_enabled is False

    res = hybrid.search_hybrid("acme/demo", "test query", top_k=2)
    assert [r.chunk_id for r in res] == ["c1", "c2"]
    assert res[0].rerank_score is None
    assert res[0].rerank_rank is None
    assert res[0].rrf_rank == 1
    assert res[1].rrf_rank == 2
    factory.assert_not_called()

    chroma_dict = hybrid.search("acme/demo", "test query")
    assert set(chroma_dict.keys()) == {"ids", "documents", "metadatas", "distances", "scores"}


def test_enabled_reranker_candidate_selection_ordering_scores_and_weighted_compat(monkeypatch):
    seen_pairs: list[list[str]] = []

    def _predict(pairs, batch_size=16, show_progress_bar=False):
        seen_pairs.extend(pairs)
        scores = []
        for _, doc_text in pairs:
            if "rank4_target" in doc_text:
                scores.append(4.5)
            elif "rank2_second" in doc_text:
                scores.append(1.0)
            elif "rank1_noisy" in doc_text:
                scores.append(-2.0)
            else:
                scores.append(-5.0)
        return np.array(scores, dtype=float)

    fake_model = MagicMock()
    fake_model.predict.side_effect = _predict
    factory = MagicMock(return_value=fake_model)
    monkeypatch.setattr(reranker_service, "CrossEncoder", factory)

    dense_hits = [
        _dense("c1", "noise.py", 0.01, doc="rank1_noisy()", symbol_name="rank1_noisy"),
        _dense("c2", "mid.py", 0.15, doc="rank2_second()", symbol_name="rank2_second"),
        _dense("c3", "tail.py", 0.30, doc="other_helper()", symbol_name="other_helper"),
        _dense("c4", "target.py", 0.60, doc="rank4_target()", symbol_name="rank4_target"),
    ]
    bm25_hits = [
        _bm25("c1", "noise.py", 9.0, doc="rank1_noisy()", symbol_name="rank1_noisy"),
        _bm25("c2", "mid.py", 5.0, doc="rank2_second()", symbol_name="rank2_second"),
        _bm25("c3", "tail.py", 2.0, doc="other_helper()", symbol_name="other_helper"),
        _bm25("c4", "target.py", 0.5, doc="rank4_target()", symbol_name="rank4_target"),
    ]

    semantic = MagicMock()
    semantic.search.return_value = {
        "ids": [[h.chunk_id for h in dense_hits]],
        "documents": [[h.document for h in dense_hits]],
        "metadatas": [[h.metadata for h in dense_hits]],
        "distances": [[h.distance for h in dense_hits]],
    }
    bm25 = MagicMock()
    bm25.has_index.return_value = True
    bm25.search.return_value = bm25_hits

    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        reranker_enabled=True,
        reranker_candidate_count=4,
    )
    # Ask for top_k=2; must evaluate all 4 fused candidates before truncating to 2
    results = hybrid.search_hybrid("acme/demo", "find target function", top_k=2)

    assert len(seen_pairs) == 4
    assert all("File: " in pair[1] and "Symbol: " in pair[1] for pair in seen_pairs)
    assert [r.chunk_id for r in results] == ["c4", "c2"]

    # Preserves original chunk document/metadata unmutated & original RRF score/rank
    assert results[0].document == "rank4_target()"
    assert "File: " not in results[0].document
    assert results[0].rrf_rank == 4
    assert results[0].hybrid_score == pytest.approx(2.0 / 64.0)
    assert results[0].rerank_score == pytest.approx(4.5)
    assert results[0].rerank_rank == 1

    assert results[1].rrf_rank == 2
    assert results[1].rerank_score == pytest.approx(1.0)
    assert results[1].rerank_rank == 2

    # Distances strictly monotonic with reranked order
    assert 0.0 <= results[0].distance < results[1].distance <= 1.0
    assert results[0].distance == pytest.approx(logit_to_monotonic_distance(4.5))

    # search() backward-compatible dictionary includes rerank_scores & monotonic distances
    dict_out = hybrid.search("acme/demo", "find target function", n_results=2)
    assert dict_out["ids"] == [["c4", "c2"]]
    assert dict_out["rerank_scores"] == [[pytest.approx(4.5), pytest.approx(1.0)]]
    assert dict_out["scores"][0][0] == pytest.approx(2.0 / 64.0)
    assert dict_out["distances"][0][0] < dict_out["distances"][0][1]

    # File filter carries rerank_scores cleanly
    filtered = hybrid.filter_results_by_file(dict_out, "target.py")
    assert filtered["ids"] == [["c4"]]
    assert filtered["rerank_scores"] == [[pytest.approx(4.5)]]

    # Weighted fusion also remains supported with reranker disabled and enabled
    weighted_off = hybrid.search_hybrid(
        "acme/demo",
        "find target function",
        top_k=2,
        fusion_method="weighted",
        reranker_enabled=False,
    )
    assert [r.chunk_id for r in weighted_off] == ["c1", "c2"]
    assert weighted_off[0].rerank_score is None


def test_deterministic_tie_breaking_and_extreme_logit_distances(monkeypatch):
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([2.0, 2.0, 2.0], dtype=float)
    monkeypatch.setattr(reranker_service, "CrossEncoder", MagicMock(return_value=fake_model))

    c_low_hybrid = HybridSearchResult(
        chunk_id="c_low",
        document="d3",
        metadata={"file_path": "a.py", "start_line": 1, "chunk_index": 0},
        dense_score=0.5,
        dense_distance=0.5,
        bm25_score=0.0,
        bm25_raw_score=0.0,
        hybrid_score=0.01,
        distance=0.99,
        rrf_rank=3,
    )
    c_high_hybrid_z = HybridSearchResult(
        chunk_id="c_z",
        document="d2",
        metadata={"file_path": "b.py", "start_line": 10, "chunk_index": 0},
        dense_score=0.8,
        dense_distance=0.2,
        bm25_score=0.0,
        bm25_raw_score=0.0,
        hybrid_score=0.05,
        distance=0.95,
        rrf_rank=2,
    )
    c_high_hybrid_a = HybridSearchResult(
        chunk_id="c_a",
        document="d1",
        metadata={"file_path": "a.py", "start_line": 10, "chunk_index": 0},
        dense_score=0.8,
        dense_distance=0.2,
        bm25_score=0.0,
        bm25_raw_score=0.0,
        hybrid_score=0.05,
        distance=0.95,
        rrf_rank=1,
    )

    reranker = LocalRerankerService()
    out = reranker.rerank("query", [c_low_hybrid, c_high_hybrid_a, c_high_hybrid_z])
    assert [r.chunk_id for r in out] == ["c_a", "c_z", "c_low"]
    assert all(0.0 <= r.distance <= 1.0 for r in out)

    # Check extreme logits remain finite and strictly bounded
    assert logit_to_monotonic_distance(1000.0) == 0.0
    assert logit_to_monotonic_distance(-1000.0) == 1.0
    assert logit_to_monotonic_distance(float("nan")) == 1.0
    assert 0.0 < logit_to_monotonic_distance(50.0) < logit_to_monotonic_distance(0.0)
    assert math.isfinite(logit_to_monotonic_distance(0.0))


@pytest.mark.parametrize(
    ("failure_mode",),
    [
        ("load_error",),
        ("predict_error",),
        ("count_mismatch",),
        ("nan_score",),
    ],
)
def test_failure_fallback_preserves_rrf_order_and_logs_warning(
    monkeypatch, caplog, failure_mode
):
    if failure_mode == "load_error":
        monkeypatch.setattr(
            reranker_service,
            "CrossEncoder",
            MagicMock(side_effect=OSError("Offline mode: weights not cached")),
        )
    else:
        fake_model = MagicMock()
        if failure_mode == "predict_error":
            fake_model.predict.side_effect = RuntimeError("OOM during inference")
        elif failure_mode == "count_mismatch":
            fake_model.predict.return_value = np.array([1.0], dtype=float)
        elif failure_mode == "nan_score":
            fake_model.predict.return_value = np.array([float("nan"), 0.5], dtype=float)
        monkeypatch.setattr(reranker_service, "CrossEncoder", MagicMock(return_value=fake_model))

    semantic = MagicMock()
    semantic.search.return_value = {
        "ids": [["c1", "c2"]],
        "documents": [["first", "second"]],
        "metadatas": [[{"file_path": "first.py"}, {"file_path": "second.py"}]],
        "distances": [[0.1, 0.4]],
    }
    bm25 = MagicMock()
    bm25.has_index.return_value = True
    bm25.search.return_value = [_bm25("c1", "first.py", 8.0), _bm25("c2", "second.py", 2.0)]

    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        reranker_enabled=True,
    )
    with caplog.at_level("WARNING"):
        res = hybrid.search_hybrid("acme/demo", "check fallback")

    assert [r.chunk_id for r in res] == ["c1", "c2"]
    assert res[0].rerank_score is None
    assert res[0].rrf_rank == 1
    assert any("falling back to original fused ranking" in rec.message for rec in caplog.records)


def test_rag_analysis_reranks_20_candidates_then_prunes_architecture_context(monkeypatch):
    fake_model = MagicMock()
    # Reverse raw logit preference across 20 chunks to confirm reranking executes across all 20
    fake_model.predict.side_effect = lambda pairs, **kw: np.array(
        [float(i) for i in range(len(pairs))],
        dtype=float,
    )
    monkeypatch.setattr(reranker_service, "CrossEncoder", MagicMock(return_value=fake_model))

    dense_hits = [
        _dense(f"c{i}", f"src/mod_{i:02d}.py", 0.05 + i * 0.01, doc=f"def fn_{i}(): return {i}")
        for i in range(25)
    ]
    bm25_hits = [
        _bm25(f"c{i}", f"src/mod_{i:02d}.py", 25.0 - i, doc=f"def fn_{i}(): return {i}")
        for i in range(25)
    ]

    semantic = MagicMock()
    semantic.search.return_value = {
        "ids": [[h.chunk_id for h in dense_hits]],
        "documents": [[h.document for h in dense_hits]],
        "metadatas": [[h.metadata for h in dense_hits]],
        "distances": [[h.distance for h in dense_hits]],
    }
    bm25 = MagicMock()
    bm25.has_index.return_value = True
    bm25.search.return_value = bm25_hits

    # Even if reranker_candidate_count is smaller (e.g., 10),
    # ANALYSIS_INTENTS requesting 20 must send 20 candidates to the reranker.
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        reranker_enabled=True,
        reranker_candidate_count=10,
    )
    rag = RAGService(search_service=hybrid)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Architecture uses modular services."

    res = rag.ask("acme/demo", "Explain the complete architecture of this project")
    fake_model.predict.assert_called_once()
    reranked_pairs = fake_model.predict.call_args.args[0]
    assert len(reranked_pairs) == 20

    assert res["context_used"] == 10
    assert len(res["sources"]) == 10
    assert [source["file_path"] for source in res["sources"]] == [
        f"src/mod_{index:02d}.py" for index in range(19, 9, -1)
    ]


def test_repo_isolation_and_api_search_and_chat_with_reranker(tmp_path, monkeypatch):
    import uuid

    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.api.v1 import chat as chat_api
    from app.api.v1 import search as search_api
    from app.core.auth import create_user_identity_assertion
    from app.core.config import settings
    from app.core.database import Base, get_db
    from app.main import app
    from app.models.connected_repository import ConnectedRepository
    from app.models.user import User

    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_dummy_384_model()),
    )

    def _rerank_score(pairs, **kw):
        out = []
        for _, doc in pairs:
            out.append(5.0 if "verify_alice_token" in doc else -1.0)
        return np.array(out, dtype=float)

    fake_ce = MagicMock()
    fake_ce.predict.side_effect = _rerank_score
    monkeypatch.setattr(reranker_service, "CrossEncoder", MagicMock(return_value=fake_ce))

    repo_a = tmp_path / "alice" / "repo"
    (repo_a / "auth.py").parent.mkdir(parents=True, exist_ok=True)
    (repo_a / "auth.py").write_text(
        "def verify_alice_token(tok: str) -> bool:\n    return tok.startswith('alice')\n",
        encoding="utf-8",
    )
    (repo_a / "notes.py").write_text("# general auth documentation note\n", encoding="utf-8")

    repo_b = tmp_path / "bob" / "repo"
    (repo_b / "auth.py").parent.mkdir(parents=True, exist_ok=True)
    (repo_b / "auth.py").write_text(
        "def verify_bob_token(tok: str) -> bool:\n    return tok.startswith('bob')\n",
        encoding="utf-8",
    )

    chroma = ChromaService(
        collection_name="test_phase2c3_api_iso",
        upsert_batch_size=8,
        client=chromadb.EphemeralClient(),
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(),
        embedding_service=LocalEmbeddingService(batch_size=8),
        chroma_service=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo_a), repository_id="alice/repo")
    indexer.index_repository(str(repo_b), repository_id="bob/repo")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = LocalEmbeddingService(batch_size=8)
    semantic.chroma = chroma
    hybrid_rerank = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        reranker_enabled=True,
    )
    rag_svc = RAGService(search_service=hybrid_rerank)
    rag_svc.llm_service = MagicMock()
    rag_svc.llm_service.generate_answer.return_value = (
        "Alice token verification checks prefix alice."
    )

    monkeypatch.setattr(search_api, "service", hybrid_rerank)
    monkeypatch.setattr(chat_api, "rag_service", rag_svc)
    monkeypatch.setattr("app.main.init_db", lambda: None)

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    alice = User(github_user_id="alice-user", github_username="alice")
    bob = User(github_user_id="bob-user", github_username="bob")
    db.add_all([alice, bob])
    db.flush()
    db.add_all(
        [
            ConnectedRepository(
                id=uuid.uuid4(),
                user_id=alice.id,
                github_repo_id=92001,
                name="repo",
                full_name="alice/repo",
                is_private=True,
                default_branch="main",
                html_url="https://github.com/alice/repo",
            ),
            ConnectedRepository(
                id=uuid.uuid4(),
                user_id=bob.id,
                github_repo_id=92002,
                name="repo",
                full_name="bob/repo",
                is_private=True,
                default_branch="main",
                html_url="https://github.com/bob/repo",
            ),
        ]
    )
    db.commit()
    internal_secret = "reranker-api-internal-secret"
    assertion_secret = "reranker-api-assertion-secret"
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", internal_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    assertion = create_user_identity_assertion("alice-user", secret=assertion_secret)
    headers = {
        "Authorization": f"Bearer {internal_secret}",
        "X-User-Identity-Assertion": assertion,
    }
    try:
        with TestClient(app) as client:
            s_res = client.post(
                "/api/v1/search",
                headers=headers,
                json={"repository_name": "alice/repo", "query": "auth"},
            )
            assert s_res.status_code == 200
            items = s_res.json()["results"]
            assert items
            assert items[0]["file_path"] == "auth.py"
            assert "verify_alice_token" in items[0]["content"]
            assert all("verify_bob_token" not in it["content"] for it in items)
            assert [it["distance"] for it in items] == sorted(it["distance"] for it in items)

            c_res = client.post(
                "/api/v1/chat",
                headers=headers,
                json={
                    "repository_name": "alice/repo",
                    "question": "How does verify_alice_token work?",
                },
            )
            assert c_res.status_code == 200
            body = c_res.json()
            assert body["answer"] == "Alice token verification checks prefix alice."
            assert body["sources"][0]["file_path"] == "auth.py"
    finally:
        app.dependency_overrides.clear()
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
