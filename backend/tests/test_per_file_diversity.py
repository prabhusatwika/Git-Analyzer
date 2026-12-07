import uuid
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
from app.services.search.bm25_service import BM25IndexService, BM25SearchHit
from app.services.search.hybrid_search_service import (
    DenseSearchHit,
    HybridSearchResult,
    HybridSearchService,
    apply_per_file_diversity_cap,
    dense_distance_to_similarity,
    fuse_rrf_candidates,
)
from app.services.search.query_expansion import has_exact_symbol_or_file_reference
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _dense(
    chunk_id: str,
    file_path: str,
    distance: float,
    *,
    doc: str = "",
    start_line: int = 1,
    chunk_index: int = 0,
    repo_id: str = "acme/demo",
) -> DenseSearchHit:
    return DenseSearchHit(
        chunk_id=chunk_id,
        document=doc or f"code in {file_path} #{chunk_index}",
        metadata={
            "file_path": file_path,
            "start_line": start_line,
            "chunk_index": chunk_index,
            "language": "python",
            "symbol_name": f"sym_{chunk_id}",
            "repository_id": repo_id,
        },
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
    chunk_index: int = 0,
    repo_id: str = "acme/demo",
) -> BM25SearchHit:
    return BM25SearchHit(
        chunk_id=chunk_id,
        document=doc or f"code in {file_path} #{chunk_index}",
        metadata={
            "file_path": file_path,
            "start_line": start_line,
            "chunk_index": chunk_index,
            "language": "python",
            "symbol_name": f"sym_{chunk_id}",
            "repository_id": repo_id,
        },
        score=score,
    )


def _domain_384_encoder():
    def _encode(texts, batch_size=None, normalize_embeddings=True):
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for text in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            low = text.lower()
            if "authentication" in low or "auth" in low or "oauth" in low or "session" in low:
                vec[0] = 1.0
            else:
                vec[(len(low) % 40) + 10] = 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        arr = np.array(rows, dtype=float)
        return arr[0] if is_single else arr

    fake_model = MagicMock()
    fake_model.encode.side_effect = _encode
    return fake_model


def test_stage2_settings_defaults_and_validation():
    defaults = Settings()
    assert defaults.HYBRID_MAX_CHUNKS_PER_FILE == 2
    assert defaults.BM25_QUERY_EXPANSION_ENABLED is False
    assert defaults.RERANKER_ENABLED is False

    with pytest.raises(ValidationError):
        Settings(HYBRID_MAX_CHUNKS_PER_FILE=0)
    with pytest.raises(ValidationError):
        Settings(HYBRID_MAX_CHUNKS_PER_FILE=-2)
    with pytest.raises(ValidationError):
        Settings(HYBRID_MAX_CHUNKS_PER_FILE=True)

    with pytest.raises(ValueError, match="max_chunks_per_file"):
        HybridSearchService(
            semantic_search=MagicMock(),
            bm25_service=MagicMock(),
            max_chunks_per_file=0,
        )
    with pytest.raises(ValueError, match="max_chunks_per_file"):
        HybridSearchService(
            semantic_search=MagicMock(),
            bm25_service=MagicMock(),
            max_chunks_per_file=False,
        )


def test_apply_per_file_diversity_cap_backfill_and_score_preservation():
    candidates = [
        HybridSearchResult(
            chunk_id="a1",
            document="auth chunk 1",
            metadata={"file_path": "auth/config.py", "repository_id": "acme/demo", "start_line": 1},
            dense_score=0.9,
            dense_distance=0.1,
            bm25_score=1.0,
            bm25_raw_score=8.0,
            hybrid_score=0.0328,
            distance=0.9672,
            sources=("dense", "bm25"),
            dense_rank=1,
            bm25_rank=1,
            rrf_rank=1,
        ),
        HybridSearchResult(
            chunk_id="a2",
            document="auth chunk 2",
            metadata={
                "file_path": "auth/config.py",
                "repository_id": "acme/demo",
                "start_line": 20,
            },
            dense_score=0.85,
            dense_distance=0.15,
            bm25_score=0.9,
            bm25_raw_score=7.2,
            hybrid_score=0.0322,
            distance=0.9678,
            sources=("dense", "bm25"),
            dense_rank=2,
            bm25_rank=2,
            rrf_rank=2,
        ),
        HybridSearchResult(
            chunk_id="a3",
            document="auth chunk 3",
            metadata={
                "file_path": "auth/config.py",
                "repository_id": "acme/demo",
                "start_line": 40,
            },
            dense_score=0.8,
            dense_distance=0.2,
            bm25_score=0.8,
            bm25_raw_score=6.4,
            hybrid_score=0.0317,
            distance=0.9683,
            sources=("dense", "bm25"),
            dense_rank=3,
            bm25_rank=3,
            rrf_rank=3,
        ),
        HybridSearchResult(
            chunk_id="b1",
            document="callbacks chunk 1",
            metadata={
                "file_path": "auth/callbacks.py",
                "repository_id": "acme/demo",
                "start_line": 5,
            },
            dense_score=0.75,
            dense_distance=0.25,
            bm25_score=0.7,
            bm25_raw_score=5.6,
            hybrid_score=0.0312,
            distance=0.9688,
            sources=("dense", "bm25"),
            dense_rank=4,
            bm25_rank=4,
            rrf_rank=4,
        ),
        HybridSearchResult(
            chunk_id="a4",
            document="auth chunk 4",
            metadata={
                "file_path": "auth/config.py",
                "repository_id": "acme/demo",
                "start_line": 60,
            },
            dense_score=0.7,
            dense_distance=0.3,
            bm25_score=0.6,
            bm25_raw_score=4.8,
            hybrid_score=0.0307,
            distance=0.9693,
            sources=("dense", "bm25"),
            dense_rank=5,
            bm25_rank=5,
            rrf_rank=5,
        ),
    ]

    # When fewer unique files exist than top_k=5, Pass 1 takes a1, a2, b1,
    # and Pass 2 softly backfills overflow a3, a4 in exact rank order.
    capped = apply_per_file_diversity_cap(candidates, max_chunks_per_file=2, top_k=5)
    assert [c.chunk_id for c in capped] == ["a1", "a2", "b1", "a3", "a4"]

    # Original scores, ranks, and metadata remain completely unmutated
    assert [c.hybrid_score for c in capped] == [0.0328, 0.0322, 0.0312, 0.0317, 0.0307]
    assert [c.rrf_rank for c in capped] == [1, 2, 4, 3, 5]
    assert capped[2].metadata["start_line"] == 5

    # Deterministic repeatability
    assert apply_per_file_diversity_cap(candidates, max_chunks_per_file=2, top_k=5) == capped


def test_search_hybrid_opt_in_expands_pool_only_when_enabled_and_preserves_default():
    # 6 chunks from dominant file `auth/config.py`, plus 2 distinct files pushed past top_k=5
    dense_hits = [
        _dense(
            f"dom_{i}",
            "auth/config.py",
            0.05 + i * 0.02,
            start_line=10 * (i + 1),
            chunk_index=i,
        )
        for i in range(6)
    ] + [
        _dense("other_1", "auth/callbacks.py", 0.30, start_line=1),
        _dense("other_2", "auth/session.py", 0.35, start_line=1),
    ]
    bm25_hits = [
        _bm25(f"dom_{i}", "auth/config.py", 10.0 - i, start_line=10 * (i + 1), chunk_index=i)
        for i in range(6)
    ] + [
        _bm25("other_1", "auth/callbacks.py", 3.0, start_line=1),
        _bm25("other_2", "auth/session.py", 2.0, start_line=1),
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
        bm25_top_k=10,
        dense_top_k=10,
        hybrid_top_k=5,
    )

    # 1. Default behavior (apply_file_diversity=False) stays identical to baseline RRF
    expected_baseline = fuse_rrf_candidates(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        rrf_k=60,
        top_k=5,
    )
    default_results = hybrid.search_hybrid("acme/demo", "How does authentication work?", top_k=5)
    assert default_results == expected_baseline
    assert [r.chunk_id for r in default_results] == ["dom_0", "dom_1", "dom_2", "dom_3", "dom_4"]

    default_payload = hybrid.search("acme/demo", "How does authentication work?", n_results=5)
    assert default_payload["ids"] == [["dom_0", "dom_1", "dom_2", "dom_3", "dom_4"]]

    # 2. Explicitly opt-in (`apply_file_diversity=True`) on NL query: expands fusion pool
    #    and caps `auth/config.py` at 2, promoting `callbacks.py` & `session.py` from rank 7-8
    diverse_results = hybrid.search_hybrid(
        "acme/demo",
        "How does authentication work?",
        top_k=5,
        apply_file_diversity=True,
        max_chunks_per_file=2,
    )
    assert [r.chunk_id for r in diverse_results] == [
        "dom_0",
        "dom_1",
        "other_1",
        "other_2",
        "dom_2",
    ]
    # Exact RRF scores and original 1-based fused ranks preserved
    full_fused = {
        r.chunk_id: r
        for r in fuse_rrf_candidates(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            rrf_k=60,
            top_k=20,
        )
    }
    for item in diverse_results:
        assert item == full_fused[item.chunk_id]

    # 3. Weighted fusion works cleanly too and preserves weighted scores
    diverse_weighted = hybrid.search_hybrid(
        "acme/demo",
        "How does authentication work?",
        top_k=5,
        fusion_method="weighted",
        apply_file_diversity=True,
    )
    assert [r.chunk_id for r in diverse_weighted][:4] == ["dom_0", "dom_1", "other_1", "other_2"]

    # 4. Exact-symbol & explicit-file queries bypass diversity even when apply_file_diversity=True
    for bypass_query in (
        "Show me generate_query_embedding",
        "Explain IndexingBatchError",
        "Inspect getUserProfile",
        "Where is ChromaService.upsert_embeddings called?",
        "Explain auth/config.py",
        "Where is `auth_config` defined?",
    ):
        bypassed = hybrid.search_hybrid(
            "acme/demo",
            bypass_query,
            top_k=5,
            apply_file_diversity=True,
        )
        assert [r.chunk_id for r in bypassed] == ["dom_0", "dom_1", "dom_2", "dom_3", "dom_4"], (
            bypass_query
        )


def test_search_hybrid_reranker_enabled_bypasses_diversity(monkeypatch):
    from app.services.search import reranker_service

    fake_model = MagicMock()
    # Intentionally score 4 chunks from dominant file highest
    fake_model.predict.side_effect = lambda pairs, **kw: np.array(
        [10.0 - idx if "dom_" in doc else -5.0 for idx, (_, doc) in enumerate(pairs)],
        dtype=float,
    )
    monkeypatch.setattr(reranker_service, "CrossEncoder", MagicMock(return_value=fake_model))

    dense_hits = [
        _dense(f"dom_{i}", "dom.py", 0.1 + i * 0.05, doc=f"dom_{i} body")
        for i in range(4)
    ] + [_dense("other", "other.py", 0.5, doc="other body")]
    bm25_hits = [
        _bm25(f"dom_{i}", "dom.py", 10.0 - i, doc=f"dom_{i} body")
        for i in range(4)
    ] + [_bm25("other", "other.py", 1.0, doc="other body")]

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
        reranker_candidate_count=5,
    )
    res_off = hybrid.search_hybrid("acme/demo", "How does auth work?", top_k=4)
    res_on = hybrid.search_hybrid(
        "acme/demo",
        "How does auth work?",
        top_k=4,
        apply_file_diversity=True,
    )
    assert res_off == res_on
    assert [r.chunk_id for r in res_on] == ["dom_0", "dom_1", "dom_2", "dom_3"]


def test_rag_api_search_default_unchanged_and_repo_isolation_end_to_end(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.api.v1 import search as search_api
    from app.core.auth import create_user_identity_assertion
    from app.core.database import Base, get_db
    from app.main import app
    from app.models.connected_repository import ConnectedRepository
    from app.models.user import User

    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_domain_384_encoder()),
    )

    repo_alice = tmp_path / "alice_repo"
    # Dominant auth file with 4 distinct function chunks about authentication
    dominant_auth = "\n\n".join(
        f"def alice_auth_step_{i}(token: str) -> bool:\n"
        f"    # authentication oauth session verification step {i}\n"
        f"    return bool(token)\n"
        for i in range(4)
    )
    _write(repo_alice / "backend/auth_config.py", dominant_auth)
    # Relevant secondary file with moderate overlap that diversity promotes into top_k=4
    _write(
        repo_alice / "backend/auth_callbacks.py",
        "def verify_callback(session_id: str) -> str:\n"
        "    # session callback handler\n"
        "    return session_id\n",
    )
    _write(
        repo_alice / "backend/auth_routes.py",
        "def login_endpoint() -> str:\n"
        "    # oauth login endpoint\n"
        "    return 'ok'\n",
    )

    repo_bob = tmp_path / "bob_repo"
    _write(
        repo_bob / "backend/auth_config.py",
        "def bob_only_secret_auth():\n"
        "    # bob authentication handler\n"
        "    return 'bob_secret'\n",
    )

    chroma = ChromaService(
        collection_name="test_stage2_diversity_iso",
        upsert_batch_size=16,
        client=chromadb.EphemeralClient(),
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    emb = LocalEmbeddingService(batch_size=8)
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(max_chars=140, min_chars=30, overlap_chars=0),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo_alice), repository_id="alice/app")
    indexer.index_repository(str(repo_bob), repository_id="bob/app")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        hybrid_top_k=4,
    )
    assert hybrid.bm25_query_expansion_enabled is None
    assert settings.BM25_QUERY_EXPANSION_ENABLED is False

    # Check direct default hybrid.search() is uncapped (> 2 chunks from dominant file)
    default_search = hybrid.search(
        "alice/app",
        "How does authentication and oauth session handling work?",
        n_results=4,
    )
    default_paths = [m["file_path"] for m in default_search["metadatas"][0]]
    assert default_paths.count("backend/auth_config.py") >= 3

    # Check POST /api/v1/search remains completely unchanged (uncapped by default)
    monkeypatch.setattr(search_api, "service", hybrid)
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    user = User(github_user_id="alice-user", github_username="alice")
    db.add(user)
    db.flush()
    db.add(
        ConnectedRepository(
            id=uuid.uuid4(),
            user_id=user.id,
            github_repo_id=91001,
            name="app",
            full_name="alice/app",
            is_private=True,
            default_branch="main",
            html_url="https://github.com/alice/app",
        )
    )
    db.commit()
    internal_secret = "per-file-internal-secret"
    assertion_secret = "per-file-assertion-secret"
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
            api_res = client.post(
                "/api/v1/search",
                headers=headers,
                json={
                    "repository_name": "alice/app",
                    "query": "How does authentication and oauth session handling work?",
                },
            )
            assert api_res.status_code == 200
            api_items = api_res.json()["results"]
            assert len(api_items) == 4
            assert [it["file_path"] for it in api_items] == default_paths
            assert all("bob_secret" not in it["content"] for it in api_items)
    finally:
        app.dependency_overrides.clear()
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()

    # Check RAGService.ask() with real HybridSearchService:
    monkeypatch.setattr(settings, "HYBRID_TOP_K", 4)
    observed_calls: list[tuple[str, bool]] = []
    orig_search_hybrid = hybrid.search_hybrid

    def _spy_search_hybrid(*args, **kwargs):
        q = kwargs.get("query") if "query" in kwargs else args[1]
        observed_calls.append((q, bool(kwargs.get("apply_file_diversity", False))))
        return orig_search_hybrid(*args, **kwargs)

    monkeypatch.setattr(hybrid, "search_hybrid", _spy_search_hybrid)

    rag = RAGService(search_service=hybrid, profile_service=profiles)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Grounded answer."

    # 1. General NL query enables diversity cap=2 and enforces strict repo isolation
    nl_res = rag.ask("alice/app", "How are callback handlers organized in the application?")
    assert observed_calls == [("How are callback handlers organized in the application?", True)]
    assert nl_res["context_used"] == 4
    nl_prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "bob_secret" not in nl_prompt
    nl_source_paths = {s["file_path"] for s in nl_res["sources"]}
    assert "backend/auth_config.py" in nl_source_paths
    assert len(nl_source_paths) >= 2

    # 2. Exact-symbol query bypasses diversity so chunks from the defining file are not capped
    observed_calls.clear()
    sym_res = rag.ask("alice/app", "Show me alice_auth_step_2")
    assert observed_calls == [("Show me alice_auth_step_2", False)]
    assert sym_res["context_used"] >= 1

    # 3. Single-file & multi-file targeted retrieval bypass search_hybrid diversity
    observed_calls.clear()
    single_res = rag.ask("alice/app", "Explain backend/auth_config.py")
    assert single_res["context_used"] >= 3
    assert observed_calls == []

    multi_res = rag.ask(
        "alice/app",
        "Compare backend/auth_config.py and backend/auth_callbacks.py",
    )
    assert {s["file_path"] for s in multi_res["sources"]} == {
        "backend/auth_config.py",
        "backend/auth_callbacks.py",
    }
    assert observed_calls == []


def test_apply_per_file_diversity_cap_edge_cases():
    def _res(chunk_id: str, file_path: str, *, repo_id: str = "acme/demo") -> HybridSearchResult:
        meta = {"repository_id": repo_id}
        if file_path is not None:
            meta["file_path"] = file_path
        return HybridSearchResult(
            chunk_id=chunk_id,
            document=f"doc {chunk_id}",
            metadata=meta,
            dense_score=0.8,
            dense_distance=0.2,
            bm25_score=0.8,
            bm25_raw_score=5.0,
            hybrid_score=0.03,
            distance=0.97,
            sources=("dense", "bm25"),
        )

    # 1. Empty file_path chunks must never collapse into a single cap bucket
    empty_fp_items = [_res("e1", ""), _res("e2", ""), _res("e3", "")]
    assert [
        r.chunk_id
        for r in apply_per_file_diversity_cap(empty_fp_items, max_chunks_per_file=1, top_k=3)
    ] == ["e1", "e2", "e3"]

    # 2. Same file_path across different repositories remains isolated
    cross_repo_items = [
        _res("a1", "auth/config.py", repo_id="alice/app"),
        _res("a2", "auth/config.py", repo_id="alice/app"),
        _res("b1", "auth/config.py", repo_id="bob/app"),
        _res("b2", "auth/config.py", repo_id="bob/app"),
        _res("c1", "auth/other.py", repo_id="alice/app"),
    ]
    assert [
        r.chunk_id
        for r in apply_per_file_diversity_cap(cross_repo_items, max_chunks_per_file=2, top_k=5)
    ] == ["a1", "a2", "b1", "b2", "c1"]

    # 3. Windows/POSIX and leading `./` or case path differences normalize to the same bucket
    norm_items = [
        _res("w1", r"Auth\Config.py"),
        _res("w2", "./auth/config.py"),
        _res("w3", "auth//config.py"),
        _res("o1", "auth/routes.py"),
    ]
    assert [
        r.chunk_id
        for r in apply_per_file_diversity_cap(norm_items, max_chunks_per_file=2, top_k=3)
    ] == ["w1", "w2", "o1"]

    # 4. top_k=0, empty candidate list, and disabled cap (max_chunks_per_file=None)
    assert apply_per_file_diversity_cap(norm_items, max_chunks_per_file=2, top_k=0) == []
    assert apply_per_file_diversity_cap([], max_chunks_per_file=2, top_k=5) == []
    assert [
        r.chunk_id
        for r in apply_per_file_diversity_cap(norm_items, max_chunks_per_file=None, top_k=3)
    ] == ["w1", "w2", "w3"]


def test_bare_function_calls_bypass_diversity_without_nl_false_positives():
    # Direct function calls must register as code references while ordinary NL parens/plurals do not
    for fn_query in (
        "ask()",
        "Where is ask() called?",
        "Explain search_hybrid()",
        "Where is generate_embeddings() invoked?",
        "What does render(props) return?",
    ):
        assert has_exact_symbol_or_file_reference(fn_query) is not None, fn_query

    for nl_query in (
        "What file(s) handle login?",
        "How does authentication (session) work?",
        "How are repository files filtered (if at all)?",
    ):
        assert has_exact_symbol_or_file_reference(nl_query) is None, nl_query

    dense_hits = [
        _dense(
            f"dom_{i}",
            "auth/config.py",
            0.05 + i * 0.02,
            start_line=10 * (i + 1),
            chunk_index=i,
        )
        for i in range(4)
    ] + [_dense("other_1", "auth/callbacks.py", 0.30, start_line=1)]
    bm25_hits = [
        _bm25(f"dom_{i}", "auth/config.py", 10.0 - i, start_line=10 * (i + 1), chunk_index=i)
        for i in range(4)
    ] + [_bm25("other_1", "auth/callbacks.py", 2.0, start_line=1)]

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
        bm25_top_k=10,
        dense_top_k=10,
        hybrid_top_k=4,
    )

    for fn_query in (
        "ask()",
        "Where is search_hybrid() called?",
        "How does generate_embeddings() work?",
    ):
        direct_bypass = hybrid.search_hybrid(
            "acme/demo",
            fn_query,
            top_k=4,
            apply_file_diversity=True,
        )
        assert [r.chunk_id for r in direct_bypass] == ["dom_0", "dom_1", "dom_2", "dom_3"], (
            fn_query
        )


def test_rag_analysis_intents_bypass_diversity_with_and_without_resolved_files(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_domain_384_encoder()),
    )

    repo = tmp_path / "demo_repo"
    dominant_auth = "\n\n".join(
        f"def auth_step_{i}(token: str) -> bool:\n"
        f"    # authentication oauth session step {i}\n"
        f"    return bool(token)\n"
        for i in range(4)
    )
    _write(repo / "backend/auth_config.py", dominant_auth)
    _write(
        repo / "backend/auth_callbacks.py",
        "def verify_callback(session_id: str) -> str:\n"
        "    # session callback\n"
        "    return session_id\n",
    )

    chroma = ChromaService(
        collection_name="test_stage2_analysis_bypass",
        upsert_batch_size=16,
        client=chromadb.EphemeralClient(),
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    profiles = RepositoryProfileService(storage_dir=tmp_path / "profiles")

    emb = LocalEmbeddingService(batch_size=8)
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(max_chars=140, min_chars=30, overlap_chars=0),
        embedding_service=emb,
        chroma_service=chroma,
        profile_service=profiles,
        bm25_service=bm25,
    )
    indexer.index_repository(str(repo), repository_id="acme/demo")

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = emb
    semantic.chroma = chroma
    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        hybrid_top_k=4,
    )

    observed_calls: list[tuple[str, bool]] = []
    orig_search_hybrid = hybrid.search_hybrid

    def _spy_search_hybrid(*args, **kwargs):
        q = kwargs.get("query") if "query" in kwargs else args[1]
        observed_calls.append((q, bool(kwargs.get("apply_file_diversity", False))))
        return orig_search_hybrid(*args, **kwargs)

    monkeypatch.setattr(hybrid, "search_hybrid", _spy_search_hybrid)

    rag = RAGService(search_service=hybrid, profile_service=profiles)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Grounded analysis."

    # 1. Analysis query WITHOUT resolved files (e.g. "technology", "architecture") must bypass
    observed_calls.clear()
    tech_res = rag.ask("acme/demo", "What technologies does this project use?")
    assert observed_calls == [("What technologies does this project use?", False)]
    assert tech_res["context_used"] >= 1

    observed_calls.clear()
    arch_res = rag.ask("acme/demo", "Explain the system architecture")
    assert observed_calls == [("Explain the system architecture", False)]
    assert arch_res["context_used"] >= 1

    # 2. Analysis query WITH resolved files also uses apply_file_diversity=False
    observed_calls.clear()
    file_arch_res = rag.ask(
        "acme/demo",
        "Explain the system architecture of backend/auth_config.py",
    )
    assert observed_calls == [
        ("Explain the system architecture of backend/auth_config.py", False)
    ]
    assert file_arch_res["context_used"] >= 1
