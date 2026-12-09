from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.services.chunking.chunk_service import ChunkService
from app.services.embeddings import local_embedding_service
from app.services.embeddings.local_embedding_service import (
    DEFAULT_BGE_QUERY_PREFIX,
    DEFAULT_EMBEDDING_DIMENSION,
    LocalEmbeddingService,
)
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.indexing.repository_indexing_service import (
    IndexingBatchError,
    RepositoryIndexingService,
)
from app.services.rag.rag_service import RAGService
from app.services.search.bm25_service import BM25IndexService, BM25SearchHit
from app.services.search.hybrid_search_service import (
    DenseSearchHit,
    HybridSearchService,
    dense_distance_to_similarity,
    fuse_weighted_candidates,
)
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


@pytest.fixture(autouse=True)
def reset_embedding_cache(monkeypatch):
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    yield


def _write(path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _keyword_aware_384_model():
    """
    Deterministic fake encoder mapping broad conceptual cues to orthogonal axes
    so tests can control dense vs lexical overlap cleanly without downloading weights.
    """

    def _encode(texts, batch_size=None, normalize_embeddings=True):
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for text in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            low = text.lower()
            if "semantic" in low or "authentication flow" in low or "login" in low:
                vec[0] += 1.0
            if "alice" in low:
                vec[1] += 1.0
            if "bob" in low:
                vec[2] += 1.0
            if float(np.linalg.norm(vec)) == 0.0:
                vec[(len(low) % 50) + 10] = 1.0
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


def test_hybrid_search_settings_defaults_and_validation():
    defaults = Settings()
    assert defaults.BM25_STORAGE_DIR == "storage/bm25"
    assert defaults.BM25_TOP_K == 20
    assert defaults.DENSE_TOP_K == 20
    assert defaults.HYBRID_TOP_K == 12
    assert defaults.BM25_WEIGHT == pytest.approx(0.4)
    assert defaults.DENSE_WEIGHT == pytest.approx(0.6)

    with pytest.raises(ValidationError):
        Settings(BM25_TOP_K=0)
    with pytest.raises(ValidationError):
        Settings(DENSE_TOP_K=-1)
    with pytest.raises(ValidationError):
        Settings(HYBRID_TOP_K=0)
    with pytest.raises(ValidationError):
        Settings(BM25_WEIGHT=-0.1)
    with pytest.raises(ValidationError):
        Settings(BM25_WEIGHT=0.0, DENSE_WEIGHT=0.0)

    with pytest.raises(ValueError, match="cannot both be zero"):
        HybridSearchService(
            semantic_search=MagicMock(),
            bm25_service=MagicMock(),
            bm25_weight=0.0,
            dense_weight=0.0,
        )


def test_fusion_combines_deduplicates_weights_and_orders_deterministically():
    dense_hits = [
        DenseSearchHit(
            chunk_id="chunk_both",
            document="def authenticate_user(): pass",
            metadata={
                "file_path": "auth.py",
                "language": "python",
                "start_line": 10,
                "chunk_index": 0,
            },
            distance=0.25,
            similarity=dense_distance_to_similarity(0.25),  # 0.8
        ),
        DenseSearchHit(
            chunk_id="chunk_dense_only",
            document="semantic summary doc",
            metadata={
                "file_path": "docs.md",
                "language": "markdown",
                "start_line": 1,
                "chunk_index": 0,
            },
            distance=0.10,
            similarity=dense_distance_to_similarity(0.10),  # ~0.90909
        ),
    ]
    bm25_hits = [
        BM25SearchHit(
            chunk_id="chunk_both",
            document="def authenticate_user(): pass",
            metadata={
                "file_path": "auth.py",
                "language": "python",
                "start_line": 10,
                "chunk_index": 0,
            },
            score=4.0,
        ),
        BM25SearchHit(
            chunk_id="chunk_bm25_only",
            document="ERROR_E42_TIMEOUT = 30",
            metadata={
                "file_path": "errors.py",
                "language": "python",
                "start_line": 3,
                "chunk_index": 0,
            },
            score=2.0,
        ),
    ]

    # Default weights: dense=0.6, bm25=0.4 -> chunk_both wins (0.6*0.8 + 0.4*1.0 = 0.88)
    results = fuse_weighted_candidates(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        dense_weight=0.6,
        bm25_weight=0.4,
        top_k=10,
    )
    assert [r.chunk_id for r in results] == ["chunk_both", "chunk_dense_only", "chunk_bm25_only"]
    assert results[0].sources == ("dense", "bm25")
    assert results[0].hybrid_score == pytest.approx(0.6 * 0.8 + 0.4 * 1.0)
    assert results[0].distance == pytest.approx(1.0 - results[0].hybrid_score)
    assert results[1].sources == ("dense",)
    assert results[2].sources == ("bm25",)
    assert results[2].bm25_score == pytest.approx(0.5)

    # Flip weights heavily toward BM25 (0.85 BM25, 0.15 Dense):
    # chunk_bm25_only (0.85*0.5 = 0.425) now beats chunk_dense_only (0.15*0.909 = 0.136)
    bm25_heavy = fuse_weighted_candidates(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        dense_weight=0.15,
        bm25_weight=0.85,
        top_k=10,
    )
    assert [r.chunk_id for r in bm25_heavy] == ["chunk_both", "chunk_bm25_only", "chunk_dense_only"]

    # Deterministic tie breaking on equal scores + missing metadata robustness
    tied = fuse_weighted_candidates(
        dense_hits=[],
        bm25_hits=[
            BM25SearchHit(chunk_id="z_id", document="z", metadata={"file_path": "b.py"}, score=3.0),
            BM25SearchHit(chunk_id="a_id", document="a", metadata={"file_path": "a.py"}, score=3.0),
        ],
        dense_weight=0.5,
        bm25_weight=0.5,
        top_k=10,
    )
    assert [r.chunk_id for r in tied] == ["a_id", "z_id"]


@pytest.mark.parametrize(
    ("distance", "expected"),
    [
        (0.0, 1.0),
        (0.25, 0.8),
        (2.0, 1.0 / 3.0),
        (4.0, 0.2),
        (-0.01, 1.0),
        (-1.0, 1.0),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (float("-inf"), 0.0),
    ],
)
def test_dense_distance_to_similarity_boundary_values(distance: float, expected: float):
    assert dense_distance_to_similarity(distance) == pytest.approx(expected)


def test_fusion_deterministic_tie_breaking_by_line_index_and_chunk_id():
    # Equal hybrid_score, equal max(dense, bm25), equal file_path -> sort by start_line
    by_line = fuse_weighted_candidates(
        dense_hits=[],
        bm25_hits=[
            BM25SearchHit(
                chunk_id="c_line_20",
                document="line 20",
                metadata={"file_path": "same.py", "start_line": 20, "chunk_index": 0},
                score=2.0,
            ),
            BM25SearchHit(
                chunk_id="c_line_5",
                document="line 5",
                metadata={"file_path": "same.py", "start_line": 5, "chunk_index": 1},
                score=2.0,
            ),
        ],
        dense_weight=0.6,
        bm25_weight=0.4,
        top_k=10,
    )
    assert [r.chunk_id for r in by_line] == ["c_line_5", "c_line_20"]

    # Equal file_path and start_line -> sort by chunk_index
    by_chunk_index = fuse_weighted_candidates(
        dense_hits=[],
        bm25_hits=[
            BM25SearchHit(
                chunk_id="c_idx_2",
                document="idx 2",
                metadata={"file_path": "same.py", "start_line": 10, "chunk_index": 2},
                score=2.0,
            ),
            BM25SearchHit(
                chunk_id="c_idx_1",
                document="idx 1",
                metadata={"file_path": "same.py", "start_line": 10, "chunk_index": 1},
                score=2.0,
            ),
        ],
        dense_weight=0.6,
        bm25_weight=0.4,
        top_k=10,
    )
    assert [r.chunk_id for r in by_chunk_index] == ["c_idx_1", "c_idx_2"]

    # Equal file_path, start_line, and chunk_index -> sort by chunk_id
    by_chunk_id = fuse_weighted_candidates(
        dense_hits=[],
        bm25_hits=[
            BM25SearchHit(
                chunk_id="chunk_b",
                document="b",
                metadata={"file_path": "same.py", "start_line": 10, "chunk_index": 0},
                score=2.0,
            ),
            BM25SearchHit(
                chunk_id="chunk_a",
                document="a",
                metadata={"file_path": "same.py", "start_line": 10, "chunk_index": 0},
                score=2.0,
            ),
        ],
        dense_weight=0.6,
        bm25_weight=0.4,
        top_k=10,
    )
    assert [r.chunk_id for r in by_chunk_id] == ["chunk_a", "chunk_b"]


def test_fusion_deduplicates_when_dense_omits_ids():
    dense_without_ids = MagicMock()
    dense_without_ids.search.return_value = {
        "documents": [["def exact_fn(): pass"]],
        "metadatas": [
            [{"file_path": "mod.py", "start_line": 4, "chunk_index": 0, "language": "python"}]
        ],
        "distances": [[0.0]],
    }
    bm25_mock = MagicMock()
    bm25_mock.has_index.return_value = True
    bm25_mock.search.return_value = [
        BM25SearchHit(
            chunk_id="chunk_canon_1",
            document="def exact_fn(): pass",
            metadata={
                "file_path": "mod.py",
                "start_line": 4,
                "chunk_index": 0,
                "language": "python",
            },
            score=5.0,
        )
    ]

    hybrid = HybridSearchService(
        semantic_search=dense_without_ids,
        bm25_service=bm25_mock,
        dense_weight=0.5,
        bm25_weight=0.5,
        fusion_method="weighted",
    )
    res = hybrid.search_hybrid("acme/demo", "exact_fn")
    assert len(res) == 1
    assert res[0].chunk_id == "chunk_canon_1"
    assert res[0].sources == ("dense", "bm25")
    assert res[0].hybrid_score == pytest.approx(1.0)


def test_hybrid_search_end_to_end_dense_plus_bm25_and_repo_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_keyword_aware_384_model()),
    )

    repo_alice = tmp_path / "alice_ws" / "app"
    _write(
        repo_alice / "auth.py",
        "# handles user login and semantic authentication flow for alice\n"
        "def verify_session(token: str) -> bool:\n"
        "    return token.startswith('alice_')\n",
    )
    _write(
        repo_alice / "errors.py",
        "ERR_ALICE_QUOTA_991 = 'quota exceeded'\n"
        "def trigger_quota_check():\n"
        "    return ERR_ALICE_QUOTA_991\n",
    )

    repo_bob = tmp_path / "bob_ws" / "app"
    _write(
        repo_bob / "auth.py",
        "# handles user login and semantic authentication flow for bob\n"
        "def verify_session(token: str) -> bool:\n"
        "    return token.startswith('bob_')\n",
    )
    _write(
        repo_bob / "bob_only.py",
        "ERR_BOB_INTERNAL_777 = 'bob failure'\n",
    )

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2c1_hybrid_iso",
        upsert_batch_size=8,
        client=client,
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    indexer = RepositoryIndexingService(
        chunk_service=ChunkService(),
        embedding_service=LocalEmbeddingService(batch_size=8),
        chroma_service=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=bm25,
    )

    res_a = indexer.index_repository(str(repo_alice), repository_id="alice/app")
    res_b = indexer.index_repository(str(repo_bob), repository_id="bob/app")
    assert res_a["bm25_indexed"] == res_a["stored"] >= 2
    assert res_b["bm25_indexed"] == res_b["stored"] >= 2

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = LocalEmbeddingService(batch_size=8)
    semantic.chroma = chroma

    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        bm25_top_k=5,
        dense_top_k=5,
        hybrid_top_k=5,
    )

    # 1. Exact identifier search finds errors.py via BM25 cleanly without leaking bob
    exact_hits = hybrid.search_hybrid("alice/app", "ERR_ALICE_QUOTA_991")
    assert exact_hits
    assert exact_hits[0].metadata["file_path"] == "errors.py"
    assert "bm25" in exact_hits[0].sources
    assert all(h.metadata["repository_id"] == "alice/app" for h in exact_hits)

    # 2. Semantic/conceptual search ranks auth.py at #1 for alice without bleeding bob
    semantic_hits = hybrid.search_hybrid("alice/app", "user login authentication flow")
    assert semantic_hits
    assert semantic_hits[0].metadata["file_path"] == "auth.py"
    assert all(h.metadata["repository_id"] == "alice/app" for h in semantic_hits)

    # 3. Querying bob-only symbol inside alice returns nothing from bob
    cross = hybrid.search_hybrid("alice/app", "ERR_BOB_INTERNAL_777")
    assert all(h.metadata["repository_id"] == "alice/app" for h in cross)
    assert not any(h.metadata["file_path"] == "bob_only.py" for h in cross)

    # BM25 and dense retrieval both return only the explicitly selected tenant.
    bob_exact = hybrid.search_hybrid("bob/app", "ERR_BOB_INTERNAL_777")
    assert bob_exact
    assert all(h.metadata["repository_id"] == "bob/app" for h in bob_exact)
    bob_semantic = hybrid.search_hybrid("bob/app", "user login authentication flow")
    assert bob_semantic
    assert all(h.metadata["repository_id"] == "bob/app" for h in bob_semantic)
    assert any("bob_" in h.document for h in bob_semantic)

    # Targeted Chroma + BM25 file retrieval remains scoped when both tenants
    # contain the same relative file path.
    bob_targeted = hybrid.retrieve_by_files_payload(
        "app", ["auth.py"], repository_id="bob/app", max_results=10
    )
    bob_docs = bob_targeted["documents"][0]
    assert bob_docs
    assert all("alice_" not in document for document in bob_docs)
    assert all("bob_" in document or "login" in document for document in bob_docs)

    # The repository-scoped RAG prompt does not receive Alice's marker, and
    # returned sources/citations remain from Bob's copy of auth.py.
    rag = RAGService()
    rag.profile_service = RepositoryProfileService(storage_dir=tmp_path / "profiles")
    rag.search_service = hybrid
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = (
        "Bob verifies bob_ tokens [auth.py:L2-L3]."
    )
    answer = rag.ask(
        repository_name="app",
        repository_id="bob/app",
        question="Explain the implementation in auth.py.",
    )
    prompt = rag.llm_service.generate_answer.call_args.args[0]
    assert "bob_" in prompt
    assert "alice_" not in prompt
    assert "alice_" not in answer["answer"]
    assert all(source["file_path"] == "auth.py" for source in answer["sources"])

    rag.llm_service.generate_answer.return_value = (
        "Foreign source [alice/app/backend/auth_config.py:L1-L3]."
    )
    foreign_citation_answer = rag.ask(
        repository_name="app",
        repository_id="bob/app",
        question="Explain the implementation in auth.py.",
    )
    assert "alice/app" not in foreign_citation_answer["answer"]
    assert "alice/app" not in str(foreign_citation_answer["sources"])

    # Both repositories share the same bare name. Without an owner-qualified ID,
    # retrieval must fail closed instead of returning a mixed dense result set.
    ambiguous = hybrid.search_hybrid("app", "authentication flow")
    assert ambiguous == []


def test_bm25_not_published_on_batch_failure_and_empty_chroma_still_returns_bm25(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_keyword_aware_384_model()),
    )

    repo = tmp_path / "atomic-repo"
    _write(repo / "m0.py", "def initial_stable_symbol():\n    return 1\n")
    _write(repo / "m1.py", "def second_symbol():\n    return 2\n")

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2c1_atomic",
        upsert_batch_size=1,
        client=client,
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    indexer = RepositoryIndexingService(
        embedding_batch_size=1,
        vector_upsert_batch_size=1,
        chunk_service=ChunkService(),
        embedding_service=LocalEmbeddingService(batch_size=1),
        chroma_service=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=bm25,
    )

    indexer.index_repository(str(repo), repository_id="acme/atomic-repo")
    assert bm25.count_documents("acme/atomic-repo") == 2

    # Add a new file, then fail upsert batch #1
    _write(repo / "m2_uncommitted.py", "def should_not_exist_in_bm25():\n    return 3\n")
    real_upsert = chroma.upsert_embeddings
    calls = {"n": 0}

    def fail_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return real_upsert(*args, **kwargs)

    monkeypatch.setattr(chroma, "upsert_embeddings", fail_second)
    with pytest.raises(IndexingBatchError):
        indexer.index_repository(str(repo), repository_id="acme/atomic-repo")

    # BM25 MUST NOT include m2_uncommitted.py after IndexingBatchError
    assert bm25.search("acme/atomic-repo", "should_not_exist_in_bm25") == []
    stable_hits = bm25.search("acme/atomic-repo", "initial_stable_symbol")
    assert stable_hits[0].metadata["file_path"] == "m0.py"
    assert all(h.metadata["file_path"] != "m2_uncommitted.py" for h in stable_hits)

    # HybridSearch still returns BM25 hits even when Chroma collection is empty
    empty_chroma = ChromaService(
        collection_name="test_phase2c1_empty_chroma",
        client=chromadb.EphemeralClient(),
    )
    empty_semantic = SemanticSearchService.__new__(SemanticSearchService)
    empty_semantic.embedding_model = LocalEmbeddingService()
    empty_semantic.chroma = empty_chroma

    hybrid = HybridSearchService(semantic_search=empty_semantic, bm25_service=bm25)
    hits = hybrid.search_hybrid("acme/atomic-repo", "initial_stable_symbol")
    assert len(hits) >= 1
    assert hits[0].sources == ("bm25",)
    assert hits[0].metadata["file_path"] == "m0.py"


def test_rag_service_uses_hybrid_search_and_preserves_output(tmp_path):
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    bm25.build_index(
        "acme/rag-demo",
        "rag-demo",
        [
            {
                "id": "chunk_cfg",
                "repository": "rag-demo",
                "repository_id": "acme/rag-demo",
                "file_path": "backend/settings.py",
                "file_name": "settings.py",
                "file_extension": ".py",
                "file_category": "source_code",
                "language": "python",
                "start_line": 1,
                "end_line": 3,
                "chunk_index": 0,
                "chunk_type": "module",
                "symbol_name": "",
                "file_hash": "fh",
                "content_hash": "ch",
                "content": "HYBRID_TOKEN_LIMIT = 4096\n",
            }
        ],
    )

    empty_semantic = MagicMock()
    empty_semantic.search.return_value = {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    hybrid = HybridSearchService(semantic_search=empty_semantic, bm25_service=bm25)
    rag = RAGService(search_service=hybrid)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "The limit is 4096 in backend/settings.py."

    res = rag.ask("acme/rag-demo", "What is HYBRID_TOKEN_LIMIT?")
    assert "The limit is 4096 in backend/settings.py" in res["answer"]
    assert "[backend/settings.py:L1-L3]" in res["answer"]
    assert res["context_used"] == 1
    assert res["sources"] == [{"file_path": "backend/settings.py", "language": "python"}]
    assert res["citation_status"] == "ALL_VALID"
    assert res["citation_summary"] == {"total": 1, "valid": 1, "invalid": 0}
    assert isinstance(res["source_details"], list)
    assert len(res["source_details"]) == 1
    assert res["source_details"][0]["file_path"] == "backend/settings.py"
    assert res["source_details"][0]["verification_status"] == "verified_cited"
    prompt_arg = rag.llm_service.generate_answer.call_args.args[0]
    assert "HYBRID_TOKEN_LIMIT = 4096" in prompt_arg


def test_api_search_and_disconnect_delete_bm25_index(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.api.v1 import repositories as repo_api
    from app.api.v1 import search as search_api
    from app.core.auth import create_user_identity_assertion
    from app.core.config import settings
    from app.core.database import Base, get_db
    from app.main import app
    from app.schemas.github_repository import RepositoryResponse
    from app.services.repository.current_repository_service import CurrentRepositoryService

    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=_keyword_aware_384_model()),
    )

    clone_dir = tmp_path / "clones" / "hybrid-api"
    _write(
        clone_dir / "service.py",
        "def compute_hybrid_checksum(data: bytes) -> str:\n    return 'ok'\n",
    )

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_phase2c1_api",
        upsert_batch_size=8,
        client=client,
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    indexing_svc = RepositoryIndexingService(
        chunk_service=ChunkService(),
        embedding_service=LocalEmbeddingService(batch_size=8),
        chroma_service=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=bm25,
    )

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = LocalEmbeddingService(batch_size=8)
    semantic.chroma = chroma
    hybrid_svc = HybridSearchService(semantic_search=semantic, bm25_service=bm25)

    current_repo_svc = CurrentRepositoryService()
    monkeypatch.setattr(current_repo_svc, "FILE", tmp_path / "current_repository.json")

    fake_github = MagicMock()
    fake_github.get_public_repository.return_value = RepositoryResponse(
        github_id=77,
        name="hybrid-api",
        full_name="acme/hybrid-api",
        owner="acme",
        description="Hybrid API repo",
        language="Python",
        stars=5,
        forks=1,
        open_issues=0,
        default_branch="main",
        visibility="public",
        html_url="https://github.com/acme/hybrid-api",
        clone_url="https://github.com/acme/hybrid-api.git",
        updated_at="2026-01-01T00:00:00Z",
    )
    fake_clone = MagicMock()
    fake_clone.clone_repository.return_value = str(clone_dir)

    monkeypatch.setattr(repo_api, "github_service", fake_github)
    monkeypatch.setattr(repo_api, "clone_service", fake_clone)
    monkeypatch.setattr(repo_api, "current_repository_service", current_repo_svc)
    monkeypatch.setattr(repo_api, "indexing_service", indexing_svc)
    monkeypatch.setattr(search_api, "service", hybrid_svc)
    monkeypatch.setattr("app.main.init_db", lambda: None)

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()

    internal_secret = "hybrid-api-internal-secret"
    assertion_secret = "hybrid-api-assertion-secret"
    monkeypatch.setattr(settings, "INTERNAL_API_SECRET", internal_secret)
    monkeypatch.setattr(settings, "USER_IDENTITY_ASSERTION_SECRET", assertion_secret)

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    def auth_headers(user_id: str) -> dict[str, str]:
        assertion = create_user_identity_assertion(user_id, secret=assertion_secret)
        return {
            "Authorization": f"Bearer {internal_secret}",
            "X-User-Identity-Assertion": assertion,
        }

    try:
        with TestClient(app) as api_client:
            post_res = api_client.post(
                "/api/v1/repositories/public",
                json={"url": "https://github.com/acme/hybrid-api"},
                headers=auth_headers("hybrid-api-user"),
            )
            assert post_res.status_code == 200
            assert post_res.json()["indexing"]["bm25_indexed"] == 1
            assert bm25.has_index("acme/hybrid-api") is True

            # Query with bare short name ("hybrid-api") matches existing frontend contract
            search_res = api_client.post(
                "/api/v1/search",
                json={
                    "repository_name": "hybrid-api",
                    "query": "compute_hybrid_checksum",
                },
                headers=auth_headers("hybrid-api-user"),
            )
            assert search_res.status_code == 200
            items = search_res.json()["results"]
            assert len(items) == 1
            assert items[0]["file_path"] == "service.py"
            assert items[0]["language"] == "python"
            assert "compute_hybrid_checksum" in items[0]["content"]
            assert 0.0 <= items[0]["distance"] <= 1.0

            debug_res = api_client.get("/api/v1/search/debug/hybrid-api")
            assert debug_res.status_code == 404

            del_res = api_client.delete(
                "/api/v1/repositories/current",
                headers=auth_headers("hybrid-api-user"),
            )
            assert del_res.status_code == 200
            fake_clone.delete_repository.assert_called_once_with(
                "hybrid-api",
                storage_identity=77,
            )
            assert bm25.has_index("acme/hybrid-api") is False
            assert indexing_svc.get_repository_profile("acme/hybrid-api") is None
            assert chroma.get_vector_ids(repository_id="acme/hybrid-api") == []
    finally:
        app.dependency_overrides.clear()
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_bge_query_prefix_only_affects_dense_query_and_preserves_raw_bm25_reranker_and_indexing(
    tmp_path,
    monkeypatch,
):
    encoded_inputs: list[str | list[str]] = []

    def _recording_encode(texts, batch_size=None, normalize_embeddings=True):
        encoded_inputs.append(texts)
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for _ in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            vec[0] = 1.0
            rows.append(vec)
        arr = np.array(rows, dtype=float)
        return arr[0] if is_single else arr

    fake_emb_model = MagicMock()
    fake_emb_model.encode.side_effect = _recording_encode
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=fake_emb_model),
    )
    monkeypatch.setattr(settings, "BGE_QUERY_PREFIX_ENABLED", True)

    repo_dir = tmp_path / "repo"
    _write(
        repo_dir / "auth.py",
        "def authenticate_user(token: str) -> bool:\n    return token == 'ok'\n",
    )

    client = chromadb.EphemeralClient()
    chroma = ChromaService(
        collection_name="test_bge_prefix_isolation",
        upsert_batch_size=8,
        client=client,
    )
    bm25 = BM25IndexService(storage_dir=tmp_path / "bm25")
    indexing = RepositoryIndexingService(
        chunk_service=ChunkService(),
        embedding_service=LocalEmbeddingService(batch_size=8),
        chroma_service=chroma,
        profile_service=RepositoryProfileService(storage_dir=tmp_path / "profiles"),
        bm25_service=bm25,
    )
    indexing.index_repository(str(repo_dir), repository_id="acme/prefix-repo")

    # Indexing chunks must remain unprefixed even when BGE_QUERY_PREFIX_ENABLED=True
    indexed_batches = [
        item for item in encoded_inputs if isinstance(item, list)
    ]
    assert indexed_batches
    for batch in indexed_batches:
        for chunk_text in batch:
            assert not chunk_text.startswith(DEFAULT_BGE_QUERY_PREFIX)

    encoded_inputs.clear()

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = LocalEmbeddingService(batch_size=8)
    semantic.chroma = chroma

    observed_bm25_queries: list[str] = []
    orig_bm25_search = bm25.search

    def _spy_bm25_search(*args, **kwargs):
        q = kwargs.get("query") if "query" in kwargs else args[1]
        observed_bm25_queries.append(q)
        return orig_bm25_search(*args, **kwargs)

    monkeypatch.setattr(bm25, "search", _spy_bm25_search)

    observed_rerank_queries: list[str] = []
    fake_reranker = MagicMock()

    def _spy_rerank(query, candidates, *, top_k=None):
        observed_rerank_queries.append(query)
        return candidates[: (len(candidates) if top_k is None else top_k)]

    fake_reranker.rerank.side_effect = _spy_rerank

    hybrid = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        reranker_service=fake_reranker,
        reranker_enabled=True,
    )

    raw_query = "How does authenticate_user validate token?"
    results = hybrid.search_hybrid(
        "acme/prefix-repo",
        raw_query,
        top_k=5,
        repository_id="acme/prefix-repo",
    )

    assert len(results) == 1
    assert encoded_inputs == [f"{DEFAULT_BGE_QUERY_PREFIX}{raw_query}"]
    assert observed_bm25_queries == [raw_query]
    assert observed_rerank_queries == [raw_query]
