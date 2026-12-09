from unittest.mock import MagicMock

import chromadb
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
    HybridSearchService,
    dense_distance_to_similarity,
    fuse_rrf_candidates,
    fuse_weighted_candidates,
)
from app.services.search.semantic_search_service import SemanticSearchService
from app.services.vectorstore.chroma_service import ChromaService


def _dense(
    chunk_id: str | None,
    file_path: str,
    distance: float,
    *,
    doc: str = "",
    start_line: int = 1,
    chunk_index: int = 0,
    extra_meta: dict | None = None,
) -> DenseSearchHit:
    meta = {
        "file_path": file_path,
        "start_line": start_line,
        "chunk_index": chunk_index,
        **(extra_meta or {}),
    }
    return DenseSearchHit(
        chunk_id=chunk_id,
        document=doc or f"code for {chunk_id or file_path}",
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
    chunk_index: int = 0,
    extra_meta: dict | None = None,
) -> BM25SearchHit:
    meta = {
        "file_path": file_path,
        "start_line": start_line,
        "chunk_index": chunk_index,
        **(extra_meta or {}),
    }
    return BM25SearchHit(
        chunk_id=chunk_id,
        document=doc or f"code for {chunk_id or file_path}",
        metadata=meta,
        score=score,
    )


def test_rrf_settings_defaults_and_validation():
    defaults = Settings()
    assert defaults.RRF_K == 60
    assert defaults.HYBRID_FUSION_METHOD == "rrf"
    assert defaults.BM25_WEIGHT == pytest.approx(0.4)
    assert defaults.DENSE_WEIGHT == pytest.approx(0.6)

    weighted_cfg = Settings(HYBRID_FUSION_METHOD="  WEIGHTED ")
    assert weighted_cfg.HYBRID_FUSION_METHOD == "weighted"

    with pytest.raises(ValidationError):
        Settings(RRF_K=0)
    with pytest.raises(ValidationError):
        Settings(RRF_K=-10)
    with pytest.raises(ValidationError):
        Settings(HYBRID_FUSION_METHOD="cosine")
    with pytest.raises(ValidationError):
        Settings(HYBRID_FUSION_METHOD="")

    with pytest.raises(ValueError, match="Unsupported hybrid fusion method"):
        HybridSearchService(
            semantic_search=MagicMock(),
            bm25_service=MagicMock(),
            fusion_method="invalid_strategy",
        )
    with pytest.raises(ValueError, match="rrf_k"):
        HybridSearchService(
            semantic_search=MagicMock(),
            bm25_service=MagicMock(),
            rrf_k=0,
        )


def test_rrf_mathematics_one_based_ranks_both_and_single_lists():
    dense_hits = [
        _dense("c_dense_only", "a.py", 0.05),   # dense rank = 1
        _dense("c_both", "b.py", 0.30),         # dense rank = 2
    ]
    bm25_hits = [
        _bm25("c_bm25_only", "c.py", 9.5),      # bm25 rank = 1
        _bm25("c_both", "b.py", 6.0),           # bm25 rank = 2
        _bm25("c_tail", "d.py", 1.2),           # bm25 rank = 3
    ]

    results = fuse_rrf_candidates(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        rrf_k=60,
        top_k=10,
    )
    by_id = {r.chunk_id: r for r in results}

    # Verify exact 1-based RRF math
    assert results[0].chunk_id == "c_both"
    assert by_id["c_both"].dense_rank == 2
    assert by_id["c_both"].bm25_rank == 2
    assert by_id["c_both"].hybrid_score == pytest.approx((1.0 / 62.0) + (1.0 / 62.0))
    assert by_id["c_both"].sources == ("dense", "bm25")
    assert by_id["c_both"].distance == pytest.approx(1.0 - by_id["c_both"].hybrid_score)

    assert by_id["c_dense_only"].dense_rank == 1
    assert by_id["c_dense_only"].bm25_rank is None
    assert by_id["c_dense_only"].hybrid_score == pytest.approx(1.0 / 61.0)
    assert by_id["c_dense_only"].sources == ("dense",)

    assert by_id["c_bm25_only"].dense_rank is None
    assert by_id["c_bm25_only"].bm25_rank == 1
    assert by_id["c_bm25_only"].hybrid_score == pytest.approx(1.0 / 61.0)
    assert by_id["c_bm25_only"].sources == ("bm25",)

    assert by_id["c_tail"].bm25_rank == 3
    assert by_id["c_tail"].hybrid_score == pytest.approx(1.0 / 63.0)
    assert results[-1].chunk_id == "c_tail"

    # Verify different rrf_k values scale scores predictably and shift steepness
    # Compare item A (dense rank 1, bm25 rank 10) vs item B (dense rank 3, bm25 rank 3):
    # k=1:   A = 1/2 + 1/11 = 0.5909  > B = 1/4 + 1/4 = 0.5000 (rank-1 peak wins)
    # k=60:  A = 1/61 + 1/70 = 0.03068 < B = 1/63 + 1/63 = 0.03175 (balanced consensus wins)
    dense_k = [_dense("A", "a.py", 0.1), _dense("x", "x.py", 0.2), _dense("B", "b.py", 0.3)]
    bm25_k = [
        _bm25("z1", "z1.py", 10.0),
        _bm25("z2", "z2.py", 9.0),
        _bm25("B", "b.py", 8.0),
    ] + [_bm25(f"pad_{i}", f"p{i}.py", 7.0 - i * 0.1) for i in range(4, 10)] + [
        _bm25("A", "a.py", 1.0)
    ]

    low_k = fuse_rrf_candidates(dense_hits=dense_k, bm25_hits=bm25_k, rrf_k=1, top_k=5)
    high_k = fuse_rrf_candidates(dense_hits=dense_k, bm25_hits=bm25_k, rrf_k=60, top_k=5)
    assert low_k[0].chunk_id == "A"
    assert high_k[0].chunk_id == "B"

    with pytest.raises(ValueError, match="rrf_k"):
        fuse_rrf_candidates(dense_hits=dense_hits, bm25_hits=bm25_hits, rrf_k=0, top_k=5)


def test_rrf_handles_empty_lists_intra_list_duplicates_missing_ids_and_metadata_merge():
    dense_sample = [_dense("d1", "d1.py", 0.2), _dense("d2", "d2.py", 0.5)]
    bm25_sample = [_bm25("b1", "b1.py", 4.0), _bm25("b2", "b2.py", 2.0)]

    # Empty BM25 list
    only_dense = fuse_rrf_candidates(dense_hits=dense_sample, bm25_hits=[], rrf_k=60, top_k=5)
    assert [r.chunk_id for r in only_dense] == ["d1", "d2"]
    assert only_dense[0].hybrid_score == pytest.approx(1.0 / 61.0)
    assert only_dense[0].sources == ("dense",)

    # Empty dense list
    only_bm25 = fuse_rrf_candidates(dense_hits=[], bm25_hits=bm25_sample, rrf_k=60, top_k=5)
    assert [r.chunk_id for r in only_bm25] == ["b1", "b2"]
    assert only_bm25[0].hybrid_score == pytest.approx(1.0 / 61.0)
    assert only_bm25[0].sources == ("bm25",)

    # Both empty
    assert fuse_rrf_candidates(dense_hits=[], bm25_hits=[], rrf_k=60, top_k=5) == []

    # Intra-list duplicate chunk_ids must keep earliest rank (NOT double-add RRF contributions)
    dup_dense = [
        _dense("dup", "mod.py", 0.1, extra_meta={"language": ""}),
        _dense("dup", "mod.py", 0.4, extra_meta={"language": "python", "symbol_name": "run"}),
        _dense("second", "other.py", 0.2),
    ]
    dup_bm25 = [
        _bm25("dup", "mod.py", 8.0, doc=""),
        _bm25("dup", "mod.py", 3.0, extra_meta={"custom_tag": "primary"}),
    ]
    deduped = fuse_rrf_candidates(dense_hits=dup_dense, bm25_hits=dup_bm25, rrf_k=60, top_k=10)
    assert [r.chunk_id for r in deduped] == ["dup", "second"]
    # 'dup' gets 1/(60+1) + 1/(60+1), NEVER 2/(60+1) + 1/(60+2)
    assert deduped[0].hybrid_score == pytest.approx(2.0 / 61.0)
    assert deduped[0].dense_rank == 1
    assert deduped[0].bm25_rank == 1
    assert deduped[0].metadata["language"] == "python"
    assert deduped[0].metadata["symbol_name"] == "run"
    assert deduped[0].metadata["custom_tag"] == "primary"
    # 'second' gets unique dense rank 2 (1/62), not dense rank 3
    assert deduped[1].dense_rank == 2
    assert deduped[1].hybrid_score == pytest.approx(1.0 / 62.0)

    # Missing IDs in dense list and empty ID in BM25 list both deduplicate cleanly
    dense_no_id = [
        _dense(
            None,
            "src/app.py",
            0.2,
            doc="def main(): pass",
            start_line=10,
            chunk_index=1,
            extra_meta={"language": "python"},
        )
    ]
    bm25_no_id = [
        _bm25(
            "",
            "src/app.py",
            5.0,
            doc="def main(): pass",
            start_line=10,
            chunk_index=1,
            extra_meta={"symbol_name": "main"},
        )
    ]
    merged_no_ids = fuse_rrf_candidates(
        dense_hits=dense_no_id,
        bm25_hits=bm25_no_id,
        rrf_k=60,
        top_k=5,
    )
    assert len(merged_no_ids) == 1
    assert merged_no_ids[0].sources == ("dense", "bm25")
    assert merged_no_ids[0].hybrid_score == pytest.approx(2.0 / 61.0)
    assert merged_no_ids[0].metadata["language"] == "python"
    assert merged_no_ids[0].metadata["symbol_name"] == "main"


def test_rrf_deterministic_tie_breaking():
    # chunk_b in dense rank 1 and chunk_a in bm25 rank 1 both have RRF score = 1/61,
    # best_rank = 1, underlying normalized max score = 1.0 -> tie-breaks deterministically
    # by (file_path, start_line, chunk_index, chunk_id).
    res = fuse_rrf_candidates(
        dense_hits=[
            _dense("chunk_z", "same.py", 0.0, start_line=10, chunk_index=2),
        ],
        bm25_hits=[
            _bm25("chunk_a", "same.py", 4.0, start_line=10, chunk_index=0),
        ],
        rrf_k=60,
        top_k=5,
    )
    assert [r.chunk_id for r in res] == ["chunk_a", "chunk_z"]

    # Check deterministic tie-breaking by file_path across equal single-list rank-1 hits
    res_path = fuse_rrf_candidates(
        dense_hits=[_dense("z", "z.py", 0.0, start_line=1, chunk_index=0)],
        bm25_hits=[_bm25("a", "a.py", 5.0, start_line=99, chunk_index=5)],
        rrf_k=60,
        top_k=5,
    )
    assert [r.chunk_id for r in res_path] == ["a", "z"]


def test_weighted_vs_rrf_comparison_on_same_candidates():
    """
    Demonstrate why Phase 2C.2 introduces RRF alongside weighted fusion:
    - Under weighted fusion, a single-retriever candidate with a very low Chroma distance
      or top BM25 peak can beat a dual-retriever consensus match whose raw BM25 or dense
      signal is spread slightly lower.
    - Under RRF, cross-retriever rank consensus strongly elevates chunks supported by
      both BM25 and dense search regardless of raw score distribution shape.
    """
    # Shared dense & BM25 candidate lists:
    # - `bm25_outlier`: rank 1 in BM25 with huge raw BM25 dominance, absent from dense
    # - `dense_outlier`: rank 1 in dense (dist=0.05 -> sim=0.952), absent from BM25
    # - `consensus_hit`: rank 2 in dense (sim=0.357) AND rank 2 in BM25 (score=1.2 vs 10.0)
    dense_hits = [
        _dense("dense_outlier", "semantic_doc.md", 0.05),
        _dense("consensus_hit", "auth_handler.py", 1.8),
    ]
    bm25_hits = [
        _bm25("bm25_outlier", "constants.py", 10.0),
        _bm25("consensus_hit", "auth_handler.py", 1.2),
    ]

    weighted_results = fuse_weighted_candidates(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        dense_weight=0.6,
        bm25_weight=0.4,
        top_k=5,
    )
    rrf_results = fuse_rrf_candidates(
        dense_hits=dense_hits,
        bm25_hits=bm25_hits,
        rrf_k=60,
        top_k=5,
    )

    # Weighted fusion puts the skewed single-list dense outlier at #1 (0.6*0.952 = 0.571)
    # and demotes the dual-source consensus hit behind both single-source outliers (0.262).
    assert [r.chunk_id for r in weighted_results] == [
        "dense_outlier",
        "bm25_outlier",
        "consensus_hit",
    ]
    # RRF elevates the dual-list consensus hit cleanly to #1 (2/62 = 0.03226 > 1/61 = 0.01639).
    assert rrf_results[0].chunk_id == "consensus_hit"
    assert rrf_results[0].sources == ("dense", "bm25")
    assert {r.chunk_id for r in rrf_results} == {
        "consensus_hit",
        "dense_outlier",
        "bm25_outlier",
    }


def test_rrf_configuration_selection_weighted_compatibility_and_chroma_format():
    semantic = MagicMock()
    semantic.search.return_value = {
        "ids": [["c_shared", "c_dense"]],
        "documents": [["shared code", "dense only code"]],
        "metadatas": [
            [
                {"file_path": "shared.py", "language": "python", "repository_id": "acme/demo"},
                {"file_path": "dense.py", "language": "python", "repository_id": "acme/demo"},
            ]
        ],
        "distances": [[1.5, 0.05]],
    }
    bm25 = MagicMock()
    bm25.has_index.return_value = True
    bm25.search.return_value = [
        _bm25("c_bm25", "bm25.py", 12.0, extra_meta={"language": "python"}),
        _bm25("c_shared", "shared.py", 2.0, doc="shared code", extra_meta={"language": "python"}),
    ]

    # Default config selects RRF (k=60)
    assert settings.HYBRID_FUSION_METHOD == "rrf"
    assert settings.RRF_K == 60
    svc_default = HybridSearchService(semantic_search=semantic, bm25_service=bm25)
    assert svc_default.fusion_method == "rrf"
    assert svc_default.rrf_k == 60

    chroma_out = svc_default.search("acme/demo", "shared")
    assert set(chroma_out.keys()) == {"ids", "documents", "metadatas", "distances", "scores"}
    assert chroma_out["ids"][0][0] == "c_shared"
    expected_shared_rrf = (1.0 / 61.0) + (1.0 / 62.0)
    assert chroma_out["scores"][0][0] == pytest.approx(expected_shared_rrf)
    assert chroma_out["distances"][0][0] == pytest.approx(1.0 - expected_shared_rrf)

    # Preserves file filtering
    filtered = svc_default.filter_results_by_file(chroma_out, "dense.py")
    assert filtered["ids"] == [["c_dense"]]
    assert filtered["documents"] == [["dense only code"]]

    # Weighted baseline remains selectable
    svc_weighted = HybridSearchService(
        semantic_search=semantic,
        bm25_service=bm25,
        fusion_method="weighted",
        dense_weight=0.6,
        bm25_weight=0.4,
    )
    weighted_out = svc_weighted.search("acme/demo", "shared")
    assert weighted_out["ids"][0][0] == "c_dense"


def test_rrf_config_override_rag_and_repository_isolation(tmp_path, monkeypatch):
    def _dummy_encode(texts, batch_size=None, normalize_embeddings=True):
        import numpy as np

        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        rows = []
        for t in items:
            vec = np.zeros(DEFAULT_EMBEDDING_DIMENSION, dtype=float)
            vec[0 if "session" in t.lower() else 1] = 1.0
            rows.append(vec)
        arr = np.array(rows, dtype=float)
        return arr[0] if is_single else arr

    fake_model = MagicMock()
    fake_model.encode.side_effect = _dummy_encode
    monkeypatch.setattr(local_embedding_service, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        local_embedding_service,
        "SentenceTransformer",
        MagicMock(return_value=fake_model),
    )

    repo_a = tmp_path / "alice" / "repo"
    (repo_a / "auth.py").parent.mkdir(parents=True, exist_ok=True)
    (repo_a / "auth.py").write_text(
        "def verify_alice_session():\n    return 'alice_ok'\n",
        encoding="utf-8",
    )

    repo_b = tmp_path / "bob" / "repo"
    (repo_b / "auth.py").parent.mkdir(parents=True, exist_ok=True)
    (repo_b / "auth.py").write_text(
        "def verify_bob_session():\n    return 'bob_ok'\n",
        encoding="utf-8",
    )

    chroma = ChromaService(
        collection_name="test_phase2c2_rrf_iso",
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

    monkeypatch.setattr(settings, "HYBRID_FUSION_METHOD", "rrf")
    monkeypatch.setattr(settings, "RRF_K", 30)

    semantic = SemanticSearchService.__new__(SemanticSearchService)
    semantic.embedding_model = LocalEmbeddingService(batch_size=8)
    semantic.chroma = chroma

    hybrid = HybridSearchService(semantic_search=semantic, bm25_service=bm25)
    assert hybrid.fusion_method == "rrf"
    assert hybrid.rrf_k == 30

    hits = hybrid.search_hybrid("alice/repo", "verify_alice_session")
    assert len(hits) == 1
    assert hits[0].sources == ("dense", "bm25")
    assert hits[0].hybrid_score == pytest.approx(2.0 / 31.0)
    assert hits[0].metadata["repository_id"] == "alice/repo"
    assert "bob" not in hits[0].document

    rag = RAGService(search_service=hybrid)
    rag.llm_service = MagicMock()
    rag.llm_service.generate_answer.return_value = "Alice session verification lives in auth.py."
    rag_res = rag.ask("alice/repo", "Where is verify_alice_session defined?")
    assert "Alice session verification lives in auth.py" in rag_res["answer"]
    assert "[auth.py:L1-L2]" in rag_res["answer"]
    assert rag_res["context_used"] == 1
    assert rag_res["sources"] == [{"file_path": "auth.py", "language": "python"}]
    assert rag_res["citation_status"] == "ALL_VALID"
    assert rag_res["citation_summary"] == {"total": 1, "valid": 1, "invalid": 0}
    assert isinstance(rag_res["source_details"], list)
    assert len(rag_res["source_details"]) == 1
    assert rag_res["source_details"][0]["file_path"] == "auth.py"
    assert rag_res["source_details"][0]["verification_status"] == "verified_cited"
