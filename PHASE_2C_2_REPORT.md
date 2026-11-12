# Phase 2C.2 Report — Reciprocal Rank Fusion (RRF)

**Date**: 2026-11-12  
**Status**: Completed and validated  
**Scope**: Phase 2C.2 only (Reciprocal Rank Fusion over BM25 + dense rankings, configuration & strategy selection, weighted fusion preservation, comprehensive tests)

---

## 1. Formula & Fusion Architecture

Implemented standalone Reciprocal Rank Fusion in [`backend/app/services/search/hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py) via [`fuse_rrf_candidates()`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L229-L361):

$$\text{RRF\_score}(d) = \sum_{r \in \{\text{bm25}, \text{dense}\}} \frac{1}{k + \text{rank}_r(d)}$$

- **1-based ranking positions**: Each retriever list assigns 1-based positions ($1, 2, 3, \dots$) after intra-list deduplication so repeated chunks in a single retriever cannot inflate their own score.
- **Cross-list deduplication & metadata merge**: Matches candidates by canonical `chunk_id`, falling back to `_fallback_dedup_key(metadata, document)` when IDs are omitted or empty in either list, upgrading synthetic keys when a canonical `chunk_id` is supplied by the other list, and filling empty/missing metadata fields across lists.
- **Independent from weighted fusion**: `fuse_weighted_candidates()` remains completely intact and separate from `fuse_rrf_candidates()`.
- **Deterministic tie-breaking**: Sorts by `(-round(rrf_score, 12), min_rank, -round(max(dense_score, bm25_score), 12), file_path, start_line, chunk_index, chunk_id)`.
- **Chroma-compatible output**: Preserves `{ids, documents, metadatas, distances, scores}` with `distance = max(0.0, 1.0 - min(1.0, rrf_score))` (`distance` strictly decreases as RRF rank improves), keeping `RAGService`, `POST /api/v1/search`, and `filter_results_by_file()` backward compatible.

---

## 2. Configuration

Updated [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py#L61-L97):
- `RRF_K: int = 60` (validated `>= 1`, rejecting booleans and non-positive integers)
- `HYBRID_FUSION_METHOD: str = "rrf"` (validated & normalized against `{"rrf", "weighted"}`; rejects invalid strategies with `ValidationError`)
- Preserved `BM25_WEIGHT: float = 0.4`, `DENSE_WEIGHT: float = 0.6`, `BM25_TOP_K: int = 20`, `DENSE_TOP_K: int = 20`, and `HYBRID_TOP_K: int = 12`.

Integrated into [`HybridSearchService`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L364-L535) so `fusion_method` and `rrf_k` default from `settings` and accept validated per-instance or per-call overrides without changing API schemas or frontend code.

---

## 3. RRF vs Weighted Fusion Comparison

Tested explicitly on identical candidate lists in `test_weighted_vs_rrf_comparison_on_same_candidates`:
- **Weighted fusion** depends directly on raw score scale calibration (`1 / (1 + d)` for dense L2 distance vs max-normalized BM25 scores): a single-list candidate with a sharp distance/BM25 peak can outrank a dual-source consensus chunk whose raw scores are lower.
- **Reciprocal Rank Fusion (RRF)** depends solely on ordinal rank positions (`1 / (k + rank)`), eliminating cross-retriever score-scale sensitivity and consistently promoting chunks retrieved near the top by **both** BM25 and dense search.

---

## 4. Verification Results

Executed after the final code edit:
- **Ruff check** (`..\.venv\Scripts\ruff.exe check app tests`): **`All checks passed!`**
- **Focused RRF + non-API Hybrid tests** (`pytest tests/test_rrf_fusion.py tests/test_hybrid_search_service.py -k "not api" -v`): **`23 passed, 1 deselected, 2 warnings in 0.83s`**
- **Full Backend Pytest Suite** (`pytest -v`): **`92 passed, 2 warnings`** (7 new RRF test functions in [`backend/tests/test_rrf_fusion.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_rrf_fusion.py), plus 1 compatibility update in [`test_hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_hybrid_search_service.py#L318) explicitly specifying `fusion_method="weighted"` on the weighted-score deduplication test).
  - Pre-existing framework deprecation warnings only: `anyio.pytest_plugin` (`CallSpec2`) and `starlette.testclient` (`httpx`).

---

## 5. Limitations & Next Steps (Phase 2C.3+)

- RRF ignores raw score magnitudes (by design), so downstream precision improvements on borderline top-12 results benefit from an optional local cross-encoder reranker in later phases.
- Query expansion, BGE query instruction prefixes, path-aware file detection/filtering, and line-level citation schema updates remain intentionally out of scope until Phase 2C.3+.
