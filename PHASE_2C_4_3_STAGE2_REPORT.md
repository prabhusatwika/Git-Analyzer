# Phase 2C.4.3 Stage 2 Report — Opt-In Per-File Retrieval Diversity

**Date**: 2026-11-12  
**Status**: Implemented & Validated (**153 passed, 0 failed, 0 skipped**; Ruff `All checks passed!`)  
**Defaults Preserved**: `BM25_QUERY_EXPANSION_ENABLED=False`, `RERANKER_ENABLED=False`, `apply_file_diversity=False` on `HybridSearchService.search()` / `search_hybrid()` and `POST /api/v1/search`

---

## 1. Summary of Implementation

To mitigate multi-chunk slot saturation on open-ended natural-language queries without altering default search API results, exact-symbol queries, targeted file retrieval, or reranker behavior, Stage 2 introduces an **opt-in**, deterministic, soft per-file diversity selector inside `HybridSearchService`:

1. **Configuration ([`config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py#L68-L109))**:
   - Added `HYBRID_MAX_CHUNKS_PER_FILE: int = 2` with boolean rejection and `>= 1` validation.
   - Preserved `BM25_QUERY_EXPANSION_ENABLED: bool = False`, `RERANKER_ENABLED: bool = False`, `BGE_QUERY_PREFIX_ENABLED: bool = True`, `HYBRID_FUSION_METHOD: str = "rrf"`, and `RRF_K: int = 60`.

2. **Soft Per-File Diversity Selector & Pool Control ([`hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L422-L775))**:
   - Added pure `apply_per_file_diversity_cap(candidates, *, max_chunks_per_file=2, top_k)`:
     - Groups candidates cleanly by normalized `(repository_scope, file_path.lower())` (using `chunk_id` fallback if `file_path` is empty).
     - **Pass 1**: Keeps up to `max_chunks_per_file` (`2`) highest-ranked chunks per file in original fused rank order, routing overflow chunks to `overflow`.
     - **Pass 2**: Softly backfills remaining slots from `overflow` in exact fused rank order when fewer unique files exist than `top_k`.
     - Leaves `hybrid_score`, `rrf_rank`, `dense_score`, `bm25_score`, `sources`, and chunk `metadata` completely unmutated.
   - Added `apply_file_diversity: bool = False` and `max_chunks_per_file: int | None = None` to `HybridSearchService.search_hybrid()` and `HybridSearchService.search()`.
   - When `apply_file_diversity=False` (default for `/api/v1/search` and direct `search()` / `search_hybrid()` callers), `fusion_output_top_k == fusion_top_k` and `fused[:effective_top_k]` executes identically to baseline.
   - Diversity activates ONLY when:
     - `apply_file_diversity=True`,
     - `effective_reranker_enabled=False` (reranker input pool, scoring, and ordering remain untouched), and
     - `has_exact_symbol_or_file_reference(query) is None` (bypassing exact symbols and explicit filenames/paths).
   - Only when diversity is active does fusion keep the expanded candidate pool (`max(fusion_top_k, len(dense_hits) + len(bm25_hits))`) prior to applying `apply_per_file_diversity_cap()`.

3. **RAG General-NL Opt-In & Code Reference Guards ([`rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L22-L370), [`query_expansion.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/query_expansion.py#L72-L231))**:
   - Added `_is_general_nl_query(question, report, intent=..., analysis_intents=...)` returning `True` only when `intent not in ANALYSIS_INTENTS`, `not report.is_file_specific`, `not report.symbol_identifiers`, and `has_exact_symbol_or_file_reference(question) is None`.
   - Extended `has_exact_symbol_or_file_reference()` in `query_expansion.py` to recognize bare function calls (`ask()`, `search_hybrid()`, `generate_embeddings()`, `render(props)`) via `_FUNC_CALL_RE` without triggering false positives on NL parenthetical asides or plural `(s)`/`(es)` markers.
   - `RAGService.ask()` passes `apply_file_diversity=True` and `max_chunks_per_file=settings.HYBRID_MAX_CHUNKS_PER_FILE` strictly for general NL queries via signature-checked `_run_hybrid_search()`, leaving targeted single/multi-file retrieval, explicit paths/filenames, exact symbols/function calls, and `ANALYSIS_INTENTS` queries (both with and without resolved files) at `apply_file_diversity=False`.

---

## 2. Files Modified & Created

| File | Action | Purpose |
|---|---|---|
| [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py) | Modified | Added `HYBRID_MAX_CHUNKS_PER_FILE = 2` and validator. |
| [`backend/app/services/search/hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py) | Modified | Added `apply_per_file_diversity_cap()` and opt-in `apply_file_diversity` / `max_chunks_per_file` handling in `search_hybrid()` and `search()`. |
| [`backend/app/services/search/query_expansion.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/query_expansion.py) | Modified | Added bare function-call detection (`_FUNC_CALL_RE`) to `has_exact_symbol_or_file_reference()`. |
| [`backend/app/services/rag/rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py) | Modified | Enabled `apply_file_diversity=True` only for general NL queries via `_is_general_nl_query()` (bypassing `ANALYSIS_INTENTS` with/without resolved files) and `_run_hybrid_search()`. |
| [`backend/tests/test_per_file_diversity.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_per_file_diversity.py) | Created | Added 8 unit, integration, and API tests verifying settings, soft cap + overflow backfill, score/rank preservation, empty-path/cross-repo/path-normalization/zero-`top_k` edge cases, exact-symbol/bare-call/targeted/analysis/reranker bypasses, `/api/v1/search` default equivalence, and repo isolation. |
| [`FEATURE_STATUS.md`](file:///d:/git-project-finalyear/git-analyzer/FEATURE_STATUS.md) | Modified | Documented Stage 2 opt-in diversity and `FileDetector` NL guard. |
| [`IMPROVEMENT_ROADMAP.md`](file:///d:/git-project-finalyear/git-analyzer/IMPROVEMENT_ROADMAP.md) | Modified | Updated Phase 2C.4.2 and Phase 2C.4.3 Stages 1–2 status. |
| [`PHASE_2C_4_3_STAGE2_REPORT.md`](file:///d:/git-project-finalyear/git-analyzer/PHASE_2C_4_3_STAGE2_REPORT.md) | Created | Stage 2 implementation and validation summary. |

---

## 3. Validation Summary

- **Ruff (`git-analyzer\.venv\Scripts\ruff.exe check git-analyzer\backend\app git-analyzer\backend\tests git-analyzer\backend\evaluation`)**: `All checks passed!`
- **Complete Backend Pytest Suite (`D:\git-project-finalyear\git-analyzer\.venv\Scripts\python.exe -m pytest -v` from `backend/` with `BypassSandbox: true`)**: **`153 passed, 0 failed, 0 skipped, 2 warnings in 10.72s`**.
  - Pre-existing third-party warnings only: `anyio` `PytestRemovedIn10Warning` (`CallSpec2`) and `fastapi.testclient` `StarletteDeprecationWarning` (`httpx`).
- **Untouched Scope**: Zero frontend files or tracked/local storage files were modified; `BM25_QUERY_EXPANSION_ENABLED` and `RERANKER_ENABLED` remain `False`. No commits or pushes were performed.
