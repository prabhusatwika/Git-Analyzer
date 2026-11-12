# Phase 2C.4.1 Report — BGE Query Prefix Optimization & Offline A/B Evaluation

**Date**: 2026-11-12  
**Status**: Completed (validated by 111 passing backend tests + 4-way offline A/B benchmark; **`BGE_QUERY_PREFIX_ENABLED=True`** enabled by default based on empirical results)  
**Scope**: Added optional BGE retrieval query prefix (`"Represent this sentence for searching relevant passages: "`) scoped exclusively to dense query encoding for `BAAI/bge-small-en-v1.5`, preserving unprefixed chunk indexing, BM25 search, RRF fusion, cross-encoder reranking, intent classification, file detection, and prompt construction.

---

## 1. Files Changed & Created

| File | Action | Purpose |
|---|---|---|
| [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py#L60-L61) | Modified | Added `BGE_QUERY_PREFIX_ENABLED: bool = True` (validated by Section 5 benchmark) and `BGE_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "` with `validate_bge_query_prefix` rejecting blank values while preserving the exact trailing space. |
| [`backend/app/services/embeddings/local_embedding_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/embeddings/local_embedding_service.py#L10-L163) | Modified | Added `format_query_for_embedding()` and `LocalEmbeddingService.generate_query_embedding(query)` applying the instruction strictly when enabled and `model_name == "BAAI/bge-small-en-v1.5"`, while keeping `generate_embedding()` and `generate_embeddings()` completely unprefixed. |
| [`backend/app/services/search/semantic_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/semantic_search_service.py#L8-L62) | Modified | Routed dense query encoding through `generate_query_embedding(query)` using mock-safe `_has_callable_attr()` detection (preserving unrestricted `MagicMock` tests and empty-collection short-circuiting). |
| [`backend/tests/test_local_embedding_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_local_embedding_service.py#L89-L176) | Modified | Added tests for config defaults, exact trailing-space preservation, enabled/disabled toggle, model restriction (`BAAI/bge-small-en-v1.5` only), and unprefixed `generate_embedding()` / `generate_embeddings()`. |
| [`backend/tests/test_semantic_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_semantic_search_service.py#L85-L133) | Modified | Added tests verifying `SemanticSearchService.search()` uses `generate_query_embedding()` when present, keeps `MagicMock` tests working, preserves repo filtering, and skips embedding on empty collections. |
| [`backend/tests/test_hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_hybrid_search_service.py#L651-L751) | Modified | Added end-to-end spy test confirming indexing chunks, `BM25IndexService.search()`, and `LocalRerankerService.rerank()` receive raw unprefixed text while dense query encoding receives the prefixed query. |
| [`backend/evaluation/run_phase2c3_eval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/run_phase2c3_eval.py#L192-L520) | Modified | Added `--mode query-prefix` and per-category group reporting (`exact_symbol_and_definition_q01_q06` vs. `natural_language_q07_q20`) for 4-way A/B evaluation (`A`/`B`/`C`/`D`). |
| [`backend/evaluation/phase2c4_1_eval_results.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c4_1_eval_results.json) | Created | Full offline JSON output from running the 4-way 20-question benchmark over 1,134 indexed chunks. |
| [`FEATURE_STATUS.md`](file:///d:/git-project-finalyear/git-analyzer/FEATURE_STATUS.md) | Modified | Documented Phase 2C.4.1 BGE query-prefix completion across embedding, vector search, and hybrid search entries. |
| [`IMPROVEMENT_ROADMAP.md`](file:///d:/git-project-finalyear/git-analyzer/IMPROVEMENT_ROADMAP.md) | Modified | Recorded Phase 2C.4.1 completion and bumped remaining items to Phase 2C.4.2+. |

No frontend files were modified.

---

## 2. Offline 4-Way A/B Evaluation Results

Evaluated completely offline (`HF_HUB_OFFLINE=1`, locally cached `BAAI/bge-small-en-v1.5`, ephemeral ChromaDB + SQLite BM25) over a clean snapshot of `git-analyzer` (`148` parsed files -> `1,134` chunks, `batch=64`, `top_k=12`) using [`phase2c3_eval_dataset.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c3_eval_dataset.json).

### Overall Results (All 20 Questions)

| Configuration | Precision@5 | Chunk Precision@5 | Recall@5 | Recall@12 | MRR | nDCG@10 | Latency P50 | Latency P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Dense-only, no prefix** | `0.2800` | `0.5700` | `0.8417` | `0.9333` | `0.9071` | `0.8515` | `26.30 ms` | `36.42 ms` |
| **B. Dense-only, with prefix** | `0.3000` | `0.5700` | **`0.9167`** (+0.0750) | `0.9458` (+0.0125) | `0.9100` (+0.0029) | `0.8651` (+0.0136) | `26.37 ms` | `31.28 ms` |
| **C. Hybrid RRF, no prefix** | `0.3000` | `0.6400` | `0.9083` | `0.9500` | `0.9125` | `0.8830` | `37.79 ms` | `62.56 ms` |
| **D. Hybrid RRF, with prefix** | **`0.3300`** (+0.0300) | `0.6300` (-0.0100) | **`0.9625`** (+0.0542) | **`0.9625`** (+0.0125) | **`0.9250`** (+0.0125) | **`0.8993`** (+0.0163) | `42.00 ms` | `53.26 ms` |

Peak RSS across the evaluation run: `1292.79 MB`.

### Category Breakdown (`q01–q06` vs. `q07–q20`)

#### Exact Symbol & Definition Questions (`q01–q06`, 6 questions)

| Configuration | Precision@5 | Chunk Precision@5 | Recall@5 | Recall@12 | MRR | nDCG@10 | P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A. Dense-only, no prefix** | `0.2333` | `0.6667` | `1.0000` | `1.0000` | `0.9167` | `0.9385` | `26.74` / `45.65 ms` |
| **B. Dense-only, with prefix** | `0.2333` | `0.6667` | `1.0000` | `1.0000` | `0.9167` | `0.9385` | `25.48` / `27.23 ms` |
| **C. Hybrid RRF, no prefix** | `0.2333` | `0.7333` | `1.0000` | `1.0000` | `0.9167` | `0.9385` | `34.87` / `37.32 ms` |
| **D. Hybrid RRF, with prefix** | `0.2333` | `0.7333` | `1.0000` | `1.0000` | `0.9167` | `0.9385` | `45.92` / `52.02 ms` |

Result: **Zero regressions** across all six exact-symbol and definition queries in both dense-only and hybrid RRF modes.

#### Natural-Language API, Auth, Database, Config & Architecture Questions (`q07–q20`, 14 questions)

| Configuration | Precision@5 | Chunk Precision@5 | Recall@5 | Recall@12 | MRR | nDCG@10 | P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A. Dense-only, no prefix** | `0.3000` | `0.5286` | `0.7738` | `0.9048` | `0.9031` | `0.8142` | `25.49` / `30.58 ms` |
| **B. Dense-only, with prefix** | `0.3286` | `0.5286` | **`0.8810`** (+0.1072) | `0.9226` (+0.0178) | `0.9071` (+0.0040) | `0.8336` (+0.0194) | `27.50` / `34.96 ms` |
| **C. Hybrid RRF, no prefix** | `0.3286` | `0.6000` | `0.8690` | `0.9286` | `0.9107` | `0.8592` | `40.27` / `63.72 ms` |
| **D. Hybrid RRF, with prefix** | **`0.3714`** (+0.0428) | `0.5857` (-0.0143) | **`0.9464`** (+0.0774) | **`0.9464`** (+0.0178) | **`0.9286`** (+0.0179) | **`0.8825`** (+0.0233) | `40.17` / `53.86 ms` |

### Notable Per-Query Hybrid RRF Improvements (`C` -> `D`)
- `q11` (NextAuth OAuth config): `Recall@5` `0.6667 -> 1.0000`, `ChunkPrecision@5` `0.40 -> 0.60`, `nDCG@10` `0.9201 -> 0.9515`
- `q13` (User / ConnectedRepository models): `Recall@5` `0.5000 -> 1.0000`, `ChunkPrecision@5` `0.20 -> 0.40`, `nDCG@10` `0.6194 -> 0.6278`
- `q16` (`docker-compose.yml` services/ports): `MRR` `0.2500 -> 0.5000`, `nDCG@10` `0.4307 -> 0.6309`
- `q19` (Multi-repo isolation): `Recall@5` `0.5000 -> 0.7500`, `nDCG@10` `0.6235 -> 0.7094`

*(In `q07`, `q17`, and `q20`, `Recall@5`, `MRR`, and `nDCG@10` held at `1.0` / `1.0`, with one redundant duplicate chunk swapped for another distinct file chunk, accounting for the `-0.0100` change in overall `ChunkPrecision@5` while overall `Precision@5`, `Recall@5`, `Recall@12`, `MRR`, and `nDCG@10` all rose.)*

---

## 3. Decision

**Recommendation: Enable `BGE_QUERY_PREFIX_ENABLED = True` by default.**  
Adding `"Represent this sentence for searching relevant passages: "` strictly to dense query embeddings delivers substantial gains in both dense-only (`Recall@5` +7.50 pp) and end-to-end hybrid RRF (`Recall@5` +5.42 pp to `0.9625`, `Precision@5` +3.00 pp to `0.3300`, `MRR` +0.0125 to `0.9250`, `nDCG@10` +0.0163 to `0.8993`) with zero exact-symbol regressions (`q01–q06` unchanged at `1.0000` Recall@5 and `0.9167` MRR) and ~4 ms median latency overhead. Users can still opt out via `BGE_QUERY_PREFIX_ENABLED=false` in `.env`.

---

## 4. Validation & Test Results

1. **Ruff Lint Check** (`..\.venv\Scripts\ruff.exe check app tests evaluation`):
   - **`All checks passed!`**
2. **Focused Embedding, Semantic Search, & Non-API Hybrid Tests** (`pytest tests/test_local_embedding_service.py tests/test_semantic_search_service.py tests/test_hybrid_search_service.py -k "not api and not importing_app_main" -v`):
   - **`28 passed, 2 deselected, 2 warnings in 0.74s`**
3. **Full Backend Pytest Suite** (`..\.venv\Scripts\pytest.exe -v` executed from `backend/`):
   - **`111 passed, 2 warnings in 9.94s`** (6 new tests added across `test_local_embedding_service.py`, `test_semantic_search_service.py`, and `test_hybrid_search_service.py`; zero existing tests weakened or skipped).
4. **Offline 4-Way A/B Evaluation** (`run_phase2c3_eval.py --mode query-prefix --output backend/evaluation/phase2c4_1_eval_results.json`):
   - **`COMPLETED`** over 1,134 chunks and 20 benchmark questions offline.
