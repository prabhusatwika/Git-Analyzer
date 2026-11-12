# Phase 2C.3 Report — Local Cross-Encoder Reranking Implementation

**Date**: 2026-11-12  
**Status**: Completed (opt-in enabled via config; `RERANKER_ENABLED=False` by default; Mode B live-weight benchmark pending)  
**Scope**: Phase 2C.3 local cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, Apache-2.0), configuration validation, fail-safe RRF pipeline integration, unit/integration test suite, and reproducible 20-question evaluation benchmark.

---

## 1. Files Changed & Created

| File | Action | Purpose |
|---|---|---|
| [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py) | Modified | Added `RERANKER_ENABLED=False`, `RERANKER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"`, `RERANKER_CANDIDATE_COUNT=20`, `RERANKER_BATCH_SIZE=16`, `RERANKER_MAX_LENGTH=512`, `RERANKER_DEVICE="cpu"` with strict type/bound/device validators. |
| [`backend/app/services/search/reranker_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/reranker_service.py) | Created | Implemented `LocalRerankerService`, lazy thread-safe `_RERANKER_CACHE`, `format_candidate_for_reranking()`, `logit_to_monotonic_distance()`, deterministic sorting, and fail-safe RRF fallback on errors. |
| [`backend/app/services/search/hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py) | Modified | Added optional `rerank_score`, `rerank_rank`, `rrf_rank` on `HybridSearchResult`; integrated optional cross-encoder reranking between RRF/weighted candidate pool selection and `top_k` truncation while preserving `ANALYSIS_INTENTS` `top_k=20`, original `hybrid_score` (RRF score), and Chroma-compatible `search()` / `filter_results_by_file()`. |
| [`backend/tests/test_reranker_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_reranker_service.py) | Created | Added 13 comprehensive tests (16 parametrized/threaded cases) with mocked `CrossEncoder` covering lazy loading, thread-safe caching, validation, metadata formatting, RRF/weighted preservation, monotonic distances, tie-breaking, failure fallback, repo isolation, `ANALYSIS_INTENTS` `top_k=20`, and FastAPI `/api/v1/search` + `/api/v1/chat`. |
| [`backend/evaluation/phase2c3_eval_dataset.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c3_eval_dataset.json) | Created | Reproducible 20-question Git-Analyzer evaluation dataset spanning exact symbols, definitions, API endpoints, authentication, database models, configuration files, and multi-file architecture. |
| [`backend/evaluation/run_phase2c3_eval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/run_phase2c3_eval.py) | Created | Reproducible A/B evaluation runner comparing Mode A (RRF baseline) vs Mode B (`RRF + cross-encoder/ms-marco-MiniLM-L-6-v2`) using ephemeral Chroma + isolated BM25 and reporting IR metrics, latency, and OS Peak RSS. |
| [`backend/evaluation/phase2c3_eval_results.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c3_eval_results.json) | Created | Recorded offline evaluation run output (Mode A measured baseline + Mode B `PENDING` status). |
| [`FEATURE_STATUS.md`](file:///d:/git-project-finalyear/git-analyzer/FEATURE_STATUS.md) | Modified | Updated retrieval feature row to reflect Phase 2C.3 opt-in reranker completion. |
| [`IMPROVEMENT_ROADMAP.md`](file:///d:/git-project-finalyear/git-analyzer/IMPROVEMENT_ROADMAP.md) | Modified | Recorded Phase 2C.3 completion and shifted remaining items (`query prefix`, `FileDetector`, line citations) to Phase 2C.4+. |

---

## 2. Retrieval & Reranking Architecture

```text
User Question
   ├──► BM25 Retrieval (BM25_TOP_K = 20, or >= pool size)
   ├──► Dense Vector Retrieval (DENSE_TOP_K = 20, or >= pool size)
   ▼
RRF Fusion (RRF_K = 60, or preserved weighted fusion)
   ▼
Candidate Pool Selection: max(top_k, RERANKER_CANDIDATE_COUNT)
   ├──[RERANKER_ENABLED=False]──────────────────────────► Slice top_k RRF results untouched
   └──[RERANKER_ENABLED=True]───► Format [query, header + doc] without mutation
                                  (File | Language | Type | Symbol | Lines)
                                       │
                                       ▼
                                  LocalRerankerService (lazy _RERANKER_CACHE)
                                       ├──[Load / Predict Error]──► Log warning & return original RRF[:top_k]
                                       └──[Success]──► Deterministic sort -> monotonic distance -> slice top_k
```

### Key Behavioral Guarantees

- **`ANALYSIS_INTENTS` Top-K Preserved**: Because candidate pool sizing uses `max(effective_top_k, effective_candidate_count)`, `RAGService.ask()` requests for `n_results=20` never shrink to `12` or `RERANKER_CANDIDATE_COUNT` when reranking is enabled.
- **Zero Chunk Mutation**: [`format_candidate_for_reranking()`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/reranker_service.py#L97-L130) builds the metadata-prefixed string solely in memory for `CrossEncoder.predict()`, leaving `HybridSearchResult.document` and `metadata` unmodified.
- **Monotonic Distance & Preserved RRF Provenance**: Cross-encoder logits $z$ map monotonically onto `[0.0, 1.0]` via [`logit_to_monotonic_distance()`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/reranker_service.py#L81-L94) ($1 / (1 + e^z)$), so smaller `distance` always corresponds to higher reranked rank while `hybrid_score` and `rrf_rank` preserve original RRF/weighted values for debugging and evaluation. `HybridSearchService.search()` omits `"rerank_scores"` when disabled (keeping existing keys exact) and appends `"rerank_scores"` only when reranker scores are produced.
- **Deterministic Tie-Breaking**: Equal cross-encoder scores break ties by original `hybrid_score`, pre-rerank rank, `file_path`, `start_line`, `chunk_index`, and `chunk_id`.

---

## 3. Model Loading, Caching & Fallback Resilience

- **No Import-Time or Startup Loads**: `CrossEncoder` is kept `None` at module scope in [`reranker_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/reranker_service.py#L19) and lazily imported inside `_get_model()`. Importing `app.main` does not import `sentence_transformers` or populate `_RERANKER_CACHE`.
- **No Unnecessary Loads**: Calling `LocalRerankerService()`, constructing `HybridSearchService()`, passing an empty candidate list `[]`, passing a blank query, or running with `RERANKER_ENABLED=False` triggers zero model loads.
- **Thread-Safe Cache**: `_RERANKER_CACHE` (keyed by `(model_name, resolved_device, max_length, local_files_only)`) uses double-checked locking with `_RERANKER_LOCK`, verified under multi-threaded concurrency tests.
- **Graceful Degradation**: Any failure during offline weight lookup, model load, `predict()`, non-finite output, or score-count mismatch logs a structured warning and returns the original fused RRF ordering unchanged so `/api/v1/chat` and `/api/v1/search` never fail or silently return empty results.

---

## 4. Configuration

Added to `Settings` in [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py#L71-L78):

| Setting | Default | Validation Rule |
|---|---|---|
| `RERANKER_ENABLED` | `False` | Opt-in boolean (`False` by default) |
| `RERANKER_MODEL` | `"cross-encoder/ms-marco-MiniLM-L-6-v2"` | Non-empty stripped string (Apache-2.0) |
| `RERANKER_CANDIDATE_COUNT` | `20` | Integer `1 <= N <= 500` (booleans rejected) |
| `RERANKER_BATCH_SIZE` | `16` | Integer `1 <= B <= 256` (booleans rejected) |
| `RERANKER_MAX_LENGTH` | `512` | Integer `64 <= L <= 8192` (booleans rejected) |
| `RERANKER_DEVICE` | `"cpu"` | Allowed: `"cpu"`, `"cuda"`, `"cuda:<idx>"`, `"mps"`, `"auto"` |

Existing BM25, dense, RRF, and embedding configuration values were not modified.

---

## 5. Verification & Test Results

Executed after all implementation, evaluation script, and documentation updates (with clean working state):

1. **Ruff Lint Check** (`..\.venv\Scripts\ruff.exe check app tests evaluation`):
   - **`All checks passed!`**
2. **Focused Reranker + Hybrid + RRF Non-API Suite** (`..\.venv\Scripts\pytest.exe tests/test_reranker_service.py tests/test_hybrid_search_service.py tests/test_rrf_fusion.py -k "not api" -v`, sandboxed):
   - **`35 passed, 2 deselected, 2 warnings in 4.79s`**
3. **Full Backend Pytest Suite** (`..\.venv\Scripts\pytest.exe -v`, run outside sandbox so Starlette `TestClient` loopback `socketpair` succeeds on Windows):
   - **`105 passed, 2 warnings in 9.72s`** (13 new test functions across 16 parametrized cases in `tests/test_reranker_service.py`; all `CrossEncoder` calls mocked cleanly with zero downloads).

---

## 6. Reproducible 20-Question A/B Evaluation Results & Measurements

Executed [`backend/evaluation/run_phase2c3_eval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/run_phase2c3_eval.py) offline over a clean snapshot of `git-analyzer` (`148` parsed source/config/infra files -> `1,127` chunks indexed into ephemeral ChromaDB + SQLite BM25 using locally cached `BAAI/bge-small-en-v1.5`), recording output in [`backend/evaluation/phase2c3_eval_results.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c3_eval_results.json):

| Metric | Mode A: Phase 2C.2 RRF Baseline (`RERANKER_ENABLED=False`) | Mode B: `RRF + ms-marco-MiniLM-L-6-v2` (`RERANKER_ENABLED=True`) |
|---|---:|---|
| **Unique-File Precision@5** | `0.3000` | **PENDING** |
| **Chunk-Level Precision@5** | `0.6400` | **PENDING** |
| **Recall@5** | `0.9083` | **PENDING** |
| **Recall@12** | `0.9500` | **PENDING** |
| **MRR** | `0.9125` | **PENDING** |
| **nDCG@10** | `0.8830` | **PENDING** |
| **Query Latency P50 / P95** | `33.65 ms` / `48.36 ms` | **PENDING** |
| **Rerank-Only Latency P50 / P95** | N/A | **PENDING** |
| **Peak Working-Set RSS** | `1,293.29 MB` *(includes indexing `bge-small` + ephemeral Chroma)* | **PENDING** |

**Status of Mode B Evaluation**: **`PENDING`** — `cross-encoder/ms-marco-MiniLM-L-6-v2` model weights are not present in the local HuggingFace cache (`~/.cache/huggingface/hub` currently holds only `BAAI/bge-small-en-v1.5`) and offline/sandboxed execution blocks network downloads. No metrics were fabricated; `RERANKER_ENABLED` remains `False` by default.

To complete the live Mode B comparison on a networked host:
```powershell
cd backend
..\.venv\Scripts\python.exe evaluation/run_phase2c3_eval.py --allow-download --output evaluation/phase2c3_eval_results.json
```

---

## 7. Known Limitations

1. **Mode B Live A/B Evaluation Pending Weight Download**: Because `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB) is not pre-cached locally and automatic weight downloads are disabled in tests/offline environments, live Mode B quality, CPU P50/P95 reranking latency, and Peak RSS delta remain to be measured with `--allow-download` before considering `RERANKER_ENABLED=True` by default.
2. **Domain Alignment & 512-Token Truncation**: `cross-encoder/ms-marco-MiniLM-L-6-v2` is trained on MS MARCO English web search passages rather than code search and truncates `[query, formatted_doc]` pairs beyond `512` BERT WordPiece tokens.
3. **Unrelated Phase 2B.3 `requirements.txt` Edge Case Observed During Eval Setup**: Running `RepositoryProfileService._parse_requirements_txt` on unpinned lines inside `backend/requirements.txt` hits `AttributeError` when regex capture group 2 is `None` (`repo_profile_service.py:635`). Left untouched to keep Phase 2C.3 strictly within scope; the evaluation runner isolates indexing to `ChunkService` + Chroma + BM25 directly.
4. **Windows Standard Sandbox + `TestClient` Loopback**: Starlette `TestClient` (`anyio` blocking portal -> `asyncio` `socketpair()`) requires running API tests outside the network-isolated Windows sandbox; non-API unit/integration tests and Ruff run fully inside the sandbox.

---

**Phase 2C.3 is complete and halted awaiting explicit approval before any Phase 2C.4+ work.**
