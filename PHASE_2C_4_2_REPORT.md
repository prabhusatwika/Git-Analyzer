# Phase 2C.4.2 Report — File Detection & Targeted Retrieval Implementation

**Date**: 2026-11-12  
**Status**: Completed (validated by **117 passed, 0 failed, 0 skipped** backend tests, clean Ruff lint check, and offline 18-case benchmark achieving **1.0000** file-detection F1, **1.0000** manifest resolution accuracy, and **9/9** targeted retrieval accuracy)  
**Scope**: Manifest-validated, path-aware, multi-file detection (`FileDetector`); boundary-aware `QuestionClassifier` extension/file detection; direct metadata/SQLite targeted file-path retrieval and round-robin multi-file merging (`ChromaService`, `BM25IndexService`, `HybridSearchService`, `SemanticSearchService`); explicit ambiguity/missing/empty-chunk handling in `RAGService`; offline evaluation suite (`phase2c4_2_eval_dataset.json`, `run_phase2c4_2_eval.py`). BGE query prefix optimization (`BGE_QUERY_PREFIX_ENABLED=True`), SQLite BM25, RRF fusion (`RRF_K=60`), and opt-in cross-encoder reranking (`RERANKER_ENABLED=False` default) remain intact. No frontend files were modified, and Phase 2C.4.3 was not started.

---

## 1. Files Changed & Created

| File | Action | Purpose |
|---|---|---|
| [`backend/app/services/rag/file_detector.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/file_detector.py) | Modified | Aligned supported extensions (`SUPPORTED_EXTENSION_NAMES`) and special filenames (`ALL_SPECIAL_FILENAMES`, including `Dockerfile`, `docker-compose.yml`/`yaml`, `compose.yml`/`yaml`, `requirements.txt`, `.gitignore`, `.env.example`/`sample`/`template`, `Makefile`, `Procfile`) with `FileParser`; added nested POSIX/Windows path normalization (`normalize_repo_path`), Next.js bracketed route matching (`[...nextauth]/route.ts`, `[id].tsx`), multi-file extraction (`detect_all`), extensionless path/framed stems, function/class identifier separation (`symbol_identifiers`, ignoring `self.`/`cls.`/`this.`), and manifest resolution (`resolve_candidate_against_manifest`, `analyze` -> `FileDetectionReport`). |
| [`backend/app/services/rag/question_classifier.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/question_classifier.py) | Modified | Replaced fragile substring checks (`".c"` in `example.com`, `".py"` in `mypy`) with boundary-aware `FileDetector.detect_all()` validation and word-boundary pattern matching; routes multi-file architectural interaction queries cleanly to `"architecture"` and explicit file queries to `"file"` with zero LLM calls. |
| [`backend/app/services/search/bm25_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/bm25_service.py) | Modified | Added `list_indexed_files(repository_id)` and `get_chunks_by_file_paths(repository_id, file_paths)` querying SQLite `chunks` ordered by `(file_path, start_line, chunk_index)` with strict `repository_id` scoping. |
| [`backend/app/services/vectorstore/chroma_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/vectorstore/chroma_service.py) | Modified | Added `list_indexed_files(repository_id, repository_name)` and `get_by_file_paths(file_paths, repository_id, repository_name)` using scoped `where={"$and": [repo_filter, {"file_path": norm_path}]}` queries to bypass vector top-k cutoffs. |
| [`backend/app/services/search/semantic_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/semantic_search_service.py) | Modified | Added `select_matching_file_indices()` enforcing normalized exact path, path-suffix, or unambiguous basename matching (blocking `a.py` -> `schema.py` suffix collisions, refusing silent choice across duplicate basenames, and isolating by `repository_id`); updated `filter_results_by_file()` to accept `str \| Sequence[str]` and optional `repository_id`. |
| [`backend/app/services/search/hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py) | Modified | Added `_infer_effective_repo_scopes()`, `list_indexed_files()`, `retrieve_chunks_for_files()`, and `retrieve_by_files_payload()` combining Chroma + BM25 chunks per resolved file with deterministic deduplication, strict repository isolation, round-robin multi-file budget allocation across files, and preserved `start_line`/`end_line`/`symbol_name`/`chunk_type`; delegated `filter_results_by_file()` to `select_matching_file_indices()`. |
| [`backend/app/services/rag/rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py) | Modified | Integrated manifest-validated `FileDetector.analyze()` combining indexed files with `RepositoryProfile` paths (`_collect_profile_files()` supporting both full relative and basename `DirectoryNode.files`); cleanly reports ambiguous basenames, missing files, and existing 0-chunk files without silent fallback to unrelated chunks; routes targeted file queries directly via `retrieve_by_files_payload()`, merges targeted chunks + hybrid search on multi-file `ANALYSIS_INTENTS` queries via `_merge_payloads()`, and preserves raw unprefixed queries for BM25/reranker/prompts alongside BGE-prefixed dense retrieval. |
| [`backend/app/services/indexing/repo_profile_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/indexing/repo_profile_service.py#L634-L635) | Modified | Guarded unpinned dependencies in `_parse_requirements_txt()` (`ver = (m.group(2) or "").strip() or None`) so `RepositoryProfileService.generate_profile()` does not raise `AttributeError` when `requirements.txt` contains packages without version constraints. |
| [`backend/tests/test_file_detection_and_targeted_retrieval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_file_detection_and_targeted_retrieval.py) | Created | Added 6 unit and integration tests covering nested paths, `[...nextauth]/route.ts`, special files, TOML/SQL/SCSS/HTML/Rust/Shell/MJS/MTS extensions, symbol separation, `.c`/`.com` & `.py`/`.mypy` boundaries, `filter_results_by_file()` suffix/ambiguity/isolation safety, direct retrieval bypassing top-k with multi-file round-robin fairness, and end-to-end `RAGService.ask()` flows + BGE/BM25/reranker query spies. |
| [`backend/evaluation/phase2c4_2_eval_dataset.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c4_2_eval_dataset.json) | Created | 18-case dataset across explicit filenames, nested paths, `[...nextauth]/route.ts`, multi-file targets (including partial-suffix disambiguation), ambiguous basenames (`page.tsx`, `layout.tsx`), NL descriptions, symbol identifiers, missing files, empty 0-chunk files (`__init__.py`), and frontend+backend targets. |
| [`backend/evaluation/run_phase2c4_2_eval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/run_phase2c4_2_eval.py) | Created | Offline reproducible evaluation runner reusing ephemeral ChromaDB, SQLite BM25, `RepositoryProfileService`, and locally cached `BAAI/bge-small-en-v1.5` (`HF_HUB_OFFLINE=1`) with only `llm_service.generate_answer` stubbed; leaves `phase2c3_eval_dataset.json` and `run_phase2c3_eval.py` untouched. |
| [`backend/evaluation/phase2c4_2_eval_results.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c4_2_eval_results.json) | Created | Recorded offline JSON results over 153 discovered files (`1,205` chunks). |
| [`FEATURE_STATUS.md`](file:///d:/git-project-finalyear/git-analyzer/FEATURE_STATUS.md) | Modified | Updated `File-Specific Retrieval` from **Broken** to **Implemented (Phase 2C.4.2)** and updated `Question Intent Classification` and `Hybrid Search, Query Expansion, RRF, Reranking`. |
| [`IMPROVEMENT_ROADMAP.md`](file:///d:/git-project-finalyear/git-analyzer/IMPROVEMENT_ROADMAP.md) | Modified | Marked Phase 2C.4.2 **Completed** and queued remaining items under Phase 2C.4.3+. |

---

## 2. Offline Evaluation Results (18-Case Benchmark)

Executed completely offline (`HF_HUB_OFFLINE=1`, locally cached `BAAI/bge-small-en-v1.5`, `BGE_QUERY_PREFIX_ENABLED=True`, `RERANKER_ENABLED=False`) over a clean snapshot of `git-analyzer` (`153` discovered files, `1,205` indexed chunks, `5` Chroma upsert batches, `153` combined manifest entries) using [`run_phase2c4_2_eval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/run_phase2c4_2_eval.py):

| Metric | Value | Notes |
|---|---:|---|
| **File-Detection Precision** | `1.0000` (`13 TP / 0 FP`) | Zero false positives on NL descriptions, `example.com`/`mypy`, missing files, or function/class identifiers (`generate_query_embedding`, `IndexingBatchError`). |
| **File-Detection Recall** | `1.0000` (`13 TP / 0 FN`) | Matched explicit names, nested paths, `[...nextauth]/route.ts`, partial suffix `api/v1/chat.py`, `pyproject.toml`, `requirements.txt`, `globals.css`, `docker-compose.yml`, and empty `backend/app/services/search/__init__.py`. |
| **File-Detection F1** | `1.0000` | — |
| **Manifest Resolution Accuracy** | `1.0000` (`18/18`) | Exact status (`resolved`, `ambiguous`, `unresolved`, `unindexed_empty`, `none`) and candidate sets across all 18 cases. |
| **Targeted Retrieval Accuracy** | `1.0000` (`9/9`) | 100% source coverage across single-file and multi-file targeted queries (`fd01`–`fd08`, `fd18`). |
| **Guardrail Cases Passed** | `4/4` | `page.tsx`, `layout.tsx`, `backend/app/nonexistent_module.py`, and `backend/app/services/search/__init__.py` returned `context_used=0` and `sources=[]` without hallucinated/unrelated chunk fallback. |
| **NL & Symbol Recall@5 / MRR** | `0.7000` / `0.7500` | `1.0000` Recall@5 & MRR on both symbol queries (`generate_query_embedding`, `IndexingBatchError`); `0.5000` Recall@5 on the 3 open-ended NL queries (`fd11`–`fd13`). |
| **Latency (Mean / P50 / P95)** | `49.53 ms` / `25.48 ms` / `116.99 ms` | Peak RSS: `1301.77 MB`. |

*(Note: During initial dataset testing, querying bare `chat.py` in `fd07` correctly surfaced a real repository ambiguity between `backend/app/api/v1/chat.py` and `backend/app/schemas/chat.py`; `fd07` was updated to test partial-suffix disambiguation `api/v1/chat.py`, which resolved cleanly.)*

---

## 3. Validation & Test Summary

1. **Ruff Lint Check** (`git-analyzer\.venv\Scripts\ruff.exe check git-analyzer\backend\app git-analyzer\backend\tests git-analyzer\backend\evaluation`):
   - **`All checks passed!`**
2. **Focused Retrieval & File-Detection Tests** (`python -m pytest` non-API subset, `52` selected):
   - **`52 passed, 4 deselected, 2 warnings in 1.47s`**
3. **Full Backend Pytest Suite** (`Set-Location D:\git-project-finalyear\git-analyzer\backend; D:\git-project-finalyear\git-analyzer\.venv\Scripts\python.exe -m pytest -v` with `BypassSandbox: true`):
   - **`117 passed, 0 failed, 0 skipped, 2 warnings in 10.36s`**
   - Warnings (pre-existing third-party): `anyio` `PytestRemovedIn10Warning` (`CallSpec2`) and `fastapi.testclient` `StarletteDeprecationWarning` (`httpx`).
   - Environment note: Running FastAPI `TestClient` tests inside the restricted Windows sandbox (`BypassSandbox: false`) hangs in Python `asyncio.ProactorEventLoop._make_self_pipe()` -> `socket.socketpair()` (`accept()`); running the full suite from `D:\git-project-finalyear\git-analyzer\backend` with `BypassSandbox: true` completes all 117 tests cleanly in `10.36s`.
4. **Scope & Unchanged Files Verification**:
   - `git diff backend/evaluation/phase2c3_eval_dataset.json backend/evaluation/run_phase2c3_eval.py`: empty (untouched).
   - No frontend files were modified in Phase 2C.4.2, and no commits or pushes were made.

---

## 4. Known Limitations (Deferred to Phase 2C.4.3+)

- **Partial Mixed Resolution**: When a single multi-file query mixes one resolved file and one ambiguous/missing file (e.g., `chat.py` + `rag_service.py`), `RAGService.ask()` retrieves context for the resolved file and injects `[NOTE: ...]` warnings into prompt context rather than halting the entire turn; full-turn ambiguity clarification for partially resolved queries remains optional UX refinement.
- **Directory-Tree Truncation Limits**: `RepositoryProfileService` defaults (`max_tree_depth=4`, `max_tree_nodes=200`, `max_files_per_dir=20`) mean very deeply nested empty/unindexed files (depth > 4, other than special config/infra/DB/doc lists) may still not appear in `profile_files`.
- **Natural-Language Question Routing & Citations**: Natural-language queries without explicit file paths still rely on rule-based `QuestionClassifier` patterns (embedding-similarity intent scoring, query expansion, `repo_profile` prompt injection, and `file_path:start-end` citation formatting are queued for Phase 2C.4.3+).
