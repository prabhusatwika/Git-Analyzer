# Phase 2C.1 Report — Hybrid Search (BM25 + Dense Vector Search)

**Date**: 2026-11-12  
**Status**: Completed and validated  
**Scope**: Phase 2C.1 only (code-aware BM25 keyword retrieval + dense vector search + modular weighted candidate fusion + indexing/disconnect lifecycle integration + search & RAG wiring)

---

## 1. Summary of Changes

### Configuration & Validation
- Updated [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py) with validated settings:
  - `BM25_STORAGE_DIR: str = "storage/bm25"`
  - `BM25_TOP_K: int = 20` (`>= 1`)
  - `DENSE_TOP_K: int = 20` (`>= 1`)
  - `HYBRID_TOP_K: int = 12` (`>= 1`)
  - `BM25_WEIGHT: float = 0.4` (`>= 0.0`, finite)
  - `DENSE_WEIGHT: float = 0.6` (`>= 0.0`, finite)
  - Model validator enforcing `BM25_WEIGHT + DENSE_WEIGHT > 0.0`.

### Code-Aware Persistent BM25 Search (`BM25IndexService`)
- Created [`backend/app/services/search/bm25_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/bm25_service.py):
  - **`tokenize_code(text)`**: Preserves exact lowercased identifiers, dotted filenames (`.env.example`, `docker-compose.yml`), and relative file paths (`src/auth/tokens.py`), while emitting `camelCase`, `PascalCase`, `snake_case`, and path sub-tokens; filters pure punctuation and common English stop words.
  - **SQLite Inverted Index per Repository**: Stored at `<BM25_STORAGE_DIR>/<slug>__<sha256_12>/bm25_index.sqlite3` (mirroring `RepositoryProfileService` slug isolation so `alice/app` and `bob/app` never collide).
  - **Lucene Okapi BM25 Scoring**: Uses positive smoothed IDF $\ln(1 + (N - df + 0.5)/(df + 0.5))$ with $k_1=1.5, b=0.75$ over `file_path + symbol_name + content`, deterministic tie-breaking `(-score, file_path, start_line, chunk_index, chunk_id)`, batched `IN` queries (`<= 500` params), and strict explicit `conn.close()` inside `try ... finally` so Windows directory cleanup never hits locked handles.
  - **Atomic Rebuild**: Writes to `.sqlite3.tmp` and swaps with `os.replace()` only upon full completion; handles empty chunk lists safely.

### Dense Retrieval Scope Extension & Hybrid Search Fusion
- Updated [`backend/app/services/search/semantic_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/semantic_search_service.py) with optional keyword-only `repository_id: str | None = None` so owner/repo-scoped hybrid searches query ChromaDB with `where={"repository_id": repository_id}` while preserving exact backward-compatible `where={"repository": repository_key}` behavior when `repository_id` is omitted.
- Created [`backend/app/services/search/hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py):
  - **Pure Modular Fusion (`fuse_weighted_candidates`)**: Kept cleanly isolated for Phase 2C.2 RRF/reranking.
  - Converts dense distances via $1 / (1 + \max(0, d)) \in (0, 1]$, max-normalizes BM25 scores within the BM25 candidate set, computes normalized weighted average `(dense_weight * s_dense + bm25_weight * s_bm25) / (dense_weight + bm25_weight)`, deduplicates by canonical `chunk_id` with metadata composite fallback, merges missing metadata, and preserves `distance = 1.0 - hybrid_score` for drop-in Chroma compatibility.
  - Falls back cleanly when one retriever returns no results (e.g., empty ChromaDB still returns BM25 hits; missing BM25 index still returns dense hits).
  - Resolves unambiguous short repository names from dense `repository_id` metadata for legacy `/api/v1/search` callers without risking cross-owner bleed.

### Indexing Lifecycle, Deletion Cleanup, Search API & RAG Integration
- Updated [`backend/app/services/indexing/repository_indexing_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/indexing/repository_indexing_service.py) and [`backend/app/services/embeddings/embedding_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/embeddings/embedding_service.py) to build the BM25 index **after** `persist_chunks_in_batches()` succeeds (so `IndexingBatchError` leaves prior BM25 state intact and never publishes partial failed indexes), and exposed `delete_repository_bm25_index()`.
- Updated [`backend/app/api/v1/repositories.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/api/v1/repositories.py) (`DELETE /api/v1/repositories/current`) to remove the BM25 index alongside ChromaDB vectors and `repo_profile.json`.
- Wired `HybridSearchService` into [`backend/app/services/rag/rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py) and [`backend/app/api/v1/search.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/api/v1/search.py) while preserving all existing API request/response schemas and `GET /api/v1/search/debug/{repository_name}` behavior.
- Isolated BM25 storage paths to `tmp_path` in existing test suites (`test_chunk_service.py`, `test_repo_profile_service.py`, `test_batched_indexing.py`).

---

## 2. Verification Results

- **Linter**: `..\.venv\Scripts\ruff.exe check app tests` → **`All checks passed!`**
- **Full Backend Test Suite**: `..\.venv\Scripts\python.exe -m pytest -v` → **`75 passed, 2 warnings in 7.72s`**
  - New tests added:
    - [`backend/tests/test_bm25_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_bm25_service.py) (4 test suites covering code tokenization, exact symbol/error/filepath/config search, Lucene small-corpus IDF, repository isolation, stale replacement, deletion handle cleanup, empty chunks & parameter validation)
    - [`backend/tests/test_hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_hybrid_search_service.py) (7 test suites covering settings validation, weighted fusion math & weight flips, deduplication with and without IDs, end-to-end Ephemeral ChromaDB + BM25 isolation, atomic non-publication on `IndexingBatchError`, `RAGService` integration, and `/api/v1/search` + `DELETE /api/v1/repositories/current` API verification)
- **Real Codebase Dry Run (`backend/app`)**: Chunked 57 files (`558` chunks) and queried temporary BM25 index for exact class (`IndexingBatchError`), function (`fuse_weighted_candidates`), and filename (`bm25_service.py`) targets; top hits matched the exact files deterministically.

---

## 3. Out of Scope / Deferred to Phase 2C.2+

- Reciprocal Rank Fusion (`RRF`, `k=60`) and local cross-encoder reranking.
- BGE query prefix injection, path-aware `FileDetector` / direct `file_path` filtering, and `QuestionClassifier` upgrades.
- Grounded line-level citation schema changes (`start_line`, `end_line`, `score`), prompt updates, or frontend UI updates.
