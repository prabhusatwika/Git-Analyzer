# Phase 2A Report — Stabilization & Critical Fixes

**Status**: **Phase 2A Complete** (awaiting review before proceeding to Phase 2B).

---

## 1. Test Count Reconciliation (Baseline 5 vs. 9 vs. 21)

- **True Pre-Modification Baseline (`5 passed, 0 failed`)**:
  - `tests/test_health.py` (2 tests) + `tests/test_repositories.py` (3 tests) = **5 baseline tests**, executed outside the sandbox before any source file edits.
- **Intermediate Lazy-Loading Checkpoint (`9 passed, 0 failed`)**:
  - 5 baseline tests + 4 new tests in `tests/test_local_embedding_service.py` = **9 tests**.
- **Final Phase 2A Suite (`21 passed, 0 failed`)**:
  - 5 baseline tests + 4 lazy-embedding tests + 12 new Phase 2A unit/route/GitHub tests (`test_llm_service.py` [2], `test_chunk_service.py` [3], `test_semantic_search_service.py` [3], `test_routes.py` [2], `test_github_and_current_repo.py` [2]) = **21 tests**.

---

## 2. All Modified & Created Files

### Backend Modified
- `backend/app/services/embeddings/local_embedding_service.py` — Thread-safe lazy loading and shared model cache for `BAAI/bge-small-en-v1.5`.
- `backend/app/core/config.py` — Added `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_TEMPERATURE`, `OLLAMA_TOP_P`, `INDEX_MAX_FILES`, `INDEX_MAX_FILE_SIZE_BYTES`, `INDEX_MAX_TOTAL_BYTES`.
- `backend/app/services/llm/llm_service.py` — Configured Ollama `options` (`num_ctx=8192`, `temperature=0.1`, `top_p=0.9`) via `Settings` with optional constructor overrides.
- `backend/app/services/chunking/chunk_service.py` — Removed `files[:100]` truncation; enforced configurable file count, per-file byte size, and total byte budget limits with deterministic sorting and warning logs explaining every skipped file.
- `backend/app/services/search/semantic_search_service.py` — Removed redundant pre-query `collection.get()` call while preserving repository filtering, empty-collection short-circuiting, and response structure.
- `backend/app/main.py` — Removed duplicate `chat_router` mount.
- `backend/app/api/v1/router.py` — Removed duplicate `search_router` import and mount.
- `backend/app/schemas/github_repository.py` — Added optional `updated_at: str | None = None` to `RepositoryResponse`.
- `backend/app/services/github/github_service.py` — Populated `updated_at` from GitHub REST API payload.
- `backend/app/services/repository/current_repository_service.py` — Persisted `updated_at` in `storage/current_repository.json`.

### Backend Tests Created
- `backend/tests/test_local_embedding_service.py` (4 tests)
- `backend/tests/test_llm_service.py` (2 tests)
- `backend/tests/test_chunk_service.py` (3 tests)
- `backend/tests/test_semantic_search_service.py` (3 tests)
- `backend/tests/test_routes.py` (2 tests)
- `backend/tests/test_github_and_current_repo.py` (2 tests)

### Frontend Modified
- `frontend/src/lib/dashboard/data.ts` — Added `updated_at` mapping from `/repositories/current` instead of hardcoding `""`.
- `frontend/src/app/dashboard/ai-chat/page.tsx` — Standardized `repositoryName` to `connectedRepository?.fullName ?? ""` and added `key` prop on `AiChatSection`.
- `frontend/src/app/dashboard/page.tsx` — Added `key={data.connectedRepository?.fullName ?? "no-repo"}` on `AiChatSection`.
- `frontend/src/components/dashboard/connected-repo-card.tsx` — Added safe `formatRelativeTime()` validation preventing `NaN years ago` and displaying `"Updated date unavailable"` when timestamp is missing or invalid.
- `frontend/src/components/dashboard/ai-chat-section.tsx` — Reset `messages`, `question`, `error`, and `loading` on `repositoryName`/`enabled` changes; added sequence/mounted/repository refs to discard stale in-flight async responses; replaced unsupported commit/PR/ownership welcome claims with accurate code-analysis description.

### Documentation Updated
- `FEATURE_STATUS.md`
- `IMPROVEMENT_ROADMAP.md`
- `PHASE_2A_REPORT.md`

---

## 3. Completed Improvements Summary

1. **Lazy-Loaded Shared Embedding Model**: `import app.main` no longer loads `sentence_transformers` or contacts HuggingFace; `LocalEmbeddingService` shares one thread-safe cached `BAAI/bge-small-en-v1.5` instance across all callers.
2. **Ollama Configuration**: `LLMService.generate_answer()` passes `options={"num_ctx": 8192, "temperature": 0.1, "top_p": 0.9}` using `llama3.2` and configurable `Settings`.
3. **Indexing Safety Limits**: Removed `files[:100]` in `ChunkService`; introduced configurable `INDEX_MAX_FILES` (1000), `INDEX_MAX_FILE_SIZE_BYTES` (1 MiB), and `INDEX_MAX_TOTAL_BYTES` (25 MiB) with explicit `logger.warning` reasons for skipped files.
4. **ChromaDB Search Optimization**: Eliminated full-repository `collection.get()` before `collection.query()` and skipped embedding generation when `collection.count() == 0`.
5. **Router Deduplication**: Ensured `chat_router` and `search.router` are registered exactly once across `app.routes` and OpenAPI.
6. **Frontend Repo Consistency & Safe Timestamps**: Standardized `owner/repository` `fullName` between `/dashboard` and `/dashboard/ai-chat`; wired GitHub `updated_at` and guarded missing/invalid dates against `NaN`.
7. **Chat Isolation & Welcome Copy**: Cleared chat state and canceled stale async callbacks across repository switches; updated banner to describe indexed repository code exploration, features, technologies, and improvements only.

---

## 4. Test Commands & Exact Results

| Layer | Command | Environment | Exact Result | Baseline Comparison |
|---|---|---|---|---|
| Backend Lint | `..\.venv\Scripts\ruff.exe check app tests` | Sandbox | `All checks passed!` (exit 0) | Clean (0 new or existing lint errors) |
| Backend Full Suite | `..\.venv\Scripts\python.exe -m pytest -v` | Outside Sandbox (`BypassSandbox: true`) | **`21 passed, 2 warnings in 95.54s`** (exit 0) | Baseline: `5 passed, 0 failed`; Phase 2A: `21 passed, 0 failed` (+16 tests, 0 regressions; 2 pre-existing `anyio`/`starlette` deprecation warnings) |
| Frontend Typecheck | `npm --prefix frontend run typecheck` (`tsc --noEmit`) | Sandbox | Passed with **0 errors** (exit 0) | Baseline: 0 errors → 0 errors |
| Frontend Lint | `npm --prefix frontend run lint` (`eslint`) | Sandbox | Passed with **0 errors, 9 warnings** (exit 0) | Baseline: 0 errors, 9 warnings (pre-existing unused vars in `page.tsx`, `connect-repo-button.tsx`, `connected-repo-card.tsx`, `hero.tsx` and `<img>` in `robot-mascot.tsx`) → 0 new warnings |

*(Note: Frontend has no automated unit/component test runner configured in `frontend/package.json` (`dev`, `build`, `start`, `lint`, `typecheck` only); verified statically via `tsc --noEmit` and `eslint` without adding new dependencies.)*

---

## 5. Remaining Limitations & Unresolved Issues

1. **Pre-existing `storage/current_repository.json`**: Existing cached repo metadata on disk lacks `"updated_at"` until a repository is newly connected; the UI now displays `"Updated date unavailable"` safely in that case.
2. **Deferred to Phase 2B**:
   - `FileParser` (`backend/app/services/parser/file_parser.py`) still excludes `.json`, `.yml`/`.yaml`, `.toml`, `Dockerfile`, `.sql`, etc., and walks ignored dirs before filtering.
   - `ChunkService` still uses fixed 1200-char slicing without AST boundaries, line numbers, or batched embeddings.
   - No deterministic repository structure/tech-stack profile is generated at index time.
3. **Deferred to Phase 2C**:
   - Retrieval remains dense-only without BM25/hybrid search, query expansion, RRF, reranking, BGE query prefix, or path-aware file filtering.
   - `PromptService` still contains hardcoded Firebase hints in the `technology` prompt; `sources` are not line-numbered or citation-verified.
4. **Deferred to Phase 3**:
   - Active repository flow still uses global `storage/current_repository.json` rather than per-user PostgreSQL `ConnectedRepository` records, Chroma keys by short `repo.name`, private GitHub cloning is unimplemented, `INTERNAL_API_SECRET` is unchecked, and chat history is ephemeral in browser state.
5. **Environment Constraint**:
   - Windows sandbox blocks `socket.socketpair()` loopback `accept()`, so FastAPI `TestClient` tests require running `pytest` outside the sandbox (`BypassSandbox: true`).
   - 9 pre-existing ESLint warnings remain in existing untouched/pre-existing frontend lines (`hero.tsx`, `page.tsx`, `robot-mascot.tsx`, `connect-repo-button.tsx`, `connected-repo-card.tsx`).
