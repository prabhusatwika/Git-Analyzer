# Phase 2B.4 Report — Batched Embeddings & Vector Upserts

**Status**: **Phase 2B.4 Complete** (stopping for review before Phase 2C).

---

## 1. Files Modified & Created

- **Modified**: `backend/app/core/config.py` — Added `EMBEDDING_BATCH_SIZE` (`64`), `VECTOR_UPSERT_BATCH_SIZE` (`256`), and Pydantic `field_validator` (`>= 1`).
- **Modified**: `backend/app/services/embeddings/local_embedding_service.py` — Added `DEFAULT_EMBEDDING_DIMENSION = 384`, batch size validation, and ordered `generate_embeddings(...)` with count, 384-dimension, finite-float, and empty-input handling while preserving lazy-loaded cached singleton `BAAI/bge-small-en-v1.5` and `generate_embedding()`.
- **Modified**: `backend/app/services/chunking/chunk_service.py` — Replaced random `uuid.uuid4()` chunk IDs with `ChunkService.build_deterministic_chunk_id(repository_id, relative_path, chunk_index)`, added SHA-256 `file_hash` and `content_hash` fingerprints on chunks + `file_fingerprints` summary, and forwarded `file_hash`/`content_hash` in `build_chroma_metadata()`.
- **Modified**: `backend/app/services/vectorstore/chroma_service.py` — Added batch `upsert_embeddings(...)`, `get_vector_ids(...)` (metadata-filtered ID lookup with `include=[]`), `delete_by_ids(...)`, and `delete_by_repository(...)` with `upsert_batch_size` bounds and length validation.
- **Modified**: `backend/app/services/indexing/repository_indexing_service.py` — Added `IndexingBatchError`, `persist_chunks_in_batches(...)`, bounded batch loop in `RepositoryIndexingService.index_repository(...)`, stale-vector cleanup after full completion, and `repository_id`-scoped `delete_repository_embeddings(...)`.
- **Modified**: `backend/app/services/embeddings/embedding_service.py` — Updated `EmbeddingService.create_embeddings(...)` to reuse `persist_chunks_in_batches(...)` while preserving `EmbeddingResponse` fields and `repo_profile.json` updates.
- **Modified**: `backend/app/api/v1/repositories.py` — Updated `DELETE /api/v1/repositories/current` to pass `repository_id` cleanly to `delete_repository_embeddings(...)`.
- **Created**: `backend/tests/test_batched_indexing.py` (11 tests covering batching, validation, upserts, stale pruning, isolation, failures, retries, and API disconnect protection).
- **Updated**: `FEATURE_STATUS.md`, `IMPROVEMENT_ROADMAP.md`
- **Created**: `PHASE_2B_4_REPORT.md`

*(No frontend, Ollama/LLM config, RAG retrieval/ranking/BM25, file discovery/chunking splitting, or profile detection logic was modified.)*

---

## 2. Architecture & Batch Processing Design

- **Outer Bounded Pipeline (`persist_chunks_in_batches`)**:
  - Rather than materializing embeddings for an entire repository at once, chunks are processed in outer slices of `VECTOR_UPSERT_BATCH_SIZE` (`256` default).
  - Within each upsert slice, `LocalEmbeddingService.generate_embeddings(..., batch_size=EMBEDDING_BATCH_SIZE)` encodes chunk texts in inner batches of `64` using `model.encode(batch_texts, batch_size=..., normalize_embeddings=True)`.
  - Each slice is immediately persisted via `ChromaService.upsert_embeddings(...)` and its transient embedding list falls out of scope before the next slice begins, bounding peak vector memory to `O(VECTOR_UPSERT_BATCH_SIZE * 384)`.
- **Lazy Singleton & Backward Compatibility**:
  - `LocalEmbeddingService` continues lazy-loading `BAAI/bge-small-en-v1.5` into `_MODEL_CACHE` only on first inference; `generate_embeddings([])` returns `[]` without loading weights.
  - Existing unit-test mocks that implement only `generate_embedding()` or `add_embedding()` continue working cleanly via `_has_callable_attr` / collection detection, without losing strict batch execution on real services and specced mocks.

---

## 3. Deterministic Vector ID Strategy & Re-Indexing Behavior

- **Vector ID Format**: `chunk_<sha256_32>` computed from `f"{repository_id}\0{relative_path}\0{chunk_index}"`.
- **Idempotency & In-Place Updates**:
  - Repeating an index over unchanged files targets identical IDs via `collection.upsert(...)`, producing **0 duplicates**.
  - Editing a file's contents overwrites modified chunks in-place at their deterministic IDs with updated embeddings, text, `file_hash`, and `content_hash`.
- **Stale Vector Pruning & Isolation**:
  - Before starting batch writes, `persist_chunks_in_batches` records existing vector IDs filtered strictly by `where={"repository_id": resolved_repo_id}` (`include=[]`).
  - Only **after every upsert batch succeeds**, `stale_ids = sorted(existing_ids - current_ids)` are deleted in batches. Deleted files, renamed files, or shrunken files with fewer chunks are cleanly pruned without touching other repositories (e.g., `alice/app` vs `bob/app`) stored in the same Chroma collection.

---

## 4. Failure, Partial Persistence & Retry Handling

- If any embedding or ChromaDB upsert batch fails:
  1. `logger.error(..., exc_info=True)` logs the repository ID, failed batch index, chunk range, and `stored_before_failure` count.
  2. All previously completed upsert batches (`0 .. k-1`) remain persisted in ChromaDB (zero silent rollback or loss of successful work).
  3. **Stale deletion is skipped** and `repo_profile.json` is **not** updated/overwritten, preventing accidental deletion of valid untouched chunks or corrupting collection/profile consistency.
  4. `IndexingBatchError` (subclass of `RuntimeError`) propagates to callers (`POST /api/v1/repositories/public`), preventing `current_repository_service.save(repository)` from marking an incomplete repository as connected/indexed.
  5. Retrying indexing runs deterministically over the same vector IDs, finishes remaining chunks without duplicates, cleans up any obsolete vectors, and writes the final `repo_profile.json`.

---

## 5. Configuration Changes

| Setting | Location | Default | Validation |
|---|---|---|---|
| `EMBEDDING_BATCH_SIZE` | `backend/app/core/config.py` | `64` | Pydantic `field_validator` & service constructor require integer `>= 1` |
| `VECTOR_UPSERT_BATCH_SIZE` | `backend/app/core/config.py` | `256` | Pydantic `field_validator` & service constructor require integer `>= 1` |

---

## 6. Incremental Indexing Groundwork (Remaining Work for Phase 3)

- **Implemented Groundwork in Phase 2B.4**:
  - Deterministic vector IDs keyed by `(repository_id, relative_path, chunk_index)`.
  - Per-file SHA-256 `file_hash` and per-chunk SHA-256 `content_hash` stored on chunk outputs (`file_fingerprints` map in `ChunkService.create_chunks`) and persisted as ChromaDB scalar metadata.
  - Repository-scoped vector ID lookup (`ChromaService.get_vector_ids`) and batched stale-ID deletion (`ChromaService.delete_by_ids`).
- **What Remains Necessary for True Incremental Indexing (Phase 3)**:
  1. Persist `(repository_id, relative_path, commit_sha, file_hash)` manifest records in PostgreSQL (alongside actual `git pull`/re-clone support in `CloneService`).
  2. Diff incoming file hashes against the persisted manifest: embed/upsert only newly added or changed files (`old_file_hash != new_file_hash`) and delete vectors for deleted files or shrunk chunk tails (`chunk_index >= new_chunk_count`).
  3. Recompute `repo_profile.json` cleanly when files/manifests change (which already takes `<50ms` offline via `FileParser` + `chunks` metadata when chunk dicts are retained or reconstructed).

---

## 7. Verification & Exact Results

| Check | Command | Environment | Exact Result |
|---|---|---|---|
| Backend Lint | `..\.venv\Scripts\ruff.exe check app tests` | Sandbox | **`All checks passed!`** (exit 0) |
| Focused Phase 2B.4 + Embedding + Chunking Tests | `..\.venv\Scripts\python.exe -m pytest tests/test_batched_indexing.py tests/test_local_embedding_service.py tests/test_chunk_service.py -k "not api" -v` | Sandbox | **`20 passed, 1 deselected, 2 warnings in 5.32s`** (exit 0) |
| Real-Codebase Batched Indexing Dry-Run (`backend/app`) | `RepositoryIndexingService.index_repository('app', repository_id='owner/backend-app')` twice into `ChromaService(client=EphemeralClient())` | Sandbox (fake 384-dim `SentenceTransformer.encode`) | **Run 1**: 55 files -> `497 chunks`, `497 stored`, `2 batches` (`256 + 241`), `8 encode()` calls (`batch_size=64`); **Run 2 (re-index)**: `497` total vectors (0 duplicates), `stale_deleted=0` |
| Complete Backend Pytest Suite | `..\.venv\Scripts\python.exe -m pytest -v` | Outside Sandbox (`BypassSandbox: true`) | **`64 passed, 2 warnings in 6.14s`** (exit 0) |

*(Note: The 2 warnings are pre-existing `anyio` and `starlette.testclient` deprecation notices. Tests requiring FastAPI `TestClient` run outside the Windows sandbox due to Python 3.12 `socket.socketpair()` restrictions.)*

---

## 8. Known Limitations

1. **Full Re-Embed on File Changes (Pre-Phase 3)**: While deterministic IDs, `file_hash`, and `content_hash` are now stored and stale vectors are pruned, `index_repository` still re-embeds all chunks of a repository on each call until PostgreSQL manifest diffing and `CloneService` repo refresh are implemented in Phase 3.
2. **Legacy Pre-2B.4 Vectors**: Vectors persisted prior to Phase 2B.4 with random UUID IDs under short `repository` name without `repository_id` metadata are not matched by `where={"repository_id": ...}` cleanup; re-indexing from a clean collection (or disconnecting via legacy short name once) removes them cleanly.
3. **Phase 2C Deferred**: Hybrid retrieval (BM25 + dense RRF), BGE query prefix, reranking, and `repo_profile.json` RAG prompt injection remain scoped for Phase 2C.
