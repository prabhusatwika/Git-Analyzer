# Improvement Roadmap — Git-Analyzer

All phases below preserve the existing stack (Next.js 15, React, TypeScript, FastAPI, PostgreSQL, ChromaDB, Sentence Transformers, Ollama + Llama 3.2) and avoid paid external LLM APIs.

---

## Priority Matrix & Implementation Sequence

| Phase | Focus | Primary Goal | Status / Impact |
|---|---|---|---|
| **Phase 2A** | Quick Fixes & Correctness | Lazy-load embedding cache, Ollama `num_ctx`/`temperature`/`top_p` config, indexing safety limits (removing `[:100]`), Chroma query optimization, router deduplication, frontend `fullName`/`updatedAt`/chat reset & accurate welcome copy | **Completed** / Critical impact |
| **Phase 2B.1** | File Parsing & Safety Architecture | Support 13 languages + config/infra/DB/asset files, exclude secrets/binaries, pre-descent dir pruning, `.gitignore` rules, pre-read size/budget checks, file categories & relative paths | **Completed** / High impact |
| **Phase 2B.2** | Intelligent Code Chunking | Line-numbered Python AST + structural language-aware chunking, exact line ranges & symbol/type Chroma metadata | **Completed** / High impact |
| **Phase 2B.3** | Repository Structure Understanding | Deterministic per-repo `repo_profile.json` (bounded directory tree, languages, parsed dependencies, evidence-backed frameworks/technologies/DBs, entry points, README summary) integrated with indexing & cleanup | **Completed** / High impact |
| **Phase 2B.4** | Batched Indexing Performance | Batched embeddings (`EMBEDDING_BATCH_SIZE`), bounded ChromaDB upserts (`VECTOR_UPSERT_BATCH_SIZE`), deterministic IDs, stale-vector pruning, `IndexingBatchError` guard, SHA-256 fingerprints | **Completed** / High impact |
| **Phase 2C.1** | Hybrid Search (BM25 + Dense) | Code-aware persistent Okapi BM25 index (`bm25_service.py`), configurable weighted hybrid fusion & deduplication (`hybrid_search_service.py`), indexing/disconnect lifecycle integration, wired into `RAGService` & `/api/v1/search` | **Completed** / **High impact** |
| **Phase 2C.2** | Reciprocal Rank Fusion (RRF) | Standalone 1-based RRF fusion (`fuse_rrf_candidates`, `RRF_K=60`), validated `HYBRID_FUSION_METHOD` (`"rrf"` default / `"weighted"` baseline preserved), intra/cross-list deduplication, metadata merge, deterministic tie-breaking | **Completed** / **High impact** |
| **Phase 2C.3** | Local Cross-Encoder Reranking | Thread-safe lazy cached `LocalRerankerService` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), validated config (`RERANKER_ENABLED=False` default), metadata-formatted scoring & fail-safe RRF fallback in `HybridSearchService`, 20-question eval benchmark | **Completed** *(opt-in)* / **High impact** |
| **Phase 2C.4.1** | BGE Query Prefix Optimization | Configurable `BAAI/bge-small-en-v1.5` query instruction (`generate_query_embedding()`), mock-safe `SemanticSearchService` routing, raw BM25/reranker/passage preservation, 4-way offline A/B benchmark (`Recall@5` 0.9083 → 0.9625, `BGE_QUERY_PREFIX_ENABLED=True` default) | **Completed** / **High impact** |
| **Phase 2C.4.2** | File Detection & Targeted Retrieval | Manifest-validated path-aware multi-file `FileDetector` (`[...nextauth]/route.ts`, special & config files, symbol separation), direct Chroma/BM25 file lookup (`retrieve_by_files_payload`), boundary-aware `QuestionClassifier`, safe `filter_results_by_file()`, ambiguity/missing/empty-chunk handling without silent fallback | **Completed** / **High impact** |
| **Phase 2C.4.3** | BM25 Query Expansion & Opt-In File Diversity | Deterministic BM25-only NL query cleanup & scoped code-alias expansion (`BM25_QUERY_EXPANSION_ENABLED=False` default), `FileDetector` NL false-ambiguity fix (`nl15`), opt-in soft per-file diversity cap (`HYBRID_MAX_CHUNKS_PER_FILE=2`, `apply_file_diversity=False` default, enabled for general NL queries in `RAGService`) | **Implemented** *(Stages 1–2)* / **High impact** |
| **Phase 2C.4.3+** | Classifier, Profile Injection & Citations | Combined 2×2 external eval, embedding-similarity intent classifier upgrade, token-budgeted `repo_profile` prompt injection, line-level citations | Medium effort / **High impact** |
| **Phase 3** | Persistence, Isolation & Async Scale | Unify PostgreSQL per-user repos, private repo OAuth cloning, persisted per-repo chat history, incremental indexing, background jobs | Higher effort / **Production readiness** |
| **Phase 4** | Deep Code Intelligence & Polish | Import/dependency relationship graph, static bug/risk signals, real repo stats/activity, streaming chat responses, RAG eval suite | Medium-High effort / **Differentiation** |

---

## Detailed Phase Breakdown

### Phase 2A — Immediate Fixes & Stabilization (**Completed**)

0. **Lazy-Load & Cache `LocalEmbeddingService` — Completed**
   - **Exact file**: `backend/app/services/embeddings/local_embedding_service.py`
   - **Outcome**: Deferred `SentenceTransformer("BAAI/bge-small-en-v1.5")` load until first `generate_embedding()` call using a thread-safe shared `_MODEL_CACHE`, eliminating eager 4× model loading on `app.main` import.

1. **Fix `num_ctx` & Sampling Parameters in Ollama — Completed**
   - **Exact files**: `backend/app/core/config.py`, `backend/app/services/llm/llm_service.py`
   - **Outcome**: Passed configurable `options={"num_ctx": 8192, "temperature": 0.1, "top_p": 0.9}` via `Settings` (`OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_TEMPERATURE`, `OLLAMA_TOP_P`).

2. **Remove `[:100]` File Cap, Redundant Chroma `.get()`, & Duplicate Routers — Completed**
   - **Exact files**: `backend/app/core/config.py`, `backend/app/services/chunking/chunk_service.py`, `backend/app/services/search/semantic_search_service.py`, `backend/app/main.py`, `backend/app/api/v1/router.py`
   - **Outcome**: Replaced `files[:100]` with configurable safety limits (`INDEX_MAX_FILES=1000`, `INDEX_MAX_FILE_SIZE_BYTES=1_048_576`, `INDEX_MAX_TOTAL_BYTES=26_214_400`) and warning logs for skipped files; removed pre-query `collection.get()`; removed duplicate `chat_router` and `search_router` mounts.

3. **Fix Frontend Repo Consistency, `NaN years ago`, Chat Reset & Welcome Copy — Completed**
   - **Exact files**: `backend/app/schemas/github_repository.py`, `backend/app/services/github/github_service.py`, `backend/app/services/repository/current_repository_service.py`, `frontend/src/lib/dashboard/data.ts`, `frontend/src/app/dashboard/ai-chat/page.tsx`, `frontend/src/app/dashboard/page.tsx`, `frontend/src/components/dashboard/connected-repo-card.tsx`, `frontend/src/components/dashboard/ai-chat-section.tsx`
   - **Outcome**: Standardized `fullName` across dashboard and AI chat pages; wired GitHub `updated_at` end-to-end and guarded `formatRelativeTime()` against empty/invalid timestamps; reset chat state + invalidated stale in-flight requests on `repositoryName` change; updated welcome text to describe only supported code analysis capabilities.

---

### Phase 2B.1 — File Parsing & Indexing Architecture (**Completed**)

- **Exact files**: `backend/app/services/parser/file_parser.py`, `backend/app/services/chunking/chunk_service.py`
- **Outcome**: Added support for 13 programming languages plus config/infra/DB/doc/frontend assets (`Dockerfile`, `docker-compose`, `.env.example`, `.gitignore`, `requirements.txt`, `.json`, `.yaml`/`.yml`, `.toml`, `.ini`, `.xml`, `.sql`, `.html`, `.css`, `.scss`, `.sh`, `.md`); blocked secrets/credentials/lockfiles/minified/binary files; switched to `os.walk` with in-place ignored-dir pruning and `.gitignore` matching; enforced `Settings` safety limits before file reads; classified files into 6 categories with deterministic relative paths.

### Phase 2B.2 — Intelligent & Syntax-Aware Code Chunking (**Completed**)

- **Exact files**: `backend/app/services/chunking/language_chunkers.py`, `backend/app/services/chunking/chunk_service.py`, `backend/app/core/config.py`, `backend/app/services/embeddings/embedding_service.py`, `backend/app/services/indexing/repository_indexing_service.py`, `backend/app/services/rag/rag_service.py`
- **Outcome**: Replaced naive 1200-char slicing with Python `ast`-based chunking (plus syntax-error fallback), string/comment-aware structural boundary chunking for 12 additional programming languages, configuration/infrastructure formats, SQL (preserving `$$...$$`/string semicolons), Markdown (ignoring `#` inside code fences), and HTML/CSS/SCSS; preserves exact 1-indexed `start_line`/`end_line`, applies line-overlap only inside oversized blocks, and forwards ChromaDB-safe metadata (`symbol_name` normalized to `""` when empty) while preserving nested relative paths in `RAGService._get_relative_path`.

### Phase 2B.3 — Repository Structure Understanding (**Completed**)

- **Exact files**: `backend/app/schemas/repo_profile.py`, `backend/app/services/indexing/repo_profile_service.py`, `backend/app/services/chunking/chunk_service.py`, `backend/app/services/indexing/repository_indexing_service.py`, `backend/app/services/embeddings/embedding_service.py`, `backend/app/api/v1/repositories.py`, `backend/app/core/config.py`
- **Outcome**: Implemented deterministic `RepositoryProfile` / `repo_profile.json` extraction (reusing `FileParser` discovery & Phase 2B.2 chunk hints without duplicate traversal), cross-ecosystem dependency parsers (`npm`/`pnpm`/`yarn`/`bun`, `pip`/`poetry`/`uv`, `go`, `cargo`, `maven`, `gradle`, `composer`, `bundler`), evidence-backed framework/technology/database detection, bounded `DirectoryNode` trees, entry-point & README extraction, isolated per-repository profile storage, `GET /api/v1/repositories/current/profile`, and cleanup on disconnect.

### Phase 2B.4 — Batched Embeddings & Indexing Throughput (**Completed**)

- **Exact files**: `backend/app/core/config.py`, `backend/app/services/embeddings/local_embedding_service.py`, `backend/app/services/chunking/chunk_service.py`, `backend/app/services/vectorstore/chroma_service.py`, `backend/app/services/indexing/repository_indexing_service.py`, `backend/app/services/embeddings/embedding_service.py`, `backend/app/api/v1/repositories.py`
- **Outcome**: Added validated `EMBEDDING_BATCH_SIZE=64` and `VECTOR_UPSERT_BATCH_SIZE=256`; implemented ordered `LocalEmbeddingService.generate_embeddings()` with count/384-dim/finite validation; switched to deterministic `chunk_<sha256_32>` IDs plus `file_hash`/`content_hash` fingerprints; implemented bounded `ChromaService.upsert_embeddings()`, stale-vector cleanup after full batch completion, strict `repository_id` scoping, and `IndexingBatchError` protection against partial persistence marking a repo complete.

---

### Phase 2C.1 — Hybrid Search (BM25 + Dense Vector Search) (**Completed**)

- **Exact files**: `backend/app/core/config.py`, `backend/app/services/search/bm25_service.py`, `backend/app/services/search/hybrid_search_service.py`, `backend/app/services/search/semantic_search_service.py`, `backend/app/services/indexing/repository_indexing_service.py`, `backend/app/services/embeddings/embedding_service.py`, `backend/app/services/rag/rag_service.py`, `backend/app/api/v1/search.py`, `backend/app/api/v1/repositories.py`
- **Outcome**: Implemented zero-dependency persistent per-repository SQLite inverted-index Okapi BM25 retrieval with code-aware camelCase/PascalCase/snake_case/path tokenization, modular weighted hybrid candidate fusion (`BM25_WEIGHT=0.4`, `DENSE_WEIGHT=0.6`, `BM25_TOP_K=20`, `DENSE_TOP_K=20`, `HYBRID_TOP_K=12`), `chunk_id` + metadata-fallback deduplication, `repository_id` scoping across both retrievers, atomic BM25 rebuild strictly after vector batch persistence, disconnect deletion cleanup, and drop-in wiring into `RAGService` and `POST /api/v1/search`.

### Phase 2C.2 — Reciprocal Rank Fusion (RRF) (**Completed**)

- **Exact files**: `backend/app/core/config.py`, `backend/app/services/search/hybrid_search_service.py`, `backend/tests/test_rrf_fusion.py`, `backend/tests/test_hybrid_search_service.py`
- **Outcome**: Added independent `fuse_rrf_candidates()` implementing 1-based Reciprocal Rank Fusion ($\sum 1 / (k + \text{rank})$) with `RRF_K=60` and validated `HYBRID_FUSION_METHOD` (`"rrf"` default, `"weighted"` preserved cleanly), intra- and cross-retriever deduplication by canonical `chunk_id` + metadata fallback, metadata merging, deterministic tie-breaking, and full Chroma-compatible `search()` / `RAGService` / API compatibility.

### Phase 2C.3 — Local Cross-Encoder Reranking (**Completed — Opt-In by Default**)

- **Exact files**: `backend/app/core/config.py`, `backend/app/services/search/reranker_service.py`, `backend/app/services/search/hybrid_search_service.py`, `backend/tests/test_reranker_service.py`, `backend/evaluation/phase2c3_eval_dataset.json`, `backend/evaluation/run_phase2c3_eval.py`
- **Outcome**: Implemented `LocalRerankerService` wrapping `sentence_transformers.CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU default, Apache-2.0) with strict lazy loading, thread-safe `_RERANKER_CACHE`, validated config bounds/devices (`RERANKER_ENABLED=False` default), metadata-header scoring without mutating chunks, monotonic logits-to-distance mapping preserving original RRF scores/ranks and `ANALYSIS_INTENTS` `top_k=20`, fail-safe warning fallback to RRF ordering on load/inference failure, and a 20-question A/B evaluation framework.

### Phase 2C.4.1 — BGE Query Prefix Optimization (**Completed**)

- **Exact files**: `backend/app/core/config.py`, `backend/app/services/embeddings/local_embedding_service.py`, `backend/app/services/search/semantic_search_service.py`, `backend/evaluation/run_phase2c3_eval.py`, `backend/evaluation/phase2c4_1_eval_results.json`, `backend/tests/test_local_embedding_service.py`, `backend/tests/test_semantic_search_service.py`, `backend/tests/test_hybrid_search_service.py`
- **Outcome**: Added `BGE_QUERY_PREFIX_ENABLED` and `BGE_QUERY_PREFIX="Represent this sentence for searching relevant passages: "` (preserving trailing space); added `LocalEmbeddingService.generate_query_embedding()` scoped strictly to `BAAI/bge-small-en-v1.5` while keeping `generate_embedding()` and `generate_embeddings()` unprefixed; integrated mock-safe dispatch into `SemanticSearchService.search()` leaving BM25, RRF, reranker, and prompts untouched; verified on the 20-question offline benchmark (Hybrid RRF `Recall@5`: `0.9083 -> 0.9625`, `MRR`: `0.9125 -> 0.9250`, `nDCG@10`: `0.8830 -> 0.8993`, `0` exact-symbol regressions), supporting `BGE_QUERY_PREFIX_ENABLED=True` as default.

### Phase 2C.4.2 — File Detection & Targeted Retrieval (**Completed**)

- **Exact files**: `backend/app/services/rag/file_detector.py`, `backend/app/services/rag/question_classifier.py`, `backend/app/services/rag/rag_service.py`, `backend/app/services/search/hybrid_search_service.py`, `backend/app/services/search/semantic_search_service.py`, `backend/app/services/search/bm25_service.py`, `backend/app/services/vectorstore/chroma_service.py`, `backend/app/services/indexing/repo_profile_service.py`, `backend/tests/test_file_detection_and_targeted_retrieval.py`, `backend/evaluation/phase2c4_2_eval_dataset.json`, `backend/evaluation/run_phase2c4_2_eval.py`, `backend/evaluation/phase2c4_2_eval_results.json`
- **Outcome**: Upgraded `FileDetector` to support multi-file nested paths, Next.js bracketed routes (`[...nextauth]/route.ts`), extensionless path/framed stems, special filenames (`Dockerfile`, `docker-compose.yml`, `requirements.txt`, `.gitignore`, etc.) and all `FileParser` extensions while excluding function/class identifiers and `self.`/`cls.`/`this.` references; added manifest resolution with ambiguity reporting (`page.tsx`, `layout.tsx`, `chat.py`) and unresolved/unindexed-empty distinction; added direct metadata/SQLite `get_by_file_paths` + `retrieve_chunks_for_files()` with strict repository isolation and round-robin multi-file budget fairness; fixed boundary-aware `QuestionClassifier` file detection (`".c"` in `example.com`, `".py"` in `mypy`); updated `filter_results_by_file()` to prevent suffix collisions (`a.py` vs `schema.py`); verified 1.0000 file-detection F1, 1.0000 manifest resolution accuracy, and 9/9 targeted retrieval accuracy on the 18-case offline benchmark.

### Phase 2C.4.3 (Stages 1–2) — BM25 NL Query Expansion & Opt-In Per-File Diversity (**Implemented**)

- **Exact files (Stage 1 + NL Fix)**: `backend/app/core/config.py`, `backend/app/services/search/query_expansion.py`, `backend/app/services/search/bm25_service.py`, `backend/app/services/search/hybrid_search_service.py`, `backend/app/services/rag/file_detector.py`, `backend/tests/test_bm25_query_expansion.py`, `backend/tests/test_file_detection_and_targeted_retrieval.py`, `backend/evaluation/phase2c4_3_stage1_eval_dataset.json`, `backend/evaluation/run_phase2c4_3_stage1_eval.py`, `backend/evaluation/phase2c4_3_stage1_eval_results.json`, `PHASE_2C_4_3_STAGE1_EVAL_REPORT.md`
  - Added deterministic BM25-only NL scaffold cleanup & scoped code-alias expansion (`BM25_QUERY_EXPANSION_ENABLED=False` default after A/B evaluation showed MRR `+0.0694` / nDCG@10 `+0.0438` on NL queries but flat `Recall@12`, `0.0000` delta, and P95 latency increase); fixed `FileDetector` false ambiguity on conceptual words such as `"repository files"` (`nl15`).
- **Exact files (Stage 2)**: `backend/app/core/config.py`, `backend/app/services/search/hybrid_search_service.py`, `backend/app/services/search/query_expansion.py`, `backend/app/services/rag/rag_service.py`, `backend/tests/test_per_file_diversity.py`, `PHASE_2C_4_3_STAGE2_REPORT.md`
  - Added `HYBRID_MAX_CHUNKS_PER_FILE=2` and pure `apply_per_file_diversity_cap()` with Pass 2 ranked overflow backfill inside `HybridSearchService.search_hybrid()` (`apply_file_diversity: bool = False` default), leaving `HybridSearchService.search()`, `/api/v1/search`, reranker behavior, exact symbols/bare function calls (`_FUNC_CALL_RE`), targeted single/multi-file retrieval, and `ANALYSIS_INTENTS` queries (with or without resolved files) untouched while enabling per-file diversity strictly for general NL queries in `RAGService.ask()`.

### Phase 2C.4.3+ — Intent Classifier, Profile Injection & Evidence Grounding

6. **Embedding Intent Classification & External Benchmark Validation**
   - **Exact files**: `backend/app/services/rag/question_classifier.py`, `backend/evaluation/`
   - **Current**: `QuestionClassifier` uses boundary-aware regex phrases + `FileDetector`; Stage 1 (`BM25_QUERY_EXPANSION_ENABLED=False`) and Stage 2 (`apply_file_diversity`) await combined `2 × 2` A/B validation across an external repository snapshot.
   - **Improvement**: Evaluate Stage 1 × Stage 2 together on an external repository; optionally upgrade `QuestionClassifier` with embedding-similarity intent scoring reusing the loaded BGE model.

7. **Token-Budgeted Context Assembly, Grounded Prompts & Line-Level Citations**
   - **Exact files**: `backend/app/services/rag/rag_service.py`, `backend/app/services/rag/prompt_service.py`, `backend/app/schemas/chat.py`, `frontend/src/components/dashboard/ai-chat-section.tsx`
   - **Current**: Sends up to 20 chunks blindly; Firebase bias in `technology` prompt; `sources` returns all retrieved files without line numbers.
   - **Problem**: Prompt bloat, occasional hallucinations, inaccurate source lists.
   - **Improvement**: Inject `repo_profile` for global intents; merge adjacent chunks from same file; enforce token budget; remove hardcoded Firebase hints from `PromptService`; expose `start_line`, `end_line`, `score` in `Source` schema and render clickable/clear citations in UI; post-verify cited file paths against indexed manifest.
   - **Expected outcome**: Concise, verifiable answers with accurate `file_path:start-end` citations.
   - **Testing**: Schema/API tests for `ChatResponse.sources`; hallucination-check test ensuring unknown file names are flagged or omitted.

---

### Phase 3 — Multi-User Persistence, Private Repos & Async Scale

8. **Unify PostgreSQL Persistence, Auth Enforcement & Multi-Tenant Isolation**
   - **Exact files**: `backend/app/api/v1/repositories.py`, `connected_repositories.py`, `backend/app/services/repository_service.py`, `current_repository_service.py`, `frontend/src/lib/api/client.ts`, `frontend/src/lib/repositories/actions.ts`
   - **Current**: UI uses single global `current_repository.json` and unauthenticated `/repositories/public`; PostgreSQL endpoints unused; `INTERNAL_API_SECRET` unchecked; `backendFetch` runs from client components too.
   - **Problem**: No multi-user isolation; private repos fail to clone; unprotected backend endpoints; Docker SSR vs browser URL conflict.
   - **Improvement**: Route client mutations/chat through Next.js API Route Handlers / Server Actions so `BACKEND_API_SECRET` and GitHub `accessToken` stay server-side; enforce `INTERNAL_API_SECRET` dependency in FastAPI; key PostgreSQL, disk clones, and Chroma metadata by `user_id` + `full_name` (or `repository_id`); pass user's GitHub OAuth token cleanly when cloning private repos; persist `chat_sessions` & `chat_messages` in PostgreSQL scoped to `(user_id, repository_id)`.
   - **Expected outcome**: True multi-user SaaS isolation, working private repo analysis, persistent per-repo chat history.
   - **Testing**: `pytest` multi-user isolation & secret-auth tests; Next.js route handler tests.

9. **Incremental Indexing & Background Job Execution**
   - **Exact files**: `backend/app/api/v1/jobs.py`, `backend/app/services/indexing/repository_indexing_service.py`, `backend/app/services/repository/clone_service.py`
   - **Current**: Blocking HTTP indexing; `CloneService` skips clone if folder exists; `jobs.py` is empty.
   - **Problem**: Large repos time out; re-connecting an updated repo leaves stale code on disk.
   - **Improvement**: Store `commit_sha` + per-file SHA-256 hashes in PostgreSQL; on re-index (`git pull` / fresh shallow clone), re-embed only modified/added files and delete removed files from Chroma; move clone+index to background worker (`BackgroundTasks` or Redis queue) with `GET /api/v1/jobs/{job_id}` progress polling in UI.
   - **Expected outcome**: Non-blocking UX and fast incremental updates on repo changes.
   - **Testing**: Integration test modifying 1 file in a test repo and verifying only 1 file's vectors are replaced.

---

### Phase 4 — Code Relationships, Real Metrics & Streaming UX

10. **Code Relationship Graph, Static Risk Signals, Live Stats & Streaming**
    - **Exact files**: New `backend/app/services/analysis/` module, `backend/app/services/llm/llm_service.py`, `backend/app/api/v1/chat.py`, `frontend/src/lib/dashboard/data.ts`, `frontend/src/components/dashboard/ai-chat-section.tsx`
    - **Improvement**:
      - Extract import/module/API-route relationship graph during indexing for architectural & impact queries.
      - Populate real repo stats (branches, recent commits, indexed files/chunks) in `RepoStatsCards` & `RecentActivitySection`.
      - Add SSE token streaming from Ollama -> FastAPI -> Next.js UI for responsive answers.
    - **Testing**: Graph extraction unit tests, SSE stream integration test, and automated RAG benchmark regression suite.
