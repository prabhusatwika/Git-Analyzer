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
| **Phase 4 (Stage 4.1)** | Architecture Analysis Audit & Specification | Full codebase and architecture audit, two-tier authentication specification, multi-user relational schema design, staged atomic update specification | **Completed** / **High impact** |
| **Phase 4 (Stage 4.2)** | Deterministic Architecture Graph Engine | Python AST & JS/TS lexical import extraction, manifest/tsconfig resolver, relational persistence (`architecture_graphs`, `nodes`, `edges`, `evidence`), atomic transaction promotion, security hardening | **Completed** / **High impact** |
| **Phase 4 (Stage 4.3)** | Dependency Graph, Tarjan Cycles & Traversal | File-level aggregated graph, iterative Tarjan SCC & bounded cycle detection, declaration identity reconstruction, strict slot validation & quarantine, BFS traversal & shortest-path queries, LRU cache | **Completed** / **High impact** |
| **Phase 4 (Stage 4.4)** | Function & Class Mapping | Deterministic function/class/method extraction, hierarchy trees, symbol-level dependency graph correlation, LRU cache | **Completed** / **High impact** |
| **Phase 4 (Stage 4.5)** | API Discovery & Documentation | Multi-framework API route discovery (FastAPI, Flask, DRF, Express, Next.js), handler correlation, parameter extraction, LRU cache | **Completed** / **High impact** |
| **Phase 4 (Stage 4.6)** | Database Schema Analysis | Multi-ORM database schema extraction (SQLAlchemy, Django, Prisma, TypeORM, Drizzle, Sequelize, Raw SQL), migration history, handler/declaration correlation, LRU cache | **Completed** / **High impact** |
| **Phase 4 (Stage 4.7)** | Authentication & Authorization Flow Analysis | Static analysis of authentication providers, security schemes, protected/public/unprotected routes, RBAC definitions, frontend-to-backend auth flows, secret safeguard scanner, LRU cache | **Completed** / **High impact** |
| **Phase 4 (Stage 4.8)** | Data Flow & Execution Flow Analysis | Static analysis of application entry points (API, CLI, jobs, events, cron), function call graphs, data sources/sinks, source-to-sink movements, sensitive flow detection, command injection diagnostics, secret redaction, LRU cache | **Completed** / **High impact** |
| **Phase 4 (Stage 4.9)** | Cross-File Impact Analysis | Static blast radius analysis across files, declarations, API endpoints, and database models; multi-hop dependency traversal, reverse call graphs, ORM relationships, auth requirements, risk scoring, diagnostics, LRU cache | **Completed** / **High impact** |
| **Phase 4 (Stage 4.10)** | Comprehensive Technical Documentation | Exhaustive developer documentation suite (`ARCHITECTURE_INTELLIGENCE.md`, `REST_API_REFERENCE.md`, `SECURITY_AND_PERFORMANCE.md`, `DEVELOPER_GUIDE.md`); 40 endpoint references, Mermaid diagrams, security threat models, developer guides | **Completed** / **High impact** |
| **Phase 4+** | Static Risk Signals, Live Stats & Streaming UX | Static bug/risk signals, real repo stats/activity, SSE chat streaming | Medium effort / **Differentiation** |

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

10. **Phase 4 Stage 4.1: Architecture Analysis Audit & Specification (Completed)**
    - **Exact files**: `PHASE_4_STAGE4_1_ARCHITECTURE_AUDIT_REPORT.md`
    - **Outcome**: Ground-truth architecture audit establishing verified routing, two-tier HMAC constant-time secret and user identity assertion authentication, cascading relational schema, and staged atomic promotion contract.

11. **Phase 4 Stage 4.2: Deterministic Architecture Graph Engine (Completed)**
    - **Exact files**: `backend/app/services/architecture/python_extractor.py`, `js_ts_extractor.py`, `import_resolver.py`, `graph_service.py`, `backend/app/models/architecture.py`, `backend/app/core/auth.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `PHASE_4_STAGE4_2_IMPLEMENTATION_REPORT.md`, `PHASE_4_STAGE4_2_HARDENING_REPORT.md`.
    - **Outcome**: AST and lexical import extraction, deterministic manifest resolution, relational persistence with line-level evidence, atomic graph promotion with partial unique index, repository isolation and path traversal protection.

12. **Phase 4 Stage 4.3: Dependency Graph, Tarjan Cycles & Traversal (Completed)**
    - **Exact files**: `backend/app/services/architecture/dependency_graph.py`, `graph_service.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `backend/tests/test_dependency_graph.py`, `backend/tests/test_dependency_api.py`, `backend/tests/test_dependency_benchmark.py`, `PHASE_4_STAGE4_3_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Immutable `DependencyGraph` with file-level edge aggregation, iterative Tarjan SCC & bounded cycle detection O((V+E) log V), declaration identity reconstruction, strict slot validation & quarantine, BFS traversal & shortest path, thread-safe LRU caching `(repository_id, active_graph_id)` bounded to 16 entries (~25MB), and authenticated REST APIs with truncation metadata.

13. **Phase 4 Stage 4.4: Function & Class Mapping (Completed)**
    - **Exact files**: `backend/app/services/architecture/declaration_extractor.py`, `backend/app/services/architecture/declaration_service.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `backend/tests/test_declaration_extractor.py`, `backend/tests/test_declaration_service.py`, `backend/tests/test_declaration_api.py`, `PHASE_4_STAGE4_4_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Deterministic extraction of functions, classes, methods, constructors, interfaces, type aliases, enums, parameters, return types, decorators, docstrings, and visibility across Python and JavaScript/TypeScript. Hierarchical declaration tree construction, zero-migration correlation with Stage 4.3 dependency graph edges via top-level symbol matching, thread-safe bounded LRU caching `(repository_id, active_graph_id)` with promotion invalidation, and bounded authenticated REST endpoints (`/declarations`, `/declarations/file`, `/declarations/connections`).

14. **Phase 4 Stage 4.5: API Discovery & Documentation (Completed)**
    - **Exact files**: `backend/app/services/architecture/api_extractor.py`, `backend/app/services/architecture/api_discovery_service.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `backend/tests/test_api_discovery_extractor.py`, `backend/tests/test_api_discovery_service.py`, `backend/tests/test_api_discovery_api.py`, `PHASE_4_STAGE4_5_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Static AST and lexical extraction of API routes, HTTP methods, path/query/body parameters, request/response schemas, and authentication indicators across FastAPI, Flask, Django REST Framework, Express.js, and Next.js (App Router Route Handlers & Pages Router API routes). Normalized route matching, duplicate route detection, correlation with Stage 4.4 declarations, thread-safe bounded LRU caching `(repository_id, active_graph_id)`, and authenticated REST endpoints (`/apis`, `/apis/summary`, `/apis/{endpoint_id}`).

15. **Phase 4 Stage 4.6: Database Schema Analysis (Completed)**
    - **Exact files**: `backend/app/services/architecture/database_schema_extractor.py`, `backend/app/services/architecture/database_schema_service.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `backend/tests/test_database_schema_extractor.py`, `backend/tests/test_database_schema_service.py`, `backend/tests/test_database_schema_api.py`, `PHASE_4_STAGE4_6_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Multi-ORM static database schema discovery extracting models, tables, columns, data types, primary keys, foreign keys, unique/check constraints, nullability, defaults, indexes, and relationships across SQLAlchemy, Django ORM, Prisma, TypeORM, Drizzle ORM, Sequelize, and Raw SQL (`CREATE TABLE` and `CREATE INDEX`). Migration history detection for Alembic, Django, Prisma, and Raw SQL migrations. Zero-migration correlation with Stage 4.4 function/class declarations and Stage 4.5 API route handlers. Duplicate model definition detection and diagnostic warnings. Thread-safe bounded LRU caching `(repository_id, active_graph_id)` with automatic promotion invalidation, and authenticated paginated REST endpoints (`/database/overview`, `/database/models`, `/database/models/{model_name}`, `/database/relationships`, `/database/migrations`).

16. **Phase 4 Stage 4.7: Authentication & Authorization Flow Analysis (Completed)**
    - **Exact files**: `backend/app/services/architecture/auth_flow_extractor.py`, `backend/app/services/architecture/auth_flow_service.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `backend/tests/test_auth_flow_extractor.py`, `backend/tests/test_auth_flow_service.py`, `backend/tests/test_auth_flow_api.py`, `PHASE_4_STAGE4_7_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Static identification of authentication providers, security schemes, protected/public/unprotected/ambiguous endpoints, and RBAC roles/permissions across FastAPI, Flask, Django, Django REST Framework, Express.js, and Next.js (NextAuth + middleware matchers). Static tracing of frontend-to-backend authentication flows (`signIn`, `signOut`, `Authorization: Bearer <token>`, middleware guards). Secret safeguard scanner redacting raw secrets in findings and diagnostics. Correlation with Stage 4.4 declarations and Stage 4.5 endpoints. Thread-safe bounded LRU caching `(repository_id, active_graph_id)` with automatic promotion invalidation, and authenticated paginated REST endpoints (`/auth/overview`, `/auth/providers`, `/auth/routes`, `/auth/routes/{endpoint_id}`, `/auth/permissions`, `/auth/flows`, `/auth/diagnostics`). Zero database migrations.

17. **Phase 4 Stage 4.8: Data Flow & Execution Flow Analysis (Completed)**
    - **Exact files**: `backend/app/services/architecture/execution_flow_extractor.py`, `backend/app/services/architecture/execution_flow_service.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `backend/tests/test_execution_flow_extractor.py`, `backend/tests/test_execution_flow_service.py`, `backend/tests/test_execution_flow_api.py`, `PHASE_4_STAGE4_8_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Static identification of application entry points (API route handlers correlated from Stage 4.5, CLI commands, background jobs, event listeners, scheduled tasks), static function call graph edges, data sources (HTTP parameters/bodies, database reads, environment variables, files, external API responses), and data sinks (database writes, HTTP responses, external API requests, file writes, logging, command execution) across Python and JavaScript/TypeScript. Static synthesis of source-to-sink data movements, transformations, risk levels, and sensitive flow identification (credentials, tokens, secrets, PII) with strict secret value redaction. Dynamic dispatch and command injection security diagnostics. Thread-safe bounded LRU caching `(repository_id, active_graph_id)` with automatic promotion invalidation, and authenticated paginated REST endpoints (`/execution/overview`, `/execution/entry-points`, `/execution/calls`, `/execution/flows`, `/execution/flows/{flow_id}`, `/execution/diagnostics`). Zero database migrations.

18. **Phase 4 Stage 4.9: Cross-File Impact Analysis (Completed)**
    - **Exact files**: `backend/app/services/architecture/impact_analysis_service.py`, `backend/app/services/architecture/graph_service.py`, `backend/app/schemas/architecture.py`, `backend/app/api/v1/analysis.py`, `backend/tests/test_impact_analysis_service.py`, `backend/tests/test_impact_analysis_api.py`, `PHASE_4_STAGE4_9_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Static blast radius and cross-file impact analysis engine identifying and explaining the potential impact of modifying a file, function, class, API endpoint, or database model. Unifies the completed Stages 4.2–4.8 architecture capabilities: reverse dependency graph traversal, caller call graphs from execution flows, declaration hierarchies, ORM model relationships, security auth guards, and data sinks. Computes deterministic multi-hop impact depths, confidence scores, risk categories (critical, high, medium, low, info), explanation strings, and evidence snippets with strict secret value redaction. Generates repository-wide impact summaries and actionable diagnostics (high fan-in bottlenecks, circular dependency blast radii, high-risk security files). Thread-safe bounded LRU caching `(repository_id, active_graph_id)` with automatic promotion invalidation, and authenticated paginated REST endpoints (`/impact/file`, `/impact/declaration/{id}`, `/impact/api/{id}`, `/impact/model/{id}`, `/impact/summary`, `/impact/diagnostics`). Zero database migrations.

19. **Phase 4 Stage 4.10: Comprehensive Technical Documentation (Completed)**
    - **Exact files**: `docs/architecture/ARCHITECTURE_INTELLIGENCE.md`, `docs/architecture/REST_API_REFERENCE.md`, `docs/architecture/SECURITY_AND_PERFORMANCE.md`, `docs/architecture/DEVELOPER_GUIDE.md`, `docs/architecture/README.md`, `PROJECT_ARCHITECTURE.md`, `FEATURE_STATUS.md`, `IMPROVEMENT_ROADMAP.md`, `PHASE_4_STAGE4_10_IMPLEMENTATION_REPORT.md`.
    - **Outcome**: Comprehensive, accurate, developer-friendly technical documentation suite for all architecture intelligence capabilities implemented across Stages 4.2–4.9. Includes full system architecture specification, graph staging and atomic promotion lifecycles, Tarjan cycle detection, multi-framework API route extraction, database schema analysis, authentication flow analysis, execution flow analysis, and cross-file blast-radius computation. Contains an exhaustive REST API reference for all 40 endpoints with exact Pydantic schemas, parameter constraints, realistic JSON examples, and error codes; security threat models, two-tier HMAC authentication, path containment, and performance budgeting; hands-on developer guides with shell commands, curl requests, Python SDK snippets, and troubleshooting steps. Zero code regressions, zero database migrations, and zero Git write operations.

20. **Remaining Phase 4 Items (Planned)**
    - Static risk/quality signals, live repository stats/activity feeds in dashboard UI, and SSE token streaming in AI chat.
