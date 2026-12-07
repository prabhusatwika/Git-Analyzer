# Project Architecture — Git-Analyzer (RepoMind AI)

## 1. Repository & Monorepo Overview

`git-analyzer/` is organized as a multi-package workspace:

| Directory | Purpose | Stack |
|---|---|---|
| `frontend/` | Web UI, GitHub OAuth, dashboard & AI chat | Next.js `15.5.20`, React `19.2.4`, TypeScript 5, Tailwind CSS 4, shadcn/ui, NextAuth `5.0.0-beta.31` |
| `backend/` | REST API, GitHub cloning, parsing, chunking, embeddings, RAG & Ollama orchestration | FastAPI, SQLAlchemy, PostgreSQL (`psycopg2`/`psycopg`), ChromaDB, `sentence-transformers`, `ollama`, `GitPython` |
| `shared/` | `@repomind/shared` TypeScript contract package (currently minimal) | TypeScript (`ApiResponse`, `HealthCheckResponse`, `Environment`) |
| `infrastructure/` | Dockerfiles (`Dockerfile.frontend`, `Dockerfile.backend`), `docker-compose.yml` (frontend, backend, postgres, redis), K8s/Terraform placeholders | Docker, PostgreSQL 16, Redis 7 |
| `docs/` | Architecture Intelligence & API documentation (`ARCHITECTURE_INTELLIGENCE.md`, `REST_API_REFERENCE.md`, `SECURITY_AND_PERFORMANCE.md`, `DEVELOPER_GUIDE.md`, `README.md`, `getting-started.md`) | Markdown |

---

## 2. Backend Architecture (`backend/app/`)

### 2.1 Application Entry & Routing
- **`backend/app/main.py`**: Initializes FastAPI with CORS (`settings.CORS_ORIGINS`), runs `init_db()` on lifespan startup (`Base.metadata.create_all`), exposes `/health`, mounts `api_router` at `/api/v1`, and **redundantly mounts `chat_router` a second time** at `/api/v1` (lines 34–36).
- **`backend/app/api/v1/router.py`**: Aggregates v1 routers; also **mounts `search.router` twice** (lines 27 and 37).

### 2.2 Active API Endpoints

| Method & Path | Handler File | Purpose | Persistence / Engine |
|---|---|---|---|
| `GET /health` | `backend/app/main.py` | Liveness check | None |
| `GET /api/v1/health/ready` | `backend/app/main.py` | Readiness probe verifying DB & storage writeability | PostgreSQL / SQLite + Local Storage |
| `GET /api/v1/` | `backend/app/api/v1/router.py` | API v1 root | None |
| `POST /api/v1/repositories/public` | `backend/app/api/v1/repositories.py` | Connect repository; runs bounded background indexing (or sync) with stage tracking and duplicate rejection (HTTP 409) | `storage/repositories/<name>`, `storage/chroma`, PostgreSQL (`connected_repositories`) |
| `GET /api/v1/repositories/current` | `backend/app/api/v1/repositories.py` | Load currently active repository with real-time status and stage | PostgreSQL (`connected_repositories`) |
| `GET /api/v1/repositories/current/status` | `backend/app/api/v1/repositories.py` | Real-time indexing status & stage progression for current active repository | PostgreSQL (`connected_repositories`) |
| `GET /api/v1/repositories/{repository_id}/status` | `backend/app/api/v1/repositories.py` | User-scoped indexing status & stage progression for specific repository | PostgreSQL (`connected_repositories`) |
| `DELETE /api/v1/repositories/current` | `backend/app/api/v1/repositories.py` | Delete Chroma embeddings, delete cloned repo, disconnect user repository | `storage/chroma`, `storage/repositories/<name>`, PostgreSQL (`connected_repositories`) |
| `POST /api/v1/repositories/connect` | `backend/app/api/v1/connected_repositories.py` | **Unused by frontend**: Connect 1 repo per user in PostgreSQL | PostgreSQL (`users`, `connected_repositories`) |
| `GET /api/v1/repositories/connected` | `backend/app/api/v1/connected_repositories.py` | **Unused by frontend**: Get user's connected repo from PostgreSQL | PostgreSQL |
| `DELETE /api/v1/repositories/disconnect` | `backend/app/api/v1/connected_repositories.py` | **Unused by frontend**: Remove user's connected repo from PostgreSQL | PostgreSQL |
| `POST /api/v1/chat` | `backend/app/api/v1/chat.py` | Run Graph-RAG pipeline (Architecture query classification -> bounded architecture retrieval -> hybrid search & RRF reranking -> prompt fusion with grounding -> Ollama / Gemini 1.5 Flash) | ChromaDB + SQLite/PostgreSQL + Ollama/Gemini |
| `POST /api/v1/search` & `GET /api/v1/search/debug/{repository_name}` | `backend/app/api/v1/search.py` | Direct semantic search & Chroma metadata debug inspection | ChromaDB |
| `POST /api/v1/parser/scan` | `backend/app/api/v1/parser.py` | Count files by extension in a local repo path | Local filesystem |
| `POST /api/v1/chunking/create` | `backend/app/api/v1/chunking.py` | Create text chunks for a local repo path | Local filesystem |
| `POST /api/v1/embedding/create` | `backend/app/api/v1/embedding.py` | Chunk & embed a local repo path into ChromaDB | ChromaDB |
| `POST /api/v1/analysis/architecture/{repository_id}/analyze` | `backend/app/api/v1/analysis.py` | Deterministic import extraction, resolution, and atomic graph promotion | PostgreSQL / SQLite (`architecture_graphs`, `nodes`, `edges`, `evidence`) |
| `GET /api/v1/analysis/architecture/{repository_id}` | `backend/app/api/v1/analysis.py` | Active architecture graph (nodes, edges, summary) | PostgreSQL / SQLite |
| `GET /api/v1/analysis/architecture/{repository_id}/status` | `backend/app/api/v1/analysis.py` | Graph status (`active`, `not_analyzed`), commit hash, node/edge counts | PostgreSQL / SQLite |
| `GET /api/v1/analysis/architecture/{repository_id}/dependencies` | `backend/app/api/v1/analysis.py` | Filterable, paginated raw dependency edges | PostgreSQL / SQLite |
| `GET /api/v1/analysis/architecture/{repository_id}/evidence` | `backend/app/api/v1/analysis.py` | Verified evidence records with safe GitHub navigation URLs | PostgreSQL / SQLite |
| `GET /api/v1/analysis/architecture/{repository_id}/graph/overview` | `backend/app/api/v1/analysis.py` | File-level aggregated dependency graph with degree metrics, weights, and truncation | In-Memory `DependencyGraph` + `BoundedGraphCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/graph/ego` | `backend/app/api/v1/analysis.py` | Bounded ego network around focus file (upstream/downstream traversal) | `DependencyGraph` |
| `GET /api/v1/analysis/architecture/{repository_id}/graph/path` | `backend/app/api/v1/analysis.py` | Shortest directed path between source and target files (BFS) | `DependencyGraph` |
| `GET /api/v1/analysis/architecture/{repository_id}/graph/cycles` | `backend/app/api/v1/analysis.py` | Strongly Connected Components (Tarjan SCC), self-loops, bounded sample cycles | `DependencyGraph` (`IterativeTarjanSCC`) |
| `GET /api/v1/analysis/architecture/{repository_id}/graph/diagnostics` | `backend/app/api/v1/analysis.py` | Quarantined corrupted/conflicting mappings and unresolved import diagnostics | `DependencyGraph` |
| `GET /api/v1/analysis/architecture/{repository_id}/declarations` | `backend/app/api/v1/analysis.py` | Paginated declarations (functions, classes, methods) filterable by file, type, visibility, and query | `DeclarationMappingService` + `BoundedDeclarationCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/declarations/file` | `backend/app/api/v1/analysis.py` | File declaration breakdown and hierarchical declaration tree | `RepositoryDeclarationIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/declarations/connections` | `backend/app/api/v1/analysis.py` | Paginated connections between Stage 4.3 dependency edges and resolved target declarations | `RepositoryDeclarationIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/apis` | `backend/app/api/v1/analysis.py` | Paginated discovered API endpoints filterable by framework, method, query, and file | `ApiDiscoveryService` + `BoundedApiCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/apis/summary` | `backend/app/api/v1/analysis.py` | API endpoint discovery metrics, framework counts, method counts, and duplicate route stats | `RepositoryApiIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/apis/{endpoint_id}` | `backend/app/api/v1/analysis.py` | Full metadata inspection for a specific discovered API endpoint | `RepositoryApiIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/database/overview` | `backend/app/api/v1/analysis.py` | Database schema summary, model counts by ORM, table names, and migration statistics | `DatabaseSchemaService` + `BoundedDatabaseSchemaCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/database/models` | `backend/app/api/v1/analysis.py` | Paginated database models with columns, primary keys, foreign keys, constraints, and indexes | `RepositoryDatabaseIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/database/models/{model_name}` | `backend/app/api/v1/analysis.py` | Full details for a single model including connected declarations and API endpoints | `RepositoryDatabaseIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/database/relationships` | `backend/app/api/v1/analysis.py` | Paginated model relationships (one-to-one, one-to-many, many-to-many) | `RepositoryDatabaseIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/database/migrations` | `backend/app/api/v1/analysis.py` | Migration file history across Alembic, Django, Prisma, and Raw SQL migrations | `RepositoryDatabaseIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/auth/overview` | `backend/app/api/v1/analysis.py` | High-level summary of authentication providers, route protection posture, RBAC roles, and security findings | `AuthFlowService` + `BoundedAuthFlowCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/auth/providers` | `backend/app/api/v1/analysis.py` | Paginated authentication providers, strategies, mechanisms, and configuration details | `RepositoryAuthIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/auth/routes` | `backend/app/api/v1/analysis.py` | Paginated routes classified by protection status (protected, public, unprotected, ambiguous) with roles and mechanisms | `RepositoryAuthIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/auth/routes/{endpoint_id}` | `backend/app/api/v1/analysis.py` | Detailed view of a single route's guard chain, dependencies, and requirements | `RepositoryAuthIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/auth/permissions` | `backend/app/api/v1/analysis.py` | Paginated discovered RBAC roles, permissions, scopes, and associated route paths | `RepositoryAuthIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/auth/flows` | `backend/app/api/v1/analysis.py` | Traced authentication flows connecting frontend calls, middleware guards, and backend handlers | `RepositoryAuthIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/auth/diagnostics` | `backend/app/api/v1/analysis.py` | Security diagnostics and warnings (unprotected sensitive routes, hardcoded secret indicators with sanitized evidence) | `RepositoryAuthIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/execution/overview` | `backend/app/api/v1/analysis.py` | High-level execution flow and data flow analysis metrics, entry points by type, sources/sinks by type, and diagnostic counts | `ExecutionFlowService` + `BoundedExecutionFlowCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/execution/entry-points` | `backend/app/api/v1/analysis.py` | Paginated entry points (API routes, CLI commands, background jobs, events, scheduled tasks) | `RepositoryExecutionFlowIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/execution/calls` | `backend/app/api/v1/analysis.py` | Paginated static function call graph edges filterable by caller file, callee name, and external library flag | `RepositoryExecutionFlowIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/execution/flows` | `backend/app/api/v1/analysis.py` | Paginated source-to-sink data movements, transformations, risk levels, and sensitive flow indicators | `RepositoryExecutionFlowIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/execution/flows/{flow_id}` | `backend/app/api/v1/analysis.py` | Detailed inspection of a specific source-to-sink data flow trace | `RepositoryExecutionFlowIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/execution/diagnostics` | `backend/app/api/v1/analysis.py` | Security diagnostics and static analysis limitations (command injection risks, sensitive data exposure, dynamic dispatch) | `RepositoryExecutionFlowIndex` |
| `GET /api/v1/analysis/architecture/{repository_id}/impact/file` | `backend/app/api/v1/analysis.py` | Paginated blast radius of modifying a file, direct and transitive dependent files, local models, declarations, and route handlers | `ImpactAnalysisService` + `BoundedImpactCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/impact/declaration/{declaration_id}` | `backend/app/api/v1/analysis.py` | Callers, downstream routes, and models impacted by modifying a function or class declaration | `ImpactAnalysisService` + `BoundedImpactCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/impact/api/{endpoint_id}` | `backend/app/api/v1/analysis.py` | Handlers, downstream calls, auth guards, and models impacted by modifying an API route | `ImpactAnalysisService` + `BoundedImpactCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/impact/model/{model_id}` | `backend/app/api/v1/analysis.py` | Related database models (FKs), accessing declarations, and connected API routes impacted by modifying a schema model | `ImpactAnalysisService` + `BoundedImpactCache` |
| `GET /api/v1/analysis/architecture/{repository_id}/impact/summary` | `backend/app/api/v1/analysis.py` | Repository-wide impact summary metrics (fan-in, circular dependencies, high blast-radius files) | `CrossFileImpactEngine` |
| `GET /api/v1/analysis/architecture/{repository_id}/impact/diagnostics` | `backend/app/api/v1/analysis.py` | Architecture diagnostics identifying high fan-in bottlenecks, circular dependency blast radii, and security-critical files | `CrossFileImpactEngine` |
| `GET /api/v1/analysis/`, `/auth/`, `/jobs/` | `analysis.py`, `auth.py`, `jobs.py` | Placeholder health stubs | None |

### 2.3 Database & Storage Layers
1. **PostgreSQL (`backend/app/core/database.py`, `backend/app/models/`)**:
   - `User` (`users`): `id` (UUID PK), `github_user_id` (unique string), `github_username`, `email`, timestamps.
   - `ConnectedRepository` (`connected_repositories`): `id` (UUID PK), `user_id` (UUID FK -> `users.id`, `unique=True`), `github_repo_id`, `name`, `full_name`, `description`, `language`, `stars`, `forks`, `is_private`, `default_branch`, `html_url`, `updated_at_github`, `connected_at`.
   - **Critical gap**: Active frontend flows bypass PostgreSQL completely and use `CurrentRepositoryService` (`storage/current_repository.json`).
2. **ChromaDB (`backend/app/services/vectorstore/chroma_service.py`)**:
   - Persistent client at `storage/chroma`, single shared collection `"repository_chunks"`.
   - Metadata per chunk: `{"repository": <short_repo_name>, "file_path": <absolute_path>, "language": <file_suffix>}`.
3. **Local Disk (`backend/app/services/repository/clone_service.py`, `current_repository_service.py`)**:
   - Cloned repos stored at `storage/repositories/<repository_name>` (`depth=1`, `single_branch=True`).
   - Active repo state stored globally in `storage/current_repository.json`.
4. **Relational Architecture Engine (`backend/app/models/architecture.py`, `backend/app/services/architecture/`)**:
   - `ArchitectureGraphRecord`: Staged/active/superseded graph versioning with partial unique active index per repository.
   - `ArchitectureNodeRecord`: Files and external package nodes with layers (`api`, `service`, `model`, etc.) and line bounds.
   - `ArchitectureEdgeRecord`: Syntactic and manifest dependency edges with symbol names and resolution status.
   - `ArchitectureEvidenceRecord`: Verifiable line-level provenance snippets and confidence scores.
   - Cascading foreign key deletes: disconnecting a repository automatically cleans all related graph records.
5. **In-Memory Dependency Graph & LRU Cache (`backend/app/services/architecture/dependency_graph.py`)**:
   - `DependencyGraph`: Immutable graph representation with file-level edge aggregation, weights, and symbol tracking.
   - `IterativeTarjanSCC`: Non-recursive O((V + E) log V) strongly connected component and self-loop detector.
   - `BoundedGraphCache`: Thread-safe LRU cache keyed by `(repository_id, active_graph_id)` bounded to 16 entries (~25MB).
6. **Function & Class Mapping Engine (`backend/app/services/architecture/declaration_extractor.py`, `declaration_service.py`)**:
   - `DeclarationExtractor`: Multi-language parser extracting functions, classes, methods, constructors, interfaces, type aliases, enums, parameters with annotations and defaults, return types, decorators, docstrings, and visibility across Python and JavaScript/TypeScript.
   - `RepositoryDeclarationIndex`: In-memory immutable index providing file summaries, hierarchical tree construction, deterministic sorting, and zero-migration correlation between Stage 4.3 dependency graph edges and top-level target declarations.
   - `BoundedDeclarationCache`: Thread-safe LRU cache keyed by `(repository_id, active_graph_id)` bounded to 16 entries, automatically invalidated on atomic graph promotion.
7. **API Discovery & Documentation Engine (`backend/app/services/architecture/api_extractor.py`, `api_discovery_service.py`)**:
   - `ApiExtractor`: Multi-framework static parser detecting API endpoints, HTTP methods, path/query/body parameters, request/response schemas, and authentication indicators across FastAPI, Flask, Django REST Framework, Express.js, and Next.js (App Router Route Handlers & Pages Router API routes).
   - `RepositoryApiIndex`: In-memory immutable index providing route normalization, duplicate route detection, correlation with Stage 4.4 function/class declaration IDs, framework metrics, and fast filtering.
   - `BoundedApiCache`: Thread-safe LRU cache keyed by `(repository_id, active_graph_id)` bounded to 16 entries, automatically invalidated on atomic graph promotion.
8. **Database Schema Analysis Engine (`backend/app/services/architecture/database_schema_extractor.py`, `database_schema_service.py`)**:
   - `DatabaseSchemaExtractor`: Multi-ORM static extractor discovering database models, tables, columns, primary keys, foreign keys, unique/check constraints, nullability, defaults, indexes, and relationships across SQLAlchemy, Django ORM, Prisma, TypeORM, Drizzle ORM, Sequelize, and Raw SQL (`CREATE TABLE` & `CREATE INDEX`).
   - `MigrationDetector`: Migration file extractor detecting versioned and timestamped migration files across Alembic, Django, Prisma, and Raw SQL migration directories.
   - `RepositoryDatabaseIndex`: In-memory immutable index correlating database models with Stage 4.4 declarations and Stage 4.5 API route handlers, detecting duplicate model definitions, and providing structured queries.
   - `BoundedDatabaseSchemaCache`: Thread-safe LRU cache keyed by `(repository_id, active_graph_id)` bounded to 16 entries, automatically invalidated on atomic graph promotion.
9. **Authentication & Authorization Flow Engine (`backend/app/services/architecture/auth_flow_extractor.py`, `auth_flow_service.py`)**:
   - `AuthFlowExtractor`: Static analyzer detecting authentication providers, security schemes, protected/public/unprotected/ambiguous endpoints, and RBAC roles/permissions across FastAPI, Flask, Django, Django REST Framework, Express.js, and Next.js (NextAuth + middleware matchers).
   - `SecretSafeguardScanner`: Security safeguard detecting hardcoded credentials and secret keys while redacting all secret values from analysis results.
   - `RepositoryAuthIndex`: In-memory immutable index providing route posture classification, guard chains, traced authentication flows, and security diagnostics.
   - `BoundedAuthFlowCache`: Thread-safe LRU cache keyed by `(repository_id, active_graph_id)` bounded to 16 entries, automatically invalidated on atomic graph promotion.
10. **Data Flow & Execution Flow Engine (`backend/app/services/architecture/execution_flow_extractor.py`, `execution_flow_service.py`)**:
    - `ExecutionFlowExtractor`: Multi-language static extractor discovering application entry points (API route handlers, CLI scripts, background jobs, event listeners, scheduled tasks), constructing function call graphs, identifying data sources and data sinks, mapping source-to-sink flows, detecting sensitive data flows, and flagging command injection and data exposure risks with strict secret redaction.
    - `RepositoryExecutionFlowIndex`: In-memory immutable index providing overview metrics, deterministic pagination, filtering, flow detail inspection, and security diagnostics.
    - `BoundedExecutionFlowCache`: Thread-safe LRU cache keyed by `(repository_id, active_graph_id)` bounded to 16 entries, automatically invalidated on atomic graph promotion.
11. **Cross-File Impact Analysis Engine (`backend/app/services/architecture/impact_analysis_service.py`)**:
    - `CrossFileImpactEngine`: Unified static blast-radius engine analyzing the multi-hop consequences of modifying a file, function, class, API endpoint, or database model. Correlates reverse dependency edges, caller call graphs from execution flows, declaration hierarchies, ORM foreign keys, auth guards, and data sinks. Computes deterministic confidence, risk scores (`critical`, `high`, `medium`, `low`, `info`), and evidence snippets with strict secret value redaction.
    - `ImpactAnalysisService`: Facade managing repository index assembly across Stages 4.3–4.8, execution of impact queries, and caching.
    - `BoundedImpactCache`: Thread-safe LRU cache keyed by `(repository_id, active_graph_id)` bounded to 16 entries, automatically invalidated on atomic graph promotion.
12. **Comprehensive Technical Documentation Suite (Stage 4.10)**:
    - Master Technical Specification: [`docs/architecture/ARCHITECTURE_INTELLIGENCE.md`](file:///D:/git-project-finalyear/git-analyzer/docs/architecture/ARCHITECTURE_INTELLIGENCE.md)
    - Complete REST API Reference (40 endpoints): [`docs/architecture/REST_API_REFERENCE.md`](file:///D:/git-project-finalyear/git-analyzer/docs/architecture/REST_API_REFERENCE.md)
    - Security Model & Performance Architecture: [`docs/architecture/SECURITY_AND_PERFORMANCE.md`](file:///D:/git-project-finalyear/git-analyzer/docs/architecture/SECURITY_AND_PERFORMANCE.md)
    - Practical Developer Guide: [`docs/architecture/DEVELOPER_GUIDE.md`](file:///D:/git-project-finalyear/git-analyzer/docs/architecture/DEVELOPER_GUIDE.md)
    - Architecture Documentation Index: [`docs/architecture/README.md`](file:///D:/git-project-finalyear/git-analyzer/docs/architecture/README.md)
13. **Architecture-Aware RAG Engine (Graph-RAG Integration, Phase 8)**:
    - `ArchitectureQueryClassifier` (`backend/app/services/rag/architecture_query_classifier.py`): Sub-millisecond deterministic regular expression classifier spanning 12 repository-level query intents (`general_code`, `architecture_overview`, `dependencies`, `declarations`, `apis`, `database`, `auth`, `execution_flow`, `data_flow`, `impact`, `debugging`, `mixed`) with automated symbol, endpoint, and file entity extraction.
    - `ArchitectureRetriever` (`backend/app/services/rag/architecture_retriever.py`): Targeted multi-subsystem context retriever extracting bounded graph structures directly from the active Stage 4.3 dependency graph and Stages 4.4–4.9 analytical indices (APIs, schemas, auth flows, execution paths, blast radius impact), strictly constrained by `ARCHITECTURE_RAG_MAX_CHARS` (3500 default) and entity limits.
    - `PromptService` Context Fusion (`backend/app/services/rag/prompt_service.py`): Dynamic prompt builder injecting `ARCHITECTURE & GRAPH RELATIONSHIPS` alongside code chunks with explicit `ARCHITECTURE GROUNDING` directives and token-safe budget reallocation.
    - `RAGService` Fusion Orchestration (`backend/app/services/rag/rag_service.py`): Orchestrator combining architectural context, hybrid code retrieval (BM25 + ChromaDB + CrossEncoder), deduplicated architectural citation alignment, and multi-tenant repository verification.
    - `LLMService` Multi-Provider Abstraction (`backend/app/services/llm/llm_service.py`): Unified interface supporting local Ollama (`llama3.2`) and hosted Google Gemini (`gemini-1.5-flash` via REST API) configured via `LLM_PROVIDER`.
14. **Repository Structure Query Optimization Engine**:
    - Direct fast-path directory-tree retrieval directly from `RepositoryProfile.directory_tree` (`backend/app/services/rag/rag_service.py`), eliminating expensive dense vector embedding and ChromaDB scans (~13.2s -> 1.78ms).
    - `QuestionClassifier` (`backend/app/services/rag/question_classifier.py`) and `ArchitectureQueryClassifier` (`architecture_query_classifier.py`) pattern matching for folder, directory, file, and repository structure queries.
    - Grounded prompt construction in `PromptService` (`backend/app/services/rag/prompt_service.py`) enforcing zero hallucination of file paths and separating verified tree facts from inferred directory purpose.
    - Seamless fallback with explicit warning notes if profile directory tree is unavailable.
15. **RAG Answer Quality & Evidence Grounding Engine (Phase 11A)**:
    - **Exact Depth-0 Root File Filtering**: Bounded directory tree manifest analysis returning only files located directly at repository root (`"/" not in path`), detailing verified roles (package manifests, linters, documentation, build configs) with inline citations and zero nested file leakage.
    - **Directory Existence Validation**: Pre-retrieval validation against indexed directory tree nodes; explicit statement of non-existence for unindexed folders (e.g. `screens/`) with grounded actual layout descriptions (`src/app/`, `src/components/`, etc.) and disclaimers against false equivalence.
    - **Directory Tree Formatting & Anti-Flattening**: Deterministic alphabetical sorting of directories and files, path normalization, deduplication via `seen_files`, preservation of parent-child depth, and trailing slash distinguishing directories from files.
    - **Targeted Folder-Purpose Retrieval**: Merges recursive directory node file manifests with targeted source code retrieval (`retrieve_by_files_payload`) and declaration analysis for inquiries about existing folders (`services/`, `components/`, `routers/`, `schemas/`).
    - **Systematic Architecture Responses & Artifact Sanitization**: Multi-layer coverage across Backend (FastAPI, routers, schemas, services, config), Frontend (Next.js, App Router, layouts, components, utilities), and Integration & Data Flow; automated cleanup of literal `undefined`, dangling `null` placeholders, and unclosed Markdown code fences.
    - **Grounded Authentication Verification**: Strict implementation checks rejecting unverified provider inferences (NextAuth.js, JWT, Firebase); honest declaration of unverified implementation when hooks like `useAuth` are referenced without provider evidence.
16. **RAG Performance Optimization & Quality Benchmarking Engine (Phase 11B)**:
    - **Query-Specific Generation Token Ceilings**: Output token constraints (`num_predict` forwarded to Ollama and `maxOutputTokens` to Google Gemini API) cutting generation latency by 53.9% on structure queries (30.56s vs 66.35s) and 21.5% on architecture queries (47.82s vs 60.91s), eliminating open-ended model repetition.
    - **High-Signal Architecture Context Pruning**: Static heuristic filtering (`_filter_low_signal_architecture_chunks`) pruning low-level UI primitives (`/components/ui/` Radix/shadcn components) to concentrate context on entry points, routers, services, schemas, and layouts, shrinking prompt character counts by ~70% (18.1k to ~5.5k chars).
    - **Fast-Path Prompt Size Optimization**: Elimination of redundant profile tech stack text from pure directory-tree and root-file query prompts, preserving profile data exclusively for post-generation citation validation.
    - **Repeatable 25-Question Quality Benchmark**: Automated evaluation suite across 12 functional categories (structure, root files, directory existence, folder purpose, architecture, integration, auth, dependencies, data flow, symbols, code, and unsupported queries) measuring evidence correctness, citation validity, completeness, and hallucination resistance.
    - **Multi-Repository Validation & Tenant Isolation**: Verified across TypeScript/Next.js and Python/FastAPI codebases, confirming generalized query routing and strict multi-tenant isolation without repository-specific hardcoding.
17. **RAG Reliability and Evidence Validation (Phase 11C)**:
     - **Opt-In Live Benchmark**: `backend/scripts/run_live_rag_benchmark.py` runs the five acceptance questions or existing 25-question suite against Ollama `llama3.2`; raw JSON records provider/model version when available, environment, prompt size, token counts, per-stage timings, repeated-run summaries, and answer text. It is not part of ordinary pytest. The accepted five-question run in this environment performed four actual generations; the authentication question returned through its evidence fast path.
     - **Citation Claim Qualification**: Invalid citation handles are removed as before. Claims explicitly classified as unsupported are retained but prefixed `Unverified:`; indeterminate symbol-free claims remain intact, while other indeterminate alignments receive a response-level caveat. Deterministic symbol checks do not establish semantic entailment.
     - **Tenant Retrieval**: Hybrid retrieval now resolves a bare repository name only when its indexed owner/repository ID is unique and returns no hits when multiple tenants share that name. Regression coverage exercises dense, BM25, targeted retrieval, prompt construction, foreign citation removal, and repository-scoped architecture graph retrieval.
     - **Authentication Evidence**: The auth fast path no longer counts auth-like filenames or `useAuth` references as implementation proof. It checks retrieved source for recognized token/session/protected-request mechanisms and states that lack of retrieved evidence is not proof of global absence. The pattern checks remain heuristic.
     - **Validation Status**: Targeted regressions pass. The full backend run currently has two failures; one is the existing reranker test expecting 20 architecture chunks while the Phase 11B pruning path limits context to 10. The Phase 11C report records exact commands and outcomes.
18. **Unused Configured Dependencies**:
   - `REDIS_URL` (`config.py`), `alembic`, `openai`, `langchain`, `langchain-community`, `langchain-openai` (`requirements.txt`) are configured/installed but not used in `backend/app/`.

---

## 3. Frontend Architecture (`frontend/src/`)

### 3.1 Authentication & Middleware
- **NextAuth v5 (`frontend/src/auth/config.ts`, `providers.ts`, `callbacks.ts`, `frontend/src/app/api/auth/[...nextauth]/route.ts`)**:
  - Uses GitHub OAuth with scope `"read:user user:email repo"` and JWT session strategy (`maxAge: 30 days`).
  - Stores `accessToken` in encrypted JWT cookie (`jwtCallback`); exposes `user.id` and `user.username` in `session.user` (`sessionCallback`), excluding `accessToken` from client session.
  - `authorized` callback protects `/dashboard/*` routes.

### 3.2 Pages, Components & API Client
- **Dashboard (`frontend/src/app/dashboard/layout.tsx`, `page.tsx`, `ai-chat/page.tsx`)**:
  - Server Components call `getDashboardData()` (`frontend/src/lib/dashboard/data.ts`), which fetches `GET /api/v1/repositories/current`.
  - `ConnectRepoDialog` (`frontend/src/components/dashboard/connect-repo-dialog.tsx`) calls Server Action `fetchGitHubRepositoriesAction` (`frontend/src/lib/repositories/actions.ts`) to list/search the signed-in user's GitHub repos (including private repos via user's `accessToken`).
  - Selecting a repo calls `connectRepositoryAction` -> `connectRepository()` (`frontend/src/lib/api/repositories.ts`) -> `POST /api/v1/repositories/public` with `{ url: repo.html_url }`.
  - `AiChatSection` (`frontend/src/components/dashboard/ai-chat-section.tsx`) is a Client Component holding chat `messages` in ephemeral React `useState` and calling `askRepositoryAI` (`frontend/src/lib/api/chat.ts`) -> `POST /api/v1/chat`. Displays "Architecture-Aware RAG" badge and expandable referenced architectural entities (classes, functions, endpoints, models) alongside aligned citations.
  - `ConnectedRepoCard` and `ConnectRepoButton` call `disconnectRepository` (`frontend/src/lib/api/chat.ts`) directly from the client -> `DELETE /api/v1/repositories/current`.
- **API Client (`frontend/src/lib/api/client.ts`)**:
  - `backendFetch` sends `X-GitHub-User-Id`, `X-GitHub-Username`, optional `X-GitHub-Email`, and `Authorization: Bearer <BACKEND_API_SECRET>` (only populated when executed server-side, undefined in Client Components).

---

## 4. End-to-End Data Flow

```text
[User Browser]
   │
   ├─► GitHub OAuth (NextAuth v5) ──► Encrypted JWT Cookie (holds GitHub accessToken)
   │
   ├─► Connect Repo Dialog (Server Action)
   │      ├── Lists user's GitHub repos via GitHub API (with OAuth accessToken)
   │      └── POST /api/v1/repositories/public { url }
   │             └── Backend (unauthenticated GitHub API + git clone --depth 1)
   │                   ├── FileParser (16 extensions) -> ChunkService (<=100 files, 1200 chars)
   │                   ├── LocalEmbeddingService (BAAI/bge-small-en-v1.5, 1-by-1)
   │                   ├── ChromaService ("repository_chunks" collection, 1-by-1 add)
   │                   └── CurrentRepositoryService -> storage/current_repository.json
   │
   └─► AI Chat (Client Component -> POST /api/v1/chat { repository_name, question })
          └── RAGService.ask()
                ├── ArchitectureQueryClassifier (12 regex intents, entity extraction)
                ├── ArchitectureRetriever (Active Graph, APIs, DB Schema, Auth, Execution, Impact)
                ├── HybridSearchService (BM25 + ChromaDB dense + RRF fusion + CrossEncoder)
                ├── PromptService (Prompt Context Fusion, Dynamic Budgeting, Grounding Directives)
                └── LLMService (Ollama / Gemini 1.5 Flash) -> Answer + Architecture Entities + Sources
```

---

## 5. Architectural Maturity & Historical Gaps Status

1. **Split Persistence Model**: **RESOLVED (Phase 5)** — Multi-tenant isolation implemented in PostgreSQL with atomic repository switching and per-user active repository constraints.
2. **Unauthenticated Backend & Token Gap**: **RESOLVED (Phase 5 & 6)** — Two-tier authentication (`INTERNAL_API_SECRET` and HMAC-SHA256 user identity assertion) and private repository support with credential redaction.
3. **Heavy Synchronous Request Lifecycle**: **RESOLVED (Phase 9)** — `IndexingCoordinator` introduces bounded background indexing (`MAX_CONCURRENT_INDEXING_JOBS=2`), persistent status tracking in database (`status`, `stage`, `progress_pct`, `error_message`), duplicate rejection (HTTP 409 Conflict), startup crash recovery (`recover_stale_indexing_jobs`), and real-time frontend status polling.
4. **API Rate Limiting & Denial-of-Service Defense**: **RESOLVED (Phase 9)** — `RateLimitMiddleware` enforces sliding-window throttling (120 req/min general, 10 req/min indexing).
5. **Observability & Probes**: **RESOLVED (Phase 9)** — Structured stage duration logging and `/api/v1/health/ready` probe for database and storage health.
6. **Real-World Acceptance & Deployment Validation**: **RESOLVED (Phase 10)** — Verified against live PostgreSQL database, local Ollama LLM (`llama3.2:latest`), multi-tenant isolation, crash recovery, and large repository boundaries (`next.js`, 1000 files, 37.46 MB peak memory). Dockerfile validated statically for single-worker and git availability.
