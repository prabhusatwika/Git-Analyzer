# Project Architecture — Git-Analyzer (RepoMind AI)

## 1. Repository & Monorepo Overview

`git-analyzer/` is organized as a multi-package workspace:

| Directory | Purpose | Stack |
|---|---|---|
| `frontend/` | Web UI, GitHub OAuth, dashboard & AI chat | Next.js `15.5.20`, React `19.2.4`, TypeScript 5, Tailwind CSS 4, shadcn/ui, NextAuth `5.0.0-beta.31` |
| `backend/` | REST API, GitHub cloning, parsing, chunking, embeddings, RAG & Ollama orchestration | FastAPI, SQLAlchemy, PostgreSQL (`psycopg2`/`psycopg`), ChromaDB, `sentence-transformers`, `ollama`, `GitPython` |
| `shared/` | `@repomind/shared` TypeScript contract package (currently minimal) | TypeScript (`ApiResponse`, `HealthCheckResponse`, `Environment`) |
| `infrastructure/` | Dockerfiles (`Dockerfile.frontend`, `Dockerfile.backend`), `docker-compose.yml` (frontend, backend, postgres, redis), K8s/Terraform placeholders | Docker, PostgreSQL 16, Redis 7 |
| `docs/` | Project documentation (`README.md`, `getting-started.md`; architecture spec files are empty) | Markdown |

---

## 2. Backend Architecture (`backend/app/`)

### 2.1 Application Entry & Routing
- **`backend/app/main.py`**: Initializes FastAPI with CORS (`settings.CORS_ORIGINS`), runs `init_db()` on lifespan startup (`Base.metadata.create_all`), exposes `/health`, mounts `api_router` at `/api/v1`, and **redundantly mounts `chat_router` a second time** at `/api/v1` (lines 34–36).
- **`backend/app/api/v1/router.py`**: Aggregates v1 routers; also **mounts `search.router` twice** (lines 27 and 37).

### 2.2 Active API Endpoints

| Method & Path | Handler File | Purpose | Persistence / Engine |
|---|---|---|---|
| `GET /health` | `backend/app/main.py` | Liveness check | None |
| `GET /api/v1/` | `backend/app/api/v1/router.py` | API v1 root | None |
| `POST /api/v1/repositories/public` | `backend/app/api/v1/repositories.py` | Fetch GitHub public metadata, shallow-clone repo, index chunks into ChromaDB, save active repo state | `storage/repositories/<name>`, `storage/chroma`, `storage/current_repository.json` |
| `GET /api/v1/repositories/current` | `backend/app/api/v1/repositories.py` | Load currently active repository | `storage/current_repository.json` |
| `DELETE /api/v1/repositories/current` | `backend/app/api/v1/repositories.py` | Delete Chroma embeddings, delete cloned repo, clear JSON state | `storage/chroma`, `storage/repositories/<name>`, `storage/current_repository.json` |
| `POST /api/v1/repositories/connect` | `backend/app/api/v1/connected_repositories.py` | **Unused by frontend**: Connect 1 repo per user in PostgreSQL | PostgreSQL (`users`, `connected_repositories`) |
| `GET /api/v1/repositories/connected` | `backend/app/api/v1/connected_repositories.py` | **Unused by frontend**: Get user's connected repo from PostgreSQL | PostgreSQL |
| `DELETE /api/v1/repositories/disconnect` | `backend/app/api/v1/connected_repositories.py` | **Unused by frontend**: Remove user's connected repo from PostgreSQL | PostgreSQL |
| `POST /api/v1/chat` | `backend/app/api/v1/chat.py` | Run RAG pipeline (intent classification -> search -> prompt -> Ollama `llama3.2`) | ChromaDB + Ollama |
| `POST /api/v1/search` & `GET /api/v1/search/debug/{repository_name}` | `backend/app/api/v1/search.py` | Direct semantic search & Chroma metadata debug inspection | ChromaDB |
| `POST /api/v1/parser/scan` | `backend/app/api/v1/parser.py` | Count files by extension in a local repo path | Local filesystem |
| `POST /api/v1/chunking/create` | `backend/app/api/v1/chunking.py` | Create text chunks for a local repo path | Local filesystem |
| `POST /api/v1/embedding/create` | `backend/app/api/v1/embedding.py` | Chunk & embed a local repo path into ChromaDB | ChromaDB |
| `GET /api/v1/analysis/`, `/auth/`, `/jobs/` | `analysis.py`, `auth.py`, `jobs.py` | Placeholder health stubs only | None |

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
4. **Unused Configured Dependencies**:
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
  - `AiChatSection` (`frontend/src/components/dashboard/ai-chat-section.tsx`) is a Client Component holding chat `messages` in ephemeral React `useState` and calling `askRepositoryAI` (`frontend/src/lib/api/chat.ts`) -> `POST /api/v1/chat`.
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
                ├── QuestionClassifier (rule-based phrase matching)
                ├── FileDetector (regex filename extraction)
                ├── SemanticSearchService (Chroma vector query, n=12 or 20)
                ├── Optional post-filter by detected filename
                ├── PromptService (intent-specific template + raw chunks)
                └── LLMService -> Ollama chat(model="llama3.2") -> Answer + all chunk sources
```

---

## 5. Key Architectural Gaps & Divergences

1. **Split Persistence Model**: PostgreSQL (`User`/`ConnectedRepository`) and single-tenant JSON (`current_repository.json`) are disconnected; active UI uses the global JSON file, breaking multi-user isolation.
2. **Unauthenticated Backend & Token Gap**: `INTERNAL_API_SECRET` is never checked in FastAPI, and `/repositories/public` does not accept/use the user's GitHub token, breaking cloning for private repos listed in the UI.
3. **Client vs. Server Fetch Mismatch**: `backendFetch` is invoked from both Server Components (`backend:8000` in Docker) and Client Components (browser cannot resolve `backend:8000` or access `BACKEND_API_SECRET`).
4. **Heavy Synchronous Request Lifecycle**: Cloning, embedding, and indexing happen synchronously inside `POST /api/v1/repositories/public`, while `jobs.py` and `REDIS_URL` sit unused.
5. **Duplicate Model Loading & Router Mounting**: `LocalEmbeddingService` is instantiated 3 times across module singletons (`repositories.py`, `embedding.py`, `search.py`/`chat.py`), and `chat_router`/`search.router` are registered twice in FastAPI.
