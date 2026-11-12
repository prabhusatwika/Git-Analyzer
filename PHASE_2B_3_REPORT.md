# Phase 2B.3 Report — Repository Structure Understanding

**Status**: **Phase 2B.3 Complete** (stopping for review before Phase 2B.4).

---

## 1. Files Created & Modified

- **Created**: `backend/app/schemas/repo_profile.py`
- **Created**: `backend/app/services/indexing/repo_profile_service.py`
- **Created**: `backend/tests/test_repo_profile_service.py`
- **Modified**: `backend/app/core/config.py` (`PROFILE_STORAGE_DIR = "storage/profiles"`)
- **Modified**: `backend/app/services/chunking/chunk_service.py` (optional `discovery` reuse in `create_chunks`)
- **Modified**: `backend/app/services/indexing/repository_indexing_service.py` (profile generation on index, `get_repository_profile`, `delete_repository_profile`)
- **Modified**: `backend/app/services/embeddings/embedding_service.py` (profile generation on `create_embeddings`)
- **Modified**: `backend/app/api/v1/repositories.py` (`repository_id=repository.full_name`, `GET /api/v1/repositories/current/profile`, profile cleanup on `DELETE /api/v1/repositories/current`)
- **Modified**: `backend/tests/test_chunk_service.py` (isolated `tmp_path` profile storage in indexing/embedding tests)
- **Updated**: `FEATURE_STATUS.md`, `IMPROVEMENT_ROADMAP.md`
- **Created**: `PHASE_2B_3_REPORT.md`

*(No frontend, Ollama/LLM config, RAG retrieval/ranking/BM25, batched embedding, or PostgreSQL schema files were modified.)*

---

## 2. Repository Profile Schema & Capabilities

Defined via Pydantic (`RepositoryProfile` in `backend/app/schemas/repo_profile.py`) and persisted deterministically as `<PROFILE_STORAGE_DIR>/<slug>__<sha256_12>/repo_profile.json` using atomic `.tmp` replacement:

1. **Identity & File Statistics (`RepositoryProfile`, `FileStatistics`)**:
   - Captures `schema_version`, `repository_id` (standardized `owner/repo` when provided, with SHA-256 slug isolation so `alice/app` and `bob/app` never collide), and `repository_name`.
   - Summarizes `total_files`, `total_size_bytes`, `skipped_files`, `skipped_reasons`, `by_category`, and `by_extension` directly from `FileParser` discovery.
2. **Programming Languages (`LanguageSummary`)**:
   - Aggregates `file_count`, `total_size_bytes`, sorted `extensions`, and up to 5 `sample_files` per programming language across `source_code` files, sorted deterministically by descending file count then name.
3. **Bounded Directory Tree (`DirectoryNode`)**:
   - Uses repository-relative POSIX paths, excludes ignored directories (`.git`, `node_modules`, `.venv`, `__pycache__`, `dist`, etc.) via `FileParser`, includes recursive `file_count`, `directory_count`, `important_files`, `files`, `omitted_file_count`, and `truncated` flag.
   - Bounded by `max_tree_depth=4`, `max_tree_nodes=200`, and `max_files_per_dir=20` (prioritizing `important_files` when capping per-directory listings).
4. **Cross-Ecosystem Dependency & Package Manager Extraction (`DependencyEntry`)**:
   - Supports `package.json` (`npm` / `pnpm` / `yarn` / `bun`), `requirements*.txt` (`pip`, hardened PEP-508 matching), `pyproject.toml` (`pip` / `poetry` / `uv` via stdlib `tomllib`), `go.mod` (`go`), `Cargo.toml` (`cargo`), `pom.xml` (`maven` via stdlib `xml.etree.ElementTree`), `build.gradle` / `build.gradle.kts` (`gradle`), `composer.json` (`composer`), and `Gemfile` (`bundler`).
   - Extra non-ignored manifests not in `FileParser.SUPPORTED_EXTENSIONS` (`go.mod`, `build.gradle`, `build.gradle.kts`, `Gemfile`) are inspected safely in root, direct non-ignored subdirectories, and discovered ancestor directories while enforcing symlink, secret, size, and binary guards.
5. **Evidence-Backed Frameworks, Technologies & Databases (`DetectedTechnology`, `EvidenceItem`)**:
   - Detects web/backend/AI/ORM/testing frameworks, runtimes, CI/CD, containerization, and databases (including `docker-compose.yml` image parsing and `.sql` files) strictly from dependency manifests, config files, and infrastructure artifacts — never from unverified prose/comments — attaching `{source, detail}` evidence to every entry.
6. **Entry Points, Specialized File Groups & README Summary (`EntryPointInfo`, `ReadmeSummary`)**:
   - Identifies validated `package.json` `main`/`module` targets, non-test `FastAPI()`/`Flask()`/__main__ hints (reusing Phase 2B.2 chunk metadata), and standard entry paths (`main.py`, `app.py`, `src/app/page.tsx`, `cmd/*/main.go`, `*Application.java/.kt`, etc.), explicitly excluding test directories/files to avoid false positives.
   - Lists sorted `configuration_files`, `infrastructure_files`, `database_files`, and `documentation_files`.
   - Extracts `ReadmeSummary` (`path`, `title`, `headings`, `summary`) while stripping YAML frontmatter, badge markup, and ignoring headings inside fenced code blocks.

---

## 3. Safety, Error Handling & Indexing Integration

- **Secret & Binary Guards**: Reuses `FileParser.is_secret_or_excluded_file`, `is_binary_file`, symlink checks, and `INDEX_MAX_*` limits so `.env`, `.env.local`, `credentials.json`, `secrets.yaml`, private keys, binaries, and oversized files are never leaked into `repo_profile.json`.
- **Malformed Config Resilience**: Invalid JSON, TOML, or XML manifests record non-fatal `warnings` without aborting indexing.
- **No Duplicate Discovery Pass**: `ChunkService.create_chunks` accepts optional `discovery`, so `RepositoryIndexingService` and `EmbeddingService` run `FileParser.discover_files` once and feed it to both chunking and profiling.
- **Lifecycle Hooks**:
  - `POST /api/v1/repositories/public` passes `repository_id=repository.full_name` to `RepositoryIndexingService.index_repository(...)`, writing/updating `repo_profile.json`.
  - `GET /api/v1/repositories/current/profile` returns the active repository's profile (`None` if not connected).
  - `DELETE /api/v1/repositories/current` deletes both Chroma embeddings and the stored profile directory.

---

## 4. Verification & Exact Results

| Check | Command | Environment | Exact Result |
|---|---|---|---|
| Backend Lint | `..\.venv\Scripts\ruff.exe check app tests` | Sandbox | **`All checks passed!`** (exit 0) |
| Focused Profile & Chunk Tests | `..\.venv\Scripts\python.exe -m pytest tests/test_repo_profile_service.py tests/test_chunk_service.py -k "not api" -v` | Sandbox | **`14 passed, 1 deselected, 2 warnings in 1.65s`** (exit 0) |
| Real Codebase Dry-Run (`frontend` & `backend/app`) | `RepositoryProfileService.generate_profile(...)` | Sandbox | **`frontend`**: 90 files, `['typescript', 'javascript']`, `['ESLint', 'Next.js', 'NextAuth.js', 'React', 'Tailwind CSS', 'TypeScript']`, entry points `['src/app/layout.tsx', 'src/app/page.tsx']`; **`backend/app`**: 60 files, `['python']`, entry point `['main.py']`; `.env.local` and binary assets skipped cleanly |
| Complete Backend Pytest Suite | `..\.venv\Scripts\python.exe -m pytest -v` | Outside Sandbox (`BypassSandbox: true`) | **`53 passed, 2 warnings in 5.88s`** (exit 0) |

---

## 5. Known Limitations & Next Step (Awaiting Approval)

1. **Manifest-Driven Detection**: Technology detection intentionally prioritizes package manifests, config files, Compose images, and structural entry points; custom vendored libraries without a manifest entry are not inferred from arbitrary imports alone.
2. **Existing Persistent Profiles**: Pre-existing clones/collections in `storage/` need one re-index pass to generate their `repo_profile.json`.
3. **Next Scheduled Phase (`Phase 2B.4`)**: Batched embeddings (`encode()` batching) and batched Chroma inserts remain deferred to Phase 2B.4, and RAG prompt/retrieval injection of `repo_profile.json` remains scoped for Phase 2C.
