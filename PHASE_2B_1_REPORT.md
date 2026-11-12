# Phase 2B.1 Report — File Parsing & Indexing Architecture

**Status**: **Phase 2B.1 Complete** (stopping for review before Phase 2B.2).

---

## 1. Files Modified & Created

- **Modified**: `backend/app/services/parser/file_parser.py`
- **Modified**: `backend/app/services/chunking/chunk_service.py`
- **Modified**: `backend/tests/test_chunk_service.py`
- **Created**: `backend/tests/test_file_parser.py`
- **Updated**: `FEATURE_STATUS.md`, `IMPROVEMENT_ROADMAP.md`
- **Created**: `PHASE_2B_1_REPORT.md`

*(No frontend, Ollama, retrieval, or database schema files were modified.)*

---

## 2. Supported File Types Added & Exclusions

### Added / Preserved Support
- **Source code (`source_code`)**:
  - Python (`.py`)
  - JavaScript (`.js`, `.jsx`, `.mjs`, `.cjs`)
  - TypeScript (`.ts`, `.tsx`, `.mts`, `.cts`)
  - Java (`.java`)
  - C (`.c`, `.h`) and C++ (`.cpp`, `.cc`, `.cxx`, `.hpp`, `.hxx`, `.hh`)
  - Go (`.go`), Rust (`.rs`), PHP (`.php`), Ruby (`.rb`), C# (`.cs`), Kotlin (`.kt`, `.kts`), Swift (`.swift`)
- **Configuration (`configuration`)**:
  - `.json`, `.yaml`, `.yml`, `.toml`, `.ini`, `.cfg`, `.xml`
  - Safe env templates: `.env.example`, `.env.sample`, `.env.template`
  - `.gitignore`, `requirements.txt`, `requirements-*.txt`, `requirements_*.txt`, `pyproject.toml`, `package.json`, `tsconfig.json`
- **Infrastructure (`infrastructure`)**:
  - `Dockerfile`, `Dockerfile.*`, `*.dockerfile`
  - `docker-compose.yml`, `docker-compose.yaml`, `compose.yml`, `compose.yaml`
  - `.github/workflows/*.yml`, `.github/workflows/*.yaml`
  - Shell scripts (`.sh`, `.bash`, `.zsh`)
- **Documentation (`documentation`)**: `.md`, `.mdx`
- **Database (`database`)**: `.sql`
- **Frontend assets (`frontend_assets`)**: `.html`, `.htm`, `.css`, `.scss`

### Security & Binary Exclusions
- Rejects real env files (`.env`, `.env.local`, `.env.production`, etc.), keys/certs (`.pem`, `.key`, `.p12`, `.pfx`, `.jks`, `.keystore`, `.crt`, `.cer`, `.der`, `.csr`, `.pub`, `.ppk`, `.kdbx`), named secret/credential files (`credentials.json`, `secrets.json`, `secrets.yaml`, `service_account.json`, `id_rsa`, `id_ed25519`, `.npmrc`, `.pypirc`, `.netrc`, `.htpasswd`, `*secret*`/`*credential*` configs), lockfiles (`package-lock.json`, `pnpm-lock.yaml`, `yarn.lock`, `poetry.lock`, `Cargo.lock`, `composer.lock`), minified bundles (`*.min.js`, `*.min.css`, `*.bundle.js`, `*.chunk.js`), binary extensions, and any file containing `\x00` NUL bytes in its 8 KB header sniff.

---

## 3. Directory Traversal & `.gitignore` Improvements

- Replaced `Path.rglob("*")` with `os.walk(..., topdown=True, followlinks=False)`, pruning `dirnames` **in-place before descending** into `.git`, `node_modules`, `.venv`, `venv`, `env`, `__pycache__`, `.next`, `dist`, `build`, `coverage`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.tox`, `.eggs`, `*.egg-info`, `vendor`, `target`, `out`, `.nuxt`, `.svelte-kit`, `.turbo`, `.cache`, `.idea`, `.vscode`, `htmlcov`.
- Added built-in `.gitignore` rule matcher supporting root and nested `.gitignore` files, comments, directory-only rules (`dir/`), anchored paths (`/path`), wildcards, and negation (`!pattern`) without adding third-party dependencies.
- Skips symlinks and tracks canonical resolved paths in `seen_paths` to prevent duplicate file processing.

---

## 4. Safety & Classification Improvements

- Wired `FileParser` directly to `Settings`: `INDEX_MAX_FILES` (`1000`), `INDEX_MAX_FILE_SIZE_BYTES` (`1 MiB`), and `INDEX_MAX_TOTAL_BYTES` (`25 MiB`), with constructor overrides shared cleanly with `ChunkService`.
- Checks `file_path.stat().st_size` **before** binary sniffing or reading file contents into memory (`discover_files` and `read_file`).
- Sorts directories, filenames, and candidate relative POSIX paths deterministically before applying limits, and emits `logger.warning` reasons for skipped files (`gitignore`, `excluded`, `max_files`, `max_file_size`, `max_total_bytes`, `binary`, `empty or unreadable`).
- Added `ParsedFileInfo` and `FileDiscoveryResult` preserving `relative_path`, `extension`, `category`, and `size_bytes`, while maintaining `FileParser.get_source_files(repository_path) -> list[Path]` for existing callers (`POST /api/v1/parser/scan`).
- Propagated `relative_path`, `extension`, and `category` into `ChunkService.create_chunks` chunk dictionaries in preparation for Phase 2B.2 AST/line-numbered chunking.

---

## 5. Tests & Exact Results

| Check | Command | Environment | Exact Result |
|---|---|---|---|
| Backend Lint | `..\.venv\Scripts\ruff.exe check app tests` | Sandbox | **`All checks passed!`** (exit 0) |
| Full Backend Pytest Suite | `..\.venv\Scripts\python.exe -m pytest -v` | Outside Sandbox (`BypassSandbox: true`) | **`29 passed, 2 warnings in 4.37s`** (exit 0) |

New `backend/tests/test_file_parser.py` coverage (8 tests, all passing):
1. Supported programming, DB, docs, frontend asset, shell, and config extensions + categories.
2. Configuration & infrastructure special files (`Dockerfile`, `Dockerfile.prod`, `docker-compose.yml`, `.github/workflows/ci.yml`, `.env.example`, `.gitignore`, `requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `package.json`, `tsconfig.json`).
3. Secret, lockfile, minified bundle, and binary (NUL-byte) file exclusion.
4. Ignored directory pruning verified via `os.walk` spy (proves ignored dirs are never descended into).
5. `.gitignore` matching including directory rules, anchored paths, wildcards, nested `.gitignore`, and negation (`!keep.json`).
6. `max_file_size_bytes` checked before reading file contents into memory (`is_binary_file` / `read_file` spy).
7. `max_total_bytes`, `max_files`, and deterministic sorted relative-path ordering.
8. Default `FileParser()` alignment with `Settings` limits.

*(The 2 warnings are pre-existing `anyio` and `starlette.testclient` deprecation notices.)*

---

## 6. Remaining Limitations & Decisions for Approval

1. **Chunking & Indexing (Phase 2B.2 scope)**: `ChunkService` still splits by 1200-char windows without AST/line numbers, `RepositoryIndexingService` still embeds 1-by-1 without batching or propagating `relative_path`/`category` into Chroma metadata, and no repository structure/tech-stack profile is generated yet.
2. **`.gitignore` Edge Cases**: Built-in matcher covers standard patterns (rooted, directory, wildcard, negation, nested `.gitignore`), though obscure Git edge cases (e.g., character classes with escapes or re-including files inside an already-pruned directory) are not implemented without external `pathspec`.
3. **`POST /api/v1/parser/scan` Response Schema**: `backend/app/api/v1/parser.py` still only tallies `.py`, `.js`, `.ts/.tsx`, and `.md` counts in `ScanRepositoryResponse` to preserve its existing API contract.
4. **Approval Requested**: Ready to proceed with **Phase 2B.2** (AST/line-numbered chunking, repository profile extraction, and batched embeddings) upon your confirmation.
