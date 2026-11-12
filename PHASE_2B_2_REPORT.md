# Phase 2B.2 Report — Intelligent & Syntax-Aware Code Chunking

**Status**: **Phase 2B.2 Complete** (stopping for review before Phase 2B.3).

---

## 1. Files Modified & Created

- **Created**: `backend/app/services/chunking/language_chunkers.py`
- **Modified**: `backend/app/services/chunking/chunk_service.py`
- **Modified**: `backend/app/core/config.py`
- **Modified**: `backend/app/services/embeddings/embedding_service.py`
- **Modified**: `backend/app/services/indexing/repository_indexing_service.py`
- **Modified**: `backend/app/services/rag/rag_service.py`
- **Modified**: `backend/tests/test_chunk_service.py`
- **Created**: `backend/tests/test_language_chunkers.py`
- **Updated**: `FEATURE_STATUS.md`, `IMPROVEMENT_ROADMAP.md`
- **Created**: `PHASE_2B_2_REPORT.md`

*(No frontend, Ollama/LLM config, retrieval ranking/BM25, or PostgreSQL schema files were modified.)*

---

## 2. Chunking Strategy by Language & File Type

| Format / Group | Parsing Strategy Used | Extracted Logical Boundaries |
|---|---|---|
| **Python (`.py`)** | **Full Stdlib AST (`ast.parse`)** with indentation-based fallback on `SyntaxError` | Module docstring (`documentation`), grouped `imports`, `constants`, decorator-inclusive `function` / `async def`, intact `class` (when `<= max_chars`), oversized `class` split into header + `Class.method` (`method`), `__main__` / top-level `module` statements |
| **JavaScript & TypeScript (`.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.mts`, `.cts`)** | **Lexical string/comment/template-literal/brace structural scanner** + line-bounded fallback | Grouped `import` / `export ... from` (`imports`), `interface`, `type`, `enum`, `function`, multi-line & typed arrow functions (`=>`), `class` (oversized classes split into `Class.method`), `constants` |
| **Go (`.go`)** | **Lexical string/raw-string/comment/brace structural scanner** | `package` & grouped `import (...)` (`imports`), `struct`, `interface`, `type`, `const`/`var` (`constants`), `func` (`function`), receiver `func (r *T) M` (`method` as `T.M`) |
| **Rust (`.rs`)** | **Lexical raw-string/lifetime/nested-comment/brace scanner** | `use` / `extern crate` / `mod foo;` (`imports`), `struct`, `enum`, `trait`, `mod` (`module`), `impl` (oversized `impl` split into `Type.fn` `method`s), standalone `fn`, `const`/`static` |
| **Java, C, C++, C#, Kotlin, Swift, PHP** | **Lexical string/triple-quote/comment/brace structural scanner** + attribute/annotation attachment | `package`/`import`/`using`/`#include`/`use`/`namespace` (`imports`/`namespace`), `class`/`struct`/`interface`/`trait`/`enum`/`record`, functions & oversized container methods (`Container.method`), `#define`/declarations (`constants`) |
| **Ruby (`.rb`)** | **Keyword/comment/string block scanner** (`module`/`class`/`def`/`do ... end`) | `require` / `include` (`imports`), `module`, `class` (oversized classes split into `Class.method`), `def` (`function`/`method`), uppercase constants |
| **JSON, YAML, TOML, INI, XML** | **Structural section/key scanners** | JSON top-level object keys (`scripts`, `dependencies`, etc.); YAML top-level keys (with 2-space subkey splitting for oversized `services`/`jobs`); TOML/INI `[section]` blocks; XML top-level child elements; malformed files fall back cleanly to line-bounded blocks |
| **Dockerfile, Shell, `.env.example`, `.gitignore`, `requirements*.txt`** | **Instruction/function/blank-line section scanners** | Dockerfile `FROM` build stages (breaking oversized stages at `RUN`/`COPY`/instruction boundaries respecting `\`); Shell functions + section blocks (`infrastructure`); `.env`/`.gitignore`/`requirements` blank-line groups (`configuration`) |
| **SQL (`.sql`)** | **Statement scanner** respecting `--`, `/* */`, `'...'`, `$$...$$` dollar quotes, and routine `BEGIN...END` blocks | Complete SQL statements + extracted DDL `symbol_name`s (`CREATE TABLE`, `VIEW`, `FUNCTION`, `PROCEDURE`, `TRIGGER`, `INDEX`, `ALTER TABLE`) |
| **Markdown (`.md`, `.mdx`)** | **Heading scanner** respecting YAML frontmatter & ```` ``` ```` / `~~~` code fences | Frontmatter/preamble + ATX heading sections (`#`..`######`) with heading text as `symbol_name` (`#` comments inside fenced code blocks do not split sections) |
| **HTML, CSS, SCSS** | **Landmark element scanner** (HTML) & **brace-aware rule/at-rule scanner** (CSS/SCSS) | HTML `<head>`, `<header>`, `<nav>`, `<main>`, `<section>`, `<article>`, `<aside>`, `<footer>`, `<form>`, `<script>`, `<style>`; CSS/SCSS coalesced `@import`/vars + selectors/`@media` blocks |

---

## 3. Chunk Bounds, Selective Overlap, Edge Cases & Metadata

- **Configurable sizing in `Settings`** (`backend/app/core/config.py`):
  - `CHUNK_MAX_CHARS = 1200`
  - `CHUNK_MIN_CHARS = 100`
  - `CHUNK_OVERLAP_CHARS = 250`
- **No blind cross-block overlap**: Consecutive distinct functions, classes, SQL DDL statements, Markdown sections, etc. have strictly disjoint line ranges. Line-level overlap (`CHUNK_OVERLAP_CHARS`) is applied **only** when a single logical block exceeds `max_chars` and must be split.
- **Small adjacent block coalescing**: Tiny adjacent compatible blocks (`imports`, scalar `constants`, small config lines, gap blocks) coalesce up to `max_chars` so retrieval is not flooded with 1-line import/constant fragments.
- **Edge cases handled cleanly**:
  - Empty / whitespace-only files produce 0 chunks and increment `files_skipped`.
  - Malformed Python syntax (`SyntaxError`) or unclosed braces fall back safely without dropping lines.
  - Unusually long single lines (`len(line) > max_chars`) are sliced cleanly with bounded overlap and `start_line == end_line == line_number` so no content is lost and termination is guaranteed.
- **Chunk schema**: Every chunk includes `id`, `repository_id`, `file_path` (repository-relative POSIX path), `relative_path`, `file_name`, `file_extension`, `extension`, `file_category`, `category`, `language`, `start_line`, `end_line`, `chunk_index` (deterministic 0-based per file), `chunk_type`, `symbol_name`, and `content`.
- **ChromaDB compatibility & RAG path preservation**:
  - `ChunkService.build_chroma_metadata` forwards `repository`, `repository_id`, `file_path`, `file_name`, `file_extension`, `file_category`, `language`, `start_line`, `end_line`, `chunk_index`, `chunk_type`, and `symbol_name` (normalizing `None` to `""` so ChromaDB never raises `TypeError` on `None` metadata values).
  - Both `EmbeddingService` and `RepositoryIndexingService` now use `ChunkService.build_chroma_metadata`.
  - Updated `RAGService._get_relative_path` to return non-absolute relative POSIX paths directly instead of stripping subdirectories via `Path.name`.

---

## 4. Verification & Exact Results

| Check | Command | Environment | Exact Result |
|---|---|---|---|
| Backend Lint | `..\.venv\Scripts\ruff.exe check app tests` | Sandbox | **`All checks passed!`** (exit 0) |
| Focused Chunking & Integration Tests | `..\.venv\Scripts\python.exe -m pytest tests/test_chunk_service.py tests/test_language_chunkers.py -v` | Sandbox | **`18 passed, 2 warnings in 1.10s`** (exit 0) |
| Full Backend Pytest Suite | `..\.venv\Scripts\python.exe -m pytest -v` | Outside Sandbox (`BypassSandbox: true`) | **`44 passed, 2 warnings in 4.82s`** (exit 0) |
| Real Codebase Dry-Run (`backend/app`) | `ChunkService().create_chunks('app')` | Sandbox | **53 files -> 361 chunks** (`max_len=1200`, types: `class`, `constants`, `documentation`, `function`, `imports`, `method`, `module`) |
| Real Codebase Dry-Run (`frontend/src`) | `ChunkService().create_chunks('../frontend/src')` | Sandbox | **80 files -> 487 chunks** (`max_len=1200`, types: `class`, `constants`, `frontend_asset`, `function`, `imports`, `interface`, `module`, `type`) |

*(Note: `test_repositories.py` and `test_health.py` use FastAPI `TestClient`, which blocks on Python 3.12 Windows `socket.socketpair()` inside the sandbox, so the full suite ran with `BypassSandbox: true`. The 2 warnings are pre-existing `anyio` and `starlette.testclient` deprecation notices.)*

---

## 5. Known Limitations & Next Step (Awaiting Approval)

1. **Heuristic Scanners vs Full Parsers**: Python uses `ast.parse`; all other languages use lexical string/comment/brace/keyword structural scanners (not full Tree-sitter ASTs), so highly unconventional macros or deeply nested inline callbacks inside multi-line signatures can fall back to statement/line-bounded chunks.
2. **Existing Vector Re-Indexing Required**: Repositories already stored in `storage/chroma/` retain Phase 2A/2B.1 metadata until re-indexed.
3. **Phase 2B.3 Scope Remaining**: Deterministic `repo_profile.json` extraction and batched embedding/Chroma inserts (`encode()` batching) remain scoped for Phase 2B.3 upon your approval.
