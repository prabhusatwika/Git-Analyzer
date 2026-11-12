# RAG Pipeline Audit — Git-Analyzer

This audit evaluates the end-to-end Retrieval-Augmented Generation (RAG) system against the 10 diagnostic questions and future capability checklist, grounded strictly in observed codebase behavior.

---

## 1. Current RAG Pipeline Summary

1. **Ingestion (`file_parser.py` -> `chunk_service.py` -> `repository_indexing_service.py`)**:
   - Scans cloned repo with `Path.rglob("*")`, keeps 16 source/markdown extensions, skips paths containing `.git`, `node_modules`, `dist`, `build`.
   - Truncates file list to **`files[:100]`** (`chunk_service.py:34`).
   - Splits raw text into fixed `1200`-char chunks with `250`-char overlap (`chunk_service.py:8-27`).
   - Generates 384-dim normalized vectors via `BAAI/bge-small-en-v1.5` (`local_embedding_service.py`) and adds them 1-by-1 to ChromaDB collection `"repository_chunks"` with metadata `repository` (short repo name), `file_path` (absolute OS path), `language` (suffix).
2. **Query Understanding (`question_classifier.py`, `file_detector.py`)**:
   - Normalizes question and matches hardcoded substring phrases across 11 intents (`conversation`, `debugging`, `architecture`, `disadvantages`, `improvements`, `roadmap`, `parameters`, `technology`, `features`, `repository`, `file`, `code`).
   - Regex-detects first filename (`[\w\-]+\.(ext)`).
3. **Retrieval (`semantic_search_service.py`, `rag_service.py`)**:
   - Normalizes `repository_name` via `.split("/")[-1]`.
   - Calls `collection.get(where={"repository": key}, include=["metadatas"])` just to count chunks, then calls `collection.query(..., n_results=12 or 20)`.
   - If `file_name` was detected, post-filters the 12/20 vector results in Python (`file_name.lower() in file_path.lower()`); if empty, silently reverts to the unfiltered results.
4. **Generation & Attribution (`prompt_service.py`, `llm_service.py`, `rag_service.py`)**:
   - Formats raw chunks with relative file path and language into intent-specific prompt templates (`PromptService`), invokes `ollama.chat(model="llama3.2")` with no explicit `num_ctx` or `temperature`, and returns all unique file paths from retrieved chunks as `sources`.

---

## 2. Root-Cause Answers to the 10 RAG Problems

1. **Why does the AI sometimes generate generic or irrelevant answers?**
   - **Hard 100-file truncation** (`chunk_service.py:34`) omits most files in medium/large repos.
   - **Missing config/manifest files** (`package.json`, `pyproject.toml`, `requirements.txt`, `Dockerfile`, `.yml`, `.yaml`, `.toml`, `.env.example` are excluded in `file_parser.py:3-20`), depriving the LLM of stack/dependency ground truth.
   - **Silent context truncation in Ollama** (`llm_service.py:7-23`): `RAGService` sends up to `20 × 1200` chars (~6k–8k tokens) + ~700-token system/task instructions without setting `options={"num_ctx": ...}`. Ollama's default 2048/4096 context window drops the earliest instructions or chunks.
   - **Hardcoded irrelevant hints**: `prompt_service.py:112-118` embeds Firebase/Expo prompt hints into all `technology` queries.

2. **Why does retrieval sometimes select unrelated code chunks?**
   - **No hybrid/keyword search** (`semantic_search_service.py`): Pure dense vector search (`bge-small-en-v1.5`) struggles with exact symbol names, API routes, env vars, and file names.
   - **No similarity threshold / reranking**: All top-12 or top-20 chunks are returned even when cosine/L2 distance is poor.
   - **Broken file filtering** (`rag_service.py:69-77`): Global vector search runs first; if the named file isn't in top-12/20, post-filtering returns empty and silently uses unrelated chunks.
   - **Chunk truncation & lack of context header**: `1200` chars of dense code often exceeds `bge-small-en-v1.5`'s 512-token limit (truncating the end of the chunk), and chunks contain no file-path or symbol-name header in the embedded text.

3. **Does the question classifier correctly understand different question types?**
   - **Partially / Fragile**: `question_classifier.py` relies on exact English substring matches (`INTENT_PHRASES`). Rephrased questions (e.g., `"how does auth work?"`, `"walk me through the RAG pipeline"`, `"what endpoints are exposed?"`) miss all phrases and default to `"code"`.
   - **Ordering & duplication flaws**: `roadmap` list has duplicated entries (lines 55–76); `FILE_EXTENSIONS` runs after `_detect_specific_intent` but before `INTENT_PHRASES`, misclassifying `"explain architecture in rag_service.py"` as `"file"` instead of `"architecture"` or multi-intent.

4. **Can the system understand the complete repository architecture?**
   - **No.** It has no repository directory tree, no entry-point/manifest summary, no import/dependency graph, and no module-level summaries. For `"architecture"` queries, it blindly fetches 20 isolated 1200-char slices from at most 100 files.

5. **Are source-file references accurate?**
   - **Partially / Misleading**: `rag_service.py:150-165` returns every unique file from the retrieved top-12/20 chunks as `sources`, even files the LLM ignored or that were irrelevant noise. It has **no line numbers** (`start_line`, `end_line`), no relevance score, and no check verifying that files mentioned in the answer actually exist in the repository.

6. **Does the LLM hallucinate features that do not exist?**
   - **Yes, frequently when context is incomplete or ambiguous.** Factors: (a) `temperature` is left at Llama 3.2 default (`llm_service.py:7`), (b) `num_ctx` truncation can strip `BASE_EVIDENCE_RULES`, (c) missing `package.json`/config files forces guessing, and (d) `ai-chat-section.tsx:139` prompts users to ask about commit history, PR risk, and code ownership—none of which are indexed, tempting `llama3.2` to speculate.

7. **Does repository switching completely clear previous repository context?**
   - **No.**
     - **Frontend**: `AiChatSection` (`ai-chat-section.tsx:47`) never resets `messages` or `error` when `repositoryName` changes.
     - **Backend / Multi-repo**: `ChromaService` keys chunks by short `repo.name` (`repository_indexing_service.py:57`, `semantic_search_service.py:17`), so switching between `ownerA/app` and `ownerB/app` collides in ChromaDB. `CloneService.clone_repository` (`clone_service.py:32`) also skips cloning if `storage/repositories/<name>` already exists on disk!
     - **Multi-user**: `CurrentRepositoryService` uses one global `storage/current_repository.json`.

8. **Can the ingestion pipeline handle large GitHub repositories?**
   - **No.**
     - `ChunkService` silently drops everything after 100 files (`chunk_service.py:34`).
     - `FileParser.get_source_files` traverses `.git`/`node_modules` with `rglob("*")` before filtering and enforces no `MAX_FILE_SIZE_MB` guard (`constants.py:3` is unused).
     - `RepositoryIndexingService` encodes and inserts chunks **synchronously 1-by-1** inside `POST /api/v1/repositories/public`, causing timeouts and high memory/CPU latency on large repos (like `next.js` present in `storage/repositories/`).

9. **Is the current chunking strategy appropriate for source code?**
   - **No.** Fixed `1200`-char / `250`-overlap slicing (`chunk_service.py:8-27`) splits mid-function/mid-class, breaks syntactic units, omits `start_line`/`end_line` and enclosing symbol context, exceeds 512 tokens on dense code, and does not prepend file path / symbol metadata to embedded text.

10. **Are retrieval and context construction sufficiently optimized?**
    - **No.** Missing: BGE query instruction prefix, batched embeddings, Chroma count avoidance (redundant full-repo `collection.get` on every query), hybrid BM25 + dense search, RRF, reranking, deduplication/merging of adjacent chunks from the same file, and token-budgeted context packing.

---

## 3. Detailed Technical Findings & Recommendations

### Issue R1: File Filtering Excludes Critical Config/Manifest Files & Traverses Ignored Dirs
- **Exact file path**: `backend/app/services/parser/file_parser.py` (lines 3–56)
- **Current implementation**: `SUPPORTED_EXTENSIONS` covers 16 code/markdown suffixes; `repository.rglob("*")` walks all directories and filters `.git`, `node_modules`, `dist`, `build` afterward; `MAX_FILE_SIZE_MB` (`backend/app/core/constants.py:3`) is unused.
- **Identified problem**: Excludes `.json`, `.yml`, `.yaml`, `.toml`, `.env.example`, `Dockerfile`, `.sql`, `.html`, `.css`, `.prisma` (breaking tech-stack, API/DB config, and infra Q&A); walks huge ignored dirs (`.venv`, `.next`, `__pycache__`, `vendor`, `target`); indexes huge/minified files.
- **Recommended improvement**: Replace `rglob("*")` with `os.walk` pruning ignored directories in-place; expand extensions + special filenames (`Dockerfile`, `Makefile`, `requirements*.txt`, `package.json`, `pyproject.toml`, `docker-compose*.yml`); skip lockfiles/minified files and files > `MAX_FILE_SIZE_MB` (or >500 KB for index).
- **Expected outcome**: Accurate stack/dependency/infra answers and dramatically faster repo scanning.
- **Testing strategy**: Unit test `FileParser.get_source_files` on a fixture tree containing `package.json`, `Dockerfile`, `node_modules/`, `.venv/`, `bundle.min.js`, and an oversized file.

### Issue R2: Hard 100-File Limit & Naive Character Chunking Without Line Numbers
- **Exact file path**: `backend/app/services/chunking/chunk_service.py` (lines 7–64)
- **Current implementation**: Truncates `files = files[:100]`; slices strings by 1200 chars / 250 overlap; emits absolute path with no line numbers or symbols.
- **Identified problem**: Drops >90% of real repositories; splits functions/classes mid-body; lacks `start_line`/`end_line` for citations; exceeds 512-token embedding window on dense code; embeds without file-path header.
- **Recommended improvement**: Remove the `[:100]` test limit (use configurable prioritization/budgeting for mega-repos); implement line-aware + syntax/AST-aware chunking (Python `ast` + regex/block splitters for JS/TS/Java/Go, fallback line-bounded splitter ~350–450 tokens); store normalized relative `file_path`, `start_line`, `end_line`, `symbol_name`, `chunk_type`; prepend `# File: <rel_path> | Lines: <start>-<end>` to embedding text.
- **Expected outcome**: Complete repository coverage, coherent code chunks, and exact file+line citation support.
- **Testing strategy**: Unit tests verifying line range accuracy (`content == original_lines[start-1:end]`), zero dropped files on >100-file fixtures, and valid function-level splits for `.py` and `.ts` files.

### Issue R3: Slow Unbatched Indexing & Triple Model Loading
- **Exact file path**: `backend/app/services/indexing/repository_indexing_service.py` (lines 7–74), `backend/app/services/embeddings/local_embedding_service.py` (lines 4–19), `backend/app/services/embeddings/embedding_service.py`, `backend/app/services/vectorstore/chroma_service.py`
- **Current implementation**: Separate module-level `LocalEmbeddingService()` instances in 3 services; `generate_embedding` and `chroma.add_embedding` called inside a `for chunk in chunks` loop; Chroma collection created without explicit cosine space.
- **Identified problem**: Loads `BAAI/bge-small-en-v1.5` 3× into RAM; indexing 1,000 chunks takes many seconds/minutes synchronously during HTTP connect; no incremental update check.
- **Recommended improvement**: Use a shared singleton `LocalEmbeddingService` + batch `model.encode(texts, batch_size=64, normalize_embeddings=True)` + batched `collection.add(ids=..., embeddings=..., documents=..., metadatas=...)` (in batches of ~500); store repo tree/manifest summary and commit SHA for incremental re-indexing; run large repo indexing via background job + status polling.
- **Expected outcome**: 5–15× faster indexing, ~66% less embedding RAM usage, non-blocking UI.
- **Testing strategy**: Benchmark indexing time on a 300-file repo; verify singleton identity across services; integration test verifying batch count matches chunk count in Chroma.

### Issue R4: Pure Vector Search, Missing Hybrid BM25 + RRF + Reranking, and Redundant Chroma `.get()`
- **Exact file path**: `backend/app/services/search/semantic_search_service.py` (lines 19–130), `backend/app/services/rag/rag_service.py` (lines 63–78)
- **Current implementation**: Calls `collection.get(where=...)` on every query before `collection.query(...)`; no BGE query prefix; no keyword/BM25 search; no query expansion; no RRF; no reranking; no distance cutoff; file filter happens *after* top-K vector search.
- **Identified problem**: Exact identifier/function/route queries fail; named file queries miss files not in global top-12/20; irrelevant chunks pollute LLM context; extra full-metadata read adds latency.
- **Recommended improvement**:
  1. Remove redundant `collection.get` before `collection.query`.
  2. When a file path/name is detected, query Chroma with `where={"$and": [{"repository": repo_key}, ...]}` or match normalized repo file list directly, instead of post-filtering global top-K.
  3. Add lightweight lexical/BM25 search (e.g., `rank_bm25` or SQLite FTS5 / in-memory inverted index over repo chunks) alongside dense vector search, fused with **Reciprocal Rank Fusion (RRF)**: $\text{score}(d) = \sum_i \frac{1}{k + r_i(d)}$ ($k=60$).
  4. Add lightweight query expansion (intent-aware keyword/synonym expansion or multi-query for broad architecture/tech queries) and optional local cross-encoder reranking (e.g., `BAAI/bge-reranker-base` or `ms-marco-MiniLM-L-6-v2`) over top-25 RRF candidates -> top-8/10 chunks.
  5. Filter out chunks below a minimum relevance threshold (unless file-targeted).
- **Expected outcome**: High precision on exact symbol/API/file queries and stronger recall on conceptual queries.
- **Testing strategy**: Build an evaluation suite of 15–20 golden Q&A queries (symbol lookup, file explanation, architecture, stack, debugging) measuring Recall@8 and MRR before vs. after hybrid RRF.

### Issue R5: Fragile Rule-Based Question Classifier & Weak File Detector
- **Exact file path**: `backend/app/services/rag/question_classifier.py` (lines 5–255), `backend/app/services/rag/file_detector.py` (lines 4–13)
- **Current implementation**: Hardcoded `INTENT_PHRASES` substring matching; `FileDetector` captures only `[\w\-]+\.(ext)` without directory path.
- **Identified problem**: Natural phrasing defaults to `"code"`; path-qualified files like `src/app/dashboard/page.tsx` collapse to `page.tsx`; `roadmap` phrase list has duplicates.
- **Recommended improvement**: Expand `QuestionClassifier` with regex/keyword patterns + lightweight embedding similarity fallback (using already-loaded `BAAI/bge-small-en-v1.5` against intent exemplars, zero extra LLM call latency!) or optional fast structured intent route; update `FileDetector` to capture full relative paths like `[\w\-./\\]+\.(ext)` and resolve against the repo's indexed file manifest.
- **Expected outcome**: Accurate intent routing across natural phrasing and disambiguation of identically named files (`page.tsx`, `index.ts`, `route.ts`).
- **Testing strategy**: Parameterized pytest suite of 40+ diverse user questions covering all intents, ambiguous terms (`"ML features"` vs `"app features"`), and nested file paths.

### Issue R6: Context Construction, Ollama `num_ctx` Truncation & Repo Architecture Blindness
- **Exact file path**: `backend/app/services/rag/rag_service.py` (lines 93–177), `backend/app/services/rag/prompt_service.py` (lines 4–271), `backend/app/services/llm/llm_service.py` (lines 4–25)
- **Current implementation**: Concatenates up to 20 chunks (~24k chars) + large prompt without token budgeting; `ollama.chat(model="llama3.2", ...)` passes no `options`; no repository tree/manifest/dependency summary; `sources` lists every retrieved file blindly.
- **Identified problem**: Silent context overflow in Ollama drops rules or chunks; `llama3.2` lacks global architecture visibility; non-Firebase repos receive Firebase prompt noise; source list includes unused chunks and lacks line numbers.
- **Recommended improvement**:
  1. Generate and store a compact **Repository Profile** at index time (directory tree up to depth 3–4, detected tech stack from manifests, entry points, README summary) and inject it into `repository`, `architecture`, `technology`, `disadvantages`, `improvements`, `roadmap` prompts.
  2. Merge adjacent/overlapping chunks from the same file and enforce a strict character/token budget (~3,000–4,500 context tokens) matching explicit Ollama `options={"num_ctx": 8192, "temperature": 0.1}` in `llm_service.py`.
  3. Clean `PromptService` (remove repo-specific Firebase bias from generic `technology` template) and require inline citations `[path:start-end]`.
  4. Return structured `sources` with `file_path`, `start_line`, `end_line`, `score`, prioritized/filtered to cited or high-scoring chunks.
- **Expected outcome**: Grounded, repo-wide architectural answers, dramatic reduction in hallucinations, and verifiable file+line citations.
- **Testing strategy**: Prompt-budget unit tests ensuring total prompt <= `num_ctx`; end-to-end RAG tests checking that cited paths exist in the indexed repo and `start_line`/`end_line` are valid.

### Issue R7: Repository Isolation & Chat State Leakage
- **Exact file path**: `backend/app/services/indexing/repository_indexing_service.py` (line 57), `backend/app/services/search/semantic_search_service.py` (line 17), `backend/app/services/repository/clone_service.py` (line 32), `backend/app/services/repository/current_repository_service.py`, `frontend/src/components/dashboard/ai-chat-section.tsx` (lines 47–60)
- **Current implementation**: Chroma keys by short `repo.name`; `CloneService` skips clone if folder exists; global JSON file holds active repo; frontend `AiChatSection` does not clear `messages` on `repositoryName` change and persists nothing.
- **Identified problem**: Collisions between identically named repos across owners/users; stale local clones; cross-user interference; stale chat messages shown after switching repos.
- **Recommended improvement**: Key Chroma metadata, clone directories, and DB records by `user_id` + `full_name` (or `repo_id`); store `repository_full_name` consistently across `dashboard/page.tsx` and `dashboard/ai-chat/page.tsx`; clear/load per-repo chat history in PostgreSQL (or reset `messages` in `useEffect([repositoryName])` immediately as Phase 1 fix).
- **Expected outcome**: Strict per-user and per-repository isolation across disk, vector store, DB, and UI.
- **Testing strategy**: Integration test connecting `ownerA/demo` and `ownerB/demo`, verifying isolated Chroma queries and isolated UI chat history on switch.

---

## 4. Feasibility Assessment of Section 4 Future Improvements

| Proposed Improvement | Current State | Feasibility with Local Stack (Ollama + Llama 3.2 + BGE) |
|---|---|---|
| Intent-aware question classification | Partial (phrase rules) | **High** — hybrid regex + BGE embedding similarity; zero extra latency. |
| Hybrid search (semantic + keyword) | Missing | **High** — `rank_bm25` or SQLite FTS5 over stored chunks; fast, local, CPU-only. |
| Query expansion | Missing | **High** — lightweight heuristic/code-synonym expansion or single fast Llama 3.2 rewrite for complex queries. |
| Improved RRF and reranking | Missing | **High** — RRF is pure Python (~5 lines); local `CrossEncoder` (`bge-reranker-base` / MiniLM) runs on CPU for top-20 candidates. |
| Intelligent context construction | Missing | **High** — token budgeting + same-file chunk merging + repo profile injection. |
| Evidence-based answer generation | Partial (prompt rules) | **High** — explicit `num_ctx: 8192`, `temperature: 0.1`, grounded context, post-check of cited paths. |
| Accurate file & line-level citations | Missing | **High** — store `start_line`/`end_line` during chunking and display in UI `Sources`. |
| Repository architecture understanding | Missing | **High** — deterministic repo tree + entry-point/manifest summary generated at index time. |
| Technology stack detection | Partial (LLM-only, missing manifests) | **High** — deterministic parser for `package.json`, `pyproject.toml`, `requirements.txt`, `Dockerfile`, `go.mod`, etc. |
| Code relationship analysis | Missing | **Medium-High** — static AST import/call/router graph (`ast` for Python, regex/tree-sitter for JS/TS) stored as metadata/graph JSON. |
| Bug & potential issue identification | Partial (LLM prompt only) | **Medium** — combine static checks / pattern scanners + targeted code retrieval; avoid claiming unverified runtime bugs. |
| Public GitHub repository analysis | Partial (<=100 files, sync) | **High** — remove 100-file cap, add background jobs + batch indexing + optional user OAuth token for rate limits/private repos. |
| Incremental indexing & updates | Missing | **High** — track `commit_sha` and per-file content SHA-256 hashes; re-embed only changed files. |
| Conversation isolation between repos | Broken (UI leak + short-name collision) | **High** — scope by `repo_id`/`full_name` + PostgreSQL `chat_sessions`/`chat_messages` tables. |
