# Phase 2C.4.2 Assessment — File Detection & Question-Routing Improvements

**Date**: 2026-11-12  
**Type**: Read-Only Architecture & Retrieval Audit  
**Status**: Completed (zero source, configuration, test, dependency, or existing doc edits; zero packages/models installed or downloaded)  
**Recommendation**: **`Implement`** (priorities #1–#3: manifest-backed path-aware `FileDetector`, targeted direct `file_path` retrieval/merge instead of silent post-filter fallback, and word-boundary/unified `QuestionClassifier` file detection — all deterministic with zero LLM calls and zero re-indexing).

---

## 1. Current File-Detection Architecture

File detection currently operates only inside the chat RAG flow ([`RAGService.ask()`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L47-L85)), never inside `/api/v1/search` ([`search.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/api/v1/search.py#L29-L58)) or [`HybridSearchService.search_hybrid()`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L538-L649):

```text
User Question
   ├──► QuestionClassifier.classify(question)
   │       ├── _detect_specific_intent()       (substring check: model/parameter/limitation)
   │       ├── any(ext in q for ext in FILE_EXTENSIONS)  ──► "file"
   │       └── INTENT_PHRASES scoring / "code" fallback
   │
   ├──► FileDetector.detect(question)
   │       └── re.search(FILE_PATTERN, question, re.IGNORECASE) -> first bare filename or None
   │
   ├──► HybridSearchService.search(..., n_results = 20 if intent in ANALYSIS_INTENTS else HYBRID_TOP_K[12])
   │       (BGE-prefixed Dense Search + raw BM25 + RRF_K=60 + optional Cross-Encoder Reranker)
   │       Note: runs COMPLETELY UNFILTERED even when file_name is detected!
   │
   └──► [If file_name detected]:
           search_service.filter_results_by_file(search_results, file_name)
             tests: file_name.lower() in file_path.lower()
             ├── Matches >= 1 in top-12?  ──► Replace context with filtered subset ONLY
             └── Matches == 0 in top-12?  ──► Silently discard filter, keep unrelated top-12,
                                              AND STILL route to build_file_prompt() if file_name truthy!
```

### Interaction with BGE Query Prefix, BM25, RRF, & Reranking
- **BGE Query Prefix (`BGE_QUERY_PREFIX_ENABLED=True`), BM25, RRF, and Reranker**: None receive any signal from `FileDetector`. Retrieval executes identically as generic top-12 hybrid RRF; `FileDetector` acts strictly as an **in-memory post-filter** inside `RAGService.ask()`.
- **Processing Cost**: Zero LLM calls, zero model inference, and zero database reads (`re.search` + list comprehension).

---

## 2. Exact Files, Classes, and Functions Involved

| Component | Exact Location | Current Responsibility |
|---|---|---|
| `FileDetector.detect` | [`backend/app/services/rag/file_detector.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/file_detector.py#L4-L13) | Single regex `r"[\w\-]+\.(js\|jsx\|ts\|tsx\|py\|java\|cpp\|c\|cs\|go\|rb\|php\|json\|yaml\|yml\|md)"`; returns first basename match or `None`. |
| `QuestionClassifier.classify` | [`backend/app/services/rag/question_classifier.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/question_classifier.py#L5-L255) | Substring intent rules (`INTENT_PHRASES`), `_detect_specific_intent()`, and `FILE_EXTENSIONS` substring scan (`lines 165-169`, `231-232`). |
| `RAGService.ask` | [`backend/app/services/rag/rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L47-L147) | Calls `classify()` + `detect()`, runs unfiltered `search()`, optionally calls `filter_results_by_file()`, and selects `build_file_prompt()` if `intent == "file" or file_name`. |
| `HybridSearchService.filter_results_by_file` | [`backend/app/services/search/hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L679-L726) | Substring post-filter `target in file_path.lower()` over `ids`, `documents`, `metadatas`, `distances`, `scores`, `rerank_scores`. |
| `SemanticSearchService.filter_results_by_file` | [`backend/app/services/search/semantic_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/semantic_search_service.py#L94-L120) | Legacy equivalent substring post-filter `file_name.lower() in file_path.lower()`. |
| `PromptService.build_file_prompt` | [`backend/app/services/rag/prompt_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/prompt_service.py#L241-L257) | Instructs the LLM to explain *"a specific file"* strictly from supplied context. |
| Already-Available Manifest Infrastructure *(unused by `FileDetector`)* | [`BM25IndexService`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/bm25_service.py#L291-L300), [`ChromaService` metadata](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/chunking/chunk_service.py#L84-L101), [`RepositoryProfile`](file:///d:/git-project-finalyear/git-analyzer/backend/app/schemas/repo_profile.py#L67-L85) | SQLite `chunks(file_path, ...)` per `repository_id`, Chroma `file_path` / `file_name` metadata, and `repo_profile.json` tree/entry points already store exact indexed repository paths. |

---

## 3. Existing Strengths & Weaknesses

### Strengths
1. **Zero Extra Latency / Zero LLM Cost**: Deterministic regex matching adds < 0.05 ms and zero external/local LLM calls.
2. **Safe on Pure Symbol & Concept Queries**: Queries without file extensions (*"Show me the implementation of generate_query_embedding."*, *"Where is authentication implemented?"*) return `None`, allowing BGE-prefixed Hybrid RRF (`96.25%` Recall@5 on the 20-question benchmark) to work unfiltered.
3. **Graceful Metadata Forwarding**: `ChunkService.build_chroma_metadata()` already stores normalized POSIX `file_path` and `file_name` on every vector, and `HybridSearchService.filter_results_by_file()` preserves `scores` and `rerank_scores`.

### Assessment Question Answers & Weaknesses

| Assessment Question | Current Behavior | Verdict |
|---|---|---|
| Distinguish filename from general technical term? | `FileDetector` avoids bare words, **but** `QuestionClassifier.FILE_EXTENSIONS` uses raw substring `ext in q` (`".c"` matches `"example.com"`, `".py"` matches `"mypy"`, `".md"` matches `"cmd"`). Dotted expressions (`obj.c`, `foo.go`) can also trigger `FileDetector`. | **Weak** |
| Recognize filenames without extensions? | Neither `FileDetector` (`FILE_PATTERN` requires `.ext`) nor `QuestionClassifier` recognizes `"Dockerfile"`, `"requirements.txt"` (if no `.ext` or dotfile `.gitignore`), or stem references like `"database"` / `"config"`. | **No** |
| Handle nested paths & similar filenames? | `FileDetector` discards directories (`frontend/src/app/dashboard/ai-chat/page.tsx` -> `"page.tsx"`), and `filter_results_by_file` tests `target in file_path.lower()`, colliding across Next.js `page.tsx`/`route.ts` files and suffix-matching `"a.py"` inside `"schema.py"`. | **No** |
| Identify files from natural-language descriptions? | `FileDetector` returns `None` on all conceptual queries (*"Where is authentication implemented?"*, *"Which file handles public repository cloning?"*, *"Which component renders the repository chat interface?"*). These depend 100% on Hybrid RRF. | **No (RRF handles it)** |
| Recognize function/class names separately from filenames? | Symbols like `generate_query_embedding` return `None` cleanly (`FileDetector` does not treat snake/camel identifiers as files), unless written with a dotted suffix matching an extension. | **Yes (via `None`)** |
| Handle frontend & backend files correctly? | Misses `.css`, `.scss`, `.html`, `.toml`, `.sql`, `.rs`, `.kt`, `.swift`, `.sh`, `.mjs`, `.mts`, `.mdx`, `.env.example`, `.gitignore`, `Dockerfile` supported by [`FileParser`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/parser/file_parser.py#L11-L90); fails Next.js dynamic route segments like `[...nextauth]/route.ts`. | **Partial** |
| Retrieve multiple relevant files for architecture questions? | Broad architecture questions with no filename work (`top_k=20`). However, mentioning **any** filename causes `detect()` to extract only the first file and `filter_results_by_file()` to drop all other files. | **Broken when a file is named** |
| Preserve exact-symbol lookup accuracy? | Pure symbol queries (`q01`–`q06`) skip file filtering and preserve `1.0000` Recall@5, unless a file is also named and triggers post-filter truncation. | **Yes (unless mixed)** |
| Unnecessary LLM calls / expensive work? | Zero LLM calls and zero expensive work. | **None** |

---

## 4. Concrete Failure Scenarios Supported by Code Inspection

1. **Nested Path Stripping & Collision (`page.tsx` / `route.ts` / `config.py`)**:
   - Query: `"Explain frontend/src/app/dashboard/ai-chat/page.tsx"` -> [`file_detector.py:8`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/file_detector.py#L8) matches `"page.tsx"`, stripping `frontend/src/app/dashboard/ai-chat/`.
   - [`filter_results_by_file`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L704) then keeps `frontend/src/app/page.tsx`, `frontend/src/app/login/page.tsx`, and `frontend/src/app/dashboard/page.tsx` alongside the intended `ai-chat/page.tsx`.
2. **Substring False-Positive Collision (`a.py` in `schema.py`, `r.py` in `file_parser.py`)**:
   - Query referencing `a.py` or `user.py` checks `"a.py" in "backend/app/schemas/schema.py"` (`True`) or `"user.py" in "backend/app/services/current_user.py"` (`True`).
3. **Supported Extensions & Special Files Completely Missed (`FileParser` Mismatch)**:
   - Queries naming `backend/pyproject.toml` (`q18`), `Dockerfile`, `.env.example`, `.gitignore`, `styles.scss`, `schema.sql`, or `next.config.mjs` return `file_name = None` because [`FILE_PATTERN`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/file_detector.py#L5) omits `.toml`, `.sql`, `.scss`, `.css`, `.html`, `.mjs`, `.mts`, `.rs`, `.kt`, `.swift`, `.sh`, dotfiles, and extensionless special filenames — AND [`QuestionClassifier.FILE_EXTENSIONS`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/question_classifier.py#L165-L169) lacks `.go`, `.rb`, `.php`, `.cs`, `.toml`, `.sql`, `.scss`, `.rs`, `.kt`, `.swift`, `.sh`.
4. **Silent Miss + Misleading File Prompt**:
   - If `"foo.py"` is mentioned in a query (`file_name = "foo.py"`), `RAGService.ask()` retrieves **only 12** unfiltered chunks ([`rag_service.py:70`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L70)). If `foo.py` ranks 13+ (e.g., generic question `"summarize main.py"` or large repo), `filtered_results["documents"][0]` is `[]`. Lines 79–81 skip assigning `filtered_results`, **passing 12 unrelated files into `PromptService.build_file_prompt()`** ([`rag_service.py:123`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L123)), which instructs the LLM to explain a single specific file from the wrong files.
5. **Single-Match Blindness on Multi-File Comparisons**:
   - Query: `"How do rag_service.py and hybrid_search_service.py work together?"` -> `FileDetector.detect()` returns only `"rag_service.py"`; `filter_results_by_file()` strips all `hybrid_search_service.py` chunks out of context!
6. **Extension Substring False Positive in `QuestionClassifier`**:
   - `"Does example.com work with mypy?"` -> `".c"` is in `"example.com"`, `".py"` is in `"mypy"`, classifying a general question as `intent = "file"` ([`question_classifier.py:231`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/question_classifier.py#L231)) instead of `"code"`.
7. **Intent Priority Conflict (`"parameters"` overrides `"file"`)**:
   - `"What configuration parameters are in config.py?"` hits `"parameter"` in `_detect_specific_intent()` ([`question_classifier.py:205-209`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/question_classifier.py#L205-L209)) -> returns `"parameters"`, yet `FileDetector` still detects `"config.py"` and post-filters top-20 results solely to `config.py`.

---

## 5. Proposed Improvements Ranked by Impact & Complexity

| Priority | Improvement | Impact | Complexity | Key Details |
|---|---|---|---|---|
| **1** | **Manifest-Validated Path-Aware `FileDetector`** | **High** | **Low–Med** | Align regex with all [`FileParser`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/parser/file_parser.py#L11-L90) extensions + dotfiles/special files (`Dockerfile`, `requirements.txt`, `.gitignore`, `.env.example`) and full relative paths (including Next.js `[...nextauth]`, multi-dot `docker-compose.yml` / `next.config.mjs`). Return **all** matched candidates and resolve/validate against the repository's indexed file manifest (already available cheaply via `BM25IndexService` SQLite `SELECT DISTINCT file_path FROM chunks` and/or `RepositoryProfile`!), ranking `exact path` > `path suffix match` > `exact basename`. Ignores non-existent dotted tokens (`obj.c`, `example.com`). |
| **2** | **Targeted Direct `file_path` Retrieval & Safe Multi-File Merge** | **High** | **Low** | When 1+ explicit indexed `file_path`s are resolved in `RAGService.ask()`: (a) query ChromaDB (`where={"$and": [{"repository_id": ...}, {"file_path": ...}]}`) and/or BM25 directly by exact `file_path` instead of hoping the file appears in unfiltered top-12; (b) if **multiple** files are resolved OR intent is relational/multi-file (`"how do X and Y"`, `"compare"`, `ANALYSIS_INTENTS`), include chunks for **all** resolved files plus top unfiltered hybrid context rather than discarding other files; (c) update `filter_results_by_file()` to check path-segment / basename boundaries (`norm == target` or `norm.endswith("/" + target)` or `Path(norm).name.lower() == target`). |
| **3** | **Fix `QuestionClassifier` Extension Boundaries & Routing** | **Medium** | **Low** | Replace raw `ext in q` substring scan with word-boundary regex / shared `FileDetector` result so `"example.com"` or `"mypy"` never triggers `intent="file"`. Also keep single-file `build_file_prompt` reserved for single-file questions rather than multi-file/architecture queries. |
| **4** | **Lightweight Path/Symbol Concept Support *(Defer to Phase 2C.4.3+ / Skip in 2C.4.2)*** | **Low–Med** | **Med** | Do **not** guess filenames from natural language (*"authentication"* -> `config.ts`) via regex or LLM calls. Hybrid RRF with BGE query prefix already achieves **`96.25%` Recall@5** and **`0.9464` Recall@5** on natural-language queries (`q07`–`q20`); light query expansion / `repo_profile` prompt injection handles conceptual routing cleanly in Phase 2C.4.3+. |

---

## 6. Backward-Compatibility Risks

1. **`filter_results_by_file()` Substring Expectations in Existing Tests & Callers**:
   - [`test_reranker_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_reranker_service.py#L384) passes `"target.py"` and [`test_rrf_fusion.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_rrf_fusion.py#L366) passes `"dense.py"`. Path-boundary matching (`norm == target` or `norm.endswith("/" + target)` or `Path(norm).name.lower() == target`) keeps `"target.py"` and `"dense.py"` passing cleanly **while** fixing `"a.py"` matching `"schema.py"`! (Note: if a caller explicitly passes a bare directory/fragment like `"api/v1"`, segment-aware prefix/infix check `f"/{target}/" in f"/{norm}"` or `norm.endswith(f"/{target}")` avoids breaking partial path filters too while preventing `a.py` -> `schema.py`.)
2. **`FileDetector.detect(question)` Signature Returning `str | None`**:
   - Keep `detect(question) -> str | None` backward-compatible for any callers/tests expecting `str | None`, and introduce `detect_files(question, known_paths=...) -> list[str]` (or optional `known_paths` parameter) for multi-file and manifest-verified resolution in `RAGService`.
3. **Unchanged Search Pipeline Default**:
   - Do **not** alter `HybridSearchService.search_hybrid()` behavior for `/api/v1/search` unless an explicit optional `file_paths` filter is provided, and keep `BGE_QUERY_PREFIX_ENABLED=True`, `HYBRID_FUSION_METHOD="rrf"`, and `RERANKER_ENABLED=False` untouched.
4. **Mocks in `RAGService` Unit Tests**:
   - Existing tests injecting mocked `search_service` (e.g., `test_hybrid_search_service.py` `test_rag_service_uses_hybrid_search_and_preserves_output`) may not configure SQLite BM25 files or Chroma `collection.get` for manifests. Any targeted retrieval or manifest lookup inside `RAGService` must degrade gracefully to standard `search()` when manifest lookup is unavailable on mocks.

---

## 7. Proposed Test Cases

- **Path & Extension Coverage**: Detects nested paths (`frontend/src/app/dashboard/ai-chat/page.tsx`), Next.js dynamic routes (`app/api/auth/[...nextauth]/route.ts`), multi-dot filenames (`docker-compose.yml`, `next.config.mjs`), dotfiles (`.env.example`, `.gitignore`), extensionless special files (`Dockerfile`, `requirements.txt`), and missing extensions (`.toml`, `.sql`, `.scss`, `.css`, `.html`, `.rs`, `.kt`, `.swift`, `.sh`).
- **False-Positive Rejection**: Does **not** classify `"example.com"`, `"mypy"`, `"generate_query_embedding"`, or `"obj.c"` (when absent from repository manifest) as files in `FileDetector` or `QuestionClassifier`.
- **Disambiguation (`page.tsx` Collision & Suffix Boundary)**:
  - Explicit path `"dashboard/ai-chat/page.tsx"` filters ONLY `frontend/src/app/dashboard/ai-chat/page.tsx` (excluding `app/page.tsx` and `login/page.tsx`).
  - Filtering for `"a.py"` does NOT match `"schema.py"`.
- **Direct Targeted Retrieval When Top-12 Unfiltered Misses**:
  - Question asking about a file ranked below rank 12 still retrieves that file's chunks instead of silently passing unrelated chunks into `build_file_prompt()`.
- **Multi-File & Mixed Symbol/Architecture Preservation**:
  - Question naming two files (`"How do chat.py and rag_service.py interact?"`) preserves chunks from **both** files.
  - Conceptual queries (*"Where is authentication implemented?"*, *"Which component renders the repository chat interface?"*) and symbol queries (*"Show me generate_query_embedding"*) return `[]` from `FileDetector` and preserve existing BGE+Hybrid RRF behavior.
- **Zero Regression on Existing Suites**: Existing `test_rag_service_uses_hybrid_search_and_preserves_output`, `test_reranker_service.py`, `test_rrf_fusion.py`, `test_hybrid_search_service.py`, and all 111 backend tests remain green.

---

## 8. Evaluation Plan (Existing Benchmark + File-Detection Cases)

1. **Gap in Current Evaluation**:
   - [`run_phase2c3_eval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/run_phase2c3_eval.py) currently evaluates `HybridSearchService` and `SemanticSearchService` directly and **never exercises `FileDetector`, `QuestionClassifier`, or `RAGService` filtering**; only 4/20 questions in [`phase2c3_eval_dataset.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c3_eval_dataset.json) contain filenames (`q15`–`q18`, with `q18`'s `.toml` currently undetected!).
2. **Phase 2C.4.2 Evaluation Plan**:
   - **Regression Check on Existing 20 Questions**: Re-run existing 20-question Hybrid RRF baseline (`BGE_QUERY_PREFIX_ENABLED=True`, `Recall@5=0.9625`, `MRR=0.9250`, `nDCG@10=0.8993`) routed through file-detection-aware retrieval to confirm **zero degradation** on `q01`–`q20` (and inspect whether `q18` `pyproject.toml` improves or maintains `1.0000`).
   - **Dedicated File-Detection Micro-Benchmark (10–12 deterministic cases alongside `phase2c3_eval_dataset.json`)**:
     - Nested colliding Next.js paths (`frontend/src/app/dashboard/ai-chat/page.tsx` vs `frontend/src/app/page.tsx`)
     - Undetected extensions/special files (`backend/pyproject.toml`, `infrastructure/docker/Dockerfile`, `.gitignore`)
     - Multi-file path queries (`chat.py` + `rag_service.py`)
     - Low-rank file targeted lookup (file outside unfiltered top-12)
     - Negative controls (domain names `example.com`, tools `mypy`, symbols `generate_query_embedding`, natural-language queries with no explicit filename)
   - Report detection Precision/Recall, targeted retrieval Recall@5 / MRR, and latency overhead (< 1–2 ms target).

---

## 9. Recommendation

**Recommendation: `Implement` (Priorities #1–#3 as Phase 2C.4.2).**  
Code inspection confirms concrete, reproducible bugs in `FileDetector`, `QuestionClassifier`, `filter_results_by_file()`, and `RAGService.ask()` (dropped directory prefixes causing `page.tsx`/`route.ts` collisions, missing `.toml`/`.scss`/`.sql`/`Dockerfile` support, substring false positives like `a.py` in `schema.py`, silent fallback to wrong files when top-12 misses, and discarding secondary files on multi-file queries). Because `BM25IndexService` and ChromaDB already store every indexed repository's exact `file_path` manifest, resolving and retrieving targeted files deterministically adds negligible latency, requires zero LLM calls and zero re-indexing, and preserves all BGE-prefixed Hybrid RRF gains cleanly.
