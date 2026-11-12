# Phase 2C.3 Assessment — Local Cross-Encoder Reranking

**Date**: 2026-11-12  
**Status**: Read-Only Technical Assessment (Pre-Implementation)  
**Scope**: Evaluation of local cross-encoder reranking models, host hardware & dependencies, Git-Analyzer code-retrieval fit, architecture, evaluation protocol, and implementation plan.

---

## 1. Existing Architecture Findings

Inspected documents and source modules: [`PROJECT_ARCHITECTURE.md`](file:///d:/git-project-finalyear/git-analyzer/PROJECT_ARCHITECTURE.md), [`FEATURE_STATUS.md`](file:///d:/git-project-finalyear/git-analyzer/FEATURE_STATUS.md), [`IMPROVEMENT_ROADMAP.md`](file:///d:/git-project-finalyear/git-analyzer/IMPROVEMENT_ROADMAP.md), [`PHASE_2C_1_REPORT.md`](file:///d:/git-project-finalyear/git-analyzer/PHASE_2C_1_REPORT.md), [`PHASE_2C_2_REPORT.md`](file:///d:/git-project-finalyear/git-analyzer/PHASE_2C_2_REPORT.md), [`config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py), [`local_embedding_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/embeddings/local_embedding_service.py), [`hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py), [`rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py), [`pyproject.toml`](file:///d:/git-project-finalyear/git-analyzer/backend/pyproject.toml), [`requirements.txt`](file:///d:/git-project-finalyear/git-analyzer/backend/requirements.txt), and retrieval test suites.

### Current Retrieval & RAG Data Flow

1. **Dual First-Stage Retrieval** (`HybridSearchService.search_hybrid()` in [`hybrid_search_service.py#L438-L535`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L438-L535)):
   - Dense vector search via ChromaDB (`BAAI/bge-small-en-v1.5`, 384-dim normalized vectors, squared L2 metric), retrieving `DENSE_TOP_K = 20`.
   - Code-aware persistent SQLite Okapi BM25 search (`BM25IndexService`) over `file_path`, `symbol_name`, and `content`, retrieving `BM25_TOP_K = 20`.
   - Repository isolation is enforced via `repository_id` (`owner/repo`) when provided or inferred safely.
2. **Candidate Fusion & Cutoff** ([`fuse_rrf_candidates()`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L229-L361)):
   - Combines and deduplicates candidates using 1-based Reciprocal Rank Fusion (`RRF_K = 60`, `HYBRID_FUSION_METHOD = "rrf"`), preserving `fuse_weighted_candidates()` for `"weighted"` baseline comparison.
   - Cuts off output at `top_k` (`HYBRID_TOP_K = 12` default, `n_results = 20` when `RAGService.ask()` detects `ANALYSIS_INTENTS`).
3. **Downstream Consumption** (`RAGService.ask()` in [`rag_service.py#L66-L180`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L66-L180) and `POST /api/v1/search` in [`search.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/api/v1/search.py)):
   - Calls `self.search_service.search(repository_name, query, n_results=...)` expecting `{ids, documents, metadatas, distances, scores}`.
   - If `FileDetector` detects a filename, applies post-retrieval filtering via `filter_results_by_file()`.
   - Formats remaining chunks into `Context i` blocks (`File`, `Language`, raw `doc`), generates an answer via Ollama (`llama3.2`, `num_ctx=8192`), and emits unique `{file_path, language}` sources.

### Insertion Point & Coupling Constraints

- **Exact insertion point**: Immediately **after** RRF/weighted fusion (`fuse_rrf_candidates` / `fuse_weighted_candidates`) produces a deduplicated ranked candidate list (e.g., top 20–25 fused candidates) and **before** final truncation to `top_k` returned by `HybridSearchService.search_hybrid()` / `search()`.
- **Model lifecycle pattern**: [`local_embedding_service.py#L15-L78`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/embeddings/local_embedding_service.py#L15-L78) uses a module-level lazy cache (`_MODEL_CACHE`, `_MODEL_LOCK`) so importing `app.main` and instantiating module-level routers (`search.py`, `chat.py`, `repositories.py`) never loads transformer weights eagerly or triggers offline test hangs. Cross-encoder loading **must** follow the exact same lazy/cached pattern.
- **No-regression constraints**: `RAGService` requests up to `n_results=20` for `ANALYSIS_INTENTS`, and [`SearchResult`](file:///d:/git-project-finalyear/git-analyzer/backend/app/schemas/search.py) expects `distance` where smaller means better. If reranking is inserted inside `HybridSearchService.search_hybrid()`, `top_k` truncation happens *after* reranking (so candidate pool size must be $\ge \max(\text{rerank\_candidates}, \text{effective\_top\_k})$), and returned `distance` must remain monotonic with reranked order.

---

## 2. Hardware and Dependency Findings

Measured via read-only Python inspection (`backend/.venv`) with **no packages installed and no model weights downloaded**:

| Component | Observed Value | Assessment Impact |
|---|---|---|
| **Python Version** | `3.12.3` (`AMD64`) | Compatible with `sentence-transformers 5.x` and `transformers 5.x`. |
| **PyTorch Version** | `2.13.0+cpu` (`cuda_built: None`, `cuda_avail: False`) | **CPU-only PyTorch wheel installed.** No GPU/CUDA acceleration is currently available in `.venv`. |
| **GPU / VRAM** | None (`vram_gb: 0`) | All cross-encoder inference executes strictly on CPU unless CUDA PyTorch + GPU hardware are later provisioned. |
| **Sentence Transformers** | `5.6.1` (`CrossEncoder` importable) | **Existing dependency is sufficient.** Supports `CrossEncoder(..., device, max_length, local_files_only, backend)` and `predict(..., batch_size, show_progress_bar)`. |
| **Transformers** | `5.14.1` | Supports `BertForSequenceClassification` and `XLMRobertaForSequenceClassification` natively. |
| **CPU** | `Intel64 Family 6 Model 154 Stepping 3` (`16` logical cores) | Fast multi-core CPU (`~12th Gen Intel Core`), capable of practical inference for small MiniLM models (`<= 33M` params), constrained on `278M–568M` parameter encoders. |
| **System RAM** | `15.68 GB` total / **`1.78 GB` available** (at inspection time) | **Critical bottleneck.** With OS, IDE, ChromaDB, `bge-small-en-v1.5`, and Ollama `llama3.2` sharing 15.68 GB RAM, loading a 1.1–2.3 GB reranker model risks severe memory swapping / OOM pressure. |

---

## 3. Candidate Model Evaluation

All four candidates load natively via `sentence_transformers.CrossEncoder` with existing dependencies (`sentence-transformers==5.6.1`, `transformers==5.14.1`, `torch==2.13.0+cpu`).

*Note on latency*: Because zero model weights were downloaded under this task's read-only rules, CPU inference latencies below are **engineering estimates** for typical 300–500 token code chunks on a 16-core `torch+cpu` host and must be measured empirically during benchmark validation.

| Metric / Attribute | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-12-v2` | `BAAI/bge-reranker-base` | `BAAI/bge-reranker-v2-m3` |
|---|---|---|---|---|
| **Backbone** | 6-layer MiniLM (`BertForSequenceClassification`, WordPiece) | 12-layer MiniLM (`BertForSequenceClassification`, WordPiece) | 12-layer XLM-RoBERTa-Base (`SentencePiece`) | 24-layer XLM-RoBERTa-Large (`M3`, `SentencePiece`) |
| **Parameters** | ~22.7M | ~33.4M | ~278M | ~568M |
| **Disk Size (FP32)** | ~90 MB | ~133 MB | ~1.11 GB | ~2.27 GB |
| **Runtime RAM (CPU FP32)** | ~180–280 MB (safe under `1.78 GB` free) | ~250–380 MB (safe under `1.78 GB` free) | ~1.3–1.8 GB (tight / risky with Ollama active) | ~2.5–3.5+ GB (**exceeds `1.78 GB` available RAM**) |
| **VRAM (if CUDA FP16)** | ~0.2 GB | ~0.3 GB | ~0.8–1.2 GB | ~1.5–2.2 GB |
| **License** | Apache-2.0 | Apache-2.0 | MIT | Apache-2.0 |
| **Max Context Length** | 512 tokens | 512 tokens | 512 tokens | 8,192 tokens (often capped to 1024 for speed) |
| **Truncation Behavior** | Head-truncates / trims pair tokens >512 | Head-truncates / trims pair tokens >512 | Trims pair tokens >512 | Preserves up to 8,192 tokens without early code truncation |
| **CPU Latency: 5 pairs** *(est.)* | ~35–80 ms | ~60–140 ms | ~300–700 ms | ~900–2,200+ ms |
| **CPU Latency: 10 pairs** *(est.)* | ~70–160 ms | ~120–280 ms | ~600–1,400 ms | ~1,800–4,500+ ms |
| **CPU Latency: 12 pairs** *(est.)* | ~85–190 ms | ~145–330 ms | ~750–1,700 ms | ~2,200–5,500+ ms |
| **CPU Latency: 20 pairs** *(est.)* | ~140–320 ms | ~240–550 ms | ~1,200–2,800 ms | ~3,500–9,000+ ms |
| **GPU Acceleration** | Optional (`float16`, <30 ms for 20 pairs) | Optional (`float16`, <50 ms for 20 pairs) | Optional (`float16`, ~40–90 ms for 20 pairs) | Strongly recommended (`float16`, ~80–200 ms for 20 pairs) |
| **`CrossEncoder` Compatibility** | Native (no `trust_remote_code`) | Native (no `trust_remote_code`) | Native (no `trust_remote_code`) | Native in modern `transformers`, though config checks advised |
| **Training Domain & Code Fit** | MS MARCO web QA (English); weak on raw syntax/sub-tokens, decent at intent phrasing matching docstrings/names | MS MARCO web QA; slightly stronger phrasing discrimination than L-6 | BGE general English/Chinese semantic pair relevance; handles technical docs/code better than MS MARCO MiniLM via SentencePiece | Strongest general/technical/long-context reranker (BEIR/M3), handles non-English repos & long chunks well |

### Detailed Model Assessment for Source Code

1. **`cross-encoder/ms-marco-MiniLM-L-6-v2` & `L-12-v2`**:
   - **Pros**: Ultra-small footprint (~90–133 MB), viable on CPU even alongside local Ollama `llama3.2`, fast enough for interactive chat (`~140–550 ms` for 20 chunks), permissive Apache-2.0 license.
   - **Cons (Critical for Code)**: Trained on Bing MS MARCO search queries rather than code search (`CodeSearchNet` / `CoIR`). BERT WordPiece fragments `snake_case`, `camelCase`, and path tokens unnaturally and assigns unpredictable scores when chunks contain dense boilerplate, imports, or few English words. May **demote** an exact match retrieved by BM25 if it contains sparse natural-language prose!
2. **`BAAI/bge-reranker-base`**:
   - **Pros**: SentencePiece vocabulary (matching BGE's bilingual/technical pretraining rather than raw MS MARCO bias) produces cleaner alignment with `BAAI/bge-small-en-v1.5` and better separation between boilerplate and implementation chunks.
   - **Cons**: At ~278M params (~1.1 GB weights), CPU latency on 20 pairs (~1.2–2.8 s estimated) plus ~1.3–1.8 GB RAM alongside Ollama exceeds safe memory headroom on this 16 GB machine.
3. **`BAAI/bge-reranker-v2-m3`**:
   - **Pros**: Only candidate supporting >512 tokens natively (8,192 tokens) and strongest cross-domain semantic understanding across polyglot codebases, comments, and long AST class/module chunks.
   - **Cons**: Completely unsuitable for this CPU-only, 1.78 GB-free-RAM dev environment (~2.27 GB weights, multi-second CPU latency per query). Practical only on GPU or ONNX/quantized server deployments with >24–32 GB RAM.

---

## 4. Git-Analyzer-Specific Retrieval Requirements & Chunk Scoring Strategy

### Query Category Behavior

| Query Category | BM25 + RRF Baseline Strength | Cross-Encoder Risk / Value | Formatting Requirement for Scoring |
|---|---|---|---|
| **Function / class definitions** | Very strong via `symbol_name` + AST chunks | Can confirm whether chunk is the *definition* vs a *call site* | Include `File`, `Type` (`function`/`class`), and `Symbol` header |
| **Exact symbol names** (e.g. `IndexingBatchError`) | Extremely strong (BM25 rank 1) | **High risk** of web-trained MS-MARCO MiniLM over-scoring prose comments containing generic words and down-ranking exact identifiers | Preserve exact identifier token & consider RRF+rerank score blending or strict evaluation gate |
| **API endpoint implementations** | Moderate (HTTP verb + route path split in code) | **High value** (distinguishes FastAPI `@router.post` handler from Pydantic schema or test fixture) | Must include `File` path (`api/v1/repositories.py`) so router context is visible |
| **Auth / authorization logic** | Moderate (`NextAuth`, headers dispersed) | **High value** connecting conceptual security questions to middleware/session files | Preserve file path (`frontend/src/auth/config.ts`) + symbol |
| **Database models & queries** | Strong on table/column names | **High value** separating SQLAlchemy models from migration/test code | Preserve `File` path (`models/` vs `tests/`) + line range |
| **Frontend components** | Moderate (JSX tags/props verbose) | Moderate; TSX chunks often exceed 512 tokens or carry JSX boilerplate | Preserve file path (`components/dashboard/...`) + component name |
| **Config & deployment files** | Strong (`Dockerfile`, `config.py`, `docker-compose.yml`) | **High risk** with raw text only (`PORT=8000` has no context without filename!) | **Must prepend filename/path** (e.g., `File: .env.example`) |
| **Multi-file implementation** | Good recall via `top_k=12–20` | Risk of diversity collapse if top-k packs chunks from 1 verbose file; benefits from inspecting top 20–25 diverse candidates | Keep sufficient `top_k` (`8–12`) without collapsing distinct files |

### Scoring Representation Strategy

Raw `chunk["content"]` alone omits file location, language, chunk type (`function`, `class`, `config`), and extracted `symbol_name`. For example, a `Chunk` containing only `return results[:top_k]` gives a cross-encoder no clue whether it lives in `hybrid_search_service.py` or a unit test!

**Recommended scoring-only document representation** (built solely in memory when constructing `[query, document_text]` pairs for `CrossEncoder.predict()`, never overwriting `HybridSearchResult.document` or Chroma storage):

```text
File: {file_path} | Language: {language} | Type: {chunk_type} | Symbol: {symbol_name} | Lines: {start_line}-{end_line}
{content}
```

*(Omit empty `Symbol` / zeroed `Lines` cleanly when absent.)*  
Under Phase 2B.2 (`CHUNK_MAX_CHARS = 1200`), a typical code chunk (~250–380 tokens) plus this 1-line header (~25–40 tokens) remains under a 512-token cap while exposing file path, symbol identity, and code body jointly to cross-attention.

---

## 5. Proposed Architecture

Recommended Phase 2C.3 retrieval pipeline inside `HybridSearchService` (no changes to BM25 tokenization, RRF math, prompts, schemas, or frontend):

```text
User Question
   │
   ├──► BM25 Retrieval (top_k = BM25_TOP_K = 20)
   ├──► Dense Vector Retrieval (top_k = DENSE_TOP_K = 20)
   │
   ▼
RRF Fusion (RRF_K = 60, dedup + metadata merge)
   │
   ▼
Candidate Selection (top N = max(RERANK_CANDIDATES, top_k), default 20)
   │
   ├──[RERANKER_ENABLED=False OR Load/Predict Error]──► Return top_k RRF results safely
   │
   └──[RERANKER_ENABLED=True]──► Build [query, header + content] pairs
                                       │
                                       ▼
                           LocalRerankerService (Lazy-loaded & cached CrossEncoder)
                           (batch_size=16, max_length=512, device="auto" -> "cpu")
                                       │
                                       ▼
                           Sort deterministically by rerank score (+ RRF tie-break)
                                       │
                                       ▼
                           Final top_k Context (default HYBRID_TOP_K = 12 or RAG top_k)
                                       │
                                       ▼
                           Existing RAGService -> PromptService -> Ollama (llama3.2)
```

### Recommended Configuration & Operational Safeguards

| Setting | Default | Rationale |
|---|---|---|
| `RERANKER_ENABLED` | `False` (or opt-in until benchmark-proven; see Section 7) | Zero startup/RAM impact by default; instant toggle without code edits. |
| `RERANKER_MODEL` | `"cross-encoder/ms-marco-MiniLM-L-6-v2"` | Fits CPU-only `torch+cpu` + low-free-RAM environment safely. |
| `RERANKER_CANDIDATE_COUNT` | `20` (`>= 1`) | Matches `BM25_TOP_K`/`DENSE_TOP_K` breadth (~200 ms CPU budget for L-6) without multiplying latency on top-50/100. Note: when `RAGService` asks for `n_results=20` on `ANALYSIS_INTENTS`, candidate pool evaluates at least `max(RERANKER_CANDIDATE_COUNT, top_k)`. |
| `RERANKER_TOP_K` | `None` (respects `top_k` / `HYBRID_TOP_K = 12`) | Avoids shrinking `ANALYSIS_INTENTS` (`20`) unexpectedly unless explicitly configured. |
| `RERANKER_BATCH_SIZE` | `16` (`>= 1`) | Balances CPU cache efficiency and peak activation RAM under `1.78 GB` free RAM. |
| `RERANKER_MAX_LENGTH` | `512` (`64–8192`, clamped to model limit) | Matches BERT/MiniLM 512 limit while fitting `CHUNK_MAX_CHARS = 1200` + header. |
| `RERANKER_DEVICE` | `"auto"` (`"auto"` / `"cpu"` / `"cuda"`) | Resolves `"cuda"` if `torch.cuda.is_available()`, else `"cpu"`. |

**Lazy Loading, Caching & Safe Fallback**:
- Mirror `LocalEmbeddingService`: store `CrossEncoder` instances in a thread-safe module-level `_RERANKER_CACHE` guarded by `_RERANKER_LOCK`, keyed by `(model_name, device, max_length)`. Never load during `app.main` import or `HybridSearchService.__init__()`.
- Load weights only on first `rerank()` call when `RERANKER_ENABLED=True` and candidates exist (`len(candidates) > 1`).
- **Exception fallback**: Wrap model loading and `predict()` cleanly inside `try ... except Exception`: log a structured warning and **return the original RRF ordering untouched** so chat/search never fails on offline environments, missing HuggingFace cache, or memory errors.
- Expose reranked relevance cleanly on `HybridSearchResult` (e.g. `rerank_score: float | None = None`) and map `distance` consistently using sigmoid-normalized rerank probability ($1.0 - \sigma(\text{logit})$) so `distance` remains in `[0.0, 1.0]` (smaller = better) for `SearchResponse`.

---

## 6. Quality Evaluation Plan

Quality gains on code retrieval **must be measured experimentally** before relying on any reranker in production—specifically verifying that a web-trained cross-encoder does not hurt exact identifier/config lookups relative to Phase 2C.2 RRF.

### Reproducible Git-Analyzer Evaluation Dataset (20 Labeled Questions)

Indexed target: `git-analyzer` repository itself (`backend/` + `frontend/` + `infrastructure/`), recording expected `(file_path, symbol_name / section)` ground-truth chunk relevance (`grade 2 = primary implementation`, `grade 1 = supporting/caller`).

1. **Exact Symbol Lookups (4 queries)**:
   - `"Where is IndexingBatchError raised and what fields does it store?"` -> `backend/app/services/indexing/repository_indexing_service.py` (`IndexingBatchError`, `persist_chunks_in_batches`)
   - `"How does tokenize_code split camelCase and snake_case identifiers?"` -> `backend/app/services/search/bm25_service.py` (`tokenize_code`, `_split_identifier_parts`)
   - `"Show fuse_rrf_candidates implementation"` -> `backend/app/services/search/hybrid_search_service.py` (`fuse_rrf_candidates`)
   - `"How is LocalEmbeddingService cached across instances?"` -> `backend/app/services/embeddings/local_embedding_service.py` (`_MODEL_CACHE`, `LocalEmbeddingService._get_model`)
2. **Conceptual Architecture Questions (4 queries)**:
   - `"How does lazy loading prevent test startup hangs?"` -> `local_embedding_service.py`, `main.py`
   - `"How does the system protect against partial indexing failures?"` -> `repository_indexing_service.py` (`persist_chunks_in_batches`, BM25 build ordering)
   - `"How are repository profiles generated and stored cleanly per owner?"` -> `repo_profile_service.py` (`_safe_slug_for_repo`, `generate_and_save_profile`)
   - `"Why are ignored directories pruned before reading files?"` -> `backend/app/services/parser/file_parser.py`
3. **API & Database Questions (4 queries)**:
   - `"Which endpoint clones and indexes a public GitHub repository?"` -> `backend/app/api/v1/repositories.py` (`analyze_public_repository`)
   - `"What happens when a repository is disconnected via DELETE /current?"` -> `backend/app/api/v1/repositories.py` (`delete_current_repository`), `chroma_service.py`, `bm25_service.py`
   - `"How is User and ConnectedRepository modeled in PostgreSQL?"` -> `backend/app/models/user.py`, `backend/app/models/connected_repository.py`
   - `"How does /api/v1/chat build prompts and call Ollama?"` -> `backend/app/api/v1/chat.py`, `backend/app/services/rag/rag_service.py`, `backend/app/services/llm/llm_service.py`
4. **Filename & Configuration Questions (4 queries)**:
   - `"What services and ports are defined in docker-compose.yml?"` -> `infrastructure/docker-compose.yml`
   - `"What are the default Ollama num_ctx, temperature, and top_p settings?"` -> `backend/app/core/config.py` (`Settings`)
   - `"Where are Ruff lint rules and pytest test paths configured?"` -> `backend/pyproject.toml`
   - `"What dependencies are required for NextAuth and frontend auth?"` -> `frontend/package.json`, `frontend/src/auth/config.ts`
5. **Multi-File Implementation Questions (4 queries)**:
   - `"Trace how a chat question flows from AiChatSection to Ollama and back."` -> `ai-chat-section.tsx`, `frontend/src/lib/api/chat.ts`, `backend/app/api/v1/chat.py`, `rag_service.py`
   - `"How does repository isolation prevent alice/app and bob/app collisions across Chroma, BM25, and profiles?"` -> `chunk_service.py`, `hybrid_search_service.py`, `bm25_service.py`, `repo_profile_service.py`
   - `"How are Python and TypeScript files chunked differently?"` -> `backend/app/services/chunking/language_chunkers.py`, `chunk_service.py`
   - `"How are secrets and binary files excluded before chunking?"` -> `backend/app/services/parser/file_parser.py`, `repo_profile_service.py`

### Comparison Protocol & Metrics

Evaluate strictly A/B on identical indexed chunks and candidate pools (`BM25_TOP_K=20`, `DENSE_TOP_K=20`, `RRF_K=60`):
1. **Baseline**: Phase 2C.2 RRF without reranking (`HYBRID_FUSION_METHOD="rrf"`).
2. **Treatment**: RRF (`top_N=20`) -> Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2` vs `L-12-v2`, optionally `bge-reranker-base` if memory permits).

Measure across overall suite **and** per-category breakdown (especially *Exact Symbol* vs *Conceptual*):
- **Recall@5 & Recall@12**: Fraction of labeled ground-truth chunks/files retrieved in top 5 / 12.
- **Precision@5**: Relevant fraction among top 5 context chunks sent to `llama3.2`.
- **MRR (Mean Reciprocal Rank)**: First relevant hit position across single-target symbol/config lookups.
- **nDCG@10**: Graded ranking quality rewarding primary definitions (`grade=2`) above secondary call sites (`grade=1`).
- **Latency & Peak RSS RAM**: P50/P95 reranking milliseconds per query and process memory delta (`delta RSS MB`).

**Acceptance Gate**: Enable `RERANKER_ENABLED=True` by default **only if** P95 latency stays within budget (`< 350 ms` on CPU), RAM fits safely inside host memory, and overall MRR / nDCG@10 improve **without** degrading *Exact Symbol* or *Filename/Config* MRR.

---

## 7. Final Recommendation

| Category | Recommended Model | License | Reasoning |
|---|---|---|---|
| **Best Lightweight Model** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache-2.0 | ~22.7M params (~90 MB), minimal RAM overhead (~180–280 MB), lowest CPU latency. |
| **Best Quality-Oriented Model** | `BAAI/bge-reranker-v2-m3` *(GPU / >=32 GB host)*; `BAAI/bge-reranker-base` *(512-tok GPU)* | Apache-2.0 / MIT | Stronger SentencePiece technical/multilingual alignment and 8,192 context (`v2-m3`), not bound to MS MARCO web phrasing. |
| **Best Model for CPU-Only Environments** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache-2.0 | Only candidate fast enough for interactive 20-pair CPU reranking without crowding out local Ollama `llama3.2` in 16 GB RAM. |
| **Best Overall Default for Git-Analyzer** | **`cross-encoder/ms-marco-MiniLM-L-6-v2`** *(behind `RERANKER_ENABLED=False` default toggle until A/B validated)* | Apache-2.0 | Matches `torch 2.13.0+cpu` + `15.68 GB` RAM (`1.78 GB` free) constraint cleanly; zero new dependencies; drop-in swappable via `RERANKER_MODEL` when GPU hardware or ONNX runtime is added. |

### Key Trade-Offs

- Choosing **`ms-marco-MiniLM-L-6-v2`** trades peak semantic depth (compared to `bge-reranker-base` / `v2-m3`) for **CPU responsiveness (~140–320 ms for 20 chunks)** and **RAM safety** alongside local Ollama.
- Gating default activation with `RERANKER_ENABLED=False` prevents blind degradation of Phase 2C.2's already strong exact-identifier BM25+RRF baseline until our reproducible 20-question code evaluation proves net improvement.

---

## 8. Risks and Limitations

1. **Domain Mismatch (Web QA vs Source Code)**: MS MARCO MiniLM models were trained on natural-language search passages, not source code; exact symbol/config queries could be down-ranked relative to verbose comments unless scored with file/symbol headers and verified on code benchmarks.
2. **Tight Host Memory (`1.78 GB` Available RAM Observed)**: Loading larger cross-encoders (`bge-reranker-base` / `v2-m3`) while Ollama holds `llama3.2` (~2–3 GB) in RAM risks paging or process failure on 16 GB hosts.
3. **512-Token Truncation**: Code chunks near `CHUNK_MAX_CHARS = 1200` with long imports/headers may clip trailing statements at 512 BERT tokens.
4. **First-Request Download & Cold-Start Latency**: Downloading weights on first `RERANKER_ENABLED=True` request can block in offline or slow-network environments without `local_files_only` error fallback and timeout handling.
5. **Latency Addition to Sync `/api/v1/chat`**: Reranking adds sequential CPU work before `llama3.2` generation begins (`~150–350 ms` for MiniLM-L-6; unacceptable `1.5–9 s` for `bge-reranker` on CPU).

---

## 9. Proposed Implementation Plan (Pending Explicit Approval)

If approved for implementation:

1. **Configuration (`backend/app/core/config.py`)**: Add validated `RERANKER_ENABLED`, `RERANKER_MODEL`, `RERANKER_CANDIDATE_COUNT`, `RERANKER_TOP_K`, `RERANKER_BATCH_SIZE`, `RERANKER_MAX_LENGTH`, and `RERANKER_DEVICE` settings.
2. **Lazy Cached Reranker Service (`backend/app/services/search/reranker_service.py`)**: Implement thread-safe `_RERANKER_CACHE` mirroring `LocalEmbeddingService`, formatting `[file_path, language, chunk_type, symbol_name, lines] + content` pairs for scoring while returning unmutated content, and falling back safely on any load/predict failure.
3. **Hybrid Pipeline Integration (`backend/app/services/search/hybrid_search_service.py`)**: Insert optional cross-encoder reranking between RRF/weighted candidate fusion (`max(candidate_count, top_k)`) and final `top_k` slicing, exposing optional `rerank_score` on `HybridSearchResult` while preserving Chroma-compatible output, `RAGService`, and `/api/v1/search`.
4. **Unit & Integration Tests**: Mock `CrossEncoder` cleanly (zero downloads in CI/pytest) to verify lazy loading, cache reuse, score ordering, deterministic tie-breaking, candidate count >= requested `top_k`, fail-safe RRF fallback, and config validation.
5. **Reproducible Benchmark Script**: Run the 20-question Git-Analyzer benchmark (`RRF` vs `RRF + MiniLM-L-6-v2` / `L-12-v2`) measuring Recall@5/12, Precision@5, MRR, nDCG@10, and CPU latency before changing `RERANKER_ENABLED` default.
