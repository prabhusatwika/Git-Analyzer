# Phase 2C.4.3 Stage 1 A/B Evaluation Report

**Date**: 2026-11-12  
**Status**: Evaluation Complete (Read-Only on Production Code, Storage, and Frontend)  
**Feature Under Test**: Conservative NL Query Cleanup & Scoped BM25 Query Expansion (`BM25_QUERY_EXPANSION_ENABLED`)  
**Recommendation**: **Keep `BM25_QUERY_EXPANSION_ENABLED = False` by default for now**; expand evaluation to an external repository snapshot and evaluate alongside Stage 2 (per-file diversity).

---

## 1. Runtime Feature-Flag Wiring Verification

Full end-to-end inspection of the application runtime confirms the flag is wired cleanly with **zero wiring bugs**:

1. **Configuration ([`config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py#L72))**: `Settings.BM25_QUERY_EXPANSION_ENABLED: bool = False`.
2. **API Entrypoints**:
   - [`chat.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/api/v1/chat.py#L11) instantiates `rag_service = RAGService()`, whose [`__init__`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L145) instantiates `HybridSearchService()` with default arguments.
   - [`search.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/api/v1/search.py#L17) instantiates `service = HybridSearchService()` with default arguments.
3. **Propagation Through `HybridSearchService` ([`hybrid_search_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L435-L483))**:
   - When constructed normally (`bm25_query_expansion_enabled=None`), `self.bm25_query_expansion_enabled` stays `None` and `search_hybrid()` ([`L641-L667`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/hybrid_search_service.py#L641-L667)) calls `self.bm25_service.search(...)` without forcing an override. It does **not** silently pin the feature to `False`.
4. **Activation in `BM25IndexService` ([`bm25_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/bm25_service.py#L443-L470))**:
   - `BM25IndexService.search()` resolves `effective_expansion = settings.BM25_QUERY_EXPANSION_ENABLED if query_expansion_enabled is None else bool(query_expansion_enabled)`.
   - When `False`, it executes exact baseline `tokenize_code(query)` + `Counter` weights.
   - When `True`, it invokes `prepare_bm25_query(query, enabled=True)` without modifying the SQLite index or document tokens.
5. **Unmodified Pipelines (Verified Dynamically Across All 28 × 2 Runs)**:
   - **Dense BGE (`BAAI/bge-small-en-v1.5`)**: `all_dense_queries_unmodified = true` in both Run A and Run B; `generate_query_embedding()` receives the exact raw user query (with only BGE prefix applied internally).
   - **RRF Fusion, Reranker, and LLM Prompt**: `RRF_K=60` contract and inputs remain unchanged (`RERANKER_ENABLED=False`), and `all_llm_prompts_unmodified = true` confirms `LLMService.generate_answer()` receives the raw user question in every prompt.

---

## 2. Reproducible A/B Evaluation Setup

- **Dataset**: [`phase2c4_3_stage1_eval_dataset.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c4_3_stage1_eval_dataset.json) (`28` queries: `18` natural-language queries spanning `7` domains + `5` exact-symbol controls + `5` targeted-file controls).
- **Runner**: [`run_phase2c4_3_stage1_eval.py`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/run_phase2c4_3_stage1_eval.py)
- **Results Artifact**: [`phase2c4_3_stage1_eval_results.json`](file:///d:/git-project-finalyear/git-analyzer/backend/evaluation/phase2c4_3_stage1_eval_results.json)
- **Indexed Snapshot (Built Once, Shared Identically Across A, B, and Repeat-B)**:
  - Clean snapshot of `git-analyzer`: `154` discovered files, `1,228` chunks (`5` Chroma batches, `1,228` BM25 documents in temporary ephemeral storage; `backend/storage/**` untouched).
  - Embeddings: local offline `BAAI/bge-small-en-v1.5` (`HF_HUB_OFFLINE=1`), `BGE_QUERY_PREFIX_ENABLED=True`, `HYBRID_FUSION_METHOD="rrf"`, `RRF_K=60`, `BM25_TOP_K=20`, `DENSE_TOP_K=20`, `HYBRID_TOP_K=12`, `RERANKER_ENABLED=False`.
  - **Reproducibility Check (`B_stage1_expansion_enabled` vs `B_repeat_reproducibility_check`)**: **`True`** — 100% identical Top-12 rankings across all 28 queries.

---

## 3. Aggregate & Group A/B Results

### 3.1 Natural-Language Queries (`18` Queries / `7` Domains)

| Metric | Config A (`False`) | Config B (`True`) | Delta (`B - A`) |
|---|---:|---:|---:|
| **Recall@5** | `0.6296` | `0.6389` | **`+0.0093`** |
| **Recall@12** | `0.7593` | `0.7593` | `0.0000` |
| **MRR** | `0.6852` | `0.7546` | **`+0.0694`** |
| **nDCG@10** | `0.6339` | `0.6777` | **`+0.0438`** |
| **Precision@5 (Unique Files)** | `0.3111` | `0.3222` | **`+0.0111`** |
| **Precision@5 (Chunk-Level)** | `0.3111` | `0.3222` | **`+0.0111`** |
| **Latency P50** | `50.66 ms` | `64.30 ms` | `+13.64 ms` |
| **Latency P95** | `71.42 ms` | `142.57 ms` | `+71.15 ms` |

### 3.2 Natural-Language Breakdown by Domain

| Domain (`N`) | A R@5 | B R@5 | A MRR | B MRR | A nDCG@10 | B nDCG@10 | A P@5 | B P@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Authentication (`3`) | `0.6111` | `0.6667` (`+0.0556`) | `0.7778` | `0.7778` | `0.5533` | `0.5566` (`+0.0033`) | `0.4667` | `0.5333` (`+0.0666`) |
| Database (`3`) | `0.6111` | `0.6111` | `0.6111` | `0.7778` (`+0.1667`) | `0.6496` | `0.7633` (`+0.1137`) | `0.2667` | `0.2667` |
| UI Components (`3`) | `0.8333` | `0.8333` | `0.7500` | `0.8333` (`+0.0833`) | `0.6998` | `0.7550` (`+0.0552`) | `0.4000` | `0.4000` |
| API Endpoints (`3`) | `0.7222` | `0.7222` | `0.5833` | `0.7500` (`+0.1667`) | `0.5858` | `0.6766` (`+0.0908`) | `0.3333` | `0.3333` |
| Environment / Config (`2`) | `0.5000` | `0.5000` | `0.5834` | `0.5834` | `0.6781` | `0.6781` | `0.2000` | `0.2000` |
| Indexing / Parsing (`2`) | `0.3333` | `0.3333` | `0.5000` | `0.5000` | `0.4309` | `0.4309` | `0.2000` | `0.2000` |
| Error Handling (`2`) | `0.6666` | `0.6666` | `1.0000` | `1.0000` | `0.8631` | `0.8631` | `0.2000` | `0.2000` |

### 3.3 Regression Controls (`10` Queries: `5` Exact Symbol + `5` Targeted File)

| Subgroup (`N`) | Config A (All Quality Metrics) | Config B (All Quality Metrics) | Delta (`B - A`) | P50 / P95 Latency (A -> B) |
|---|---|---|---|---|
| **Exact Symbol (`5`)** | R@5 `1.0000`, R@12 `1.0000`, MRR `0.9000`, nDCG@10 `0.9262`, P@5 `0.2000` | R@5 `1.0000`, R@12 `1.0000`, MRR `0.9000`, nDCG@10 `0.9262`, P@5 `0.2000` | **`0.0000`** across all metrics | `48.23 -> 44.48 ms` / `51.39 -> 61.49 ms` |
| **Targeted File (`5`)** | R@5 `1.0000`, R@12 `1.0000`, MRR `1.0000`, nDCG@10 `1.0000`, P@5 `0.2400` | R@5 `1.0000`, R@12 `1.0000`, MRR `1.0000`, nDCG@10 `1.0000`, P@5 `0.2400` | **`0.0000`** across all metrics | `23.59 -> 17.01 ms` / `28.05 -> 22.29 ms` |
| **All Controls Combined (`10`)** | R@5 `1.0000`, R@12 `1.0000`, MRR `0.9500`, nDCG@10 `0.9631`, P@5 `0.2200` | R@5 `1.0000`, R@12 `1.0000`, MRR `0.9500`, nDCG@10 `0.9631`, P@5 `0.2200` | **`0.0000`** across all metrics | `35.47 -> 32.05 ms` / `50.49 -> 59.46 ms` |

Every single regression control triggered its exact-symbol or explicit-file guard (`plan_bypassed=True`), leaving both end-to-end `RAGService` outputs and raw `HybridSearchService` Top-12 rankings **100% identical** between Config A and Config B.

### 3.4 Overall (`28` Queries Combined)

| Metric | Config A (`False`) | Config B (`True`) | Delta (`B - A`) |
|---|---:|---:|---:|
| **Recall@5** | `0.7619` | `0.7679` | `+0.0060` |
| **Recall@12** | `0.8452` | `0.8452` | `0.0000` |
| **MRR** | `0.7798` | `0.8244` | `+0.0446` |
| **nDCG@10** | `0.7514` | `0.7796` | `+0.0282` |
| **Precision@5** | `0.2786` | `0.2857` | `+0.0071` |
| **Latency P50 / P95** | `48.31 ms` / `70.87 ms` | `55.23 ms` / `123.19 ms` | `+6.92 ms` / `+52.32 ms` |
| **Peak RSS** | `1299.79 MB` | `1299.79 MB` | `0.00 MB` |

---

## 4. Per-Query Outcomes & Deep Investigation

**Outcome Counts (`28` queries)**: `5` Improved (`nl01`, `nl04`, `nl06`, `nl07`, `nl12`), `1` Regressed (`nl03`), `5` Reranked Ties (`nl05`, `nl08`, `nl10`, `nl13`, `nl17`), `17` Unchanged (`7` NL + all `10` controls).

### 4.1 Per-Query Comparison Table (Natural Language `nl01`–`nl18`)

| ID | Domain | A Relevant Ranks | B Relevant Ranks | Δ R@5 | Δ MRR | Δ nDCG@10 | Δ BM25 R@5 | Outcome & Key Signal |
|---|---|---|---|---:|---:|---:|---:|---|
| `nl01` | auth | `auth.py`:1, `session.ts`:2, `actions.ts`:4, `config.ts`:7, `callbacks.ts`:8 | `auth.py`:1, `config.ts`:2, `callbacks.ts`:3, `session.ts`:4, `actions.ts`:7 | **`+0.1667`** | `0.0000` | **`+0.1470`** | `+0.3334` | **Improved**: Removed `implemented` (`repository_service.py` dropped); `auth/oauth/nextauth` promoted `config.ts` (7->2) & `callbacks.ts` (8->3). |
| `nl02` | auth | `config.ts`:3, `session.ts`:5 (`middleware.ts`:null) | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Unchanged (`plan_expanded_aliases=[]`). |
| `nl03` | auth | `callbacks.ts`:1, `config.ts`:2 (`client.ts`:null) | `config.ts`:1, `callbacks.ts`:2 (`client.ts`:null) | `0.0000` | `0.0000` | **`-0.1369`** | `0.0000` | **Regressed**: Expanding `authentication` into 6 NextAuth/OAuth aliases over-boosted `config.ts` (grade 1) above `callbacks.ts` (grade 2) and pulled `query_expansion.py` to BM25 #1 (BM25 MRR `1.0 -> 0.5`). |
| `nl04` | database | `database.py`:2 (`config.py`:null) | `database.py`:1 (`config.py`:null) | `0.0000` | **`+0.5000`** | **`+0.3049`** | `+0.5000` | **Improved**: Stripped `configured` (`env.server.ts` decoy dropped) & added SQLAlchemy/engine aliases; `database.py` jumped 2->1 (BM25 MRR `0.1667 -> 0.5`). |
| `nl05` | database | `user.py`:3, `connected_repository.py`:7 | Same | `0.0000` | `0.0000` | `0.0000` | `-0.3334` | **Reranked tie**: Dense + RRF held `user.py` at #3, but 8 `database` aliases diluted `connected_repository.py` in BM25 top-5 (`0.6667 -> 0.3333`). |
| `nl06` | database | `database.py`:1, `connected_repositories.py`:3 | `database.py`:1, `connected_repositories.py`:2 | `0.0000` | `0.0000` | **`+0.0361`** | `+0.5000` | **Improved**: SQLAlchemy/db aliases brought `connected_repositories.py` into BM25 #5, raising Hybrid rank 3->2. |
| `nl07` | ui | `ai-chat-section.tsx`:4 (`page.tsx`:null) | `ai-chat-section.tsx`:2 (`page.tsx`:null) | `0.0000` | **`+0.2500`** | **`+0.1655`** | `+0.5000` | **Improved**: Stripped `renders` + added `tsx/react/ui/page`; `ai-chat-section.tsx` rose 4->2 and `ai-chat/page.tsx` entered BM25 #4 (capped from Hybrid top-12 by duplicate chunks in top ranks). |
| `nl08` | ui | `connect-repo-button.tsx`:1, `connect-repo-dialog.tsx`:2 | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **Reranked tie**: Same Hybrid Top-2; BM25 MRR dipped `1.0 -> 0.5` only because `query_expansion.py` self-matched BM25 #1. |
| `nl09` | ui | `sidebar`:1, `shell`:2, `top-nav`:5 | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Unchanged (stripped `rendered`, no extra aliases triggered). |
| `nl10` | api | `repositories.py`:1, `github_repository.py`:2 | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **Reranked tie** (`query_expansion.py` entered BM25 #2, Hybrid top-5 unchanged). |
| `nl11` | api | `main.py`:4 (`router.py`:null) | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Unchanged (plural `"routes"` / `"api"` had no rule triggered). |
| `nl12` | api | `chat.py`:2, `schemas/chat.py`:4, `rag_service.py`:8 | `chat.py`:1, `schemas/chat.py`:4, `rag_service.py`:7 | `0.0000` | **`+0.5000`** | **`+0.2724`** | `0.0000` | **Improved**: `endpoint -> router, fastapi, api` pushed `backend/app/api/v1/chat.py` ahead of `frontend/src/lib/api/chat.ts` (2->1) and `rag_service.py` (8->7). |
| `nl13` | env | `env.server.ts`:1, `env.ts`:2 | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **Reranked tie** (pulled `config.py` #4 and `auth/config.ts` #5 into non-relevant slots #4-#5). |
| `nl14` | env | `config.py`:6 | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Unchanged (`configured` removed, no alias rule matched `"batch"/"weights"`). |
| `nl15` | indexing | `context_used=0` (pre-search ambiguity) | `context_used=0` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **Evaluation Finding (Pre-existing Phase 2C.4.2 Bug)**: `FileDetector.analyze()` matched the plain English word `"repository"` in *"How are repository files..."* against `{models/repository.py, schemas/repository.py}`, halting `RAGService.ask()` before search (`Ambiguous Files`). On raw `hybrid.search_hybrid()`, both A and B scored identically (`Recall@5=0.50`, `MRR=1.00`, `file_parser.py` #1). |
| `nl16` | indexing | `repo_indexing`:1, `chunk_service`:4, `lang_chunkers`:6 | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Unchanged. |
| `nl17` | error | `exceptions.py`:1 | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | **Reranked tie** (`exceptions.py` stayed #1). |
| `nl18` | error | `repo_indexing`:1 (`repositories.py`:null, `clone_service.py`:null) | Same | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Unchanged (`handle`/`handling` removed, `exception`/`httpexception`/`logger` added). |

### 4.2 Per-Query Summary for Regression Controls (`ctrl_sym01`–`ctrl_sym05`, `ctrl_file01`–`ctrl_file05`)

- `ctrl_sym01` (`generate_query_embedding`): Bypassed (`snake_case_symbol`); Rank #1 (`local_embedding_service.py`) in both A and B (`Recall@5=1.0`, `MRR=1.0`, `nDCG@10=1.0`).
- `ctrl_sym02` (`IndexingBatchError`): Bypassed (`pascal_case_symbol`); Rank #1 (`repository_indexing_service.py`) in both A and B (`Recall@5=1.0`, `MRR=1.0`, `nDCG@10=1.0`).
- `ctrl_sym03` (`tokenize_code`): Bypassed (`snake_case_symbol`); Rank #1 (`bm25_service.py`) in both A and B (`Recall@5=1.0`, `MRR=1.0`, `nDCG@10=1.0`).
- `ctrl_sym04` (`fuse_rrf_candidates`): Bypassed (`snake_case_symbol`); Rank #1 (`hybrid_search_service.py`) in both A and B (`Recall@5=1.0`, `MRR=1.0`, `nDCG@10=1.0`).
- `ctrl_sym05` (`ChromaService.upsert_embeddings`): Bypassed (`path_or_dotted_ref`); Rank #2 (`chroma_service.py`) in both A and B (`Recall@5=1.0`, `MRR=0.5`, `nDCG@10=0.6309`).
- `ctrl_file01`–`ctrl_file05`: All 5 bypassed (`explicit_file`) and resolved via targeted retrieval to Rank #1 (`ctrl_file03` Ranks #1 and #2 for `chat.py` and `rag_service.py`); raw `HybridSearchService` Top-12 was also bit-for-bit identical in A and B.

### 4.3 Key Structural Bottlenecks Observed

1. **Multi-Chunk Slot Saturation**: Even when BM25 Top-5 improved (e.g., `nl07` pulled `ai-chat/page.tsx` into BM25 #4; `nl04` boosted `database.py`), Hybrid Top-12 returned only **6–8 unique files out of 12 chunks** on `nl03`–`nl05`, `nl07`–`nl10`, `nl13`, and `nl16`–`nl18`. Duplicate chunks from top-scoring files crowd out other relevant files in Top-5 and Top-12 — directly explaining why **Recall@12 stayed at `0.7593` (`0.0000` delta)** and why **Stage 2 (per-file diversity)** is the higher-leverage recall fix.
2. **Self-Referential Corpus Noise (`query_expansion.py`)**: Because this benchmark indexes `git-analyzer` itself, [`query_expansion.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/search/query_expansion.py) contains all trigger/alias literals in `_CONCEPT_ALIAS_RULES` and won **BM25 Rank #1** on `nl01`, `nl03`, `nl04`, `nl06`, `nl07`, and `nl08` in Run B (depressing BM25 MRR on `nl03`/`nl08`). That artifact would not exist when querying external user repositories, so an external-repo benchmark is needed for an unconfounded measurement.
3. **Aggressive Alias Expansion Can Hurt Already-Specific Queries (`nl03`)**: When a query already contains concrete terms (`tokens`, `session`, `callbacks`, `client`, `backend`), expanding `"authentication"` into 6 NextAuth provider aliases shifted BM25 balance away from `callbacks.ts` toward `config.ts`.
4. **Pre-Existing `FileDetector` False Ambiguity on `"repository"` (`nl15`)**: Extensionless stem matching in Phase 2C.4.2 flagged `"repository"` as an ambiguous filename even inside a pure natural-language sentence (*"How are repository files filtered..."*).

---

## 5. Acceptance Criteria Assessment & Recommendation

| Criterion | Status | Evidence |
|---|---|---|
| NL retrieval improves meaningfully | **Partial / Mixed** | MRR (`+0.0694`) and nDCG@10 (`+0.0438`) improved across 5 winners, **but** Recall@5 gained only `+0.0093`, Recall@12 gained `0.0000`, `nl03` regressed (`-0.1369` nDCG@10), and 3 of 7 domains saw zero Hybrid movement. |
| Exact-symbol & targeted-file no regression | **Pass (`100%`)** | `10/10` controls unchanged (`0.0000` delta across all metrics, `plan_bypassed=True`). |
| Latency remains reasonable | **Acceptable** | NL P50 `50.66 -> 64.30 ms`, NL P95 `71.42 -> 142.57 ms` (still <150 ms, though P95 ~2× higher under expansion). |
| Reproducible on same index & query set | **Pass (`100%`)** | `reproducibility_verified=True` across identical snapshot & repeated B runs. |

**Recommendation: Keep `BM25_QUERY_EXPANSION_ENABLED = False` by default right now.**  
The directional signal (strong MRR/nDCG gains on underspecified auth/DB/UI/API NL queries and zero control regressions) confirms the Stage 1 mechanism is safe, **but** with Recall@12 flat (`0.0000` delta), Recall@5 up `<1%` (`+0.0093`), 1 nDCG regression (`nl03`), and single-repo self-match noise (`query_expansion.py`), enabling it globally on Stage 1 alone is premature.

### Recommended Next Actions (Upon Approval)
1. **Proceed to Phase 2C.4.3 Stage 2 (Per-File Diversity Cap in Hybrid Fusion/Selection)** so Top-12 / Top-5 slots stop saturating on repeated chunks from a single file, and evaluate Stage 1 (`False`/`True`) × Stage 2 (`False`/`True`).
2. **Add an external repository benchmark** (e.g., an indexed frontend/backend repo that does not contain `query_expansion.py`) to measure Stage 1 without self-matching artifacts.
3. **(Separate Fix)**: Tighten Phase 2C.4.2 extensionless filename matching in `FileDetector` so common words like `"repository"` in NL questions (`nl15`) do not falsely trigger `ambiguous_matches`.
