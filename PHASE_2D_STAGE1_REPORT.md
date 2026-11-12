# Phase 2D — Stage 1 Implementation Report
## Context Packing and Adjacent-Chunk Merging

- **Branch:** `feature/improve-ai-chat`
- **Base Commit:** `2e6a1b2` (`feat(rag): improve natural-language and per-file retrieval (Phase 2C.4.3)`)
- **Validation Status:** `161 passed, 0 failed, 0 skipped, 2 warnings in 11.57s`; Ruff `All checks passed!`
- **Scope Preserved:** API response schema (`ChatResponse`, `Source`), `/api/v1/search`, retrieval algorithms (dense, BM25, RRF, targeted retrieval, optional reranking), `BM25_QUERY_EXPANSION_ENABLED=False`, `RERANKER_ENABLED=False`, frontend files, `backend/storage/**`, and Git index/HEAD remain untouched.

---

## 1. Implementation Summary

Phase 2D Stage 1 introduces deterministic, repository-isolated context packing and adjacent-chunk merging inside the RAG pipeline between retrieval and prompt construction:
1. Added configurable context budget settings and Pydantic validators in [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py#L44-L48).
2. Implemented [`backend/app/services/rag/context_packer.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py) providing immutable context normalization, empty/duplicate filtering, symbol-aware adjacent/overlapping chunk merging, multi-file fair budget packing, and line-bounded fallback truncation for oversized single chunks.
3. Updated [`RAGService.ask`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L465-L535) to dynamically calculate available context characters against `OLLAMA_NUM_CTX`, invoke `pack_context(...)`, skip LLM calls cleanly when zero non-empty units fit, and align `context_used` + `sources` strictly with packed context.
4. Added 8 focused test functions covering all 15 Stage 1 edge cases in [`backend/tests/test_context_packing.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_context_packing.py).

---

## 2. Files Changed

### Modified
- [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py) — Added `RAG_MAX_CONTEXT_CHARS=10000`, `RAG_MAX_MERGED_CHUNK_CHARS=3600`, `RAG_RESPONSE_TOKEN_RESERVE=1536`, `RAG_CHARS_PER_TOKEN_ESTIMATE=2.5`, plus boolean rejection and range validators.
- [`backend/app/services/rag/rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py) — Added `_build_prompt`, `_compute_context_budget`, and integration with `pack_context`.

### Added
- [`backend/app/services/rag/context_packer.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py) — Deterministic context packing and merging helpers (`PackedContextUnit`, `PackedContextResult`, `compute_context_char_budget`, `format_context_unit`, `pack_context`).
- [`backend/tests/test_context_packing.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_context_packing.py) — Unit and end-to-end integration tests for merging, deduplication, repo isolation, metadata edge cases, budgets, truncation, targeted single/multi-file flows, and `context_used`.
- [`PHASE_2D_STAGE1_REPORT.md`](file:///d:/git-project-finalyear/git-analyzer/PHASE_2D_STAGE1_REPORT.md) — This report.

---

## 3. Context Packing Algorithm

[`pack_context`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L411-L725) executes in six deterministic, non-mutating stages:

1. **Sanitize & Filter (Non-Mutating):**
   Copies each metadata dict shallowly without modifying `search_results`, skips empty/whitespace-only documents, validates 1-indexed `start_line` / `end_line` (`end_line >= start_line`, rejecting booleans/invalid values), normalizes file paths, and resolves per-chunk repository keys (`repository_id` → `repository` → `default_repository`).
2. **Exact Deduplication:**
   Removes duplicate `chunk_id` entries within the same repository scope and exact duplicate text/span entries, keeping the highest-ranked (first) occurrence.
3. **Bucket & Merge Compatible Chunks:**
   Groups chunks with valid `file_path` and line bounds by `(repository_id.lower(), file_path.lower())`; chunks missing `file_path` or valid line bounds stay unmerged standalone units. Merges compatible adjacent/overlapping runs (rules in Section 4) and assigns each merged unit `rank = min(constituent ranks)`.
4. **Restore Retrieval Priority:**
   Sorts all candidate units by `(rank, start_line, file_path.lower())` so highest-ranked evidence always comes first.
5. **Reserve Preamble & Select Within Budget:**
   Subtracts `[NOTE: ...]` preamble lines from `max_context_chars`.
   - If all units fit within remaining budget, selects all units in exact rank order (fast path).
   - If total size exceeds budget and `>= 2` distinct files are present, performs a **two-pass file-fair selection**:
     - **Pass 1:** Admits each distinct file's top unit (and additional units from the same file up to `remaining_budget // min(distinct_files, 4)`), preventing one dominant file from consuming the entire budget.
     - **Pass 2:** Backfills remaining budget with skipped units in original retrieval rank order, then sorts final selections back into rank order.
   - **Oversized Fallback:** If zero complete units fit (e.g., first chunk alone exceeds budget), [`_truncate_unit_to_budget`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L305-L408) slices complete lines (or clips an ultra-long single line) to fit strictly inside the budget and recomputes the exact represented line span.
6. **Build Output & `sources`:**
   Renders numbered `Context 1..K` blocks (`context_used = len(units)`), constructs `sources` strictly from packed units that have a non-empty `file_path`, and skips the LLM call if `context_used == 0`.

---

## 4. Chunk Merging Rules

Two consecutive line-sorted chunks `prev` and `curr` are merged by [`_can_merge_units`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L223-L263) and [`_stitch_chunk_contents`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L121-L212) **only when all conditions hold**:
- Same non-empty normalized `file_path` AND same `repository_id` (case-insensitive scope check; cross-repo and cross-file merges are blocked).
- Both have valid 1-indexed `start_line..end_line`, and `curr.start_line <= prev.end_line + 1` (strictly adjacent or overlapping; non-adjacent gaps are never bridged).
- Symbol compatibility: `prev.symbol_name == curr.symbol_name` (or `curr` is fully contained within `prev`'s line bounds with empty symbol and duplicate text). Unrelated symbols in the same file (e.g., `alpha` and `beta`) are never merged.
- Structural compatibility: `chunk_type` matches when both are present.
- Size bound: Merged body stays within `max_merged_chunk_chars` (capped dynamically to `min(RAG_MAX_MERGED_CHUNK_CHARS, max(1200, remaining_budget // 2))` when multiple files are present).
- Safe overlap removal:
  - Contained sub-spans inside `prev` are absorbed only if line-slice/text containment verifies cleanly.
  - Overlapping spans (`curr.start_line <= prev.end_line`) remove the exact matching overlapping suffix/prefix lines (`expected_overlap = prev.end_line - curr.start_line + 1`, with longest-suffix fallback and single-line character overlap fallback). If metadata and text conflict so overlap cannot be verified without dropping unique content, the merge is aborted safely.

---

## 5. Context Budget Calculation & Approximation Limits

[`compute_context_char_budget`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L76-L103) computes:

```text
overhead_tokens          = ceil((len(system_prompt) + len(prompt_without_context)) / chars_per_token)
effective_reserve        = min(RAG_RESPONSE_TOKEN_RESERVE, max(128, OLLAMA_NUM_CTX // 2))
available_context_tokens = max(0, OLLAMA_NUM_CTX - overhead_tokens - effective_reserve)
effective_char_budget    = min(RAG_MAX_CONTEXT_CHARS, int(available_context_tokens * chars_per_token))
```

- **Default values (`OLLAMA_NUM_CTX=8192`):** `RAG_MAX_CONTEXT_CHARS=10000`, `RAG_RESPONSE_TOKEN_RESERVE=1536`, `RAG_CHARS_PER_TOKEN_ESTIMATE=2.5` → yields `10,000` chars (`~4,000` conservative code tokens) plus `~800–1,000` non-context prompt tokens and `1,536` explicitly reserved response tokens, leaving an additional **`~1,656–1,856` unallocated tokens** inside `8192` for tokenization variance and extra generation headroom.
- **Dynamic downscaling:** When `OLLAMA_NUM_CTX` is smaller (e.g., `4096`), `available_context_tokens` shrinks automatically below `RAG_MAX_CONTEXT_CHARS` so system instructions, user question, and response reserve remain protected.
- **Approximation & Limitations:** Character count does not equal BPE token count. Code containing dense punctuation, short identifiers, or symbol-heavy lines can tokenize closer to `~2.0–2.5` chars/token, whereas prose/docstrings tokenize near `~3.5–4.0` chars/token. Without running a full Llama 3 tokenizer in-process, `2.5` chars/token + `1536`-token response reserve is a conservative heuristic rather than an exact token counter.

---

## 6. Metadata Preservation & `context_used` Semantics

- **Preserved Metadata:** Every packed unit preserves `file_path`, `language`, `repository_id`, accurate `start_line` and `end_line` (updated to exact merged or truncated line boundaries), `symbol_name`, and `chunk_type` (now also formatted in context headers as `Chunk Type: ...`).
- **Truncation Integrity:** When an oversized chunk must be truncated at line boundaries, [`_truncate_unit_to_budget`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L305-L408) sets `end_line` to the last actually included line (`start_line + kept_lines - 1`) and explicitly adds `Note: Truncated to fit context budget (lines X-Y omitted).` If input line metadata did not align 1:1 with text lines, `end_line` is cleared rather than claiming unrepresented lines.
- **Exact Meaning of `context_used`:** `context_used` equals the exact count of packed `Context i` units included in the LLM prompt (after empty-chunk removal, deduplication, compatible adjacent-chunk merging, and budget trimming). Excluded or dropped files never appear in `sources`.

---

## 7. Validation Results

### Backend Pytest Suite
- Command: `.\.venv\Scripts\pytest.exe` (executed from `git-analyzer/backend` with `BypassSandbox: true` because Windows `ProactorEventLoop` self-pipe `socket.socketpair()` inside `TestClient(app)` requires unblocked loopback socket accept).
- Result: **`161 passed, 0 failed, 0 skipped, 2 warnings in 11.57s`**
  - Existing baseline tests: **153 passed**
  - New Stage 1 context-packing tests ([`test_context_packing.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_context_packing.py)): **8 passed** (covering all 15 specified scenarios)
  - Warnings (pre-existing third-party): `PytestRemovedIn10Warning` (`anyio`), `StarletteDeprecationWarning` (`starlette.testclient` `httpx`)

### Ruff Lint Check
- Command: `..\.venv\Scripts\ruff.exe check app tests`
- Result: **`All checks passed!`** (0 errors, 0 warnings)

---

## 8. Performance Impact (Measured)

- **Packing Overhead (`pack_context` on real repository chunks):**
  - **12-chunk targeted single-file test** (`app/services/rag/rag_service.py`, `overlap_chars=250`): **`0.268 ms`** (`12` raw chunks → `9` packed units; `3` overlapping adjacent merges).
  - **20-chunk multi-file analysis test** (`app/services/search/hybrid_search_service.py` + `app/services/rag/rag_service.py`): **`0.312 ms`** (`12,287` raw chars → `9,731` packed chars inside `10,000`-char budget; `2` merges + `3` low-priority chunks trimmed cleanly, both files retained in `sources`).
- **Test Suite Runtime:** `11.57s` for 161 tests vs. `11.49s` baseline for 153 tests (`+0.08s` delta for 8 additional unit/Chroma/BM25 integration tests).
- **LLM End-to-End Latency Note:** Live Ollama `llama3.2` inference latency was not benchmarked in this stage; latency reductions during LLM generation will scale in later live benchmarks when duplicate overlaps and >10,000-char context overflows are avoided.

---

## 9. Before / After Examples (Measured on Repository Code)

### Example 1 — Multi-Chunk Same-Symbol Code (`app/services/rag/rag_service.py`, 12 Chunks)
- **Before Stage 1:** Emits `12` separate `Context 1..12` blocks (`context_used = 12`), repeating 250-char overlapping tails between consecutive chunks of long functions (`9,396` chars across 12 blocks).
- **After Stage 1:** Merges `3` adjacent/overlapping same-symbol continuations cleanly into contiguous line ranges, emitting **`9` deduplicated `Context 1..9` units (`context_used = 9`)** with no repeated overlapping lines (`0.268 ms` packing cost).

### Example 2 — 20-Chunk Multi-File Analysis Query (`hybrid_search_service.py` + `rag_service.py`)
- **Before Stage 1:** Concatenates all `20` chunks (`12,287` chars before template/system overhead), risking overflow / unmonitored prompt bloat if larger chunks arrive, with File 1 occupying top slots before File 2 without budget sharing.
- **After Stage 1:** Budget computes `10,000` chars under `OLLAMA_NUM_CTX=8192`; merges `2` overlapping pairs and trims `3` tail chunks, emitting **`15` packed units (`9,731` chars `<= 10,000`)** with **`context_used = 15`** and both `hybrid_search_service.py` and `rag_service.py` represented in `sources`.

---

## 10. Known Limitations

1. **Heuristic Token Estimation:** Character-to-token conversion uses `RAG_CHARS_PER_TOKEN_ESTIMATE = 2.5` rather than running Llama 3's exact tokenizer in-process.
2. **Same-Symbol-Only Merging Within Files:** Distinct adjacent functions/methods in the same file remain separate `Context i` blocks (by design) rather than synthesizing whole-file slices.
3. **No Relevance Cutoff / Profile Injection / Post-Verification Yet:** Intentionally deferred to Stage 2 and Stage 3 per Phase 2D plan (`sources` still reflect all packed context files rather than verified inline citations).
4. **Windows Sandbox Loopback Restriction:** Running FastAPI `TestClient(app)` tests on Windows inside the sandbox hangs in `socket.socketpair()` (`accept()`), so API-level tests require running outside the sandbox (`BypassSandbox: true`).
