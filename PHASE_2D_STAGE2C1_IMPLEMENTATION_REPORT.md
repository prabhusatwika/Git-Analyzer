# Phase 2D — Stage 2C.1 Implementation Report
## Issue A: Priority-Aware Context Packing & Oversized Top-Unit Fallback

- **Project:** Git-Analyzer (`D:\git-project-finalyear\git-analyzer`)
- **Branch:** `feature/improve-ai-chat`
- **Base Commit (HEAD):** `be30092` (`feat(rag): implement Phase 2D Stage 1 context packing`)
- **Scope Implemented:** **Stage 2C.1 — Issue A ONLY** (Priority-aware context allocation for `Q10` + oversized top-ranked unit truncation fallback for `Q6c`)
- **Validation Summary:**
  - **Ruff (changed files):** **PASSED** (`All checks passed!`, exit code `0`)
  - **Focused Pytest (`test_context_packing.py` + `test_prompt_grounding.py`):** **PASSED** (`20 passed, 2 warnings in 0.67s`, exit code `0`)
  - **Full Backend Pytest (`pytest.exe -v`, outside Windows sandbox / `BypassSandbox: true`):** **PASSED** (`173 passed, 0 failed, 0 skipped, 2 pre-existing third-party warnings in 15.69s`, exit code `0`)
- **Preserved Scope:** Issues B–F, frontend source files, `backend/storage/**`, database/Chroma/BM25 indexes, API routes/schemas, `FileDetector`, `PromptService`, Ollama config/options, and Git index/HEAD were left untouched.

---

## 1. Root Cause Addressed

### 1.1 Explicit-File Method Body Eviction (`Q10` Failure)
In Stage 2B evaluation `Q10` (targeting `prediction.py`), [`pack_context`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L768-L1088) had no awareness of `report.resolved_files` and applied a uniform multi-file Pass 1 cap (`pass1_file_cap = remaining_budget // min(len(distinct_files), 4)`, typically `2500` chars under a `10000`-char budget):
1. Low-value chunks from the target file (`imports` L1–9, class header L12, trivial `__init__` L13–14, totaling ~1,057 formatted chars) entered Pass 1 first and consumed `prediction.py`'s Pass 1 budget.
2. The merged `predict_next_day()` body (L16–L89, ~2,103 formatted chars) exceeded `pass1_file_cap` (`1,057 + 2,103 = 3,160 > 2,500`) and was deferred to Pass 2.
3. Nine secondary files filled the remaining Pass 1 budget (~8,720–9,286 chars), starving Pass 2 so `predict_next_day()` never entered the prompt.

### 1.2 Oversized Top-Ranked Unit Skip (`Q6c` Failure)
When `merged_units[0]` exceeded `remaining_budget` on its own (e.g., `~1,100` chars under a tight `407`-char budget), Pass 1 checked `if used + cost > remaining_budget: continue`, silently skipped `merged_units[0]`, and admitted a tiny lower-ranked secondary chunk (`instrument-hero.tsx`, `~350` chars). Because `selected_units` became non-empty, the final `if not selected_units and merged_units:` fallback never ran.

---

## 2. Files Modified (Stage 2C.1)

| File | Summary of Changes |
|---|---|
| [`backend/app/services/rag/context_packer.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py) | Added `priority_files: Sequence[str] = ()` to [`pack_context`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L768-L777); added [`_priority_unit_sort_key`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L323-L348), [`_normalize_priority_files`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L414-L428), [`_pack_non_priority_units`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L351-L411), and [`_pack_priority_aware_units`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L431-L642); added Q6c oversized `merged_units[0]` truncation pre-check in [`pack_context`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L996-L1033). |
| [`backend/app/services/rag/rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L545-L553) | Passed `priority_files=report.resolved_files` from [`RAGService.ask`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L545-L553) into `pack_context()`. |
| [`backend/tests/test_context_packing.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_context_packing.py#L650-L988) | Added the 4 required regression tests for Q10 priority retention, 65/35 secondary room preservation, multi-priority fairness, and Q6c tight-budget top-unit truncation, while preserving all existing direct-caller tests. |
| [`PHASE_2D_STAGE2C1_IMPLEMENTATION_REPORT.md`](file:///d:/git-project-finalyear/git-analyzer/PHASE_2D_STAGE2C1_IMPLEMENTATION_REPORT.md) *(New)* | This Stage 2C.1 implementation report. |

*(Note: Running `git diff --stat` against `HEAD` `be30092` also includes earlier uncommitted Stage 2A changes across `context_packer.py`, `rag_service.py`, and `test_context_packing.py`.)*

---

## 3. Exact Allocation Algorithm & Implementation Decisions

### 3.1 Backward-Compatible API & Path Normalization
- [`pack_context`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L768-L777) adds `priority_files: Sequence[str] = ()` with an empty default so existing callers without `priority_files` retain exact prior non-priority behavior ([`_pack_non_priority_units`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L351-L411)).
- [`_normalize_priority_files`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L414-L428) applies the same `path_normalizer` (if provided) and `normalize_repo_path(...).lower()` transform used by [`_resolve_file_path`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L111-L121), preventing separator or case mismatches.

### 3.2 Priority vs. Secondary Partitioning & Substantive Ordering
When `len(full_joined) > remaining_budget`:
1. `merged_units` is partitioned into `priority_indices` (`unit.file_path.lower() in priority_set`) and `secondary_indices`.
2. Within each priority file bucket (`prio_buckets`), candidate units are ordered by [`_priority_unit_sort_key`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L323-L348):
   - **Tier 0 (Substantive):** body `len(stripped) > 120` or `line_count > 4` (with `_SUBSTANTIVE_CHUNK_TYPES` — `function`, `method`, `async_function`, `async_method`, `component`, `hook`, `handler`, `route` — ranked ahead of other substantive blocks like large classes).
   - **Tier 1 (Small non-import stubs):** `<= 120` chars and `<= 4` lines (e.g., short class header lines or trivial 2-line `__init__`).
   - **Tier 2 (`imports`):** `chunk_type == "imports"` or `symbol_name == "imports"`.
   - Ties break deterministically by `(unit.rank, merged_idx)`.
   - Ordering is applied **only within each priority file's bucket** (`prio_buckets`), while bucket iteration order follows retrieval rank so rank-0 priority files keep top priority.

### 3.3 Bounded Priority Budget & Multi-Priority Fairness ([`_pack_priority_aware_units`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L431-L642))
1. **Priority Budget Cap (`65% / 35%` split):**
   - If `secondary_indices` is non-empty and `int(remaining_budget * 0.65) >= 350`, `priority_budget = int(remaining_budget * 0.65)`, reserving **at least 35%** of `remaining_budget` for secondary context.
   - If no secondary chunks exist (`secondary_indices` empty), or if `int(remaining_budget * 0.65) < 350` (ultra-tight budgets under `~539` chars where splitting would leave too few characters beyond citation headers/notes), `priority_budget = remaining_budget` (still backfilling any leftover budget to secondary files afterward).
2. **Fair Per-Priority-File Share & Demand Lookahead:**
   - `per_prio_cap = max(1, priority_budget // len(bucket_keys))`.
   - **Priority Pass A (Round-Robin Fair Share):** Iterates bucket-by-bucket in retrieval order. Before letting the first unit of bucket `fkey` exceed `per_prio_cap` (when `len(bucket_keys) >= 2` and `per_prio_cap >= 350`), it computes `other_demand = sum(min(per_prio_cap, bucket_total_costs[ok]) for ok in bucket_keys if ok != fkey and file_counts.get(ok, 0) == 0)` and `fair_room_for_first = max(per_prio_cap, priority_budget - used - other_demand)`.
     - If peer priority files need only small room, the first file avoids unnecessary truncation.
     - If peer priority files also have substantial content, the oversized unit is trimmed via `_truncate_unit_to_budget()` to fit `fair_room_for_first`, preventing one large priority file from consuming the whole `priority_budget`.
   - **Priority Pass B (Round-Robin Priority Backfill):** Uses any remaining room under `priority_budget` fairly across priority files.
3. **Secondary Allocation & Final Spare Backfill:**
   - **Secondary Passes 1 & 2:** Applies standard multi-file Pass 1 fairness (`pass1_sec_cap = max(1, secondary_remaining // min(len(sec_buckets), 4))`) followed by Pass 2 rank-order backfill up to `remaining_budget`.
   - **Final Spare Backfill:** Only if secondary files did not exhaust `remaining_budget`, remaining unused capacity is offered round-robin to any leftover priority units up to `remaining_budget`.
   - **Final Selection Order & Hard Budget Check:** `selected_indices` are emitted in sorted retrieval rank order, preserving accurate line numbers, `Cite As:` handles, and `len(trial) <= remaining_budget`.

### 3.4 Oversized Top-Ranked Unit Pre-Check (`Q6c` Fix)
Before dispatching to `_pack_non_priority_units()` (or when ultra-tight `< 539`-char priority budgets prevent a 65/35 split), [`pack_context`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L996-L1033) checks if `len(format_context_unit(1, merged_units[0])) > remaining_budget`:
- Under single-file retrieval or tight budgets (`remaining_budget < 800`), `trunc_budget = remaining_budget`.
- Under multi-file budgets `>= 800`, `trunc_budget = min(remaining_budget, max(600, remaining_budget // 2))` so `merged_units[0]` is truncated via `_truncate_unit_to_budget()` while still leaving room for additional files.
- If `_truncate_unit_to_budget()` returns a valid line-bounded `PackedContextUnit` (with updated `Lines:`, `Cite As:`, and `Note: Truncated to fit context budget`), it replaces `merged_units[0]` cleanly without duplication or corrupt metadata. When `priority_indices` already handles `merged_units[0]` inside Priority Pass A (`split_prio_cap >= 350`), Pass A performs truncation once so double-truncation never occurs.

---

## 4. Context Budget Before and After

| Parameter / Property | Stage 2A / 2B (Before) | Stage 2C.1 (After) |
|---|---|---|
| Global context limit (`RAG_MAX_CONTEXT_CHARS`) | `10000` (unchanged) | `10000` (unchanged) |
| Ollama context window (`OLLAMA_NUM_CTX`) | `8192` (unchanged) | `8192` (unchanged) |
| Dynamic non-context overhead deduction | Preserved via `_compute_context_budget()` | Preserved via `_compute_context_budget()` |
| Priority file Pass 1 limit (`resolved_files`) | Uniform `remaining // min(N, 4)` (`2500` when `N >= 4`), evicting `predict_next_day()` in `Q10` | Up to `65%` of `remaining_budget` (`6500` out of `10000`) shared fairly across priority files; substantive methods prioritized over imports/stubs |
| Secondary context reserve (multi-file queries) | None explicitly reserved against priority | `>= 35%` of `remaining_budget` (`3500` out of `10000`) reserved when `priority` hits cap and `split >= 350` |
| Oversized `merged_units[0]` (`Q6c`) | Skipped in favor of tiny rank >= 1 chunks | Truncated via `_truncate_unit_to_budget()` before falling back to lower-ranked chunks |

---

## 5. Tests Added & Validation Results

### 5.1 Ruff Lint Check — **VERIFIED PASSED**
Command (executed in `d:\git-project-finalyear\git-analyzer\backend`):
```powershell
d:\git-project-finalyear\git-analyzer\.venv\Scripts\ruff.exe check app/services/rag/context_packer.py app/services/rag/rag_service.py tests/test_context_packing.py
```
Result (exit code `0`):
```text
All checks passed!
```
*(An initial E501 line-length violation at `context_packer.py:530` was fixed prior to this passing run.)*

### 5.2 Focused Context-Packing & Grounding Tests — **VERIFIED PASSED (`20/20`)**
Command (executed in `d:\git-project-finalyear\git-analyzer\backend`):
```powershell
d:\git-project-finalyear\git-analyzer\.venv\Scripts\pytest.exe tests/test_context_packing.py tests/test_prompt_grounding.py -v
```
Result (exit code `0`, `0.67s`):
```text
tests/test_context_packing.py::test_stage1_context_budget_settings_and_dynamic_calculation PASSED [  5%]
tests/test_context_packing.py::test_adjacent_chunks_same_file_merge_and_preserve_metadata PASSED [ 10%]
tests/test_context_packing.py::test_overlapping_chunks_deduplicate_overlap_without_losing_content PASSED [ 15%]
tests/test_context_packing.py::test_non_adjacent_chunks_different_files_repos_and_symbols_do_not_merge PASSED [ 20%]
tests/test_context_packing.py::test_duplicates_empty_and_missing_metadata_chunks_handled_safely PASSED [ 25%]
tests/test_context_packing.py::test_context_budget_enforcement_and_multi_file_fairness PASSED [ 30%]
tests/test_context_packing.py::test_oversized_individual_chunk_truncation_and_line_range_preservation PASSED [ 35%]
tests/test_context_packing.py::test_rag_targeted_single_and_multi_file_merging_and_budget_end_to_end PASSED [ 40%]
tests/test_context_packing.py::test_priority_files_retain_method_bodies_under_multi_file_budget PASSED [ 45%]
tests/test_context_packing.py::test_priority_files_leave_room_for_secondary_files PASSED [ 50%]
tests/test_context_packing.py::test_multiple_priority_files_receive_fair_allocation PASSED [ 55%]
tests/test_context_packing.py::test_tight_budget_truncates_top_ranked_unit_before_lower_rank_fallback PASSED [ 60%]
tests/test_prompt_grounding.py::test_citation_headers_ranged_single_line_unverified_and_missing_path PASSED [ 65%]
tests/test_prompt_grounding.py::test_firebase_bias_removed_and_ml_parameters_are_conditional PASSED [ 70%]
tests/test_prompt_grounding.py::test_adaptive_prompt_structures_and_evidence_separation PASSED [ 75%]
tests/test_prompt_grounding.py::test_retrieval_notes_and_truncation_guardrails_and_deduplication PASSED [ 80%]
tests/test_prompt_grounding.py::test_repository_profile_summary_formatting_citations_and_strict_limits PASSED [ 85%]
tests/test_prompt_grounding.py::test_rag_profile_injection_rules_single_load_and_budget_accounting PASSED [ 90%]
tests/test_prompt_grounding.py::test_backward_compatibility_prompt_calls_and_llm_service_contract PASSED [ 95%]
tests/test_prompt_grounding.py::test_e2e_rag_pipeline_citation_handles_and_profile_summary PASSED [100%]

======================= 20 passed, 2 warnings in 0.67s ========================
```
Pre-existing third-party warnings observed (unrelated to Stage 2C.1 edits):
- `PytestRemovedIn10Warning` from `anyio/pytest_plugin.py:14`
- `StarletteDeprecationWarning` from `fastapi/testclient.py:1`

#### New Regression Coverage Verified (`Q10` & `Q6c` Simulated Tests)
- `test_priority_files_retain_method_bodies_under_multi_file_budget`: Reproduced `Q10` (`prediction.py` L1–9 imports, L12 class, L13–14 `__init__`, overlapping L16–66 + L56–89 `predict_next_day()`, plus 9 secondary `.tsx` files at `max_context_chars=10000`, and tightened `3600`). Verified `def predict_next_day` and `[backend/app/services/prediction.py:L16-L89]` are retained alongside secondary files, and under `3600` budget `predict_next_day` beats `import mod_1`.
- `test_priority_files_leave_room_for_secondary_files`: Verified an oversized priority file (`6` chunks) stays `<= 65%` of `4000` chars while `>= 2` secondary helper files remain included.
- `test_multiple_priority_files_receive_fair_allocation`: Verified two oversized priority files (`alpha.py`, `beta.py`) under `5000` chars both receive balanced allocations (`min >= 0.4 * max`) while still leaving room for secondary files.
- `test_tight_budget_truncates_top_ranked_unit_before_lower_rank_fallback`: Reproduced `Q6c` (`max_context_chars=407`, `prediction.py` `~1050` chars ranked #0, `instrument-hero.tsx` `~320` chars ranked #1) both with `priority_files=()` and `priority_files=["backend/app/services/prediction.py"]`. Verified `prediction.py` is retained (truncated with valid `L16-L{end}`, `Cite As:`, and `Note: Truncated to fit context budget`) rather than skipped for `instrument-hero.tsx`.

### 5.3 Full Backend Pytest Suite — **VERIFIED PASSED (`173/173`)**
Command (executed in `d:\git-project-finalyear\git-analyzer\backend`, outside Windows sandbox with `BypassSandbox: true`):
```powershell
d:\git-project-finalyear\git-analyzer\.venv\Scripts\pytest.exe -v
```
Summary metrics:
- **Collected:** `173`
- **Passed:** `173`
- **Failed:** `0`
- **Skipped:** `0`
- **Warnings:** `2` pre-existing third-party warnings
- **Duration:** `15.69s`
- **Exit Code:** `0`

Observed final output (`task-152`):
```text
======================= 173 passed, 2 warnings in 15.69s =======================
```
Pre-existing third-party warnings observed (unrelated to Stage 2C.1 edits):
- `PytestRemovedIn10Warning` from `anyio\pytest_plugin.py:14` (`_pytest.python.CallSpec2 has been renamed to CallSpec`)
- `StarletteDeprecationWarning` from `fastapi\testclient.py:1` (`Using httpx with starlette.testclient is deprecated; install httpx2 instead`)

---

## 6. Known Limitations & Unresolved Issues

1. **Synthetic vs. Live Ollama Re-Evaluation:** `Q10` and `Q6c` fixes are verified deterministically across the backend test suite (`173/173` passed) using simulated chunk payloads; live Ollama re-evaluation against the indexed `prabhusatwika/stock-price-prediction` repo is deferred until subsequent Stage 2C sub-stages complete.
2. **Chunk Substantive Heuristic:** [`_priority_unit_sort_key`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L323-L348) uses `chunk_type`, `symbol_name`, and stripped body length/line count (`> 120` chars or `> 4` lines). Very compact helper functions (`<= 4` lines and `<= 120` chars) fall into Tier 1 alongside trivial stubs; if a multi-file file also needs a compact helper in a tight priority budget, Tier 0 methods take precedence first.
3. **Ultra-Tight Multi-File Budgets (`< ~539` chars):** When `int(remaining_budget * 0.65) < 350`, priority budget relaxes from 65% to `remaining_budget` so citation headers + truncated snippet can still fit without forcing empty/header-only selection.
4. **Remaining Stage 2B Issues Out of Stage 2C.1 Scope:**
   - **Issue B** (silent partial-file omission notices in prompts),
   - **Issue C** (Stage 3 deterministic citation verification/post-check),
   - **Issue D** (`FileDetector` Next.js `[symbol]` bracket paths & ambiguity handling),
   - **Issue E** (evidence-based tech layer classification),
   - **Issue F** (empty/duplicated adaptive prompt headings)
   remain intentionally unimplemented for subsequent approved stages.

---

## 7. Git Status & Preservation Confirmation

- **Branch:** `feature/improve-ai-chat`
- **HEAD:** `be30092` (not committed, staged, pushed, reset, or switched)
- **Stage 2C.1 Working-Tree Touches:**
  - Modified for Stage 2C.1: `backend/app/services/rag/context_packer.py`, `backend/app/services/rag/rag_service.py`, `backend/tests/test_context_packing.py`
  - Added report: `PHASE_2D_STAGE2C1_IMPLEMENTATION_REPORT.md`
- **Preserved Existing Workspace State:** All existing modified/untracked frontend files (`frontend/**`), storage/index directories (`backend/storage/**`), Stage 0/2A/2B/2C reports (`PHASE_2D_*.md`), and unrelated backend files from prior stages remain intact and undisturbed.
