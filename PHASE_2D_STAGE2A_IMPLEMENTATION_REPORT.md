# Phase 2D — Stage 2A Implementation Report
## Core Prompt & Header Contract Refactoring

- **Branch:** `feature/improve-ai-chat`
- **Base Commit:** `be30092` (`feat(rag): implement Phase 2D Stage 1 context packing`)
- **Validation Status:** `169 passed, 0 failed, 0 skipped, 2 warnings in 12.79s`; Ruff `All checks passed!`
- **Preserved Scope:** Frontend files, `backend/storage/**`, `backend/app/schemas/chat.py`, `backend/app/api/v1/chat.py`, retrieval/search services (`HybridSearchService`, `BM25IndexService`, `SemanticSearchService`), `FileDetector`, `QuestionClassifier`, Stage 1 merging/truncation math, Ollama inference options (`num_ctx=8192`, `temperature=0.1`, `top_p=0.9`), and Git HEAD/index remain untouched.

---

## 1. Files Changed

| File | Purpose of Change |
|---|---|
| [`backend/app/services/rag/context_packer.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L253-L300) | Added [`build_citation_handle`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L253-L268) and emitted `Cite As:` in [`format_context_unit`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L271-L300) while preserving all Stage 1 header keys and line-packing logic. |
| [`backend/app/services/rag/prompt_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/prompt_service.py#L8-L699) | Unified `SYSTEM_PROMPT`, replaced duplicated `BASE_EVIDENCE_RULES`, removed Firebase/unconditional ML biases, added `format_repository_profile_summary`, adaptive concise/evidence-gated templates (`debugging` included), `[NOTE: ...]` / truncation guardrails, and compact `RESPONSE REMINDER`. |
| [`backend/app/services/llm/llm_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/llm/llm_service.py#L4-L10) | Aligned `LLMService.SYSTEM_PROMPT = PromptService.SYSTEM_PROMPT` while keeping `__init__`, `generate_answer()`, system message role, and Ollama `options` unchanged. |
| [`backend/app/services/rag/rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L195-L580) | Returned the single loaded `RepositoryProfile` from `_resolve_file_detection`, formatted profile summary only for repo/analysis intents, passed `retrieval_notes` once to `_build_prompt` and `_compute_context_budget`, and routed `debugging` to `build_debugging_prompt`. |
| [`backend/app/core/config.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/core/config.py#L44-L195) | Added `RAG_PROFILE_SUMMARY_MAX_CHARS: int = 1200` with boolean rejection and `200..10000` range validation matching Stage 1 conventions. |
| [`backend/tests/test_context_packing.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_context_packing.py#L638-L647) | Adjusted tight synthetic budget threshold `260` → `280` in `test_rag_targeted_single_and_multi_file_merging_and_budget_end_to_end` to accommodate the +35-char `Cite As: [backend/helper.py:L1-L2]` header line while keeping every assertion identical. |
| [`backend/tests/test_prompt_grounding.py`](file:///d:/git-project-finalyear/git-analyzer/backend/tests/test_prompt_grounding.py) *(New)* | Added 8 test functions covering all 20 Stage 2A unit and end-to-end grounding, header, bias, profile summary, budget, and schema contracts. |
| [`PHASE_2D_STAGE2A_IMPLEMENTATION_REPORT.md`](file:///d:/git-project-finalyear/git-analyzer/PHASE_2D_STAGE2A_IMPLEMENTATION_REPORT.md) *(New)* | This implementation report. |

---

## 2. Citation Header Contract & Examples

[`build_citation_handle`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L253-L268) and [`format_context_unit`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/context_packer.py#L271-L300) emit `Cite As:` directly below `Chunk Type:` while preserving `Context {index}`, `File:`, `Language:`, `Lines:`, `Symbol:`, `Chunk Type:`, and `Note: Truncated...`:

- **Verified multi-line range (`start_line < end_line`):**
  ```text
  File: backend/app/main.py
  Language: python
  Lines: 10-25
  Symbol: create_app
  Chunk Type: function
  Cite As: [backend/app/main.py:L10-L25]
  ```
- **Single-line span (`start_line == end_line`):**
  `Cite As: [backend/app/main.py:L10]`
- **Missing or unverified line range (`start_line is None` or `end_line is None`):**
  `Cite As: [backend/app/main.py]`
- **Missing file path (`file_path == ""`):**
  `File: Unknown File` with **`Cite As:` omitted**.

Because `_truncate_unit_to_budget` formats via `format_context_unit`, truncated chunks automatically reflect updated line bounds (or `[file_path]` if unverified) and reserve exact header characters inside `budget_chars`.

---

## 3. System & User Prompt Architecture

### System Message (`PromptService.SYSTEM_PROMPT` / `LLMService.SYSTEM_PROMPT`)
Sent once in `messages[0]` (`role: "system"`):
- Restricts repository-specific claims to supplied `REPOSITORY PROFILE`, `RETRIEVAL NOTES`, and `REPOSITORY CONTEXT`.
- Requires verbatim copying of `Cite As:` handles inline next to supported claims without altering line ranges or inventing paths, symbols, endpoints, or configs.
- Prohibits Markdown reference-style link definitions (`[path:L10-L25]: ...`).
- Enforces explicit separation between `VERIFIED` code facts, `INFERENCE` / general knowledge, and `PROPOSED` changes.
- Requires honest acknowledgement of missing evidence, `RETRIEVAL NOTES`, or truncation limits.

### Structured User Prompt ([`PromptService._assemble_prompt`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/prompt_service.py#L339-L418))
```text
REPOSITORY: {repository_name}
INTENT: {intent}

[REPOSITORY PROFILE:              # included only for repository & ANALYSIS_INTENTS when available
===================
{profile_summary}]

[RETRIEVAL NOTES:                 # included once when missing/ambiguous notices exist
================
{retrieval_notes}]

REPOSITORY CONTEXT:
===================
{context}

USER QUESTION:
==============
{question}

TASK GUIDANCE:
==============
{adaptive_intent_instructions + notice_and_truncation_guardrails}

RESPONSE REMINDER:
- Copy exact `Cite As:` handles inline after supported claims.
- Adaptive length rule (concise direct vs evidence-gated optional sections).
- Distinguish VERIFIED vs INFERENCE vs PROPOSED; state when not established.
- Never add Markdown reference-link footnotes (`[ref]: ...`).
```

### Bias Removal & Adaptive Structure
- **Bias removed:** All Firebase/Firestore/Expo disclaimers were removed from `technology`. In `parameters`, ML categories (`Machine-learning model input features`, `Hyperparameters`, `Model outputs`) are emitted **only** when [`_has_ml_evidence`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/prompt_service.py#L244-L254) detects genuine ML frameworks/terms (`scikit-learn`, `torch`, `tensorflow`, `train_test_split`, `hyperparameter`, etc.) without false positives on non-ML codebases.
- **Adaptive formatting:** Narrow `file` questions (detected via `_is_broad_file_question`), `code`, and dedicated `debugging` templates instruct concise direct responses without forced section headings; `repository`, broad `file`, `technology`, and analysis templates mark sections optional and evidence-gated.
- **Backward compatibility:** Positional calls (`build_repository_prompt(context, question)`, `build_project_analysis_prompt(context, question, intent)`, `build_file_prompt(context, question)`, `build_code_prompt(context, question)`) continue to work unchanged.

---

## 4. Repository Profile Summary & Context Budget Integration

[`format_repository_profile_summary(profile, max_chars=1200)`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/prompt_service.py#L121-L237):
- Formats verified fields only: `Repository`, `Languages`, `Package Managers`, `Frameworks`, `Databases`, `Technologies`, `Entry Points`, `Manifest & Config Files`, and compact `README` summary.
- Attaches real evidence source citations (`[package.json]`, `[backend/requirements.txt]`, `[docker-compose.yml]`, `[README.md]`, `[backend/app/main.py]`) when present, and never fabricates citations or dumps raw `directory_tree` or full `dependencies`.
- Enforces `max_chars` strictly by dropping trailing comma-separated items or wrapping plain text cleanly so citation brackets (`[...]`) are never truncated mid-tag. Returns `""` when `profile is None` or `max_chars <= 0`.
- **Single-load & selective injection ([`rag_service.py`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L229-L260,L530-L576)):** Reuses the `RepositoryProfile` loaded once inside `_resolve_file_detection`, injects the summary only when `_should_include_profile(intent)` is True (`repository` + `ANALYSIS_INTENTS`), and excludes it from `file`, `code`, and `debugging` queries.
- **Exact budget accounting:** `_compute_context_budget` passes `repository_name`, `profile_summary`, and `retrieval_notes` into `_build_prompt(context="", ...)`, ensuring all prompt overhead stays accounted for within `OLLAMA_NUM_CTX` alongside Stage 1 `RAG_RESPONSE_TOKEN_RESERVE=1536`.

---

## 5. Missing, Ambiguous & Truncation Notice Handling

- [`RAGService.ask`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/rag_service.py#L530-L561) builds `retrieval_notes` via `_build_retrieval_notes(report)` and passes them directly to `PromptService` with `preamble_notes=()` on `pack_context`, eliminating duplicate insertion while subtracting exact notice chars in `_compute_context_budget`.
- [`PromptService._normalize_retrieval_notes`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/prompt_service.py#L268-L283) additionally suppresses any note already present inside `context` (protecting direct `pack_context` callers).
- [`PromptService._collect_notice_guidance`](file:///d:/git-project-finalyear/git-analyzer/backend/app/services/rag/prompt_service.py#L285-L337) detects missing-file notices (`[NOTE: Requested file(s) not found...]`), ambiguity notices (`[NOTE: Ambiguous filename match(es)...]`), and truncation notes (`Note: Truncated...`) and injects targeted guardrails prohibiting guessing omitted lines, claiming inspection of unavailable files, or silently choosing among ambiguous matches.

---

## 6. Validation Results

### Ruff Lint Check
- **Command:** `..\.venv\Scripts\ruff.exe check app tests` (run from `git-analyzer/backend`)
- **Result:** `All checks passed!`

### Focused Stage 2A Tests
- **Command:** `..\.venv\Scripts\pytest.exe tests\test_prompt_grounding.py tests\test_context_packing.py tests\test_llm_service.py -v` (run from `git-analyzer/backend`)
- **Result:** `18 passed, 2 warnings in 0.76s` (`test_prompt_grounding.py`: 8 passed; `test_context_packing.py`: 8 passed; `test_llm_service.py`: 2 passed)

### Full Backend Pytest Suite
- **Command:** `..\.venv\Scripts\pytest.exe -v` (run from `git-analyzer/backend` with `BypassSandbox: true` due to Windows `TestClient` loopback `socketpair` sandboxing)
- **Result:** `169 passed, 0 failed, 0 skipped, 2 warnings in 12.79s` (161 Stage 1 tests + 8 new Stage 2A tests)
- **Pre-existing third-party warnings:** `PytestRemovedIn10Warning` (`anyio`), `StarletteDeprecationWarning` (`starlette.testclient` `httpx`).

---

## 7. Known Limitations & Deferred Work

1. **Stage 2B Live Evaluation Pending:** Offline unit/integration tests verify prompt structure, headers, profile bounds, and budget math with mocked `LLMService`; live `llama3.2` adherence benchmarking (citation rate, path validity, abstention accuracy) is scheduled for Stage 2B.
2. **No Post-Generation Verification Yet:** Stage 2A instructs `llama3.2` on `[path:Lx-Ly]` citations, while deterministic post-generation citation checking, cited-first `sources` pruning, low-relevance retrieval cutoffs, and `LLMService` timeouts remain scoped to Stage 3.
3. **API Schema & UI Rendering Unchanged:** Rich structured `Source` line spans and clickable citation badges in the frontend UI remain scoped to Stage 4.

---

## 8. Working-Tree & Git State Preservation

- **Git state:** `HEAD` remains `be30092` on `feature/improve-ai-chat`; nothing staged, committed, or pushed.
- **Preserved areas:** Zero modifications to `frontend/**`, `backend/storage/**`, `backend/app/schemas/chat.py`, `backend/app/api/v1/chat.py`, `backend/app/services/search/**`, `backend/app/services/rag/file_detector.py`, `backend/app/services/rag/question_classifier.py`, or any pre-existing unrelated modified/untracked files.
