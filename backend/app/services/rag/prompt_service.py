from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from app.services.rag.file_detector import normalize_repo_path

_SYSTEM_PROMPT = (
    "You are Git-Analyzer AI, an evidence-based software engineering assistant.\n\n"
    "STRICT GROUNDING & CITATION RULES:\n"
    "1. Base every repository-specific claim strictly on the supplied "
    "REPOSITORY PROFILE, RETRIEVAL NOTES, and REPOSITORY CONTEXT.\n"
    "2. Copy exact `Cite As:` handles (for example `[backend/app/main.py:L10-L25]` "
    "or `[package.json]`) immediately after the claims they support. Never modify "
    "line ranges or invent file paths, symbols, functions, APIs, endpoints, or configs.\n"
    "3. Never generate Markdown reference-style link definitions "
    "(such as `[path:L10-L25]: ...`).\n"
    "4. Clearly separate VERIFIED facts from INFERENCE, general knowledge, "
    "or PROPOSED changes.\n"
    "5. If evidence is insufficient, or if RETRIEVAL NOTES or truncation notes "
    "report missing, ambiguous, or omitted lines/files, explicitly state that "
    "limitation instead of guessing."
)

_ML_EVIDENCE_RE = re.compile(
    r"(?:"
    r"\bscikit-learn\b|\bsklearn\b|\btensorflow\b|\bkeras\b|\bpytorch\b|\btorch\b|"
    r"\bxgboost\b|\blightgbm\b|\bcatboost\b|\bhyperparameters?\b|"
    r"\btrain_test_split\b|\bmodel\.fit\s*\(|\bmodel\.predict\s*\(|"
    r"\bprediction\s+model\b|\bmachine\s+learning\b|\bml\s+model\b|"
    r"\bfeature_columns\b|\bmodel_features\b|\bneural\s+network\b|"
    r"\bcross_val_score\b"
    r")",
    re.IGNORECASE,
)

_BROAD_FILE_PHRASE_RE = re.compile(
    r"(?:"
    r"\bexplain\b|\bsummarize\b|\bsummary\b|\boverview\b|\bdescribe\b|"
    r"\bwalk\s+through\b|\bstructure\s+of\b|\brole\s+of\b|\bpurpose\s+of\b|"
    r"\bcontents\s+of\b|\bwhat\s+does\b.{1,80}\bdo\b"
    r")",
    re.IGNORECASE,
)

_NARROW_FILE_CUES_RE = re.compile(
    r"(?:"
    r"\bwhat\s+(?:port|value|type|version|timeout|default|status|url|route|method|key)\b|"
    r"\bwhich\s+(?:port|setting|parameter|variable|constant|function|class|method|line)\b|"
    r"\bwhere\s+(?:is|are)\b|\bwhat\s+does\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:\(\))?\s+return\b|"
    r"\bline\s+\d+\b|[A-Za-z_][A-Za-z0-9_]*\s*\("
    r")",
    re.IGNORECASE,
)


def _extract_tech_sources(item: Any, limit: int = 3) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    for ev in getattr(item, "evidence", []) or []:
        raw_src = getattr(ev, "source", "") if not isinstance(ev, dict) else ev.get("source", "")
        norm = normalize_repo_path(str(raw_src or ""))
        if not norm:
            continue
        low = norm.lower()
        if low in seen:
            continue
        seen.add(low)
        sources.append(norm)
        if len(sources) >= limit:
            break
    return sources


def _format_tech_token(item: Any) -> str:
    name = str(
        getattr(item, "name", "") if not isinstance(item, dict) else item.get("name", "")
    ).strip()
    if not name:
        return ""
    sources = _extract_tech_sources(item)
    if not sources:
        return name
    refs = " ".join(f"[{src}]" for src in sources)
    return f"{name} {refs}"


def _fit_comma_line(prefix: str, items: Sequence[str], max_len: int) -> str | None:
    if max_len <= len(prefix):
        return None
    clean_items = [item for item in items if item]
    if not clean_items:
        return None
    kept: list[str] = []
    for idx, item in enumerate(clean_items):
        candidate_list = ", ".join([*kept, item])
        has_more = idx < len(clean_items) - 1
        suffix = ", ..." if has_more else ""
        trial = f"{prefix}{candidate_list}{suffix}"
        if len(trial) <= max_len:
            kept.append(item)
            continue
        # Retry without suffix only if no remaining items or checking exact boundary.
        exact_trial = f"{prefix}{candidate_list}"
        if not has_more and len(exact_trial) <= max_len:
            kept.append(item)
        break
    if not kept:
        return None
    if len(kept) < len(clean_items):
        with_ellipsis = f"{prefix}{', '.join(kept)}, ..."
        if len(with_ellipsis) <= max_len:
            return with_ellipsis
    return f"{prefix}{', '.join(kept)}"


def format_repository_profile_summary(profile: Any, max_chars: int = 1200) -> str:
    """
    Deterministically format high-signal verified facts from a `RepositoryProfile`
    with manifest/file citations (e.g. `[package.json]`, `[backend/requirements.txt]`),
    strictly bounded to `max_chars` without dumping directory trees or full dependency lists.
    """
    if profile is None or max_chars <= 0:
        return ""

    safe_max = int(max_chars)
    candidates: list[tuple[str, Sequence[str] | str]] = []

    repo_id = str(getattr(profile, "repository_id", "") or "").strip()
    repo_name = str(getattr(profile, "repository_name", "") or "").strip()
    display_repo = repo_id or repo_name
    stats = getattr(profile, "file_statistics", None)
    total_files = getattr(stats, "total_files", None) if stats is not None else None
    if display_repo:
        if isinstance(total_files, int) and not isinstance(total_files, bool) and total_files > 0:
            candidates.append(("plain", f"Repository: {display_repo} ({total_files} files)"))
        else:
            candidates.append(("plain", f"Repository: {display_repo}"))

    lang_items: list[str] = []
    for lang in (getattr(profile, "languages", []) or [])[:6]:
        lname = str(getattr(lang, "name", "") or "").strip()
        lcount = getattr(lang, "file_count", None)
        if not lname:
            continue
        if isinstance(lcount, int) and not isinstance(lcount, bool) and lcount > 0:
            lang_items.append(f"{lname} ({lcount} files)")
        else:
            lang_items.append(lname)
    if lang_items:
        candidates.append(("comma", ("Languages: ", lang_items)))

    pkg_managers = [
        str(pm).strip()
        for pm in (getattr(profile, "package_managers", []) or [])
        if str(pm).strip()
    ]
    if pkg_managers:
        candidates.append(("comma", ("Package Managers: ", pkg_managers)))

    framework_tokens = [
        tok
        for tok in (_format_tech_token(item) for item in (getattr(profile, "frameworks", []) or []))
        if tok
    ]
    if framework_tokens:
        candidates.append(("comma", ("Frameworks: ", framework_tokens)))

    db_tokens = [
        tok
        for tok in (_format_tech_token(item) for item in (getattr(profile, "databases", []) or []))
        if tok
    ]
    if db_tokens:
        candidates.append(("comma", ("Databases: ", db_tokens)))

    tech_tokens = [
        tok
        for tok in (
            _format_tech_token(item) for item in (getattr(profile, "technologies", []) or [])
        )
        if tok
    ]
    if tech_tokens:
        candidates.append(("comma", ("Technologies: ", tech_tokens)))

    entry_tokens: list[str] = []
    for ep in (getattr(profile, "entry_points", []) or [])[:5]:
        ep_path = normalize_repo_path(str(getattr(ep, "path", "") or ""))
        ep_kind = str(getattr(ep, "kind", "") or "").strip()
        if not ep_path:
            continue
        if ep_kind:
            entry_tokens.append(f"{ep_kind} [{ep_path}]")
        else:
            entry_tokens.append(f"[{ep_path}]")
    if entry_tokens:
        candidates.append(("comma", ("Entry Points: ", entry_tokens)))

    config_refs: list[str] = []
    seen_refs: set[str] = set()
    for attr in ("configuration_files", "infrastructure_files", "database_files"):
        for raw_fp in (getattr(profile, attr, []) or [])[:4]:
            norm = normalize_repo_path(str(raw_fp or ""))
            if norm and norm.lower() not in seen_refs:
                seen_refs.add(norm.lower())
                config_refs.append(f"[{norm}]")
                if len(config_refs) >= 6:
                    break
        if len(config_refs) >= 6:
            break
    if config_refs:
        candidates.append(("comma", ("Manifest & Config Files: ", config_refs)))

    readme = getattr(profile, "readme", None)
    if readme is not None:
        readme_path = normalize_repo_path(str(getattr(readme, "path", "") or ""))
        summary_raw = str(getattr(readme, "summary", "") or "").strip()
        title_raw = str(getattr(readme, "title", "") or "").strip()
        readme_body = re.sub(r"\s+", " ", summary_raw or title_raw).strip()
        if readme_body:
            prefix = f"README ([{readme_path}]): " if readme_path else "README: "
            candidates.append(("text", (prefix, readme_body)))

    lines: list[str] = []
    used = 0
    for kind, payload in candidates:
        sep = 1 if lines else 0
        avail = safe_max - used - sep
        if avail <= 0:
            break

        line: str | None = None
        if kind == "plain":
            raw_line = str(payload)
            if len(raw_line) <= avail:
                line = raw_line
            elif not lines and avail >= 12:
                line = raw_line[: avail - 3].rstrip() + "..."
        elif kind == "comma":
            prefix, items = payload  # type: ignore[misc]
            line = _fit_comma_line(prefix, items, avail)
        elif kind == "text":
            prefix, body = payload  # type: ignore[misc]
            if len(prefix) + len(body) <= avail:
                line = f"{prefix}{body}"
            elif avail > len(prefix) + 15:
                room = avail - len(prefix) - 3
                clipped = body[:room].rsplit(" ", 1)[0].strip() or body[:room].strip()
                if clipped:
                    line = f"{prefix}{clipped}..."

        if line and len(line) <= avail:
            lines.append(line)
            used += sep + len(line)

    rendered = "\n".join(lines)
    if len(rendered) > safe_max:
        return rendered[:safe_max]
    return rendered


class PromptService:
    SYSTEM_PROMPT = _SYSTEM_PROMPT

    def _has_ml_evidence(
        self,
        *,
        context: str,
        question: str,
        profile_summary: str | None = None,
    ) -> bool:
        haystack = "\n".join(
            part for part in (question, context, profile_summary or "") if part
        )
        return bool(_ML_EVIDENCE_RE.search(haystack))

    @staticmethod
    def _is_broad_file_question(question: str) -> bool:
        q = (question or "").strip()
        if not q:
            return True
        if _NARROW_FILE_CUES_RE.search(q):
            return False
        if _BROAD_FILE_PHRASE_RE.search(q):
            return True
        return False

    @staticmethod
    def _normalize_retrieval_notes(
        context: str,
        retrieval_notes: Sequence[str] | None,
    ) -> list[str]:
        if not retrieval_notes:
            return []
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in retrieval_notes:
            note = str(raw or "").strip()
            if not note or note in seen:
                continue
            # Avoid double-inserting if caller already embedded the note in `context`.
            if note in context:
                continue
            seen.add(note)
            cleaned.append(note)
        return cleaned

    def _collect_notice_guidance(
        self,
        *,
        context: str,
        retrieval_notes: Sequence[str],
    ) -> list[str]:
        guidance: list[str] = []
        has_note = bool(retrieval_notes) or "[NOTE:" in context
        has_missing = (
            any("not found" in note.lower() for note in retrieval_notes)
            or "Requested file(s) not found" in context
        )
        has_ambiguous = (
            any("ambiguous" in note.lower() for note in retrieval_notes)
            or "Ambiguous filename match" in context
        )
        has_truncated = "Note: Truncated" in context

        if has_note:
            if has_missing:
                guidance.append(
                    "Explicitly acknowledge any missing/unfound file listed in RETRIEVAL NOTES; "
                    "never claim to have inspected unavailable files or attribute retrieved code "
                    "from other files to the missing path."
                )
            if has_ambiguous:
                guidance.append(
                    "Explicitly acknowledge any ambiguous filename in RETRIEVAL NOTES, list the "
                    "candidate paths shown, and ask the user to clarify rather than silently "
                    "picking one file."
                )
            if not has_missing and not has_ambiguous:
                guidance.append(
                    "Acknowledge all caveats in RETRIEVAL NOTES directly instead of guessing."
                )
        if has_truncated:
            guidance.append(
                "One or more context blocks are marked `Note: Truncated...`; cite only lines "
                "actually shown and do not guess or make claims about omitted lines."
            )
        return guidance

    def _assemble_prompt(
        self,
        *,
        context: str,
        question: str,
        task_instructions: str,
        repository_name: str | None = None,
        intent: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        concise_mode: bool = False,
    ) -> str:
        sections: list[str] = []

        header_bits: list[str] = []
        if repository_name and repository_name.strip():
            header_bits.append(f"REPOSITORY: {repository_name.strip()}")
        if intent and intent.strip():
            header_bits.append(f"INTENT: {intent.strip().upper()}")
        if header_bits:
            sections.append("\n".join(header_bits))

        clean_profile = (profile_summary or "").strip()
        if clean_profile:
            sections.append(
                "REPOSITORY PROFILE:\n"
                "===================\n"
                f"{clean_profile}"
            )

        active_notes = self._normalize_retrieval_notes(context, retrieval_notes)
        if active_notes:
            notes_block = "\n".join(f"- {note}" for note in active_notes)
            sections.append(
                "RETRIEVAL NOTES:\n"
                "================\n"
                f"{notes_block}"
            )

        sections.append(
            "REPOSITORY CONTEXT:\n"
            "===================\n"
            f"{context}"
        )

        sections.append(
            "USER QUESTION:\n"
            "==============\n"
            f"{question}"
        )

        notice_guidance = self._collect_notice_guidance(
            context=context,
            retrieval_notes=active_notes,
        )
        task_lines = [task_instructions.strip()]
        if notice_guidance:
            task_lines.append("")
            task_lines.append("NOTICE & LIMITATION GUARDRAILS:")
            for item in notice_guidance:
                task_lines.append(f"- {item}")

        sections.append(
            "TASK GUIDANCE:\n"
            "==============\n"
            + "\n".join(task_lines)
        )

        length_rule = (
            "Answer concisely and directly without unnecessary section headings."
            if concise_mode
            else "Use only sections supported by evidence; omit empty or unsupported headings."
        )
        sections.append(
            "RESPONSE REMINDER:\n"
            "- Copy exact `Cite As:` handles (e.g. `[path:L10-L25]` or `[path]`) inline "
            "after each supported claim.\n"
            f"- {length_rule}\n"
            "- Distinguish VERIFIED code facts from INFERENCE or PROPOSED ideas; state "
            "\"Not established in the supplied repository context\" when evidence is missing.\n"
            "- Never add Markdown reference-link footnotes (`[ref]: ...`)."
        )

        return "\n\n".join(sections)

    def build_repository_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
    ) -> str:
        instructions = """Analyze the repository using only supplied profile facts and context.

Optional structure (include a heading ONLY when evidence supports it; omit empty headings):
- Overview: Repository purpose backed by profile/README/entry-point evidence.
- Stack & Dependencies: Only languages, frameworks, and stores evidenced in profile or code.
- Architecture & Key Files: Main modules, entry points, and relationships seen in context.
- Limitations / Unverified Areas: Explicitly note what supplied context does not establish."""

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="repository",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=False,
        )

    def build_project_analysis_prompt(
        self,
        context: str,
        question: str,
        intent: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
    ) -> str:
        normalized_intent = (intent or "").strip().lower() or "analysis"
        has_ml = self._has_ml_evidence(
            context=context,
            question=question,
            profile_summary=profile_summary,
        )

        if normalized_intent == "parameters":
            if has_ml:
                parameters_instructions = (
                    "Identify actual parameters and inputs visible in context.\n\n"
                    "Group into relevant categories (omit any category with no evidence):\n"
                    "- API / request parameters\n"
                    "- Function arguments\n"
                    "- Configuration / environment values\n"
                    "- Machine-learning model input features\n"
                    "- Hyperparameters\n"
                    "- Model outputs\n\n"
                    "Rules:\n"
                    "- State each item's name, purpose, defaults/constraints if explicitly "
                    "shown, and inline citation.\n"
                    "- Do not confuse API/request parameters with machine-learning model "
                    "input features.\n"
                    "- Never invent undocumented defaults or parameters."
                )
            else:
                parameters_instructions = (
                    "Identify actual parameters and configuration inputs visible in context.\n\n"
                    "Organize concisely into relevant groups supported by evidence "
                    "(omit any empty group):\n"
                    "- Configuration / environment parameters\n"
                    "- API / request inputs or schema fields\n"
                    "- Function / method arguments\n\n"
                    "Rules:\n"
                    "- State each item's name, purpose, and defaults/constraints only where "
                    "explicitly shown.\n"
                    "- Attach exact inline citations (`Cite As:` handles) to each item.\n"
                    "- Never invent undocumented defaults or parameters."
                )
        else:
            parameters_instructions = ""

        analysis_instructions = {
            "technology": (
                "Identify only technologies actually evidenced in the supplied profile and "
                "context.\n\n"
                "Optional categories (include ONLY categories supported by evidence; omit all "
                "others):\n"
                "- Languages\n"
                "- Frontend / UI\n"
                "- Backend / APIs\n"
                "- Databases & Storage\n"
                "- Authentication & Authorization\n"
                "- AI & Machine Learning\n"
                "- Infrastructure, Testing & Tooling\n\n"
                "Evidence rules:\n"
                "- Explain each technology's actual role and cite supporting manifest or code "
                "evidence.\n"
                "- Distinguish declared dependencies (in manifests/configs) from verified "
                "runtime usage in source files.\n"
                "- Do not infer a backend server, REST API, SSR framework, or database from a "
                "language or config filename alone without implementation evidence."
            ),
            "architecture": (
                "Explain the verified system architecture based strictly on supplied evidence.\n\n"
                "Cover only what evidence supports:\n"
                "- Main application components and entry points.\n"
                "- Component boundaries and data/execution flow.\n"
                "- Database, vector-store, or external service interactions.\n"
                "- Important dependencies.\n\n"
                "Rules:\n"
                "- Support each interaction with citations on the relevant files/spans.\n"
                "- Do not invent components, routes, or communication links; mark unretrieved "
                "links as not established."
            ),
            "disadvantages": (
                "Analyze technical disadvantages and risks grounded in the supplied context.\n\n"
                "Separate findings explicitly:\n"
                "- VERIFIED ISSUES: Problems directly demonstrated by supplied code/config.\n"
                "- POTENTIAL RISKS (`[INFERENCE]`): Plausible concerns inferred from visible "
                "code that require verification.\n"
                "- NOT ESTABLISHED: Areas the supplied context does not cover.\n\n"
                "Rules:\n"
                "- Cite supporting spans for every verified issue and explain technical impact "
                "and practical mitigation.\n"
                "- Never invent security flaws or claim tests/docs/validation are absent "
                "merely because they were not retrieved."
            ),
            "improvements": (
                "Recommend improvements grounded in the current implementation.\n\n"
                "Separate clearly:\n"
                "- Current Implementation (VERIFIED): Behavior and file/line span currently "
                "observed.\n"
                "- `[PROPOSED]` Improvements: Concrete change, expected benefit, implementation "
                "approach, and priority (High/Medium/Low).\n\n"
                "Rules:\n"
                "- Reference only existing files/symbols visible in context when proposing "
                "where changes apply.\n"
                "- Do not recommend libraries or safeguards as missing when context shows they "
                "already exist.\n"
                "- Avoid generic advice unrelated to the observed codebase."
            ),
            "features": (
                "Describe implemented features or propose extensions clearly according to the "
                "question.\n\n"
                "Rules:\n"
                "- Cite verified implementation evidence for every existing feature.\n"
                "- Label any new feature suggestion clearly as `[PROPOSED]`, noting which "
                "existing observed files/components it builds on.\n"
                "- Never present proposed features as already implemented."
            ),
            "parameters": parameters_instructions,
            "roadmap": (
                "Create a practical implementation roadmap grounded in the repository "
                "evidence.\n\n"
                "For each phase:\n"
                "- State Goal, target existing files/components (VERIFIED), `[PROPOSED]` "
                "tasks, dependencies, and expected outcome.\n"
                "- Prioritize necessary fixes based on observed repository needs before "
                "optional enhancements."
            ),
        }

        instructions = analysis_instructions.get(
            normalized_intent,
            "Analyze the supplied repository evidence directly, omitting any unsupported sections.",
        )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent=normalized_intent,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=False,
        )

    def build_file_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
    ) -> str:
        is_broad = self._is_broad_file_question(question)
        if is_broad:
            instructions = (
                "Explain the requested file using only evidence from the supplied file context.\n\n"
                "Optional sections (include ONLY sections supported by context; omit "
                "unsupported sections):\n"
                "- Purpose\n"
                "- Key Functions / Components\n"
                "- Dependencies & Interactions\n"
                "- Role in the Project\n\n"
                "Do not summarize the whole repository unless asked."
            )
        else:
            instructions = (
                "Answer the specific question about the file directly and concisely using "
                "only supplied file evidence.\n"
                "- Lead with the direct answer in one short paragraph or concise bullets.\n"
                "- Cite the exact `Cite As:` line range(s) supporting each statement.\n"
                "- Do not add unrelated multi-section summaries of the file or repository."
            )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="file",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=not is_broad,
        )

    def build_debugging_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
    ) -> str:
        instructions = (
            "Answer the debugging question concisely using the supplied repository context.\n\n"
            "Clearly separate:\n"
            "- Verified Code Behavior: Relevant logic/checks directly shown in context "
            "(with citations).\n"
            "- Possible Causes (`[INFERENCE]`): Likely failure conditions or edge cases "
            "inferred from the code (state what runtime info is missing).\n"
            "- Suggested Fix (`[PROPOSED]`): Practical fix anchored strictly to symbols, "
            "settings, and APIs present in context."
        )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="debugging",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=True,
        )

    def build_code_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        intent: str = "code",
    ) -> str:
        if (intent or "").strip().lower() == "debugging":
            return self.build_debugging_prompt(
                context=context,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
            )

        instructions = (
            "Answer the code or symbol question directly and concisely.\n"
            "- Explain the relevant implementation using only supplied snippets and cite "
            "`Cite As:` handles inline.\n"
            "- Do not invent callers, functions, parameters, endpoints, or side effects "
            "not shown in context.\n"
            "- If part of a flow or symbol is unavailable, state clearly what is missing."
        )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent=intent or "code",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=True,
        )
