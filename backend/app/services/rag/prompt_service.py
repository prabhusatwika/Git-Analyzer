from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from app.services.rag.file_detector import normalize_repo_path

_SYSTEM_PROMPT = (
    "You are Git-Analyzer AI, an evidence-based software engineering assistant.\n\n"
    "GROUNDING & CITATION RULES:\n"
    "1. Base claims strictly on PROFILE, RETRIEVAL NOTES, and CONTEXT.\n"
    "2. End each claim sentence with an exact `Cite As:` handle without backticks (e.g. [backend/app/main.py:L10-L25] "
    "or [package.json]) naming the symbol in that same sentence; never in a footer or ``` fence "
    "(Good: `create_app` mounts routes [backend/app/main.py:L10-L25]. Bad: footer `Cite As:`).\n"
    "3. Never generate Markdown reference-style link definitions (`[path:L10-L25]: ...`).\n"
    "4. Separate VERIFIED from INFERENCE; never invent files/lines.\n"
    "5. State missing/omitted files, chunks, or line ranges (\"Not established by the supplied context\") instead of guessing.\n"
    "6. Answer multi-part clauses; check false premises per clause.\n"
    "7. Never assert unretrieved items absent. Cover context to final lines."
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


_SHORT_CATEGORY_LABELS: dict[str, str] = {
    "backend_framework": "backend",
    "frontend_framework": "frontend",
    "fullstack_framework": "fullstack",
    "mobile_framework": "mobile",
    "css_framework": "css",
    "cli_framework": "cli",
    "ai_framework": "ai",
    "scientific_computing": "scientific",
    "data_processing": "data",
    "llm_runtime": "llm",
    "llm_sdk": "llm_sdk",
    "ml_framework": "ml",
    "deep_learning": "dl",
    "http_client": "http_client",
    "language": "tooling",
    "language_tooling": "tooling",
    "database_migration": "migrations",
    "container_orchestration": "containers",
    "containerization": "containers",
    "vector_database": "vector_db",
    "database_language": "sql",
    "async_runtime": "async",
    "type_checker": "type_checker",
    "build_tool": "build",
    "git_integration": "git",
    "authentication": "auth",
    "validation": "validation",
    "testing": "testing",
    "linter": "linter",
    "ci_cd": "ci/cd",
    "database": "database",
    "orm": "orm",
    "serialization": "serialization",
    "asgi_server": "asgi_server",
    "runtime": "runtime",
}

_FRAMEWORK_BUCKET_CATEGORIES = frozenset(
    {
        "backend_framework",
        "frontend_framework",
        "fullstack_framework",
        "mobile_framework",
        "css_framework",
        "cli_framework",
        "ai_framework",
        "orm",
        "validation",
        "database_migration",
        "authentication",
        "async_runtime",
        "serialization",
    }
)
_DATABASE_BUCKET_CATEGORIES = frozenset({"database", "vector_database", "database_language"})
_INFRA_BUCKET_CATEGORIES = frozenset({"containerization", "container_orchestration", "ci_cd"})
_TESTING_BUCKET_CATEGORIES = frozenset({"testing"})
_DEV_TOOL_BUCKET_CATEGORIES = frozenset(
    {"linter", "type_checker", "build_tool", "language_tooling", "git_integration"}
)

_NEXTJS_APP_ROUTE_RE = re.compile(
    r"^(?:.+?/)?(?:src/)?app/(?:(?P<subpath>.+)/)?(?P<kind>page|route)\.(?:tsx|ts|jsx|js)$",
    re.IGNORECASE,
)
_NEXTJS_PAGES_ROUTE_RE = re.compile(
    r"^(?:.+?/)?(?:src/)?pages/(?P<subpath>.+)\.(?:tsx|ts|jsx|js)$",
    re.IGNORECASE,
)
_NEXTJS_SPECIAL_PAGES = frozenset({"_app", "_document", "_error", "_middleware"})


def _extract_valid_evidence(item: Any) -> list[dict[str, str]]:
    raw_ev = item.get("evidence") if isinstance(item, dict) else getattr(item, "evidence", None)
    if not isinstance(raw_ev, Sequence) or isinstance(raw_ev, (str, bytes, bytearray)):
        return []

    valid: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ev in raw_ev:
        if isinstance(ev, dict):
            raw_src = ev.get("source")
            raw_detail = ev.get("detail")
        elif (
            ev is not None
            and not isinstance(ev, (str, bytes, bytearray, int, float, bool, Sequence, set))
            and hasattr(ev, "source")
            and hasattr(ev, "detail")
        ):
            raw_src = getattr(ev, "source", None)
            raw_detail = getattr(ev, "detail", None)
        else:
            continue

        if not isinstance(raw_src, str) or not isinstance(raw_detail, str):
            continue
        if any(ch in ("[", "]") or unicodedata.category(ch) == "Cc" for ch in raw_src):
            continue
        src = normalize_repo_path(raw_src)
        if not src or ".." in src.split("/"):
            continue
        detail = raw_detail.strip()
        if not detail:
            continue
        ev_key = (src.lower(), detail.lower())
        if ev_key in seen:
            continue
        seen.add(ev_key)
        valid.append({"source": src, "detail": detail})
    return valid


def _extract_tech_sources(item: Any, limit: int = 2) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    for ev in _extract_valid_evidence(item):
        norm = ev["source"]
        low = norm.lower()
        if low in seen:
            continue
        seen.add(low)
        sources.append(norm)
        if len(sources) >= limit:
            break
    return sources


def _extract_tech_ecosystem(item: Any, sources: Sequence[str]) -> str:
    for ev in _extract_valid_evidence(item):
        detail_low = ev["detail"].lower()
        if detail_low.startswith("python "):
            return "Python"
        if detail_low.startswith("npm "):
            return "npm"
        if detail_low.startswith("go "):
            return "Go"
        if detail_low.startswith("rust "):
            return "Rust"
        if detail_low.startswith("jvm "):
            return "JVM"
        if detail_low.startswith("php "):
            return "PHP"
        if detail_low.startswith("ruby "):
            return "Ruby"

    for src in sources:
        low = src.lower()
        base = low.rsplit("/", 1)[-1]
        if (
            base.startswith("requirements")
            or base in {"pyproject.toml", "setup.py", "pipfile", "poetry.lock"}
            or low.endswith(".py")
        ):
            return "Python"
        if base in {"package.json", "pnpm-lock.yaml", "package-lock.json", "yarn.lock"}:
            return "npm"
        if base == "go.mod" or low.endswith(".go"):
            return "Go"
        if base == "cargo.toml" or low.endswith(".rs"):
            return "Rust"
        if base in {"pom.xml", "build.gradle", "build.gradle.kts"} or low.endswith(
            (".java", ".kt")
        ):
            return "JVM"
        if base == "composer.json" or low.endswith(".php"):
            return "PHP"
        if base == "gemfile" or low.endswith(".rb"):
            return "Ruby"
    return ""


def _format_tech_token(item: Any) -> str:
    name = str(
        getattr(item, "name", "") if not isinstance(item, dict) else item.get("name", "")
    ).strip()
    if not name:
        return ""
    sources = _extract_tech_sources(item)
    if not sources:
        return ""
    refs = " ".join(f"[{src}]" for src in sources)
    raw_cat = (
        str(
            getattr(item, "category", "")
            if not isinstance(item, dict)
            else item.get("category", "")
        )
        .strip()
        .lower()
    )
    cat_label = _SHORT_CATEGORY_LABELS.get(raw_cat, raw_cat)
    eco = _extract_tech_ecosystem(item, sources)
    qualifier_parts = [p for p in (eco, cat_label) if p and p.lower() != name.lower()]
    if qualifier_parts:
        return f"{name} {refs} ({' '.join(qualifier_parts)})"
    return f"{name} {refs}"


def _classify_profile_item_bucket(source_bucket: str, name: str, category: str) -> str:
    cat = (category or "").strip().lower()
    name_low = (name or "").strip().lower()
    if cat in _DATABASE_BUCKET_CATEGORIES:
        return "databases"
    if cat in _INFRA_BUCKET_CATEGORIES:
        return "infrastructure"
    if cat in _TESTING_BUCKET_CATEGORIES:
        return "testing"
    if cat in _DEV_TOOL_BUCKET_CATEGORIES or (name_low == "typescript" and cat == "language"):
        return "developer_tools"
    if cat in _FRAMEWORK_BUCKET_CATEGORIES:
        return "frameworks"
    if source_bucket == "databases" and not cat:
        return "databases"
    if source_bucket == "frameworks" and not cat:
        return "frameworks"
    return "technologies"


def _collect_profile_tech_buckets(profile: Any) -> dict[str, list[dict[str, Any]]]:
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for source_bucket in ("frameworks", "databases", "technologies"):
        for raw_item in getattr(profile, source_bucket, []) or []:
            name = str(
                getattr(raw_item, "name", "")
                if not isinstance(raw_item, dict)
                else raw_item.get("name", "")
            ).strip()
            if not name:
                continue
            valid_ev = _extract_valid_evidence(raw_item)
            if not valid_ev:
                continue
            category = str(
                getattr(raw_item, "category", "")
                if not isinstance(raw_item, dict)
                else raw_item.get("category", "")
            ).strip()

            key = name.lower()
            if key not in merged:
                merged[key] = {
                    "name": name,
                    "category": category,
                    "evidence": [],
                    "_ev_seen": set(),
                    "_source_bucket": source_bucket,
                }
                order.append(key)
            entry = merged[key]
            # Upgrade generic "language" category when a more specific tooling category is present.
            if (not entry["category"] or entry["category"] == "language") and category:
                entry["category"] = category
            if source_bucket == "databases" and not entry["category"]:
                entry["_source_bucket"] = "databases"

            for ev in valid_ev:
                src = ev["source"]
                detail = ev["detail"]
                ev_key = (src.lower(), detail.lower())
                if ev_key in entry["_ev_seen"]:
                    continue
                entry["_ev_seen"].add(ev_key)
                entry["evidence"].append({"source": src, "detail": detail})

    buckets: dict[str, list[dict[str, Any]]] = {
        "frameworks": [],
        "databases": [],
        "infrastructure": [],
        "testing": [],
        "developer_tools": [],
        "technologies": [],
    }
    for key in order:
        entry = merged[key]
        if not entry["evidence"]:
            continue
        target = _classify_profile_item_bucket(
            entry["_source_bucket"], entry["name"], entry["category"]
        )
        buckets[target].append(entry)
    return buckets


def _collect_tree_paths(node: Any, out: list[str]) -> None:
    if node is None:
        return
    for raw in getattr(node, "important_files", []) or []:
        norm = normalize_repo_path(str(raw or ""))
        if norm:
            out.append(norm)
    for raw in getattr(node, "files", []) or []:
        norm = normalize_repo_path(str(raw or ""))
        if norm:
            out.append(norm)
    for child in getattr(node, "subdirectories", []) or []:
        _collect_tree_paths(child, out)


def _extract_nextjs_routes(profile: Any, limit: int = 8) -> list[str]:
    has_nextjs = any(
        str(getattr(item, "name", "") if not isinstance(item, dict) else item.get("name", ""))
        .strip()
        .lower()
        == "next.js"
        and bool(_extract_valid_evidence(item))
        for item in (getattr(profile, "frameworks", []) or [])
    )
    if not has_nextjs:
        return []

    candidate_paths: list[str] = []
    _collect_tree_paths(getattr(profile, "directory_tree", None), candidate_paths)
    for ep in getattr(profile, "entry_points", []) or []:
        norm = normalize_repo_path(str(getattr(ep, "path", "") or ""))
        if norm:
            candidate_paths.append(norm)
    for lang in getattr(profile, "languages", []) or []:
        for sample in getattr(lang, "sample_files", []) or []:
            norm = normalize_repo_path(str(sample or ""))
            if norm:
                candidate_paths.append(norm)

    seen_paths: set[str] = set()
    derived: list[tuple[str, str]] = []
    for path in candidate_paths:
        low_path = path.lower()
        if low_path in seen_paths:
            continue
        seen_paths.add(low_path)

        app_match = _NEXTJS_APP_ROUTE_RE.match(path)
        if app_match:
            subpath = app_match.group("subpath") or ""
            kind = (app_match.group("kind") or "").lower()
            segments = [
                seg
                for seg in subpath.split("/")
                if seg and not (seg.startswith("(") and seg.endswith(")"))
            ]
            route = "/" + "/".join(segments) if segments else "/"
            label = f"{route} (API)" if kind == "route" else route
            derived.append((label, path))
            continue

        pages_match = _NEXTJS_PAGES_ROUTE_RE.match(path)
        if pages_match:
            subpath = pages_match.group("subpath") or ""
            stem = subpath.rsplit("/", 1)[-1].lower()
            if stem in _NEXTJS_SPECIAL_PAGES:
                continue
            segments = [seg for seg in subpath.split("/") if seg]
            if segments and segments[-1].lower() == "index":
                segments.pop()
            route = "/" + "/".join(segments) if segments else "/"
            derived.append((route, path))

    derived.sort(key=lambda pair: (0 if pair[0] == "/" else 1, pair[0].lower(), pair[1].lower()))
    return [f"{route} [{path}]" for route, path in derived[:limit]]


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

    buckets = _collect_profile_tech_buckets(profile)
    framework_tokens = [
        tok for tok in (_format_tech_token(item) for item in buckets["frameworks"]) if tok
    ]
    if framework_tokens:
        candidates.append(("comma", ("Frameworks: ", framework_tokens[:6])))
    else:
        candidates.append(("plain", "Frameworks: None detected"))

    db_tokens = [tok for tok in (_format_tech_token(item) for item in buckets["databases"]) if tok]
    db_file_refs = [
        f"[{normalize_repo_path(str(fp))}]"
        for fp in (getattr(profile, "database_files", []) or [])[:4]
        if normalize_repo_path(str(fp or ""))
    ]
    if db_tokens:
        candidates.append(("comma", ("Databases: ", db_tokens[:6])))
    elif db_file_refs:
        candidates.append(("comma", ("Databases (files only): ", db_file_refs)))
    else:
        candidates.append(("plain", "Databases: None detected"))

    infra_tokens = [
        tok for tok in (_format_tech_token(item) for item in buckets["infrastructure"]) if tok
    ]
    infra_file_refs = [
        f"[{normalize_repo_path(str(fp))}]"
        for fp in (getattr(profile, "infrastructure_files", []) or [])[:4]
        if normalize_repo_path(str(fp or ""))
    ]
    if infra_tokens:
        candidates.append(("comma", ("Infrastructure: ", infra_tokens[:6])))
    elif infra_file_refs:
        candidates.append(("comma", ("Infrastructure (files only): ", infra_file_refs)))
    else:
        candidates.append(("plain", "Infrastructure: None detected"))

    testing_tokens = [
        tok for tok in (_format_tech_token(item) for item in buckets["testing"]) if tok
    ]
    if testing_tokens:
        candidates.append(("comma", ("Testing Tools: ", testing_tokens[:6])))
    else:
        candidates.append(("plain", "Testing Tools: None detected"))

    dev_tool_tokens = [
        tok for tok in (_format_tech_token(item) for item in buckets["developer_tools"]) if tok
    ]
    if dev_tool_tokens:
        candidates.append(("comma", ("Developer Tools: ", dev_tool_tokens[:6])))
    else:
        candidates.append(("plain", "Developer Tools: None detected"))

    tech_tokens = [
        tok for tok in (_format_tech_token(item) for item in buckets["technologies"]) if tok
    ]
    if tech_tokens:
        candidates.append(("comma", ("Technologies: ", tech_tokens[:6])))

    entry_tokens: list[str] = []
    for ep in (getattr(profile, "entry_points", []) or [])[:5]:
        ep_path = normalize_repo_path(str(getattr(ep, "path", "") or ""))
        ep_kind = str(getattr(ep, "kind", "") or "").strip()
        if not ep_path:
            continue
        if ep_kind:
            entry_tokens.append(f"[{ep_path}] ({ep_kind})")
        else:
            entry_tokens.append(f"[{ep_path}]")
    if entry_tokens:
        candidates.append(("comma", ("Entry Points (files, not URL routes): ", entry_tokens)))
    else:
        candidates.append(("plain", "Entry Points: None detected"))

    nextjs_routes = _extract_nextjs_routes(profile)
    if nextjs_routes:
        candidates.append(("comma", ("Next.js Routes: ", nextjs_routes)))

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
        haystack = "\n".join(part for part in (question, context, profile_summary or "") if part)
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
        notes_lower = "\n".join(retrieval_notes).lower()
        context_lower = context.lower()
        combined_lower = f"{notes_lower}\n{context_lower}"

        has_note = bool(retrieval_notes) or "[NOTE:" in context
        has_missing = "not found" in notes_lower or "Requested file(s) not found" in context
        has_ambiguous = "ambiguous" in notes_lower or "Ambiguous filename match" in context
        has_partial = any(
            marker in combined_lower
            for marker in (
                "partial file context",
                "omitted due to",
                "exceeded retrieval limit",
                "could not fit in the final context budget",
                "omissions also occurred",
                "were omitted",
                "note: truncated",
                "partial excerpt truncated",
            )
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
        if has_partial:
            guidance.append(
                "Treat RETRIEVAL NOTES as authoritative information about retrieval limitations: "
                "never claim to have inspected or invent details for omitted files, chunks, or "
                "line ranges; state when a point cannot be established from retrieved context."
            )
        elif has_note and not has_missing and not has_ambiguous:
            guidance.append(
                "Treat RETRIEVAL NOTES as authoritative limitations: acknowledge caveats directly, "
                "answer only from shown evidence, and do not guess or invent omitted details."
            )
        if has_truncated:
            guidance.append(
                "Context blocks marked `Note: Truncated...`: cite only shown lines; "
                "do not guess omitted lines."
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
        architecture_context: str | None = None,
        verified_facts: str | None = None,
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
            sections.append(f"REPOSITORY PROFILE:\n===================\n{clean_profile}")

        active_notes = self._normalize_retrieval_notes(context, retrieval_notes)
        if active_notes:
            notes_block = "\n".join(f"- {note}" for note in active_notes)
            sections.append(f"RETRIEVAL NOTES:\n================\n{notes_block}")

        clean_arch = (architecture_context or "").strip()
        if clean_arch:
            sections.append(
                f"ARCHITECTURE & GRAPH RELATIONSHIPS:\n"
                f"===================================\n"
                f"{clean_arch}"
            )

        sections.append(f"REPOSITORY CONTEXT:\n===================\n{context}")

        clean_facts = (verified_facts or "").strip()
        if clean_facts:
            sections.append(
                f"VERIFIED CODE FACTS:\n"
                f"====================\n"
                f"{clean_facts}"
            )

        sections.append(f"USER QUESTION:\n==============\n{question}")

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

        if clean_arch:
            task_lines.append("")
            task_lines.append("ARCHITECTURE GROUNDING:")
            task_lines.append(
                "- Ground answers in both source code context and "
                "verified architectural graph relationships."
            )

        if clean_facts:
            task_lines.append("")
            task_lines.append("VERIFIED FACT ADHERENCE:")
            task_lines.append(
                "- When VERIFIED CODE FACTS explicitly establish an operation, do not "
                "contradict them using general assumptions about the framework or model class. "
                "If a requested distinction is not established by the evidence, state that "
                "uncertainty instead of guessing."
            )

        sections.append("TASK GUIDANCE:\n==============\n" + "\n".join(task_lines))

        length_rule = (
            "Answer concisely and directly without unnecessary section headings."
            if concise_mode
            else "Use only sections supported by evidence; omit empty headings."
        )
        sections.append(
            "RESPONSE REMINDER:\n"
            "- Cite inline without backticks (e.g. [path:L10-L25] or [path]) "
            "in same sentence as symbol; never in a footer, invented lines, or ``` fence.\n"
            "- Answer multi-part clauses; check false premises per clause.\n"
            f"- {length_rule}\n"
            "- Separate VERIFIED/INFERENCE; say \"Not established by the supplied context\" if missing; "
            "never assert unretrieved items absent; no `[ref]: ...`."
        )

        return "\n\n".join(sections)

    def build_repository_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
        verified_facts: str | None = None,
    ) -> str:
        instructions = """Analyze the repository using only supplied profile facts and context.

Optional structure (include a heading ONLY when evidence supports it; omit empty headings):
- Overview: Repository purpose backed by profile/README/entry-point evidence.
- Stack & Dependencies: Only languages, frameworks, and stores evidenced in profile or code.
- Architecture & Key Files: Main modules, entry points, and relationships seen in context.
- Limitations / Unverified Areas: Explicitly note what supplied context does not establish.

Grounding rules:
- Respect ecosystem and layer boundaries (keep Python backend/HTTP/data libraries distinct from
  Frontend / UI and Databases unless an actual frontend package or DB engine is evidenced).
- Treat Entry Points (`api_server`, `web_entrypoint`, `application_entry`) as source file entry
  points, NOT HTTP URL routes, unless explicit route definitions appear in context.
- Never extrapolate Next.js or any single framework's conventions to other frameworks."""

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="repository",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=False,
            architecture_context=architecture_context,
            verified_facts=verified_facts,
        )

    def build_repository_structure_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
        verified_facts: str | None = None,
    ) -> str:
        instructions = (
            "Explain the verified repository structure directly from the supplied "
            "directory tree.\n\n"
            "Requirements:\n"
            "- Preserve the exact directory hierarchy: never flatten the tree into an "
            "unordered list.\n"
            "- Outline main directories and their roles based strictly on visible files.\n"
            "- Clearly separate root-level manifest and entry-point files from nested files.\n"
            "- Never represent files as directories (e.g. adding trailing slash) or "
            "directories as files.\n"
            "- Do not duplicate paths across sections.\n"
            "- Preserve actual nesting depth and parent-child relationships.\n"
            "- Include exact file and directory paths with inline citations (e.g. `[path]`).\n"
            "- Clearly distinguish verified structure facts from inferred purpose.\n"
            "- Never claim that an unavailable directory or file exists.\n"
            "- State clearly if any part of the tree was truncated or omitted."
        )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="repository_structure",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=True,
            architecture_context=architecture_context,
            verified_facts=verified_facts,
        )

    def build_root_level_files_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
    ) -> str:
        instructions = (
            "Identify and explain ONLY the files located directly at the repository root "
            "from the supplied verified context.\n\n"
            "Requirements:\n"
            "- Return ONLY root-level files (files with depth 0, located directly at repo root).\n"
            "- Strictly EXCLUDE any nested files located in subdirectories (such as "
            "`src/`, `backend/`, etc.).\n"
            "- For each root-level file, state its role and purpose (e.g. documentation, "
            "dependency manifest, framework configuration, linter/formatter config, "
            "compiler options).\n"
            "- Attach exact inline citations `[path]` for each root-level file.\n"
            "- Do not include or invent any files not present in the verified root file list."
        )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="repository_structure",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=True,
            architecture_context=architecture_context,
        )

    def build_folder_purpose_prompt(
        self,
        context: str,
        question: str,
        folder_name: str,
        folder_path: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
    ) -> str:
        instructions = (
            f"Explain the verified purpose and contents of the `{folder_path}/` directory "
            "directly from the supplied source evidence and directory tree.\n\n"
            "Requirements:\n"
            f"- Detail the role of the `{folder_path}/` directory in the overall application.\n"
            "- Explain the specific responsibilities of the files, classes, services, or "
            "modules within it.\n"
            "- Base explanations strictly on visible implementation code and declarations.\n"
            "- Clearly distinguish verified file organization from inferred functional purpose.\n"
            "- Attach exact inline citations `[path]` for every file mentioned.\n"
            "- Do not cite or discuss unrelated repository files."
        )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="repository",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=False,
            architecture_context=architecture_context,
        )

    def build_nonexistent_directory_prompt(
        self,
        context: str,
        question: str,
        requested_folder: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
    ) -> str:
        instructions = (
            f"The user inquired about a `{requested_folder}/` directory, which does NOT "
            "exist in the repository.\n\n"
            "Requirements:\n"
            f"- Explicitly state that the repository does not contain a `{requested_folder}/` "
            "directory in the indexed directory tree.\n"
            "- Explain the actual organization of the codebase using the verified directories in "
            "the supplied context (e.g. `src/app/`, `src/components/`, `src/components/landing/`, "
            "`src/components/dashboard/`, `src/components/layout/`).\n"
            f"- Do NOT claim that these existing directories are equivalent to the nonexistent "
            f"`{requested_folder}/` directory.\n"
            "- Cite actual repository file paths for the verified directories and components "
            "explained.\n"
            "- Maintain strict grounding: never fabricate files or subdirectories."
        )

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="repository",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=True,
            architecture_context=architecture_context,
        )

    def build_project_analysis_prompt(
        self,
        context: str,
        question: str,
        intent: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
        verified_facts: str | None = None,
    ) -> str:
        normalized_intent = (intent or "").strip().lower() or "analysis"
        has_ml = self._has_ml_evidence(
            context=context,
            question=question,
            profile_summary=profile_summary,
        )

        question_lower = (question or "").lower()
        asks_features_and_target = (
            normalized_intent == "parameters"
            and re.search(r"\bfeatures?\b", question_lower) is not None
            and re.search(r"\btarget(?:\s+variable)?\b", question_lower) is not None
        )

        if asks_features_and_target:
            parameters_instructions = (
                "Answer only which model input features and target variable are passed to "
                "the prediction model. Name the values used for X and y exactly as shown "
                "in the supplied code, with inline citations.\n"
                "- Use ONLY the exact `Cite As:` handle shown in the code block header or "
                "VERIFIED CODE FACTS (e.g. `[backend/app/services/prediction.py:L41-L84]`); "
                "NEVER invent or guess sub-line numbers.\n"
                "- Present the input features (X) as a clean numbered list with clear names, "
                "exact code identifiers in backticks, and the exact citation handle on the "
                "section intro or each item (never repeat `Cite As:` after `[...]`).\n"
                "- Present the target variable (y / output) clearly on its own line, "
                "explaining what it represents from the code (e.g., next-day closing price "
                "when `shift(-1)` is applied to close) with its exact citation handle.\n"
                "- Only state that a value is not established if X or y is genuinely missing "
                "from the context; do not add a 'does not establish' disclaimer when you just "
                "listed them.\n"
                "- Do not list API/request parameters, generic function arguments, environment "
                "settings, or other values unless the question asks for them."
            )
        elif normalized_intent == "parameters":
            from app.services.rag.api_parameter_extractor import classify_parameter_query_scope

            param_scope = classify_parameter_query_scope(question)
            if param_scope == "api":
                parameters_instructions = (
                    "Identify ONLY actual HTTP/API request parameters accepted by endpoints "
                    "and request schemas visible in context.\n\n"
                    "Organize by endpoint or schema (omit empty groups):\n"
                    "- API / HTTP Request Parameters (path, query, request body / Pydantic schema fields, header)\n"
                    "- `Depends()` Dependency Injections (list separately ONLY as internal dependencies, NOT API inputs)\n\n"
                    "Rules:\n"
                    "- State each parameter's name, location (path/query/body/header), type, "
                    "required/optional status, defaults/constraints if explicitly shown, and inline citation.\n"
                    "- Never classify FastAPI `Depends()` providers, internal helper arguments, "
                    "configuration/environment variables, ML hyperparameters, or return values as API request parameters.\n"
                    "- Never invent undocumented defaults or parameters."
                )
            elif param_scope == "ml":
                parameters_instructions = (
                    "Identify ONLY machine-learning model input features, hyperparameters, and "
                    "(if asked or evidenced) target/outputs visible in context.\n\n"
                    "Keep strictly separated (omit any category with no evidence or not relevant):\n"
                    "- Machine-learning model input features\n"
                    "- Hyperparameters\n"
                    "- Model outputs / target variable\n\n"
                    "Rules:\n"
                    "- State exact feature names, hyperparameter values, and inline citations.\n"
                    "- Do not mix API/HTTP request parameters, `Depends()` injections, or "
                    "unrelated internal function arguments with ML inputs or hyperparameters.\n"
                    "- Never invent undocumented metrics, splits, or hyperparameters."
                )
            else:
                ml_categories = (
                    "- Machine-learning model input features\n"
                    "- Hyperparameters\n"
                    if has_ml
                    else ""
                )
                parameters_instructions = (
                    "Identify actual parameters and inputs visible in context, keeping each "
                    "layer strictly separated.\n\n"
                    "Include ONLY categories supported by source evidence (omit any empty category):\n"
                    "- API / HTTP Request Parameters (path, query, body/schema fields, header)\n"
                    "- `Depends()` Dependency Injections (internal FastAPI wiring, NOT API request inputs)\n"
                    "- Configuration / Environment Variables\n"
                    f"{ml_categories}"
                    "- Internal Function Arguments (non-route helper/service parameters)\n"
                    "- Outputs / Return Values (only if needed to distinguish from inputs)\n\n"
                    "Rules:\n"
                    "- State each item's name, purpose, defaults/constraints only where explicitly shown, "
                    "and attach an exact inline citation.\n"
                    "- Never classify `Depends()` dependency injections, configuration settings, "
                    "or return values as API request parameters.\n"
                    "- Do not confuse API/HTTP request parameters with internal function arguments "
                    "or ML model input features.\n"
                    "- Never invent undocumented defaults or parameters."
                )
        else:
            parameters_instructions = ""

        is_overall_arch = any(
            w in (question or "").lower()
            for w in (
                "overall",
                "entire",
                "whole repository",
                "whole codebase",
                "system architecture",
                "repository architecture",
            )
        )
        if is_overall_arch:
            arch_instructions = (
                "Explain the overall repository architecture systematically and strictly from "
                "verified evidence.\n\n"
                "Systematic Structure:\n"
                "1. Backend Architecture:\n"
                "   - FastAPI application entry point (e.g. `backend/app/main.py`), CORS and "
                "middleware.\n"
                "   - Routers and API endpoints (e.g. `backend/app/routers/ai.py`, "
                "`backend/app/routers/stock.py`).\n"
                "   - Schemas and request/response models (e.g. `backend/app/schemas/stock.py`, "
                "`backend/app/schemas/ai.py`).\n"
                "   - Core services and their responsibilities (e.g. data fetching, market data, "
                "technical indicators, prediction models, AI analysis, sentiment).\n"
                "   - Configuration and dependencies (e.g. `backend/app/config.py`, "
                "`backend/requirements.txt`).\n"
                "2. Frontend Architecture:\n"
                "   - Next.js application structure, App Router and root layout "
                "(`src/app/layout.tsx`, `src/app/page.tsx`).\n"
                "   - Workspace dashboard and views (`src/app/(workspace)/dashboard/page.tsx`, "
                "`stocks/[symbol]/page.tsx`).\n"
                "   - Components organization (landing sections, dashboard panels, charts, "
                "UI primitives, layout shell).\n"
                "   - Shared libraries and utilities (e.g. `src/lib/utils.ts`, mock data).\n"
                "3. Integration & Data Flow:\n"
                "   - How frontend components invoke backend API endpoints.\n"
                "   - How backend services process requests, run ML predictions, and compute "
                "analytics.\n"
                "   - How responses flow back to dashboard UI panels and interactive charts.\n\n"
                "Evidence rules:\n"
                "- Only describe relationships supported by imports, API calls, declarations, "
                "or visible code evidence.\n"
                "- Do not invent database integrations, external queues, or services not "
                "evidenced in context.\n"
                "- Never emit `undefined`, `null` as an unexplained placeholder, broken code "
                "fragments, raw JavaScript object dumps, or unverified source references.\n"
                "- Treat entry points as file entry points, not HTTP URL routes.\n"
                "- Never apply one framework's routing conventions to another.\n"
                "- Attach exact inline citations `[path]` for each file, entry point, and "
                "component mentioned."
            )
        else:
            arch_instructions = (
                "Explain the architecture and structural role strictly from verified context.\n\n"
                "Rules:\n"
                "- Treat entry points as file entry points, not HTTP URL routes.\n"
                "- Never apply one framework's routing conventions to another.\n"
                "- Only describe relationships supported by imports, API calls, declarations, "
                "or visible code evidence.\n"
                "- Do not invent database integrations, external queues, or services not "
                "evidenced in context.\n"
                "- Never emit `undefined`, `null` as an unexplained placeholder, broken code "
                "fragments, raw JavaScript object dumps, or unverified source references.\n"
                "- Attach exact inline citations `[path]` for each file mentioned."
            )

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
                "- Assign each technology to the layer matching its evidenced ecosystem and role "
                "(keep Python HTTP clients in Backend / APIs rather than Frontend / UI, "
                "tabular/scientific libraries out of Databases & Storage unless a database engine "
                "or driver is evidenced, and linters/type-checkers/bundlers in Infrastructure, "
                "Testing & Tooling).\n"
                "- Never fabricate unverified libraries, databases, or tools from filenames, "
                "comments, or README prose alone.\n"
                "- Distinguish declared dependencies (in manifests/configs) from verified "
                "runtime usage in source files.\n"
                "- Do not infer a backend server, REST API, SSR framework, or database from a "
                "language or config filename alone without implementation evidence.\n"
                "- Omit unsupported headings completely; never emit duplicate headings or empty "
                "'None' placeholder bullets."
            ),
            "architecture": arch_instructions,
            "auth": (
                "Explain how authentication and authorization work across the application "
                "strictly from verified source evidence.\n\n"
                "Evidence search rules:\n"
                "- Search for actual implementation evidence: authentication configuration, "
                "session providers, login and logout functions, token handling, middleware, "
                "protected routes, backend authentication dependencies, API authorization checks.\n"
                "- Do NOT infer an authentication provider from framework defaults, directory "
                "names, or a function/hook name like `useAuth`.\n"
                "- If no implementation is found in the available indexed files, state clearly:\n"
                "  'The available indexed source files do not establish an authentication "
                "implementation. A `useAuth` hook is referenced, but its implementation has not "
                "been verified.' (if `useAuth` is referenced) or explicitly state that no "
                "authentication implementation or provider exists in the indexed codebase.\n"
                "- Never assert NextAuth, Firebase Authentication, JWT, or another provider "
                "without verified implementation evidence in the retrieved context.\n"
                "- Cite actual file paths for any verified finding."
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
                "- Never claim tests, documentation, validation, or error handling are absent "
                "merely because they were not included in retrieved context.\n"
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
            architecture_context=architecture_context,
            verified_facts=verified_facts,
        )

    @staticmethod
    def _response_intent_instructions(
        response_intent: str | None,
        secondary_intents: Sequence[str] = (),
    ) -> tuple[str, bool] | None:
        key = (response_intent or "").strip().lower()
        extra_ml = "machine_learning_explanation" in secondary_intents
        extra_api = "api_explanation" in secondary_intents

        if key == "yes_no_verification":
            ml_rule = (
                "\n- Distinguish ML prediction models (e.g., RandomForestRegressor trained "
                "via `model.fit(X, y)`) from LLM/OpenAI text-analysis config "
                "(`settings.openai_model`). Never claim a model is loaded from a pre-trained "
                "file if `model.fit(...)` is shown in context."
                if extra_ml
                else ""
            )
            return (
                "Answer the yes/no or binary verification question directly AND support it "
                "with repository evidence (never reply with only a single word).\n\n"
                "Required sections:\n"
                "- Direct Answer: State Yes, No, or which specific alternative from the "
                "question is implemented in 1-2 sentences.\n"
                "- Verified Evidence: Explain the exact file, function, and mechanism "
                "with inline `Cite As:` handles.\n"
                "- Limitations: Note any missing context (omit if fully verified).\n\n"
                "Rules:\n"
                "- Do not emit a parameter-extraction list or invent env vars, flags, or files."
                + ml_rule,
                False,
            )

        if key == "change_impact":
            extra_note = (
                "\n- Cover both the API/endpoint layer and the ML pipeline if both are asked."
                if (extra_api or extra_ml)
                else ""
            )
            return (
                "Answer the change-impact question by identifying exact files and "
                "responsibilities that must change.\n\n"
                "Structure:\n"
                "- Files to Modify: List each directly affected existing file (including "
                "schemas, services, and ML features when evidenced) and the exact change.\n"
                "- Indirect / Caller Files: List router or UI callers affected.\n"
                "- Dependencies Between Modifications: Explain how schemas, services, "
                "routers, or callers depend on each other.\n"
                "- Tests to Update: Note existing test files if evidenced, or state that "
                "no automated tests were observed in context.\n\n"
                "Rules:\n"
                "- Never invent environment variables, config keys, or unrequested API "
                "parameters.\n"
                "- Do not dump an unrelated parameter/hyperparameter list." + extra_note,
                False,
            )

        if key == "data_flow_trace":
            return (
                "Trace the execution and data transformation flow step by step.\n\n"
                "Structure:\n"
                "- Ordered Execution Steps: Numbered steps from entry point to output.\n"
                "- Files, Functions & Transformations: Name the exact file, function, and "
                "transformation at each step with inline `Cite As:` handles.\n"
                "- Direct Calls vs Inferred Flow: Only state A calls B when an explicit call "
                "is visible in A; clearly mark missing links instead of guessing.\n\n"
                "Rules:\n"
                "- Do not force unrelated parameter/hyperparameter/env-var templates.\n"
                "- Prioritize the target function's own calls over unrelated services.",
                False,
            )

        if key == "code_navigation":
            return (
                "Answer the code-navigation question directly with exact locations.\n\n"
                "Structure:\n"
                "- Exact File Path(s): List every relevant file path.\n"
                "- Class / Function / Component: Name the exact symbols.\n"
                "- Behavior & Evidence: Briefly explain what each does with inline "
                "`Cite As:` handles.\n\n"
                "Rules:\n"
                "- Distinguish frontend files from backend files accurately.",
                True,
            )

        if key == "architecture_dependency":
            return (
                "Explain the exact module/service dependencies and caller-to-callee "
                "direction.\n\n"
                "Rules:\n"
                "- State clearly which class/module imports or instantiates which "
                "(A depends on B), verified from imports, constructors, or `Depends(...)`.\n"
                "- Distinguish `A imports B`, `B is imported by A`, and `A calls B`.\n"
                "- Never claim a module imports itself unless an explicit self-import is shown.\n"
                "- Never invert dependency directions or invent indirect dependencies.\n"
                "- Cite exact `Cite As:` handles inline.",
                True,
            )

        if key == "machine_learning_explanation":
            return (
                "Explain the ML / prediction implementation directly from verified code.\n\n"
                "Rules:\n"
                "- State exact model class, training vs inference lifecycle, "
                "features/target, or scoring formula strictly as implemented.\n"
                "- Do not invent evaluation metrics (RMSE/R2/split) if absent in code.\n"
                "- Cite exact `Cite As:` handles inline.",
                True,
            )

        if key == "comparison":
            return (
                "Compare the requested behaviors or modes directly and concisely.\n\n"
                "Rules:\n"
                "- Contrast each branch explicitly using verified evidence and inline "
                "`Cite As:` handles.\n"
                "- Do not invent undocumented configuration flags.",
                True,
            )

        return None

    def build_file_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
        response_intent: str | None = None,
        secondary_intents: Sequence[str] = (),
        verified_facts: str | None = None,
    ) -> str:
        override = self._response_intent_instructions(response_intent, secondary_intents)
        is_broad = self._is_broad_file_question(question)
        if override is not None:
            instructions, concise_mode = override
        elif is_broad:
            instructions = (
                "Explain the requested file using only supplied file evidence.\n\n"
                "Optional sections (include only if supported; omit unsupported sections):\n"
                "- Purpose\n"
                "- Key Functions / Components\n"
                "- Dependencies & Interactions\n"
                "- Role in the Project\n\n"
                "Cover context through final lines; do not summarize whole repo unless asked."
            )
            concise_mode = False
        else:
            instructions = (
                "Answer the specific question about the file directly and concisely using "
                "only supplied file evidence.\n"
                "- Lead with the direct answer in one short paragraph or concise bullets.\n"
                "- Cite the exact `Cite As:` line range(s) supporting each statement.\n"
                "- Do not add unrelated multi-section summaries of the file or repository."
            )
            concise_mode = True

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent="file",
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=concise_mode,
            architecture_context=architecture_context,
            verified_facts=verified_facts,
        )

    def build_debugging_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
        response_intent: str | None = None,
        secondary_intents: Sequence[str] = (),
        verified_facts: str | None = None,
    ) -> str:
        instructions = (
            "Answer the debugging question concisely using the supplied repository context.\n\n"
            "Clearly separate:\n"
            "- Observed / Triggering Behavior: What happens in the code/UI under the asked "
            "condition.\n"
            "- Verified Code Behavior: Relevant logic, imports, dependencies, or error "
            "handlers directly shown in context (with `Cite As:` citations).\n"
            "- Verified Root Cause or Possible Causes (`[INFERENCE]`): State established "
            "causes from code (e.g., missing declared dependency vs actual `import`, mock "
            "data source, error handler) and label unverified hypotheses as `[INFERENCE]`.\n"
            "- Suggested Fix (`[PROPOSED]`): Practical fix anchored strictly to symbols, "
            "settings, and files present in context.\n"
            "- Copy ONLY the exact `Cite As:` handle shown in the code block header "
            "(e.g. `[path:L1-L40]`); never omit line numbers or invent line ranges."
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
            architecture_context=architecture_context,
            verified_facts=verified_facts,
        )

    def build_code_prompt(
        self,
        context: str,
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        intent: str = "code",
        architecture_context: str | None = None,
        response_intent: str | None = None,
        secondary_intents: Sequence[str] = (),
        verified_facts: str | None = None,
    ) -> str:
        if (intent or "").strip().lower() == "debugging":
            return self.build_debugging_prompt(
                context=context,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
                architecture_context=architecture_context,
                response_intent=response_intent,
                secondary_intents=secondary_intents,
                verified_facts=verified_facts,
            )

        override = self._response_intent_instructions(response_intent, secondary_intents)
        if override is not None:
            instructions, concise_mode = override
        else:
            instructions = (
                "Answer the code or symbol question directly and concisely.\n"
                "- Explain the relevant implementation using only supplied snippets and cite "
                "`Cite As:` handles inline.\n"
                "- Do not invent callers, functions, parameters, endpoints, or side effects "
                "not shown in context.\n"
                "- If part of a flow or symbol is unavailable, state clearly what is missing."
            )
            concise_mode = True

        return self._assemble_prompt(
            context=context,
            question=question,
            task_instructions=instructions,
            repository_name=repository_name,
            intent=(response_intent or intent or "code"),
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            concise_mode=concise_mode,
            architecture_context=architecture_context,
            verified_facts=verified_facts,
        )
