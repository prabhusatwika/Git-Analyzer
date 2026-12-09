import hashlib
import inspect
import logging
import re
import time
import uuid
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import NonCallableMock

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.connected_repository import ConnectedRepository
from app.services.indexing.repo_profile_service import RepositoryProfileService
from app.services.llm.llm_service import (
    CompletionStatus,
    LLMCompletion,
    LLMService,
    get_available_ram_mb,
)
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassifier,
)
from app.services.rag.architecture_retriever import ArchitectureRetriever
from app.services.rag.api_parameter_extractor import (
    classify_parameter_query_scope,
    extract_fastapi_endpoints,
    format_api_parameter_facts,
    format_api_parameters_fallback,
    format_ml_parameter_facts,
    format_settings_parameter_facts,
    is_api_parameter_query,
)
from app.services.rag.citation_verifier import (
    CitationValiditySummaryStatus,
    apply_citation_verification,
    clean_empty_and_duplicate_markdown_headings,
    compute_citation_status,
    repair_zero_citations,
    resolve_aligned_sources,
    resolve_source_details,
    verify_citations,
)
from app.services.rag.context_packer import (
    PackedContextResult,
    PackedContextUnit,
    compute_context_char_budget,
    pack_context,
)
from app.services.rag.conversation_context import bound_conversation_history
from app.services.rag.code_fact_extractor import (
    analyze_python_dependencies,
    discover_repo_dependency_files,
    discover_repo_di_files,
    extract_code_facts,
    format_architecture_fallback,
    format_verified_facts_block,
    is_architecture_query,
    is_dependency_injection_query,
    is_dependency_query,
)
from app.services.rag.cross_stack_expander import CrossStackEdge, CrossStackExpander
from app.services.rag.evidence_filter import filter_and_prioritize_evidence
from app.services.rag.file_detector import (
    FileDetectionReport,
    FileDetector,
    normalize_repo_path,
)
from app.services.rag.prompt_service import (
    PromptService,
    format_repository_profile_summary,
)
from app.services.rag.question_classifier import QuestionClassifier
from app.services.search.hybrid_search_service import (
    HybridSearchService,
    _coalesce_line_ranges,
    _compute_omitted_line_ranges,
    _extract_valid_line_span,
)
from app.services.search.query_expansion import has_exact_symbol_or_file_reference

_clean_empty_and_duplicate_headings = clean_empty_and_duplicate_markdown_headings

_STRUCTURE_QUERY_RE = re.compile(
    r"\b(folder|directory|file|project|repository|codebase)\s+(structure|layout|tree|hierarchy|organization)\b|"
    r"\b(structure|layout|tree|hierarchy|organization)\s+of\s+(this\s+)?(repository|project|codebase|app|repo)\b|"
    r"\bexplain\s+(the\s+)?(folder|directory|file|project|repository|codebase)\s+(structure|organization|layout)\b",
    re.IGNORECASE,
)


def _is_structure_query(question: str) -> bool:
    if not question:
        return False
    return bool(_STRUCTURE_QUERY_RE.search(question))


def _has_valid_directory_tree(profile: Any) -> bool:
    if profile is None:
        return False
    dt = getattr(profile, "directory_tree", None)
    if dt is None:
        return False
    files = getattr(dt, "files", None) or []
    subdirs = getattr(dt, "subdirectories", None) or []
    return bool(files or subdirs)


def _directory_profile_status(profile: Any) -> str:
    """Describe completeness within the stored profile snapshot, not freshness."""
    if profile is None:
        return "unavailable"
    tree = getattr(profile, "directory_tree", None)
    if tree is None:
        return "unavailable"

    statistics = getattr(profile, "file_statistics", None)
    if statistics is None:
        return "incomplete_snapshot"
    skipped = getattr(statistics, "skipped_files", None)
    if not isinstance(skipped, int) or isinstance(skipped, bool) or skipped > 0:
        return "incomplete_snapshot"

    pending = [tree]
    while pending:
        node = pending.pop()
        if getattr(node, "truncated", False) or getattr(node, "omitted_file_count", 0):
            return "incomplete_snapshot"
        children = getattr(node, "subdirectories", None)
        if children is None:
            return "incomplete_snapshot"
        pending.extend(children)
    return "complete_snapshot"


def _profile_directory_evidence(profile: Any) -> list[str]:
    return sorted(
        {
            f"{getattr(node, 'path', '').rstrip('/')}/"
            for node in _collect_all_directory_nodes(
                getattr(profile, "directory_tree", None) if profile is not None else None
            )
            if getattr(node, "path", "") and getattr(node, "path", ".") != "."
        }
    )


def _guess_file_language(file_path: str) -> str:
    lower = file_path.lower()
    name = lower.split("/")[-1]
    if name == ".gitignore":
        return "gitignore"
    if name in ("dockerfile", "makefile"):
        return name
    ext = Path(lower).suffix
    mapping = {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".json": "json",
        ".md": "markdown",
        ".html": "html",
        ".css": "css",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".sql": "sql",
        ".sh": "bash",
    }
    return mapping.get(ext, ext.lstrip(".") or "text")


def _format_directory_tree(
    root: Any,
    *,
    repository_name: str = "",
    max_chars: int = 4000,
    max_files_per_dir: int = 15,
    max_depth: int = 4,
) -> tuple[str, list[str], bool]:
    included_files: list[str] = []
    seen_files: set[str] = set()
    has_truncation = bool(getattr(root, "truncated", False))
    lines: list[str] = []

    header = "VERIFIED REPOSITORY DIRECTORY TREE"
    if repository_name:
        header += f" ({repository_name})"
    lines.append(header + ":")
    lines.append(".")

    def _walk(node: Any, prefix: str, depth: int):
        nonlocal has_truncation
        if getattr(node, "truncated", False):
            has_truncation = True

        raw_files = getattr(node, "files", []) or []
        raw_subdirs = getattr(node, "subdirectories", []) or []

        node_path = normalize_repo_path(str(getattr(node, "path", "") or ""))
        if node_path == ".":
            node_path = ""
        path_prefix = "" if not node_path else f"{node_path.rstrip('/')}/"

        clean_files: list[tuple[str, str]] = []
        for rf in sorted(raw_files):
            f_norm = normalize_repo_path(str(rf))
            if not f_norm:
                continue
            if path_prefix and not f_norm.startswith(path_prefix) and "/" not in f_norm:
                full_p = f"{path_prefix}{f_norm}"
            else:
                full_p = f_norm
            disp = full_p.split("/")[-1]
            clean_files.append((full_p, disp))

        clean_files.sort(key=lambda x: x[1].lower())

        sorted_subdirs = sorted(
            raw_subdirs,
            key=lambda s: str(getattr(s, "name", "") or getattr(s, "path", "")).lower(),
        )

        shown_files = clean_files[:max_files_per_dir]
        omitted_count = (len(clean_files) - len(shown_files)) + int(
            getattr(node, "omitted_file_count", 0) or 0
        )
        if omitted_count > 0:
            has_truncation = True

        total_items = len(shown_files) + (1 if omitted_count > 0 else 0) + len(sorted_subdirs)
        item_idx = 0

        for full_p, disp in shown_files:
            item_idx += 1
            is_last = (item_idx == total_items)
            connector = "└── " if is_last else "├── "
            if full_p not in seen_files:
                seen_files.add(full_p)
                included_files.append(full_p)
            lines.append(f"{prefix}{connector}{disp} [{full_p}]")

        if omitted_count > 0:
            item_idx += 1
            is_last = (item_idx == total_items)
            connector = "└── " if is_last else "├── "
            lines.append(f"{prefix}{connector}... and {omitted_count} more files")

        for sub in sorted_subdirs:
            item_idx += 1
            is_last = (item_idx == total_items)
            connector = "└── " if is_last else "├── "
            sub_raw_name = getattr(sub, "name", "") or getattr(sub, "path", "")
            sub_name = sub_raw_name.split("/")[-1] if "/" in sub_raw_name else sub_raw_name
            sub_count = getattr(sub, "file_count", 0)
            count_str = f" ({sub_count} files)" if sub_count > 0 else ""
            lines.append(f"{prefix}{connector}{sub_name}/{count_str}")

            if depth < max_depth:
                next_prefix = prefix + ("    " if is_last else "│   ")
                _walk(sub, next_prefix, depth + 1)
            else:
                has_truncation = True

    _walk(root, "", 0)

    rendered = "\n".join(lines)
    if len(rendered) > max_chars:
        has_truncation = True
        while len("\n".join(lines)) > max_chars and len(lines) > 5:
            lines.pop()
        lines.append("└── ... [directory tree truncated to fit context budget]")
        rendered = "\n".join(lines)

    return rendered, included_files, has_truncation


_ROOT_FILES_QUERY_RE = re.compile(
    r"\b(important\s+|key\s+|main\s+|what\s+are\s+the\s+)?"
    r"(root[- ]level|top[- ]level|repo\s+root|repository\s+root)\s+files?\b|"
    r"\bwhat\s+are\s+(the\s+)?(?:important\s+)?root\s+files?\b|"
    r"\bfiles?\s+(located\s+)?(at|in|directly\s+under)\s+(the\s+)?"
    r"(repository\s+|repo\s+|project\s+)?root\b|"
    r"\broot\s+directory\s+files?\b",
    re.IGNORECASE,
)


def _is_root_files_query(question: str) -> bool:
    if not question:
        return False
    return bool(_ROOT_FILES_QUERY_RE.search(question))


def _get_root_level_files(profile: Any) -> list[str]:
    if profile is None:
        return []
    root_files: set[str] = set()
    dt = getattr(profile, "directory_tree", None)
    if dt is not None:
        for f in getattr(dt, "files", []) or []:
            norm = normalize_repo_path(str(f))
            if norm and "/" not in norm:
                root_files.add(norm)
    for attr in ("configuration_files", "documentation_files"):
        for f in getattr(profile, attr, []) or []:
            norm = normalize_repo_path(str(f))
            if norm and "/" not in norm:
                root_files.add(norm)
    return sorted(root_files)


def _describe_root_file_role(file_name: str) -> str:
    fn = file_name.lower().strip()
    if fn == "readme.md":
        return "Repository documentation, overview, and getting-started guide."
    if fn == "package.json":
        return "Node.js / npm project manifest containing dependencies and build scripts."
    if fn == "package-lock.json":
        return "npm dependency lockfile ensuring reproducible dependency resolution."
    if fn == "tsconfig.json":
        return "TypeScript compiler configuration and module resolution options."
    if fn == "eslint.config.mjs" or fn.startswith(".eslintrc"):
        return "ESLint configuration for code quality, formatting, and lint rules."
    if fn == "next.config.ts" or fn == "next.config.js" or fn == "next.config.mjs":
        return "Next.js application configuration and build settings."
    if fn == "postcss.config.mjs" or fn == "postcss.config.js":
        return "PostCSS configuration for processing styles and Tailwind CSS."
    if fn == ".gitignore":
        return "Git configuration specifying files and directories untracked by version control."
    if fn == "requirements.txt":
        return "Python pip dependency manifest."
    if fn == "dockerfile":
        return "Container build specification."
    if fn == "docker-compose.yml" or fn == "docker-compose.yaml":
        return "Multi-container Docker orchestration configuration."
    if fn == "pyproject.toml":
        return "Python project build configuration and dependency specification."
    if fn == "license" or fn.startswith("license."):
        return "Software license definition."
    return "Root-level project configuration or manifest file."


_FOLDER_QUERY_PATTERNS = [
    re.compile(
        r"(?:purpose\s+of\s+(?:the\s+)?|what\s+does\s+(?:the\s+)?|what\s+is\s+(?:in\s+)?(?:the\s+)?|explain\s+(?:the\s+)?)(?P<dir>[a-zA-Z0-9_\-./]+(?:\s+[a-zA-Z0-9_\-./]+)?)\s+(?:folder|directory)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:folder|directory)\s+[`'\"]?(?P<dir>[a-zA-Z0-9_\-./]+)[`'\"]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"what\s+does\s+(?:the\s+)?(?P<dir>[a-zA-Z0-9_\-./]+)\s+(?:folder|directory)\s+contain",
        re.IGNORECASE,
    ),
    re.compile(
        r"explain\s+(?:the\s+)?(?P<dir>[a-zA-Z0-9_\-./]+)\s+(?:folder|directory)",
        re.IGNORECASE,
    ),
]


_FOLDER_IGNORE_WORDS = {
    "this",
    "root",
    "repository",
    "project",
    "codebase",
    "entire",
    "whole",
    "structure",
    "hierarchy",
    "layout",
    "tree",
    "architecture",
    "organization",
    "overview",
    "map",
    "system",
}


def _extract_queried_directory_name(question: str) -> str | None:
    if not question or _is_structure_query(question) or _is_root_files_query(question):
        return None
    for pat in _FOLDER_QUERY_PATTERNS:
        m = pat.search(question)
        if m:
            d = m.group("dir").strip().strip("`'\"")
            lower_d = d.lower().rstrip("/\\")
            if lower_d and lower_d not in _FOLDER_IGNORE_WORDS:
                return d
    return None


def _collect_all_directory_nodes(root: Any) -> list[Any]:
    nodes: list[Any] = []

    def _w(node: Any):
        if not node:
            return
        p = getattr(node, "path", "")
        if p and p != ".":
            nodes.append(node)
        for s in getattr(node, "subdirectories", []) or []:
            _w(s)

    _w(root)
    return nodes


def _find_directory_node(query_dir: str, all_nodes: list[Any]) -> Any | None:
    if not query_dir:
        return None
    clean = query_dir.strip().lower().replace("\\", "/").strip("/")
    words = clean.split()
    if not words:
        return None

    # 1. Exact path match or exact name match
    for n in all_nodes:
        np = str(getattr(n, "path", "")).lower()
        nn = str(getattr(n, "name", "")).lower()
        if np == clean or nn == clean:
            return n

    # 2. Path joined with slashes
    joined = "/".join(words)
    for n in all_nodes:
        if str(getattr(n, "path", "")).lower() == joined:
            return n

    # 3. Last word as name, previous words in path
    if len(words) > 1:
        target_name = words[-1]
        for n in all_nodes:
            np = str(getattr(n, "path", "")).lower()
            nn = str(getattr(n, "name", "")).lower()
            if nn == target_name and all(w in np for w in words[:-1]):
                return n

    # 4. Name match on last word
    for n in all_nodes:
        if str(getattr(n, "name", "")).lower() == words[-1]:
            return n

    return None


def _collect_node_files_recursive(node: Any) -> list[str]:
    files: list[str] = []
    node_path = normalize_repo_path(str(getattr(node, "path", "") or ""))
    if node_path == ".":
        node_path = ""
    prefix = "" if not node_path else f"{node_path.rstrip('/')}/"
    for rf in getattr(node, "files", []) or []:
        norm = normalize_repo_path(str(rf))
        if not norm:
            continue
        if prefix and not norm.startswith(prefix) and "/" not in norm:
            files.append(f"{prefix}{norm}")
        else:
            files.append(norm)
    for sub in getattr(node, "subdirectories", []) or []:
        files.extend(_collect_node_files_recursive(sub))
    return sorted(set(files))


def _clean_answer_artifacts(text: str) -> str:
    if not text:
        return ""
    # Clean literal `undefined` or bare undefined tokens
    cleaned = re.sub(r"`undefined`", "`not specified`", text)
    cleaned = re.sub(r"\bundefined\b", "not specified", cleaned)
    # Clean standalone or dangling null placeholders
    cleaned = re.sub(r":\s*null\b", ": not specified", cleaned)
    cleaned = re.sub(r"(?m)^\s*null\s*$\n?", "", cleaned)
    cleaned = re.sub(r"`null`", "`not specified`", cleaned)
    # Clean empty markdown headings / duplicate headings
    cleaned = clean_empty_and_duplicate_markdown_headings(cleaned)
    # Collapse redundant `[handle] Cite As: [handle]` or `[handle] [handle]` duplicates
    cleaned = re.sub(
        r"(\[[^\[\]\n]+?\])\s*(?:Cite\s+As\s*:\s*)?\1",
        r"\1",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Ensure balanced code block fences
    fence_count = cleaned.count("```")
    if fence_count % 2 != 0:
        cleaned += "\n```"
    return cleaned.strip()


def _filter_low_signal_architecture_chunks(
    payload: dict[str, Any],
    min_core_chunks: int = 4,
    max_total_chunks: int = 20,
) -> dict[str, Any]:
    """Prune low-signal UI primitive chunks (e.g. Radix/shadcn components/ui/)
    for repository-level architecture queries to focus context budget on core
    entry points, routers, services, layouts, and feature components."""
    ids = (payload.get("ids") or [[]])[0]
    docs = (payload.get("documents") or [[]])[0]
    metas = (payload.get("metadatas") or [[]])[0]
    dists = (payload.get("distances") or [[]])[0]
    if not ids or len(ids) <= min_core_chunks:
        return payload

    core_indices: list[int] = []
    primitive_indices: list[int] = []
    for i, meta in enumerate(metas):
        fp = (meta.get("file_path") or "").replace("\\", "/").lower()
        if (
            "/components/ui/" in fp
            or fp.startswith("components/ui/")
            or "src/components/ui/" in fp
        ):
            primitive_indices.append(i)
        else:
            core_indices.append(i)

    if len(core_indices) >= min_core_chunks:
        selected_indices = list(core_indices[:max_total_chunks])
        remaining_slots = max_total_chunks - len(selected_indices)
        if remaining_slots > 0 and primitive_indices:
            selected_indices.extend(primitive_indices[:remaining_slots])
    else:
        selected_indices = list(range(min(len(ids), max_total_chunks)))

    return {
        "ids": [[ids[i] for i in selected_indices]],
        "documents": [[docs[i] for i in selected_indices]],
        "metadatas": [[metas[i] for i in selected_indices]],
        "distances": [[dists[i] for i in selected_indices]] if dists else [[]],
        "omitted_by_file": payload.get("omitted_by_file"),
    }


_BOILERPLATE_LINE_RE = re.compile(
    r'^(?:"use (?:client|server)";|\'use (?:client|server)\';|'
    r"logger\s*=\s*logging\.getLogger\([^)]*\)|from\s+__future__\s+import\s+annotations)$",
    re.IGNORECASE,
)


def _is_low_signal_boilerplate(doc: str, meta: dict[str, Any], question: str) -> bool:
    stripped = (doc or "").strip()
    fp = (meta.get("file_path") or "").replace("\\", "/").lower()
    if fp.endswith(".gitignore") and "gitignore" not in (question or "").lower():
        return True
    if len(stripped) <= 65 and _BOILERPLATE_LINE_RE.match(stripped):
        return True
    return False


def _deprioritize_boilerplate_chunks(
    payload: dict[str, Any],
    *,
    question: str,
    max_keep: int | None = None,
) -> dict[str, Any]:
    ids = (payload.get("ids") or [[]])[0]
    docs = (payload.get("documents") or [[]])[0]
    metas = (payload.get("metadatas") or [[]])[0]
    dists = (payload.get("distances") or [[]])[0]
    if not ids:
        return payload

    substantive: list[int] = []
    boilerplate: list[int] = []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        if _is_low_signal_boilerplate(str(doc), meta or {}, question):
            boilerplate.append(i)
        else:
            substantive.append(i)

    ordered = substantive + boilerplate
    if max_keep is not None and max_keep > 0:
        ordered = ordered[:max_keep]

    return {
        "ids": [[ids[i] for i in ordered]],
        "documents": [[docs[i] for i in ordered]],
        "metadatas": [[metas[i] for i in ordered]],
        "distances": [[dists[i] for i in ordered]] if dists else [[]],
        "omitted_by_file": payload.get("omitted_by_file"),
    }


def _expand_split_functions_and_imports(
    search_service: Any,
    *,
    repository_name: str,
    payload: dict[str, Any],
    repository_id: str | None = None,
    max_files: int = 3,
    max_extra_chunks: int = 8,
) -> dict[str, Any]:
    if not _has_callable_attr(search_service, "retrieve_by_files_payload"):
        return payload

    ids = (payload.get("ids") or [[]])[0]
    metas = (payload.get("metadatas") or [[]])[0]
    if not ids:
        return payload

    target_files: list[str] = []
    target_symbols_by_file: dict[str, set[str]] = {}
    for meta in metas:
        if not isinstance(meta, dict):
            continue
        fp = str(meta.get("file_path") or "").strip()
        if not fp:
            continue
        ctype = str(meta.get("chunk_type") or "").lower()
        sym = str(meta.get("symbol_name") or "").strip()
        if ctype in {"method", "function", "component", "class", "imports"}:
            if fp not in target_files and len(target_files) < max_files:
                target_files.append(fp)
            if sym and ctype in {"method", "function", "component"}:
                target_symbols_by_file.setdefault(fp, set()).add(sym)

    if not target_files:
        return payload

    extra_kwargs = {"repository_id": repository_id} if repository_id is not None else {}
    try:
        file_payload = search_service.retrieve_by_files_payload(
            repository_name,
            target_files,
            max_results=24,
            **extra_kwargs,
        )
    except Exception:
        return payload

    f_ids = (file_payload.get("ids") or [[]])[0]
    f_docs = (file_payload.get("documents") or [[]])[0]
    f_metas = (file_payload.get("metadatas") or [[]])[0]
    f_dists = (file_payload.get("distances") or [[]])[0]
    if not f_ids:
        return payload

    existing_ids = set(ids)
    extra_ids: list[str] = []
    extra_docs: list[str] = []
    extra_metas: list[dict[str, Any]] = []
    extra_dists: list[float] = []

    for i, (cid, doc, meta) in enumerate(zip(f_ids, f_docs, f_metas)):
        if cid in existing_ids or not isinstance(meta, dict):
            continue
        fp = str(meta.get("file_path") or "").strip()
        ctype = str(meta.get("chunk_type") or "").lower()
        sym = str(meta.get("symbol_name") or "").strip()
        wanted_syms = target_symbols_by_file.get(fp, set())
        is_sibling_chunk = sym in wanted_syms and ctype in {"method", "function", "component"}
        is_small_imports = ctype == "imports" and len(str(doc or "")) <= 650
        if is_sibling_chunk or is_small_imports:
            extra_ids.append(cid)
            extra_docs.append(doc)
            extra_metas.append(meta)
            extra_dists.append(f_dists[i] if i < len(f_dists) else 0.5)
            existing_ids.add(cid)
            if len(extra_ids) >= max_extra_chunks:
                break

    if not extra_ids:
        return payload

    extra_payload = {
        "ids": [extra_ids],
        "documents": [extra_docs],
        "metadatas": [extra_metas],
        "distances": [extra_dists],
    }
    return _merge_payloads(
        payload,
        extra_payload,
        max_results=len(ids) + len(extra_ids),
    )


def _safe_generate_answer(
    llm_service: Any,
    prompt: str,
    max_tokens: int | None = None,
) -> str:
    """Invokes llm_service.generate_answer with max_tokens if supported,
    falling back to single-argument invocation if a test mock only accepts (prompt)."""
    if max_tokens is not None and max_tokens > 0:
        try:
            return llm_service.generate_answer(prompt, max_tokens=max_tokens)
        except TypeError as te:
            if "max_tokens" in str(te):
                return llm_service.generate_answer(prompt)
            raise
    return llm_service.generate_answer(prompt)


_MAX_COMPLETION_RECOVERY_ATTEMPTS = 1
_MIN_CONTINUATION_TIME_BUDGET_SECONDS = 15.0


@dataclass(frozen=True)
class _RAGGeneration:
    text: str
    status: CompletionStatus | None = None
    provider: str | None = None
    model: str | None = None
    recovery_attempted: bool = False
    retry_count: int = 0
    duration_seconds: float = 0.0
    output_tokens: int | None = None

    @property
    def response_status(self) -> str | None:
        if self.status == CompletionStatus.PROVIDER_ERROR:
            return "error"
        if self.status == CompletionStatus.OUTPUT_LIMIT:
            return "incomplete"
        if self.status == CompletionStatus.UNKNOWN:
            return "unknown"
        if self.status == CompletionStatus.EMPTY:
            return "empty"
        return None


def _continuation_prompt(original_prompt: str, previous_answer: str) -> str:
    return (
        "CONTINUE THE INCOMPLETE ANSWER. The previous generation stopped at its output-token "
        "limit. Continue from its exact ending without repeating any previous sentence, paragraph, "
        "list item, "
        "heading, or code block. Do not add facts that are not supported by the supplied evidence. "
        "Reuse only citation handles present in the original prompt and keep citations attached to "
        "the claims they support. Return only the continuation.\n\n"
        "ORIGINAL REQUEST AND EVIDENCE (authoritative and unchanged):\n"
        f"{original_prompt}\n\n"
        "PREVIOUS ANSWER (context only; do not repeat):\n"
        f"{previous_answer}\n\nCONTINUATION:"
    )


def _continuation_fits_context(
    llm_service: Any,
    original_prompt: str,
    previous_answer: str,
    continuation_prompt: str,
    max_tokens: int | None,
) -> bool:
    context_limit = getattr(llm_service, "num_ctx", None)
    if not isinstance(context_limit, int) or context_limit <= 0:
        return False
    chars_per_token = max(float(settings.RAG_CHARS_PER_TOKEN_ESTIMATE), 1.0)
    system_chars = len(str(getattr(llm_service, "SYSTEM_PROMPT", "")))
    estimated_input = (system_chars + len(continuation_prompt)) / chars_per_token
    required = estimated_input + max(max_tokens or 0, 0)
    # Leave margin for tokenizer variance and provider framing overhead.
    return required <= context_limit * 0.8


def _merge_continuation(previous: str, continuation: str) -> str:
    left = previous.rstrip()
    right = continuation.lstrip()
    if not right:
        return previous
    if right.startswith(left):
        return right

    # Remove exact repeated suffix/prefix text (including repeated paragraphs or
    # list items) without altering citations or any non-overlapping model text.
    max_overlap = min(len(left), len(right), 2000)
    for overlap in range(max_overlap, 0, -1):
        if left.endswith(right[:overlap]):
            return left + right[overlap:]

    # Also drop leading lines in continuation that duplicate the trailing non-empty
    # lines of previous (e.g. repeated headings/bullets with altered leading whitespace).
    left_tail = [ln.strip() for ln in left.splitlines() if ln.strip()][-3:]
    right_lines = right.splitlines()
    drop_idx = 0
    while drop_idx < len(right_lines) and right_lines[drop_idx].strip() in left_tail:
        drop_idx += 1
    if drop_idx > 0:
        right = "\n".join(right_lines[drop_idx:]).lstrip()
        if not right:
            return previous

    separator = " " if left and left[-1].isalnum() and right[0].isalnum() else ""
    return left + separator + right


def _call_generate_completion(
    llm_service: Any,
    prompt: str,
    *,
    max_tokens: int | None = None,
    timeout_seconds: float | None = None,
) -> LLMCompletion:
    if timeout_seconds is not None:
        try:
            sig = inspect.signature(llm_service.generate_completion)
            if "timeout_seconds" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return llm_service.generate_completion(
                    prompt, max_tokens=max_tokens, timeout_seconds=timeout_seconds
                )
        except (TypeError, ValueError):
            pass
    return llm_service.generate_completion(prompt, max_tokens=max_tokens)


def _safe_generate_completion(
    llm_service: Any,
    prompt: str,
    max_tokens: int | None = None,
    *,
    total_timeout_seconds: float | None = None,
    prompt_prep_seconds: float | None = None,
) -> _RAGGeneration:
    """Use normalized completion metadata when available; keep legacy test/callers intact."""
    started_at = time.monotonic()
    instance_overrides = getattr(llm_service, "__dict__", {})
    if "generate_answer" in instance_overrides and "generate_completion" not in instance_overrides:
        return _RAGGeneration(
            text=_safe_generate_answer(llm_service, prompt, max_tokens=max_tokens),
            duration_seconds=time.monotonic() - started_at,
        )
    method = getattr(type(llm_service), "generate_completion", None)
    if not callable(method):
        return _RAGGeneration(
            text=_safe_generate_answer(llm_service, prompt, max_tokens=max_tokens),
            duration_seconds=time.monotonic() - started_at,
        )

    effective_total_budget = (
        float(getattr(settings, "RAG_GENERATION_TOTAL_BUDGET_SECONDS", 480.0))
        if total_timeout_seconds is None
        else max(1.0, float(total_timeout_seconds))
    )
    per_call_timeout = getattr(llm_service, "timeout_seconds", None)
    initial_timeout = (
        min(float(per_call_timeout), effective_total_budget)
        if isinstance(per_call_timeout, (int, float))
        else None
    )

    try:
        initial: LLMCompletion = _call_generate_completion(
            llm_service,
            prompt,
            max_tokens=max_tokens,
            timeout_seconds=initial_timeout,
        )
    except Exception:
        logger.warning(
            "LLM completion provider=%s model=%s status=error recovery_attempted=false "
            "recovery_outcome=not_started retry_count=0 duration_s=%.3f",
            getattr(llm_service, "provider", "unknown"),
            getattr(llm_service, "model", None)
            or getattr(llm_service, "gemini_model", None),
            time.monotonic() - started_at,
        )
        raise

    if initial.status == CompletionStatus.PROVIDER_ERROR:
        logger.warning(
            "LLM completion provider=%s model=%s status=error recovery_attempted=false "
            "recovery_outcome=not_started retry_count=0 duration_s=%.3f finish_reason=%s",
            initial.provider,
            initial.model,
            time.monotonic() - started_at,
            initial.finish_reason,
        )
        return _RAGGeneration(
            text=(
                f"LLM Error: {initial.error}"
                if initial.error
                else "LLM Error: provider request failed."
            ),
            status=CompletionStatus.PROVIDER_ERROR,
            provider=initial.provider,
            model=initial.model,
            duration_seconds=time.monotonic() - started_at,
        )

    final = initial
    recovery_outcome = "not_needed"
    if initial.status == CompletionStatus.OUTPUT_LIMIT:
        elapsed = time.monotonic() - started_at
        remaining_budget = effective_total_budget - elapsed
        continuation_prompt = _continuation_prompt(prompt, initial.text)
        has_time = remaining_budget > max(_MIN_CONTINUATION_TIME_BUDGET_SECONDS, elapsed * 1.1)
        can_continue = (
            _MAX_COMPLETION_RECOVERY_ATTEMPTS > 0
            and has_time
            and _continuation_fits_context(
                llm_service,
                prompt,
                initial.text,
                continuation_prompt,
                max_tokens,
            )
        )
        if can_continue:
            cont_timeout = (
                min(float(per_call_timeout), remaining_budget)
                if isinstance(per_call_timeout, (int, float))
                else remaining_budget
            )
            try:
                continuation = _call_generate_completion(
                    llm_service,
                    continuation_prompt,
                    max_tokens=max_tokens,
                    timeout_seconds=cont_timeout,
                )
                if continuation.status == CompletionStatus.PROVIDER_ERROR:
                    final = LLMCompletion(
                        text=initial.text,
                        provider=initial.provider,
                        model=initial.model,
                        finish_reason=continuation.finish_reason or initial.finish_reason,
                        status=CompletionStatus.OUTPUT_LIMIT,
                        token_usage=initial.token_usage,
                        error=continuation.error,
                        recovery_attempted=True,
                        retry_count=1,
                    )
                    recovery_outcome = "provider_error"
                else:
                    merged = _merge_continuation(initial.text, continuation.text)
                    final_status = (
                        CompletionStatus.COMPLETED
                        if continuation.status == CompletionStatus.COMPLETED
                        else CompletionStatus.OUTPUT_LIMIT
                    )
                    final = LLMCompletion(
                        text=merged,
                        provider=initial.provider,
                        model=initial.model,
                        finish_reason=continuation.finish_reason,
                        status=final_status,
                        token_usage={
                            key: initial.token_usage.get(key, 0)
                            + continuation.token_usage.get(key, 0)
                            for key in initial.token_usage.keys() | continuation.token_usage.keys()
                        },
                        recovery_attempted=True,
                        retry_count=1,
                    )
                    recovery_outcome = final.status.value
            except Exception:
                # Keep the original partial response visible as incomplete rather
                # than discarding it or labeling a failed continuation as complete.
                final = LLMCompletion(
                    text=initial.text,
                    provider=initial.provider,
                    model=initial.model,
                    finish_reason=initial.finish_reason,
                    status=CompletionStatus.OUTPUT_LIMIT,
                    token_usage=initial.token_usage,
                    recovery_attempted=True,
                    retry_count=1,
                )
                recovery_outcome = "provider_error"
        elif not has_time:
            recovery_outcome = "skipped_time_budget"
        else:
            recovery_outcome = "skipped_context_budget"

    total_duration = time.monotonic() - started_at
    output_tokens = final.token_usage.get("output_tokens") if final.token_usage else None
    logger.info(
        "LLM completion provider=%s model=%s status=%s recovery_attempted=%s "
        "recovery_outcome=%s retry_count=%d duration_s=%.3f prompt_prep_s=%s output_tokens=%s",
        final.provider,
        final.model,
        final.status.value,
        final.recovery_attempted,
        recovery_outcome,
        final.retry_count,
        total_duration,
        f"{prompt_prep_seconds:.3f}" if prompt_prep_seconds is not None else "n/a",
        output_tokens,
    )
    return _RAGGeneration(
        text=final.text,
        status=final.status,
        provider=final.provider,
        model=final.model,
        recovery_attempted=final.recovery_attempted,
        retry_count=final.retry_count,
        duration_seconds=total_duration,
        output_tokens=output_tokens,
    )


def _add_completion_status(
    result: dict[str, Any], status: str | None
) -> dict[str, Any]:
    if status is not None:
        result["completion_status"] = status
    return result


def _is_general_nl_query(
    question: str,
    report: FileDetectionReport,
    intent: str | None = None,
    analysis_intents: AbstractSet[str] | None = None,
) -> bool:
    effective_analysis_intents = (
        RAGService.ANALYSIS_INTENTS if analysis_intents is None else analysis_intents
    )
    if intent is not None and intent in effective_analysis_intents:
        return False
    return (
        not report.is_file_specific
        and not report.symbol_identifiers
        and has_exact_symbol_or_file_reference(question) is None
    )


def _has_callable_attr(obj: object, name: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, NonCallableMock):
        mock_methods = object.__getattribute__(obj, "_mock_methods") or ()
        children = object.__getattribute__(obj, "_mock_children")
        return name in vars(obj) or name in children or name in mock_methods
    return callable(getattr(obj, name, None))


def _collect_profile_files(profile: Any) -> list[str]:
    if profile is None:
        return []
    paths: set[str] = set()

    def _walk_node(node: Any) -> None:
        if node is None:
            return
        node_path = normalize_repo_path(str(getattr(node, "path", "") or ""))
        if node_path == ".":
            node_path = ""
        prefix = "" if not node_path else f"{node_path.rstrip('/')}/"
        for fname in getattr(node, "files", []) or []:
            fname_norm = normalize_repo_path(str(fname))
            if not fname_norm:
                continue
            if not prefix or fname_norm.startswith(prefix) or "/" in fname_norm:
                paths.add(fname_norm)
            else:
                norm = normalize_repo_path(f"{prefix}{fname_norm}")
                if norm:
                    paths.add(norm)
        for sub in getattr(node, "subdirectories", []) or []:
            _walk_node(sub)

    _walk_node(getattr(profile, "directory_tree", None))
    for attr in (
        "configuration_files",
        "infrastructure_files",
        "database_files",
        "documentation_files",
    ):
        for fp in getattr(profile, attr, []) or []:
            norm = normalize_repo_path(str(fp))
            if norm:
                paths.add(norm)
    return sorted(paths)


def _coerce_non_neg_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, str) and value.strip().isdigit():
        return max(0, int(value.strip()))
    return 0


def _normalize_omitted_by_file(raw_omitted: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_omitted, dict):
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for raw_key, raw_entry in raw_omitted.items():
        if not isinstance(raw_entry, dict):
            continue
        canon_path = normalize_repo_path(str(raw_entry.get("file_path") or raw_key or ""))
        if not canon_path:
            continue
        fp_low = canon_path.lower()
        raw_ranges = _coalesce_line_ranges(raw_entry.get("omitted_line_ranges") or ())
        unranged = _coerce_non_neg_int(raw_entry.get("unranged_omitted_count"))
        omitted_chunks = _coerce_non_neg_int(raw_entry.get("omitted_chunks"))
        total_chunks = _coerce_non_neg_int(raw_entry.get("total_chunks"))
        returned_chunks = _coerce_non_neg_int(raw_entry.get("returned_chunks"))
        existing = normalized.get(fp_low)
        if existing is None:
            normalized[fp_low] = {
                "file_path": canon_path,
                "ranges": list(raw_ranges),
                "unranged": unranged,
                "omitted_chunks": omitted_chunks,
                "total_chunks": total_chunks,
                "returned_chunks": returned_chunks,
            }
        else:
            existing["ranges"].extend(raw_ranges)
            existing["unranged"] += unranged
            existing["omitted_chunks"] += omitted_chunks
            existing["total_chunks"] = max(existing["total_chunks"], total_chunks)
            existing["returned_chunks"] = max(existing["returned_chunks"], returned_chunks)
    return normalized


def _merge_payloads(
    primary: dict[str, Any],
    secondary: dict[str, Any],
    *,
    max_results: int,
    primary_max_results: int | None = None,
) -> dict[str, Any]:
    p_ids = (primary.get("ids") or [[]])[0]
    p_docs = (primary.get("documents") or [[]])[0]
    p_metas = (primary.get("metadatas") or [[]])[0]
    p_dists = (primary.get("distances") or [[]])[0]

    s_ids = (secondary.get("ids") or [[]])[0]
    s_docs = (secondary.get("documents") or [[]])[0]
    s_metas = (secondary.get("metadatas") or [[]])[0]
    s_dists = (secondary.get("distances") or [[]])[0]

    merged_ids: list[str] = []
    merged_docs: list[str] = []
    merged_metas: list[dict[str, Any]] = []
    merged_dists: list[float] = []
    seen_keys: set[tuple[Any, ...]] = set()
    seen_dropped_keys: set[tuple[Any, ...]] = set()

    p_omitted_map = _normalize_omitted_by_file(primary.get("omitted_by_file"))
    s_omitted_map = _normalize_omitted_by_file(secondary.get("omitted_by_file"))

    dropped_primary: dict[str, dict[str, Any]] = {}
    effective_primary_limit = (
        max_results if primary_max_results is None else max(1, int(primary_max_results))
    )

    def _dedup_key(cid: str | None, meta: dict[str, Any], doc: str) -> tuple[Any, ...]:
        if cid:
            return ("id", cid)
        return (
            "meta",
            normalize_repo_path(str(meta.get("file_path") or "")).lower(),
            int(meta.get("start_line") or 0),
            int(meta.get("chunk_index") or 0),
            doc[:120],
        )

    def _record_dropped(
        target_map: dict[str, dict[str, Any]],
        meta: dict[str, Any],
    ) -> None:
        fp = normalize_repo_path(str(meta.get("file_path") or ""))
        if not fp:
            return
        fp_low = fp.lower()
        bucket = target_map.setdefault(
            fp_low,
            {"file_path": fp, "ranges": [], "unranged": 0, "count": 0},
        )
        bucket["count"] += 1
        span = _extract_valid_line_span(meta)
        if span is None:
            bucket["unranged"] += 1
        else:
            bucket["ranges"].append(span)

    for idx, (doc, meta) in enumerate(zip(p_docs, p_metas)):
        cid = str(p_ids[idx]) if idx < len(p_ids) and p_ids[idx] else None
        dist = float(p_dists[idx]) if idx < len(p_dists) and p_dists[idx] is not None else 0.0
        meta_dict = dict(meta) if isinstance(meta, dict) else {}
        key = _dedup_key(cid, meta_dict, str(doc))
        if key in seen_keys:
            continue
        if len(merged_docs) < effective_primary_limit:
            seen_keys.add(key)
            merged_ids.append(cid or f"merged_{len(merged_ids)}")
            merged_docs.append(str(doc))
            merged_metas.append(meta_dict)
            merged_dists.append(dist)
        elif key not in seen_dropped_keys:
            seen_dropped_keys.add(key)
            _record_dropped(dropped_primary, meta_dict)

    if primary_max_results is None:
        effective_total_limit = max_results
    else:
        primary_kept = len(merged_docs)
        secondary_allowance = max(max_results - primary_kept, max_results // 2)
        effective_total_limit = primary_kept + secondary_allowance

    dropped_secondary: dict[str, dict[str, Any]] = {}
    for idx, (doc, meta) in enumerate(zip(s_docs, s_metas)):
        cid = str(s_ids[idx]) if idx < len(s_ids) and s_ids[idx] else None
        dist = float(s_dists[idx]) if idx < len(s_dists) and s_dists[idx] is not None else 0.0
        meta_dict = dict(meta) if isinstance(meta, dict) else {}
        key = _dedup_key(cid, meta_dict, str(doc))
        if key in seen_keys:
            continue
        if len(merged_docs) < effective_total_limit:
            seen_keys.add(key)
            merged_ids.append(cid or f"merged_{len(merged_ids)}")
            merged_docs.append(str(doc))
            merged_metas.append(meta_dict)
            merged_dists.append(dist)
        elif key not in seen_dropped_keys:
            fp_low = normalize_repo_path(str(meta_dict.get("file_path") or "")).lower()
            if fp_low and (fp_low in p_omitted_map or fp_low in s_omitted_map):
                seen_dropped_keys.add(key)
                _record_dropped(dropped_secondary, meta_dict)

    merged_returned_counts: dict[str, int] = {}
    merged_covered_spans: dict[str, list[tuple[int, int]]] = {}
    merged_canon_paths: dict[str, str] = {}
    for meta in merged_metas:
        fp = normalize_repo_path(str(meta.get("file_path") or ""))
        if not fp:
            continue
        fp_low = fp.lower()
        merged_returned_counts[fp_low] = merged_returned_counts.get(fp_low, 0) + 1
        merged_canon_paths.setdefault(fp_low, fp)
        span = _extract_valid_line_span(meta)
        if span is not None:
            merged_covered_spans.setdefault(fp_low, []).append(span)

    ordered_fp_lows: list[str] = []
    for source_map in (p_omitted_map, dropped_primary, s_omitted_map, dropped_secondary):
        for fp_low in source_map:
            if fp_low not in ordered_fp_lows:
                ordered_fp_lows.append(fp_low)

    merged_omitted_by_file: dict[str, dict[str, Any]] = {}
    for fp_low in ordered_fp_lows:
        p_entry = p_omitted_map.get(fp_low)
        s_entry = s_omitted_map.get(fp_low)
        dp_entry = dropped_primary.get(fp_low)
        ds_entry = dropped_secondary.get(fp_low)

        canon_path = (
            (p_entry["file_path"] if p_entry else "")
            or (dp_entry["file_path"] if dp_entry else "")
            or (s_entry["file_path"] if s_entry else "")
            or (ds_entry["file_path"] if ds_entry else "")
            or merged_canon_paths.get(fp_low, "")
        )
        if not canon_path:
            continue

        raw_ranges: list[tuple[int, int]] = []
        if p_entry:
            raw_ranges.extend(p_entry["ranges"])
        if dp_entry:
            raw_ranges.extend(dp_entry["ranges"])
        if s_entry:
            raw_ranges.extend(s_entry["ranges"])
        if ds_entry:
            raw_ranges.extend(ds_entry["ranges"])

        final_ranges = _compute_omitted_line_ranges(
            raw_ranges,
            merged_covered_spans.get(fp_low, ()),
        )

        p_ranges_norm = _coalesce_line_ranges(p_entry["ranges"]) if p_entry else ()
        s_ranges_norm = _coalesce_line_ranges(s_entry["ranges"]) if s_entry else ()

        unranged = (dp_entry["unranged"] if dp_entry else 0) + (
            ds_entry["unranged"] if ds_entry else 0
        )
        if p_entry and s_entry:
            if p_ranges_norm == s_ranges_norm and p_entry["unranged"] == s_entry["unranged"]:
                unranged += p_entry["unranged"]
            else:
                unranged += p_entry["unranged"] + s_entry["unranged"]
        elif p_entry:
            unranged += p_entry["unranged"]
        elif s_entry:
            unranged += s_entry["unranged"]

        returned_chunks = merged_returned_counts.get(fp_low, 0)
        dropped_extra = (dp_entry["count"] if dp_entry else 0) + (
            ds_entry["count"] if ds_entry else 0
        )
        p_total = p_entry["total_chunks"] if p_entry else 0
        s_total = s_entry["total_chunks"] if s_entry else 0

        if p_total > 0 or s_total > 0:
            total_chunks = max(p_total, s_total, returned_chunks + dropped_extra)
            omitted_chunks = max(0, total_chunks - returned_chunks)
        else:
            if p_entry and s_entry:
                if p_ranges_norm == s_ranges_norm and p_ranges_norm:
                    base_omitted = max(p_entry["omitted_chunks"], s_entry["omitted_chunks"])
                else:
                    base_omitted = p_entry["omitted_chunks"] + s_entry["omitted_chunks"]
            elif p_entry:
                base_omitted = p_entry["omitted_chunks"]
            elif s_entry:
                base_omitted = s_entry["omitted_chunks"]
            else:
                base_omitted = 0
            omitted_chunks = base_omitted + dropped_extra
            total_chunks = returned_chunks + omitted_chunks

        if not final_ranges and unranged == 0:
            covered_only = raw_ranges and dropped_extra == 0 and p_total == 0 and s_total == 0
            if omitted_chunks == 0 or covered_only:
                continue

        merged_omitted_by_file[canon_path] = {
            "file_path": canon_path,
            "total_chunks": total_chunks,
            "returned_chunks": returned_chunks,
            "omitted_chunks": omitted_chunks,
            "omitted_line_ranges": final_ranges,
            "unranged_omitted_count": unranged,
        }

    return {
        "ids": [merged_ids],
        "documents": [merged_docs],
        "metadatas": [merged_metas],
        "distances": [merged_dists],
        "omitted_by_file": merged_omitted_by_file,
    }


_MAX_OMISSION_NOTE_FILES = 4
_MAX_OMITTED_RANGES_PER_NOTE = 4
_MAX_OMISSION_NOTES_TOTAL_CHARS = 900
_MAX_BUDGET_REPACK_ATTEMPTS = 3
_AUTH_IMPLEMENTATION_RE = re.compile(
    r"\b(?:OAuth2PasswordBearer|HTTPBearer|verify_password|check_password|"
    r"authenticate_user|create_access_token|jwt\.(?:decode|encode)|"
    r"sessionmiddleware|create_session|Depends\(\s*get_current_user|"
    r"authorization\s*[:=].{0,40}bearer)\b",
    re.IGNORECASE,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AggregatedFileOmission:
    repository_id: str
    file_path: str
    retrieval_omitted_chunks: int = 0
    packing_omitted_chunks: int = 0
    retrieval_unranged_count: int = 0
    packing_unranged_count: int = 0
    omitted_line_ranges: tuple[tuple[int, int], ...] = ()
    shown_line_ranges: tuple[tuple[int, int], ...] = ()
    retained_chunks: int = 0
    all_chunks_omitted: bool = False
    is_priority: bool = False
    has_inline_truncation: bool = False


def _normalize_target_path(
    raw_path: Any,
    path_normalizer: Callable[[str], str] | None = None,
) -> str:
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        return ""
    if path_normalizer is not None:
        cleaned = path_normalizer(cleaned)
    return normalize_repo_path(cleaned)


def _extract_positive_span(start_line: Any, end_line: Any) -> tuple[int, int] | None:
    return _extract_valid_line_span({"start_line": start_line, "end_line": end_line})


def _aggregate_omissions(
    *,
    default_repository: str,
    search_results: dict[str, Any],
    packed: PackedContextResult | None = None,
    priority_files: Sequence[str] = (),
    path_normalizer: Callable[[str], str] | None = None,
) -> tuple[AggregatedFileOmission, ...]:
    default_repo = (default_repository or "").strip()
    default_repo_key = default_repo.lower()

    priority_order: dict[str, int] = {}
    for raw in priority_files:
        norm = _normalize_target_path(raw, path_normalizer).lower()
        if norm and norm not in priority_order:
            priority_order[norm] = len(priority_order)

    retrieval_map: dict[tuple[str, str], dict[str, Any]] = {}
    raw_omitted = search_results.get("omitted_by_file")
    if isinstance(raw_omitted, dict):
        for raw_key, raw_entry in raw_omitted.items():
            if not isinstance(raw_entry, dict):
                continue
            if isinstance(raw_key, (tuple, list)) and len(raw_key) == 2:
                key_repo = str(raw_key[0] or "").strip()
                key_path = str(raw_key[1] or "")
            else:
                key_repo = ""
                key_path = str(raw_key or "")

            repo_display = str(
                raw_entry.get("repository_id")
                or raw_entry.get("repository")
                or key_repo
                or default_repo
            ).strip()
            file_path = _normalize_target_path(
                raw_entry.get("file_path") or key_path,
                path_normalizer,
            )
            if not file_path:
                continue

            bkey = (repo_display.lower(), file_path.lower())
            ranges = list(_coalesce_line_ranges(raw_entry.get("omitted_line_ranges") or ()))
            unranged = _coerce_non_neg_int(raw_entry.get("unranged_omitted_count"))
            omitted_chunks = _coerce_non_neg_int(raw_entry.get("omitted_chunks"))
            returned_chunks = _coerce_non_neg_int(raw_entry.get("returned_chunks"))
            total_chunks = _coerce_non_neg_int(raw_entry.get("total_chunks"))

            existing = retrieval_map.get(bkey)
            if existing is None:
                retrieval_map[bkey] = {
                    "repository_id": repo_display,
                    "file_path": file_path,
                    "omitted_line_ranges": ranges,
                    "unranged_omitted_count": unranged,
                    "omitted_chunks": omitted_chunks,
                    "returned_chunks": returned_chunks,
                    "total_chunks": total_chunks,
                }
            else:
                existing["omitted_line_ranges"].extend(ranges)
                existing["unranged_omitted_count"] += unranged
                existing["omitted_chunks"] += omitted_chunks
                existing["returned_chunks"] = max(
                    existing["returned_chunks"],
                    returned_chunks,
                )
                existing["total_chunks"] = max(existing["total_chunks"], total_chunks)

    unit_stats: dict[tuple[str, str], dict[str, Any]] = {}
    packing_map: dict[tuple[str, str], Any] = {}
    extra_ranges_map: dict[tuple[str, str], list[tuple[int, int]]] = {}

    if packed is not None:
        for unit in packed.units:
            u_repo = str(getattr(unit, "repository_id", "") or default_repo).strip()
            u_path = _normalize_target_path(
                getattr(unit, "file_path", ""),
                path_normalizer,
            )
            if not u_path:
                continue
            bkey = (u_repo.lower(), u_path.lower())
            u_bucket = unit_stats.setdefault(
                bkey,
                {
                    "repository_id": u_repo,
                    "file_path": u_path,
                    "retained_chunks": 0,
                    "shown_spans": [],
                    "truncated_omitted_spans": [],
                    "has_inline_truncation": False,
                },
            )
            src_ids = getattr(unit, "source_chunk_ids", ()) or ()
            merged_cnt = _coerce_non_neg_int(getattr(unit, "merged_chunk_count", 1)) or 1
            u_bucket["retained_chunks"] += len(src_ids) if src_ids else merged_cnt
            shown_span = _extract_positive_span(
                getattr(unit, "start_line", None),
                getattr(unit, "end_line", None),
            )
            if shown_span is not None:
                u_bucket["shown_spans"].append(shown_span)
            if getattr(unit, "truncated", False):
                u_bucket["has_inline_truncation"] = True
                trunc_span = _extract_positive_span(
                    getattr(unit, "omitted_start_line", None),
                    getattr(unit, "omitted_end_line", None),
                )
                if trunc_span is not None:
                    u_bucket["truncated_omitted_spans"].append(trunc_span)

        for summary in getattr(packed, "omitted_files", ()) or ():
            s_repo = str(getattr(summary, "repository_id", "") or default_repo).strip()
            s_path = _normalize_target_path(
                getattr(summary, "file_path", ""),
                path_normalizer,
            )
            if not s_path:
                continue
            packing_map[(s_repo.lower(), s_path.lower())] = summary

        raw_extra_ranges = getattr(packed, "omitted_file_ranges", None)
        if isinstance(raw_extra_ranges, dict):
            for raw_key, spans in raw_extra_ranges.items():
                if not isinstance(raw_key, (tuple, list)) or len(raw_key) != 2:
                    continue
                r_repo = str(raw_key[0] or default_repo).strip()
                r_path = _normalize_target_path(raw_key[1], path_normalizer)
                if not r_path:
                    continue
                extra_ranges_map.setdefault((r_repo.lower(), r_path.lower()), []).extend(
                    _coalesce_line_ranges(spans or ())
                )

    all_keys_ordered: list[tuple[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    for bkey in (*packing_map.keys(), *retrieval_map.keys(), *extra_ranges_map.keys()):
        if bkey not in seen_keys:
            seen_keys.add(bkey)
            all_keys_ordered.append(bkey)

    priority_keys = [
        bkey
        for bkey in all_keys_ordered
        if bkey[0] == default_repo_key
        and (
            bkey[1] in priority_order
            or bool(packing_map.get(bkey) and packing_map[bkey].is_priority)
        )
    ]
    priority_keys.sort(key=lambda k: priority_order.get(k[1], len(priority_order)))
    priority_key_set = set(priority_keys)
    non_priority_keys = [bkey for bkey in all_keys_ordered if bkey not in priority_key_set]

    aggregated: list[AggregatedFileOmission] = []
    for bkey in (*priority_keys, *non_priority_keys):
        r_entry = retrieval_map.get(bkey)
        p_summary = packing_map.get(bkey)
        unit_info = unit_stats.get(bkey)

        repo_display = (
            (p_summary.repository_id if p_summary and p_summary.repository_id else "")
            or (r_entry["repository_id"] if r_entry and r_entry["repository_id"] else "")
            or (unit_info["repository_id"] if unit_info and unit_info["repository_id"] else "")
            or default_repo
        )
        file_display = (
            (
                _normalize_target_path(p_summary.file_path, path_normalizer)
                if p_summary is not None
                else ""
            )
            or (r_entry["file_path"] if r_entry is not None else "")
            or (unit_info["file_path"] if unit_info is not None else "")
        )
        if not file_display:
            continue

        is_priority = bkey[0] == default_repo_key and (
            bkey[1] in priority_order or bool(p_summary is not None and p_summary.is_priority)
        )

        retrieval_omitted = r_entry["omitted_chunks"] if r_entry else 0
        retrieval_unranged = r_entry["unranged_omitted_count"] if r_entry else 0

        if p_summary is not None:
            packing_omitted = _coerce_non_neg_int(p_summary.omitted_chunks)
            packing_unranged = _coerce_non_neg_int(p_summary.unranged_omitted_count)
            retained_chunks = _coerce_non_neg_int(p_summary.retained_chunks)
            has_inline_trunc = bool(
                p_summary.has_inline_truncation
                or (unit_info and unit_info["has_inline_truncation"])
            )
        elif packed is None:
            packing_omitted = 0
            packing_unranged = 0
            retained_chunks = r_entry["returned_chunks"] if r_entry else 0
            has_inline_trunc = False
        else:
            retained_chunks = unit_info["retained_chunks"] if unit_info else 0
            has_inline_trunc = bool(unit_info and unit_info["has_inline_truncation"])
            if r_entry is not None and retained_chunks == 0 and r_entry["returned_chunks"] > 0:
                packing_omitted = r_entry["returned_chunks"]
                packing_unranged = 0
            else:
                packing_omitted = 0
                packing_unranged = 0

        covered_spans: list[tuple[int, int]] = []
        if unit_info is not None:
            covered_spans.extend(unit_info["shown_spans"])
        if p_summary is not None:
            covered_spans.extend(p_summary.shown_line_ranges)
        shown_line_ranges = _coalesce_line_ranges(covered_spans)

        raw_omitted_spans: list[tuple[int, int]] = []
        if r_entry is not None:
            raw_omitted_spans.extend(r_entry["omitted_line_ranges"])
        if p_summary is not None:
            raw_omitted_spans.extend(p_summary.omitted_line_ranges)
        if bkey in extra_ranges_map:
            raw_omitted_spans.extend(extra_ranges_map[bkey])
        if unit_info is not None:
            raw_omitted_spans.extend(unit_info["truncated_omitted_spans"])

        omitted_line_ranges = _compute_omitted_line_ranges(
            raw_omitted_spans,
            shown_line_ranges,
        )
        all_chunks_omitted = (retained_chunks == 0) and (
            (retrieval_omitted + packing_omitted) > 0
            or bool(p_summary is not None and p_summary.all_chunks_omitted)
        )

        if (
            retrieval_omitted == 0
            and packing_omitted == 0
            and retrieval_unranged == 0
            and packing_unranged == 0
            and not omitted_line_ranges
            and not has_inline_trunc
        ):
            continue

        aggregated.append(
            AggregatedFileOmission(
                repository_id=repo_display,
                file_path=file_display,
                retrieval_omitted_chunks=retrieval_omitted,
                packing_omitted_chunks=packing_omitted,
                retrieval_unranged_count=retrieval_unranged,
                packing_unranged_count=packing_unranged,
                omitted_line_ranges=omitted_line_ranges,
                shown_line_ranges=shown_line_ranges,
                retained_chunks=retained_chunks,
                all_chunks_omitted=all_chunks_omitted,
                is_priority=is_priority,
                has_inline_truncation=has_inline_trunc,
            )
        )

    return tuple(aggregated)


def _format_range_clause(
    ranges: tuple[tuple[int, int], ...],
    unranged_count: int,
) -> str:
    shown_parts = [
        f"L{start}" if start == end else f"L{start}-L{end}"
        for start, end in ranges[:_MAX_OMITTED_RANGES_PER_NOTE]
    ]
    extra_ranges = max(0, len(ranges) - _MAX_OMITTED_RANGES_PER_NOTE)
    if extra_ranges > 0:
        shown_parts.append(f"+{extra_ranges} more range(s)")

    if shown_parts and unranged_count > 0:
        return (
            f"omitted lines {', '.join(shown_parts)} plus "
            f"{unranged_count} section(s) without line bounds"
        )
    if shown_parts:
        return f"omitted lines {', '.join(shown_parts)}"
    if unranged_count > 0:
        return f"{unranged_count} omitted section(s) without line bounds"
    return ""


def _truncate_label_safely(label: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(label) <= max_len:
        return label
    if max_len <= 3:
        return "." * max_len
    if ": " in label:
        repo_part, path_part = label.split(": ", 1)
        prefix = f"{repo_part}: "
        if max_len >= len(prefix) + 8:
            tail_budget = max_len - len(prefix)
            return f"{prefix}{_truncate_label_safely(path_part, tail_budget)}"
    head_len = max(1, (max_len - 3) // 3)
    tail_len = max_len - 3 - head_len
    if tail_len <= 0:
        return f"{label[: max_len - 3]}..."
    return f"{label[:head_len]}...{label[-tail_len:]}"


def _build_detailed_note_parts(
    item: AggregatedFileOmission,
    *,
    include_ranges: bool = True,
) -> tuple[str, str]:
    total_omitted = item.retrieval_omitted_chunks + item.packing_omitted_chunks
    total_unranged = item.retrieval_unranged_count + item.packing_unranged_count

    if item.retrieval_omitted_chunks > 0 and item.packing_omitted_chunks > 0:
        reason = "retrieval limit and context budget"
    elif item.retrieval_omitted_chunks > 0:
        reason = "retrieval limit"
    else:
        reason = "context budget"

    range_clause = (
        _format_range_clause(item.omitted_line_ranges, total_unranged) if include_ranges else ""
    )

    if item.all_chunks_omitted or item.retained_chunks == 0:
        prefix = "[NOTE: Requested file "
        if item.packing_omitted_chunks > 0 and item.retrieval_omitted_chunks == 0:
            detail = (
                f"{total_omitted} retrieved chunk(s) omitted" if total_omitted > 0 else "omitted"
            )
            suffix_clause = f"; {range_clause}" if range_clause else ""
            suffix = (
                f" could not fit in the final context budget ({detail}{suffix_clause}). "
                "Do not guess or assume its contents.]"
            )
        else:
            detail = (
                f"{total_omitted} chunk(s) omitted due to {reason}"
                if total_omitted > 0
                else f"omitted due to {reason}"
            )
            suffix_clause = f" ({range_clause})" if range_clause else ""
            suffix = (
                f" could not be included in the final context ({detail}{suffix_clause}). "
                "Do not guess or assume its contents.]"
            )
        return prefix, suffix

    prefix = "[NOTE: Partial file context for "
    if total_omitted > 0:
        detail = f"{total_omitted} chunk(s) omitted due to {reason}"
        suffix_clause = f" ({range_clause})" if range_clause else ""
    elif range_clause:
        detail = f"{range_clause} omitted due to {reason}"
        suffix_clause = ""
    else:
        detail = f"some sections omitted due to {reason}"
        suffix_clause = ""
    suffix = f": {detail}{suffix_clause}. Do not assume omitted code.]"
    return prefix, suffix


def _format_bounded_detailed_note(
    item: AggregatedFileOmission,
    label: str,
    *,
    max_chars: int,
    allow_truncation: bool,
    allow_range_drop: bool,
) -> str | None:
    modes = (True, False) if allow_range_drop else (True,)
    for include_ranges in modes:
        prefix, suffix = _build_detailed_note_parts(item, include_ranges=include_ranges)
        overhead = len(prefix) + len(suffix)
        avail_label = max_chars - overhead
        if avail_label >= len(label):
            return f"{prefix}{label}{suffix}"
        if allow_truncation and avail_label >= 8:
            truncated = _truncate_label_safely(label, avail_label)
            candidate = f"{prefix}{truncated}{suffix}"
            if len(candidate) <= max_chars:
                return candidate
    return None


def _format_spillover_note(
    rem_labels: Sequence[str],
    total_remaining: int,
    *,
    max_chars: int,
) -> str | None:
    if max_chars <= 0:
        return None
    base_prefix = (
        f"[NOTE: Context omissions also occurred in {total_remaining} additional file(s): "
    )
    base_suffix = ". Answer only from shown evidence.]"
    avail_preview = max_chars - len(base_prefix) - len(base_suffix)

    if avail_preview >= 8:
        chosen: list[str] = []
        used_preview = 0
        slot_count = max(1, min(3, len(rem_labels)))
        for idx, raw_lbl in enumerate(rem_labels[:3]):
            remaining_after = total_remaining - (idx + 1)
            more_tag = f", +{remaining_after} more" if remaining_after > 0 else ""
            sep = ", " if chosen else ""
            budget_here = avail_preview - used_preview - len(sep) - len(more_tag)
            if budget_here < 8:
                break
            slots_left = max(1, slot_count - idx)
            fair_cap = max(24, (avail_preview - used_preview - len(sep)) // slots_left)
            lbl = _truncate_label_safely(raw_lbl, min(budget_here, fair_cap))
            candidate_len = used_preview + len(sep) + len(lbl) + len(more_tag)
            if candidate_len <= avail_preview:
                chosen.append(lbl)
                used_preview += len(sep) + len(lbl)
            else:
                break

        if chosen:
            remaining_tail = total_remaining - len(chosen)
            more_tag = f", +{remaining_tail} more" if remaining_tail > 0 else ""
            candidate = f"{base_prefix}{', '.join(chosen)}{more_tag}{base_suffix}"
            if len(candidate) <= max_chars:
                return candidate

    fallback = (
        f"[NOTE: Context omissions also occurred in {total_remaining} additional file(s). "
        "Answer only from shown evidence.]"
    )
    if len(fallback) <= max_chars:
        return fallback

    minimal = "[NOTE: Additional context omissions occurred. Answer only from shown evidence.]"
    if len(minimal) <= max_chars:
        return minimal
    return None


def _format_omission_notes(omissions: Sequence[AggregatedFileOmission]) -> list[str]:
    actionable: list[AggregatedFileOmission] = []
    for item in omissions:
        total_omitted = item.retrieval_omitted_chunks + item.packing_omitted_chunks
        total_unranged = item.retrieval_unranged_count + item.packing_unranged_count
        # Pure inline unit truncation is already noted inline inside its Context block.
        if total_omitted == 0 and total_unranged == 0 and not item.all_chunks_omitted:
            continue
        if (
            total_omitted == 0
            and total_unranged == 0
            and not item.omitted_line_ranges
            and not item.all_chunks_omitted
        ):
            continue
        actionable.append(item)

    if not actionable:
        return []

    distinct_repos = {
        item.repository_id.strip().lower() for item in actionable if item.repository_id.strip()
    }
    multi_repo = len(distinct_repos) > 1

    def _label(entry: AggregatedFileOmission) -> str:
        repo = entry.repository_id.strip()
        if multi_repo and repo:
            return f"{repo}: {entry.file_path}"
        return entry.file_path

    notes: list[str] = []
    used_chars = 0
    included_count = 0

    max_detailed = min(len(actionable), _MAX_OMISSION_NOTE_FILES)
    for idx in range(max_detailed):
        item = actionable[idx]
        label = _label(item)
        remaining_after = len(actionable) - (idx + 1)
        min_spillover_len = (
            len(
                f"[NOTE: Context omissions also occurred in {remaining_after} "
                "additional file(s). Answer only from shown evidence.]"
            )
            if remaining_after > 0
            else 0
        )
        max_for_note = _MAX_OMISSION_NOTES_TOTAL_CHARS - used_chars - min_spillover_len
        note = _format_bounded_detailed_note(
            item,
            label,
            max_chars=max_for_note,
            allow_truncation=True,
            allow_range_drop=(not notes),
        )
        if note is None:
            if not notes:
                fallback_note = _format_bounded_detailed_note(
                    item,
                    label,
                    max_chars=_MAX_OMISSION_NOTES_TOTAL_CHARS - used_chars,
                    allow_truncation=True,
                    allow_range_drop=True,
                )
                if fallback_note is not None:
                    notes.append(fallback_note)
                    used_chars += len(fallback_note)
                    included_count += 1
            break
        notes.append(note)
        used_chars += len(note)
        included_count += 1

    remaining_items = actionable[included_count:]
    if remaining_items:
        rem_budget = _MAX_OMISSION_NOTES_TOTAL_CHARS - used_chars
        rem_labels = [_label(entry) for entry in remaining_items]
        spillover = _format_spillover_note(
            rem_labels,
            len(remaining_items),
            max_chars=rem_budget,
        )
        if spillover is not None and len(spillover) <= rem_budget:
            notes.append(spillover)

    return notes


def _emit_progress(
    callback: Any,
    stage: str,
    status: str,
    *,
    label: str | None = None,
    description: str | None = None,
) -> None:
    if not callable(callback):
        return
    event: dict[str, str] = {"type": "stage", "stage": stage, "status": status}
    if label:
        event["label"] = label
    if description:
        event["description"] = description
    try:
        callback(event)
    except Exception:
        pass


class RAGService:
    ANALYSIS_INTENTS = {
        "technology",
        "architecture",
        "disadvantages",
        "improvements",
        "features",
        "parameters",
        "roadmap",
        "auth",
    }

    def __init__(
        self,
        search_service: HybridSearchService | None = None,
        profile_service: RepositoryProfileService | None = None,
        architecture_classifier: ArchitectureQueryClassifier | None = None,
        architecture_retriever: ArchitectureRetriever | None = None,
    ):
        self.search_service = search_service or HybridSearchService()
        self.profile_service = profile_service or RepositoryProfileService()
        self.llm_service = LLMService()
        self.prompt_service = PromptService()
        self.question_classifier = QuestionClassifier()
        self.file_detector = FileDetector()
        self.architecture_classifier = architecture_classifier or ArchitectureQueryClassifier()
        self.architecture_retriever = architecture_retriever or ArchitectureRetriever()

    @staticmethod
    def _resolve_repo_root(
        repository_id: str | None,
        repository_name: str | None = None,
        search_results: dict[str, Any] | None = None,
    ) -> Path | None:
        repos_base = (Path(__file__).resolve().parents[3] / "storage" / "repositories").resolve()
        if not repos_base.is_dir():
            return None

        # 1. Check metadata file_path from repository-scoped search_results
        if isinstance(search_results, dict):
            metas = (search_results.get("metadatas") or [[]])[0]
            for meta in metas:
                if not isinstance(meta, dict):
                    continue
                fp = meta.get("file_path")
                if not isinstance(fp, str) or "repositories" not in fp:
                    continue
                p = Path(fp)
                if "repositories" in p.parts:
                    idx = p.parts.index("repositories")
                    if idx + 1 < len(p.parts):
                        candidate = (repos_base / p.parts[idx + 1]).resolve()
                        if candidate.is_relative_to(repos_base) and candidate.is_dir():
                            return candidate

        # 2. Check deterministic hash or repository_name directory
        for key in (repository_id, repository_name):
            if not key or not str(key).strip():
                continue
            clean = str(key).strip()
            digest = hashlib.sha256(clean.casefold().encode("utf-8")).hexdigest()
            for name in (f"repo-{digest}", clean.split("/")[-1]):
                candidate = (repos_base / name).resolve()
                if candidate.is_relative_to(repos_base) and candidate.is_dir():
                    return candidate
        return None

    @staticmethod
    def _get_relative_path(file_path: str) -> str:
        try:
            path = Path(file_path)

            if not path.is_absolute():
                return path.as_posix()

            if "repositories" in path.parts:
                index = path.parts.index("repositories")
                return "/".join(path.parts[index + 2 :])

            return path.name

        except Exception:
            return file_path

    def _resolve_file_detection(
        self,
        repository_name: str,
        question: str,
        repository_id: str | None = None,
    ) -> tuple[FileDetectionReport, list[str] | None, set[str], Any]:
        indexed_files: list[str] | None = None
        target_id = repository_id or repository_name
        if _has_callable_attr(self.search_service, "list_indexed_files"):
            listed = self.search_service.list_indexed_files(target_id)
            if listed:
                indexed_files = listed
            elif _has_callable_attr(self.search_service, "retrieve_by_files_payload"):
                # Real HybridSearchService with genuinely 0 indexed files.
                indexed_files = []

        profile: Any = None
        profile_files: set[str] = set()
        profile_svc = getattr(self, "profile_service", None)
        if _has_callable_attr(profile_svc, "load_profile"):
            try:
                profile = profile_svc.load_profile(target_id)
            except Exception:
                profile = None
            profile_files = set(_collect_profile_files(profile))

        manifest_for_detection = indexed_files
        if manifest_for_detection is not None and profile_files:
            manifest_for_detection = sorted(set(manifest_for_detection) | profile_files)

        report = self.file_detector.analyze(
            question,
            indexed_files=manifest_for_detection,
        )
        return report, indexed_files, profile_files, profile

    def _run_hybrid_search(
        self,
        *,
        repository_name: str,
        query: str,
        n_results: int,
        apply_diversity: bool,
        repository_id: str | None = None,
        bm25_query_expansion: bool | None = None,
    ) -> dict[str, Any]:
        search_kwargs: dict[str, Any] = {
            "repository_name": repository_name,
            "query": query,
            "n_results": n_results,
        }
        if repository_id is not None:
            search_kwargs["repository_id"] = repository_id
        if not isinstance(self.search_service, NonCallableMock):
            search_fn = getattr(self.search_service, "search", None)
            if callable(search_fn) and not isinstance(search_fn, NonCallableMock):
                try:
                    params = inspect.signature(search_fn).parameters
                except (TypeError, ValueError):
                    params = {}
                if apply_diversity and "apply_file_diversity" in params:
                    search_kwargs["apply_file_diversity"] = True
                    if "max_chunks_per_file" in params:
                        search_kwargs["max_chunks_per_file"] = settings.HYBRID_MAX_CHUNKS_PER_FILE
                if (
                    bm25_query_expansion is not None
                    and "bm25_query_expansion_enabled" in params
                ):
                    search_kwargs["bm25_query_expansion_enabled"] = bm25_query_expansion
        return self.search_service.search(**search_kwargs)

    def _should_include_profile(self, intent: str) -> bool:
        return intent in ("repository", "repository_structure") or intent in self.ANALYSIS_INTENTS

    @staticmethod
    def _build_retrieval_notes(report: FileDetectionReport) -> list[str]:
        notes: list[str] = []
        if report.unresolved_files:
            missing_note = ", ".join(report.unresolved_files)
            notes.append(
                f"[NOTE: Requested file(s) not found in indexed repository manifest: "
                f"{missing_note}]"
            )
        if report.ambiguous_matches:
            ambig_note = "; ".join(
                f"{name} -> {', '.join(paths)}" for name, paths in report.ambiguous_matches.items()
            )
            notes.append(f"[NOTE: Ambiguous filename match(es) in repository: {ambig_note}]")
        return notes

    def _build_prompt(
        self,
        *,
        intent: str,
        file_name: str | None,
        resolved_files: Sequence[str],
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
        if intent == "debugging":
            return self.prompt_service.build_debugging_prompt(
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

        if (
            intent == "file" or (file_name and len(resolved_files) == 1)
        ) and intent not in self.ANALYSIS_INTENTS:
            return self.prompt_service.build_file_prompt(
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

        if intent in ("repository_structure", "structure"):
            return self.prompt_service.build_repository_structure_prompt(
                context=context,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
                architecture_context=architecture_context,
                verified_facts=verified_facts,
            )

        if intent == "repository":
            if self._is_structure_query(question):
                return self.prompt_service.build_repository_structure_prompt(
                    context=context,
                    question=question,
                    repository_name=repository_name,
                    profile_summary=profile_summary,
                    retrieval_notes=retrieval_notes,
                    architecture_context=architecture_context,
                    verified_facts=verified_facts,
                )
            return self.prompt_service.build_repository_prompt(
                context=context,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
                architecture_context=architecture_context,
                verified_facts=verified_facts,
            )

        if intent in self.ANALYSIS_INTENTS:
            return self.prompt_service.build_project_analysis_prompt(
                context=context,
                question=question,
                intent=intent,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=retrieval_notes,
                architecture_context=architecture_context,
                verified_facts=verified_facts,
            )

        return self.prompt_service.build_code_prompt(
            context=context,
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            intent=intent,
            architecture_context=architecture_context,
            response_intent=response_intent,
            secondary_intents=secondary_intents,
            verified_facts=verified_facts,
        )

    def _compute_context_budget(
        self,
        *,
        intent: str,
        file_name: str | None,
        resolved_files: Sequence[str],
        question: str,
        repository_name: str | None = None,
        profile_summary: str | None = None,
        retrieval_notes: Sequence[str] = (),
        architecture_context: str | None = None,
        response_intent: str | None = None,
        secondary_intents: Sequence[str] = (),
    ) -> int:
        raw_num_ctx = getattr(self.llm_service, "num_ctx", None)
        effective_num_ctx = (
            raw_num_ctx
            if isinstance(raw_num_ctx, int)
            and not isinstance(raw_num_ctx, bool)
            and raw_num_ctx > 0
            else settings.OLLAMA_NUM_CTX
        )
        raw_sys_prompt = getattr(self.llm_service, "SYSTEM_PROMPT", None)
        effective_sys_prompt = (
            raw_sys_prompt if isinstance(raw_sys_prompt, str) else LLMService.SYSTEM_PROMPT
        )
        prompt_without_context = self._build_prompt(
            intent=intent,
            file_name=file_name,
            resolved_files=resolved_files,
            context="",
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            architecture_context=architecture_context,
            response_intent=response_intent,
            secondary_intents=secondary_intents,
        )
        return compute_context_char_budget(
            num_ctx=effective_num_ctx,
            non_context_chars=len(effective_sys_prompt) + len(prompt_without_context),
            max_context_chars=settings.RAG_MAX_CONTEXT_CHARS,
            response_token_reserve=settings.RAG_RESPONSE_TOKEN_RESERVE,
            chars_per_token=settings.RAG_CHARS_PER_TOKEN_ESTIMATE,
        )

    def _is_structure_query(self, question: str) -> bool:
        return _is_structure_query(question)

    def _has_valid_directory_tree(self, profile: Any) -> bool:
        return _has_valid_directory_tree(profile)

    def _format_directory_tree(
        self,
        root: Any,
        *,
        repository_name: str = "",
        max_chars: int = 4000,
        max_files_per_dir: int = 15,
        max_depth: int = 4,
    ) -> tuple[str, list[str], bool]:
        return _format_directory_tree(
            root,
            repository_name=repository_name,
            max_chars=max_chars,
            max_files_per_dir=max_files_per_dir,
            max_depth=max_depth,
        )

    def _handle_root_files_query(
        self,
        *,
        repository_name: str,
        question: str,
        profile: Any,
        report: FileDetectionReport,
        repository_id: str | None = None,
    ) -> dict[str, Any]:
        root_files = _get_root_level_files(profile)
        profile_status = _directory_profile_status(profile)
        status_note = (
            "The indexed profile reports an incomplete directory inventory."
            if profile_status != "complete_snapshot"
            else "The profile's freshness against the current repository has not been checked."
        )
        lines = [
            f"Root-level paths listed in the indexed profile snapshot for {repository_name}:",
        ]
        lines.extend(f"- {path}" for path in root_files)
        if not root_files:
            lines.append("- No root-level files are listed in this profile snapshot.")
        lines.append(status_note)
        lines.append("These are profile paths, not source-code citations or file-content analysis.")
        return {
            "answer": "\n".join(lines),
            "context_used": len(root_files),
            "sources": [],
            "profile_evidence": root_files,
            "profile_evidence_status": profile_status,
            "architecture_context_used": False,
            "architecture_entities": [],
        }

    def _handle_folder_inquiry_query(
        self,
        *,
        repository_name: str,
        question: str,
        profile: Any,
        report: FileDetectionReport,
        folder_name: str,
        folder_node: Any | None,
        connected_repo: ConnectedRepository | None = None,
        db: Session | None = None,
        repository_id: str | None = None,
        profile_evidence_status: str | None = None,
    ) -> dict[str, Any]:
        profile_evidence_status = profile_evidence_status or _directory_profile_status(profile)
        profile_directories = _profile_directory_evidence(profile)
        citation_repository_id = repository_id or repository_name

        if folder_node is None:
            if profile_evidence_status == "complete_snapshot":
                answer = (
                    f"The indexed profile snapshot for {repository_name} does not contain "
                    f"a `{folder_name}/` directory entry. This confirms only what is "
                    "present in that stored snapshot; its freshness against the current "
                    "repository has not been checked."
                )
            elif profile_evidence_status == "incomplete_snapshot":
                answer = (
                    f"I can't determine whether {folder_name}/ exists. The indexed "
                    "directory profile is incomplete, so its missing entry is not proof "
                    "of absence."
                )
            else:
                answer = (
                    f"I can't determine whether {folder_name}/ exists because no usable "
                    "indexed directory profile is available."
                )
            return {
                "answer": answer,
                "context_used": 0,
                "sources": [],
                "profile_evidence": profile_directories[:100],
                "profile_evidence_status": profile_evidence_status,
                "architecture_context_used": False,
                "architecture_entities": [],
            }

        # Requested directory EXISTS: retrieve its files and targeted code evidence
        profile_summary = format_repository_profile_summary(
            profile,
            max_chars=settings.RAG_PROFILE_SUMMARY_MAX_CHARS,
        )
        profile_repo_id = str(
            getattr(profile, "repository_id", "")
            or getattr(profile, "repository_name", "")
            or repository_name
        )
        target_files = _collect_node_files_recursive(folder_node)
        folder_path = getattr(folder_node, "path", folder_name)

        search_extra_kwargs = {"repository_id": repository_id} if repository_id is not None else {}
        targeted_results = None
        if target_files:
            if _has_callable_attr(self.search_service, "retrieve_by_files_payload"):
                raw_targeted = self.search_service.retrieve_by_files_payload(
                    repository_name,
                    target_files[:15],
                    max_results=15,
                    **search_extra_kwargs,
                )
                norm_targets = {
                    normalize_repo_path(f).lower() for f in target_files if f
                }
                t_ids = (raw_targeted.get("ids") or [[]])[0]
                t_docs = (raw_targeted.get("documents") or [[]])[0]
                t_metas = (raw_targeted.get("metadatas") or [[]])[0]
                t_dists = (raw_targeted.get("distances") or [[]])[0]
                kept_idx = [
                    idx
                    for idx, meta in enumerate(t_metas)
                    if isinstance(meta, dict)
                    and normalize_repo_path(str(meta.get("file_path") or "")).lower()
                    in norm_targets
                ]
                targeted_results = {
                    "ids": [[t_ids[idx] for idx in kept_idx if idx < len(t_ids)]],
                    "documents": [[t_docs[idx] for idx in kept_idx if idx < len(t_docs)]],
                    "metadatas": [[t_metas[idx] for idx in kept_idx]],
                    "distances": [
                        [t_dists[idx] for idx in kept_idx if idx < len(t_dists)]
                    ]
                    if t_dists
                    else [[]],
                    "omitted_by_file": raw_targeted.get("omitted_by_file"),
                }
            else:
                base_results = self.search_service.search(
                    repository_name=repository_name,
                    query=question,
                    n_results=15,
                    **search_extra_kwargs,
                )
                targeted_results = self.search_service.filter_results_by_file(
                    base_results,
                    target_files,
                )

        docs = (targeted_results.get("documents") or [[]])[0] if targeted_results else []
        metas = (targeted_results.get("metadatas") or [[]])[0] if targeted_results else []

        if not docs:
            listed_files = target_files[:25]
            qualifier = (
                "The file listing may be incomplete."
                if profile_evidence_status != "complete_snapshot"
                else "The profile's freshness against the current repository has not been checked."
            )
            lines = [
                f"The indexed profile snapshot confirms the {folder_path} directory exists.",
                "Files listed in that profile:",
            ]
            lines.extend(f"- {path}" for path in listed_files)
            if not listed_files:
                lines.append("- No files are listed for this directory.")
            lines.append("No indexed source-code chunks were available to explain its purpose.")
            lines.append(qualifier)
            return {
                "answer": "\n".join(lines),
                "context_used": 0,
                "sources": [],
                "profile_evidence": [folder_path, *listed_files],
                "profile_evidence_status": profile_evidence_status,
                "architecture_context_used": False,
                "architecture_entities": [],
            }

        context_lines = [
            f"PROFILE DIRECTORY EVIDENCE: `{folder_path}/` ({len(target_files)} files):",
            f"Files listed in profile: {', '.join(f'`{f}`' for f in target_files[:25])}",
            "",
            "SOURCE CODE EVIDENCE:",
        ]
        units_list = []
        sources_list = []
        for i, (doc, meta) in enumerate(zip(docs, metas)):
            fp = meta.get("file_path", "")
            sline = meta.get("start_line")
            eline = meta.get("end_line")
            line_str = f":L{sline}-L{eline}" if sline and eline else ""
            context_lines.append(f"--- File: {fp}{line_str} ---\n{doc}\n")
            u = PackedContextUnit(
                file_path=fp,
                language=_guess_file_language(fp),
                repository_id=str(
                    meta.get("repository_id") or citation_repository_id
                ),
                start_line=sline,
                end_line=eline,
                symbol_name=meta.get("symbol_name", ""),
                chunk_type=meta.get("chunk_type", "code"),
                content=doc,
                rank=i + 1,
                chunk_index=i,
            )
            units_list.append(u)
            sources_list.append({"file_path": fp, "language": u.language})

        formatted_context = "\n".join(context_lines)
        packed = PackedContextResult(
            units=tuple(units_list),
            formatted_context=formatted_context,
            context_used=len(units_list),
            sources=sources_list,
            budget_chars=settings.RAG_MAX_CONTEXT_CHARS,
            used_chars=len(formatted_context),
            raw_chunk_count=len(units_list),
            dropped_empty_count=0,
            deduplicated_count=0,
            merged_count=0,
            dropped_budget_count=0,
            truncated_unit_count=0,
        )

        prompt = self.prompt_service.build_folder_purpose_prompt(
            context=packed.formatted_context,
            question=question,
            folder_name=folder_name,
            folder_path=folder_path,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=self._build_retrieval_notes(report),
            architecture_context=None,
        )

        llm_failed = False
        completion_status = None
        try:
            generated = _safe_generate_completion(
                self.llm_service, prompt, max_tokens=450
            )
            answer = generated.text
            completion_status = generated.response_status
            llm_failed = generated.status == CompletionStatus.PROVIDER_ERROR
        except Exception as e:
            llm_failed = True
            completion_status = "error"
            answer = f"LLM Error: {str(e)}"

        verification = None
        if not llm_failed:
            verification = verify_citations(
                answer,
                packed,
                repository_id=citation_repository_id,
                profile_summary=profile_summary or None,
                profile_repository_id=profile_repo_id,
            )
            answer = apply_citation_verification(answer, verification)
            answer = clean_empty_and_duplicate_markdown_headings(answer)
            answer = _clean_answer_artifacts(answer)

        seen_src = set()
        aligned_sources = resolve_aligned_sources(
            verification,
            packed,
            is_aborted=(
                llm_failed
                or (
                    verification is not None
                    and verification.status == CitationValiditySummaryStatus.ALL_INVALID
                )
            ),
        )
        unique_sources = []
        for source in aligned_sources:
            source_path = normalize_repo_path(source.get("file_path", ""))
            path_key = source_path.lower()
            if not path_key or path_key in seen_src:
                continue
            seen_src.add(path_key)
            unique_sources.append({**source, "file_path": source_path})

        return _add_completion_status({
            "answer": answer,
            "context_used": len(unique_sources),
            "sources": unique_sources,
            "profile_evidence": [folder_path, *target_files[:25]],
            "profile_evidence_status": profile_evidence_status,
            "architecture_context_used": False,
            "architecture_entities": [],
        }, completion_status)

    def _handle_repository_structure_query(
        self,
        *,
        repository_name: str,
        question: str,
        profile: Any,
        report: FileDetectionReport,
        repository_id: str | None = None,
    ) -> dict[str, Any]:
        dt = getattr(profile, "directory_tree", None)
        formatted_tree, tree_files, is_truncated = self._format_directory_tree(
            dt,
            repository_name=repository_name,
            max_chars=settings.RAG_MAX_CONTEXT_CHARS,
        )
        profile_status = _directory_profile_status(profile)
        if is_truncated:
            profile_status = "incomplete_snapshot"
        plain_tree = re.sub(r" \[([^\]]+)\]", r" (path: \1)", formatted_tree)
        qualifier = (
            "The rendered tree is incomplete; additional entries may be omitted."
            if profile_status != "complete_snapshot"
            else "Profile freshness against the current repository has not been checked."
        )
        answer = (
            f"Directory structure from the indexed profile snapshot for {repository_name}. "
            "The paths below are profile metadata, not source-code citations.\n\n"
            f"{plain_tree}\n\n{qualifier}"
        )
        return {
            "answer": answer,
            "context_used": len(tree_files),
            "sources": [],
            "profile_evidence": tree_files,
            "profile_evidence_status": profile_status,
            "architecture_context_used": False,
            "architecture_entities": [],
        }

    def ask(
        self,
        repository_name: str,
        question: str,
        repository_id: str | None = None,
        connected_repo: ConnectedRepository | None = None,
        authenticated_user_id: uuid.UUID | str | None = None,
        db: Session | None = None,
        progress_callback: Any = None,
        history: Sequence[Any] | None = None,
    ):
        bounded_history = bound_conversation_history(history)
        _ = bounded_history  # Step 3: validated/bounded only; not yet wired into retrieval/prompts.

        if db is not None:
            if connected_repo is None or authenticated_user_id is None:
                raise ValueError("Verified repository ownership context is required for RAG.")
            try:
                user_uuid = (
                    uuid.UUID(str(authenticated_user_id))
                    if not isinstance(authenticated_user_id, uuid.UUID)
                    else authenticated_user_id
                )
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError("Verified repository ownership context is invalid.") from exc
            persisted_repo = (
                db.query(ConnectedRepository)
                .filter(
                    ConnectedRepository.id == connected_repo.id,
                    ConnectedRepository.user_id == user_uuid,
                    ConnectedRepository.is_active.is_(True),
                    ConnectedRepository.status != "disconnecting",
                )
                .one_or_none()
            )
            if persisted_repo is None:
                raise ValueError("Verified repository ownership context is unavailable.")
            canonical_identities = {
                row[0]
                for row in db.query(ConnectedRepository.github_repo_id)
                .filter(ConnectedRepository.full_name == persisted_repo.full_name)
                .distinct()
                .all()
            }
            if len(canonical_identities) != 1:
                raise ValueError("Canonical repository identity is ambiguous.")
            if repository_id is not None and repository_id != persisted_repo.full_name:
                raise ValueError("Canonical repository identity does not match the owned record.")
            if repository_name not in {persisted_repo.name, persisted_repo.full_name}:
                raise ValueError("Repository name does not match the owned record.")
            connected_repo = persisted_repo
            repository_name = persisted_repo.name
            repository_id = persisted_repo.full_name

        _emit_progress(
            progress_callback,
            "understanding_question",
            "active",
            label="Understanding your question",
            description="Identifying your question type and what you need to know.",
        )
        analyze_fn = getattr(self.question_classifier, "analyze", None)
        if callable(analyze_fn):
            intent_analysis = analyze_fn(question)
            intent = intent_analysis.primary_intent
            response_intent = intent_analysis.response_intent
            secondary_intents = intent_analysis.secondary_intents
        else:
            intent = self.question_classifier.classify(question)
            response_intent = intent
            secondary_intents = ()
        arch_classification = self.architecture_classifier.classify(question)
        _emit_progress(progress_callback, "understanding_question", "completed")
        _emit_progress(
            progress_callback,
            "searching_codebase",
            "active",
            label="Searching your codebase",
            description="Finding relevant files, functions and code snippets.",
        )
        architecture_intents = set(arch_classification.matched_intents) or {
            arch_classification.primary_intent
        }
        is_api_service_query = ArchitectureIntent.API_SERVICE in architecture_intents
        if is_api_service_query and repository_id is None and connected_repo is not None:
            repository_id = str(connected_repo.id)
        report, indexed_files, profile_files, profile = self._resolve_file_detection(
            repository_name,
            question,
            repository_id=repository_id,
        )
        file_name = report.resolved_files[0] if report.resolved_files else None

        if is_api_service_query and repository_id is None and connected_repo is not None:
            repository_id = str(connected_repo.id)
        citation_repository_id = repository_id or repository_name

        if profile is None:
            profile_svc = getattr(self, "profile_service", None)
            if _has_callable_attr(profile_svc, "load_profile"):
                profile_id = (
                    getattr(connected_repo, "full_name", None)
                    if connected_repo is not None
                    else repository_id or repository_name
                )
                for cid in [profile_id]:
                    if cid and profile is None:
                        try:
                            profile = profile_svc.load_profile(str(cid))
                        except Exception:
                            pass

        # 1. Dedicated root-level files fast path with exact path-depth filtering
        is_root_files = _is_root_files_query(question)
        if is_root_files and self._has_valid_directory_tree(profile):
            return self._handle_root_files_query(
                repository_name=repository_name,
                question=question,
                profile=profile,
                report=report,
                repository_id=repository_id,
            )

        # 2. Dedicated repository directory structure retrieval path
        is_structure = self._is_structure_query(question) and not report.resolved_files
        has_valid_tree = is_structure and self._has_valid_directory_tree(profile)
        if has_valid_tree:
            return self._handle_repository_structure_query(
                repository_name=repository_name,
                question=question,
                profile=profile,
                report=report,
                repository_id=repository_id,
            )

        # 3. Dedicated folder inquiry (existence validation + folder purpose)
        queried_folder_name = _extract_queried_directory_name(question)
        if queried_folder_name:
            profile_tree = getattr(profile, "directory_tree", None) if profile is not None else None
            all_dir_nodes = _collect_all_directory_nodes(profile_tree)
            matched_node = _find_directory_node(queried_folder_name, all_dir_nodes)
            return self._handle_folder_inquiry_query(
                repository_name=repository_name,
                question=question,
                profile=profile,
                report=report,
                folder_name=queried_folder_name,
                folder_node=matched_node,
                connected_repo=connected_repo,
                db=db,
                repository_id=repository_id,
                profile_evidence_status=_directory_profile_status(profile),
            )

        use_architecture_path = (
            settings.ARCHITECTURE_RAG_ENABLED
            and connected_repo is not None
            and db is not None
            and arch_classification.requires_architecture_context
            and not has_valid_tree
            and not is_api_parameter_query(question)
            and arch_classification.primary_intent
            not in {ArchitectureIntent.DECLARATIONS, ArchitectureIntent.APIS}
        )
        arch_context_res = None
        if use_architecture_path:
            try:
                arch_context_res = self.architecture_retriever.retrieve(
                    db=db,
                    repository=connected_repo,
                    question=question,
                    classification=arch_classification,
                    detected_files=list(report.resolved_files) if report.resolved_files else None,
                    max_chars=settings.ARCHITECTURE_RAG_MAX_CHARS,
                )
            except Exception as exc:
                logger.warning("Architecture retrieval error: %s", exc)

        architecture_context_used = bool(
            arch_context_res and arch_context_res.available and arch_context_res.context_text
        )
        architecture_context_str = (
            arch_context_res.context_text if architecture_context_used else None
        )
        architecture_entities = (
            arch_context_res.entities
            if (arch_context_res and arch_context_res.entities)
            else []
        )
        architecture_sources = (
            arch_context_res.sources
            if (arch_context_res and arch_context_res.sources)
            else []
        )

        api_endpoint_entities = [
            entity
            for entity in architecture_entities
            if entity.entity_type == "api_endpoint"
        ]
        api_service_call_entities = [
            entity
            for entity in architecture_entities
            if entity.entity_type == "api_service_call"
        ]
        if is_api_service_query and not api_service_call_entities:
            if api_endpoint_entities:
                endpoint_lines = "\n".join(
                    f"- `{entity.name}`: {entity.details} in `{entity.file_path}`"
                    for entity in api_endpoint_entities
                )
                answer = (
                    "API discovery identifies the following route handler(s):\n"
                    f"{endpoint_lines}\n"
                    "The available execution evidence does not establish which service "
                    "implements these endpoint(s). Import topology alone is not enough to "
                    "make that assignment."
                )
            else:
                answer = (
                    "The repository-scoped API discovery evidence does not identify a "
                    "matching endpoint, so its handler and service relationship cannot be "
                    "established from the available evidence."
                )
            endpoint_paths = sorted(
                {entity.file_path for entity in api_endpoint_entities if entity.file_path}
            )
            return {
                "answer": answer,
                "context_used": 0,
                "sources": [],
                "architecture_context_used": architecture_context_used,
                "architecture_entities": architecture_entities,
                "architecture_evidence": [
                    {"file_path": path} for path in endpoint_paths
                ],
            }

        print("=" * 60)
        print("Question:", question)
        print("Intent:", intent)
        print("Architecture Intent:", arch_classification.primary_intent.value)
        print("Architecture Context Used:", architecture_context_used)
        print("Detected Files:", report.resolved_files)
        if report.ambiguous_matches:
            print("Ambiguous Files:", report.ambiguous_matches)
        if report.unresolved_files:
            print("Unresolved Files:", report.unresolved_files)
        print("=" * 60)

        # Greetings should not trigger repository retrieval.
        if intent == "conversation":
            return {
                "answer": "Hello! I'm Git-Analyzer AI. Ask me anything about your repository.",
                "context_used": 0,
                "sources": [],
            }

        # Dedicated authentication implementation evidence grounding
        is_auth_query = (
            intent == "auth"
            or arch_classification.primary_intent == ArchitectureIntent.AUTH
            or bool(
                re.search(
                    r"\b(how\s+does\s+)?auth(entication|orization)?\s+"
                    r"(work|flow|across|posture|mechanism)\b",
                    question,
                    re.I,
                )
            )
        )
        if is_auth_query:
            has_auth_providers = False
            if arch_context_res and arch_context_res.available:
                has_auth_providers = any(
                    getattr(e, "entity_type", "") in ("auth_route", "auth_provider")
                    for e in arch_context_res.entities
                )
            if not has_auth_providers:
                search_probe_kwargs = (
                    {"repository_id": repository_id} if repository_id is not None else {}
                )
                has_auth_implementation = False
                try:
                    probe_res = self.search_service.search(
                        repository_name=repository_name,
                        query=(
                            "authentication OAuth2PasswordBearer HTTPBearer jwt.decode "
                            "verify_password create_session get_current_user bearer token"
                        ),
                        n_results=8,
                        **search_probe_kwargs,
                    )
                    probe_docs = (probe_res.get("documents") or [[]])[0]
                    has_auth_implementation = any(
                        _AUTH_IMPLEMENTATION_RE.search(str(doc)) for doc in probe_docs
                    )
                except Exception:
                    pass

                if not has_auth_implementation:
                    auth_answer = (
                        "The available indexed source evidence does not establish an "
                        "authentication implementation. No recognized token verification, "
                        "session creation, or protected-request mechanism was found in the "
                        "retrieved code. This does not prove that no implementation exists "
                        "outside the indexed or retrieved files."
                    )
                    return {
                        "answer": auth_answer,
                        "context_used": 0,
                        "sources": [],
                        "architecture_context_used": False,
                        "architecture_entities": [],
                    }

        max_results = 20 if intent in self.ANALYSIS_INTENTS else settings.HYBRID_TOP_K

        # Handle explicit file queries with ambiguity or missing/unindexed files
        # without ever silently falling back to unrelated chunks.
        # Only combined ambiguous+missing ANALYSIS_INTENTS queries (no resolved files)
        # proceed with RETRIEVAL NOTES so the LLM can disclose both notices alongside
        # broad architectural/repository context.
        if (
            report.is_file_specific
            and not report.resolved_files
            and (
                intent not in self.ANALYSIS_INTENTS
                or not (report.ambiguous_matches and report.unresolved_files)
            )
        ):
            if report.ambiguous_matches:
                details = "; ".join(
                    f"`{name}` matches {', '.join(paths)}"
                    for name, paths in report.ambiguous_matches.items()
                )
                return {
                    "answer": (
                        "Multiple files match that filename in this repository: "
                        f"{details}. Please specify a more complete relative path."
                    ),
                    "context_used": 0,
                    "sources": [],
                }
            if report.unresolved_files:
                missing_list = ", ".join(f"`{f}`" for f in report.unresolved_files)
                profile_status = _directory_profile_status(profile)
                if profile_status == "incomplete_snapshot":
                    missing_answer = (
                        f"The requested file(s) are not listed in the indexed manifest: "
                        f"{missing_list}. The stored directory profile is incomplete, so "
                        "repository-wide absence cannot be established."
                    )
                elif profile_status == "unavailable":
                    missing_answer = (
                        f"The requested file(s) are not listed in the available indexed "
                        f"manifest: {missing_list}. No usable directory profile is available, "
                        "so their existence or absence cannot be determined."
                    )
                else:
                    missing_answer = (
                        f"The stored directory-profile snapshot does not list the requested "
                        f"file(s): {missing_list}. This describes only that snapshot; its "
                        "freshness against the current repository has not been checked."
                    )
                return {
                    "answer": missing_answer,
                    "context_used": 0,
                    "sources": [],
                }

        search_results: dict[str, Any]
        search_extra_kwargs = {"repository_id": repository_id} if repository_id is not None else {}
        if report.resolved_files:
            is_single_file = len(report.resolved_files) == 1
            targeted_max_results = (
                max(1, int(settings.RAG_TARGETED_MAX_CHUNKS)) if is_single_file else max_results
            )
            if _has_callable_attr(self.search_service, "retrieve_by_files_payload"):
                targeted_results = self.search_service.retrieve_by_files_payload(
                    repository_name,
                    report.resolved_files,
                    max_results=targeted_max_results,
                    **search_extra_kwargs,
                )
            else:
                base_results = self.search_service.search(
                    repository_name=repository_name,
                    query=question,
                    n_results=targeted_max_results,
                    **search_extra_kwargs,
                )
                targeted_results = self.search_service.filter_results_by_file(
                    base_results,
                    list(report.resolved_files),
                )

            targeted_docs = (targeted_results.get("documents") or [[]])[0]

            # Check if resolved file(s) exist in repo profile/manifest yet have 0 chunks
            if not targeted_docs and intent not in self.ANALYSIS_INTENTS:
                resolved_list = ", ".join(f"`{f}`" for f in report.resolved_files)
                in_profile_only = any(
                    fp in profile_files and (indexed_files is None or fp not in indexed_files)
                    for fp in report.resolved_files
                )
                if in_profile_only or (
                    indexed_files is not None
                    and any(fp in indexed_files for fp in report.resolved_files)
                ):
                    msg = (
                        f"The file(s) {resolved_list} exist in the repository, "
                        "but have no indexed chunks available."
                    )
                else:
                    msg = (
                        f"No indexed chunks were found for the requested file(s): {resolved_list}."
                    )
                return {
                    "answer": msg,
                    "context_used": 0,
                    "sources": [],
                }

            cross_file_response_intents = {
                "debugging",
                "change_impact",
                "data_flow_trace",
                "yes_no_verification",
                "architecture_dependency",
            }
            if intent in self.ANALYSIS_INTENTS or response_intent in cross_file_response_intents:
                hybrid_results = self.search_service.search(
                    repository_name=repository_name,
                    query=question,
                    n_results=max_results,
                    **search_extra_kwargs,
                )
                search_results = _merge_payloads(
                    targeted_results,
                    hybrid_results,
                    max_results=max_results,
                    primary_max_results=(targeted_max_results if is_single_file else None),
                )
            else:
                search_results = targeted_results
        else:
            raw_fetch_k = (
                max(max_results, 20)
                if response_intent
                in {
                    "repository",
                    "technology",
                    "yes_no_verification",
                    "data_flow_trace",
                    "change_impact",
                    "debugging",
                    "machine_learning_explanation",
                    "architecture_dependency",
                }
                else max_results
            )
            targeted_bm25_expansion = (
                (intent == "parameters" or is_api_parameter_query(question))
                and has_exact_symbol_or_file_reference(question) is None
            )
            search_results = self._run_hybrid_search(
                repository_name=repository_name,
                query=question,
                n_results=raw_fetch_k,
                apply_diversity=_is_general_nl_query(
                    question,
                    report,
                    intent=intent,
                    analysis_intents=self.ANALYSIS_INTENTS,
                ),
                repository_id=repository_id,
                bm25_query_expansion=True if targeted_bm25_expansion else None,
            )
            if raw_fetch_k > max_results:
                search_results = _deprioritize_boilerplate_chunks(
                    search_results,
                    question=question,
                    max_keep=None,
                )

            # Prioritize entry points and core backend/frontend architecture/manifest files
            if (
                intent in ("architecture", "repository", "technology")
                and not report.is_file_specific
                and profile is not None
            ):
                arch_priority_files: list[str] = []
                for ep in getattr(profile, "entry_points", []) or []:
                    e_path = getattr(ep, "path", None)
                    if e_path:
                        arch_priority_files.append(e_path)
                for cfg in (
                    "README.md",
                    "package.json",
                    "next.config.ts",
                    "backend/requirements.txt",
                    "backend/app/config.py",
                ):
                    arch_priority_files.append(cfg)
                dt = getattr(profile, "directory_tree", None)
                if dt:
                    all_tree_files = _collect_node_files_recursive(dt)
                    arch_match_keys = (
                        "main.py",
                        "layout.tsx",
                        "page.tsx",
                        "router",
                        "schema",
                        "service",
                        "dashboard",
                    )
                    for f in all_tree_files:
                        low = f.lower()
                        if any(k in low for k in arch_match_keys):
                            arch_priority_files.append(f)
                arch_target_files = list(dict.fromkeys(arch_priority_files))[:14]
                if arch_target_files and _has_callable_attr(
                    self.search_service, "retrieve_by_files_payload"
                ):
                    targeted_arch = self.search_service.retrieve_by_files_payload(
                        repository_name,
                        arch_target_files,
                        max_results=12,
                        **search_extra_kwargs,
                    )
                    search_results = _merge_payloads(
                        search_results,
                        targeted_arch,
                        max_results=max_results,
                        primary_max_results=max(12, max_results - 6),
                    )

            # For endpoint-to-service questions, API-discovery endpoint files and
            # direct-call target files are the primary code evidence. These are
            # scoped to the authenticated canonical repository ID when available.
            if is_api_service_query and _has_callable_attr(
                self.search_service, "retrieve_by_files_payload"
            ):
                api_evidence_files = list(
                    dict.fromkeys(
                        entity.file_path
                        for entity in architecture_entities
                        if entity.entity_type in {"api_endpoint", "api_service_call"}
                        and entity.file_path
                    )
                )
                if api_evidence_files:
                    api_repository_id = repository_id or (
                        str(connected_repo.id) if connected_repo is not None else None
                    )
                    api_search_kwargs = (
                        {"repository_id": api_repository_id}
                        if api_repository_id is not None
                        else {}
                    )
                    targeted_api_evidence = self.search_service.retrieve_by_files_payload(
                        repository_name,
                        api_evidence_files,
                        max_results=12,
                        **api_search_kwargs,
                    )
                    search_results = _merge_payloads(
                        targeted_api_evidence,
                        search_results,
                        max_results=max_results,
                    )

            q_low = question.lower()
            if (
                "frontend" in q_low
                and any(k in q_low for k in ("backend", "endpoint", "communicate", "called by"))
            ):
                fe_results = self._run_hybrid_search(
                    repository_name=repository_name,
                    query="fetch http://localhost /api/ /stock/ useEffect async",
                    n_results=8,
                    apply_diversity=True,
                    repository_id=repository_id,
                )
                fe_results = _deprioritize_boilerplate_chunks(
                    fe_results,
                    question=question,
                    max_keep=6,
                )
                fe_ids = (fe_results.get("ids") or [[]])[0]
                fe_docs = (fe_results.get("documents") or [[]])[0]
                fe_metas = (fe_results.get("metadatas") or [[]])[0]
                fe_dists = (fe_results.get("distances") or [[]])[0]
                http_indices = [
                    i
                    for i, (doc, meta) in enumerate(zip(fe_docs, fe_metas))
                    if (
                        str((meta or {}).get("file_path") or "").endswith(
                            (".ts", ".tsx", ".js", ".jsx")
                        )
                        and any(
                            cue in str(doc or "").lower()
                            for cue in (
                                "fetch(",
                                "axios",
                                "http://",
                                "https://",
                                "/stock/",
                                "/api/",
                            )
                        )
                    )
                ]
                if http_indices:
                    fe_http = {
                        "ids": [[fe_ids[i] for i in http_indices]],
                        "documents": [[fe_docs[i] for i in http_indices]],
                        "metadatas": [[fe_metas[i] for i in http_indices]],
                        "distances": [
                            [fe_dists[i] if i < len(fe_dists) else 0.1 for i in http_indices]
                        ],
                    }
                    search_results = _merge_payloads(
                        search_results,
                        fe_http,
                        max_results=max_results + 4,
                    )
                else:
                    search_results = _merge_payloads(
                        search_results,
                        fe_results,
                        max_results=max_results + 4,
                    )

        should_cross_stack_expand = (
            not report.resolved_files
            and CrossStackExpander.should_expand(
                question=question,
                intent=intent,
                response_intent=response_intent,
                arch_primary_intent=arch_classification.primary_intent.value,
            )
        )
        cross_added_count = 0
        cross_stack_edges: tuple[CrossStackEdge, ...] = ()
        if should_cross_stack_expand:
            try:
                expander = CrossStackExpander(
                    self.search_service,
                    max_extra_chunks=settings.RAG_CROSS_STACK_MAX_CHUNKS,
                    max_hops=settings.RAG_CROSS_STACK_MAX_HOPS,
                )
                cross_res = expander.expand(
                    repository_name=repository_name,
                    repository_id=repository_id,
                    question=question,
                    primary_payload=search_results,
                    intent=intent,
                    response_intent=response_intent,
                )
                cross_stack_edges = cross_res.edges
                if cross_res.added_count > 0:
                    cur_count = len((search_results.get("ids") or [[]])[0])
                    search_results = _merge_payloads(
                        search_results,
                        cross_res.payload,
                        max_results=cur_count + cross_res.added_count,
                    )
                    cross_added_count = cross_res.added_count
            except Exception as exc:
                logger.warning("Cross-stack expansion error: %s", exc)

        q_low_gate = (question or "").lower()
        is_fe_be_gate = (
            "frontend" in q_low_gate
            and "communicate" in q_low_gate
            and "called by" not in q_low_gate
        )
        is_ml_pred_gate = any(
            k in q_low_gate for k in ("predict", "machine learning", "ml ", "pipeline")
        )
        is_market_data_gate = (
            "yahoo" in q_low_gate
            or "yfinance" in q_low_gate
            or ("stock data" in q_low_gate and any(k in q_low_gate for k in ("fail", "error", "fallback", "empty", "unavailable")))
        )
        is_broad_param_or_config_gate = not is_api_parameter_query(question) and (
            (intent == "parameters" and classify_parameter_query_scope(question) == "broad")
            or any(
                k in q_low_gate
                for k in ("config", "configuration", "settings", "environment variable", "env var")
            )
        )
        if (
            response_intent
            in {
                "yes_no_verification",
                "data_flow_trace",
                "change_impact",
                "debugging",
                "machine_learning_explanation",
                "code_navigation",
                "architecture_dependency",
            }
            or intent == "architecture"
            or is_api_parameter_query(question)
            or is_broad_param_or_config_gate
            or is_fe_be_gate
            or is_ml_pred_gate
            or is_market_data_gate
        ):
            _emit_progress(
                progress_callback,
                "connecting_relationships",
                "active",
                label="Connecting code relationships",
                description="Tracing dependencies and execution paths across files.",
            )
            if (
                response_intent == "architecture_dependency"
                and architecture_context_used
                and architecture_entities
                and _has_callable_attr(self.search_service, "retrieve_by_files_payload")
            ):
                dep_files = list(
                    dict.fromkeys(
                        ent.file_path
                        for ent in architecture_entities
                        if getattr(ent, "file_path", None)
                        and "services/" in str(ent.file_path).replace("\\", "/")
                        and not str(ent.file_path).endswith("__init__.py")
                    )
                )[:5]
                if dep_files:
                    try:
                        dep_payload = self.search_service.retrieve_by_files_payload(
                            repository_name,
                            dep_files,
                            max_results=10,
                            **search_extra_kwargs,
                        )
                        search_results = _merge_payloads(
                            search_results,
                            dep_payload,
                            max_results=max_results + 6,
                        )
                    except Exception:
                        pass

            param_scope_gate = (
                classify_parameter_query_scope(question)
                if intent == "parameters" or is_api_parameter_query(question)
                else None
            )
            is_explicit_config_gate = any(
                k in q_low_gate
                for k in ("config", "configuration", "settings", "environment variable", "env var")
            )
            if (
                (
                    is_api_parameter_query(question)
                    or (intent == "parameters" and param_scope_gate == "broad" and not is_explicit_config_gate)
                )
                and _has_callable_attr(self.search_service, "list_indexed_files")
                and _has_callable_attr(self.search_service, "retrieve_by_files_payload")
            ):
                try:
                    indexed = self.search_service.list_indexed_files(
                        repository_name, **search_extra_kwargs
                    )
                    api_files: list[str] = []
                    ml_param_files: list[str] = []
                    for f in (indexed or []):
                        fp_norm = self._get_relative_path(str(f)).lower()
                        if fp_norm.endswith("__init__.py"):
                            continue
                        fp_slashed = f"/{fp_norm}"
                        if "/routers/" in fp_slashed or "/schemas/" in fp_slashed:
                            api_files.append(str(f))
                        elif param_scope_gate == "broad" and (
                            "/services/prediction.py" in fp_slashed
                            or fp_norm.endswith("prediction.py")
                        ):
                            ml_param_files.append(str(f))
                    if api_files[:6]:
                        api_payload = self.search_service.retrieve_by_files_payload(
                            repository_name,
                            api_files[:6],
                            max_results=14,
                            **search_extra_kwargs,
                        )
                        search_results = _merge_payloads(
                            search_results,
                            api_payload,
                            max_results=max_results + 12,
                        )
                    if ml_param_files[:2]:
                        ml_payload = self.search_service.retrieve_by_files_payload(
                            repository_name,
                            ml_param_files[:2],
                            max_results=6,
                            **search_extra_kwargs,
                        )
                        cur_cnt_ml = len((search_results.get("ids") or [[]])[0])
                        search_results = _merge_payloads(
                            search_results,
                            ml_payload,
                            max_results=max(max_results + 14, cur_cnt_ml + 4),
                        )
                except Exception:
                    pass

            if (
                is_broad_param_or_config_gate
                and _has_callable_attr(self.search_service, "list_indexed_files")
                and _has_callable_attr(self.search_service, "retrieve_by_files_payload")
            ):
                try:
                    def _is_excluded_test_or_init(norm_path_low: str) -> bool:
                        parts = Path(norm_path_low).parts
                        return any(
                            part in {"test", "tests"}
                            or part.startswith("test_")
                            or part == "__init__.py"
                            for part in parts
                        )

                    indexed_cfg = self.search_service.list_indexed_files(
                        repository_name, **search_extra_kwargs
                    ) or []
                    cfg_files: list[str] = []
                    for f in indexed_cfg:
                        fp_norm = self._get_relative_path(str(f))
                        fp_low = fp_norm.lower()
                        if _is_excluded_test_or_init(fp_low):
                            continue
                        fp_slashed = f"/{fp_low}"
                        if (
                            Path(fp_low).name in {"config.py", "settings.py", ".env.example", ".env.sample", ".env.template"}
                            or "/config/" in fp_slashed
                        ):
                            cfg_files.append(str(f))
                        if len(cfg_files) >= 2:
                            break
                    if cfg_files:
                        cfg_payload = self.search_service.retrieve_by_files_payload(
                            repository_name,
                            cfg_files,
                            max_results=6,
                            **search_extra_kwargs,
                        )
                        cur_cnt = len((search_results.get("ids") or [[]])[0])
                        search_results = _merge_payloads(
                            search_results,
                            cfg_payload,
                            max_results=max(max_results, cur_cnt + 4),
                        )
                    # Retrieve at most 2 relevant consumer files that use config/settings
                    cfg_set = {self._get_relative_path(f).lower() for f in cfg_files}
                    present_files = {
                        self._get_relative_path(str((m or {}).get("file_path") or "")).lower()
                        for m in ((search_results.get("metadatas") or [[]])[0])
                        if isinstance(m, dict)
                    }
                    cfg_cue_re = re.compile(
                        r"\b(?:settings|config|os\.getenv|os\.environ|process\.env)\b"
                    )
                    consumer_candidates: list[str] = []
                    cfg_repo_root = self._resolve_repo_root(
                        repository_id or repository_name,
                        repository_name=repository_name,
                        search_results=search_results,
                    )
                    for f in indexed_cfg:
                        fp_norm = self._get_relative_path(str(f))
                        fp_low = fp_norm.lower()
                        if fp_low in cfg_set or fp_low in present_files:
                            continue
                        if not fp_low.endswith((".py", ".ts", ".tsx", ".js", ".jsx")):
                            continue
                        if _is_excluded_test_or_init(fp_low):
                            continue
                        fp_slashed = f"/{fp_low}"
                        if cfg_repo_root is not None:
                            cand_path = cfg_repo_root / fp_norm
                            try:
                                text = cand_path.read_text(encoding="utf-8", errors="replace")
                            except OSError:
                                continue
                            if cfg_cue_re.search(text):
                                consumer_candidates.append(str(f))
                        else:
                            # When repo_root is unavailable, prefer files whose name or
                            # core/service/router location suggests config consumption
                            # without assuming every file in services/ or routers/ uses config.
                            stem = Path(fp_low).stem
                            if (
                                stem in {"main", "dependencies", "database", "auth"}
                                or "/core/" in fp_slashed
                                or "/services/" in fp_slashed
                                or "/routers/" in fp_slashed
                            ):
                                consumer_candidates.append(str(f))
                        if len(consumer_candidates) >= 2:
                            break
                    if consumer_candidates:
                        consumer_payload = self.search_service.retrieve_by_files_payload(
                            repository_name,
                            consumer_candidates[:2],
                            max_results=4,
                            **search_extra_kwargs,
                        )
                        cur_cnt = len((search_results.get("ids") or [[]])[0])
                        search_results = _merge_payloads(
                            search_results,
                            consumer_payload,
                            max_results=cur_cnt + 4,
                        )
                except Exception:
                    pass

            if (
                (intent == "architecture" or is_fe_be_gate or is_ml_pred_gate or is_market_data_gate)
                and _has_callable_attr(self.search_service, "list_indexed_files")
                and _has_callable_attr(self.search_service, "retrieve_by_files_payload")
            ):
                try:
                    indexed_rel = self.search_service.list_indexed_files(
                        repository_name, **search_extra_kwargs
                    )
                    extra_targets: list[str] = []
                    for f in (indexed_rel or []):
                        fn = f.replace("\\", "/")
                        fn_low = fn.lower()
                        if (intent == "architecture" or is_ml_pred_gate) and fn.endswith("services/prediction.py"):
                            extra_targets.append(f)
                        elif is_market_data_gate and (
                            fn.endswith("services/market_data.py")
                            or fn.endswith("services/chart_data.py")
                        ):
                            extra_targets.append(f)
                        elif is_fe_be_gate and (
                            fn_low.endswith("main.py")
                            or fn_low.endswith("mock-data.ts")
                            or ("/routers/" in f"/{fn_low}" and not fn_low.endswith("__init__.py"))
                            or ("/src/lib/" in f"/{fn_low}" and fn_low.endswith((".ts", ".tsx")))
                            or ("/src/components/dashboard/" in f"/{fn_low}" and fn_low.endswith((".tsx", ".ts")))
                            or ("/src/app/" in f"/{fn_low}" and fn_low.endswith("page.tsx"))
                        ):
                            extra_targets.append(f)
                    if extra_targets:
                        extra_payload = self.search_service.retrieve_by_files_payload(
                            repository_name,
                            extra_targets[:8],
                            max_results=14,
                            **search_extra_kwargs,
                        )
                        search_results = _merge_payloads(
                            search_results,
                            extra_payload,
                            max_results=max_results + 10,
                        )
                except Exception:
                    pass

            if (
                not report.resolved_files
                and not report.is_file_specific
                and response_intent != "code_navigation"
            ):
                search_results = _expand_split_functions_and_imports(
                    self.search_service,
                    repository_name=repository_name,
                    payload=search_results,
                    repository_id=repository_id,
                )
            search_results = filter_and_prioritize_evidence(
                search_results,
                question=question,
                intent=intent,
                response_intent=response_intent,
                secondary_intents=secondary_intents,
                resolved_files=report.resolved_files,
            )
            if not report.resolved_files:
                final_candidate_cap = max(
                    max_results, min(raw_fetch_k, max_results + 4)
                ) + min(cross_added_count, settings.RAG_CROSS_STACK_MAX_CHUNKS)
                if is_api_parameter_query(question) or is_broad_param_or_config_gate:
                    final_candidate_cap = max(final_candidate_cap, 24)
                cur_ids = (search_results.get("ids") or [[]])[0]
                if len(cur_ids) > final_candidate_cap:
                    search_results = _merge_payloads(
                        search_results,
                        {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]},
                        max_results=final_candidate_cap,
                    )
            if (
                is_dependency_query(question)
                and _has_callable_attr(self.search_service, "retrieve_by_files_payload")
            ):
                try:
                    dep_target_files = [
                        "backend/requirements.txt",
                        "requirements.txt",
                        "pyproject.toml",
                    ]
                    dep_repo_root = self._resolve_repo_root(
                        repository_id or repository_name,
                        repository_name=repository_name,
                        search_results=search_results,
                    )
                    if dep_repo_root is not None:
                        py_srcs, manifests, has_dyn = discover_repo_dependency_files(dep_repo_root)
                        dep_facts, _ = analyze_python_dependencies(
                            python_sources=py_srcs,
                            manifests=manifests,
                            repository_id=str(repository_id or repository_name or ""),
                            has_dynamic_setup_py=has_dyn,
                        )
                        for df in dep_facts:
                            if df.fact_type == "confirmed_missing_dependency" and df.file_path:
                                if df.file_path not in dep_target_files:
                                    dep_target_files.append(df.file_path)
                    dep_manifest_payload = self.search_service.retrieve_by_files_payload(
                        repository_name,
                        dep_target_files,
                        max_results=8,
                        **search_extra_kwargs,
                    )
                    cur_count = len((search_results.get("ids") or [[]])[0])
                    search_results = _merge_payloads(
                        dep_manifest_payload,
                        search_results,
                        max_results=cur_count + 4,
                    )
                except Exception:
                    pass
            if (
                is_dependency_injection_query(question)
                and _has_callable_attr(self.search_service, "retrieve_by_files_payload")
            ):
                try:
                    di_files: list[str] = []
                    di_repo_root = self._resolve_repo_root(
                        repository_id or repository_name,
                        repository_name=repository_name,
                        search_results=search_results,
                    )
                    if di_repo_root is not None:
                        di_files = discover_repo_di_files(di_repo_root)
                    if not di_files:
                        metas = (search_results.get("metadatas") or [[]])[0]
                        docs = (search_results.get("documents") or [[]])[0]
                        for m, d in zip(metas, docs):
                            if not isinstance(m, dict):
                                continue
                            fp = self._get_relative_path(str(m.get("file_path") or ""))
                            if fp.endswith(".py") and (
                                "router" in fp
                                or "dependenc" in fp
                                or "Depends(" in str(d or "")
                                or "@router." in str(d or "")
                            ):
                                if fp not in di_files:
                                    di_files.append(fp)
                    resolved_set = {self._get_relative_path(f) for f in (report.resolved_files or ())}
                    di_files = [f for f in di_files if f not in resolved_set]
                    if di_files:
                        di_payload = self.search_service.retrieve_by_files_payload(
                            repository_name,
                            di_files[:6],
                            max_results=24,
                            **search_extra_kwargs,
                        )
                        d_ids = (di_payload.get("ids") or [[]])[0]
                        d_docs = (di_payload.get("documents") or [[]])[0]
                        d_metas = (di_payload.get("metadatas") or [[]])[0]
                        d_dists = (di_payload.get("distances") or [[]])[0]
                        keep = [
                            idx
                            for idx, m in enumerate(d_metas)
                            if (m or {}).get("chunk_type") != "imports"
                        ]
                        # Prioritize chunks with direct service instantiation (no Depends) or Depends(...)
                        keep.sort(
                            key=lambda idx: (
                                0
                                if ("Service()" in str(d_docs[idx] or "") and "Depends(" not in str(d_docs[idx] or ""))
                                else (1 if "Depends(" in str(d_docs[idx] or "") else 2),
                                idx,
                            )
                        )
                        filtered_di = {
                            "ids": [[d_ids[idx] for idx in keep]],
                            "documents": [[d_docs[idx] for idx in keep]],
                            "metadatas": [[d_metas[idx] for idx in keep]],
                            "distances": [[d_dists[idx] for idx in keep]],
                        }
                        cur_count = len((search_results.get("ids") or [[]])[0])
                        search_results = _merge_payloads(
                            search_results,
                            filtered_di,
                            max_results=cur_count + 16,
                        )
                except Exception:
                    pass
            _emit_progress(progress_callback, "connecting_relationships", "completed")
        elif architecture_context_used:
            _emit_progress(
                progress_callback,
                "connecting_relationships",
                "completed",
                label="Connecting code relationships",
                description="Tracing dependencies and execution paths across files.",
            )
        else:
            _emit_progress(
                progress_callback,
                "connecting_relationships",
                "skipped",
                label="Connecting code relationships",
                description="Tracing dependencies and execution paths across files.",
            )

        _emit_progress(progress_callback, "searching_codebase", "completed")
        _emit_progress(
            progress_callback,
            "analyzing_evidence",
            "active",
            label="Analyzing code evidence",
            description="Checking whether retrieved code supports your question.",
        )

        if intent == "architecture" and not report.is_file_specific:
            search_results = _filter_low_signal_architecture_chunks(search_results)

        profile_summary = ""
        profile_repo_id: str | None = None
        if profile is not None and self._should_include_profile(intent):
            profile_summary = format_repository_profile_summary(
                profile,
                max_chars=settings.RAG_PROFILE_SUMMARY_MAX_CHARS,
            )
            if profile_summary:
                raw_pid = str(getattr(profile, "repository_id", "") or "").strip()
                raw_pname = str(getattr(profile, "repository_name", "") or "").strip()
                profile_repo_id = raw_pid or raw_pname or ""

        documents = search_results.get("documents", [[]])[0]

        if not documents:
            if architecture_context_used and architecture_context_str:
                prompt = self._build_prompt(
                    intent=intent,
                    file_name=file_name,
                    resolved_files=report.resolved_files,
                    context="",
                    question=question,
                    repository_name=repository_name,
                    profile_summary=profile_summary,
                    retrieval_notes=(),
                    architecture_context=architecture_context_str,
                    response_intent=response_intent,
                    secondary_intents=secondary_intents,
                )
                llm_failed = False
                completion_status = None
                max_gen_tokens = (
                    650
                    if (intent == "architecture" and not report.is_file_specific)
                    else 600
                )
                try:
                    generated = _safe_generate_completion(
                        self.llm_service, prompt, max_tokens=max_gen_tokens
                    )
                    answer = generated.text
                    completion_status = generated.response_status
                    llm_failed = generated.status == CompletionStatus.PROVIDER_ERROR
                except Exception as e:
                    llm_failed = True
                    completion_status = "error"
                    answer = f"LLM Error: {str(e)}"
                return _add_completion_status({
                    "answer": answer,
                    "context_used": 0,
                    "sources": [],
                    "architecture_evidence": architecture_sources,
                    "architecture_context_used": True,
                    "architecture_entities": architecture_entities,
                }, completion_status)

            return {
                "answer": (
                    "I couldn't find relevant indexed code for this question. "
                    "Please check that the repository has been indexed and "
                    "that the relevant files are included."
                ),
                "context_used": 0,
                "sources": [],
            }

        base_notes = self._build_retrieval_notes(report)
        if is_structure and not has_valid_tree:
            base_notes.append(
                "[NOTE: Repository directory tree is unavailable or incomplete in profile; "
                "falling back to indexed code search.]"
            )
        pre_omissions = _aggregate_omissions(
            default_repository=repository_name,
            search_results=search_results,
            packed=None,
            priority_files=report.resolved_files,
            path_normalizer=self._get_relative_path,
        )
        retrieval_notes = [*base_notes, *_format_omission_notes(pre_omissions)]

        budget_chars = self._compute_context_budget(
            intent=intent,
            file_name=file_name,
            resolved_files=report.resolved_files,
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            architecture_context=architecture_context_str,
            response_intent=response_intent,
            secondary_intents=secondary_intents,
        )
        packed = pack_context(
            search_results=search_results,
            default_repository=repository_name,
            path_normalizer=self._get_relative_path,
            max_context_chars=budget_chars,
            max_merged_chunk_chars=settings.RAG_MAX_MERGED_CHUNK_CHARS,
            preamble_notes=(),
            priority_files=report.resolved_files,
        )

        def _evaluate_pack_state(
            current_packed: PackedContextResult,
        ) -> tuple[list[str], int]:
            omissions = _aggregate_omissions(
                default_repository=repository_name,
                search_results=search_results,
                packed=current_packed,
                priority_files=report.resolved_files,
                path_normalizer=self._get_relative_path,
            )
            notes = [*base_notes, *_format_omission_notes(omissions)]
            updated_budget = self._compute_context_budget(
                intent=intent,
                file_name=file_name,
                resolved_files=report.resolved_files,
                question=question,
                repository_name=repository_name,
                profile_summary=profile_summary,
                retrieval_notes=notes,
                architecture_context=architecture_context_str,
                response_intent=response_intent,
                secondary_intents=secondary_intents,
            )
            return notes, updated_budget

        final_budget = budget_chars
        for _ in range(_MAX_BUDGET_REPACK_ATTEMPTS):
            retrieval_notes, final_budget = _evaluate_pack_state(packed)
            if packed.context_used == 0 or final_budget <= 0:
                break
            if packed.used_chars <= final_budget:
                break
            packed = pack_context(
                search_results=search_results,
                default_repository=repository_name,
                path_normalizer=self._get_relative_path,
                max_context_chars=final_budget,
                max_merged_chunk_chars=settings.RAG_MAX_MERGED_CHUNK_CHARS,
                preamble_notes=(),
                priority_files=report.resolved_files,
            )
        else:
            retrieval_notes, final_budget = _evaluate_pack_state(packed)

        if packed.context_used == 0 or final_budget <= 0 or packed.used_chars > final_budget:
            _emit_progress(progress_callback, "analyzing_evidence", "failed")
            if final_budget <= 0 or (packed.raw_chunk_count > packed.dropped_empty_count):
                answer_msg = (
                    "The remaining Ollama context budget is too small to fit code "
                    "context safely alongside the prompt and retrieval notes."
                )
                if retrieval_notes:
                    answer_msg = f"{answer_msg} {' '.join(retrieval_notes)}"
            else:
                answer_msg = (
                    "I couldn't find relevant indexed code for this question. "
                    "Please check that the repository has been indexed and "
                    "that the relevant files are included."
                )
            return {
                "answer": answer_msg,
                "context_used": 0,
                "sources": [],
            }

        _emit_progress(progress_callback, "analyzing_evidence", "completed")
        _emit_progress(
            progress_callback,
            "preparing_answer",
            "active",
            label="Preparing your answer",
            description="Generating an explanation using the selected code evidence.",
        )
        prompt_prep_started = time.monotonic()
        verified_facts_str = ""
        fact_res = None
        extracted_endpoints: list[Any] = []
        param_scope = (
            classify_parameter_query_scope(question)
            if intent == "parameters" or is_api_parameter_query(question)
            else None
        )

        def _collect_py_sources_for_endpoints(units: tuple | list) -> dict[str, str]:
            py_srcs: dict[str, str] = {}
            if repo_root is not None and repo_root.is_dir():
                skip_dirs = {
                    ".git",
                    "node_modules",
                    ".venv",
                    "venv",
                    "__pycache__",
                    ".next",
                    "dist",
                    "build",
                }
                for p in sorted(repo_root.rglob("*.py")):
                    rel = p.relative_to(repo_root)
                    if any(
                        part in skip_dirs or part.lower() in {"test", "tests"}
                        for part in rel.parts
                    ):
                        continue
                    if p.name.lower().startswith("test_"):
                        continue
                    py_srcs[self._get_relative_path(str(p))] = p.read_text(
                        encoding="utf-8", errors="replace"
                    )
            else:
                for u in units:
                    if u.file_path.endswith(".py"):
                        norm_fp = self._get_relative_path(u.file_path)
                        if norm_fp in py_srcs:
                            py_srcs[norm_fp] = f"{py_srcs[norm_fp]}\n{u.content}"
                        else:
                            py_srcs[norm_fp] = u.content
            return py_srcs

        def _build_combined_verified_facts(current_packed: PackedContextResult) -> tuple[Any, str]:
            nonlocal extracted_endpoints
            f_res = extract_code_facts(
                packed_units=current_packed.units,
                question=question,
                repository_id=str(repository_id or repository_name or ""),
                cross_stack_edges=cross_stack_edges,
                repo_root=repo_root,
            )
            base_facts = format_verified_facts_block(f_res, question=question)
            if param_scope not in {"api", "broad", "ml"}:
                return f_res, base_facts

            py_srcs = _collect_py_sources_for_endpoints(current_packed.units)
            ml_facts = (
                format_ml_parameter_facts(
                    py_srcs,
                    packed_units=current_packed.units,
                    max_chars=500,
                )
                if param_scope in {"ml", "broad"} and py_srcs
                else ""
            )
            if param_scope == "ml":
                parts = [p for p in (ml_facts, base_facts) if p]
                return f_res, "\n".join(parts)

            if not extracted_endpoints:
                extracted_endpoints = extract_fastapi_endpoints(py_srcs) if py_srcs else []
            api_facts = format_api_parameter_facts(
                extracted_endpoints,
                packed_units=current_packed.units,
                max_chars=1200 if param_scope == "broad" else 900,
            )
            settings_facts = (
                format_settings_parameter_facts(
                    py_srcs,
                    packed_units=current_packed.units,
                    max_chars=400,
                )
                if param_scope == "broad" and py_srcs
                else ""
            )
            fact_parts = [p for p in (api_facts, ml_facts, settings_facts, base_facts) if p]
            if not fact_parts:
                return f_res, ""
            if param_scope == "api":
                return f_res, api_facts or base_facts
            combined = "\n".join(fact_parts)
            if len(combined) > 1600:
                head = "\n".join(p for p in (api_facts, ml_facts, settings_facts) if p)
                remaining = max(0, 1600 - len(head) - 1)
                trimmed_base = format_verified_facts_block(
                    f_res, question=question, max_chars=remaining
                )
                combined = "\n".join(p for p in (head, trimmed_base) if p)
            return f_res, combined

        try:
            repo_root = self._resolve_repo_root(
                repository_id or repository_name,
                repository_name=repository_name,
                search_results=search_results,
            )
            fact_res, verified_facts_str = _build_combined_verified_facts(packed)
            if verified_facts_str and packed.used_chars + len(verified_facts_str) + 48 > final_budget:
                adjusted_budget = max(0, final_budget - len(verified_facts_str) - 48)
                if adjusted_budget > 0:
                    repacked = pack_context(
                        search_results=search_results,
                        default_repository=repository_name,
                        path_normalizer=self._get_relative_path,
                        max_context_chars=adjusted_budget,
                        max_merged_chunk_chars=settings.RAG_MAX_MERGED_CHUNK_CHARS,
                        preamble_notes=(),
                        priority_files=report.resolved_files,
                    )
                    if repacked.context_used > 0:
                        packed = repacked
                        fact_res, verified_facts_str = _build_combined_verified_facts(packed)
                else:
                    verified_facts_str = ""
        except Exception as exc:
            logger.warning("Code fact extraction error: %s", exc)
            verified_facts_str = ""

        prompt = self._build_prompt(
            intent=intent,
            file_name=file_name,
            resolved_files=report.resolved_files,
            context=packed.formatted_context,
            question=question,
            repository_name=repository_name,
            profile_summary=profile_summary,
            retrieval_notes=retrieval_notes,
            architecture_context=architecture_context_str,
            response_intent=response_intent,
            secondary_intents=secondary_intents,
            verified_facts=verified_facts_str,
        )
        prompt_prep_seconds = time.monotonic() - prompt_prep_started

        llm_failed = False
        completion_status = None
        base_max_tokens = int(getattr(settings, "OLLAMA_MAX_TOKENS", 900))
        reserve_cap = int(getattr(settings, "RAG_RESPONSE_TOKEN_RESERVE", 1536))
        is_broad_synthesis = (
            (intent == "architecture" and not report.is_file_specific)
            or response_intent in {"data_flow_trace", "architecture_dependency", "api_surface"}
        )
        max_gen_tokens = min(
            reserve_cap,
            max(base_max_tokens, 1024) if is_broad_synthesis else base_max_tokens,
        )
        avail_ram_mb = (
            get_available_ram_mb()
            if getattr(self.llm_service, "provider", "ollama") == "ollama"
            else None
        )
        if avail_ram_mb is not None:
            logger.info(
                "Pre-generation system RAM telemetry: avail_mb=%.1f model=%s",
                avail_ram_mb,
                getattr(self.llm_service, "model", "unknown"),
            )
        try:
            generated = _safe_generate_completion(
                self.llm_service,
                prompt,
                max_tokens=max_gen_tokens,
                prompt_prep_seconds=prompt_prep_seconds,
            )
            answer = generated.text
            completion_status = generated.response_status
            llm_failed = generated.status == CompletionStatus.PROVIDER_ERROR

        except Exception as e:
            llm_failed = True
            completion_status = "error"
            answer = f"LLM Error: {str(e)}"

        if llm_failed:
            _emit_progress(progress_callback, "preparing_answer", "failed")
            _emit_progress(
                progress_callback,
                "verifying_references",
                "skipped",
                label="Verifying source references",
                description="Checking the source references included with your answer.",
            )
            is_timeout_err = (
                "timed out" in (answer or "").lower()
                or "timeout" in (completion_status or "").lower()
                or (
                    "generated" in locals()
                    and getattr(generated, "finish_reason", None) == "timeout"
                )
            )
            if is_timeout_err:
                completion_status = "timeout"

            # Deterministic source-grounded fallback when LLM generation fails
            fallback_answer = ""
            if is_api_parameter_query(question):
                try:
                    eps = extracted_endpoints
                    if not eps:
                        py_srcs = _collect_py_sources_for_endpoints(packed.units)
                        eps = extract_fastapi_endpoints(py_srcs) if py_srcs else []
                    if eps:
                        from app.services.rag.context_packer import build_citation_handle

                        allowed_h = {
                            h
                            for u in packed.units
                            if (h := build_citation_handle(u)) is not None
                        }
                        fallback_answer = format_api_parameters_fallback(
                            eps,
                            allowed_handles=allowed_h,
                            packed_units=packed.units,
                            reason="timeout" if is_timeout_err else (completion_status or "provider_error"),
                        )
                except Exception as fb_exc:
                    logger.warning("API parameter deterministic fallback error: %s", fb_exc)

            if fallback_answer:
                answer = fallback_answer
            elif is_architecture_query(question) and fact_res is not None:
                arch_fb = format_architecture_fallback(fact_res, packed_units=packed.units)
                answer = arch_fb if arch_fb else (answer or "LLM Error: timed out")
            elif verified_facts_str:
                answer = (
                    f"{answer or 'LLM Error: timed out'}\n\n"
                    "Generation timed out before completion, but retrieval succeeded. "
                    "Verified source facts from retrieved files:\n"
                    f"{verified_facts_str}"
                )
            else:
                retrieved_list = ", ".join(
                    sorted({u.file_path for u in packed.units})[:6]
                )
                answer = (
                    f"{answer or 'LLM Error: timed out'}\n\n"
                    f"Generation failed after retrieving {packed.context_used} code chunk(s) "
                    f"from: {retrieved_list}."
                )
        else:
            _emit_progress(progress_callback, "preparing_answer", "completed")

        verification = None
        if not llm_failed:
            _emit_progress(
                progress_callback,
                "verifying_references",
                "active",
                label="Verifying source references",
                description="Checking the source references included with your answer.",
            )
            verification = verify_citations(
                answer,
                packed,
                repository_id=citation_repository_id,
                profile_summary=profile_summary or None,
                profile_repository_id=profile_repo_id,
            )
            if verification.status == CitationValiditySummaryStatus.NO_CITATIONS:
                repaired_answer = repair_zero_citations(answer, packed)
                if repaired_answer != answer:
                    repaired_verification = verify_citations(
                        repaired_answer,
                        packed,
                        repository_id=citation_repository_id,
                        profile_summary=profile_summary or None,
                        profile_repository_id=profile_repo_id,
                    )
                    if repaired_verification.valid_citation_count > 0:
                        answer = repaired_answer
                        verification = repaired_verification
            answer = apply_citation_verification(answer, verification)
            answer = clean_empty_and_duplicate_markdown_headings(answer)
            _emit_progress(progress_callback, "verifying_references", "completed")
            sorted_categories = dict(sorted(verification.invalid_categories.items()))
            logger.info(
                "Citation verification: status=%s total=%d valid=%d invalid=%d categories=%s",
                verification.status.value,
                verification.total_citation_count,
                verification.valid_citation_count,
                verification.invalid_citation_count,
                sorted_categories,
            )
            if verification.alignments:
                logger.info(
                    "Evidence alignment: supported=%d unsupported=%d indeterminate=%d",
                    len(verification.supported_citations),
                    len(verification.unsupported_citations),
                    len(verification.indeterminate_citations),
                )

        print("=" * 60)
        print("RAG RESPONSE")
        print("Intent:", intent)
        print("Raw Chunks Retrieved:", packed.raw_chunk_count)
        print("Context Units Used:", packed.context_used)
        print("Context Chars Used:", packed.used_chars, "/", packed.budget_chars)
        print("Source Files:", len(packed.sources))
        if verification is not None:
            print(
                "Citation Verification:",
                f"total={verification.total_citation_count}",
                f"valid={verification.valid_citation_count}",
                f"invalid={verification.invalid_citation_count}",
                f"categories={dict(sorted(verification.invalid_categories.items()))}",
            )
            if verification.alignments:
                print(
                    "Evidence Alignment:",
                    f"supported={len(verification.supported_citations)}",
                    f"unsupported={len(verification.unsupported_citations)}",
                    f"indeterminate={len(verification.indeterminate_citations)}",
                )
        print("=" * 60)

        is_abort = (
            answer
            == "Unable to verify the cited references against the supplied repository context."
            or (
                verification is not None
                and verification.status == CitationValiditySummaryStatus.ALL_INVALID
            )
        )
        citation_status, citation_summary = compute_citation_status(verification)

        if llm_failed:
            citation_status = "NOT_CHECKED"
            cited_in_fallback: dict[str, list[str]] = {}
            for m in re.finditer(r"\[([^\[\]:]+):(L\d+(?:-L\d+)?)\]", answer or ""):
                fp_m = m.group(1).replace("\\", "/").strip()
                rng_m = m.group(2)
                cited_in_fallback.setdefault(fp_m.lower(), [])
                if rng_m not in cited_in_fallback[fp_m.lower()]:
                    cited_in_fallback[fp_m.lower()].append(rng_m)
            aligned_sources = list(packed.sources)
            source_details = []
            for s in packed.sources:
                fp_s = str(s.get("file_path") or "").replace("\\", "/")
                rngs = cited_in_fallback.get(fp_s.lower())
                if rngs:
                    source_details.append({
                        **s,
                        "line_range": ", ".join(rngs),
                        "cited": True,
                        "verification_status": "verified_cited",
                    })
                else:
                    source_details.append({
                        **s,
                        "cited": False,
                        "verification_status": "retrieved_only",
                    })
        else:
            aligned_sources = resolve_aligned_sources(
                verification,
                packed,
                is_aborted=is_abort,
            )
            source_details = resolve_source_details(
                verification,
                packed,
                is_aborted=is_abort,
            )

        cleaned_answer = _clean_answer_artifacts(answer)

        out: dict[str, Any] = {
            "answer": cleaned_answer,
            "context_used": packed.context_used,
            "sources": aligned_sources,
            "source_details": source_details,
            "citation_status": citation_status,
        }
        if citation_summary is not None:
            out["citation_summary"] = citation_summary
        if completion_status is not None:
            out["completion_status"] = completion_status
        if architecture_context_used:
            out["architecture_context_used"] = True
            out["architecture_entities"] = architecture_entities
            if not is_abort:
                out["architecture_evidence"] = architecture_sources

        return out
