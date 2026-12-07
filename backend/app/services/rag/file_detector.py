from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from app.services.parser.file_parser import (
    SPECIAL_CONFIG_FILENAMES,
    SPECIAL_INFRA_FILENAMES,
    SUPPORTED_EXTENSIONS,
)

# Inherently extensionless special filenames recognized even without file framing.
SPECIAL_EXTENSIONLESS_FILENAMES = frozenset({"dockerfile", "makefile", "procfile"})

ALL_SPECIAL_FILENAMES = frozenset(
    name.lower()
    for name in (
        SPECIAL_CONFIG_FILENAMES | SPECIAL_INFRA_FILENAMES | SPECIAL_EXTENSIONLESS_FILENAMES
    )
)

# Explicit normalized extensions (without leading dot) sorted longest-first.
SUPPORTED_EXTENSION_NAMES = tuple(
    sorted(
        {ext.lstrip(".").lower() for ext in SUPPORTED_EXTENSIONS if ext.startswith(".")},
        key=lambda item: (-len(item), item),
    )
)

_EXT_GROUP = "|".join(re.escape(ext) for ext in SUPPORTED_EXTENSION_NAMES)
_SPECIAL_EXACT_GROUP = "|".join(
    re.escape(name) for name in sorted(ALL_SPECIAL_FILENAMES, key=lambda item: (-len(item), item))
)

# Token-level path/file span allowing nested POSIX/Windows directories,
# Next.js bracketed route segments (`[...nextauth]`, `[id]`), Next.js
# parenthesized route groups (`(workspace)`, `(auth)`, `(marketing)`),
# multi-dot names, and dotfiles (`.gitignore`, `.env.example`).
_PATH_SEG_UNIT = r"(?:[A-Za-z0-9_.~\-\[\]]|\([A-Za-z0-9_.~\-\[\]]+\))"
_SIMPLE_SEG_UNIT = r"(?:[A-Za-z0-9_.\-\[\]]|\([A-Za-z0-9_.\-\[\]]+\))"
_CAPTURED_PATH_BODY = rf"[/\\]?(?:{_SIMPLE_SEG_UNIT}+[/\\])*{_SIMPLE_SEG_UNIT}+"
_FILE_SEG_UNIT = r"(?:[\w.\-\[\]]|\([\w.\-\[\]]+\))"

_PATH_TOKEN_RE = re.compile(
    rf"(?:`[^`\s]+`|\"[^\"\s]+\"|'[^'\s]+'|"
    rf"(?:{_PATH_SEG_UNIT}+[/\\])*{_PATH_SEG_UNIT}+)"
)
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_DOT_SPECIAL_RE = re.compile(
    rf"^(?:.+[/\\])?(?:{_SPECIAL_EXACT_GROUP})$",
    re.IGNORECASE,
)
_FILE_WITH_EXT_RE = re.compile(
    rf"^(?:.+[/\\])?{_SIMPLE_SEG_UNIT}+\.(?:{_EXT_GROUP})$",
    re.IGNORECASE,
)
_PASCAL_OR_CAMEL_RE = re.compile(r"^(?:[A-Z][a-z0-9]+){2,}[A-Za-z0-9]*$|^[a-z]+[A-Z][A-Za-z0-9]*$")
_EXPLICIT_NAMED_FILE_RE = re.compile(
    rf"(?:"
    rf"\b(?:the\s+|this\s+|that\s+)?(?:file|module|script|stylesheet|template|config\s+file|source\s+file)\s+"
    rf"(?:named|called)\s+[`\"']?({_CAPTURED_PATH_BODY})[`\"']?(?=\s|$|[.,;:?!)\]])"
    rf"|"
    rf"\b(?:the\s+|this\s+|that\s+)?(?:file|module|script|stylesheet|template|config\s+file|source\s+file)\s+"
    rf"[`\"']({_CAPTURED_PATH_BODY})[`\"']"
    rf"|"
    rf"[`\"']({_CAPTURED_PATH_BODY})[`\"']\s+(?:file|module|script|stylesheet)\b"
    rf")",
    re.IGNORECASE,
)
_UNQUOTED_PRECEDING_FILE_RE = re.compile(
    rf"\b((?:{_SIMPLE_SEG_UNIT}+[/\\])*{_SIMPLE_SEG_UNIT}+)\s+(?:file|module|script|stylesheet)\b",
    re.IGNORECASE,
)
_BACKTICKED_TOKEN_RE = re.compile(rf"`({_CAPTURED_PATH_BODY})`(?!\s*\()")
_EXTENSIONLESS_PATH_RE = re.compile(rf"^(?:{_SIMPLE_SEG_UNIT}+[/\\])+{_SIMPLE_SEG_UNIT}+$")
_SYMBOL_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_SYMBOL_IDENT_RE = re.compile(
    r"`([A-Za-z_][A-Za-z0-9_]*)`|\b([a-z]+(?:_[a-z0-9]+)+)\b|\b((?:[A-Z][a-z0-9]+){2,}[A-Za-z0-9]*)\b"
)

_NON_DEFINITE_DETERMINERS = frozenset(
    {
        "a",
        "all",
        "an",
        "another",
        "any",
        "both",
        "different",
        "each",
        "either",
        "every",
        "many",
        "multi",
        "multiple",
        "neither",
        "no",
        "one",
        "other",
        "per",
        "several",
        "some",
        "such",
        "various",
        "what",
        "which",
        "whose",
    }
)

_FILE_COMPOUND_SUFFIX_WORDS = frozenset(
    {
        "chunk",
        "chunking",
        "chunks",
        "convention",
        "conventions",
        "count",
        "counts",
        "descriptor",
        "descriptors",
        "discovery",
        "download",
        "downloads",
        "encoding",
        "extension",
        "extensions",
        "filter",
        "filtering",
        "filters",
        "format",
        "formats",
        "handler",
        "handlers",
        "handling",
        "hierarchy",
        "indexing",
        "layout",
        "list",
        "lists",
        "loader",
        "loading",
        "locking",
        "merging",
        "name",
        "names",
        "operation",
        "operations",
        "organization",
        "parser",
        "parsing",
        "path",
        "paths",
        "pattern",
        "patterns",
        "pooling",
        "selection",
        "size",
        "sizes",
        "structure",
        "structures",
        "system",
        "systems",
        "tree",
        "trees",
        "type",
        "types",
        "upload",
        "uploads",
    }
)

# Ordinary conceptual/architectural nouns that must not trigger extensionless
# file detection unless explicitly referenced via path, extension, or quotes/named.
_UNQUOTED_CONCEPTUAL_STEMS = frozenset(
    {
        "a",
        "all",
        "an",
        "and",
        "another",
        "any",
        "api",
        "app",
        "architecture",
        "auth",
        "authentication",
        "authorization",
        "backend",
        "binary",
        "both",
        "chat",
        "client",
        "code",
        "component",
        "components",
        "config",
        "configuration",
        "controller",
        "controllers",
        "css",
        "current",
        "data",
        "default",
        "docker",
        "each",
        "empty",
        "env",
        "error",
        "errors",
        "every",
        "existing",
        "file",
        "files",
        "flow",
        "frontend",
        "function",
        "handler",
        "handlers",
        "helper",
        "helpers",
        "hook",
        "hooks",
        "html",
        "in",
        "index",
        "invalid",
        "is",
        "javascript",
        "json",
        "large",
        "layout",
        "layouts",
        "local",
        "lock",
        "log",
        "main",
        "markdown",
        "middleware",
        "migration",
        "migrations",
        "missing",
        "model",
        "models",
        "module",
        "modules",
        "multi",
        "new",
        "nextjs",
        "of",
        "old",
        "or",
        "other",
        "page",
        "pages",
        "project",
        "provider",
        "providers",
        "python",
        "react",
        "remote",
        "repositories",
        "repository",
        "root",
        "route",
        "router",
        "routes",
        "same",
        "schema",
        "schemas",
        "script",
        "scripts",
        "scss",
        "search",
        "server",
        "service",
        "services",
        "session",
        "sessions",
        "single",
        "small",
        "some",
        "source",
        "sql",
        "src",
        "static",
        "storage",
        "store",
        "target",
        "test",
        "tests",
        "text",
        "the",
        "this",
        "to",
        "toml",
        "type",
        "types",
        "typescript",
        "user",
        "users",
        "utils",
        "valid",
        "with",
        "worker",
        "workers",
        "yaml",
    }
)

_COMMON_STOP_STEMS = _UNQUOTED_CONCEPTUAL_STEMS | frozenset({"database"})


def normalize_repo_path(path: str) -> str:
    cleaned = path.strip().strip("`'\"").replace("\\", "/")
    while "//" in cleaned:
        cleaned = cleaned.replace("//", "/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def _has_outer_matched_pair(token: str, open_ch: str, close_ch: str) -> bool:
    if len(token) < 2 or token[0] != open_ch or token[-1] != close_ch:
        return False
    depth = 0
    for idx, ch in enumerate(token):
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx == len(token) - 1
    return False


def _strip_token_wrappers(raw_token: str) -> str:
    token = raw_token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"`", '"', "'"}:
        token = token[1:-1]

    # Strip trailing sentence punctuation cleanly while leaving bracketed route
    # segments like `[...nextauth]/route.ts` and `(workspace)` groups intact.
    while token and token[-1] in {",", ";", ":", "?", "!", ".", "'", '"', "`"}:
        token = token[:-1]
    while token and token[0] in {"'", '"', "`"}:
        token = token[1:]
    while _has_outer_matched_pair(token, "(", ")"):
        token = token[1:-1]
    if _has_outer_matched_pair(token, "[", "]") and _has_file_extension(token[1:-1]):
        token = token[1:-1]
    while token and token[0] == "(" and token.count("(") > token.count(")"):
        token = token[1:]
    while token and token[-1] == ")" and token.count(")") > token.count("("):
        token = token[:-1]
    while token and token[0] == "[" and token.count("[") > token.count("]"):
        token = token[1:]
    while token and token[-1] == "]" and token.count("]") > token.count("["):
        token = token[:-1]
    return token


def _has_file_extension(candidate: str) -> bool:
    norm = normalize_repo_path(candidate)
    if not norm or norm.startswith("http"):
        return False
    if _DOT_SPECIAL_RE.match(norm):
        return True
    return bool(_FILE_WITH_EXT_RE.match(norm))


@dataclass(frozen=True)
class FileDetectionReport:
    raw_candidates: tuple[str, ...] = ()
    resolved_files: tuple[str, ...] = ()
    ambiguous_matches: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unresolved_files: tuple[str, ...] = ()
    symbol_identifiers: tuple[str, ...] = ()
    is_file_specific: bool = False


class FileDetector:
    # Kept for backward compatibility; aligned dynamically with FileParser extensions.
    FILE_PATTERN = (
        rf"(?<![\w./\\-])(?:{_FILE_SEG_UNIT}+[/\\])*(?:{_SPECIAL_EXACT_GROUP}|"
        rf"{_FILE_SEG_UNIT}+\.(?:{_EXT_GROUP}))(?![\w.\-\[\]()])"
    )

    def _extract_symbol_identifiers(
        self,
        question: str,
        file_candidates_lower: set[str],
    ) -> tuple[str, ...]:
        symbols: list[str] = []
        seen: set[str] = set()

        def _add(sym: str) -> None:
            cleaned = sym.strip()
            if not cleaned:
                return
            low = cleaned.lower()
            if low in file_candidates_lower or low in seen:
                return
            seen.add(low)
            symbols.append(cleaned)

        for match in _SYMBOL_CALL_RE.finditer(question):
            _add(match.group(1))
        for match in _SYMBOL_IDENT_RE.finditer(question):
            ident = match.group(1) or match.group(2) or match.group(3)
            if ident:
                _add(ident)
        return tuple(symbols)

    def _extract_explicit_candidates(self, question: str) -> list[str]:
        if not question or not question.strip():
            return []

        candidates: list[str] = []
        seen: set[str] = set()

        for match in _PATH_TOKEN_RE.finditer(question):
            raw = match.group(0)
            # Check whether immediately followed by function call `(` -> symbol call
            after_pos = match.end()
            stripped = _strip_token_wrappers(raw)
            if not stripped:
                continue
            if _URL_SCHEME_RE.match(stripped):
                continue

            # Ignore API endpoints like `/api/v1/chat` unless they explicitly end
            # with a supported file extension or special filename.
            if after_pos < len(question) and question[after_pos : after_pos + 1] == "(":
                continue

            norm = normalize_repo_path(stripped)
            if not norm:
                continue
            if not _has_file_extension(norm):
                continue

            # Next.js is a common framework name, not a file reference, when it
            # appears as a bare token. Keep path-qualified references and
            # explicitly file-framed references eligible for manifest matching.
            if norm.lower() == "next.js" and "/" not in norm:
                token_start, token_end = match.span()
                context_start = max(0, token_start - 24)
                context_end = min(len(question), token_end + 24)
                file_context = question[context_start:context_end]
                if not re.search(
                    r"(?:\b(?:file|module|script|config)\s+(?:named\s+)?[`\"']?next\.js\b"
                    r"|\bnext\.js\s+(?:file|module|script|config)\b)",
                    file_context,
                    re.IGNORECASE,
                ):
                    continue

            low = norm.lower()
            if low not in seen:
                seen.add(low)
                candidates.append(norm)

        return candidates

    def _extract_extensionless_candidates(
        self,
        question: str,
        indexed_files: Sequence[str],
        already_found_lower: set[str],
    ) -> list[str]:
        """
        Detect explicit path-qualified extensionless mentions (e.g. `backend/app/core/database`)
        and explicitly file-framed / backticked stem mentions (e.g. `database file`, `README`)
        without hijacking general natural-language technical terms or symbols.
        """
        if not indexed_files:
            return []

        normalized_index = [normalize_repo_path(fp) for fp in indexed_files if fp]
        stem_map: dict[str, list[str]] = {}
        no_ext_path_map: dict[str, list[str]] = {}
        for fp in normalized_index:
            p = PurePosixPath(fp)
            stem_low = p.stem.lower()
            stem_map.setdefault(stem_low, []).append(fp)
            if p.suffix:
                no_ext = fp[: -len(p.suffix)].lower()
            else:
                no_ext = fp.lower()
            no_ext_path_map.setdefault(no_ext, []).append(fp)

        found: list[str] = []
        seen: set[str] = set(already_found_lower)

        def _try_add(token: str, *, strict_stem: bool) -> None:
            norm = normalize_repo_path(token)
            if not norm:
                return
            low = norm.lower()
            if low in seen or _has_file_extension(norm):
                return
            if _URL_SCHEME_RE.match(token.strip()):
                return

            if "/" in norm:
                if low in no_ext_path_map or any(
                    path_key.endswith(f"/{low}") for path_key in no_ext_path_map
                ):
                    seen.add(low)
                    found.append(norm)
                return

            if _PASCAL_OR_CAMEL_RE.match(norm):
                return
            if strict_stem and low in _COMMON_STOP_STEMS:
                return
            if low in stem_map:
                seen.add(low)
                found.append(norm)

        # 1. Path-qualified extensionless references (`backend/app/core/database`)
        for match in _PATH_TOKEN_RE.finditer(question):
            stripped = _strip_token_wrappers(match.group(0))
            if stripped and _EXTENSIONLESS_PATH_RE.match(stripped):
                if not stripped.startswith("/api/"):
                    _try_add(stripped, strict_stem=False)

        # 2a. Explicitly named or quoted file references (`file named foo`, `` `repo` file``)
        for match in _EXPLICIT_NAMED_FILE_RE.finditer(question):
            tok = match.group(1) or match.group(2) or match.group(3)
            if tok:
                _try_add(tok, strict_stem=False)

        # 2b. Unquoted singular `<stem> file/module/script/stylesheet` mentions,
        # guarded against plural phrases (`repository files`), conceptual terms
        # (`repository`, `component`, `service`), non-definite determiners (`which`, `a`),
        # and compound file-property phrases (`database file format`).
        for match in _UNQUOTED_PRECEDING_FILE_RE.finditer(question):
            tok = match.group(1)
            if not tok:
                continue
            prefix = question[: match.start(1)]
            if prefix.endswith(("`", '"', "'")):
                continue
            prev_match = re.search(r"([A-Za-z0-9_'-]+)\s*$", prefix)
            prev_word = prev_match.group(1).lower() if prev_match else ""
            if prev_word in _NON_DEFINITE_DETERMINERS:
                continue

            suffix = question[match.end() :]
            next_match = re.match(r"^\s*([A-Za-z0-9_'-]+)", suffix)
            next_word = next_match.group(1).lower() if next_match else ""
            if next_word in _FILE_COMPOUND_SUFFIX_WORDS:
                continue

            norm_tok = normalize_repo_path(tok).lower()
            if "/" not in norm_tok and norm_tok in _UNQUOTED_CONCEPTUAL_STEMS:
                continue

            _try_add(tok, strict_stem=False)

        # 3. Backticked non-call identifiers matching an unambiguous file stem (`README`, `db`)
        for match in _BACKTICKED_TOKEN_RE.finditer(question):
            tok = match.group(1)
            if tok:
                _try_add(tok, strict_stem=True)

        # 4. Standalone `README` mention when README file exists
        if re.search(r"\breadme\b", question, re.IGNORECASE) and "readme" in stem_map:
            _try_add("readme", strict_stem=False)

        return found

    @staticmethod
    def resolve_candidate_against_manifest(
        candidate: str,
        indexed_files: Sequence[str],
    ) -> tuple[str, tuple[str, ...]]:
        """
        Resolve a single file/path candidate against `indexed_files`.
        Returns `(status, matched_paths)` where status is one of:
          - `'resolved'` (exactly 1 match)
          - `'ambiguous'` (>1 matches)
          - `'unresolved'` (0 matches)
        """
        norm_cand = normalize_repo_path(candidate)
        if not norm_cand:
            return "unresolved", ()
        cand_low = norm_cand.lower()

        deduped_index: list[str] = []
        seen_index: set[str] = set()
        for fp in indexed_files:
            norm_fp = normalize_repo_path(fp)
            if norm_fp and norm_fp.lower() not in seen_index:
                seen_index.add(norm_fp.lower())
                deduped_index.append(norm_fp)

        # 1. Exact relative path equality
        exact = [fp for fp in deduped_index if fp.lower() == cand_low]
        if len(exact) == 1:
            return "resolved", (exact[0],)
        if len(exact) > 1:
            return "ambiguous", tuple(sorted(exact))

        # 2. Suffix path match when path or multi-segment suffix is given
        suffix_matches = [fp for fp in deduped_index if fp.lower().endswith(f"/{cand_low}")]
        if len(suffix_matches) == 1:
            return "resolved", (suffix_matches[0],)
        if len(suffix_matches) > 1:
            return "ambiguous", tuple(sorted(suffix_matches))

        # 3. Basename exact match (when candidate has no '/')
        if "/" not in cand_low and _has_file_extension(cand_low):
            base_matches = [
                fp for fp in deduped_index if PurePosixPath(fp).name.lower() == cand_low
            ]
            if len(base_matches) == 1:
                return "resolved", (base_matches[0],)
            if len(base_matches) > 1:
                return "ambiguous", tuple(sorted(base_matches))

        # 4. Extensionless path or stem match
        if "/" in cand_low:
            no_ext_matches = [
                fp
                for fp in deduped_index
                if (
                    fp[: -len(PurePosixPath(fp).suffix)].lower() == cand_low
                    or fp[: -len(PurePosixPath(fp).suffix)].lower().endswith(f"/{cand_low}")
                )
            ]
            if len(no_ext_matches) == 1:
                return "resolved", (no_ext_matches[0],)
            if len(no_ext_matches) > 1:
                return "ambiguous", tuple(sorted(no_ext_matches))
        elif not _has_file_extension(cand_low):
            stem_matches = [
                fp for fp in deduped_index if PurePosixPath(fp).stem.lower() == cand_low
            ]
            if len(stem_matches) == 1:
                return "resolved", (stem_matches[0],)
            if len(stem_matches) > 1:
                return "ambiguous", tuple(sorted(stem_matches))

        return "unresolved", ()

    def detect_all(
        self,
        question: str,
        indexed_files: Sequence[str] | None = None,
    ) -> list[str]:
        candidates = self._extract_explicit_candidates(question)
        if indexed_files is not None:
            ext_less = self._extract_extensionless_candidates(
                question,
                indexed_files,
                {item.lower() for item in candidates},
            )
            candidates.extend(ext_less)
        return candidates

    def detect(self, question: str) -> str | None:
        candidates = self._extract_explicit_candidates(question)
        return candidates[0] if candidates else None

    def analyze(
        self,
        question: str,
        indexed_files: Sequence[str] | None = None,
    ) -> FileDetectionReport:
        raw_candidates = self.detect_all(question, indexed_files=indexed_files)
        symbol_identifiers = self._extract_symbol_identifiers(
            question,
            {item.lower() for item in raw_candidates},
        )

        if not raw_candidates:
            return FileDetectionReport(
                raw_candidates=(),
                resolved_files=(),
                ambiguous_matches={},
                unresolved_files=(),
                symbol_identifiers=symbol_identifiers,
                is_file_specific=False,
            )

        if indexed_files is None:
            resolved = tuple(raw_candidates)
            return FileDetectionReport(
                raw_candidates=tuple(raw_candidates),
                resolved_files=resolved,
                ambiguous_matches={},
                unresolved_files=(),
                symbol_identifiers=symbol_identifiers,
                is_file_specific=bool(resolved),
            )

        resolved_list: list[str] = []
        seen_resolved: set[str] = set()
        ambiguous: dict[str, tuple[str, ...]] = {}
        unresolved_list: list[str] = []

        for cand in raw_candidates:
            status, matches = self.resolve_candidate_against_manifest(cand, indexed_files)
            if status == "resolved":
                path = matches[0]
                if path not in seen_resolved:
                    seen_resolved.add(path)
                    resolved_list.append(path)
            elif status == "ambiguous":
                ambiguous[cand] = matches
            else:
                if "/" not in cand and cand.lower().startswith(("self.", "cls.", "this.")):
                    continue
                unresolved_list.append(cand)

        return FileDetectionReport(
            raw_candidates=tuple(raw_candidates),
            resolved_files=tuple(resolved_list),
            ambiguous_matches=ambiguous,
            unresolved_files=tuple(unresolved_list),
            symbol_identifiers=symbol_identifiers,
            is_file_specific=bool(resolved_list or ambiguous or unresolved_list),
        )
