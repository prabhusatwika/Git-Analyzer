from __future__ import annotations

import bisect
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.services.chunking.language_chunkers import detect_language
from app.services.rag.context_packer import (
    PackedContextResult,
    PackedContextUnit,
    build_citation_handle,
)
from app.services.rag.file_detector import normalize_repo_path

_MAX_CITATION_CANDIDATE_CHARS = 512

_SINGLE_LINE_RE = re.compile(r"L([1-9][0-9]*)")
_RANGE_LINE_RE = re.compile(r"L([1-9][0-9]*)-L([1-9][0-9]*)")
_LINE_SUFFIX_CUE_RE = re.compile(
    r"^(?:[lL]\b|[lL][-0-9A-Za-z]|[0-9]+(?:\s*-\s*[lL]?[0-9]+)?$|lines?\b|-[0-9])"
)
_EXTENSIONLESS_FILENAMES = frozenset(
    {
        "dockerfile",
        "makefile",
        "procfile",
        "gemfile",
        "rakefile",
        "brewfile",
        "jenkinsfile",
        "vagrantfile",
        "containerfile",
        "justfile",
        "readme",
        "license",
        "changelog",
        "cmakelists.txt",
    }
)
_PATH_PREFIX_ROOTS = frozenset(
    {
        "src",
        "app",
        "lib",
        "pkg",
        "cmd",
        "test",
        "tests",
        "docs",
        "backend",
        "frontend",
        "packages",
        "scripts",
        "config",
        "configs",
        "api",
    }
)
_IGNORED_PREFIXES = (
    "http://",
    "https://",
    "note:",
    "todo:",
    "warning:",
    "caution:",
    "tip:",
    "important:",
)
_DISALLOWED_PATH_CHARS = frozenset(" \t\r\n\"'`,<>;|*?!{}$")
_COMMON_PROSE_SLASH_PAIRS = frozenset(
    {
        "yes/no",
        "true/false",
        "and/or",
        "or/and",
        "ci/cd",
        "i/o",
        "n/a",
        "min/max",
        "on/off",
        "up/down",
        "read/write",
        "input/output",
        "start/end",
        "pass/fail",
        "hit/miss",
        "left/right",
    }
)
_CITE_AS_INLINE_PREFIX_RE = re.compile(r"^cite\s+as\s*:\s*(.+)$", re.IGNORECASE)
_PROFILE_REPO_FILES_SUFFIX_RE = re.compile(r"\s*\(\d+\s+files?\)\s*$", re.IGNORECASE)
_PATH_SEGMENT_RE = re.compile(r"^(?:[A-Za-z0-9_.\-\[\]]|\([A-Za-z0-9_.\-\[\]]+\))+$")
_DYNAMIC_BRACKET_SEG_RE = re.compile(r"^\[{1,2}(?:\.\.\.)?[A-Za-z0-9_.\-]+\]{1,2}$")
_ATX_HEADING_RE = re.compile(r"^(#{1,6})(?:\s+(.*\S)\s*|\s*)$")
_FOOTER_CITE_LABEL_RE = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:[*_]{1,2}|`)?\s*(?:cite\s+as|citations?|sources?|references?)\s*:?\s*(?:[*_]{1,2}|`)?\s*$",
    re.IGNORECASE,
)
_STANDALONE_CITE_AS_LABEL_RE = _FOOTER_CITE_LABEL_RE
_PURE_CITATION_LINE_RE = re.compile(
    r"^(?:[-*+•]\s+|\d+[.)]\s+)?\s*(?:(?:[*_]{1,2}|`)?\s*cite\s+as\s*:?\s*(?:[*_]{1,2}|`)?\s*)?"
    r"(?:`?\[[^\]\r\n]+\]`?(?:\s*,\s*`?\[[^\]\r\n]+\]`?)*)\s*$",
    re.IGNORECASE,
)


class CitationStatus(StrEnum):
    VALID = "VALID"
    INVALID_FILE = "INVALID_FILE"
    INVALID_LINE_RANGE = "INVALID_LINE_RANGE"
    MALFORMED = "MALFORMED"


class CitationValiditySummaryStatus(StrEnum):
    VALID = "valid"
    PARTIAL_INVALID = "partial_invalid"
    ALL_INVALID = "all_invalid"
    NO_CITATIONS = "no_citations"


class ClaimEvidenceStatus(StrEnum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    INDETERMINATE = "INDETERMINATE"


@dataclass(frozen=True)
class AllowedCitation:
    handle: str
    repository_id: str
    file_path: str
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True)
class AllowedCitationIndex:
    entries: tuple[AllowedCitation, ...]
    handles: frozenset[str]
    file_keys: frozenset[str]
    spec_keys: frozenset[tuple[str, str, int | None, int | None]]


@dataclass(frozen=True)
class VerifiedCitation:
    raw_handle: str
    start_offset: int
    end_offset: int
    status: CitationStatus
    file_path: str = ""
    start_line: int | None = None
    end_line: int | None = None
    reason: str = ""


@dataclass(frozen=True)
class CitationEvidenceAlignment:
    citation: VerifiedCitation
    status: ClaimEvidenceStatus
    claim_text: str
    referenced_symbols: tuple[str, ...]
    cited_file: str
    cited_start_line: int | None = None
    cited_end_line: int | None = None
    reason: str = ""
    evidence_found: bool = False
    mismatched_symbols: tuple[str, ...] = ()
    other_file_matches: tuple[str, ...] = ()


@dataclass(frozen=True)
class CitationVerificationResult:
    original_answer: str
    allowed_handles: tuple[str, ...]
    citations: tuple[VerifiedCitation, ...]
    valid_citations: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    invalid_reasons: dict[str, str]
    invalid_categories: dict[str, int]
    total_citation_count: int
    valid_citation_count: int
    invalid_citation_count: int
    status: CitationValiditySummaryStatus
    alignments: tuple[CitationEvidenceAlignment, ...] = ()
    supported_citations: tuple[str, ...] = ()
    unsupported_citations: tuple[str, ...] = ()
    indeterminate_citations: tuple[str, ...] = ()
    duplicate_citations: tuple[str, ...] = ()
    duplicate_citation_count: int = 0
    has_footer_citations: bool = False
    is_footer_only: bool = False
    footer_citations: tuple[str, ...] = ()


def _is_valid_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _sanitize_unit_for_citation(unit: PackedContextUnit) -> PackedContextUnit | None:
    norm_path = normalize_repo_path(unit.file_path)
    if not norm_path:
        return None
    start = unit.start_line
    end = unit.end_line
    if _is_valid_positive_int(start) and _is_valid_positive_int(end) and start <= end:
        verified_start: int | None = start
        verified_end: int | None = end
    else:
        verified_start = None
        verified_end = None
    return PackedContextUnit(
        file_path=norm_path,
        language=unit.language,
        repository_id=unit.repository_id.strip(),
        start_line=verified_start,
        end_line=verified_end,
        symbol_name=unit.symbol_name,
        chunk_type=unit.chunk_type,
        content=unit.content,
        rank=unit.rank,
        chunk_index=unit.chunk_index,
        merged_chunk_count=unit.merged_chunk_count,
        source_chunk_ids=unit.source_chunk_ids,
        truncated=unit.truncated,
        omitted_start_line=unit.omitted_start_line,
        omitted_end_line=unit.omitted_end_line,
    )


def _handle_spec_key(
    norm_path: str,
    start_line: int | None,
    end_line: int | None,
) -> tuple[str, str, int | None, int | None]:
    path_key = norm_path.lower()
    if start_line is None or end_line is None:
        return (path_key, "file", None, None)
    if start_line == end_line:
        return (path_key, "single", start_line, start_line)
    return (path_key, "range", start_line, end_line)


def _extract_profile_file_handles(
    profile_summary: str | None,
    *,
    target_repo_key: str,
    profile_repository_id: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    if not profile_summary or not profile_summary.strip():
        return ("", ())

    has_repo_header = False
    header_repo = ""
    for line in profile_summary.splitlines():
        stripped_line = line.strip()
        if stripped_line.lower().startswith("repository:"):
            has_repo_header = True
            rest = stripped_line.split(":", 1)[1].strip()
            rest = _PROFILE_REPO_FILES_SUFFIX_RE.sub("", rest).strip()
            if rest and not rest.endswith("..."):
                header_repo = rest
            break

    explicit_repo = (profile_repository_id or "").strip()
    if profile_repository_id is not None and target_repo_key:
        if not explicit_repo or explicit_repo.lower() != target_repo_key:
            return ("", ())
    if has_repo_header and target_repo_key:
        if not header_repo or header_repo.lower() != target_repo_key:
            return ("", ())
    if explicit_repo and header_repo and explicit_repo.lower() != header_repo.lower():
        return ("", ())

    effective_repo = explicit_repo or header_repo
    if target_repo_key and (not effective_repo or effective_repo.lower() != target_repo_key):
        return ("", ())

    paths: list[str] = []
    seen: set[str] = set()
    for raw_line in profile_summary.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(("repository:", "languages:", "package managers:", "readme:")):
            continue
        if low.startswith("readme ("):
            colon_idx = line.find("):")
            if colon_idx == -1:
                continue
            scan_region = line[: colon_idx + 1]
        else:
            scan_region = line

        n = len(scan_region)
        i = 0
        while i < n:
            if scan_region[i] != "[":
                i += 1
                continue
            depth = 1
            j = i + 1
            ok = True
            while j < n and depth > 0:
                ch = scan_region[j]
                if ch in "\r\n`" or unicodedata.category(ch) == "Cc":
                    ok = False
                    break
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                j += 1
            if not ok or depth != 0:
                i += 1
                continue

            inner = scan_region[i + 1 : j - 1]
            i = j
            if not inner or inner != inner.strip() or ":" in inner:
                continue
            if any(
                ch in _DISALLOWED_PATH_CHARS or unicodedata.category(ch) == "Cc" for ch in inner
            ):
                continue
            norm = normalize_repo_path(inner)
            if not norm or norm == ".." or ("/" in norm and ".." in norm.split("/")):
                continue
            segments = [seg for seg in norm.split("/") if seg]
            if not segments or any(
                ("(" in seg or ")" in seg) and not _is_valid_path_segment(seg) for seg in segments
            ):
                continue
            if any(
                ("[" in seg or "]" in seg) and not _DYNAMIC_BRACKET_SEG_RE.fullmatch(seg)
                for seg in segments
            ):
                continue
            if not _looks_like_file_path(norm, frozenset()):
                continue
            key = norm.lower()
            if key not in seen:
                seen.add(key)
                paths.append(norm)

    return (effective_repo, tuple(paths))


def build_allowed_citations(
    packed: PackedContextResult | None,
    *,
    repository_id: str | None = None,
    profile_summary: str | None = None,
    profile_repository_id: str | None = None,
) -> AllowedCitationIndex:
    target_repo_key = (repository_id or "").strip().lower()
    entries: list[AllowedCitation] = []
    handles: set[str] = set()
    file_keys: set[str] = set()
    spec_keys: set[tuple[str, str, int | None, int | None]] = set()
    seen_entry_keys: set[tuple[str, str, str, int | None, int | None]] = set()

    if packed is not None and packed.units:
        for raw_unit in packed.units:
            unit_repo = (raw_unit.repository_id or "").strip()
            if target_repo_key and (not unit_repo or unit_repo.lower() != target_repo_key):
                continue

            safe_unit = _sanitize_unit_for_citation(raw_unit)
            if safe_unit is None:
                continue

            handle = build_citation_handle(safe_unit)
            if not handle:
                continue

            spec = _handle_spec_key(
                safe_unit.file_path,
                safe_unit.start_line,
                safe_unit.end_line,
            )
            dedup_key = (unit_repo.lower(), *spec)
            if dedup_key not in seen_entry_keys:
                seen_entry_keys.add(dedup_key)
                entries.append(
                    AllowedCitation(
                        handle=handle,
                        repository_id=unit_repo,
                        file_path=safe_unit.file_path,
                        start_line=safe_unit.start_line,
                        end_line=safe_unit.end_line,
                    )
                )
            handles.add(handle)
            file_keys.add(spec[0])
            spec_keys.add(spec)

    profile_repo, profile_paths = _extract_profile_file_handles(
        profile_summary,
        target_repo_key=target_repo_key,
        profile_repository_id=profile_repository_id,
    )
    for norm_path in profile_paths:
        handle = f"[{norm_path}]"
        spec = _handle_spec_key(norm_path, None, None)
        dedup_key = (profile_repo.lower(), *spec)
        if dedup_key not in seen_entry_keys:
            seen_entry_keys.add(dedup_key)
            entries.append(
                AllowedCitation(
                    handle=handle,
                    repository_id=profile_repo,
                    file_path=norm_path,
                    start_line=None,
                    end_line=None,
                )
            )
        handles.add(handle)
        file_keys.add(spec[0])
        spec_keys.add(spec)

    return AllowedCitationIndex(
        entries=tuple(entries),
        handles=frozenset(handles),
        file_keys=frozenset(file_keys),
        spec_keys=frozenset(spec_keys),
    )


def _is_standalone_backtick_citation_span(inner_body: str) -> bool:
    if not inner_body or "\n" in inner_body or "\r" in inner_body:
        return False
    stripped = inner_body.strip()
    if not stripped:
        return False
    cite_match = _CITE_AS_INLINE_PREFIX_RE.match(stripped)
    expr = cite_match.group(1).strip() if cite_match else stripped
    if not expr or not expr.startswith("["):
        return False

    n = len(expr)
    pos = 0
    count = 0
    while pos < n:
        if expr[pos] != "[":
            return False
        depth = 1
        scan = pos + 1
        while scan < n and depth > 0:
            ch = expr[scan]
            if ch in "`\r\n":
                return False
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            scan += 1
        if depth != 0:
            return False
        count += 1
        pos = scan
        if pos < n:
            sep_start = pos
            saw_comma = False
            while pos < n and (expr[pos].isspace() or (expr[pos] == "," and not saw_comma)):
                if expr[pos] == ",":
                    saw_comma = True
                pos += 1
            if pos == sep_start or pos >= n or expr[pos] != "[":
                return False
    return count >= 1


def _find_excluded_code_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    lines = text.splitlines(keepends=True)

    # 1. Track fenced code blocks (``` or ~~~).
    offset = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_start = 0
    for line in lines:
        stripped = line.lstrip(" ")
        leading_spaces = len(line) - len(stripped)
        if not in_fence:
            if leading_spaces <= 3 and (stripped.startswith("```") or stripped.startswith("~~~")):
                marker = stripped[0]
                count = 0
                while count < len(stripped) and stripped[count] == marker:
                    count += 1
                # Inline backtick on one line like ```foo``` is inline code, not a fence block.
                rest = stripped[count:]
                if marker == "`" and "`" in rest:
                    offset += len(line)
                    continue
                in_fence = True
                fence_char = marker
                fence_len = count
                fence_start = offset
        else:
            if leading_spaces <= 3 and stripped.startswith(fence_char * fence_len):
                count = 0
                while count < len(stripped) and stripped[count] == fence_char:
                    count += 1
                after = stripped[count:].strip()
                if count >= fence_len and not after:
                    in_fence = False
                    spans.append((fence_start, offset + len(line)))
        offset += len(line)

    if in_fence:
        spans.append((fence_start, len(text)))

    # 2. Track inline backtick spans outside fenced blocks.
    fence_spans = list(spans)
    fence_starts = [s for s, _ in fence_spans]

    def _inside_fence(pos: int) -> bool:
        idx = bisect.bisect_right(fence_starts, pos) - 1
        if idx >= 0:
            _, end = fence_spans[idx]
            return pos < end
        return False

    pos = 0
    n = len(text)
    while pos < n:
        if _inside_fence(pos):
            pos += 1
            continue
        if text[pos] == "`":
            run = 1
            while pos + run < n and text[pos + run] == "`":
                run += 1
            tick_seq = "`" * run
            close_idx = text.find(tick_seq, pos + run)
            while close_idx != -1:
                after_ok = close_idx + run >= n or text[close_idx + run] != "`"
                before_ok = text[close_idx - 1] != "`"
                if after_ok and before_ok:
                    break
                close_idx = text.find(tick_seq, close_idx + 1)
            if close_idx != -1:
                # Only treat inline code on same or adjacent prose paragraph lines (no blank line)
                if "\n\n" not in text[pos : close_idx + run]:
                    inner_body = text[pos + run : close_idx]
                    if not _is_standalone_backtick_citation_span(inner_body):
                        spans.append((pos, close_idx + run))
                    pos = close_idx + run
                    continue
            pos += run
            continue
        pos += 1

    if not spans:
        return []
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _has_balanced_brackets(token: str) -> bool:
    depth = 0
    for ch in token:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _is_valid_path_segment(seg: str, *, allow_dotdot: bool = False) -> bool:
    if not seg or seg == ".":
        return False
    if seg == "..":
        return allow_dotdot
    if not _PATH_SEGMENT_RE.fullmatch(seg):
        return False
    if not _has_balanced_brackets(seg):
        return False
    if "()" in seg or "[]" in seg:
        return False
    return any(ch.isalnum() for ch in seg)


def _looks_like_file_path(
    token: str,
    allowed_file_keys: frozenset[str],
    *,
    allow_relaxed_multi_segment: bool = False,
) -> bool:
    if not token:
        return False
    if any(ch in _DISALLOWED_PATH_CHARS or unicodedata.category(ch) == "Cc" for ch in token):
        return False
    if token.startswith(("/", "\\")):
        # Allow normalized paths like ./ or / inside explicit checks below; reject // protocol-like
        if token.startswith("//"):
            return False

    norm = normalize_repo_path(token)
    if not norm:
        return False
    if norm.lower() in allowed_file_keys:
        return True
    if token.lower() in _COMMON_PROSE_SLASH_PAIRS or norm.lower() in _COMMON_PROSE_SLASH_PAIRS:
        return False

    basename = norm.rsplit("/", 1)[-1]
    if not basename or basename in {".", ".."}:
        return False

    segments = [seg for seg in norm.split("/") if seg] if ("/" in norm or "\\" in token) else []
    if segments and any(
        ("(" in seg or ")" in seg) and not _is_valid_path_segment(seg, allow_dotdot=True)
        for seg in segments
    ):
        return False

    if basename.lower() in _EXTENSIONLESS_FILENAMES:
        return True

    if "." in basename:
        if basename.startswith(".") and basename.count(".") == 1:
            return len(basename) >= 3 and any(ch.isalpha() for ch in basename[1:])
        stem, ext = basename.rsplit(".", 1)
        if (
            stem
            and (stem[0].isalnum() or stem[0] in {"_", "."})
            and 1 <= len(ext) <= 10
            and ext.isalnum()
            and any(ch.isalpha() for ch in ext)
        ):
            return True
        if not ("/" in norm or "\\" in token):
            return False

    if "/" in norm or "\\" in token:
        if not segments:
            return False
        has_all_valid_segments = all(
            _is_valid_path_segment(s, allow_dotdot=True) for s in segments
        ) and any(_is_valid_path_segment(s, allow_dotdot=False) for s in segments)
        if not has_all_valid_segments:
            return False
        if len(segments) >= 3:
            return True
        if len(segments) == 2:
            if segments[0].lower() in _PATH_PREFIX_ROOTS:
                return True
            if allow_relaxed_multi_segment and any("_" in seg or "-" in seg for seg in segments):
                return True
    return False


def _evaluate_candidate(
    inner: str,
    allowed: AllowedCitationIndex,
) -> tuple[CitationStatus, str, int | None, int | None, str] | None:
    if not inner or "\n" in inner or "\r" in inner:
        return None
    stripped = inner.strip()
    if not stripped:
        return None
    stripped_low = stripped.lower()
    if stripped_low.startswith(_IGNORED_PREFIXES):
        return None

    has_outer_padding = stripped != inner

    if ":" in stripped:
        head, tail = stripped.split(":", 1)
        head_s = head.strip()
        tail_s = tail.strip()

        is_line_cue = bool(_LINE_SUFFIX_CUE_RE.match(tail_s)) or tail_s == ""
        is_path_head = _looks_like_file_path(
            head_s,
            allowed.file_keys,
            allow_relaxed_multi_segment=True,
        )
        if not (is_path_head and (is_line_cue or ":" in tail_s)):
            return None

        norm_path = normalize_repo_path(head_s)
        has_colon_spacing = (head != head_s) or (tail != tail_s)
        if has_outer_padding or has_colon_spacing or not norm_path:
            return (
                CitationStatus.MALFORMED,
                norm_path,
                None,
                None,
                "Malformed citation whitespace or empty line specifier",
            )
        if "/" in norm_path and ".." in norm_path.split("/"):
            return (
                CitationStatus.MALFORMED,
                norm_path,
                None,
                None,
                "Malformed path traversal inside citation handle",
            )

        single_m = _SINGLE_LINE_RE.fullmatch(tail_s)
        if single_m:
            line = int(single_m.group(1))
            if norm_path.lower() not in allowed.file_keys:
                return (
                    CitationStatus.INVALID_FILE,
                    norm_path,
                    line,
                    line,
                    f"Cited file '{norm_path}' is not in the final packed context",
                )
            spec = _handle_spec_key(norm_path, line, line)
            if spec in allowed.spec_keys:
                return (CitationStatus.VALID, norm_path, line, line, "")
            return (
                CitationStatus.INVALID_LINE_RANGE,
                norm_path,
                line,
                line,
                f"Cited line L{line} does not match an allowed citation range",
            )

        range_m = _RANGE_LINE_RE.fullmatch(tail_s)
        if range_m:
            start_line = int(range_m.group(1))
            end_line = int(range_m.group(2))
            if start_line >= end_line:
                return (
                    CitationStatus.MALFORMED,
                    norm_path,
                    None,
                    None,
                    f"Malformed or non-ascending citation line range '{tail_s}'",
                )
            if norm_path.lower() not in allowed.file_keys:
                return (
                    CitationStatus.INVALID_FILE,
                    norm_path,
                    start_line,
                    end_line,
                    f"Cited file '{norm_path}' is not in the final packed context",
                )
            spec = _handle_spec_key(norm_path, start_line, end_line)
            if spec in allowed.spec_keys:
                return (CitationStatus.VALID, norm_path, start_line, end_line, "")
            return (
                CitationStatus.INVALID_LINE_RANGE,
                norm_path,
                start_line,
                end_line,
                f"Cited line range L{start_line}-L{end_line} does not match packed context",
            )

        return (
            CitationStatus.MALFORMED,
            norm_path,
            None,
            None,
            f"Unsupported or invalid line specifier ':{tail_s}'",
        )

    # No colon: file-level citation candidate.
    if not _looks_like_file_path(stripped, allowed.file_keys):
        return None

    norm_path = normalize_repo_path(stripped)
    if has_outer_padding or not norm_path:
        return (
            CitationStatus.MALFORMED,
            norm_path,
            None,
            None,
            "Malformed padding inside file citation handle",
        )
    if "/" in norm_path and ".." in norm_path.split("/"):
        return (
            CitationStatus.MALFORMED,
            norm_path,
            None,
            None,
            "Malformed path traversal inside citation handle",
        )

    if norm_path.lower() not in allowed.file_keys:
        return (
            CitationStatus.INVALID_FILE,
            norm_path,
            None,
            None,
            f"Cited file '{norm_path}' is not in the final packed context",
        )

    spec = _handle_spec_key(norm_path, None, None)
    if spec in allowed.spec_keys:
        return (CitationStatus.VALID, norm_path, None, None, "")
    return (
        CitationStatus.INVALID_LINE_RANGE,
        norm_path,
        None,
        None,
        f"File-level citation '{norm_path}' lacks required verified line range",
    )


_MAX_ALIGNMENT_CITATIONS = 100
_MAX_CLAIM_CHARS = 500
_MAX_CLAIM_BACK_CHARS = 400
_MAX_CLAIM_FWD_CHARS = 200

_COMMON_CODE_KEYWORDS = frozenset(
    {
        "def",
        "class",
        "return",
        "import",
        "from",
        "async",
        "await",
        "if",
        "else",
        "elif",
        "try",
        "except",
        "finally",
        "raise",
        "with",
        "as",
        "for",
        "while",
        "yield",
        "pass",
        "break",
        "continue",
        "lambda",
        "global",
        "nonlocal",
        "assert",
        "self",
        "cls",
        "const",
        "let",
        "var",
        "function",
        "interface",
        "type",
        "enum",
        "export",
        "default",
        "new",
        "this",
        "super",
        "extends",
        "implements",
        "public",
        "private",
        "protected",
        "static",
        "readonly",
        "true",
        "false",
        "null",
        "undefined",
        "none",
        "int",
        "str",
        "float",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "object",
        "any",
        "number",
        "string",
        "boolean",
        "void",
        "promise",
        "array",
        "map",
        "optional",
        "union",
    }
)

_COMMON_PROSE_TERMS = frozenset(
    {
        "app",
        "api",
        "code",
        "file",
        "files",
        "module",
        "modules",
        "line",
        "lines",
        "start",
        "end",
        "overview",
        "summary",
        "detail",
        "details",
        "note",
        "notes",
        "status",
        "todo",
        "verified",
        "proposed",
        "inference",
        "error",
        "errors",
        "issue",
        "issues",
        "risk",
        "risks",
        "data",
        "result",
        "results",
        "test",
        "tests",
        "example",
        "examples",
        "context",
        "repository",
        "backend",
        "frontend",
        "server",
        "client",
        "service",
        "services",
        "route",
        "routes",
        "handler",
        "handlers",
        "component",
        "components",
        "method",
        "methods",
        "function",
        "functions",
        "class",
        "classes",
        "variable",
        "variables",
        "constant",
        "constants",
        "value",
        "values",
        "setting",
        "settings",
        "config",
        "configs",
        "configuration",
        "parameter",
        "parameters",
        "param",
        "params",
        "argument",
        "arguments",
        "arg",
        "args",
        "database",
        "databases",
        "storage",
        "infrastructure",
        "tool",
        "tools",
        "project",
        "system",
        "architecture",
        "setup",
        "usage",
        "logic",
        "flow",
    }
)

_STATUS_TAGS = frozenset(
    {
        "verified",
        "proposed",
        "inference",
        "note",
        "todo",
        "warning",
        "caution",
        "important",
    }
)

_FILE_EXTENSION_STOPWORDS = frozenset(
    {
        "py",
        "ts",
        "tsx",
        "js",
        "jsx",
        "json",
        "yaml",
        "yml",
        "toml",
        "md",
        "html",
        "css",
        "txt",
    }
)

_FRAMED_CODE_CONSTRUCT_RE = re.compile(
    r"\b(?:function|def|method|class|interface|variable|constant|component)\s+"
    r"(?:`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`|"
    r"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*))",
    re.IGNORECASE,
)
_BACKTICKED_CODE_TOKEN_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`")
_CALL_SYNTAX_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\(\)")
_CAMEL_OR_PASCAL_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+)\b")
_SNAKE_CASE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


def _extract_claim_text(text: str, start_offset: int, end_offset: int) -> str:
    n = len(text)
    pos = start_offset - 1
    min_pos = max(0, start_offset - _MAX_CLAIM_BACK_CHARS)
    claim_start = min_pos
    while pos >= min_pos:
        ch = text[pos]
        if ch == "\n":
            if pos > 0 and text[pos - 1] == "\n":
                claim_start = pos + 1
                break
            rest = text[pos + 1 : start_offset].lstrip(" \t")
            if rest.startswith(("- ", "* ", "+ ", "• ")) or re.match(r"^\d+[.)]\s+", rest):
                claim_start = pos + 1
                break
        elif ch in ".!?":
            after = text[pos + 1 : start_offset]
            if after and (after[0].isspace() or after.startswith("\n")):
                before = text[max(0, pos - 5) : pos + 1].lower()
                if not any(
                    before.endswith(abbrev)
                    for abbrev in (".py", ".ts", ".js", "e.g.", "i.e.", "vs.")
                ):
                    claim_start = pos + 1
                    break
        elif ch == "]":
            claim_start = pos + 1
            break
        pos -= 1

    pos = end_offset
    max_pos = min(n, end_offset + _MAX_CLAIM_FWD_CHARS)
    claim_end = max_pos
    while pos < max_pos:
        ch = text[pos]
        if ch == "\n":
            claim_end = pos
            break
        elif ch in ".!?":
            after = text[pos + 1 : min(n, pos + 3)]
            if not after or after[0].isspace() or after[0] == "\n":
                claim_end = pos + 1
                break
        elif ch == "[":
            claim_end = pos
            break
        pos += 1

    raw_claim = text[claim_start:claim_end].strip()
    raw_claim = re.sub(r"^[-*+•]\s+", "", raw_claim)
    raw_claim = re.sub(r"^\d+[.)]\s+", "", raw_claim)
    if len(raw_claim) > _MAX_CLAIM_CHARS:
        raw_claim = raw_claim[:_MAX_CLAIM_CHARS]
    return raw_claim.strip()


def _extract_claim_symbols(
    claim_text: str,
    cited_file: str,
) -> tuple[tuple[str, str], ...]:
    if not claim_text:
        return ()

    # Strip citation handles from claim text
    clean = re.sub(r"`?\[(?:[^\]\n]+)\]`?", " ", claim_text)
    # Strip file paths with extensions
    clean = re.sub(
        r"[\w.\-/]+\.(?:py|tsx?|jsx?|json|ya?ml|toml|md|html|css)\b",
        " ",
        clean,
        flags=re.IGNORECASE,
    )

    norm_file = normalize_repo_path(cited_file).lower()
    file_stem = norm_file.rsplit("/", 1)[-1].split(".", 1)[0]

    raw_candidates: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add_candidate(sym: str, kind: str) -> None:
        token = sym.strip("`'\"().,;: ")
        if not token:
            return
        low = token.lower()
        if low in seen:
            return
        seen.add(low)
        raw_candidates.append((token, kind))

    # 1. Framed constructs (function, class, method, etc.)
    for m in _FRAMED_CODE_CONSTRUCT_RE.finditer(clean):
        prefix = m.group(0).split()[0].lower()
        ident = m.group(1) or m.group(2)
        if ident:
            if prefix == "class":
                kind = "class"
            elif prefix in ("function", "def"):
                kind = "function"
            elif prefix == "method":
                kind = "method"
            else:
                kind = "code"
            _add_candidate(ident, kind)

    # 2. Call syntax foo() or obj.method()
    for m in _CALL_SYNTAX_RE.finditer(clean):
        _add_candidate(m.group(1), "call")

    # 3. Backticked tokens
    for m in _BACKTICKED_CODE_TOKEN_RE.finditer(clean):
        _add_candidate(m.group(1), "backtick")

    # 4. PascalCase / CamelCase words
    for m in _CAMEL_OR_PASCAL_RE.finditer(clean):
        _add_candidate(m.group(0), "pascal")

    # 5. snake_case with underscore
    for m in _SNAKE_CASE_RE.finditer(clean):
        _add_candidate(m.group(0), "snake")

    valid_symbols: list[tuple[str, str]] = []
    for token, kind in raw_candidates:
        low = token.lower()
        if len(token) < 2 or len(token) > 60:
            continue
        if low in _COMMON_CODE_KEYWORDS or low in _COMMON_PROSE_TERMS:
            continue
        if low in _STATUS_TAGS or low in _FILE_EXTENSION_STOPWORDS:
            continue
        if low == file_stem:
            continue
        valid_symbols.append((token, kind))

    return tuple(valid_symbols[:10])


_CODE_COMMENT_OR_STRING_RE = re.compile(
    r'"""(?:\\.|[\s\S])*?"""|'
    r"'''(?:\\.|[\s\S])*?'''|"
    r"/\*[\s\S]*?\*/|"
    r"//[^\r\n]*|"
    r"#[^\r\n]*|"
    r'"(?:\\.|[^"\\])*"|'
    r"'(?:\\.|[^'\\])*'|"
    r"`(?:\\.|[^`\\])*`"
)


def _strip_comments_and_strings(code: str) -> str:
    def _replacer(m: re.Match[str]) -> str:
        s = m.group(0)
        return "".join("\n" if ch == "\n" else " " for ch in s)

    return _CODE_COMMENT_OR_STRING_RE.sub(_replacer, code)


def _check_symbol_in_unit(
    sym: str,
    unit_content: str,
    unit_symbol: str,
    tokens: set[str],
    norm_tokens: set[str],
) -> bool:
    if not sym:
        return False

    if "." in sym:
        clean_content = _strip_comments_and_strings(unit_content)

        # 1. Exact dotted identifier with word boundary
        if re.search(rf"\b{re.escape(sym)}\b", clean_content):
            return True

        parts = [p for p in sym.split(".") if p]
        if not parts:
            return False

        # 2. Structural attribute-chain matching (allowing whitespace around dots)
        chain_pattern = r"\b" + r"\s*\.\s*".join(re.escape(p) for p in parts) + r"\b"
        if re.search(chain_pattern, clean_content):
            return True

        # 3. Attribute-chain matching with naming convention tolerance on chain components
        norm_parts = [re.sub(r"[_\-]", "", p).lower() for p in parts]
        for m in re.finditer(
            r"\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\.\s*[A-Za-z_][A-Za-z0-9_]*)+\b",
            clean_content,
        ):
            code_parts = [
                re.sub(r"[_\-]", "", cp.strip()).lower()
                for cp in m.group(0).split(".")
                if cp.strip()
            ]
            if len(code_parts) == len(norm_parts) and code_parts == norm_parts:
                return True

        return False

    # Non-dotted symbols: check unit_symbol, exact tokens, and naming convention tolerance
    if unit_symbol and unit_symbol == sym:
        return True
    if unit_symbol:
        sym_norm = re.sub(r"[_\-]", "", sym).lower()
        unit_sym_norm = re.sub(r"[_\-]", "", unit_symbol).lower()
        if sym_norm == unit_sym_norm:
            return True

    if sym in tokens:
        return True

    # Convention tolerance (snake_case vs camelCase vs PascalCase)
    sym_norm = re.sub(r"[_\-]", "", sym).lower()
    if sym_norm in norm_tokens:
        return True

    return False


_NL_CLAIM_STOPWORDS = frozenset(
    {
        "about",
        "above",
        "across",
        "actual",
        "actually",
        "after",
        "again",
        "against",
        "also",
        "another",
        "any",
        "are",
        "around",
        "available",
        "based",
        "basic",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "build",
        "builds",
        "built",
        "call",
        "called",
        "calls",
        "cannot",
        "case",
        "cases",
        "check",
        "checks",
        "core",
        "could",
        "create",
        "creates",
        "created",
        "current",
        "currently",
        "custom",
        "default",
        "defaults",
        "defined",
        "defines",
        "display",
        "displays",
        "displayed",
        "does",
        "done",
        "during",
        "each",
        "either",
        "else",
        "ensure",
        "ensures",
        "every",
        "existing",
        "explicit",
        "explicitly",
        "first",
        "following",
        "from",
        "general",
        "gets",
        "give",
        "gives",
        "given",
        "handle",
        "handled",
        "handles",
        "handling",
        "have",
        "having",
        "here",
        "however",
        "implemented",
        "implements",
        "including",
        "instead",
        "into",
        "itself",
        "just",
        "keep",
        "keeps",
        "known",
        "later",
        "like",
        "main",
        "make",
        "makes",
        "many",
        "might",
        "more",
        "most",
        "must",
        "name",
        "named",
        "names",
        "need",
        "needs",
        "never",
        "next",
        "none",
        "only",
        "other",
        "others",
        "otherwise",
        "over",
        "part",
        "parts",
        "pass",
        "passed",
        "passes",
        "passing",
        "perform",
        "performs",
        "performed",
        "present",
        "provide",
        "provides",
        "provided",
        "rather",
        "real",
        "related",
        "remains",
        "return",
        "returned",
        "returns",
        "returning",
        "robust",
        "runs",
        "running",
        "same",
        "sets",
        "setting",
        "should",
        "show",
        "shown",
        "shows",
        "showing",
        "simple",
        "simply",
        "since",
        "some",
        "specific",
        "specifically",
        "step",
        "steps",
        "still",
        "such",
        "support",
        "supported",
        "supports",
        "take",
        "takes",
        "taking",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "though",
        "through",
        "under",
        "unless",
        "until",
        "used",
        "uses",
        "using",
        "very",
        "well",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "will",
        "with",
        "within",
        "without",
        "work",
        "works",
        "working",
        "would",
    }
)


def _stem_nl_token(token: str) -> str:
    low = token.lower()
    if len(low) <= 4:
        return low
    if low.endswith("ies") and len(low) > 5:
        return low[:-3] + "y"
    if low.endswith("ing") and len(low) > 6:
        base = low[:-3]
        if base.endswith(("s", "z", "v", "c", "g")):
            return base
        return base
    if low.endswith("es") and len(low) > 5 and low.endswith(("ches", "shes", "sses", "xes", "zes")):
        return low[:-2]
    if low.endswith("s") and not low.endswith("ss") and len(low) > 4:
        return low[:-1]
    if low.endswith("ed") and len(low) > 5:
        return low[:-2]
    return low


def _extract_plain_claim_terms(claim_text: str, cited_file: str) -> tuple[str, ...]:
    if not claim_text:
        return ()
    clean = re.sub(r"`?\[(?:[^\]\n]+)\]`?", " ", claim_text)
    clean = re.sub(
        r"[\w.\-/]+\.(?:py|tsx?|jsx?|json|ya?ml|toml|md|html|css)\b",
        " ",
        clean,
        flags=re.IGNORECASE,
    )
    norm_file = normalize_repo_path(cited_file).lower()
    file_stem = norm_file.rsplit("/", 1)[-1].split(".", 1)[0]

    terms: list[str] = []
    seen: set[str] = set()
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9]{3,}", clean):
        low = raw.lower()
        if (
            low in _NL_CLAIM_STOPWORDS
            or low in _COMMON_PROSE_TERMS
            or low in _COMMON_CODE_KEYWORDS
            or low in _STATUS_TAGS
            or low in _FILE_EXTENSION_STOPWORDS
            or low == file_stem
        ):
            continue
        stem = _stem_nl_token(low)
        if stem in seen or len(stem) < 3:
            continue
        seen.add(stem)
        terms.append(low)
    return tuple(terms)


def _extract_unit_nl_tokens(unit_content: str, unit_symbol: str) -> set[str]:
    raw_idents = re.findall(r"[A-Za-z0-9_]+", f"{unit_symbol or ''} {unit_content or ''}")
    tokens: set[str] = set()
    for ident in raw_idents:
        for under_part in ident.split("_"):
            if not under_part:
                continue
            camel_parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", under_part).split()
            for part in camel_parts:
                low = part.lower()
                if len(low) >= 3:
                    tokens.add(low)
                    tokens.add(_stem_nl_token(low))
    return tokens


def _is_citation_item_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return bool(_PURE_CITATION_LINE_RE.match(stripped))


def _find_footer_citation_blocks(text: str) -> list[tuple[int, int]]:
    """
    Identifies [start_offset, end_offset) spans of bottom-of-answer footer citation lists.
    A footer citation block begins with a footer label (e.g. `### Cite As:`, `**Sources:**`,
    `Citations:`) outside fenced code blocks, where all subsequent non-blank lines consist
    solely of citation handles.
    """
    if not text:
        return []

    lines = text.splitlines(keepends=True)
    n_lines = len(lines)
    if n_lines == 0:
        return []

    # Track fenced code blocks so code inside fences is never detected as footer labels
    line_in_fence: list[bool] = [False] * n_lines
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(lines):
        l_stripped = line.lstrip(" ")
        lead_spaces = len(line) - len(l_stripped)
        if not in_fence:
            if lead_spaces <= 3 and (l_stripped.startswith("```") or l_stripped.startswith("~~~")):
                marker_ch = l_stripped[0]
                cnt = 0
                while cnt < len(l_stripped) and l_stripped[cnt] == marker_ch:
                    cnt += 1
                rest = l_stripped[cnt:]
                if not (marker_ch == "`" and "`" in rest):
                    in_fence = True
                    fence_char = marker_ch
                    fence_len = cnt
                    line_in_fence[idx] = True
        else:
            line_in_fence[idx] = True
            if lead_spaces <= 3 and l_stripped.startswith(fence_char * fence_len):
                cnt = 0
                while cnt < len(l_stripped) and l_stripped[cnt] == fence_char:
                    cnt += 1
                if cnt >= fence_len and not l_stripped[cnt:].strip():
                    in_fence = False

    line_starts: list[int] = []
    curr = 0
    for line in lines:
        line_starts.append(curr)
        curr += len(line)

    footer_blocks: list[tuple[int, int]] = []

    for idx in range(n_lines):
        if line_in_fence[idx]:
            continue
        line_str = lines[idx].strip()
        if not _FOOTER_CITE_LABEL_RE.match(line_str):
            continue

        has_items = False
        all_items = True
        end_line_idx = idx + 1

        for sub_idx in range(idx + 1, n_lines):
            if line_in_fence[sub_idx]:
                all_items = False
                break
            sub_line = lines[sub_idx].strip()
            if not sub_line:
                continue

            atx_m = _ATX_HEADING_RE.match(sub_line)
            if atx_m and not _is_citation_item_line(sub_line):
                break

            if _is_citation_item_line(sub_line):
                has_items = True
                end_line_idx = sub_idx + 1
            else:
                all_items = False
                break

        if has_items and all_items:
            start_pos = line_starts[idx]
            end_pos = line_starts[end_line_idx - 1] + len(lines[end_line_idx - 1])
            footer_blocks.append((start_pos, end_pos))

    return footer_blocks


def align_citations_with_evidence(
    answer: str,
    citations: Sequence[VerifiedCitation],
    packed: PackedContextResult | None,
    *,
    repository_id: str | None = None,
    profile_summary: str | None = None,
    profile_repository_id: str | None = None,
    footer_blocks: Sequence[tuple[int, int]] | None = None,
) -> tuple[CitationEvidenceAlignment, ...]:
    if not answer or not citations:
        return ()

    target_repo_key = (repository_id or "").strip().lower()
    units_by_file: dict[str, list[tuple[PackedContextUnit, set[str], set[str]]]] = {}
    all_repo_symbols: dict[str, set[str]] = {}
    all_repo_symbols_exact: dict[str, set[str]] = {}

    if packed is not None and packed.units:
        for raw_unit in packed.units:
            unit_repo = (raw_unit.repository_id or "").strip()
            if target_repo_key and (not unit_repo or unit_repo.lower() != target_repo_key):
                continue

            safe_unit = _sanitize_unit_for_citation(raw_unit)
            if safe_unit is None:
                continue

            path_key = safe_unit.file_path.lower()
            tokens = set(re.findall(r"[A-Za-z0-9_]+", safe_unit.content))
            if safe_unit.symbol_name:
                tokens.add(safe_unit.symbol_name)
            norm_tokens = {re.sub(r"[_\-]", "", t).lower() for t in tokens}

            units_by_file.setdefault(path_key, []).append((safe_unit, tokens, norm_tokens))

            for t in tokens:
                all_repo_symbols_exact.setdefault(t, set()).add(safe_unit.file_path)
            for nt in norm_tokens:
                all_repo_symbols.setdefault(nt, set()).add(safe_unit.file_path)

            clean_unit_content = _strip_comments_and_strings(safe_unit.content)
            found_chains = re.finditer(
                r"\b[A-Za-z_][A-Za-z0-9_]*(?:\s*\.\s*[A-Za-z_][A-Za-z0-9_]*)+\b",
                clean_unit_content,
            )
            for m in found_chains:
                norm_chain = re.sub(r"\s*\.\s*", ".", m.group(0))
                all_repo_symbols_exact.setdefault(norm_chain, set()).add(safe_unit.file_path)
                ch_norm = re.sub(r"[_\-]", "", norm_chain).lower()
                all_repo_symbols.setdefault(ch_norm, set()).add(safe_unit.file_path)

    profile_repo, profile_paths = _extract_profile_file_handles(
        profile_summary,
        target_repo_key=target_repo_key,
        profile_repository_id=profile_repository_id,
    )
    profile_file_keys = {p.lower() for p in profile_paths}
    profile_text_tokens = (
        set(re.findall(r"[A-Za-z0-9_]+", profile_summary)) if profile_summary else set()
    )

    alignments: list[CitationEvidenceAlignment] = []
    checked_count = 0
    active_footer_blocks = (
        footer_blocks if footer_blocks is not None else _find_footer_citation_blocks(answer)
    )

    for citation in citations:
        if citation.status != CitationStatus.VALID:
            continue
        if checked_count >= _MAX_ALIGNMENT_CITATIONS:
            break
        checked_count += 1

        claim_text = _extract_claim_text(answer, citation.start_offset, citation.end_offset)
        extracted = _extract_claim_symbols(claim_text, citation.file_path)
        symbols = tuple(sym for sym, _ in extracted)

        in_footer = any(
            fb_start <= citation.start_offset and citation.end_offset <= fb_end
            for fb_start, fb_end in active_footer_blocks
        )
        if in_footer:
            alignments.append(
                CitationEvidenceAlignment(
                    citation=citation,
                    status=ClaimEvidenceStatus.INDETERMINATE,
                    claim_text=claim_text,
                    referenced_symbols=symbols,
                    cited_file=citation.file_path,
                    cited_start_line=citation.start_line,
                    cited_end_line=citation.end_line,
                    reason=(
                        "Citation is located in a detached footer list without inline "
                        "claim attachment; cannot prove grounding of preceding claims"
                    ),
                    evidence_found=False,
                )
            )
            continue

        norm_path_key = normalize_repo_path(citation.file_path).lower()

        if not symbols:
            if norm_path_key in units_by_file:
                matching = units_by_file[norm_path_key]
                if citation.start_line is not None and citation.end_line is not None:
                    exact_match = [
                        item
                        for item in matching
                        if item[0].start_line == citation.start_line
                        and item[0].end_line == citation.end_line
                    ]
                    if exact_match:
                        matching = exact_match
                    else:
                        overlapping = [
                            item
                            for item in matching
                            if item[0].start_line is not None
                            and item[0].end_line is not None
                            and item[0].start_line <= citation.start_line
                            and item[0].end_line >= citation.end_line
                        ]
                        if overlapping:
                            matching = overlapping

                claim_terms = _extract_plain_claim_terms(claim_text, citation.file_path)
                if len(claim_terms) >= 2:
                    unit_nl_tokens: set[str] = set()
                    for u_item, _, _ in matching:
                        unit_nl_tokens |= _extract_unit_nl_tokens(
                            u_item.content,
                            u_item.symbol_name,
                        )
                    matched_terms = [
                        t
                        for t in claim_terms
                        if t in unit_nl_tokens or _stem_nl_token(t) in unit_nl_tokens
                    ]
                    if len(matched_terms) >= 2 and (len(matched_terms) / len(claim_terms)) >= 0.5:
                        alignments.append(
                            CitationEvidenceAlignment(
                                citation=citation,
                                status=ClaimEvidenceStatus.SUPPORTED,
                                claim_text=claim_text,
                                referenced_symbols=(),
                                cited_file=citation.file_path,
                                cited_start_line=citation.start_line,
                                cited_end_line=citation.end_line,
                                reason=(
                                    f"Plain-language domain terms {matched_terms} confirmed "
                                    f"in cited unit '{citation.raw_handle}'"
                                ),
                                evidence_found=True,
                                mismatched_symbols=(),
                                other_file_matches=(),
                            )
                        )
                        continue

            alignments.append(
                CitationEvidenceAlignment(
                    citation=citation,
                    status=ClaimEvidenceStatus.INDETERMINATE,
                    claim_text=claim_text,
                    referenced_symbols=(),
                    cited_file=citation.file_path,
                    cited_start_line=citation.start_line,
                    cited_end_line=citation.end_line,
                    reason="No explicit testable technical symbols found in claim",
                    evidence_found=False,
                )
            )
            continue

        if norm_path_key in units_by_file:
            matching = units_by_file[norm_path_key]
            if citation.start_line is not None and citation.end_line is not None:
                exact_match = [
                    item
                    for item in matching
                    if item[0].start_line == citation.start_line
                    and item[0].end_line == citation.end_line
                ]
                if exact_match:
                    matching = exact_match
                else:
                    overlapping = [
                        item
                        for item in matching
                        if item[0].start_line is not None
                        and item[0].end_line is not None
                        and item[0].start_line <= citation.start_line
                        and item[0].end_line >= citation.end_line
                    ]
                    if overlapping:
                        matching = overlapping

            combined_content = "\n".join(u[0].content for u in matching)
            combined_symbol = next((u[0].symbol_name for u in matching if u[0].symbol_name), "")
            combined_tokens: set[str] = set()
            combined_norm_tokens: set[str] = set()
            for _, toks, ntoks in matching:
                combined_tokens |= toks
                combined_norm_tokens |= ntoks

            matched_symbols: list[str] = []
            missing_symbols: list[str] = []
            cross_file_matches: dict[str, list[str]] = {}

            for sym in symbols:
                if _check_symbol_in_unit(
                    sym,
                    combined_content,
                    combined_symbol,
                    combined_tokens,
                    combined_norm_tokens,
                ):
                    matched_symbols.append(sym)
                else:
                    missing_symbols.append(sym)
                    sym_norm = re.sub(r"[_\-]", "", sym).lower()
                    other_files = (
                        all_repo_symbols_exact.get(sym) or all_repo_symbols.get(sym_norm) or set()
                    )
                    cross = sorted({f for f in other_files if f.lower() != norm_path_key})
                    if cross:
                        cross_file_matches[sym] = cross

            if missing_symbols:
                all_cross: list[str] = []
                for cf in cross_file_matches.values():
                    all_cross.extend(cf)
                dedup_cross = tuple(sorted(set(all_cross)))
                if dedup_cross:
                    reason = (
                        f"Symbol(s) {missing_symbols} absent from cited unit "
                        f"'{citation.raw_handle}' (found in {dedup_cross})"
                    )
                else:
                    reason = (
                        f"Symbol(s) {missing_symbols} absent from cited unit "
                        f"'{citation.raw_handle}'"
                    )
                alignments.append(
                    CitationEvidenceAlignment(
                        citation=citation,
                        status=ClaimEvidenceStatus.UNSUPPORTED,
                        claim_text=claim_text,
                        referenced_symbols=symbols,
                        cited_file=citation.file_path,
                        cited_start_line=citation.start_line,
                        cited_end_line=citation.end_line,
                        reason=reason,
                        evidence_found=False,
                        mismatched_symbols=tuple(missing_symbols),
                        other_file_matches=dedup_cross,
                    )
                )
            else:
                alignments.append(
                    CitationEvidenceAlignment(
                        citation=citation,
                        status=ClaimEvidenceStatus.SUPPORTED,
                        claim_text=claim_text,
                        referenced_symbols=symbols,
                        cited_file=citation.file_path,
                        cited_start_line=citation.start_line,
                        cited_end_line=citation.end_line,
                        reason=(
                            f"Symbol(s) {matched_symbols} confirmed in cited unit "
                            f"'{citation.raw_handle}'"
                        ),
                        evidence_found=True,
                        mismatched_symbols=(),
                        other_file_matches=(),
                    )
                )
        elif norm_path_key in profile_file_keys:
            # Profile-only citation
            code_symbols = [
                sym for sym, kind in extracted if kind in ("function", "class", "method", "call")
            ]
            if code_symbols:
                alignments.append(
                    CitationEvidenceAlignment(
                        citation=citation,
                        status=ClaimEvidenceStatus.UNSUPPORTED,
                        claim_text=claim_text,
                        referenced_symbols=symbols,
                        cited_file=citation.file_path,
                        cited_start_line=None,
                        cited_end_line=None,
                        reason=(
                            f"Profile citation '{citation.raw_handle}' cannot provide "
                            f"source code evidence for symbol(s): {code_symbols}"
                        ),
                        evidence_found=False,
                        mismatched_symbols=tuple(code_symbols),
                        other_file_matches=(),
                    )
                )
            else:
                found_in_profile = [
                    s
                    for s in symbols
                    if s in profile_text_tokens
                    or s.lower() in {p.lower() for p in profile_text_tokens}
                ]
                if found_in_profile:
                    alignments.append(
                        CitationEvidenceAlignment(
                            citation=citation,
                            status=ClaimEvidenceStatus.SUPPORTED,
                            claim_text=claim_text,
                            referenced_symbols=symbols,
                            cited_file=citation.file_path,
                            cited_start_line=None,
                            cited_end_line=None,
                            reason=(
                                f"Metadata symbol(s) {found_in_profile} confirmed in "
                                f"repository profile summary"
                            ),
                            evidence_found=True,
                            mismatched_symbols=(),
                            other_file_matches=(),
                        )
                    )
                else:
                    alignments.append(
                        CitationEvidenceAlignment(
                            citation=citation,
                            status=ClaimEvidenceStatus.INDETERMINATE,
                            claim_text=claim_text,
                            referenced_symbols=symbols,
                            cited_file=citation.file_path,
                            cited_start_line=None,
                            cited_end_line=None,
                            reason="Insufficient metadata evidence in profile summary",
                            evidence_found=False,
                            mismatched_symbols=(),
                            other_file_matches=(),
                        )
                    )
        else:
            alignments.append(
                CitationEvidenceAlignment(
                    citation=citation,
                    status=ClaimEvidenceStatus.INDETERMINATE,
                    claim_text=claim_text,
                    referenced_symbols=symbols,
                    cited_file=citation.file_path,
                    cited_start_line=citation.start_line,
                    cited_end_line=citation.end_line,
                    reason="No matching packed unit or profile summary available",
                    evidence_found=False,
                )
            )

    return tuple(alignments)


def verify_citations(
    answer: str,
    packed: PackedContextResult | None,
    *,
    repository_id: str | None = None,
    profile_summary: str | None = None,
    profile_repository_id: str | None = None,
) -> CitationVerificationResult:
    text = answer or ""
    allowed = build_allowed_citations(
        packed,
        repository_id=repository_id,
        profile_summary=profile_summary,
        profile_repository_id=profile_repository_id,
    )
    excluded_spans = _find_excluded_code_spans(text)
    excl_starts = [s for s, _ in excluded_spans]

    def _is_excluded(pos: int) -> bool:
        idx = bisect.bisect_right(excl_starts, pos) - 1
        if idx >= 0:
            return pos < excluded_spans[idx][1]
        return False

    citations: list[VerifiedCitation] = []
    valid_citations: list[str] = []
    invalid_citations: list[str] = []
    invalid_reasons: dict[str, str] = {}
    invalid_categories: dict[str, int] = {}

    n = len(text)
    idx = 0
    while idx < n:
        if _is_excluded(idx):
            idx += 1
            continue
        if text[idx] != "[":
            idx += 1
            continue

        if idx > 0:
            prev_ch = text[idx - 1]
            if prev_ch == "!" or prev_ch.isalnum() or prev_ch in "_/\\.":
                idx += 1
                continue

        depth = 1
        scan = idx + 1
        limit = min(n, idx + _MAX_CITATION_CANDIDATE_CHARS)
        aborted = False
        while scan < limit and depth > 0:
            if _is_excluded(scan):
                aborted = True
                break
            ch = text[scan]
            if ch in "\r\n`":
                aborted = True
                break
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            scan += 1

        if aborted or depth != 0:
            idx += 1
            continue

        end_idx = scan
        if end_idx < n:
            next_ch = text[end_idx]
            if next_ch in ("(", "[", "/", "\\"):
                idx = end_idx
                continue
            if next_ch == ":":
                after_colon = text[end_idx + 1 :].lstrip(" ")
                if re.match(r"^(?:https?://|<)", after_colon, re.IGNORECASE):
                    idx = end_idx
                    continue

        inner = text[idx + 1 : end_idx - 1]
        evaluated = _evaluate_candidate(inner, allowed)
        if evaluated is None:
            idx += 1
            continue

        status, norm_path, start_line, end_line, reason = evaluated
        raw_handle = text[idx:end_idx]
        entry = VerifiedCitation(
            raw_handle=raw_handle,
            start_offset=idx,
            end_offset=end_idx,
            status=status,
            file_path=norm_path,
            start_line=start_line,
            end_line=end_line,
            reason=reason,
        )
        citations.append(entry)
        if status == CitationStatus.VALID:
            valid_citations.append(raw_handle)
        else:
            invalid_citations.append(raw_handle)
            invalid_reasons.setdefault(raw_handle, f"{status.value}: {reason}")
            invalid_categories[status.value] = invalid_categories.get(status.value, 0) + 1
        idx = end_idx

    total_count = len(citations)
    valid_count = len(valid_citations)
    invalid_count = len(invalid_citations)

    if total_count == 0:
        summary_status = CitationValiditySummaryStatus.NO_CITATIONS
    elif invalid_count == 0:
        summary_status = CitationValiditySummaryStatus.VALID
    elif valid_count > 0:
        summary_status = CitationValiditySummaryStatus.PARTIAL_INVALID
    else:
        summary_status = CitationValiditySummaryStatus.ALL_INVALID

    footer_blocks = _find_footer_citation_blocks(text)
    footer_citation_handles: list[str] = []
    inline_citation_handles: list[str] = []
    for c in citations:
        in_f = any(
            b_start <= c.start_offset and c.end_offset <= b_end for b_start, b_end in footer_blocks
        )
        if in_f:
            footer_citation_handles.append(c.raw_handle)
        else:
            inline_citation_handles.append(c.raw_handle)

    has_footer = bool(footer_citation_handles)
    is_footer_only = bool(footer_citation_handles) and not bool(inline_citation_handles)

    seen_handles: set[str] = set()
    dup_handles: list[str] = []
    for c in citations:
        if c.raw_handle in seen_handles:
            dup_handles.append(c.raw_handle)
        else:
            seen_handles.add(c.raw_handle)

    alignments = align_citations_with_evidence(
        text,
        citations,
        packed,
        repository_id=repository_id,
        profile_summary=profile_summary,
        profile_repository_id=profile_repository_id,
        footer_blocks=footer_blocks,
    )
    supported_handles = tuple(
        a.citation.raw_handle for a in alignments if a.status == ClaimEvidenceStatus.SUPPORTED
    )
    unsupported_handles = tuple(
        a.citation.raw_handle for a in alignments if a.status == ClaimEvidenceStatus.UNSUPPORTED
    )
    indeterminate_handles = tuple(
        a.citation.raw_handle for a in alignments if a.status == ClaimEvidenceStatus.INDETERMINATE
    )

    return CitationVerificationResult(
        original_answer=text,
        allowed_handles=tuple(entry.handle for entry in allowed.entries),
        citations=tuple(citations),
        valid_citations=tuple(valid_citations),
        invalid_citations=tuple(invalid_citations),
        invalid_reasons=invalid_reasons,
        invalid_categories=invalid_categories,
        total_citation_count=total_count,
        valid_citation_count=valid_count,
        invalid_citation_count=invalid_count,
        status=summary_status,
        alignments=alignments,
        supported_citations=supported_handles,
        unsupported_citations=unsupported_handles,
        indeterminate_citations=indeterminate_handles,
        duplicate_citations=tuple(dup_handles),
        duplicate_citation_count=len(dup_handles),
        has_footer_citations=has_footer,
        is_footer_only=is_footer_only,
        footer_citations=tuple(footer_citation_handles),
    )


def _pick_unused_marker(text: str) -> str:
    candidate = "__GIT_ANALYZER_REMOVED_CITATION__"
    while candidate in text:
        candidate = f"_{candidate}_"
    return candidate


_VERIFIED_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:[*_]{1,2}\s*)?verified\b",
    re.IGNORECASE,
)
_VERIFIED_BOLD_HEADING_RE = re.compile(
    r"^\s*(?:[*_]{2})\s*verified\b[^:\r\n]*?(?:[*_]{2})\s*:?\s*$",
    re.IGNORECASE,
)
_INLINE_VERIFIED_PREFIX_RE = re.compile(
    r"^(?:[*_]{1,2}\s*)?(?:\[\s*)?verified(?:\s*\])?(?:\s*[*_]{1,2})?\s*(?:[:\-–—]\s*|\s+)",
    re.IGNORECASE,
)


def _is_verified_heading_text(line_text: str, *, is_atx: bool) -> bool:
    if is_atx:
        return bool(_VERIFIED_HEADING_RE.match(line_text))
    return bool(_VERIFIED_BOLD_HEADING_RE.match(line_text))


def _relabel_verified_heading(line_text: str) -> str:
    return re.sub(r"\bverified\b", "Unverified", line_text, count=1, flags=re.IGNORECASE)


def _downgrade_claim_line(line_text: str) -> str:
    leading = line_text[: len(line_text) - len(line_text.lstrip(" \t"))]
    rest = line_text[len(leading) :]
    bullet_match = re.match(r"^((?:[-*+•]|\d+[.)])\s+)", rest)
    bullet_prefix = bullet_match.group(1) if bullet_match else ""
    body = rest[len(bullet_prefix) :]
    stripped_body = _INLINE_VERIFIED_PREFIX_RE.sub("", body).lstrip()
    if not stripped_body:
        stripped_body = body
    if stripped_body.lower().startswith(("unverified:", "not established")):
        return f"{leading}{bullet_prefix}{stripped_body}"
    return f"{leading}{bullet_prefix}Unverified: {stripped_body}"


def _normalize_claim_for_downgrade(raw_claim: str) -> tuple[str, bool]:
    """
    Strip citation handles, `Cite As:` wrappers, surrounding separators, and any
    inline `VERIFIED` prefix. Returns `(core_claim, had_inline_verified)`.
    """
    cleaned = re.sub(
        r"\s*\(\s*(?:\*\*|__|\*)?\s*cite\s+as\s*:?\s*(?:\*\*|__|\*)?\s*\[[^\]]+\]\s*\)",
        "",
        raw_claim,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*\bcite\s+as\s*:?\s*\[[^\]]+\]", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\[[^\]]+\]", "", cleaned)
    cleaned = re.sub(r"^[\s),;:\-–—]+", "", cleaned)
    cleaned = re.sub(r"[\s.;:!?]+$", "", cleaned)
    had_inline_verified = bool(_INLINE_VERIFIED_PREFIX_RE.match(cleaned))
    if had_inline_verified:
        cleaned = _INLINE_VERIFIED_PREFIX_RE.sub("", cleaned).lstrip()
    cleaned = re.sub(r"^[\s),;:\-–—]+", "", cleaned)
    return cleaned.strip(), had_inline_verified


_CONTINUATION_PHRASE_RE = re.compile(
    r"^(?:and|or|but|with|via|for|in|on|to|as|by|from|of)\b",
    re.IGNORECASE,
)


def _downgrade_claim_in_line(
    line_text: str,
    core_claim: str,
    *,
    had_inline_verified: bool = False,
) -> tuple[str, bool]:
    if not core_claim or len(core_claim) < 3:
        return line_text, False
    if not had_inline_verified and _CONTINUATION_PHRASE_RE.match(core_claim):
        return line_text, False
    inline_ver_body = _INLINE_VERIFIED_PREFIX_RE.pattern.lstrip("^")
    pattern = re.compile(
        rf"(?P<ver>(?:^|(?<=[\s.;:!?])){inline_ver_body})?(?P<core>{re.escape(core_claim)})",
        re.IGNORECASE,
    )
    match = pattern.search(line_text)
    if match is None:
        return line_text, False
    prefix_before = line_text[: match.start()].rstrip().lower()
    if prefix_before.endswith(("unverified:", "not established")):
        return line_text, False
    core_matched = match.group("core")
    updated = f"{line_text[: match.start()]}Unverified: {core_matched}{line_text[match.end() :]}"
    return updated, True


def _line_index_for_offset(line_starts: list[int], offset: int) -> int:
    idx = bisect.bisect_right(line_starts, offset) - 1
    return max(0, idx)


def apply_citation_verification(
    answer: str,
    verification: CitationVerificationResult,
) -> str:
    if verification.total_citation_count and (
        verification.valid_citation_count == 0
        or (
            not verification.supported_citations
            and not verification.indeterminate_citations
            and bool(verification.unsupported_citations)
            and bool(
                re.search(
                    r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*verified\b",
                    answer,
                )
            )
        )
    ):
        return "Unable to verify the cited references against the supplied repository context."

    unsupported_handles = set(verification.unsupported_citations)
    footer_blocks = _find_footer_citation_blocks(answer)

    # Detect redundant footer citations (footer citations duplicating inline citations)
    redundant_footer_spans: list[VerifiedCitation] = []
    if verification.has_footer_citations and not verification.is_footer_only and footer_blocks:
        inline_handles = {
            c.raw_handle
            for c in verification.citations
            if not any(
                b_start <= c.start_offset and c.end_offset <= b_end
                for b_start, b_end in footer_blocks
            )
        }
        for c in verification.citations:
            in_fb = any(
                b_start <= c.start_offset and c.end_offset <= b_end
                for b_start, b_end in footer_blocks
            )
            if in_fb and c.raw_handle in inline_handles:
                redundant_footer_spans.append(c)

    has_verified_marker = bool(re.search(r"(?im)\bverified\b", answer))
    if (
        verification.invalid_citation_count == 0
        and not unsupported_handles
        and not redundant_footer_spans
        and not has_verified_marker
    ):
        return answer

    # Map original answer line indices to citation and alignment evidence.
    line_starts: list[int] = [0]
    for idx_ch, ch in enumerate(answer):
        if ch == "\n":
            line_starts.append(idx_ch + 1)

    line_citations: dict[int, list[VerifiedCitation]] = defaultdict(list)
    for c in verification.citations:
        line_citations[_line_index_for_offset(line_starts, c.start_offset)].append(c)

    line_alignments: dict[int, list[CitationEvidenceAlignment]] = defaultdict(list)
    for a in verification.alignments:
        line_alignments[_line_index_for_offset(line_starts, a.citation.start_offset)].append(a)

    unsupported_offsets = {
        (a.citation.start_offset, a.citation.end_offset)
        for a in verification.alignments
        if a.status == ClaimEvidenceStatus.UNSUPPORTED
    }
    detached_offsets = {
        (a.citation.start_offset, a.citation.end_offset)
        for a in verification.alignments
        if a.status == ClaimEvidenceStatus.INDETERMINATE
        and "detached footer list" in a.reason
    }
    redundant_offsets = {(c.start_offset, c.end_offset) for c in redundant_footer_spans}

    invalid_spans = sorted(
        (
            c
            for c in verification.citations
            if c.status != CitationStatus.VALID
            or (c.start_offset, c.end_offset) in unsupported_offsets
            or (c.start_offset, c.end_offset) in detached_offsets
            or (c.start_offset, c.end_offset) in redundant_offsets
            or (not unsupported_offsets and c.raw_handle in unsupported_handles)
        ),
        key=lambda c: c.start_offset,
    )

    marker = _pick_unused_marker(answer)
    if invalid_spans:
        pieces: list[str] = []
        cursor = 0
        for item in invalid_spans:
            if item.start_offset < cursor:
                continue
            pieces.append(answer[cursor : item.start_offset])
            pieces.append(marker)
            cursor = item.end_offset
        pieces.append(answer[cursor:])
        marked_text = "".join(pieces)
    else:
        marked_text = answer

    esc = re.escape(marker)
    empty_cite_bracket_re = re.compile(
        rf"\[\s*cite\s+as\s*:\s*{esc}(?:\s*,\s*{esc})*\s*\]",
        re.IGNORECASE,
    )
    empty_backtick_wrapper_re = re.compile(
        rf"`\s*(?:cite\s+as\s*:\s*)?{esc}(?:\s*,\s*{esc})*\s*`",
        re.IGNORECASE,
    )
    separate_backtick_cite_re = re.compile(
        rf"`\s*cite\s+as\s*:?\s*`[ \t]*{esc}",
        re.IGNORECASE,
    )
    paren_cite_as_re = re.compile(
        rf"\(\s*(?:\*\*|__|\*)?\s*cite\s+as\s*:?\s*(?:\*\*|__|\*)?\s*{esc}(?:\s*,\s*{esc})*\s*\)",
        re.IGNORECASE,
    )
    inline_cite_as_tail_re = re.compile(
        rf"(?:(?:\*\*|__)\s*cite\s+as\s*:?\s*(?:\*\*|__)"
        rf"|(?:\*|_)\s*cite\s+as\s*:?\s*(?:\*|_)"
        rf"|\bcite\s+as\s*:)[ \t]*{esc}(?=[ \t]*(?:[.;:!?\)]|$))",
        re.IGNORECASE,
    )
    empty_parens_re = re.compile(rf"\(\s*(?:{esc}(?:\s*,\s*{esc})*\s*)\)")
    trailing_sep_re = re.compile(rf"\s*,\s*{esc}(?=\s*(?:[.;:!?)}}\]]|`|$))")
    leading_sep_re = re.compile(rf"{esc}\s*,\s*")

    records: list[dict[str, object]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    dropped_any_line = False

    for line_idx, line in enumerate(marked_text.splitlines(keepends=False)):
        stripped_fence = line.lstrip(" ")
        leading_spaces = len(line) - len(stripped_fence)
        line_in_fence = in_fence

        if not in_fence:
            if leading_spaces <= 3 and (
                stripped_fence.startswith("```") or stripped_fence.startswith("~~~")
            ):
                marker_ch = stripped_fence[0]
                count = 0
                while count < len(stripped_fence) and stripped_fence[count] == marker_ch:
                    count += 1
                rest = stripped_fence[count:]
                if not (marker_ch == "`" and "`" in rest):
                    in_fence = True
                    fence_char = marker_ch
                    fence_len = count
                    line_in_fence = True
        else:
            line_in_fence = True
            if leading_spaces <= 3 and stripped_fence.startswith(fence_char * fence_len):
                count = 0
                while count < len(stripped_fence) and stripped_fence[count] == fence_char:
                    count += 1
                if count >= fence_len and not stripped_fence[count:].strip():
                    in_fence = False

        if line_in_fence or marker not in line:
            stripped_line = line.strip()
            if not line_in_fence and not stripped_line:
                records.append({"kind": "blank", "level": 0, "text": line, "line_idx": line_idx, "in_fence": False})
            elif not line_in_fence:
                atx = _ATX_HEADING_RE.match(stripped_line)
                if atx and atx.group(2):
                    records.append(
                        {
                            "kind": "heading",
                            "level": len(atx.group(1)),
                            "text": line,
                            "line_idx": line_idx,
                            "in_fence": False,
                            "is_verified_heading": _is_verified_heading_text(stripped_line, is_atx=True),
                        }
                    )
                elif _is_verified_heading_text(stripped_line, is_atx=False):
                    records.append(
                        {
                            "kind": "heading",
                            "level": 6,
                            "text": line,
                            "line_idx": line_idx,
                            "in_fence": False,
                            "is_verified_heading": True,
                        }
                    )
                elif _FOOTER_CITE_LABEL_RE.match(line):
                    records.append({"kind": "heading", "level": 7, "text": line, "line_idx": line_idx, "in_fence": False})
                else:
                    records.append({"kind": "content", "level": 0, "text": line, "line_idx": line_idx, "in_fence": False})
            else:
                records.append({"kind": "content", "level": 0, "text": line, "line_idx": line_idx, "in_fence": True})
            continue

        leading = line[: len(line) - len(line.lstrip(" \t"))]
        body = empty_cite_bracket_re.sub(marker, line[len(leading) :])
        body = empty_backtick_wrapper_re.sub(marker, body)
        body = separate_backtick_cite_re.sub(marker, body)
        body = paren_cite_as_re.sub(marker, body)
        body = inline_cite_as_tail_re.sub(marker, body)
        body = empty_parens_re.sub(marker, body)
        body = trailing_sep_re.sub("", body)
        body = leading_sep_re.sub("", body)
        body = body.replace(marker, "")
        body = re.sub(r"[ \t]{2,}", " ", body)
        body = re.sub(r"[ \t]+([.,;:!?])", r"\1", body)
        body = re.sub(r"\(\s+([.,;:!?])", r"(\1", body)
        body = re.sub(r"[ \t]+\)", ")", body)
        body = re.sub(r"\(\s*\)", "", body)
        body = re.sub(r"[ \t]{2,}", " ", body)
        body = re.sub(r"[ \t]+([.,;:!?])", r"\1", body)
        updated = f"{leading}{body.strip()}".rstrip()

        stripped_updated = updated.strip()
        is_empty_bullet = stripped_updated in {"-", "*", "+", "•"} or bool(
            re.fullmatch(r"\d+[.)]", stripped_updated)
        )
        atx_updated = _ATX_HEADING_RE.match(stripped_updated)
        is_empty_atx = bool(atx_updated and not atx_updated.group(2))
        is_empty_cite_label = bool(_FOOTER_CITE_LABEL_RE.match(updated))

        if not stripped_updated or is_empty_bullet or is_empty_atx or is_empty_cite_label:
            dropped_any_line = True
            records.append({"kind": "dropped", "level": 0, "text": "", "line_idx": line_idx, "in_fence": False})
            continue

        if atx_updated and atx_updated.group(2):
            records.append(
                {
                    "kind": "heading",
                    "level": len(atx_updated.group(1)),
                    "text": updated,
                    "line_idx": line_idx,
                    "in_fence": False,
                    "is_verified_heading": _is_verified_heading_text(stripped_updated, is_atx=True),
                }
            )
        elif _is_verified_heading_text(stripped_updated, is_atx=False):
            records.append(
                {
                    "kind": "heading",
                    "level": 6,
                    "text": updated,
                    "line_idx": line_idx,
                    "in_fence": False,
                    "is_verified_heading": True,
                }
            )
        else:
            records.append({"kind": "content", "level": 0, "text": updated, "line_idx": line_idx, "in_fence": False})

    # Prune headings (and standalone `Cite As:` labels) that became genuinely empty
    # solely due to invalid citation removal.
    changed = True
    while changed:
        changed = False
        for i, rec in enumerate(records):
            if rec["kind"] != "heading":
                continue
            lvl = int(rec["level"])  # type: ignore[arg-type]
            saw_dropped = False
            has_content = False
            for j in range(i + 1, len(records)):
                nxt = records[j]
                nxt_kind = nxt["kind"]
                if nxt_kind == "blank":
                    continue
                if nxt_kind == "dropped":
                    saw_dropped = True
                    continue
                if nxt_kind == "heading":
                    nxt_lvl = int(nxt["level"])  # type: ignore[arg-type]
                    if nxt_lvl <= lvl:
                        break
                    has_content = True
                    break
                has_content = True
                break
            if saw_dropped and not has_content:
                rec["kind"] = "dropped"
                rec["text"] = ""
                dropped_any_line = True
                changed = True

    # Downgrade unsupported, invalid-cited, indeterminate-under-VERIFIED, and
    # uncited-under-VERIFIED claims so they never retain a VERIFIED label.
    verified_heading_idx: int | None = None
    verified_heading_level = 0
    verified_heading_has_supported = False
    downgraded_line_indices: set[int] = set()
    downgraded_any_claim = False
    relabeled_any_heading = False

    for i, rec in enumerate(records):
        kind = rec["kind"]
        if kind == "dropped" or kind == "blank":
            continue
        if kind == "heading":
            lvl = int(rec["level"])  # type: ignore[arg-type]
            if verified_heading_idx is not None and lvl <= verified_heading_level:
                if not verified_heading_has_supported:
                    records[verified_heading_idx]["text"] = _relabel_verified_heading(
                        str(records[verified_heading_idx]["text"])
                    )
                    relabeled_any_heading = True
                verified_heading_idx = None
            if rec.get("is_verified_heading"):
                verified_heading_idx = i
                verified_heading_level = lvl
                verified_heading_has_supported = False
            continue

        if rec.get("in_fence"):
            continue

        lidx = int(rec["line_idx"])  # type: ignore[arg-type]
        l_cits = line_citations.get(lidx, ())
        l_aligns = line_alignments.get(lidx, ())
        has_supported = any(a.status == ClaimEvidenceStatus.SUPPORTED for a in l_aligns)
        has_unsupported = any(a.status == ClaimEvidenceStatus.UNSUPPORTED for a in l_aligns)
        has_invalid = any(c.status != CitationStatus.VALID for c in l_cits)

        line_text = str(rec["text"])
        stripped_body = line_text.lstrip(" \t")
        stripped_body = re.sub(r"^(?:[-*+•]|\d+[.)])\s+", "", stripped_body)
        has_inline_verified = bool(_INLINE_VERIFIED_PREFIX_RE.match(stripped_body))
        in_verified_section = verified_heading_idx is not None

        if ((has_unsupported or has_invalid) and not has_supported) or (
            (in_verified_section or has_inline_verified) and not has_supported
        ):
            rec["text"] = _downgrade_claim_line(line_text)
            downgraded_line_indices.add(lidx)
            continue

        if in_verified_section and has_supported:
            verified_heading_has_supported = True

        # Mixed physical line: at least one SUPPORTED claim coexists with an
        # UNSUPPORTED alignment, an INVALID citation, or a VERIFIED-labelled
        # INDETERMINATE alignment. Downgrade only the isolated non-supported claims.
        if has_supported:
            claim_candidates: list[str] = []
            for a in l_aligns:
                if a.status == ClaimEvidenceStatus.UNSUPPORTED:
                    claim_candidates.append(a.claim_text)
                elif a.status == ClaimEvidenceStatus.INDETERMINATE:
                    _, claim_had_ver = _normalize_claim_for_downgrade(a.claim_text)
                    if in_verified_section or has_inline_verified or claim_had_ver:
                        claim_candidates.append(a.claim_text)
            for c in l_cits:
                if c.status != CitationStatus.VALID:
                    claim_candidates.append(_extract_claim_text(answer, c.start_offset, c.end_offset))

            cur_line = line_text
            for raw_claim in claim_candidates:
                core_claim, claim_had_ver = _normalize_claim_for_downgrade(raw_claim)
                updated_line, changed_claim = _downgrade_claim_in_line(
                    cur_line,
                    core_claim,
                    had_inline_verified=claim_had_ver,
                )
                if changed_claim:
                    cur_line = updated_line
                    downgraded_any_claim = True
            rec["text"] = cur_line

    if verified_heading_idx is not None and not verified_heading_has_supported:
        records[verified_heading_idx]["text"] = _relabel_verified_heading(
            str(records[verified_heading_idx]["text"])
        )
        relabeled_any_heading = True

    if (
        not invalid_spans
        and not downgraded_line_indices
        and not downgraded_any_claim
        and not relabeled_any_heading
        and not dropped_any_line
    ):
        return answer

    cleaned_lines = [str(rec["text"]) for rec in records if rec["kind"] != "dropped"]
    joined = "\n".join(cleaned_lines)
    if dropped_any_line:
        joined = re.sub(r"\n{3,}", "\n\n", joined)
    joined = joined.strip()

    if not joined:
        return "Unable to verify the cited references against the supplied repository context."

    # Safety-net fallback for multi-line unsupported claims not handled per-line.
    unsupported_claims = [
        (a.claim_text.strip(), _line_index_for_offset(line_starts, a.citation.start_offset))
        for a in verification.alignments
        if a.status == ClaimEvidenceStatus.UNSUPPORTED and a.claim_text.strip()
    ]
    for claim, lidx in unsupported_claims:
        if lidx in downgraded_line_indices:
            continue
        core_claim, _ = _normalize_claim_for_downgrade(claim)
        updated_joined, changed_joined = _downgrade_claim_in_line(joined, core_claim)
        if changed_joined:
            joined = updated_joined

    if verification.status == CitationValiditySummaryStatus.ALL_INVALID or (
        verification.total_citation_count > 0
        and all(c.status != CitationStatus.VALID for c in verification.citations)
    ):
        caveat = (
            "Note: Unverified citation reference(s) were removed because they "
            "did not match the supplied repository context."
        )
        if "unverified citation" not in joined.lower() and "unsupported" not in joined.lower():
            joined = f"{joined}\n\n{caveat}"
    elif (
        verification.status == CitationValiditySummaryStatus.PARTIAL_INVALID or unsupported_handles
    ):
        caveat = (
            "Note: Some unverified citation reference(s) were removed because "
            "they did not match the supplied repository context."
        )
        if "unverified citation" not in joined.lower() and "unsupported" not in joined.lower():
            joined = f"{joined}\n\n{caveat}"

    return joined


def resolve_aligned_sources(
    verification: CitationVerificationResult | None,
    packed: PackedContextResult | None,
    *,
    is_aborted: bool = False,
) -> list[dict[str, str]]:
    if is_aborted:
        return []

    if verification is None:
        return []

    if packed is None or packed.context_used == 0:
        return []

    if verification.status == CitationValiditySummaryStatus.ALL_INVALID:
        return []

    unsupported_offsets = {
        (a.citation.start_offset, a.citation.end_offset)
        for a in verification.alignments
        if a.status == ClaimEvidenceStatus.UNSUPPORTED
    }
    detached_offsets = {
        (a.citation.start_offset, a.citation.end_offset)
        for a in verification.alignments
        if a.status == ClaimEvidenceStatus.INDETERMINATE
        and "detached footer list" in a.reason
    }
    supported_offsets = {
        (a.citation.start_offset, a.citation.end_offset)
        for a in verification.alignments
        if a.status == ClaimEvidenceStatus.SUPPORTED
    }
    packed_unit_paths = {
        normalize_repo_path(u.file_path).lower()
        for u in (packed.units if packed and packed.units else ())
        if u.file_path
    }
    indeterminate_inline_offsets = {
        (a.citation.start_offset, a.citation.end_offset)
        for a in verification.alignments
        if a.status == ClaimEvidenceStatus.INDETERMINATE
        and (a.citation.start_offset, a.citation.end_offset) not in detached_offsets
        and normalize_repo_path(a.cited_file).lower() in packed_unit_paths
    }
    eligible_offsets = supported_offsets | indeterminate_inline_offsets
    unsupported_handles = set(verification.unsupported_citations)

    def _is_unsupported(c: VerifiedCitation) -> bool:
        if (c.start_offset, c.end_offset) in unsupported_offsets:
            return True
        if not unsupported_offsets and c.raw_handle in unsupported_handles:
            return True
        return False

    # Collect valid citations that are not unsupported or detached footers,
    # preserving both supported and inline indeterminate valid references.
    surviving_citations = [
        c
        for c in verification.citations
        if c.status == CitationStatus.VALID
        and (
            (c.start_offset, c.end_offset) in eligible_offsets
            or not verification.alignments
        )
        and (c.start_offset, c.end_offset) not in detached_offsets
        and not _is_unsupported(c)
        and c.file_path
    ]

    # If the answer had citations, but none survived inline (e.g. detached footer only
    # when all citations are valid and none are unsupported):
    if verification.total_citation_count > 0 and not surviving_citations:
        if (
            verification.valid_citation_count > 0
            and verification.invalid_citation_count == 0
            and not unsupported_offsets
            and not unsupported_handles
        ):
            surviving_citations = [
                c
                for c in verification.citations
                if c.status == CitationStatus.VALID and c.file_path
            ]
        else:
            return []

    # If the answer had NO valid, evidence-accepted citations (e.g. NO_CITATIONS):
    if not surviving_citations:
        return list(packed.sources) if packed and packed.sources else []

    # Build a lookup map of packed file_path -> language
    packed_lang_map: dict[str, str] = {}
    if packed and packed.sources:
        for s in packed.sources:
            fp = s.get("file_path", "")
            lang = s.get("language", "")
            if fp and lang:
                packed_lang_map[fp] = lang

    sources: list[dict[str, str]] = []
    seen_paths: set[str] = set()

    for c in surviving_citations:
        norm_path = normalize_repo_path(c.file_path)
        if not norm_path:
            continue
        path_key = norm_path.lower()
        if path_key in seen_paths:
            continue
        seen_paths.add(path_key)

        lang = packed_lang_map.get(norm_path)
        if not lang:
            if packed and packed.units:
                for u in packed.units:
                    if normalize_repo_path(u.file_path).lower() == path_key and u.language:
                        lang = u.language
                        break
        if not lang:
            try:
                lang = detect_language(Path(norm_path))
            except Exception:
                lang = ""

        sources.append({"file_path": norm_path, "language": lang or ""})

    return sources


def resolve_source_details(
    verification: CitationVerificationResult | None,
    packed: PackedContextResult | None,
    *,
    is_aborted: bool = False,
) -> list[dict[str, Any]]:
    """Return enriched source metadata (line_range, cited, verification_status) for UI."""
    base_sources = resolve_aligned_sources(verification, packed, is_aborted=is_aborted)
    if not base_sources:
        return []
    if verification is None or verification.status == CitationValiditySummaryStatus.NO_CITATIONS:
        return [
            {**s, "cited": False, "verification_status": "retrieved_only"}
            for s in base_sources
        ]
    ranges_by_path: dict[str, list[str]] = defaultdict(list)
    for c in verification.citations:
        if c.status != CitationStatus.VALID or not c.file_path:
            continue
        norm_p = normalize_repo_path(c.file_path)
        if not norm_p:
            continue
        if c.start_line is not None and c.end_line is not None:
            rng = f"L{c.start_line}-L{c.end_line}" if c.start_line != c.end_line else f"L{c.start_line}"
            if rng not in ranges_by_path[norm_p.lower()]:
                ranges_by_path[norm_p.lower()].append(rng)
        elif c.start_line is not None:
            rng = f"L{c.start_line}"
            if rng not in ranges_by_path[norm_p.lower()]:
                ranges_by_path[norm_p.lower()].append(rng)
    details: list[dict[str, Any]] = []
    for s in base_sources:
        fp = str(s.get("file_path") or "")
        rng_str = ", ".join(ranges_by_path.get(normalize_repo_path(fp).lower(), [])) or None
        entry: dict[str, Any] = {
            **s,
            "cited": True,
            "verification_status": "verified_cited",
        }
        if rng_str:
            entry["line_range"] = rng_str
        details.append(entry)
    return details


def compute_citation_status(
    verification: CitationVerificationResult | None,
) -> tuple[str, dict[str, int] | None]:
    """Return normalized citation status and counts for API and UI exposure."""
    if verification is None:
        return ("NOT_CHECKED", None)
    summary = {
        "total": verification.total_citation_count,
        "valid": verification.valid_citation_count,
        "invalid": verification.invalid_citation_count,
    }
    if verification.status == CitationValiditySummaryStatus.NO_CITATIONS:
        return ("NO_CITATIONS", summary)
    if verification.status == CitationValiditySummaryStatus.ALL_INVALID:
        return ("ALL_INVALID", summary)
    if (
        verification.status == CitationValiditySummaryStatus.PARTIAL_INVALID
        or verification.invalid_citation_count > 0
        or len(verification.unsupported_citations) > 0
    ):
        return ("PARTIALLY_VALID", summary)
    return ("ALL_VALID", summary)


def repair_zero_citations(
    answer: str,
    packed: PackedContextResult | None,
) -> str:
    """
    Bounded, evidence-based citation repair when an LLM response omits [file:line]
    handles. Attaches a verified handle only when the exact repository file path is
    explicitly named in the text and maps unambiguously to a packed unit.
    """
    if not answer or not packed or not packed.units:
        return answer

    units_by_path: dict[str, list[PackedContextUnit]] = defaultdict(list)
    for u in packed.units:
        norm = normalize_repo_path(u.file_path)
        if norm:
            units_by_path[norm].append(u)

    lines = answer.splitlines()
    repaired_any = False
    used_handles: set[str] = set()

    for idx, line in enumerate(lines):
        if "[" in line and ":L" in line:
            continue
        for norm_path, units in units_by_path.items():
            if norm_path not in line:
                continue
            chosen: PackedContextUnit | None = None
            if len(units) == 1:
                chosen = units[0]
            else:
                # Pick uniquely matching unit by symbol_name mentioned on the same line
                matches = [
                    u
                    for u in units
                    if u.symbol_name and len(u.symbol_name) >= 3 and u.symbol_name in line
                ]
                if len(matches) == 1:
                    chosen = matches[0]
            if chosen is None:
                continue
            handle = build_citation_handle(chosen)
            if not handle or handle in used_handles or handle in line:
                continue
            # Attach handle after backticked or bare file path on first unambiguous line
            bt_target = f"`{norm_path}`"
            if bt_target in line:
                lines[idx] = line.replace(bt_target, f"{bt_target} {handle}", 1)
            else:
                lines[idx] = line.replace(norm_path, f"{norm_path} {handle}", 1)
            used_handles.add(handle)
            repaired_any = True
            break

    return "\n".join(lines) if repaired_any else answer


_PLACEHOLDER_LINE_RE = re.compile(
    r"^(?:(?:[-*+•]|\d+[.)])\s*)?(?:none|none\.|none detected|none detected\.|n/a|n/a\.|"
    r"not applicable|not applicable\.|not established|not established\.|no information)\s*$",
    re.IGNORECASE,
)
_EMPTY_ATX_HEADING_RE = re.compile(r"^#{1,6}\s*$")


def clean_empty_and_duplicate_markdown_headings(text: str) -> str:
    """
    Deterministically cleans empty headings, duplicate sibling headings, and standalone
    empty heading markers from markdown text, while strictly preserving content
    inside fenced code blocks.

    - Headings and content inside fenced code blocks are untouched.
    - An ATX heading (# to ######) is considered empty if it contains no
      substantive content and no non-empty descendant sub-headings before the
      next same-or-higher level heading (or EOF).
    - An ATX heading is considered a duplicate if a sibling heading with the same level
      and normalized title already appeared under the same parent heading section.
      Duplicate sibling heading lines are removed (retaining subsequent unique content).
      Identical heading titles under different parent sections are preserved.
    - Code fences (both ``` and ~~~) and unclosed fences are preserved strictly
      verbatim, retaining exact line endings (CRLF vs LF), trailing blank lines,
      and exact whitespace. Normalization and trimming apply only outside fences.
    - Idempotent: f(f(text)) == f(text).
    """
    if not text:
        return text

    # Detect primary newline style in the document (\r\n vs \n)
    newline = "\r\n" if "\r\n" in text else "\n"

    raw_lines = text.splitlines(keepends=True)
    in_fence = False
    fence_char = ""
    fence_len = 0

    parsed: list[dict[str, Any]] = []
    for line in raw_lines:
        line_content = line.rstrip("\r\n")
        stripped_left = line_content.lstrip(" ")
        leading_spaces = len(line_content) - len(stripped_left)

        line_in_fence = in_fence
        if not in_fence:
            if leading_spaces <= 3 and (
                stripped_left.startswith("```") or stripped_left.startswith("~~~")
            ):
                marker = stripped_left[0]
                cnt = 0
                while cnt < len(stripped_left) and stripped_left[cnt] == marker:
                    cnt += 1
                rest = stripped_left[cnt:]
                if not (marker == "`" and "`" in rest):
                    in_fence = True
                    fence_char = marker
                    fence_len = cnt
                    line_in_fence = True
        else:
            line_in_fence = True
            if leading_spaces <= 3 and stripped_left.startswith(fence_char * fence_len):
                cnt = 0
                while cnt < len(stripped_left) and stripped_left[cnt] == fence_char:
                    cnt += 1
                if cnt >= fence_len and not stripped_left[cnt:].strip():
                    in_fence = False

        is_heading = False
        level = 0
        heading_title = ""
        norm_title = ""
        is_empty_heading = False
        is_placeholder = False

        if not line_in_fence:
            stripped = line_content.strip()
            if _EMPTY_ATX_HEADING_RE.match(stripped):
                is_empty_heading = True
            else:
                m = _ATX_HEADING_RE.match(stripped)
                if m and m.group(2):
                    is_heading = True
                    level = len(m.group(1))
                    heading_title = m.group(2).strip()
                    norm_title = re.sub(r"\s+", " ", heading_title.lower())
                elif m and not m.group(2):
                    is_empty_heading = True
                elif _PLACEHOLDER_LINE_RE.match(stripped):
                    is_placeholder = True

        parsed.append(
            {
                "raw": line,
                "content": line_content,
                "in_fence": line_in_fence,
                "is_heading": is_heading,
                "is_empty_heading": is_empty_heading,
                "is_placeholder": is_placeholder,
                "level": level,
                "heading_title": heading_title,
                "norm_title": norm_title,
                "dropped": is_empty_heading,
            }
        )

    # Pass 1: Prune empty headings from leaves up
    changed = True
    while changed:
        changed = False
        for i, item in enumerate(parsed):
            if item["dropped"] or not item["is_heading"]:
                continue
            lvl = int(item["level"])
            has_substantive_content = False
            for j in range(i + 1, len(parsed)):
                nxt = parsed[j]
                if nxt["dropped"]:
                    continue
                nxt_stripped = nxt["content"].strip()
                if not nxt_stripped:
                    continue
                if nxt["is_placeholder"]:
                    continue
                if nxt["is_heading"]:
                    if int(nxt["level"]) <= lvl:
                        # Reached a sibling or parent heading without substantive content
                        break
                    else:
                        # Child sub-heading that is not dropped
                        has_substantive_content = True
                        break
                has_substantive_content = True
                break

            if not has_substantive_content:
                item["dropped"] = True
                changed = True
                # Also drop trailing placeholder lines under this empty heading
                for j in range(i + 1, len(parsed)):
                    nxt = parsed[j]
                    if nxt["dropped"]:
                        continue
                    if not nxt["content"].strip():
                        continue
                    if nxt["is_placeholder"]:
                        nxt["dropped"] = True
                    else:
                        break

    # Pass 2: Deduplicate headings ONLY among siblings under the same parent
    parent_to_seen_siblings: dict[int | None, set[tuple[int, str]]] = defaultdict(set)
    ancestor_stack: list[tuple[int, int]] = []
    for i, item in enumerate(parsed):
        if item["dropped"] or not item["is_heading"]:
            continue
        lvl = int(item["level"])
        while ancestor_stack and ancestor_stack[-1][0] >= lvl:
            ancestor_stack.pop()
        parent_id = ancestor_stack[-1][1] if ancestor_stack else None
        key = (lvl, str(item["norm_title"]))
        if key in parent_to_seen_siblings[parent_id]:
            item["dropped"] = True
        else:
            parent_to_seen_siblings[parent_id].add(key)
            ancestor_stack.append((lvl, i))

    # Segment reconstruction:
    # Fenced code blocks (both ``` and ~~~, closed or unclosed) are preserved
    # strictly verbatim, retaining exact line endings, whitespace, and blank lines.
    # Normalization (collapsing 3+ consecutive newlines) is applied strictly to
    # segments outside fenced blocks.
    segments: list[str] = []
    current_lines: list[str] = []
    current_in_fence: bool = False

    for item in parsed:
        if item["dropped"]:
            continue
        line_fence = bool(item["in_fence"])
        if line_fence != current_in_fence:
            if current_lines:
                if current_in_fence:
                    segments.append("".join(current_lines))
                else:
                    seg = "".join(current_lines)
                    seg = re.sub(r"(\r?\n){3,}", rf"{newline}{newline}", seg)
                    if segments and (segments[-1].endswith("\n") or segments[-1].endswith("\r")):
                        seg = re.sub(r"^(\r?\n){2,}", newline, seg)
                    segments.append(seg)
                current_lines = []
            current_in_fence = line_fence
        current_lines.append(str(item["raw"]))

    if current_lines:
        if current_in_fence:
            segments.append("".join(current_lines))
        else:
            seg = "".join(current_lines)
            seg = re.sub(r"(\r?\n){3,}", rf"{newline}{newline}", seg)
            if segments and (segments[-1].endswith("\n") or segments[-1].endswith("\r")):
                seg = re.sub(r"^(\r?\n){2,}", newline, seg)
            segments.append(seg)

    # Trim leading/trailing blank lines outside fences while keeping inside intact
    first_kept = next((item for item in parsed if not item["dropped"]), None)
    if first_kept and not first_kept["in_fence"] and segments:
        segments[0] = segments[0].lstrip("\r\n")
    last_kept = [item for item in parsed if not item["dropped"]]
    if last_kept and not last_kept[-1]["in_fence"] and segments:
        segments[-1] = segments[-1].rstrip("\r\n")

    return "".join(segments)


_clean_empty_and_duplicate_headings = clean_empty_and_duplicate_markdown_headings
