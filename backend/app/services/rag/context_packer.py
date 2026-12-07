from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.services.rag.file_detector import normalize_repo_path

_UNKNOWN_FILE_LABEL = "Unknown File"


@dataclass(frozen=True)
class PackedContextUnit:
    file_path: str
    language: str
    repository_id: str
    start_line: int | None
    end_line: int | None
    symbol_name: str
    chunk_type: str
    content: str
    rank: int
    chunk_index: int
    merged_chunk_count: int = 1
    source_chunk_ids: tuple[str, ...] = ()
    truncated: bool = False
    omitted_start_line: int | None = None
    omitted_end_line: int | None = None


@dataclass(frozen=True)
class FileOmissionSummary:
    file_path: str
    repository_id: str = ""
    total_candidate_chunks: int = 0
    retained_chunks: int = 0
    omitted_chunks: int = 0
    shown_line_ranges: tuple[tuple[int, int], ...] = ()
    omitted_line_ranges: tuple[tuple[int, int], ...] = ()
    unranged_omitted_count: int = 0
    all_chunks_omitted: bool = False
    has_inline_truncation: bool = False
    is_priority: bool = False


@dataclass(frozen=True)
class PackingExclusionRecord:
    file_path: str
    chunk_id: str
    rank: int
    char_count: int
    # Reason: "budget" | "unit_size_limit" | "duplicate" | "merged" | "invalid_metadata" | "empty"
    reason: str


@dataclass(frozen=True)
class PackedContextResult:
    units: tuple[PackedContextUnit, ...]
    formatted_context: str
    context_used: int
    sources: list[dict[str, str]]
    budget_chars: int
    used_chars: int
    raw_chunk_count: int
    dropped_empty_count: int
    deduplicated_count: int
    merged_count: int
    dropped_budget_count: int
    truncated_unit_count: int
    omitted_files: tuple[FileOmissionSummary, ...] = ()
    omitted_file_ranges: dict[tuple[str, str], tuple[tuple[int, int], ...]] = field(
        default_factory=dict
    )
    exclusion_records: tuple[PackingExclusionRecord, ...] = ()


def _coerce_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            parsed = int(stripped)
            return parsed if parsed >= 1 else None
    return None


def _coerce_non_negative_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value if value >= 0 else default
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return default


def compute_context_char_budget(
    *,
    num_ctx: int,
    non_context_chars: int,
    max_context_chars: int,
    response_token_reserve: int,
    chars_per_token: float,
) -> int:
    """
    Compute a conservative character budget for serialized RAG context.

    Token approximation and limitations:
    - Uses `chars_per_token` (default 2.5 chars/token) as a conservative code
      density estimate rather than assuming 1 char == 1 token or prose ~4 chars/token.
    - Actual Llama 3 BPE token counts vary with punctuation, indentation, and paths;
      therefore we also reserve `response_token_reserve` tokens and cap the result
      with `max_context_chars`.
    """
    safe_num_ctx = max(1, int(num_ctx))
    safe_max_chars = max(0, int(max_context_chars))
    safe_density = max(1.0, float(chars_per_token))
    safe_non_context_chars = max(0, int(non_context_chars))

    overhead_tokens = math.ceil(safe_non_context_chars / safe_density)
    effective_reserve = min(int(response_token_reserve), max(128, safe_num_ctx // 2))
    available_context_tokens = max(0, safe_num_ctx - overhead_tokens - effective_reserve)
    dynamic_char_limit = int(available_context_tokens * safe_density)
    return min(safe_max_chars, max(0, dynamic_char_limit))


def _resolve_repo_key(meta: dict[str, Any], default_repository: str) -> str:
    for key in ("repository_id", "repository"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default_repository.strip()


def _resolve_file_path(
    meta: dict[str, Any],
    path_normalizer: Callable[[str], str] | None,
) -> str:
    raw = meta.get("file_path")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    cleaned = raw.strip()
    if path_normalizer is not None:
        cleaned = path_normalizer(cleaned)
    return normalize_repo_path(cleaned)


def _stitch_chunk_contents(
    prev: PackedContextUnit,
    curr: PackedContextUnit,
) -> tuple[str, int, int] | None:
    """
    Merge two line-sorted compatible chunks from the same repository and file,
    eliminating overlapping duplicate text without discarding unique lines.
    Returns `(merged_content, merged_start_line, merged_end_line)` or `None`
    if merging cannot be performed safely without risking content loss.
    """
    if prev.start_line is None or prev.end_line is None:
        return None
    if curr.start_line is None or curr.end_line is None:
        return None
    if curr.start_line > prev.end_line + 1:
        return None

    # Strictly adjacent: zero overlap
    if curr.start_line == prev.end_line + 1:
        return f"{prev.content}\n{curr.content}", prev.start_line, curr.end_line

    prev_lines = prev.content.splitlines()
    curr_lines = curr.content.splitlines()

    # Contained sub-span inside `prev`
    if curr.start_line >= prev.start_line and curr.end_line <= prev.end_line:
        expected_prev_lines = prev.end_line - prev.start_line + 1
        expected_curr_lines = curr.end_line - curr.start_line + 1
        offset = curr.start_line - prev.start_line
        if (
            len(prev_lines) == expected_prev_lines
            and len(curr_lines) == expected_curr_lines
            and prev_lines[offset : offset + len(curr_lines)] == curr_lines
        ):
            return prev.content, prev.start_line, prev.end_line
        if curr.content.strip() and curr.content.strip() in prev.content:
            return prev.content, prev.start_line, prev.end_line
        # Single-line split edge case (e.g. long line split by chars with same start/end)
        if prev.start_line == prev.end_line == curr.start_line == curr.end_line:
            char_overlap = _find_char_overlap(prev.content, curr.content)
            if char_overlap > 0:
                return (
                    prev.content + curr.content[char_overlap:],
                    prev.start_line,
                    prev.end_line,
                )
        return None

    # Overlapping span extending beyond `prev.end_line` (`curr.start_line <= prev.end_line`)
    expected_overlap = prev.end_line - curr.start_line + 1
    if (
        1 <= expected_overlap <= min(len(prev_lines), len(curr_lines))
        and prev_lines[-expected_overlap:] == curr_lines[:expected_overlap]
    ):
        merged_lines = prev_lines + curr_lines[expected_overlap:]
        return "\n".join(merged_lines), prev.start_line, curr.end_line

    # Fallback exact line suffix-prefix match when metadata counts drift slightly
    max_line_check = min(len(prev_lines), len(curr_lines))
    for k in range(max_line_check, 0, -1):
        if prev_lines[-k:] == curr_lines[:k]:
            merged_lines = prev_lines + curr_lines[k:]
            return "\n".join(merged_lines), prev.start_line, max(prev.end_line, curr.end_line)

    # Single-line char-level overlap fallback
    if prev.start_line == curr.start_line:
        char_overlap = _find_char_overlap(prev.content, curr.content)
        if char_overlap > 0:
            return (
                prev.content + curr.content[char_overlap:],
                prev.start_line,
                max(prev.end_line, curr.end_line),
            )

    return None


def _find_char_overlap(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    for k in range(limit, 0, -1):
        if left.endswith(right[:k]):
            return k
    return 0


def _can_merge_units(
    prev: PackedContextUnit,
    curr: PackedContextUnit,
    *,
    max_merged_chars: int | None,
) -> tuple[str, int, int] | None:
    if not prev.file_path or not curr.file_path:
        return None
    if prev.repository_id.lower() != curr.repository_id.lower():
        return None
    if prev.file_path.lower() != curr.file_path.lower():
        return None
    if prev.start_line is None or prev.end_line is None:
        return None
    if curr.start_line is None or curr.end_line is None:
        return None
    if curr.start_line > prev.end_line + 1:
        return None

    prev_sym = prev.symbol_name.strip()
    curr_sym = curr.symbol_name.strip()
    contained = curr.start_line >= prev.start_line and curr.end_line <= prev.end_line
    if prev_sym != curr_sym:
        # Allow absorbing an exact contained duplicate only when curr has no conflicting symbol.
        if not (contained and not curr_sym):
            return None

    prev_type = prev.chunk_type.strip().lower()
    curr_type = curr.chunk_type.strip().lower()
    if prev_type and curr_type and prev_type != curr_type:
        return None

    stitched = _stitch_chunk_contents(prev, curr)
    if stitched is None:
        return None

    merged_text, merged_start, merged_end = stitched
    if max_merged_chars is not None and len(merged_text) > max_merged_chars:
        # Still permit exact zero-growth deduplication if contained inside `prev`.
        if len(merged_text) > len(prev.content):
            return None
    return merged_text, merged_start, merged_end


def build_citation_handle(unit: PackedContextUnit) -> str | None:
    """
    Build the canonical inline citation handle for a packed context unit:
    - Verified multi-line span: `[path:L10-L25]`
    - Verified single line: `[path:L10]`
    - Unverified or missing line bounds: `[path]`
    - Missing file path: `None`
    """
    file_path = unit.file_path.strip()
    if not file_path:
        return None
    if unit.start_line is not None and unit.end_line is not None:
        if unit.start_line == unit.end_line:
            return f"[{file_path}:L{unit.start_line}]"
        return f"[{file_path}:L{unit.start_line}-L{unit.end_line}]"
    return f"[{file_path}]"


def format_context_unit(index: int, unit: PackedContextUnit) -> str:
    display_path = unit.file_path or _UNKNOWN_FILE_LABEL
    citation_handle = build_citation_handle(unit)
    header_lines = [
        "===========================",
        f"Context {index}",
        "===========================",
        "",
        f"File: {display_path}",
        f"Language: {unit.language}",
    ]
    if unit.start_line is not None and unit.end_line is not None:
        header_lines.append(f"Lines: {unit.start_line}-{unit.end_line}")
    elif unit.start_line is not None:
        header_lines.append(f"Lines: {unit.start_line} (end line unverified)")
    if unit.symbol_name:
        header_lines.append(f"Symbol: {unit.symbol_name}")
    if unit.chunk_type:
        header_lines.append(f"Chunk Type: {unit.chunk_type}")
    if citation_handle:
        header_lines.append(f"Cite As: {citation_handle}")
    if unit.truncated:
        if unit.omitted_start_line is not None and unit.omitted_end_line is not None:
            header_lines.append(
                f"Note: Truncated to fit context budget "
                f"(lines {unit.omitted_start_line}-{unit.omitted_end_line} omitted)."
            )
        else:
            header_lines.append("Note: Partial excerpt truncated to fit context budget.")
    return "\n".join(header_lines) + f"\n\n{unit.content}\n"


def _unit_file_bucket(unit: PackedContextUnit, fallback_idx: int) -> tuple[Any, ...]:
    if not unit.file_path:
        return ("__missing__", unit.repository_id.lower(), fallback_idx)
    return ("file", unit.repository_id.lower(), unit.file_path.lower())


_SUBSTANTIVE_CHUNK_TYPES = frozenset(
    {
        "function",
        "method",
        "async_function",
        "async_method",
        "component",
        "hook",
        "handler",
        "route",
    }
)


def _priority_unit_sort_key(
    unit: PackedContextUnit,
    merged_idx: int,
) -> tuple[int, int, int, int]:
    """
    Order units within an explicitly requested priority file so substantive
    method/function/class bodies are packed before imports and trivial stubs
    when the file exceeds its bounded priority budget.
    """
    ctype = unit.chunk_type.strip().lower()
    sym = unit.symbol_name.strip().lower()
    stripped = unit.content.strip()
    line_count = len(stripped.splitlines()) if stripped else 0

    if ctype == "imports" or sym == "imports":
        tier = 2
        sub_rank = 1
    elif len(stripped) <= 120 and line_count <= 4:
        # Small class/interface header stubs or trivial 1-3 line __init__ methods.
        tier = 1
        sub_rank = 0 if ctype in _SUBSTANTIVE_CHUNK_TYPES else 1
    else:
        tier = 0
        sub_rank = 0 if ctype in _SUBSTANTIVE_CHUNK_TYPES else 1

    return (tier, sub_rank, unit.rank, merged_idx)


def _extract_omitted_tail_unit(
    *,
    original_unit: PackedContextUnit,
    kept_unit: PackedContextUnit,
) -> PackedContextUnit | None:
    """Build a non-overlapping tail unit for lines omitted when truncating original_unit."""
    if not kept_unit.truncated or kept_unit.content.endswith(" ...[truncated]"):
        return None
    orig_lines = original_unit.content.splitlines()
    kept_lines = kept_unit.content.splitlines()
    kept_count = len(kept_lines)
    if kept_count <= 0 or kept_count >= len(orig_lines):
        return None
    tail_lines = orig_lines[kept_count:]
    if not any(line.strip() for line in tail_lines):
        return None

    has_exact_line_map = (
        original_unit.start_line is not None
        and original_unit.end_line is not None
        and len(orig_lines) == (original_unit.end_line - original_unit.start_line + 1)
    )
    if (
        has_exact_line_map
        and original_unit.start_line is not None
        and original_unit.end_line is not None
    ):
        tail_start: int | None = original_unit.start_line + kept_count
        tail_end: int | None = original_unit.end_line
    else:
        tail_start = None
        tail_end = None

    return PackedContextUnit(
        file_path=original_unit.file_path,
        language=original_unit.language,
        repository_id=original_unit.repository_id,
        start_line=tail_start,
        end_line=tail_end,
        symbol_name=original_unit.symbol_name,
        chunk_type=original_unit.chunk_type,
        content="\n".join(tail_lines),
        rank=original_unit.rank,
        chunk_index=original_unit.chunk_index,
        merged_chunk_count=1,
        source_chunk_ids=original_unit.source_chunk_ids,
        truncated=False,
        omitted_start_line=None,
        omitted_end_line=None,
    )


def _pack_non_priority_units(
    *,
    merged_units: list[PackedContextUnit],
    remaining_budget: int,
) -> list[PackedContextUnit]:
    distinct_files = {_unit_file_bucket(u, i) for i, u in enumerate(merged_units)}
    selected_units: list[PackedContextUnit] = []
    if len(distinct_files) <= 1:
        used = 0
        for u in merged_units:
            idx_1 = len(selected_units) + 1
            rendered = format_context_unit(idx_1, u)
            cost = len(rendered) + (1 if selected_units else 0)
            if used + cost <= remaining_budget:
                selected_units.append(u)
                used += cost
        return selected_units

    pass1_file_cap = max(1, remaining_budget // min(len(distinct_files), 8))
    stage1_unit_cap = (
        max(900, remaining_budget // min(len(distinct_files), 9))
        if len(distinct_files) >= 4 and remaining_budget >= 2400
        else remaining_budget
    )
    chosen_units: dict[int, PackedContextUnit] = {}
    omitted_tails: dict[int, PackedContextUnit] = {}
    chosen_tails: dict[int, PackedContextUnit] = {}
    selected_indices: list[int] = []
    selected_set: set[int] = set()
    file_chars: dict[tuple[Any, ...], int] = {}
    file_counts: dict[tuple[Any, ...], int] = {}
    used = 0

    # Stage 1: preserve rank order while ensuring early large chunks do not
    # monopolize the budget and later unrepresented files can fit.
    for idx, u in enumerate(merged_units):
        fkey = _unit_file_bucket(u, idx)
        is_first_for_file = file_counts.get(fkey, 0) == 0
        next_pos = len(selected_indices) + 1
        candidate_unit = u
        rendered = format_context_unit(next_pos, candidate_unit)
        cost = len(rendered) + (1 if selected_indices else 0)

        if is_first_for_file and cost > stage1_unit_cap:
            trimmed = _truncate_unit_to_budget(
                index=next_pos,
                unit=u,
                budget_chars=stage1_unit_cap - (1 if selected_indices else 0),
            )
            if trimmed is not None:
                candidate_unit = trimmed
                rendered = format_context_unit(next_pos, candidate_unit)
                cost = len(rendered) + (1 if selected_indices else 0)

        if used + cost > remaining_budget:
            rem = remaining_budget - used - (1 if selected_indices else 0)
            if is_first_for_file and rem >= 300:
                trimmed_rem = _truncate_unit_to_budget(
                    index=next_pos,
                    unit=u,
                    budget_chars=rem,
                )
                if trimmed_rem is not None:
                    candidate_unit = trimmed_rem
                    rendered = format_context_unit(next_pos, candidate_unit)
                    cost = len(rendered) + (1 if selected_indices else 0)
            if used + cost > remaining_budget:
                continue

        if is_first_for_file or (file_chars.get(fkey, 0) + cost <= pass1_file_cap):
            chosen_units[idx] = candidate_unit
            if candidate_unit is not u:
                tail_unit = _extract_omitted_tail_unit(
                    original_unit=u,
                    kept_unit=candidate_unit,
                )
                if tail_unit is not None:
                    omitted_tails[idx] = tail_unit
            selected_indices.append(idx)
            selected_set.add(idx)
            file_counts[fkey] = file_counts.get(fkey, 0) + 1
            file_chars[fkey] = file_chars.get(fkey, 0) + cost
            used += cost

    # Stage 2: backfill any remaining budget in exact retrieval rank order,
    # including omitted tails of Stage-1 truncated units and additional chunks.
    for idx, u in enumerate(merged_units):
        if idx in selected_set:
            if idx in omitted_tails:
                tail = omitted_tails[idx]
                next_pos = len(selected_indices) + len(chosen_tails) + 1
                rendered = format_context_unit(next_pos, tail)
                cost = len(rendered) + 1
                tail_candidate: PackedContextUnit | None = None
                if used + cost <= remaining_budget:
                    tail_candidate = tail
                else:
                    rem = remaining_budget - used - 1
                    if rem >= 300:
                        trimmed_tail = _truncate_unit_to_budget(
                            index=next_pos,
                            unit=tail,
                            budget_chars=rem,
                        )
                        if trimmed_tail is not None:
                            rendered_trimmed = format_context_unit(next_pos, trimmed_tail)
                            cost = len(rendered_trimmed) + 1
                            if used + cost <= remaining_budget:
                                tail_candidate = trimmed_tail
                if tail_candidate is not None:
                    chosen_tails[idx] = tail_candidate
                    used += cost
                    head = chosen_units[idx]
                    chosen_units[idx] = PackedContextUnit(
                        file_path=head.file_path,
                        language=head.language,
                        repository_id=head.repository_id,
                        start_line=head.start_line,
                        end_line=head.end_line,
                        symbol_name=head.symbol_name,
                        chunk_type=head.chunk_type,
                        content=head.content,
                        rank=head.rank,
                        chunk_index=head.chunk_index,
                        merged_chunk_count=head.merged_chunk_count,
                        source_chunk_ids=head.source_chunk_ids,
                        truncated=False,
                        omitted_start_line=None,
                        omitted_end_line=None,
                    )
            continue
        next_pos = len(selected_indices) + len(chosen_tails) + 1
        rendered = format_context_unit(next_pos, u)
        cost = len(rendered) + (1 if (selected_indices or chosen_tails) else 0)
        if used + cost <= remaining_budget:
            chosen_units[idx] = u
            selected_indices.append(idx)
            selected_set.add(idx)
            used += cost

    selected_units = []
    for i in sorted(selected_indices):
        selected_units.append(chosen_units[i])
        if i in chosen_tails:
            selected_units.append(chosen_tails[i])
    while selected_units:
        trial = "\n".join(format_context_unit(i, u) for i, u in enumerate(selected_units, start=1))
        if len(trial) <= remaining_budget:
            break
        selected_units.pop()
    return selected_units


def _normalize_priority_files(
    priority_files: Sequence[str],
    path_normalizer: Callable[[str], str] | None,
) -> set[str]:
    normalized: set[str] = set()
    for raw in priority_files:
        if not isinstance(raw, str) or not raw.strip():
            continue
        cleaned = raw.strip()
        if path_normalizer is not None:
            cleaned = path_normalizer(cleaned)
        norm = normalize_repo_path(cleaned).lower()
        if norm:
            normalized.add(norm)
    return normalized


def _pack_priority_aware_units(
    *,
    merged_units: list[PackedContextUnit],
    priority_indices: list[int],
    secondary_indices: list[int],
    remaining_budget: int,
) -> list[PackedContextUnit]:
    """
    Allocate bounded priority budget (up to 65% when secondary context exists
    and budget allows splitting) fairly across priority files while preferring
    substantive symbol bodies over imports/trivial stubs, then allocate remaining
    budget (>= 35% when secondary chunks exist) across secondary files and
    backfill any unused capacity.
    """
    prio_buckets: dict[tuple[Any, ...], list[int]] = {}
    for idx in priority_indices:
        fkey = _unit_file_bucket(merged_units[idx], idx)
        prio_buckets.setdefault(fkey, []).append(idx)

    for bucket_list in prio_buckets.values():
        bucket_list.sort(key=lambda idx: _priority_unit_sort_key(merged_units[idx], idx))

    bucket_keys = list(prio_buckets.keys())
    has_secondary = bool(secondary_indices)
    split_priority_cap = int(remaining_budget * 0.65)
    # Only enforce the 65/35 split when priority still receives enough room for a
    # header + substantive snippet (~>=350 chars); under ultra-tight budgets (<540 chars)
    # avoid starving the top priority file below header overhead.
    if has_secondary and split_priority_cap >= 350:
        priority_budget = split_priority_cap
    else:
        priority_budget = remaining_budget
    per_prio_cap = max(1, priority_budget // max(1, len(bucket_keys)))

    # Precompute total formatted size per priority bucket so multi-file fairness
    # only truncates an oversized first unit to the extent needed by peer priority files.
    bucket_total_costs: dict[tuple[Any, ...], int] = {
        fkey: sum(len(format_context_unit(i + 1, merged_units[idx])) for i, idx in enumerate(idxs))
        for fkey, idxs in prio_buckets.items()
    }

    selected_indices: list[int] = []
    selected_set: set[int] = set()
    unit_overrides: dict[int, PackedContextUnit] = {}
    file_chars: dict[tuple[Any, ...], int] = {}
    file_counts: dict[tuple[Any, ...], int] = {}
    used = 0

    def _try_select(idx: int, fkey: tuple[Any, ...], unit_obj: PackedContextUnit) -> bool:
        nonlocal used
        rendered = format_context_unit(len(selected_indices) + 1, unit_obj)
        cost = len(rendered) + (1 if selected_indices else 0)
        if used + cost > remaining_budget:
            return False
        selected_indices.append(idx)
        selected_set.add(idx)
        if unit_obj is not merged_units[idx]:
            unit_overrides[idx] = unit_obj
        file_counts[fkey] = file_counts.get(fkey, 0) + 1
        file_chars[fkey] = file_chars.get(fkey, 0) + cost
        used += cost
        return True

    # Priority Pass A: round-robin across priority files up to fair per-file capacity.
    cursors = {fkey: 0 for fkey in bucket_keys}
    while True:
        added_any = False
        for fkey in bucket_keys:
            bucket = prio_buckets[fkey]
            while cursors[fkey] < len(bucket):
                idx = bucket[cursors[fkey]]
                cursors[fkey] += 1
                if idx in selected_set:
                    continue
                unit_obj = merged_units[idx]
                rendered = format_context_unit(len(selected_indices) + 1, unit_obj)
                cost = len(rendered) + (1 if selected_indices else 0)
                other_demand = sum(
                    min(per_prio_cap, bucket_total_costs[ok])
                    for ok in bucket_keys
                    if ok != fkey and file_counts.get(ok, 0) == 0
                )
                fair_room_for_first = max(
                    per_prio_cap,
                    priority_budget - used - other_demand,
                )

                if used + cost > priority_budget or (
                    len(bucket_keys) >= 2
                    and file_counts.get(fkey, 0) == 0
                    and per_prio_cap >= 350
                    and cost > fair_room_for_first
                ):
                    if file_counts.get(fkey, 0) == 0:
                        max_for_first = (
                            fair_room_for_first if len(bucket_keys) >= 2 else priority_budget - used
                        )
                        avail_for_file = min(
                            priority_budget - used,
                            max_for_first,
                        ) - (1 if selected_indices else 0)
                        if avail_for_file >= 150:
                            trimmed = _truncate_unit_to_budget(
                                index=len(selected_indices) + 1,
                                unit=unit_obj,
                                budget_chars=avail_for_file,
                            )
                            if trimmed is not None and _try_select(idx, fkey, trimmed):
                                added_any = True
                                break
                    continue
                if file_counts.get(fkey, 0) == 0 or (
                    file_chars.get(fkey, 0) + cost <= per_prio_cap
                ):
                    if _try_select(idx, fkey, unit_obj):
                        added_any = True
                        break
        if not added_any:
            break

    # Priority Pass B: round-robin backfill within priority_budget across priority files.
    rem_cursors = {fkey: 0 for fkey in bucket_keys}
    while True:
        added_any = False
        for fkey in bucket_keys:
            bucket = prio_buckets[fkey]
            while rem_cursors[fkey] < len(bucket):
                idx = bucket[rem_cursors[fkey]]
                rem_cursors[fkey] += 1
                if idx in selected_set:
                    continue
                unit_obj = merged_units[idx]
                rendered = format_context_unit(len(selected_indices) + 1, unit_obj)
                cost = len(rendered) + (1 if selected_indices else 0)
                if used + cost <= priority_budget:
                    if _try_select(idx, fkey, unit_obj):
                        added_any = True
                        break
        if not added_any:
            break

    # Secondary Pass 1 & 2: fill remaining budget (>= 35% when priority used <= 65%).
    if secondary_indices and used < remaining_budget:
        secondary_remaining = remaining_budget - used
        sec_buckets = {_unit_file_bucket(merged_units[idx], idx) for idx in secondary_indices}
        pass1_sec_cap = max(1, secondary_remaining // min(max(1, len(sec_buckets)), 4))

        for idx in secondary_indices:
            fkey = _unit_file_bucket(merged_units[idx], idx)
            unit_obj = merged_units[idx]
            rendered = format_context_unit(len(selected_indices) + 1, unit_obj)
            cost = len(rendered) + (1 if selected_indices else 0)
            if used + cost > remaining_budget:
                continue
            if file_counts.get(fkey, 0) == 0 or (file_chars.get(fkey, 0) + cost <= pass1_sec_cap):
                _try_select(idx, fkey, unit_obj)

        for idx in secondary_indices:
            if idx in selected_set:
                continue
            fkey = _unit_file_bucket(merged_units[idx], idx)
            unit_obj = merged_units[idx]
            rendered = format_context_unit(len(selected_indices) + 1, unit_obj)
            cost = len(rendered) + (1 if selected_indices else 0)
            if used + cost <= remaining_budget:
                _try_select(idx, fkey, unit_obj)

    # Final spare-budget backfill for remaining priority units if secondary files
    # did not consume all remaining budget.
    if used < remaining_budget:
        spare_cursors = {fkey: 0 for fkey in bucket_keys}
        while True:
            added_any = False
            for fkey in bucket_keys:
                bucket = prio_buckets[fkey]
                while spare_cursors[fkey] < len(bucket):
                    idx = bucket[spare_cursors[fkey]]
                    spare_cursors[fkey] += 1
                    if idx in selected_set:
                        continue
                    unit_obj = merged_units[idx]
                    rendered = format_context_unit(len(selected_indices) + 1, unit_obj)
                    cost = len(rendered) + (1 if selected_indices else 0)
                    if used + cost <= remaining_budget:
                        if _try_select(idx, fkey, unit_obj):
                            added_any = True
                            break
            if not added_any:
                break

    selected_units = [unit_overrides.get(i, merged_units[i]) for i in sorted(selected_indices)]
    while selected_units:
        trial = "\n".join(format_context_unit(i, u) for i, u in enumerate(selected_units, start=1))
        if len(trial) <= remaining_budget:
            break
        selected_units.pop()
    return selected_units


def _truncate_unit_to_budget(
    *,
    index: int,
    unit: PackedContextUnit,
    budget_chars: int,
) -> PackedContextUnit | None:
    if budget_chars <= 0:
        return None

    orig_lines = unit.content.splitlines()
    if not orig_lines:
        return None

    has_exact_line_map = (
        unit.start_line is not None
        and unit.end_line is not None
        and len(orig_lines) == (unit.end_line - unit.start_line + 1)
    )

    def _build_candidate(
        new_content: str,
        new_start: int | None,
        new_end: int | None,
        omitted_start: int | None,
        omitted_end: int | None,
    ) -> PackedContextUnit:
        return PackedContextUnit(
            file_path=unit.file_path,
            language=unit.language,
            repository_id=unit.repository_id,
            start_line=new_start,
            end_line=new_end,
            symbol_name=unit.symbol_name,
            chunk_type=unit.chunk_type,
            content=new_content,
            rank=unit.rank,
            chunk_index=unit.chunk_index,
            merged_chunk_count=unit.merged_chunk_count,
            source_chunk_ids=unit.source_chunk_ids,
            truncated=True,
            omitted_start_line=omitted_start,
            omitted_end_line=omitted_end,
        )

    # Probe worst-case header overhead using original line bounds + omission note.
    probe = _build_candidate(
        "",
        unit.start_line,
        unit.end_line,
        unit.start_line,
        unit.end_line,
    )
    overhead = len(format_context_unit(index, probe))
    body_budget = budget_chars - overhead
    if body_budget <= 20:
        return None

    kept_lines: list[str] = []
    used = 0
    for line in orig_lines:
        added = len(line) + (1 if kept_lines else 0)
        if used + added > body_budget:
            break
        kept_lines.append(line)
        used += added

    if kept_lines:
        while kept_lines:
            kept_count = len(kept_lines)
            if has_exact_line_map and unit.start_line is not None and unit.end_line is not None:
                new_start = unit.start_line
                new_end: int | None = unit.start_line + kept_count - 1
                omitted_start = new_end + 1 if kept_count < len(orig_lines) else None
                omitted_end = unit.end_line if kept_count < len(orig_lines) else None
            else:
                # Line count doesn't match line metadata or line metadata is incomplete;
                # never fabricate an upper line bound claiming unrepresented lines.
                new_start = unit.start_line
                new_end = None
                omitted_start = None
                omitted_end = None

            candidate = _build_candidate(
                "\n".join(kept_lines),
                new_start,
                new_end,
                omitted_start,
                omitted_end,
            )
            if len(format_context_unit(index, candidate)) <= budget_chars:
                return candidate
            kept_lines.pop()

    # Single ultra-long line exceeds budget even on line 1.
    marker = " ...[truncated]"
    first_line = orig_lines[0]
    avail = body_budget - len(marker)
    if avail < 16:
        return None
    prefix = first_line[:avail]
    partial = f"{prefix.rstrip()}{marker}" if prefix.strip() else f"{prefix}{marker}"
    if has_exact_line_map and unit.start_line is not None and unit.end_line is not None:
        new_start = unit.start_line
        new_end = unit.start_line
        omitted_start = unit.start_line + 1 if unit.end_line > unit.start_line else None
        omitted_end = unit.end_line if unit.end_line > unit.start_line else None
    elif unit.start_line is not None:
        new_start = unit.start_line
        new_end = unit.start_line
        omitted_start = None
        omitted_end = None
    else:
        new_start = None
        new_end = None
        omitted_start = None
        omitted_end = None

    candidate = _build_candidate(partial, new_start, new_end, omitted_start, omitted_end)
    if len(format_context_unit(index, candidate)) <= budget_chars:
        return candidate
    return None


def _coalesce_line_ranges(
    spans: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    valid: list[tuple[int, int]] = []
    for raw_span in spans:
        if not isinstance(raw_span, (tuple, list)) or len(raw_span) != 2:
            continue
        start = _coerce_positive_int(raw_span[0])
        end = _coerce_positive_int(raw_span[1])
        if start is not None and end is not None and start <= end:
            valid.append((start, end))
    if not valid:
        return ()
    valid.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int]] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _subtract_line_ranges(
    span: tuple[int, int],
    covered: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    start, end = span
    if start < 1 or end < start:
        return []
    if not covered:
        return [(start, end)]
    surviving: list[tuple[int, int]] = []
    cur = start
    for cov_start, cov_end in covered:
        if cov_end < cur:
            continue
        if cov_start > end:
            break
        if cov_start > cur:
            surviving.append((cur, min(end, cov_start - 1)))
        cur = max(cur, cov_end + 1)
        if cur > end:
            break
    if cur <= end:
        surviving.append((cur, end))
    return surviving


def _compute_omitted_line_ranges(
    omitted_spans: Sequence[tuple[int, int]],
    covered_spans: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    if not omitted_spans:
        return ()
    merged_covered = _coalesce_line_ranges(covered_spans)
    surviving: list[tuple[int, int]] = []
    for span in omitted_spans:
        start, end = span
        if start < 1 or end < start:
            continue
        surviving.extend(_subtract_line_ranges((start, end), merged_covered))
    return _coalesce_line_ranges(surviving)


def _extract_unit_span(
    start_line: int | None,
    end_line: int | None,
) -> tuple[int, int] | None:
    start = _coerce_positive_int(start_line)
    end = _coerce_positive_int(end_line)
    if start is None or end is None or end < start:
        return None
    return (start, end)


def _normalize_priority_order(
    priority_files: Sequence[str],
    path_normalizer: Callable[[str], str] | None,
) -> dict[str, int]:
    ordered: dict[str, int] = {}
    for raw in priority_files:
        if not isinstance(raw, str) or not raw.strip():
            continue
        cleaned = raw.strip()
        if path_normalizer is not None:
            cleaned = path_normalizer(cleaned)
        norm = normalize_repo_path(cleaned).lower()
        if norm and norm not in ordered:
            ordered[norm] = len(ordered)
    return ordered


def _build_packing_omissions(
    *,
    candidates: Sequence[PackedContextUnit],
    selected_units: Sequence[PackedContextUnit],
    unit_member_ranks: dict[int, tuple[int, ...]],
    default_repository: str,
    priority_files: Sequence[str],
    path_normalizer: Callable[[str], str] | None,
) -> tuple[
    tuple[FileOmissionSummary, ...],
    dict[tuple[str, str], tuple[tuple[int, int], ...]],
]:
    if not candidates:
        return (), {}

    default_repo_key = default_repository.strip().lower()
    priority_order = _normalize_priority_order(priority_files, path_normalizer)
    cand_by_rank: dict[int, PackedContextUnit] = {c.rank: c for c in candidates}

    file_buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for cand in candidates:
        if not cand.file_path:
            continue
        bkey = (cand.repository_id.lower(), cand.file_path.lower())
        entry = file_buckets.get(bkey)
        if entry is None:
            file_buckets[bkey] = {
                "file_path": cand.file_path,
                "repository_id": cand.repository_id,
                "first_rank": cand.rank,
                "member_ranks": [cand.rank],
            }
        else:
            entry["member_ranks"].append(cand.rank)

    if not file_buckets:
        return (), {}

    selected_stats: dict[tuple[str, str], dict[str, Any]] = {}
    for unit in selected_units:
        if not unit.file_path:
            continue
        bkey = (unit.repository_id.lower(), unit.file_path.lower())
        stats = selected_stats.setdefault(
            bkey,
            {
                "retained_ranks": set(),
                "shown_spans": [],
                "truncated_omitted_spans": [],
                "has_inline_truncation": False,
            },
        )
        unit_span = _extract_unit_span(unit.start_line, unit.end_line)
        if unit_span is not None:
            stats["shown_spans"].append(unit_span)

        member_ranks = unit_member_ranks.get(unit.rank, (unit.rank,))
        if not unit.truncated:
            stats["retained_ranks"].update(member_ranks)
            continue

        stats["has_inline_truncation"] = True
        omitted_span = _extract_unit_span(
            unit.omitted_start_line,
            unit.omitted_end_line,
        )
        if omitted_span is not None:
            stats["truncated_omitted_spans"].append(omitted_span)

        if len(member_ranks) == 1:
            stats["retained_ranks"].add(member_ranks[0])
        elif unit_span is not None:
            shown_start, shown_end = unit_span
            for r in member_ranks:
                cand = cand_by_rank.get(r)
                if cand is None:
                    continue
                cand_span = _extract_unit_span(cand.start_line, cand.end_line)
                if cand_span is not None and (
                    cand_span[0] <= shown_end and cand_span[1] >= shown_start
                ):
                    stats["retained_ranks"].add(r)
        else:
            # Conservative fallback when truncation lacked an exact upper line map.
            stats["retained_ranks"].add(member_ranks[0])
            for r in member_ranks[1:]:
                cand = cand_by_rank.get(r)
                if cand is None:
                    continue
                cand_lines = [ln for ln in cand.content.splitlines() if ln.strip()]
                if cand_lines and cand_lines[0] in unit.content:
                    stats["retained_ranks"].add(r)

    ordered_keys = sorted(
        file_buckets.keys(),
        key=lambda bkey: (
            0 if (bkey[0] == default_repo_key and bkey[1] in priority_order) else 1,
            priority_order.get(bkey[1], 0) if bkey[0] == default_repo_key else 0,
            file_buckets[bkey]["first_rank"],
            bkey[0],
            bkey[1],
        ),
    )

    summaries: list[FileOmissionSummary] = []
    ranges_map: dict[tuple[str, str], tuple[tuple[int, int], ...]] = {}

    for bkey in ordered_keys:
        bucket = file_buckets[bkey]
        is_prio = bkey[0] == default_repo_key and bkey[1] in priority_order
        member_ranks: list[int] = bucket["member_ranks"]
        total_chunks = len(member_ranks)

        sel = selected_stats.get(bkey)
        retained_set: set[int] = sel["retained_ranks"] if sel else set()
        retained_chunks = len(retained_set)
        omitted_ranks = [r for r in member_ranks if r not in retained_set]
        omitted_chunks = len(omitted_ranks)
        has_inline_trunc = bool(sel and sel["has_inline_truncation"])

        partially_shown = retained_chunks > 0 and (omitted_chunks > 0 or has_inline_trunc)
        priority_all_omitted = is_prio and retained_chunks == 0 and omitted_chunks > 0
        if not (partially_shown or priority_all_omitted):
            continue

        shown_line_ranges = _coalesce_line_ranges(sel["shown_spans"] if sel else ())
        raw_omitted_spans: list[tuple[int, int]] = (
            list(sel["truncated_omitted_spans"]) if sel else []
        )
        unranged_count = 0
        for r in omitted_ranks:
            cand = cand_by_rank.get(r)
            if cand is None:
                continue
            cand_span = _extract_unit_span(cand.start_line, cand.end_line)
            if cand_span is None:
                unranged_count += 1
            else:
                raw_omitted_spans.append(cand_span)

        omitted_line_ranges = _compute_omitted_line_ranges(
            raw_omitted_spans,
            shown_line_ranges,
        )

        summary = FileOmissionSummary(
            file_path=bucket["file_path"],
            repository_id=bucket["repository_id"],
            total_candidate_chunks=total_chunks,
            retained_chunks=retained_chunks,
            omitted_chunks=omitted_chunks,
            shown_line_ranges=shown_line_ranges,
            omitted_line_ranges=omitted_line_ranges,
            unranged_omitted_count=unranged_count,
            all_chunks_omitted=(retained_chunks == 0 and omitted_chunks > 0),
            has_inline_truncation=has_inline_trunc,
            is_priority=is_prio,
        )
        summaries.append(summary)

        if omitted_line_ranges:
            repo_file_key = (summary.repository_id, summary.file_path)
            if repo_file_key in ranges_map:
                ranges_map[repo_file_key] = _coalesce_line_ranges(
                    ranges_map[repo_file_key] + omitted_line_ranges
                )
            else:
                ranges_map[repo_file_key] = omitted_line_ranges

    return tuple(summaries), ranges_map


def pack_context(
    *,
    search_results: dict[str, Any],
    default_repository: str,
    path_normalizer: Callable[[str], str] | None = None,
    max_context_chars: int,
    max_merged_chunk_chars: int | None = None,
    preamble_notes: Sequence[str] = (),
    priority_files: Sequence[str] = (),
) -> PackedContextResult:
    """
    Deterministically deduplicate, merge compatible adjacent/overlapping same-file
    chunks, and pack context units within `max_context_chars`.

    Does not mutate `search_results` or any nested metadata dictionaries.
    """
    raw_ids = (search_results.get("ids") or [[]])[0]
    raw_docs = (search_results.get("documents") or [[]])[0]
    raw_metas = (search_results.get("metadatas") or [[]])[0]

    raw_count = len(raw_docs)
    dropped_empty = 0
    deduplicated = 0
    candidates: list[PackedContextUnit] = []
    exclusions: list[PackingExclusionRecord] = []
    seen_chunk_ids: set[tuple[str, str]] = set()
    seen_content_keys: set[tuple[Any, ...]] = set()

    for idx, doc in enumerate(raw_docs):
        raw_meta = (
            raw_metas[idx] if idx < len(raw_metas) and isinstance(raw_metas[idx], dict) else {}
        )
        raw_cid = raw_ids[idx] if idx < len(raw_ids) and raw_ids[idx] is not None else ""
        cid = str(raw_cid).strip()
        fp_hint = str(raw_meta.get("file_path") or "").strip()

        doc_str = "" if doc is None else str(doc)
        if not doc_str.strip():
            dropped_empty += 1
            exclusions.append(
                PackingExclusionRecord(
                    file_path=fp_hint,
                    chunk_id=cid,
                    rank=idx,
                    char_count=len(doc_str),
                    reason="empty",
                )
            )
            continue

        meta = dict(raw_meta)
        repo_key = _resolve_repo_key(meta, default_repository)
        file_path = _resolve_file_path(meta, path_normalizer)
        language = str(meta.get("language") or "").strip()
        symbol_name = str(meta.get("symbol_name") or "").strip()
        chunk_type = str(meta.get("chunk_type") or "").strip()

        raw_start = meta.get("start_line")
        raw_end = meta.get("end_line")
        start_line = _coerce_positive_int(raw_start)
        end_line = _coerce_positive_int(raw_end)
        if start_line is None or end_line is None or end_line < start_line:
            if raw_start is not None or raw_end is not None:
                exclusions.append(
                    PackingExclusionRecord(
                        file_path=file_path,
                        chunk_id=cid,
                        rank=idx,
                        char_count=len(doc_str),
                        reason="invalid_metadata",
                    )
                )
            start_line = None
            end_line = None

        chunk_index = _coerce_non_negative_int(meta.get("chunk_index"), idx)

        if cid:
            id_key = (repo_key.lower(), cid)
            if id_key in seen_chunk_ids:
                deduplicated += 1
                exclusions.append(
                    PackingExclusionRecord(
                        file_path=file_path,
                        chunk_id=cid,
                        rank=idx,
                        char_count=len(doc_str),
                        reason="duplicate",
                    )
                )
                continue
            seen_chunk_ids.add(id_key)

        stripped_body = doc_str.strip()
        content_key: tuple[Any, ...]
        if file_path and start_line is not None and end_line is not None:
            content_key = (
                "ranged",
                repo_key.lower(),
                file_path.lower(),
                start_line,
                end_line,
                symbol_name,
                stripped_body,
            )
        else:
            content_key = (
                "unranged",
                repo_key.lower(),
                file_path.lower(),
                symbol_name,
                stripped_body,
            )
        if content_key in seen_content_keys:
            deduplicated += 1
            exclusions.append(
                PackingExclusionRecord(
                    file_path=file_path,
                    chunk_id=cid,
                    rank=idx,
                    char_count=len(doc_str),
                    reason="duplicate",
                )
            )
            continue
        seen_content_keys.add(content_key)

        candidates.append(
            PackedContextUnit(
                file_path=file_path,
                language=language,
                repository_id=repo_key,
                start_line=start_line,
                end_line=end_line,
                symbol_name=symbol_name,
                chunk_type=chunk_type,
                content=doc_str,
                rank=idx,
                chunk_index=chunk_index,
                merged_chunk_count=1,
                source_chunk_ids=(cid,) if cid else (),
            )
        )

    unit_member_ranks: dict[int, tuple[int, ...]] = {cand.rank: (cand.rank,) for cand in candidates}

    safe_budget = max(0, int(max_context_chars))
    cleaned_preamble = [note for note in preamble_notes if note and note.strip()]
    preamble_text = "\n".join(cleaned_preamble)
    if preamble_text:
        if len(preamble_text) >= safe_budget:
            preamble_text = preamble_text[:safe_budget]
        preamble_reserved = len(preamble_text) + 1
    else:
        preamble_reserved = 0
    remaining_budget = max(0, safe_budget - preamble_reserved)

    if not candidates or remaining_budget <= 0:
        early_omitted_files, early_omitted_ranges = _build_packing_omissions(
            candidates=candidates,
            selected_units=(),
            unit_member_ranks=unit_member_ranks,
            default_repository=default_repository,
            priority_files=priority_files,
            path_normalizer=path_normalizer,
        )
        return PackedContextResult(
            units=(),
            formatted_context="",
            context_used=0,
            sources=[],
            budget_chars=safe_budget,
            used_chars=0,
            raw_chunk_count=raw_count,
            dropped_empty_count=dropped_empty,
            deduplicated_count=deduplicated,
            merged_count=0,
            dropped_budget_count=len(candidates),
            truncated_unit_count=0,
            omitted_files=early_omitted_files,
            omitted_file_ranges=early_omitted_ranges,
        )

    # Determine distinct file count up-front so multi-file queries cap single-unit merge growth.
    raw_file_buckets = {_unit_file_bucket(c, c.rank) for c in candidates}
    effective_max_merge = max_merged_chunk_chars
    if len(raw_file_buckets) >= 2 and remaining_budget > 0:
        fair_merge_cap = max(1200, remaining_budget // 2)
        effective_max_merge = (
            fair_merge_cap
            if effective_max_merge is None
            else min(effective_max_merge, fair_merge_cap)
        )

    # Bucket candidates by (repo_key, file_path) for compatible line-adjacent merging.
    merge_buckets: dict[tuple[str, str], list[PackedContextUnit]] = {}
    standalone_units: list[PackedContextUnit] = []
    for cand in candidates:
        if cand.file_path and cand.start_line is not None and cand.end_line is not None:
            bkey = (cand.repository_id.lower(), cand.file_path.lower())
            merge_buckets.setdefault(bkey, []).append(cand)
        else:
            standalone_units.append(cand)

    merged_units: list[PackedContextUnit] = list(standalone_units)
    merged_count = 0

    for group in merge_buckets.values():
        group.sort(
            key=lambda u: (
                u.start_line if u.start_line is not None else 0,
                u.end_line if u.end_line is not None else 0,
                u.chunk_index,
                u.rank,
            )
        )
        run: list[PackedContextUnit] = []
        for curr in group:
            if not run:
                run.append(curr)
                continue
            prev = run[-1]
            merge_outcome = _can_merge_units(
                prev,
                curr,
                max_merged_chars=effective_max_merge,
            )
            if merge_outcome is None:
                run.append(curr)
                continue

            merged_text, merged_start, merged_end = merge_outcome
            merged_count += 1
            exclusions.append(
                PackingExclusionRecord(
                    file_path=curr.file_path,
                    chunk_id=curr.source_chunk_ids[0] if curr.source_chunk_ids else "",
                    rank=curr.rank,
                    char_count=len(curr.content),
                    reason="merged",
                )
            )
            combined_ids = prev.source_chunk_ids + tuple(
                cid for cid in curr.source_chunk_ids if cid not in prev.source_chunk_ids
            )
            merged_rank = min(prev.rank, curr.rank)
            prev_members = unit_member_ranks.get(prev.rank, (prev.rank,))
            curr_members = unit_member_ranks.get(curr.rank, (curr.rank,))
            unit_member_ranks[merged_rank] = prev_members + curr_members
            run[-1] = PackedContextUnit(
                file_path=prev.file_path,
                language=prev.language or curr.language,
                repository_id=prev.repository_id,
                start_line=merged_start,
                end_line=merged_end,
                symbol_name=prev.symbol_name or curr.symbol_name,
                chunk_type=prev.chunk_type or curr.chunk_type,
                content=merged_text,
                rank=merged_rank,
                chunk_index=min(prev.chunk_index, curr.chunk_index),
                merged_chunk_count=prev.merged_chunk_count + curr.merged_chunk_count,
                source_chunk_ids=combined_ids,
            )
        merged_units.extend(run)

    # Restore retrieval-relevance ordering (highest-ranked relevant evidence first).
    merged_units.sort(
        key=lambda u: (
            u.rank,
            u.start_line if u.start_line is not None else 0,
            u.file_path.lower(),
        )
    )

    # Fast check: if all merged units fit inside budget, keep every unit in exact rank order.
    full_rendered = [format_context_unit(i, u) for i, u in enumerate(merged_units, start=1)]
    full_joined = "\n".join(full_rendered)
    selected_units: list[PackedContextUnit] = []

    if len(full_joined) <= remaining_budget:
        selected_units = list(merged_units)
    else:
        default_repo_low = default_repository.strip().lower()
        priority_set = _normalize_priority_files(priority_files, path_normalizer)
        priority_indices = [
            i
            for i, u in enumerate(merged_units)
            if u.file_path
            and u.repository_id.lower() == default_repo_low
            and u.file_path.lower() in priority_set
        ]
        secondary_indices = [
            i
            for i, u in enumerate(merged_units)
            if not (
                u.file_path
                and u.repository_id.lower() == default_repo_low
                and u.file_path.lower() in priority_set
            )
        ]

        # Q6c oversized top-ranked unit fallback: if merged_units[0] exceeds the
        # remaining budget on its own, truncate it deterministically rather than
        # silently skipping it in favor of tiny lower-ranked chunks.
        if merged_units:
            u0 = merged_units[0]
            u0_cost = len(format_context_unit(1, u0))
            u0_is_prio = bool(
                u0.file_path
                and u0.repository_id.lower() == default_repo_low
                and u0.file_path.lower() in priority_set
            )
            split_prio_cap = int(remaining_budget * 0.65)
            # When priority-aware splitting has >=350 chars for priority units,
            # _pack_priority_aware_units truncates oversized priority units itself
            # with exact multi-priority-file fairness without double-truncation.
            handled_by_priority_pass = (
                bool(priority_indices)
                and u0_is_prio
                and (not secondary_indices or split_prio_cap >= 350)
            )
            if (
                u0_cost > remaining_budget
                and not handled_by_priority_pass
                and (not priority_indices or u0_is_prio)
            ):
                distinct_files_all = {_unit_file_bucket(u, i) for i, u in enumerate(merged_units)}
                if len(distinct_files_all) <= 1 or remaining_budget < 800:
                    trunc_budget = remaining_budget
                else:
                    trunc_budget = min(
                        remaining_budget,
                        max(600, remaining_budget // 2),
                    )
                trimmed_u0 = _truncate_unit_to_budget(
                    index=1,
                    unit=u0,
                    budget_chars=trunc_budget,
                )
                if trimmed_u0 is not None:
                    merged_units[0] = trimmed_u0

        if priority_indices:
            selected_units = _pack_priority_aware_units(
                merged_units=merged_units,
                priority_indices=priority_indices,
                secondary_indices=secondary_indices,
                remaining_budget=remaining_budget,
            )
        else:
            selected_units = _pack_non_priority_units(
                merged_units=merged_units,
                remaining_budget=remaining_budget,
            )

        # Oversized first-chunk fallback: never return 0 if unit[0] can be safely line-trimmed.
        if not selected_units and merged_units:
            trimmed = _truncate_unit_to_budget(
                index=1,
                unit=merged_units[0],
                budget_chars=remaining_budget,
            )
            if trimmed is not None:
                selected_units = [trimmed]

    body_parts = [format_context_unit(i, u) for i, u in enumerate(selected_units, start=1)]
    if preamble_text and body_parts:
        formatted_context = f"{preamble_text}\n" + "\n".join(body_parts)
    else:
        formatted_context = "\n".join(body_parts)

    sources: list[dict[str, str]] = []
    seen_source_paths: set[str] = set()
    for unit in selected_units:
        if not unit.file_path or unit.file_path in seen_source_paths:
            continue
        seen_source_paths.add(unit.file_path)
        sources.append({"file_path": unit.file_path, "language": unit.language})

    truncated_count = sum(1 for u in selected_units if u.truncated)
    selected_rank_keys = {u.rank for u in selected_units}
    for u in merged_units:
        if u.rank in selected_rank_keys:
            continue
        unit_cost = len(format_context_unit(1, u))
        drop_reason = "unit_size_limit" if unit_cost > remaining_budget else "budget"
        exclusions.append(
            PackingExclusionRecord(
                file_path=u.file_path,
                chunk_id=u.source_chunk_ids[0] if u.source_chunk_ids else "",
                rank=u.rank,
                char_count=len(u.content),
                reason=drop_reason,
            )
        )
    dropped_budget_count = max(0, len(merged_units) - len(selected_units))
    omitted_files, omitted_file_ranges = _build_packing_omissions(
        candidates=candidates,
        selected_units=selected_units,
        unit_member_ranks=unit_member_ranks,
        default_repository=default_repository,
        priority_files=priority_files,
        path_normalizer=path_normalizer,
    )

    return PackedContextResult(
        units=tuple(selected_units),
        formatted_context=formatted_context,
        context_used=len(selected_units),
        sources=sources,
        budget_chars=safe_budget,
        used_chars=len(formatted_context),
        raw_chunk_count=raw_count,
        dropped_empty_count=dropped_empty,
        deduplicated_count=deduplicated,
        merged_count=merged_count,
        dropped_budget_count=dropped_budget_count,
        truncated_unit_count=truncated_count,
        omitted_files=omitted_files,
        omitted_file_ranges=omitted_file_ranges,
        exclusion_records=tuple(exclusions),
    )
