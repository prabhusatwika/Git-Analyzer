import ast
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_LANGUAGE_BY_EXTENSION = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".hh": "cpp",
    ".go": "go",
    ".rs": "rust",
    ".php": "php",
    ".rb": "ruby",
    ".cs": "csharp",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".xml": "xml",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".dockerfile": "dockerfile",
    ".md": "markdown",
    ".mdx": "markdown",
    ".sql": "sql",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
}

_CONTAINER_TYPES = {"class", "impl", "interface", "namespace", "module", "struct"}

_JS_TS_CONTROL_WORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "with",
    "return",
    "else",
    "try",
    "finally",
    "do",
    "throw",
    "typeof",
    "await",
    "yield",
    "new",
}

_C_CONTROL_WORDS = {
    "if",
    "else",
    "for",
    "while",
    "switch",
    "catch",
    "try",
    "finally",
    "synchronized",
    "lock",
    "using",
    "foreach",
    "return",
    "throw",
    "sizeof",
    "typeof",
}


@dataclass
class LogicalBlock:
    start_line: int  # 1-indexed inclusive
    end_line: int  # 1-indexed inclusive
    chunk_type: str
    symbol_name: str | None = None
    coalesce_group: str | None = None
    coalesce_mode: str | None = None  # "greedy" | "small" | None


@dataclass(frozen=True)
class ChunkPiece:
    start_line: int  # 1-indexed inclusive
    end_line: int  # 1-indexed inclusive
    chunk_type: str
    symbol_name: str | None
    content: str


@dataclass(frozen=True)
class _BraceLineInfo:
    depth_before: int
    depth_after: int
    stripped: str
    paren_depth_after: int


def detect_language(file_path: Path) -> str:
    lower_name = file_path.name.lower()
    suffix = file_path.suffix.lower()

    if lower_name == "dockerfile" or lower_name.startswith("dockerfile."):
        return "dockerfile"
    if lower_name in {
        "docker-compose.yml",
        "docker-compose.yaml",
        "compose.yml",
        "compose.yaml",
    }:
        return "yaml"
    if lower_name in {".env.example", ".env.sample", ".env.template"}:
        return "env"
    if lower_name == ".gitignore":
        return "gitignore"
    if lower_name == "requirements.txt" or (
        lower_name.startswith(("requirements-", "requirements_")) and lower_name.endswith(".txt")
    ):
        return "requirements"

    return _LANGUAGE_BY_EXTENSION.get(suffix, suffix.lstrip(".") or lower_name)


def normalize_lines(content: str) -> list[str]:
    if not content:
        return []
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return []
    if normalized.endswith("\n"):
        normalized = normalized[:-1]
    return normalized.split("\n")


def _trim_blank_bounds(
    lines: list[str],
    start_line: int,
    end_line: int,
) -> tuple[int, int] | None:
    lo = max(1, start_line)
    hi = min(len(lines), end_line)
    while lo <= hi and not lines[lo - 1].strip():
        lo += 1
    while hi >= lo and not lines[hi - 1].strip():
        hi -= 1
    if lo > hi:
        return None
    return lo, hi


def _block_char_len(lines: list[str], start_line: int, end_line: int) -> int:
    bounds = _trim_blank_bounds(lines, start_line, end_line)
    if bounds is None:
        return 0
    lo, hi = bounds
    return sum(len(lines[idx]) for idx in range(lo - 1, hi)) + max(0, hi - lo)


def _merge_symbol_names(first: str | None, second: str | None) -> str | None:
    if not first:
        return second
    if not second or first == second:
        return first
    if first == "imports" and second == "imports":
        return "imports"
    existing = [part.strip() for part in first.split(",")]
    for part in second.split(","):
        cleaned = part.strip()
        if cleaned and cleaned != "..." and cleaned not in existing:
            existing.append(cleaned)
    if len(existing) <= 4:
        joined = ", ".join(existing)
        if len(joined) <= 80:
            return joined
    head = ", ".join(existing[:3])
    return f"{head}, ..."


def _fill_line_gaps(
    lines: list[str],
    blocks: list[LogicalBlock],
    *,
    start_line: int,
    end_line: int,
    gap_type: str = "module",
    gap_symbol: str | None = None,
    coalesce_group: str | None = "gap",
    coalesce_mode: str | None = "small",
) -> list[LogicalBlock]:
    ordered = sorted(blocks, key=lambda b: (b.start_line, b.end_line))
    result: list[LogicalBlock] = []
    cursor = start_line

    for blk in ordered:
        b_start = max(start_line, blk.start_line)
        b_end = min(end_line, blk.end_line)
        if b_start > b_end:
            continue
        if cursor < b_start:
            bounds = _trim_blank_bounds(lines, cursor, b_start - 1)
            if bounds is not None:
                result.append(
                    LogicalBlock(
                        start_line=bounds[0],
                        end_line=bounds[1],
                        chunk_type=gap_type,
                        symbol_name=gap_symbol,
                        coalesce_group=coalesce_group,
                        coalesce_mode=coalesce_mode,
                    )
                )
        bounds = _trim_blank_bounds(lines, b_start, b_end)
        if bounds is not None:
            result.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type=blk.chunk_type,
                    symbol_name=blk.symbol_name,
                    coalesce_group=blk.coalesce_group,
                    coalesce_mode=blk.coalesce_mode,
                )
            )
        cursor = max(cursor, b_end + 1)

    if cursor <= end_line:
        bounds = _trim_blank_bounds(lines, cursor, end_line)
        if bounds is not None:
            result.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type=gap_type,
                    symbol_name=gap_symbol,
                    coalesce_group=coalesce_group,
                    coalesce_mode=coalesce_mode,
                )
            )

    return result


_COALESCIBLE_MODULE_TYPES = frozenset({"imports", "constants", "module", "documentation"})
_JS_TS_DIRECTIVES = frozenset(
    {
        '"use client";',
        "'use client';",
        '"use client"',
        "'use client'",
        '"use server";',
        "'use server';",
        '"use server"',
        "'use server'",
        '"use strict";',
        "'use strict';",
    }
)


def _coalesce_blocks(
    lines: list[str],
    blocks: list[LogicalBlock],
    max_chars: int,
    min_chars: int,
) -> list[LogicalBlock]:
    if not blocks:
        return []

    merged: list[LogicalBlock] = []
    small_merge_cap = min(max_chars, max(min_chars * 4, 500))

    for blk in blocks:
        bounds = _trim_blank_bounds(lines, blk.start_line, blk.end_line)
        if bounds is None:
            continue
        curr = LogicalBlock(
            start_line=bounds[0],
            end_line=bounds[1],
            chunk_type=blk.chunk_type,
            symbol_name=blk.symbol_name,
            coalesce_group=blk.coalesce_group,
            coalesce_mode=blk.coalesce_mode,
        )

        if not merged:
            merged.append(curr)
            continue

        prev = merged[-1]
        can_join = (
            prev.coalesce_group is not None
            and prev.coalesce_group == curr.coalesce_group
            and prev.coalesce_mode is not None
            and prev.coalesce_mode == curr.coalesce_mode
        )
        if not can_join:
            merged.append(curr)
            continue

        combined_len = _block_char_len(lines, prev.start_line, curr.end_line)
        if combined_len > max_chars:
            merged.append(curr)
            continue

        if prev.coalesce_mode == "greedy":
            should_merge = True
        else:
            prev_len = _block_char_len(lines, prev.start_line, prev.end_line)
            curr_len = _block_char_len(lines, curr.start_line, curr.end_line)
            should_merge = (
                prev_len < min_chars or curr_len < min_chars
            ) and combined_len <= small_merge_cap

        if should_merge:
            prev.end_line = curr.end_line
            prev.symbol_name = _merge_symbol_names(prev.symbol_name, curr.symbol_name)
        else:
            merged.append(curr)

    return _coalesce_module_fragments(
        lines,
        merged,
        max_chars=max_chars,
        min_chars=min_chars,
        small_merge_cap=small_merge_cap,
    )


def _coalesce_module_fragments(
    lines: list[str],
    blocks: list[LogicalBlock],
    *,
    max_chars: int,
    min_chars: int,
    small_merge_cap: int,
) -> list[LogicalBlock]:
    """
    Safely coalesce tiny module-level fragments (directives, exports, imports,
    constants) without merging distinct functions, methods, classes, or components.
    """
    if len(blocks) <= 1:
        return blocks

    # Pass 1: attach leading JS/TS directive ('use client', 'use server', etc.)
    # directly onto the immediately following module/import/component block.
    pass1: list[LogicalBlock] = []
    idx = 0
    while idx < len(blocks):
        curr = blocks[idx]
        if idx + 1 < len(blocks) and curr.chunk_type == "module":
            curr_text = "\n".join(lines[curr.start_line - 1 : curr.end_line]).strip()
            nxt = blocks[idx + 1]
            if (
                curr_text in _JS_TS_DIRECTIVES
                and _block_char_len(lines, curr.start_line, nxt.end_line) <= max_chars
            ):
                pass1.append(
                    LogicalBlock(
                        start_line=curr.start_line,
                        end_line=nxt.end_line,
                        chunk_type=nxt.chunk_type,
                        symbol_name=nxt.symbol_name,
                        coalesce_group=nxt.coalesce_group,
                        coalesce_mode=nxt.coalesce_mode,
                    )
                )
                idx += 2
                continue
        pass1.append(curr)
        idx += 1

    # Pass 2: merge adjacent tiny non-callable module blocks (imports/constants/
    # module/documentation) and tiny trailing module tails (e.g. `export default`).
    out: list[LogicalBlock] = []
    for curr in pass1:
        if not out:
            out.append(curr)
            continue

        prev = out[-1]
        prev_len = _block_char_len(lines, prev.start_line, prev.end_line)
        curr_len = _block_char_len(lines, curr.start_line, curr.end_line)
        combined_len = _block_char_len(lines, prev.start_line, curr.end_line)

        both_module_level = (
            prev.chunk_type in _COALESCIBLE_MODULE_TYPES
            and curr.chunk_type in _COALESCIBLE_MODULE_TYPES
        )
        if (
            both_module_level
            and (prev_len < min_chars or curr_len < min_chars)
            and combined_len <= small_merge_cap
        ):
            if prev.chunk_type == "imports" or curr.chunk_type == "imports":
                prev.chunk_type = "imports"
                prev.symbol_name = "imports"
            else:
                prev.symbol_name = _merge_symbol_names(prev.symbol_name, curr.symbol_name)
            prev.end_line = curr.end_line
            continue

        # Tiny non-callable module tail (e.g. `app = create_app()`, `export default x;`,
        # `];`) immediately after a non-class/non-method/non-component block.
        if (
            curr.chunk_type in {"module", "constants"}
            and curr_len < min(min_chars, 60)
            and prev.chunk_type in {"constants", "module", "function", "imports", "documentation"}
            and combined_len <= max_chars
        ):
            prev.end_line = curr.end_line
            continue

        out.append(curr)

    return out


def _split_long_single_line(
    line_text: str,
    line_number: int,
    chunk_type: str,
    symbol_name: str | None,
    max_chars: int,
    overlap_chars: int,
) -> list[ChunkPiece]:
    effective_overlap = max(0, min(overlap_chars, max_chars // 2))
    step = max(1, max_chars - effective_overlap)
    pieces: list[ChunkPiece] = []
    pos = 0
    total = len(line_text)
    while pos < total:
        end = min(total, pos + max_chars)
        segment = line_text[pos:end]
        if segment.strip():
            pieces.append(
                ChunkPiece(
                    start_line=line_number,
                    end_line=line_number,
                    chunk_type=chunk_type,
                    symbol_name=symbol_name,
                    content=segment,
                )
            )
        if end >= total:
            break
        pos += step
    return pieces


def _emit_block_pieces(
    lines: list[str],
    block: LogicalBlock,
    max_chars: int,
    min_chars: int,
    overlap_chars: int,
) -> list[ChunkPiece]:
    bounds = _trim_blank_bounds(lines, block.start_line, block.end_line)
    if bounds is None:
        return []
    lo, hi = bounds
    full_text = "\n".join(lines[lo - 1 : hi])
    if len(full_text) <= max_chars:
        return [
            ChunkPiece(
                start_line=lo,
                end_line=hi,
                chunk_type=block.chunk_type,
                symbol_name=block.symbol_name,
                content=full_text,
            )
        ]

    pieces: list[ChunkPiece] = []
    idx = lo - 1  # 0-based inclusive
    end_idx = hi  # 0-based exclusive
    effective_overlap = max(0, min(overlap_chars, max(0, max_chars - 1)))

    while idx < end_idx:
        if not lines[idx].strip():
            idx += 1
            continue

        if len(lines[idx]) > max_chars:
            pieces.extend(
                _split_long_single_line(
                    lines[idx],
                    idx + 1,
                    block.chunk_type,
                    block.symbol_name,
                    max_chars,
                    overlap_chars,
                )
            )
            idx += 1
            continue

        j = idx + 1
        current_len = len(lines[idx])
        while j < end_idx:
            next_line_len = len(lines[j])
            if next_line_len > max_chars:
                break
            if current_len + 1 + next_line_len > max_chars:
                break
            current_len += 1 + next_line_len
            j += 1

        seg_bounds = _trim_blank_bounds(lines, idx + 1, j)
        if seg_bounds is not None:
            seg_lo, seg_hi = seg_bounds
            pieces.append(
                ChunkPiece(
                    start_line=seg_lo,
                    end_line=seg_hi,
                    chunk_type=block.chunk_type,
                    symbol_name=block.symbol_name,
                    content="\n".join(lines[seg_lo - 1 : seg_hi]),
                )
            )

        if j >= end_idx:
            break

        if len(lines[j]) > max_chars or effective_overlap <= 0:
            idx = j
            continue

        overlap_acc = 0
        back = j
        while back > idx + 1:
            candidate_len = len(lines[back - 1])
            added = candidate_len + (1 if back < j else 0)
            if overlap_acc + added > effective_overlap and back < j:
                break
            if overlap_acc + added > effective_overlap:
                break
            overlap_acc += added
            back -= 1

        next_idx = back if back < j else j
        while next_idx < j and not lines[next_idx].strip():
            next_idx += 1
        idx = max(idx + 1, min(next_idx, j))

    # Merge tiny trailing segment back if needed? Already avoided when possible;
    # keep accurate overlapping ranges cleanly without losing lines.
    _ = min_chars
    return pieces


# ---------------------------------------------------------------------------
# Python AST chunker
# ---------------------------------------------------------------------------


def _py_assign_target_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    if isinstance(node, ast.Assign) and node.targets:
        first = node.targets[0]
        if isinstance(first, ast.Name):
            return first.id
        if isinstance(first, ast.Attribute):
            return first.attr
    return None


def _py_node_span(node: ast.stmt) -> tuple[int, int]:
    decorators = getattr(node, "decorator_list", [])
    start = min([d.lineno for d in decorators] + [node.lineno])
    end = node.end_lineno or node.lineno
    return start, end


def _is_py_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name):
        return test.left.id == "__name__"
    return False


def _chunk_python_class(
    lines: list[str],
    node: ast.ClassDef,
    prefix_name: str,
    max_chars: int,
) -> list[LogicalBlock]:
    cls_start, cls_end = _py_node_span(node)
    qualified_name = f"{prefix_name}.{node.name}" if prefix_name else node.name
    if _block_char_len(lines, cls_start, cls_end) <= max_chars:
        return [
            LogicalBlock(
                start_line=cls_start,
                end_line=cls_end,
                chunk_type="class",
                symbol_name=qualified_name,
            )
        ]

    member_blocks: list[LogicalBlock] = []
    first_member_start: int | None = None

    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            m_start, m_end = _py_node_span(child)
            if first_member_start is None:
                first_member_start = m_start
            member_blocks.append(
                LogicalBlock(
                    start_line=m_start,
                    end_line=m_end,
                    chunk_type="method",
                    symbol_name=f"{qualified_name}.{child.name}",
                )
            )
        elif isinstance(child, ast.ClassDef):
            c_start, _ = _py_node_span(child)
            if first_member_start is None:
                first_member_start = c_start
            member_blocks.extend(_chunk_python_class(lines, child, qualified_name, max_chars))

    if not member_blocks:
        return [
            LogicalBlock(
                start_line=cls_start,
                end_line=cls_end,
                chunk_type="class",
                symbol_name=qualified_name,
            )
        ]

    blocks: list[LogicalBlock] = []
    if first_member_start is not None and cls_start < first_member_start:
        header_bounds = _trim_blank_bounds(lines, cls_start, first_member_start - 1)
        if header_bounds is not None:
            first_member = member_blocks[0]
            if _block_char_len(lines, header_bounds[0], first_member.end_line) <= max_chars:
                member_blocks[0] = LogicalBlock(
                    start_line=header_bounds[0],
                    end_line=first_member.end_line,
                    chunk_type=first_member.chunk_type,
                    symbol_name=first_member.symbol_name,
                    coalesce_group=first_member.coalesce_group,
                    coalesce_mode=first_member.coalesce_mode,
                )
            else:
                blocks.append(
                    LogicalBlock(
                        start_line=header_bounds[0],
                        end_line=header_bounds[1],
                        chunk_type="class",
                        symbol_name=qualified_name,
                    )
                )

    blocks.extend(member_blocks)
    return _fill_line_gaps(
        lines,
        blocks,
        start_line=cls_start,
        end_line=cls_end,
        gap_type="class",
        gap_symbol=qualified_name,
        coalesce_group=f"py_cls_{qualified_name}",
        coalesce_mode="small",
    )


def _chunk_python(lines: list[str], max_chars: int) -> list[LogicalBlock]:
    source = "\n".join(lines)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        logger.warning(
            "Python AST parse failed (%s); falling back to line-aware structural chunker.",
            exc.msg,
        )
        return _chunk_python_fallback(lines)

    raw_blocks: list[LogicalBlock] = []
    for index, node in enumerate(tree.body):
        start, end = _py_node_span(node)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raw_blocks.append(
                LogicalBlock(
                    start_line=start,
                    end_line=end,
                    chunk_type="imports",
                    symbol_name="imports",
                    coalesce_group="py_imports",
                    coalesce_mode="greedy",
                )
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raw_blocks.append(
                LogicalBlock(
                    start_line=start,
                    end_line=end,
                    chunk_type="function",
                    symbol_name=node.name,
                )
            )
        elif isinstance(node, ast.ClassDef):
            raw_blocks.extend(_chunk_python_class(lines, node, "", max_chars))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            target_name = _py_assign_target_name(node)
            raw_blocks.append(
                LogicalBlock(
                    start_line=start,
                    end_line=end,
                    chunk_type="constants",
                    symbol_name=target_name,
                    coalesce_group="py_constants",
                    coalesce_mode="small",
                )
            )
        elif (
            index == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            raw_blocks.append(
                LogicalBlock(
                    start_line=start,
                    end_line=end,
                    chunk_type="documentation",
                    symbol_name="module_docstring",
                )
            )
        else:
            sym = "__main__" if _is_py_main_guard(node) else None
            raw_blocks.append(
                LogicalBlock(
                    start_line=start,
                    end_line=end,
                    chunk_type="module",
                    symbol_name=sym,
                    coalesce_group="py_module",
                    coalesce_mode="small",
                )
            )

    return _fill_line_gaps(
        lines,
        raw_blocks,
        start_line=1,
        end_line=len(lines),
        gap_type="module",
        gap_symbol=None,
        coalesce_group="py_module",
        coalesce_mode="small",
    )


def _chunk_python_fallback(lines: list[str]) -> list[LogicalBlock]:
    blocks: list[LogicalBlock] = []
    header_re = re.compile(r"^(?:async\s+def|def|class)\s+([A-Za-z_]\w*)")
    import_re = re.compile(r"^(?:import|from)\s+")
    n = len(lines)
    i = 0

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if not stripped:
            i += 1
            continue

        if raw == raw.lstrip() and import_re.match(stripped):
            start = i + 1
            j = i + 1
            paren_bal = stripped.count("(") - stripped.count(")")
            while paren_bal > 0 and j < n:
                paren_bal += lines[j].count("(") - lines[j].count(")")
                j += 1
            blocks.append(
                LogicalBlock(
                    start_line=start,
                    end_line=j,
                    chunk_type="imports",
                    symbol_name="imports",
                    coalesce_group="py_imports",
                    coalesce_mode="greedy",
                )
            )
            i = j
            continue

        if raw == raw.lstrip() and stripped.startswith("@"):
            dec_start = i + 1
            k = i + 1
            while k < n and (lines[k].strip().startswith("@") or not lines[k].strip()):
                k += 1
            if k < n and header_re.match(lines[k].strip()):
                match = header_re.match(lines[k].strip())
                ctype = "class" if lines[k].strip().startswith("class ") else "function"
                j = k + 1
                while j < n:
                    nxt = lines[j]
                    if nxt.strip() and not nxt.startswith((" ", "\t", "#")):
                        break
                    j += 1
                blocks.append(
                    LogicalBlock(
                        start_line=dec_start,
                        end_line=j,
                        chunk_type=ctype,
                        symbol_name=match.group(1) if match else None,
                    )
                )
                i = j
                continue

        if raw == raw.lstrip():
            match = header_re.match(stripped)
            if match:
                ctype = "class" if stripped.startswith("class ") else "function"
                j = i + 1
                while j < n:
                    nxt = lines[j]
                    if nxt.strip() and not nxt.startswith((" ", "\t", "#")):
                        break
                    j += 1
                blocks.append(
                    LogicalBlock(
                        start_line=i + 1,
                        end_line=j,
                        chunk_type=ctype,
                        symbol_name=match.group(1),
                    )
                )
                i = j
                continue

        start = i + 1
        j = i + 1
        while j < n:
            nxt = lines[j]
            nst = nxt.strip()
            if nxt == nxt.lstrip() and (
                header_re.match(nst) or import_re.match(nst) or nst.startswith("@")
            ):
                break
            j += 1
        blocks.append(
            LogicalBlock(
                start_line=start,
                end_line=j,
                chunk_type="module",
                symbol_name=None,
                coalesce_group="py_module",
                coalesce_mode="small",
            )
        )
        i = j

    return blocks


# ---------------------------------------------------------------------------
# Brace-delimited lexical scanner (JS/TS, Java, C/C++, Go, Rust, PHP, C#, Kt, Swift, CSS)
# ---------------------------------------------------------------------------


def _consume_rust_raw_string(line: str, pos: int) -> tuple[bool, int, int]:
    """Return (matched, end_hashes, new_pos) if line[pos:] starts r\"...\" or r#\"...\"#."""
    n = len(line)
    if pos >= n or line[pos] != "r":
        return False, 0, pos
    k = pos + 1
    hashes = 0
    while k < n and line[k] == "#":
        hashes += 1
        k += 1
    if k < n and line[k] == '"':
        return True, hashes, k + 1
    return False, 0, pos


def _analyze_brace_lines(lines: list[str], profile: str) -> list[_BraceLineInfo]:
    """Lexically scan brace/paren depth and strip comments/strings for signature matching."""
    results: list[_BraceLineInfo] = []
    depth = 0
    paren_depth = 0
    in_block_comment = False
    block_comment_depth = 0
    in_string: str | None = None
    rust_raw_hashes = -1
    template_brace_depths: list[int] = []

    nested_block_comments = profile in {"rust", "kotlin", "swift"}
    allow_hash_comment = profile in {"php"}
    allow_slash_comment = profile in {
        "js_ts",
        "c_like",
        "go",
        "rust",
        "php",
        "kotlin",
        "swift",
        "css_scss",
    }

    for raw_line in lines:
        depth_before = depth
        code_chars: list[str] = []
        i = 0
        n = len(raw_line)

        while i < n:
            ch = raw_line[i]
            nxt = raw_line[i + 1] if i + 1 < n else ""

            if in_block_comment:
                if nested_block_comments and ch == "/" and nxt == "*":
                    block_comment_depth += 1
                    i += 2
                    continue
                if ch == "*" and nxt == "/":
                    block_comment_depth -= 1
                    if block_comment_depth <= 0:
                        in_block_comment = False
                        block_comment_depth = 0
                    i += 2
                    continue
                i += 1
                continue

            if in_string == "raw_rust":
                if ch == '"':
                    end_h = 0
                    k = i + 1
                    while end_h < rust_raw_hashes and k < n and raw_line[k] == "#":
                        end_h += 1
                        k += 1
                    if end_h == rust_raw_hashes:
                        in_string = None
                        rust_raw_hashes = -1
                        code_chars.append(" ")
                        i = k
                        continue
                i += 1
                continue

            if in_string == "'''_triple" or in_string == '"""':
                marker = in_string[:3]
                if raw_line.startswith(marker, i):
                    in_string = None
                    code_chars.append(" ")
                    i += 3
                    continue
                if ch == "\\":
                    i += 2
                    continue
                i += 1
                continue

            if in_string == "`":
                if profile == "go":
                    if ch == "`":
                        in_string = None
                        code_chars.append(" ")
                    i += 1
                    continue
                # JS/TS template string
                if ch == "\\":
                    i += 2
                    continue
                if ch == "$" and nxt == "{":
                    template_brace_depths.append(depth)
                    depth += 1
                    in_string = None
                    code_chars.append("${")
                    i += 2
                    continue
                if ch == "`":
                    in_string = None
                    code_chars.append(" ")
                    i += 1
                    continue
                i += 1
                continue

            if in_string is not None:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_string:
                    in_string = None
                    code_chars.append(" ")
                    i += 1
                    continue
                i += 1
                continue

            # Outside string/comment
            if allow_slash_comment and ch == "/" and nxt == "/":
                break
            if allow_hash_comment and ch == "#":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                block_comment_depth = 1
                i += 2
                continue

            # C/C++/C#/Kotlin/Swift/Java string openers
            if profile in {"c_like", "kotlin", "swift"} and raw_line.startswith('"""', i):
                in_string = '"""'
                code_chars.append(" ")
                i += 3
                continue

            if profile == "rust" and ch == "r":
                prev_ch = raw_line[i - 1] if i > 0 else " "
                if not (prev_ch.isalnum() or prev_ch == "_"):
                    matched, hashes, new_i = _consume_rust_raw_string(raw_line, i)
                    if matched:
                        in_string = "raw_rust"
                        rust_raw_hashes = hashes
                        i = new_i
                        continue

            if ch == '"':
                in_string = '"'
                code_chars.append(" ")
                i += 1
                continue

            if ch == "'":
                if profile == "rust":
                    # Distinguish 'x' or '\n' char literal from lifetime 'a
                    if i + 2 < n and raw_line[i + 1] != "\\" and raw_line[i + 2] == "'":
                        code_chars.append(" ")
                        i += 3
                        continue
                    if i + 3 < n and raw_line[i + 1] == "\\" and raw_line[i + 3] == "'":
                        code_chars.append(" ")
                        i += 4
                        continue
                    if (
                        i + 5 < n
                        and raw_line[i + 1] == "\\"
                        and raw_line[i + 2] == "x"
                        and raw_line[i + 5] == "'"
                    ):
                        code_chars.append(" ")
                        i += 6
                        continue
                    # Otherwise lifetime token like 'a
                    code_chars.append(ch)
                    i += 1
                    continue
                in_string = "'"
                code_chars.append(" ")
                i += 1
                continue

            if ch == "`" and profile in {"js_ts", "go"}:
                in_string = "`"
                code_chars.append(" ")
                i += 1
                continue

            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
                if template_brace_depths and depth == template_brace_depths[-1]:
                    template_brace_depths.pop()
                    in_string = "`"
            elif ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)

            code_chars.append(ch)
            i += 1

        # Single-line quotes shouldn't bleed forever if malformed unless multi-line supported
        if in_string in {'"', "'"} and profile not in {"php", "js_ts", "go"}:
            in_string = None

        results.append(
            _BraceLineInfo(
                depth_before=depth_before,
                depth_after=depth,
                stripped="".join(code_chars),
                paren_depth_after=paren_depth,
            )
        )

    return results


def _find_import_end(
    lines: list[str],
    infos: list[_BraceLineInfo],
    start_idx: int,
    end_idx_limit: int,
    base_depth: int,
    lang: str,
) -> int:
    """Find the closing line index for import/package/include/using statements."""
    if lang in {"c", "cpp"}:
        k = start_idx
        while k < end_idx_limit and lines[k].rstrip().endswith("\\"):
            k += 1
        return k

    if lang == "go":
        code = infos[start_idx].stripped.strip()
        if code.startswith("package "):
            return start_idx
        k = start_idx
        if infos[k].paren_depth_after > 0:
            while k < end_idx_limit and infos[k].paren_depth_after > 0:
                k += 1
        return k

    if lang in {"kotlin", "swift"}:
        k = start_idx
        while k < end_idx_limit and (
            infos[k].paren_depth_after > 0 or infos[k].depth_after > base_depth
        ):
            k += 1
        return k

    if lang in {"javascript", "typescript"}:
        k = start_idx
        while k <= end_idx_limit:
            info = infos[k]
            trimmed = info.stripped.strip()
            if info.depth_after <= base_depth and info.paren_depth_after == 0:
                if trimmed.endswith(";"):
                    return k
                if ("'" in lines[k] or '"' in lines[k]) and not trimmed.endswith((",", "{", "(")):
                    return k
                if k == start_idx and not trimmed.endswith((",", "{", "(", "from", "as")):
                    return k
            if k == end_idx_limit:
                break
            k += 1
        return end_idx_limit

    # Java, C#, Rust, PHP: typically semicolon-terminated
    k = start_idx
    while k <= end_idx_limit:
        info = infos[k]
        trimmed = info.stripped.strip()
        if info.depth_after <= base_depth and info.paren_depth_after == 0:
            if trimmed.endswith(";"):
                return k
            if k > start_idx and not trimmed:
                return k - 1
        if info.depth_after > base_depth:
            # Guard against swallowing a subsequent declaration if a semicolon was omitted
            return max(start_idx, k - 1)
        k += 1
    return end_idx_limit


def _find_brace_block_end(
    infos: list[_BraceLineInfo],
    start_idx: int,
    end_idx_limit: int,
    base_depth: int,
    *,
    require_arrow_before_brace: bool = False,
    allow_semicolon_less: bool = False,
) -> tuple[int, bool]:
    """
    Advance from start_idx at base_depth to the end of the declaration/statement.
    Returns (end_idx_inclusive, saw_brace_body).
    """
    saw_brace = False
    saw_arrow = not require_arrow_before_brace
    idx = start_idx

    while idx <= end_idx_limit:
        info = infos[idx]
        code = info.stripped

        if require_arrow_before_brace and "=>" in code and info.paren_depth_after == 0:
            saw_arrow = True

        if not saw_brace:
            if saw_arrow and info.depth_after > base_depth and info.paren_depth_after == 0:
                saw_brace = True
            elif (
                not require_arrow_before_brace
                and info.depth_after > base_depth
                and info.paren_depth_after == 0
            ):
                saw_brace = True

        if saw_brace and info.depth_after <= base_depth and info.paren_depth_after == 0:
            return idx, True

        if not saw_brace and info.depth_after <= base_depth and info.paren_depth_after == 0:
            trimmed = code.strip()
            if trimmed.endswith(";") and idx >= start_idx:
                return idx, False
            if (
                allow_semicolon_less
                and trimmed
                and not trimmed.endswith(
                    ("=", "+", "-", "*", "/", ",", "(", "[", "{", ":", "?", "&&", "||", "|", "&")
                )
            ):
                nxt_st = infos[idx + 1].stripped.strip() if idx + 1 <= end_idx_limit else ""
                if not nxt_st or not nxt_st.startswith(("|", "&", "?", ".", ":")):
                    return idx, False
            if (
                require_arrow_before_brace
                and saw_arrow
                and trimmed
                and not trimmed.endswith(("=>", ",", "(", "[", "+", "-", "?", ":"))
            ):
                return idx, False

        idx += 1

    return end_idx_limit, saw_brace


def _extract_attr_start(
    infos: list[_BraceLineInfo],
    start_idx: int,
    end_idx_limit: int,
    base_depth: int,
    lang: str,
) -> tuple[int, int] | None:
    """If start_idx starts an annotation/attribute block, return (decl_idx, attr_end_idx)."""
    code = infos[start_idx].stripped.strip()
    is_attr = False
    if lang in {"typescript", "javascript", "java", "kotlin", "swift"} and code.startswith("@"):
        is_attr = True
    elif lang == "rust" and (code.startswith("#[") or code.startswith("#![")):
        is_attr = True
    elif lang == "csharp" and code.startswith("[") and not code.startswith("[["):
        is_attr = True

    if not is_attr:
        return None

    # Consume consecutive attribute lines (including multi-line parens/brackets)
    idx = start_idx
    bracket_bal = 0
    while idx <= end_idx_limit:
        st = infos[idx].stripped.strip()
        if idx > start_idx:
            if not st and bracket_bal <= 0:
                return None
            if bracket_bal <= 0 and infos[idx].depth_before == base_depth:
                if not (
                    st.startswith("@")
                    or st.startswith("#[")
                    or st.startswith("#![")
                    or (lang == "csharp" and st.startswith("["))
                ):
                    return start_idx, idx
        bracket_bal += st.count("(") - st.count(")") + st.count("[") - st.count("]")
        idx += 1

    return None


def _match_js_ts_declaration(
    header_text: str,
    inside_class: bool,
) -> tuple[str, str | None, bool, bool] | None:
    """
    Match JS/TS top-level or class-member declaration header.
    Returns (chunk_type, symbol_name, is_arrow, is_container) or None.
    """
    code = " ".join(header_text.split())
    if not code:
        return None

    if not inside_class:
        if re.match(r"^(?:import\b|export\s+(?:\*|\{[^}]*\})\s+from\b)", code):
            return ("imports", "imports", False, False)

        m = re.match(
            r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?"
            r"class\s+([A-Za-z_$][\w$]*)?",
            code,
        )
        if m:
            return ("class", m.group(1) or "default", False, True)

        m = re.match(
            r"^(?:export\s+)?(?:declare\s+)?interface\s+([A-Za-z_$][\w$]*)",
            code,
        )
        if m:
            return ("interface", m.group(1), False, False)

        m = re.match(
            r"^(?:export\s+)?(?:declare\s+)?(?:const\s+)?enum\s+([A-Za-z_$][\w$]*)",
            code,
        )
        if m:
            return ("enum", m.group(1), False, False)

        m = re.match(
            r"^(?:export\s+)?(?:declare\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<|=)",
            code,
        )
        if m:
            return ("type", m.group(1), False, False)

        m = re.match(
            r"^(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?"
            r"function\s*\*?\s*([A-Za-z_$][\w$]*)?",
            code,
        )
        if m:
            return ("function", m.group(1) or "default", False, False)

        m = re.match(
            r"^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\b",
            code,
        )
        if m:
            name = m.group(1)
            if "=>" in code or re.search(r"=\s*(?:async\s+)?function\b", code):
                return ("function", name, "=>" in code, False)
            return ("constants", name, False, False)

        if code.startswith("export default "):
            return ("module", "default", False, False)
        return None

    # Inside class
    m = re.match(
        r"^(?:(?:public|private|protected|static|readonly|override)\s+)*"
        r"([A-Za-z_$#][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$]\w*)\s*=>",
        code,
    )
    if m and m.group(1) not in _JS_TS_CONTROL_WORDS:
        return ("method", m.group(1), True, False)

    m = re.match(
        r"^(?:(?:public|private|protected|static|readonly|async|override|abstract|get|set)\s+)*"
        r"\*?([A-Za-z_$#][\w$]*)\s*(?:<[^>{]*>)?\s*\(",
        code,
    )
    if m and m.group(1) not in _JS_TS_CONTROL_WORDS:
        return ("method", m.group(1), False, False)

    return None


def _match_c_family_declaration(
    header_text: str,
    lang: str,
    inside_container: bool,
) -> tuple[str, str | None, bool] | None:
    """
    Match Go/Rust/Java/C/C++/PHP/C#/Kotlin/Swift declarations.
    Returns (chunk_type, symbol_name, is_container) or None.
    """
    code = " ".join(header_text.split())
    if not code:
        return None

    if lang == "go":
        if re.match(r"^(?:package|import)\b", code):
            return ("imports", "imports", False)
        m = re.match(
            r"^func\s*\(\s*(?:[A-Za-z_]\w*\s+)?\*?\s*([A-Za-z_][\w.]*)\s*\)\s*"
            r"([A-Za-z_]\w*)\s*\(",
            code,
        )
        if m:
            return ("method", f"{m.group(1)}.{m.group(2)}", False)
        m = re.match(r"^func\s+([A-Za-z_]\w*)\s*(?:\[|\()", code)
        if m:
            return ("function", m.group(1), False)
        m = re.match(r"^type\s+([A-Za-z_]\w*)\s+(struct|interface)\b", code)
        if m:
            return (m.group(2), m.group(1), False)
        m = re.match(r"^type\s+([A-Za-z_]\w*)\b", code)
        if m:
            return ("type", m.group(1), False)
        if re.match(r"^(?:const|var)\b", code):
            cm = re.match(r"^(?:const|var)\s+([A-Za-z_]\w*)", code)
            return ("constants", cm.group(1) if cm else None, False)
        return None

    if lang == "rust":
        if re.match(r"^(?:use|extern\s+crate)\b", code) or re.match(
            r"^mod\s+[A-Za-z_]\w*\s*;",
            code,
        ):
            return ("imports", "imports", False)
        m = re.match(
            r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+|"
            r'extern\s+(?:"[^"]*"\s+)?)?fn\s+([A-Za-z_]\w*)',
            code,
        )
        if m:
            return ("method" if inside_container else "function", m.group(1), False)
        m = re.match(
            r"^(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait|mod)\s+([A-Za-z_]\w*)",
            code,
        )
        if m:
            ctype = "module" if m.group(1) == "mod" else m.group(1)
            return (ctype, m.group(2), ctype in {"mod", "trait", "module"})
        m = re.match(r"^(?:unsafe\s+)?impl(?:<[^>]*>)?\s+(.+?)\{", code)
        if not m:
            m = re.match(r"^(?:unsafe\s+)?impl(?:<[^>]*>)?\s+([A-Za-z_:][\w:]*)", code)
        if m:
            target = m.group(1).strip()
            if " for " in target:
                target = target.split(" for ")[-1].strip()
            target = target.split("<")[0].split()[-1] if target else "impl"
            return ("impl", target, True)
        m = re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+([A-Za-z_]\w*)", code)
        if m:
            return ("constants", m.group(1), False)
        return None

    if lang == "php":
        if re.match(r"^(?:namespace|use|require|require_once|include|include_once)\b", code):
            return ("imports", "imports", False)
        m = re.match(
            r"^(?:(?:abstract|final|readonly)\s+)*(class|interface|trait|enum)\s+([A-Za-z_]\w*)",
            code,
        )
        if m:
            return (m.group(1), m.group(2), m.group(1) in {"class", "trait", "interface"})
        m = re.match(
            r"^(?:(?:public|protected|private|static|final|abstract)\s+)*"
            r"function\s+&?\s*([A-Za-z_]\w*)\s*\(",
            code,
        )
        if m:
            return ("method" if inside_container else "function", m.group(1), False)
        m = re.match(r"^(?:const|define)\b(?:\s+([A-Za-z_]\w*))?", code)
        if m:
            return ("constants", m.group(1), False)
        return None

    if lang in {"java", "kotlin", "csharp", "swift"}:
        if not inside_container and re.match(r"^(?:package|import|using)\b", code):
            return ("imports", "imports", False)

        if lang == "csharp":
            m = re.match(r"^namespace\s+([A-Za-z_][\w.]*)", code)
            if m:
                if code.rstrip().endswith(";"):
                    return ("imports", "imports", False)
                return ("namespace", m.group(1), True)

        if lang == "kotlin":
            m = re.match(
                r"^(?:(?:public|private|internal|protected|override|open|final|abstract|"
                r"suspend|inline|tailrec|operator|infix|external)\s+)*"
                r"fun\s+(?:<[^>]*>\s*)?(?:[A-Za-z_][\w.]*\.)?([A-Za-z_]\w*)\s*\(",
                code,
            )
            if m:
                return ("method" if inside_container else "function", m.group(1), False)
            m = re.match(
                r"^(?:(?:public|private|internal|protected|data|sealed|open|abstract|"
                r"inner|enum|value|annotation)\s+)*(class|interface|object)\s+([A-Za-z_]\w*)",
                code,
            )
            if m:
                ctype = "class" if m.group(1) == "object" else m.group(1)
                return (ctype, m.group(2), True)
            m = re.match(
                r"^(?:(?:private|public|internal|const)\s+)*(?:val|var)\s+([A-Za-z_]\w*)",
                code,
            )
            if m and not inside_container:
                return ("constants", m.group(1), False)

        if lang == "swift":
            m = re.match(
                r"^(?:(?:public|private|internal|fileprivate|open|final|override|static|"
                r"class|mutating|nonmutating)\s+)*func\s+([A-Za-z_]\w*)\s*(?:<|\()",
                code,
            )
            if m:
                return ("method" if inside_container else "function", m.group(1), False)
            if inside_container and re.match(
                r"^(?:(?:public|private|internal|required|convenience|override)\s+)*init[?!]?\s*\(",
                code,
            ):
                return ("method", "init", False)
            m = re.match(
                r"^(?:(?:public|private|internal|fileprivate|open|final)\s+)*"
                r"(class|struct|protocol|enum|extension|actor)\s+([A-Za-z_]\w*)",
                code,
            )
            if m:
                ctype = "interface" if m.group(1) == "protocol" else "class"
                if m.group(1) in {"struct", "enum"}:
                    ctype = m.group(1)
                return (ctype, m.group(2), True)

        if lang in {"java", "csharp"}:
            m = re.match(
                r"^(?:(?:public|private|protected|internal|static|final|abstract|sealed|"
                r"partial|unsafe|new)\s+)*(class|interface|enum|record|struct)\s+([A-Za-z_]\w*)",
                code,
            )
            if m:
                ctype = "class" if m.group(1) == "record" else m.group(1)
                return (ctype, m.group(2), ctype != "enum")

            # Method/constructor signature with braces
            if "(" in code and "{" in code:
                sig_prefix = code.split("(", 1)[0].strip()
                tokens = re.findall(r"[A-Za-z_]\w*", sig_prefix)
                if tokens and tokens[-1] not in _C_CONTROL_WORDS and "=" not in sig_prefix:
                    return ("method" if inside_container else "function", tokens[-1], False)

            if (
                re.match(
                    r"^(?:(?:public|private|protected|internal|static|final|readonly|const)\s+)+"
                    r"[A-Za-z_][\w<>,.\[\]? ]*\s+([A-Za-z_]\w*)\s*=",
                    code,
                )
                and not inside_container
            ):
                cm = re.search(r"([A-Za-z_]\w*)\s*=", code)
                return ("constants", cm.group(1) if cm else None, False)

    if lang in {"c", "cpp"}:
        if code.startswith("#include"):
            return ("imports", "imports", False)
        if code.startswith("#define "):
            dm = re.match(r"^#define\s+([A-Za-z_]\w*)", code)
            return ("constants", dm.group(1) if dm else None, False)
        if lang == "cpp":
            m = re.match(r"^namespace\s+([A-Za-z_][\w:]*)", code)
            if m:
                return ("namespace", m.group(1), True)
        m = re.match(
            r"^(?:template\s*<[^>]*>\s*)?(class|struct|enum|union)\s+([A-Za-z_]\w*)",
            code,
        )
        if m and "{" in code:
            ctype = m.group(1) if m.group(1) != "union" else "struct"
            return (ctype, m.group(2), ctype in {"class", "struct"})
        if "(" in code and "{" in code and not re.match(r"^(?:typedef|using)\b", code):
            sig_prefix = code.split("(", 1)[0].strip()
            parts = re.findall(r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)?", sig_prefix)
            if parts and parts[-1] not in _C_CONTROL_WORDS and "=" not in sig_prefix:
                sym = parts[-1].replace("::", ".")
                return ("method" if inside_container else "function", sym, False)

    return None


def _scan_brace_scope(
    lines: list[str],
    infos: list[_BraceLineInfo],
    lang: str,
    *,
    start_idx: int,
    end_idx: int,
    target_depth: int,
    container_name: str | None,
    max_chars: int,
) -> list[LogicalBlock]:
    blocks: list[LogicalBlock] = []
    idx = start_idx

    while idx <= end_idx:
        info = infos[idx]
        if info.depth_before != target_depth or not info.stripped.strip():
            idx += 1
            continue

        decl_start_idx = idx
        attr_span = _extract_attr_start(infos, idx, end_idx, target_depth, lang)
        if attr_span is not None:
            decl_start_idx, idx = attr_span

        # Look ahead briefly (up to 12 lines or until body '{' / ';') for multi-line signatures
        sig_end = idx
        preview_parts = [infos[idx].stripped.strip()]
        while sig_end + 1 <= end_idx and sig_end - idx < 12:
            joined = " ".join(preview_parts)
            cur_paren = infos[sig_end].paren_depth_after
            cur_brace = infos[sig_end].depth_after
            if cur_paren == 0 and (";" in joined or cur_brace > target_depth):
                break
            nxt_code = infos[sig_end + 1].stripped.strip()
            if not nxt_code:
                break
            sig_end += 1
            preview_parts.append(nxt_code)
        header_preview = " ".join(preview_parts)

        inside_container = container_name is not None
        matched_ctype: str | None = None
        matched_sym: str | None = None
        is_arrow = False
        is_container = False

        if lang in {"javascript", "typescript"}:
            res = _match_js_ts_declaration(header_preview, inside_container)
            if res is not None:
                matched_ctype, matched_sym, is_arrow, is_container = res
        else:
            res = _match_c_family_declaration(header_preview, lang, inside_container)
            if res is not None:
                matched_ctype, matched_sym, is_container = res

        if matched_ctype is None:
            idx += 1
            continue

        # Multi-line #define continuation in C/C++
        if lang in {"c", "cpp"} and infos[idx].stripped.strip().startswith("#define"):
            block_end = idx
            while block_end < end_idx and lines[block_end].rstrip().endswith("\\"):
                block_end += 1
            blocks.append(
                LogicalBlock(
                    start_line=decl_start_idx + 1,
                    end_line=block_end + 1,
                    chunk_type="constants",
                    symbol_name=matched_sym,
                    coalesce_group=f"{lang}_constants",
                    coalesce_mode="small",
                )
            )
            idx = block_end + 1
            continue

        if matched_ctype == "imports":
            block_end = _find_import_end(
                lines,
                infos,
                idx,
                end_idx,
                target_depth,
                lang,
            )
            blocks.append(
                LogicalBlock(
                    start_line=decl_start_idx + 1,
                    end_line=block_end + 1,
                    chunk_type="imports",
                    symbol_name="imports",
                    coalesce_group=f"{lang}_imports",
                    coalesce_mode="greedy",
                )
            )
            idx = block_end + 1
            continue

        allow_semi_less = matched_ctype in {"constants", "type"} and lang in {
            "go",
            "javascript",
            "typescript",
            "kotlin",
            "swift",
        }
        block_end, saw_brace = _find_brace_block_end(
            infos,
            idx,
            end_idx,
            target_depth,
            require_arrow_before_brace=is_arrow,
            allow_semicolon_less=allow_semi_less,
        )

        # Go single-line import followed by nothing: brace check already handles import (...)
        full_sym = (
            f"{container_name}.{matched_sym}"
            if container_name and matched_sym and "." not in matched_sym
            else matched_sym
        )

        # Should an oversized container recurse into methods/members?
        char_len = _block_char_len(lines, decl_start_idx + 1, block_end + 1)
        if is_container and saw_brace and char_len > max_chars and target_depth < 2:
            # Find the line where the container's brace opened
            open_idx = idx
            while open_idx <= block_end and infos[open_idx].depth_after <= target_depth:
                open_idx += 1
            if open_idx < block_end:
                inner_blocks = _scan_brace_scope(
                    lines,
                    infos,
                    lang,
                    start_idx=open_idx + 1,
                    end_idx=block_end,
                    target_depth=target_depth + 1,
                    container_name=full_sym,
                    max_chars=max_chars,
                )
                if inner_blocks:
                    blocks.extend(
                        _fill_line_gaps(
                            lines,
                            inner_blocks,
                            start_line=decl_start_idx + 1,
                            end_line=block_end + 1,
                            gap_type=matched_ctype,
                            gap_symbol=full_sym,
                            coalesce_group=f"{lang}_cls_{full_sym}",
                            coalesce_mode="small",
                        )
                    )
                    idx = block_end + 1
                    continue

        if matched_ctype == "imports":
            blocks.append(
                LogicalBlock(
                    start_line=decl_start_idx + 1,
                    end_line=block_end + 1,
                    chunk_type="imports",
                    symbol_name="imports",
                    coalesce_group=f"{lang}_imports",
                    coalesce_mode="greedy",
                )
            )
        elif matched_ctype == "constants":
            blocks.append(
                LogicalBlock(
                    start_line=decl_start_idx + 1,
                    end_line=block_end + 1,
                    chunk_type="constants",
                    symbol_name=full_sym,
                    coalesce_group=f"{lang}_constants",
                    coalesce_mode="small",
                )
            )
        else:
            blocks.append(
                LogicalBlock(
                    start_line=decl_start_idx + 1,
                    end_line=block_end + 1,
                    chunk_type=matched_ctype,
                    symbol_name=full_sym,
                )
            )

        idx = block_end + 1

    return blocks


def _chunk_brace_language(
    lines: list[str],
    lang: str,
    profile: str,
    max_chars: int,
) -> list[LogicalBlock]:
    infos = _analyze_brace_lines(lines, profile)
    blocks = _scan_brace_scope(
        lines,
        infos,
        lang,
        start_idx=0,
        end_idx=len(lines) - 1,
        target_depth=0,
        container_name=None,
        max_chars=max_chars,
    )
    return _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=len(lines),
        gap_type="module",
        gap_symbol=None,
        coalesce_group=f"{lang}_module",
        coalesce_mode="small",
    )


# ---------------------------------------------------------------------------
# Ruby chunker
# ---------------------------------------------------------------------------


def _strip_ruby_comment_and_strings(line: str) -> str:
    out: list[str] = []
    in_q: str | None = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_q is not None:
            if ch == "\\" and in_q == '"':
                i += 2
                continue
            if ch == in_q:
                in_q = None
                out.append(" ")
            i += 1
            continue
        if ch == "#":
            break
        if ch in {"'", '"'}:
            in_q = ch
            out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _ruby_delta_depth(code: str) -> int:
    trimmed = code.strip()
    if not trimmed:
        return 0
    opens = 0
    # Block starters only at statement beginning or after assignment
    if re.match(
        r"^(?:(?:module|class|def|case|begin|while|until|for|unless|if)\b|"
        r"[A-Za-z_@][\w@]*\s*=\s*(?:if|unless|case|begin)\b)",
        trimmed,
    ):
        # Single-line postfix ternary/then isn't tracked unless no `end`; check inline "; end"
        opens += 1
    # `do` block at end of method invocation
    if re.search(r"(?:^|\s|\)|,)do(?:\s*\|[^|]*\|)?\s*$", trimmed):
        opens += 1
    closes = len(re.findall(r"\bend\b", trimmed))
    return opens - closes


def _scan_ruby_scope(
    lines: list[str],
    stripped_lines: list[str],
    start_idx: int,
    end_idx: int,
    container_name: str | None,
    max_chars: int,
) -> list[LogicalBlock]:
    blocks: list[LogicalBlock] = []
    idx = start_idx

    while idx <= end_idx:
        code = stripped_lines[idx].strip()
        if not code:
            idx += 1
            continue

        if container_name is None and re.match(
            r"^(?:require|require_relative|include|extend|prepend)\b", code
        ):
            blocks.append(
                LogicalBlock(
                    start_line=idx + 1,
                    end_line=idx + 1,
                    chunk_type="imports",
                    symbol_name="imports",
                    coalesce_group="rb_imports",
                    coalesce_mode="greedy",
                )
            )
            idx += 1
            continue

        m_mod = re.match(r"^(module|class)\s+([A-Za-z_][\w:]*)", code)
        m_def = re.match(r"^def\s+(?:self\.)?([A-Za-z_][\w?!]*)", code)
        m_const = re.match(r"^([A-Z][A-Z0-9_]*)\s*=", code)

        if m_mod or m_def:
            depth = _ruby_delta_depth(code)
            end_blk = idx
            while depth > 0 and end_blk + 1 <= end_idx:
                end_blk += 1
                depth += _ruby_delta_depth(stripped_lines[end_blk])

            if m_mod:
                ctype = m_mod.group(1)
                name = m_mod.group(2)
                full_sym = f"{container_name}.{name}" if container_name else name
                if _block_char_len(lines, idx + 1, end_blk + 1) > max_chars and end_blk > idx + 1:
                    inner = _scan_ruby_scope(
                        lines,
                        stripped_lines,
                        idx + 1,
                        end_blk - 1,
                        full_sym,
                        max_chars,
                    )
                    if inner:
                        blocks.extend(
                            _fill_line_gaps(
                                lines,
                                inner,
                                start_line=idx + 1,
                                end_line=end_blk + 1,
                                gap_type=ctype,
                                gap_symbol=full_sym,
                                coalesce_group=f"rb_{full_sym}",
                                coalesce_mode="small",
                            )
                        )
                        idx = end_blk + 1
                        continue
                blocks.append(
                    LogicalBlock(
                        start_line=idx + 1,
                        end_line=end_blk + 1,
                        chunk_type=ctype,
                        symbol_name=full_sym,
                    )
                )
            else:
                assert m_def is not None
                name = m_def.group(1)
                full_sym = f"{container_name}.{name}" if container_name else name
                blocks.append(
                    LogicalBlock(
                        start_line=idx + 1,
                        end_line=end_blk + 1,
                        chunk_type="method" if container_name else "function",
                        symbol_name=full_sym,
                    )
                )
            idx = end_blk + 1
            continue

        if m_const and container_name is None:
            blocks.append(
                LogicalBlock(
                    start_line=idx + 1,
                    end_line=idx + 1,
                    chunk_type="constants",
                    symbol_name=m_const.group(1),
                    coalesce_group="rb_constants",
                    coalesce_mode="small",
                )
            )

        idx += 1

    return blocks


def _chunk_ruby(lines: list[str], max_chars: int) -> list[LogicalBlock]:
    stripped = [_strip_ruby_comment_and_strings(line) for line in lines]
    blocks = _scan_ruby_scope(lines, stripped, 0, len(lines) - 1, None, max_chars)
    return _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=len(lines),
        gap_type="module",
        gap_symbol=None,
        coalesce_group="rb_module",
        coalesce_mode="small",
    )


# ---------------------------------------------------------------------------
# Configuration & Infrastructure chunkers (JSON, YAML, TOML/INI, XML, Dockerfile, Shell, etc.)
# ---------------------------------------------------------------------------


def _chunk_json(lines: list[str], max_chars: int) -> list[LogicalBlock]:
    raw_text = "\n".join(lines)
    if len(raw_text) <= max_chars:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name="root",
            )
        ]

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name=None,
            )
        ]

    if not isinstance(parsed, dict):
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name=None,
            )
        ]

    # Single-line or compact JSON check: only line-range by top-level keys if multi-line
    if len(lines) <= 2:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name="root",
            )
        ]

    key_spans: list[tuple[str, int, int]] = []
    depth = 0
    in_str = False
    escaped = False
    cur_key: str | None = None
    cur_start: int | None = None
    reading_key_candidate = False
    str_buf: list[str] = []

    for line_no, line in enumerate(lines, start=1):
        for idx, ch in enumerate(line):
            if in_str:
                if escaped:
                    if reading_key_candidate:
                        str_buf.append(ch)
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                    continue
                if ch == '"':
                    in_str = False
                    if reading_key_candidate:
                        rest = line[idx + 1 :].lstrip()
                        if rest.startswith(":"):
                            key_name = "".join(str_buf)
                            if cur_key is None:
                                cur_key = key_name
                                cur_start = line_no
                        reading_key_candidate = False
                        str_buf.clear()
                    continue
                if reading_key_candidate:
                    str_buf.append(ch)
                continue

            if ch == '"':
                in_str = True
                if depth == 1 and cur_key is None:
                    reading_key_candidate = True
                    str_buf.clear()
                continue

            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth = max(0, depth - 1)
                if depth == 0 and cur_key is not None and cur_start is not None:
                    key_spans.append((cur_key, cur_start, line_no))
                    cur_key = None
                    cur_start = None
            elif ch == "," and depth == 1 and cur_key is not None and cur_start is not None:
                key_spans.append((cur_key, cur_start, line_no))
                cur_key = None
                cur_start = None

    if cur_key is not None and cur_start is not None:
        key_spans.append((cur_key, cur_start, len(lines)))

    if not key_spans:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name="root",
            )
        ]

    blocks = [
        LogicalBlock(
            start_line=s,
            end_line=e,
            chunk_type="configuration",
            symbol_name=k,
            coalesce_group="json_keys",
            coalesce_mode="small",
        )
        for k, s, e in key_spans
    ]
    return _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=len(lines),
        gap_type="configuration",
        gap_symbol=None,
        coalesce_group="json_keys",
        coalesce_mode="small",
    )


def _chunk_yaml(lines: list[str], chunk_type: str, max_chars: int) -> list[LogicalBlock]:
    if _block_char_len(lines, 1, len(lines)) <= max_chars:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type=chunk_type,
                symbol_name=None,
            )
        ]

    top_key_re = re.compile(r"^([A-Za-z0-9_.\-\"']+):(?:\s|$)")
    sub_key_re = re.compile(r"^ {2}([A-Za-z0-9_.\-\"']+):(?:\s|$)")
    top_starts: list[tuple[int, str]] = []

    for idx, line in enumerate(lines, start=1):
        if line.startswith((" ", "\t", "#", "---", "...")):
            continue
        m = top_key_re.match(line)
        if m:
            top_starts.append((idx, m.group(1).strip("\"'")))

    if not top_starts:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type=chunk_type,
                symbol_name=None,
            )
        ]

    blocks: list[LogicalBlock] = []
    if top_starts[0][0] > 1:
        bounds = _trim_blank_bounds(lines, 1, top_starts[0][0] - 1)
        if bounds is not None:
            blocks.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type=chunk_type,
                    symbol_name=None,
                    coalesce_group="yaml_keys",
                    coalesce_mode="small",
                )
            )

    for i, (s_line, key_name) in enumerate(top_starts):
        e_line = (top_starts[i + 1][0] - 1) if i + 1 < len(top_starts) else len(lines)
        if _block_char_len(lines, s_line, e_line) > max_chars:
            sub_starts: list[tuple[int, str]] = []
            for ln in range(s_line + 1, e_line + 1):
                sm = sub_key_re.match(lines[ln - 1])
                if sm:
                    cleaned_sub = sm.group(1).strip("\"'")
                    sub_starts.append((ln, f"{key_name}.{cleaned_sub}"))
            if sub_starts:
                if sub_starts[0][0] > s_line:
                    blocks.append(
                        LogicalBlock(
                            start_line=s_line,
                            end_line=sub_starts[0][0] - 1,
                            chunk_type=chunk_type,
                            symbol_name=key_name,
                        )
                    )
                for j, (sub_s, sub_sym) in enumerate(sub_starts):
                    sub_e = sub_starts[j + 1][0] - 1 if j + 1 < len(sub_starts) else e_line
                    blocks.append(
                        LogicalBlock(
                            start_line=sub_s,
                            end_line=sub_e,
                            chunk_type=chunk_type,
                            symbol_name=sub_sym,
                            coalesce_group=f"yaml_sub_{key_name}",
                            coalesce_mode="small",
                        )
                    )
                continue

        blocks.append(
            LogicalBlock(
                start_line=s_line,
                end_line=e_line,
                chunk_type=chunk_type,
                symbol_name=key_name,
                coalesce_group="yaml_keys",
                coalesce_mode="small",
            )
        )

    return blocks


def _chunk_toml_ini(lines: list[str]) -> list[LogicalBlock]:
    section_re = re.compile(r"^\s*\[{1,2}([^\]\n]+)\]{1,2}\s*(?:[#;].*)?$")
    blocks: list[LogicalBlock] = []
    starts: list[tuple[int, str]] = []
    in_multiline: str | None = None

    for idx, line in enumerate(lines, start=1):
        if in_multiline is not None:
            if in_multiline in line:
                in_multiline = None
            continue
        if '"""' in line and line.count('"""') % 2 == 1:
            in_multiline = '"""'
            continue
        if "'''" in line and line.count("'''") % 2 == 1:
            in_multiline = "'''"
            continue

        m = section_re.match(line)
        if m:
            starts.append((idx, m.group(1).strip()))

    if not starts:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name=None,
            )
        ]

    if starts[0][0] > 1:
        bounds = _trim_blank_bounds(lines, 1, starts[0][0] - 1)
        if bounds is not None:
            blocks.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type="configuration",
                    symbol_name="root",
                )
            )

    for i, (s_line, name) in enumerate(starts):
        e_line = (starts[i + 1][0] - 1) if i + 1 < len(starts) else len(lines)
        bounds = _trim_blank_bounds(lines, s_line, e_line)
        if bounds is not None:
            blocks.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type="configuration",
                    symbol_name=name,
                )
            )

    return blocks


def _chunk_xml(lines: list[str], max_chars: int) -> list[LogicalBlock]:
    if _block_char_len(lines, 1, len(lines)) <= max_chars:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name=None,
            )
        ]

    tag_re = re.compile(
        r"<!--.*?-->|<\?.*?\?>|<!\[CDATA\[.*?\]\]>|<(/)?([A-Za-z_:][\w:.-]*)([^>]*)>"
    )
    depth = 0
    child_spans: list[tuple[str, int, int]] = []
    cur_child: str | None = None
    cur_start: int | None = None

    for line_no, line in enumerate(lines, start=1):
        for m in tag_re.finditer(line):
            is_close, tag_name, attrs = m.group(1), m.group(2), m.group(3)
            if not tag_name:
                continue
            self_closing = attrs.rstrip().endswith("/")
            if is_close:
                depth = max(0, depth - 1)
                if depth == 1 and cur_child is not None and cur_start is not None:
                    child_spans.append((cur_child, cur_start, line_no))
                    cur_child = None
                    cur_start = None
            elif self_closing:
                if depth == 1:
                    child_spans.append((tag_name, line_no, line_no))
            else:
                depth += 1
                if depth == 2 and cur_child is None:
                    cur_child = tag_name
                    cur_start = line_no

    if not child_spans:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name=None,
            )
        ]

    blocks = [
        LogicalBlock(
            start_line=s,
            end_line=e,
            chunk_type="configuration",
            symbol_name=name,
            coalesce_group="xml_children",
            coalesce_mode="small",
        )
        for name, s, e in child_spans
    ]
    return _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=len(lines),
        gap_type="configuration",
        gap_symbol=None,
        coalesce_group="xml_children",
        coalesce_mode="small",
    )


def _chunk_dockerfile(lines: list[str], max_chars: int) -> list[LogicalBlock]:
    from_re = re.compile(
        r"^\s*FROM\s+([^\s]+)(?:\s+AS\s+([A-Za-z0-9_.-]+))?",
        re.IGNORECASE,
    )
    instr_re = re.compile(
        r"^\s*(?:FROM|RUN|CMD|LABEL|EXPOSE|ENV|ADD|COPY|ENTRYPOINT|VOLUME|USER|"
        r"WORKDIR|ARG|ONBUILD|STOPSIGNAL|HEALTHCHECK|SHELL)\b",
        re.IGNORECASE,
    )

    stages: list[tuple[int, int, str]] = []
    stage_starts: list[tuple[int, str]] = []
    n = len(lines)
    i = 0

    while i < n:
        m = from_re.match(lines[i])
        if m:
            stage_name = m.group(2) or m.group(1)
            stage_starts.append((i + 1, stage_name))
        i += 1

    if not stage_starts:
        return [
            LogicalBlock(
                start_line=1,
                end_line=n,
                chunk_type="infrastructure",
                symbol_name=None,
            )
        ]

    blocks: list[LogicalBlock] = []
    if stage_starts[0][0] > 1:
        bounds = _trim_blank_bounds(lines, 1, stage_starts[0][0] - 1)
        if bounds is not None:
            blocks.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type="infrastructure",
                    symbol_name="preamble",
                    coalesce_group="docker_instr",
                    coalesce_mode="small",
                )
            )

    for s_idx, (s_line, sym) in enumerate(stage_starts):
        e_line = stage_starts[s_idx + 1][0] - 1 if s_idx + 1 < len(stage_starts) else n
        stages.append((s_line, e_line, sym))

    for s_line, e_line, sym in stages:
        if _block_char_len(lines, s_line, e_line) <= max_chars:
            blocks.append(
                LogicalBlock(
                    start_line=s_line,
                    end_line=e_line,
                    chunk_type="infrastructure",
                    symbol_name=sym,
                )
            )
            continue

        # Break oversized stage cleanly at instruction boundaries (respecting \ continuations)
        ln = s_line
        while ln <= e_line:
            line = lines[ln - 1]
            if not line.strip() or line.lstrip().startswith("#"):
                ln += 1
                continue
            end_inst = ln
            if instr_re.match(line):
                while end_inst < e_line and lines[end_inst - 1].rstrip().endswith("\\"):
                    end_inst += 1
            else:
                while (
                    end_inst < e_line
                    and not instr_re.match(lines[end_inst])
                    and lines[end_inst].strip()
                ):
                    end_inst += 1
            blocks.append(
                LogicalBlock(
                    start_line=ln,
                    end_line=end_inst,
                    chunk_type="infrastructure",
                    symbol_name=sym,
                    coalesce_group=f"docker_{sym}",
                    coalesce_mode="small",
                )
            )
            ln = end_inst + 1

    return _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=n,
        gap_type="infrastructure",
        gap_symbol=None,
        coalesce_group="docker_gap",
        coalesce_mode="small",
    )


def _chunk_shell(lines: list[str]) -> list[LogicalBlock]:
    func_same_line_re = re.compile(
        r"^(?:function\s+([A-Za-z_][\w-]*)\s*(?:\(\s*\))?\s*\{|"
        r"([A-Za-z_][\w-]*)\s*\(\s*\)\s*\{)"
    )
    func_next_line_re = re.compile(
        r"^(?:function\s+([A-Za-z_][\w-]*)\s*(?:\(\s*\))?|([A-Za-z_][\w-]*)\s*\(\s*\))$"
    )
    blocks: list[LogicalBlock] = []
    n = len(lines)
    i = 0

    while i < n:
        stripped = lines[i].strip()
        m = func_same_line_re.match(stripped)
        fn_name: str | None = None
        start_body_idx = i
        if m and lines[i] == lines[i].lstrip():
            fn_name = m.group(1) or m.group(2)
        elif lines[i] == lines[i].lstrip():
            m2 = func_next_line_re.match(stripped)
            if m2 and i + 1 < n and lines[i + 1].strip().startswith("{"):
                fn_name = m2.group(1) or m2.group(2)
                start_body_idx = i + 1

        if fn_name is not None:
            body_head = lines[start_body_idx].split("#", 1)[0]
            depth = body_head.count("{") - body_head.count("}")
            j = start_body_idx
            while depth > 0 and j + 1 < n:
                j += 1
                code = lines[j].split("#", 1)[0]
                depth = max(0, depth + code.count("{") - code.count("}"))
            blocks.append(
                LogicalBlock(
                    start_line=i + 1,
                    end_line=j + 1,
                    chunk_type="function",
                    symbol_name=fn_name,
                )
            )
            i = j + 1
            continue
        i += 1

    # Break top-level non-function sections by blank lines into infrastructure blocks
    non_func_gaps = _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=n,
        gap_type="infrastructure",
        gap_symbol=None,
        coalesce_group="shell_top",
        coalesce_mode="small",
    )

    refined: list[LogicalBlock] = []
    for blk in non_func_gaps:
        if blk.chunk_type == "function":
            refined.append(blk)
            continue
        seg_start: int | None = None
        for ln in range(blk.start_line, blk.end_line + 1):
            if lines[ln - 1].strip():
                if seg_start is None:
                    seg_start = ln
            elif seg_start is not None:
                refined.append(
                    LogicalBlock(
                        start_line=seg_start,
                        end_line=ln - 1,
                        chunk_type="infrastructure",
                        symbol_name=None,
                        coalesce_group="shell_top",
                        coalesce_mode="small",
                    )
                )
                seg_start = None
        if seg_start is not None:
            refined.append(
                LogicalBlock(
                    start_line=seg_start,
                    end_line=blk.end_line,
                    chunk_type="infrastructure",
                    symbol_name=None,
                    coalesce_group="shell_top",
                    coalesce_mode="small",
                )
            )
    return refined


def _chunk_line_grouped_config(lines: list[str]) -> list[LogicalBlock]:
    blocks: list[LogicalBlock] = []
    seg_start: int | None = None
    for idx, line in enumerate(lines, start=1):
        if line.strip():
            if seg_start is None:
                seg_start = idx
        elif seg_start is not None:
            blocks.append(
                LogicalBlock(
                    start_line=seg_start,
                    end_line=idx - 1,
                    chunk_type="configuration",
                    symbol_name=None,
                    coalesce_group="config_lines",
                    coalesce_mode="small",
                )
            )
            seg_start = None
    if seg_start is not None:
        blocks.append(
            LogicalBlock(
                start_line=seg_start,
                end_line=len(lines),
                chunk_type="configuration",
                symbol_name=None,
                coalesce_group="config_lines",
                coalesce_mode="small",
            )
        )
    return blocks


# ---------------------------------------------------------------------------
# SQL chunker
# ---------------------------------------------------------------------------


def _extract_sql_symbol(stmt_text: str) -> str | None:
    patterns = [
        r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([\"`\[]?[\w.]+[\"`\]]?)",
        r"CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+([\"`\[]?[\w.]+[\"`\]]?)",
        r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE|TRIGGER)\s+([\"`\[]?[\w.]+[\"`\]]?)",
        r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?([\"`\[]?[\w.]+[\"`\]]?)",
        r"ALTER\s+TABLE\s+([\"`\[]?[\w.]+[\"`\]]?)",
    ]
    for pat in patterns:
        m = re.search(pat, stmt_text, re.IGNORECASE)
        if m:
            return m.group(1).strip('"`[]')
    return None


def _chunk_sql(lines: list[str]) -> list[LogicalBlock]:
    blocks: list[LogicalBlock] = []
    stmt_start: int | None = None
    in_single = False
    in_double = False
    in_block_comment = False
    dollar_tag: str | None = None
    begin_end_depth = 0
    in_routine = False

    tag_re = re.compile(r"\$([A-Za-z0-9_]*)\$")

    for line_no, line in enumerate(lines, start=1):
        i = 0
        n = len(line)
        code_tokens: list[str] = []

        if stmt_start is None and line.strip():
            stmt_start = line_no

        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""

            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue

            if dollar_tag is not None:
                if line.startswith(dollar_tag, i):
                    i += len(dollar_tag)
                    dollar_tag = None
                    continue
                i += 1
                continue

            if in_single:
                if ch == "'":
                    if nxt == "'":
                        i += 2
                        continue
                    in_single = False
                elif ch == "\\":
                    i += 2
                    continue
                i += 1
                continue

            if in_double:
                if ch == '"':
                    in_double = False
                i += 1
                continue

            if ch == "-" and nxt == "-":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch == "'":
                in_single = True
                i += 1
                continue
            if ch == '"':
                in_double = True
                i += 1
                continue
            if ch == "$":
                tm = tag_re.match(line, i)
                if tm:
                    dollar_tag = tm.group(0)
                    i = tm.end()
                    continue

            code_tokens.append(ch)
            if ch == ";":
                if re.search(
                    r"\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE|TRIGGER)\b",
                    "\n".join(lines[(stmt_start or line_no) - 1 : line_no]),
                    re.IGNORECASE,
                ):
                    in_routine = True
                if not in_routine or begin_end_depth == 0:
                    bounds = _trim_blank_bounds(lines, stmt_start or line_no, line_no)
                    if bounds is not None:
                        stmt_text = "\n".join(lines[bounds[0] - 1 : bounds[1]])
                        sym = _extract_sql_symbol(stmt_text)
                        blocks.append(
                            LogicalBlock(
                                start_line=bounds[0],
                                end_line=bounds[1],
                                chunk_type="sql",
                                symbol_name=sym,
                                coalesce_group="sql_small" if sym is None else None,
                                coalesce_mode="small" if sym is None else None,
                            )
                        )
                    stmt_start = None
                    in_routine = False
                    begin_end_depth = 0
                    code_tokens.clear()
                    # Check if remainder of line has non-comment content
                    if line[i + 1 :].strip() and not line[i + 1 :].lstrip().startswith("--"):
                        stmt_start = line_no
                i += 1
                continue
            i += 1

        # Track BEGIN / END tokens outside strings/comments for MySQL/SQLite routines
        if stmt_start is not None:
            line_code = "".join(code_tokens)
            if re.search(
                r"\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|PROCEDURE|TRIGGER)\b",
                "\n".join(lines[stmt_start - 1 : line_no]),
                re.IGNORECASE,
            ):
                in_routine = True
            if in_routine:
                begin_end_depth += len(re.findall(r"\bBEGIN\b", line_code, re.IGNORECASE))
                begin_end_depth = max(
                    0,
                    begin_end_depth - len(re.findall(r"\bEND\b", line_code, re.IGNORECASE)),
                )

    if stmt_start is not None:
        bounds = _trim_blank_bounds(lines, stmt_start, len(lines))
        if bounds is not None:
            stmt_text = "\n".join(lines[bounds[0] - 1 : bounds[1]])
            sym = _extract_sql_symbol(stmt_text)
            blocks.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type="sql",
                    symbol_name=sym,
                    coalesce_group="sql_small" if sym is None else None,
                    coalesce_mode="small" if sym is None else None,
                )
            )

    if not blocks:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="sql",
                symbol_name=None,
            )
        ]
    return blocks


# ---------------------------------------------------------------------------
# Markdown chunker
# ---------------------------------------------------------------------------


def _chunk_markdown(lines: list[str]) -> list[LogicalBlock]:
    heading_re = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
    fence_re = re.compile(r"^\s{0,3}(`{3,}|~{3,})")

    headings: list[tuple[int, str]] = []
    in_fence_char: str | None = None
    in_fence_len = 0
    in_frontmatter = False

    for idx, line in enumerate(lines, start=1):
        if idx == 1 and line.strip() == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if line.strip() in {"---", "..."}:
                in_frontmatter = False
            continue

        fm = fence_re.match(line)
        if fm:
            marker = fm.group(1)
            fchar, flen = marker[0], len(marker)
            if in_fence_char is None:
                in_fence_char = fchar
                in_fence_len = flen
                continue
            if fchar == in_fence_char and flen >= in_fence_len:
                in_fence_char = None
                in_fence_len = 0
                continue

        if in_fence_char is not None:
            continue

        hm = heading_re.match(line)
        if hm:
            headings.append((idx, hm.group(2).strip()))

    if not headings:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="documentation",
                symbol_name=None,
            )
        ]

    blocks: list[LogicalBlock] = []
    if headings[0][0] > 1:
        bounds = _trim_blank_bounds(lines, 1, headings[0][0] - 1)
        if bounds is not None:
            blocks.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type="documentation",
                    symbol_name="preamble",
                )
            )

    for i, (h_line, title) in enumerate(headings):
        end_line = (headings[i + 1][0] - 1) if i + 1 < len(headings) else len(lines)
        bounds = _trim_blank_bounds(lines, h_line, end_line)
        if bounds is not None:
            # Bare heading with no body line yet can attach to next heading cleanly
            has_body = bounds[1] > h_line
            blocks.append(
                LogicalBlock(
                    start_line=bounds[0],
                    end_line=bounds[1],
                    chunk_type="documentation",
                    symbol_name=title,
                    coalesce_group=None if has_body else "md_bare_heading",
                    coalesce_mode=None if has_body else "small",
                )
            )

    return blocks


# ---------------------------------------------------------------------------
# HTML / CSS / SCSS chunkers
# ---------------------------------------------------------------------------


def _chunk_html(lines: list[str], max_chars: int) -> list[LogicalBlock]:
    if _block_char_len(lines, 1, len(lines)) <= max_chars:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="frontend_asset",
                symbol_name=None,
            )
        ]

    section_tags = {
        "head",
        "header",
        "nav",
        "main",
        "section",
        "article",
        "aside",
        "footer",
        "form",
        "script",
        "style",
    }
    open_stack: list[tuple[str, int]] = []
    spans: list[tuple[str, int, int]] = []
    tag_re = re.compile(r"<!--.*?-->|<(/)?([A-Za-z][A-Za-z0-9-]*)([^>]*)>", re.IGNORECASE)

    for line_no, line in enumerate(lines, start=1):
        for m in tag_re.finditer(line):
            is_close, tag, attrs = m.group(1), (m.group(2) or "").lower(), m.group(3)
            if not tag or tag in {"meta", "link", "br", "hr", "img", "input"}:
                continue
            if attrs.rstrip().endswith("/"):
                continue
            if is_close:
                for pos in range(len(open_stack) - 1, -1, -1):
                    if open_stack[pos][0] == tag:
                        matched_tag, start_ln = open_stack.pop(pos)
                        del open_stack[pos:]
                        # Prefer outer blocks when they don't overlap inner blocks
                        if not spans or start_ln > spans[-1][2]:
                            spans.append((matched_tag, start_ln, line_no))
                        elif start_ln <= spans[-1][1] and (
                            _block_char_len(lines, start_ln, line_no) <= max_chars
                        ):
                            while spans and spans[-1][1] >= start_ln:
                                spans.pop()
                            spans.append((matched_tag, start_ln, line_no))
                        break
            elif tag in section_tags:
                open_stack.append((tag, line_no))

    if not spans:
        return [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type="frontend_asset",
                symbol_name=None,
            )
        ]

    blocks = [
        LogicalBlock(
            start_line=s,
            end_line=e,
            chunk_type="frontend_asset",
            symbol_name=tag,
            coalesce_group="html_small" if _block_char_len(lines, s, e) < 80 else None,
            coalesce_mode="small" if _block_char_len(lines, s, e) < 80 else None,
        )
        for tag, s, e in spans
    ]
    return _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=len(lines),
        gap_type="frontend_asset",
        gap_symbol=None,
        coalesce_group="html_small",
        coalesce_mode="small",
    )


def _chunk_css_scss(lines: list[str], max_chars: int) -> list[LogicalBlock]:
    infos = _analyze_brace_lines(lines, "css_scss")
    blocks: list[LogicalBlock] = []
    n = len(lines)

    def _scan_css_range(start_idx: int, end_idx: int, base_depth: int) -> None:
        idx = start_idx
        while idx <= end_idx:
            info = infos[idx]
            code = info.stripped.strip()
            if info.depth_before != base_depth or not code:
                idx += 1
                continue

            if code.startswith(("@import", "@use", "@forward", "$")):
                is_import = code.startswith(("@import", "@use", "@forward"))
                end_stmt, _ = _find_brace_block_end(infos, idx, end_idx, base_depth)
                blocks.append(
                    LogicalBlock(
                        start_line=idx + 1,
                        end_line=end_stmt + 1,
                        chunk_type="imports" if is_import else "constants",
                        symbol_name="imports" if is_import else code.split(":", 1)[0].strip(),
                        coalesce_group="css_imports" if is_import else "css_vars",
                        coalesce_mode="greedy" if is_import else "small",
                    )
                )
                idx = end_stmt + 1
                continue

            end_rule, saw_brace = _find_brace_block_end(infos, idx, end_idx, base_depth)
            selector_parts: list[str] = []
            for k in range(idx, min(end_rule + 1, idx + 4)):
                part = infos[k].stripped
                if "{" in part:
                    selector_parts.append(part.split("{", 1)[0].strip())
                    break
                selector_parts.append(part.strip())
            selector = " ".join(p for p in selector_parts if p).rstrip(",")
            if len(selector) > 80:
                selector = f"{selector[:77]}..."

            if (
                saw_brace
                and selector.startswith("@")
                and _block_char_len(lines, idx + 1, end_rule + 1) > max_chars
                and base_depth == 0
            ):
                open_idx = idx
                while open_idx <= end_rule and infos[open_idx].depth_after <= base_depth:
                    open_idx += 1
                if open_idx < end_rule:
                    blocks.append(
                        LogicalBlock(
                            start_line=idx + 1,
                            end_line=open_idx + 1,
                            chunk_type="frontend_asset",
                            symbol_name=selector or None,
                        )
                    )
                    _scan_css_range(open_idx + 1, end_rule - 1, base_depth + 1)
                    idx = end_rule + 1
                    continue

            blocks.append(
                LogicalBlock(
                    start_line=idx + 1,
                    end_line=end_rule + 1,
                    chunk_type="frontend_asset",
                    symbol_name=selector or None,
                )
            )
            idx = end_rule + 1

    _scan_css_range(0, n - 1, 0)
    return _fill_line_gaps(
        lines,
        blocks,
        start_line=1,
        end_line=n,
        gap_type="frontend_asset",
        gap_symbol=None,
        coalesce_group="css_gap",
        coalesce_mode="small",
    )


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


def chunk_file_content(
    file_path: Path,
    category: str,
    content: str,
    *,
    max_chars: int = 1200,
    min_chars: int = 100,
    overlap_chars: int = 250,
) -> tuple[str, list[ChunkPiece]]:
    language = detect_language(file_path)
    lines = normalize_lines(content)
    if not lines:
        return language, []

    if language == "python":
        blocks = _chunk_python(lines, max_chars)
    elif language in {"javascript", "typescript"}:
        blocks = _chunk_brace_language(lines, language, "js_ts", max_chars)
    elif language == "go":
        blocks = _chunk_brace_language(lines, "go", "go", max_chars)
    elif language == "rust":
        blocks = _chunk_brace_language(lines, "rust", "rust", max_chars)
    elif language == "php":
        blocks = _chunk_brace_language(lines, "php", "php", max_chars)
    elif language in {"java", "c", "cpp", "csharp", "kotlin", "swift"}:
        blocks = _chunk_brace_language(lines, language, "c_like", max_chars)
    elif language == "ruby":
        blocks = _chunk_ruby(lines, max_chars)
    elif language == "json":
        blocks = _chunk_json(lines, max_chars)
    elif language == "yaml":
        ctype = "infrastructure" if category == "infrastructure" else "configuration"
        blocks = _chunk_yaml(lines, ctype, max_chars)
    elif language in {"toml", "ini"}:
        blocks = _chunk_toml_ini(lines)
    elif language == "xml":
        blocks = _chunk_xml(lines, max_chars)
    elif language == "dockerfile":
        blocks = _chunk_dockerfile(lines, max_chars)
    elif language == "shell":
        blocks = _chunk_shell(lines)
    elif language in {"env", "gitignore", "requirements"}:
        blocks = _chunk_line_grouped_config(lines)
    elif language == "sql":
        blocks = _chunk_sql(lines)
    elif language == "markdown":
        blocks = _chunk_markdown(lines)
    elif language == "html":
        blocks = _chunk_html(lines, max_chars)
    elif language in {"css", "scss"}:
        blocks = _chunk_css_scss(lines, max_chars)
    else:
        fallback_type = {
            "configuration": "configuration",
            "infrastructure": "infrastructure",
            "documentation": "documentation",
            "database": "sql",
            "frontend_assets": "frontend_asset",
        }.get(category, "module")
        blocks = [
            LogicalBlock(
                start_line=1,
                end_line=len(lines),
                chunk_type=fallback_type,
                symbol_name=None,
            )
        ]

    coalesced = _coalesce_blocks(lines, blocks, max_chars=max_chars, min_chars=min_chars)
    pieces: list[ChunkPiece] = []
    for block in coalesced:
        pieces.extend(
            _emit_block_pieces(
                lines,
                block,
                max_chars=max_chars,
                min_chars=min_chars,
                overlap_chars=overlap_chars,
            )
        )

    return language, pieces
