from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.services.architecture.python_extractor import ExtractedImport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JsTsExtractionResult:
    """Result of extracting imports from a JavaScript or TypeScript source file."""

    imports: tuple[ExtractedImport, ...]
    unsupported_constructs: tuple[str, ...] = ()


class JsTsImportExtractor:
    """
    Deterministic, dependency-free lexical extractor for JavaScript and TypeScript.

    Extracts:
    - ES module static imports (default, named, namespace, side-effect)
    - Re-exports (`export ... from '...'`)
    - Type-only imports/exports (`import type`, `export type`, inline `type` specifiers)
    - Static `require('...')` calls
    - Dynamic `import('...')` expressions (distinguished as `dynamic_import`)
    - Multiline declarations with accurate start and end line numbers

    Safely rejects false positives inside comments, strings, and template literals.
    """

    _STRING_OR_COMMENT_RE = re.compile(
        r"//[^\r\n]*|"  # single-line comment
        r"/\*[\s\S]*?\*/|"  # multi-line comment
        r"'(?:\\.|[^'\\])*'|"  # single-quoted string
        r'"(?:\\.|[^"\\])*"|'  # double-quoted string
        r"`(?:\\.|[^`\\])*`"  # template literal
    )

    def extract(self, source_code: str, file_path: str = "") -> JsTsExtractionResult:
        if not source_code or not source_code.strip():
            return JsTsExtractionResult(imports=())

        lines = source_code.splitlines(keepends=True)
        raw_lines_no_ends = [line.rstrip("\r\n") for line in lines]

        # First pass: map line starts
        line_offsets: list[int] = [0]
        for line in lines:
            line_offsets.append(line_offsets[-1] + len(line))

        def get_line_num(char_offset: int) -> int:
            # Binary search or bisect to get 1-indexed line number
            lo, hi = 0, len(line_offsets) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if line_offsets[mid] <= char_offset:
                    lo = mid
                else:
                    hi = mid - 1
            return lo + 1

        # Second pass: mask out comments, string literals, template literals
        # We replace non-newline chars in comments & strings with spaces, so lines match 1:1.
        # But for module specifiers in `from "..."`, we also track strings to read them.
        masked_chars = list(source_code)
        # Store string literal ranges: (start, end, inner_content, quote_type)
        string_literals: list[tuple[int, int, str, str]] = []

        for m in self._STRING_OR_COMMENT_RE.finditer(source_code):
            s_start, s_end = m.span()
            matched = m.group(0)
            if matched.startswith("//") or matched.startswith("/*"):
                # Comment: mask completely with spaces (except newlines)
                for idx in range(s_start, s_end):
                    if masked_chars[idx] not in ("\r", "\n"):
                        masked_chars[idx] = " "
            elif matched.startswith(("'", '"', "`")):
                # String literal or template literal
                quote = matched[0]
                inner = matched[1:-1]
                string_literals.append((s_start, s_end, inner, quote))
                # In the masked text, mask content except for quotes and newlines
                for idx in range(s_start + 1, s_end - 1):
                    if masked_chars[idx] not in ("\r", "\n"):
                        masked_chars[idx] = " "

        masked_code = "".join(masked_chars)

        extracted: list[ExtractedImport] = []
        unsupported: list[str] = []

        def get_raw_statement(start_line: int, end_line: int) -> str:
            lo = max(0, start_line - 1)
            hi = min(len(raw_lines_no_ends), end_line)
            return "\n".join(raw_lines_no_ends[lo:hi]).strip()

        # Helper to find string literal matching a position
        def get_string_at(pos: int) -> tuple[str, int, int] | None:
            for s_start, s_end, inner, _ in string_literals:
                if s_start <= pos < s_end:
                    return inner, s_start, s_end
            return None

        # Character-based parser for ES imports to handle multiline cleanly
        pos = 0
        n = len(masked_code)

        while pos < n:
            # Check for `import` keyword with word boundaries before and after
            if (
                masked_code.startswith("import", pos)
                and (
                    pos == 0 or not (masked_code[pos - 1].isalnum() or masked_code[pos - 1] in "_$")
                )
                and (
                    pos + 6 >= n
                    or not (masked_code[pos + 6].isalnum() or masked_code[pos + 6] in "_$")
                )
            ):
                after_import_pos = pos + 6
                # Check what follows import:
                # `import.meta` -> skip
                if after_import_pos < n and masked_code[after_import_pos] == ".":
                    pos = after_import_pos + 1
                    continue

                # Dynamic import: import(...)
                dyn_match = re.match(r"\s*\(", masked_code[after_import_pos:])
                if dyn_match:
                    start_offset = pos
                    open_paren_idx = after_import_pos + dyn_match.end() - 1
                    # find matching closing paren
                    depth = 1
                    scan = open_paren_idx + 1
                    while scan < n and depth > 0:
                        if masked_code[scan] == "(":
                            depth += 1
                        elif masked_code[scan] == ")":
                            depth -= 1
                        scan += 1

                    if depth == 0:
                        end_offset = scan
                        start_line = get_line_num(start_offset)
                        end_line = get_line_num(end_offset - 1)
                        raw_stmt = get_raw_statement(start_line, end_line)
                        inner_expr = source_code[open_paren_idx + 1 : scan - 1].strip()

                        str_match = re.match(r'^[\'"]([^\'"]+)[\'"]$', inner_expr)
                        if str_match:
                            module_name = str_match.group(1)
                            extracted.append(
                                ExtractedImport(
                                    source_file=file_path,
                                    start_line=start_line,
                                    end_line=end_line,
                                    raw_statement=raw_stmt,
                                    module_name=module_name,
                                    symbol_name=None,
                                    alias=None,
                                    import_kind="dynamic_import",
                                    relative_level=self._detect_relative_level(module_name),
                                    is_type_only=False,
                                    enclosing_scope="dynamic",
                                )
                            )
                        else:
                            # Dynamic computed expression
                            extracted.append(
                                ExtractedImport(
                                    source_file=file_path,
                                    start_line=start_line,
                                    end_line=end_line,
                                    raw_statement=raw_stmt,
                                    module_name=None,
                                    symbol_name=None,
                                    alias=None,
                                    import_kind="dynamic_import",
                                    relative_level=0,
                                    is_type_only=False,
                                    enclosing_scope="dynamic",
                                )
                            )
                        pos = end_offset
                        continue

                # Static ES import
                stmt_start = pos
                stmt_end, specifier, import_clause, is_type_all = self._scan_es_import(
                    source_code, masked_code, stmt_start, string_literals
                )
                if specifier is not None:
                    start_line = get_line_num(stmt_start)
                    end_line = get_line_num(stmt_end - 1)
                    raw_stmt = get_raw_statement(start_line, end_line)

                    # Parse imported symbols
                    self._parse_import_clause(
                        import_clause,
                        specifier,
                        is_type_all,
                        start_line,
                        end_line,
                        raw_stmt,
                        file_path,
                        import_kind="import",
                        out_list=extracted,
                    )
                    pos = stmt_end
                    continue

            # Check for `export` keyword with word boundaries before and after
            if (
                masked_code.startswith("export", pos)
                and (
                    pos == 0 or not (masked_code[pos - 1].isalnum() or masked_code[pos - 1] in "_$")
                )
                and (
                    pos + 6 >= n
                    or not (masked_code[pos + 6].isalnum() or masked_code[pos + 6] in "_$")
                )
            ):
                stmt_start = pos
                stmt_end, specifier, export_clause, is_type_all = self._scan_es_export_from(
                    source_code, masked_code, stmt_start, string_literals
                )
                if specifier is not None:
                    start_line = get_line_num(stmt_start)
                    end_line = get_line_num(stmt_end - 1)
                    raw_stmt = get_raw_statement(start_line, end_line)

                    self._parse_export_from_clause(
                        export_clause,
                        specifier,
                        is_type_all,
                        start_line,
                        end_line,
                        raw_stmt,
                        file_path,
                        out_list=extracted,
                    )
                    pos = stmt_end
                    continue

            # Check for `require(` keyword with word boundaries before and after
            if (
                masked_code.startswith("require", pos)
                and (
                    pos == 0 or not (masked_code[pos - 1].isalnum() or masked_code[pos - 1] in "_$")
                )
                and (
                    pos + 7 >= n
                    or not (masked_code[pos + 7].isalnum() or masked_code[pos + 7] in "_$")
                )
            ):
                after_req = pos + 7
                paren_match = re.match(r"\s*\(", masked_code[after_req:])
                if paren_match:
                    start_offset = pos
                    open_paren_idx = after_req + paren_match.end() - 1
                    depth = 1
                    scan = open_paren_idx + 1
                    while scan < n and depth > 0:
                        if masked_code[scan] == "(":
                            depth += 1
                        elif masked_code[scan] == ")":
                            depth -= 1
                        scan += 1

                    if depth == 0:
                        end_offset = scan
                        start_line = get_line_num(start_offset)
                        end_line = get_line_num(end_offset - 1)
                        raw_stmt = get_raw_statement(start_line, end_line)
                        inner_expr = source_code[open_paren_idx + 1 : scan - 1].strip()

                        str_match = re.match(r'^[\'"]([^\'"]+)[\'"]$', inner_expr)
                        if str_match:
                            module_name = str_match.group(1)
                            extracted.append(
                                ExtractedImport(
                                    source_file=file_path,
                                    start_line=start_line,
                                    end_line=end_line,
                                    raw_statement=raw_stmt,
                                    module_name=module_name,
                                    symbol_name=None,
                                    alias=None,
                                    import_kind="require",
                                    relative_level=self._detect_relative_level(module_name),
                                    is_type_only=False,
                                    enclosing_scope="module",
                                )
                            )
                        else:
                            extracted.append(
                                ExtractedImport(
                                    source_file=file_path,
                                    start_line=start_line,
                                    end_line=end_line,
                                    raw_statement=raw_stmt,
                                    module_name=None,
                                    symbol_name=None,
                                    alias=None,
                                    import_kind="require",
                                    relative_level=0,
                                    is_type_only=False,
                                    enclosing_scope="module",
                                )
                            )
                        pos = end_offset
                        continue

            pos += 1

        # Deterministic sorting: by start line, then end line, preserving declaration order
        sorted_imports = sorted(
            extracted,
            key=lambda x: (
                x.start_line,
                x.end_line,
            ),
        )

        return JsTsExtractionResult(
            imports=tuple(sorted_imports),
            unsupported_constructs=tuple(unsupported),
        )

    def _scan_es_import(
        self,
        source_code: str,
        masked_code: str,
        start_idx: int,
        string_literals: list[tuple[int, int, str, str]],
    ) -> tuple[int, str | None, str, bool]:
        """
        Scan a static ES import from start_idx.
        Returns (end_idx, module_specifier, import_clause, is_type_all).
        """
        n = len(masked_code)
        pos = start_idx + 6  # len("import")
        is_type_all = False

        # Check for `import type`
        type_m = re.match(r"\s+type\b(?!\s*=)", masked_code[pos:])
        if type_m:
            # Check whether it's `import type { ... }` or `import type Foo from ...`
            # (not `import type = ...` which is TS old syntax)
            after_type = pos + type_m.end()
            # If followed by '{' or an identifier followed by from
            if re.match(r"\s*(?:[\w$*]+|\{)", masked_code[after_type:]):
                is_type_all = True
                pos = after_type

        # First check side-effect import without `from`: `import "./side-effect";`
        for s_start, s_end, inner, _ in string_literals:
            if s_start >= pos and s_start - pos < 50:
                between = masked_code[pos:s_start].strip()
                if not between:
                    end_pos = s_end
                    while end_pos < n and masked_code[end_pos] in " \t":
                        end_pos += 1
                    if end_pos < n and masked_code[end_pos] == ";":
                        end_pos += 1
                    return (end_pos, inner, "", False)

        # Scan for `from` followed by module specifier, stopping at semicolon or next statement
        scan = pos
        saw_from = False
        from_idx = -1
        while scan < n:
            ch = masked_code[scan]
            if ch == ";":
                break
            # Stop if we hit another top-level statement keyword
            if scan > pos and masked_code.startswith(
                ("import ", "export ", "const ", "function ", "class "), scan
            ):
                break

            if masked_code.startswith("from", scan) and not (
                masked_code[scan - 1].isalnum() or masked_code[scan - 1] in "_$"
            ):
                after_from = scan + 4
                if after_from < n and (
                    masked_code[after_from].isspace() or masked_code[after_from] in ('"', "'", "`")
                ):
                    saw_from = True
                    from_idx = scan
                    break
            scan += 1

        if saw_from:
            # Find the module string literal after `from`
            for s_start, s_end, inner, _ in string_literals:
                if s_start >= from_idx:
                    end_pos = s_end
                    while end_pos < n and masked_code[end_pos] in " \t":
                        end_pos += 1
                    if end_pos < n and masked_code[end_pos] == ";":
                        end_pos += 1
                    clause = source_code[start_idx + 6 : from_idx].strip()
                    if is_type_all and clause.startswith("type"):
                        clause = clause[4:].strip()
                    return (end_pos, inner, clause, is_type_all)

        return (start_idx + 6, None, "", False)

    def _scan_es_export_from(
        self,
        source_code: str,
        masked_code: str,
        start_idx: int,
        string_literals: list[tuple[int, int, str, str]],
    ) -> tuple[int, str | None, str, bool]:
        """
        Scan an `export ... from '...'` statement.
        """
        n = len(masked_code)
        pos = start_idx + 6  # len("export")
        is_type_all = False

        # Check for `export type ... from`
        type_m = re.match(r"\s+type\b", masked_code[pos:])
        if type_m:
            is_type_all = True
            pos = pos + type_m.end()

        # Look for `from` followed by string literal, stopping at semicolon
        scan = pos
        saw_from = False
        from_idx = -1
        while scan < n:
            ch = masked_code[scan]
            if ch == ";":
                break
            if scan > pos and masked_code.startswith(
                ("import ", "export ", "const ", "function ", "class "), scan
            ):
                break

            if masked_code.startswith("from", scan) and not (
                masked_code[scan - 1].isalnum() or masked_code[scan - 1] in "_$"
            ):
                after_from = scan + 4
                if after_from < n and (
                    masked_code[after_from].isspace() or masked_code[after_from] in ('"', "'", "`")
                ):
                    saw_from = True
                    from_idx = scan
                    break
            scan += 1

        if saw_from:
            for s_start, s_end, inner, _ in string_literals:
                if s_start >= from_idx:
                    end_pos = s_end
                    while end_pos < n and masked_code[end_pos] in " \t":
                        end_pos += 1
                    if end_pos < n and masked_code[end_pos] == ";":
                        end_pos += 1
                    clause = source_code[start_idx + 6 : from_idx].strip()
                    if is_type_all and clause.startswith("type"):
                        clause = clause[4:].strip()
                    return (end_pos, inner, clause, is_type_all)

        return (start_idx + 6, None, "", False)

    def _parse_import_clause(
        self,
        clause: str,
        specifier: str,
        is_type_all: bool,
        start_line: int,
        end_line: int,
        raw_stmt: str,
        file_path: str,
        import_kind: str,
        out_list: list[ExtractedImport],
    ) -> None:
        rel_level = self._detect_relative_level(specifier)

        # Side-effect import: empty clause
        if not clause:
            out_list.append(
                ExtractedImport(
                    source_file=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    raw_statement=raw_stmt,
                    module_name=specifier,
                    symbol_name=None,
                    alias=None,
                    import_kind="side_effect",
                    relative_level=rel_level,
                    is_type_only=is_type_all,
                    enclosing_scope="module",
                )
            )
            return

        cleaned_clause = clause.strip()
        named_part = ""
        default_or_ns_part = ""

        if "{" in cleaned_clause and "}" in cleaned_clause:
            brace_start = cleaned_clause.find("{")
            brace_end = cleaned_clause.rfind("}")
            named_part = cleaned_clause[brace_start + 1 : brace_end].strip()
            default_or_ns_part = cleaned_clause[:brace_start].rstrip(", \t")
        else:
            default_or_ns_part = cleaned_clause

        # Default or namespace import: e.g. `React`, `* as React`, `type React`
        if default_or_ns_part:
            for part in default_or_ns_part.split(","):
                token = part.strip()
                if not token:
                    continue
                part_is_type = is_type_all
                if token.startswith("type "):
                    part_is_type = True
                    token = token[5:].strip()

                if token.startswith("* as "):
                    ns_alias = token[5:].strip()
                    out_list.append(
                        ExtractedImport(
                            source_file=file_path,
                            start_line=start_line,
                            end_line=end_line,
                            raw_statement=raw_stmt,
                            module_name=specifier,
                            symbol_name="*",
                            alias=ns_alias,
                            import_kind=import_kind,
                            relative_level=rel_level,
                            is_type_only=part_is_type,
                            enclosing_scope="module",
                        )
                    )
                else:
                    # Default import
                    out_list.append(
                        ExtractedImport(
                            source_file=file_path,
                            start_line=start_line,
                            end_line=end_line,
                            raw_statement=raw_stmt,
                            module_name=specifier,
                            symbol_name="default",
                            alias=token,
                            import_kind=import_kind,
                            relative_level=rel_level,
                            is_type_only=part_is_type,
                            enclosing_scope="module",
                        )
                    )

        # Named imports inside `{ ... }`
        if named_part:
            for item in named_part.split(","):
                raw_item = item.strip()
                if not raw_item:
                    continue
                item_is_type = is_type_all
                if raw_item.startswith("type ") and not raw_item.startswith("type as "):
                    item_is_type = True
                    raw_item = raw_item[5:].strip()

                # Check alias: `name as alias`
                if " as " in raw_item:
                    sym, alias = raw_item.split(" as ", 1)
                    sym = sym.strip()
                    alias = alias.strip()
                else:
                    sym = raw_item
                    alias = None

                out_list.append(
                    ExtractedImport(
                        source_file=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        raw_statement=raw_stmt,
                        module_name=specifier,
                        symbol_name=sym,
                        alias=alias,
                        import_kind=import_kind,
                        relative_level=rel_level,
                        is_type_only=item_is_type,
                        enclosing_scope="module",
                    )
                )

    def _parse_export_from_clause(
        self,
        clause: str,
        specifier: str,
        is_type_all: bool,
        start_line: int,
        end_line: int,
        raw_stmt: str,
        file_path: str,
        out_list: list[ExtractedImport],
    ) -> None:
        rel_level = self._detect_relative_level(specifier)
        cleaned = clause.strip()

        # `export * from "mod"`
        if cleaned == "*":
            out_list.append(
                ExtractedImport(
                    source_file=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    raw_statement=raw_stmt,
                    module_name=specifier,
                    symbol_name="*",
                    alias=None,
                    import_kind="re_export",
                    relative_level=rel_level,
                    is_type_only=is_type_all,
                    enclosing_scope="module",
                )
            )
            return

        # `export * as name from "mod"`
        if cleaned.startswith("* as "):
            alias = cleaned[5:].strip()
            out_list.append(
                ExtractedImport(
                    source_file=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    raw_statement=raw_stmt,
                    module_name=specifier,
                    symbol_name="*",
                    alias=alias,
                    import_kind="re_export",
                    relative_level=rel_level,
                    is_type_only=is_type_all,
                    enclosing_scope="module",
                )
            )
            return

        # Named re-export: `export { a, b as aliasB } from "mod"`
        if "{" in cleaned and "}" in cleaned:
            brace_start = cleaned.find("{")
            brace_end = cleaned.rfind("}")
            inner = cleaned[brace_start + 1 : brace_end]
            for item in inner.split(","):
                raw_item = item.strip()
                if not raw_item:
                    continue
                item_is_type = is_type_all
                if raw_item.startswith("type "):
                    item_is_type = True
                    raw_item = raw_item[5:].strip()

                if " as " in raw_item:
                    sym, alias = raw_item.split(" as ", 1)
                    sym = sym.strip()
                    alias = alias.strip()
                else:
                    sym = raw_item
                    alias = None

                out_list.append(
                    ExtractedImport(
                        source_file=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        raw_statement=raw_stmt,
                        module_name=specifier,
                        symbol_name=sym,
                        alias=alias,
                        import_kind="re_export",
                        relative_level=rel_level,
                        is_type_only=item_is_type,
                        enclosing_scope="module",
                    )
                )

    @staticmethod
    def _detect_relative_level(specifier: str) -> int:
        if not specifier:
            return 0
        if specifier.startswith("./"):
            return 1
        if specifier.startswith("../"):
            parts = specifier.split("/")
            dots = 0
            for p in parts:
                if p == "..":
                    dots += 1
                elif p == ".":
                    continue
                else:
                    break
            return max(1, dots + 1)
        return 0
