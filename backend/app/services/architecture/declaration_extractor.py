from __future__ import annotations

import ast
import logging
import posixpath
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParameterInfo:
    """Represents a parameter in a function or method signature."""

    name: str
    type_annotation: str | None = None
    has_default: bool = False


@dataclass(frozen=True)
class ExtractedDeclaration:
    """Represents a function, class, method, or type declaration extracted from source code."""

    declaration_id: str
    name: str
    qualified_name: str
    declaration_type: str  # "class" | "function" | "async_function" | "method" | "async_method" |
    # "constructor" | "arrow_function" | "interface" | "type_alias" | "enum" |
    # "class_method" | "static_method" | "property" | "getter" | "setter"
    file_path: str
    start_line: int
    end_line: int
    parent_name: str | None = None
    visibility: str = "public"  # "public" | "private" | "protected" | "dunder" | "internal"
    parameters: tuple[ParameterInfo, ...] = field(default_factory=tuple)
    return_type: str | None = None
    decorators: tuple[str, ...] = field(default_factory=tuple)
    docstring: str | None = None


@dataclass(frozen=True)
class FileDeclarationsResult:
    """Result of extracting declarations from a source file."""

    file_path: str
    declarations: tuple[ExtractedDeclaration, ...]
    syntax_error: str | None = None


# ---------------------------------------------------------------------------
# Python Declaration Extractor (AST Visitor)
# ---------------------------------------------------------------------------


def _py_visibility(name: str) -> str:
    if name.startswith("__") and name.endswith("__"):
        return "dunder"
    if name.startswith("__"):
        return "private"
    if name.startswith("_"):
        return "protected"
    return "public"


class _PythonDeclarationVisitor(ast.NodeVisitor):
    def __init__(self, file_path: str, source_lines: list[str]) -> None:
        self.file_path = file_path
        self.source_lines = source_lines
        self.declarations: list[ExtractedDeclaration] = []
        self._scope_stack: list[tuple[str, str]] = []  # (name, kind) e.g. ("User", "class")

    def _current_parent_name(self) -> str | None:
        if self._scope_stack:
            return self._scope_stack[-1][0]
        return None

    def _current_qualified_name(self, name: str) -> str:
        parts = [s[0] for s in self._scope_stack] + [name]
        return ".".join(parts)

    def _extract_parameters(self, args: ast.arguments) -> tuple[ParameterInfo, ...]:
        params: list[ParameterInfo] = []

        # Positional defaults align with the right-most positional arguments
        pos_args = args.posonlyargs + args.args
        num_pos = len(pos_args)
        num_defaults = len(args.defaults)
        default_start_idx = num_pos - num_defaults

        for idx, arg in enumerate(pos_args):
            type_ann = ast.unparse(arg.annotation) if arg.annotation else None
            has_default = idx >= default_start_idx
            params.append(
                ParameterInfo(
                    name=arg.arg,
                    type_annotation=type_ann,
                    has_default=has_default,
                )
            )

        if args.vararg:
            type_ann = ast.unparse(args.vararg.annotation) if args.vararg.annotation else None
            params.append(
                ParameterInfo(
                    name=f"*{args.vararg.arg}",
                    type_annotation=type_ann,
                    has_default=False,
                )
            )

        # Keyword-only arguments
        for idx, arg in enumerate(args.kwonlyargs):
            type_ann = ast.unparse(arg.annotation) if arg.annotation else None
            has_default = idx < len(args.kw_defaults) and args.kw_defaults[idx] is not None
            params.append(
                ParameterInfo(
                    name=arg.arg,
                    type_annotation=type_ann,
                    has_default=has_default,
                )
            )

        if args.kwarg:
            type_ann = ast.unparse(args.kwarg.annotation) if args.kwarg.annotation else None
            params.append(
                ParameterInfo(
                    name=f"**{args.kwarg.arg}",
                    type_annotation=type_ann,
                    has_default=False,
                )
            )

        return tuple(params)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        name = node.name
        start_line = node.lineno
        if node.decorator_list:
            start_line = min(d.lineno for d in node.decorator_list)
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno

        parent_name = self._current_parent_name()
        qualified_name = self._current_qualified_name(name)
        decl_id = f"{self.file_path}::{qualified_name}::class::{start_line}"
        visibility = _py_visibility(name)

        decorators = tuple(ast.unparse(d) for d in node.decorator_list)
        docstring = ast.get_docstring(node)

        self.declarations.append(
            ExtractedDeclaration(
                declaration_id=decl_id,
                name=name,
                qualified_name=qualified_name,
                declaration_type="class",
                file_path=self.file_path,
                start_line=start_line,
                end_line=end_line,
                parent_name=parent_name,
                visibility=visibility,
                parameters=(),
                return_type=None,
                decorators=decorators,
                docstring=docstring,
            )
        )

        self._scope_stack.append((name, "class"))
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._handle_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._handle_function(node, is_async=True)

    def _handle_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        is_async: bool,
    ) -> None:
        name = node.name
        start_line = node.lineno
        if node.decorator_list:
            start_line = min(d.lineno for d in node.decorator_list)
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno

        parent_name = self._current_parent_name()
        parent_kind = self._scope_stack[-1][1] if self._scope_stack else None
        qualified_name = self._current_qualified_name(name)
        visibility = _py_visibility(name)

        decorators = tuple(ast.unparse(d) for d in node.decorator_list)
        docstring = ast.get_docstring(node)
        params = self._extract_parameters(node.args)
        return_type = ast.unparse(node.returns) if node.returns else None

        # Determine precise declaration_type
        if parent_kind == "class":
            if name == "__init__":
                decl_type = "constructor"
            elif any(d in {"classmethod", "builtins.classmethod"} for d in decorators):
                decl_type = "class_method"
            elif any(d in {"staticmethod", "builtins.staticmethod"} for d in decorators):
                decl_type = "static_method"
            elif any(d == "property" or d.endswith(".setter") for d in decorators):
                decl_type = "property"
            else:
                decl_type = "async_method" if is_async else "method"
        else:
            decl_type = "async_function" if is_async else "function"

        decl_id = f"{self.file_path}::{qualified_name}::{decl_type}::{start_line}"

        self.declarations.append(
            ExtractedDeclaration(
                declaration_id=decl_id,
                name=name,
                qualified_name=qualified_name,
                declaration_type=decl_type,
                file_path=self.file_path,
                start_line=start_line,
                end_line=end_line,
                parent_name=parent_name,
                visibility=visibility,
                parameters=params,
                return_type=return_type,
                decorators=decorators,
                docstring=docstring,
            )
        )

        self._scope_stack.append((name, "function"))
        self.generic_visit(node)
        self._scope_stack.pop()


class PythonDeclarationExtractor:
    """Extracts function, class, and method declarations from Python source code."""

    def extract(self, source_code: str, file_path: str = "") -> FileDeclarationsResult:
        if not source_code or not source_code.strip():
            return FileDeclarationsResult(file_path=file_path, declarations=())

        lines = source_code.splitlines()
        try:
            tree = ast.parse(source_code)
        except SyntaxError as err:
            logger.warning("Python AST parse failed in %s: %s", file_path, err)
            return FileDeclarationsResult(
                file_path=file_path,
                declarations=(),
                syntax_error=str(err),
            )

        visitor = _PythonDeclarationVisitor(file_path=file_path, source_lines=lines)
        visitor.visit(tree)

        # Sort deterministically by (start_line, end_line, qualified_name)
        sorted_decls = tuple(
            sorted(
                visitor.declarations,
                key=lambda d: (d.start_line, d.end_line, d.qualified_name),
            )
        )
        return FileDeclarationsResult(file_path=file_path, declarations=sorted_decls)


# ---------------------------------------------------------------------------
# JavaScript & TypeScript Declaration Extractor (Lexical Scanner)
# ---------------------------------------------------------------------------


class JsTsDeclarationExtractor:
    """
    Deterministic lexical extractor for JavaScript and TypeScript functions, classes,
    methods, constructors, interfaces, type aliases, and enums.
    """

    _STRING_OR_COMMENT_RE = re.compile(
        r"//[^\r\n]*|"  # single-line comment
        r"/\*[\s\S]*?\*/|"  # multi-line comment
        r"'(?:\\.|[^'\\])*'|"  # single-quoted string
        r'"(?:\\.|[^"\\])*"|'  # double-quoted string
        r"`(?:\\.|[^`\\])*`"  # template literal
    )

    def extract(self, source_code: str, file_path: str = "") -> FileDeclarationsResult:
        if not source_code or not source_code.strip():
            return FileDeclarationsResult(file_path=file_path, declarations=())

        lines = source_code.splitlines(keepends=True)
        line_offsets = [0]
        for line in lines:
            line_offsets.append(line_offsets[-1] + len(line))

        def get_line_num(char_offset: int) -> int:
            lo, hi = 0, len(line_offsets) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if line_offsets[mid] <= char_offset:
                    lo = mid
                else:
                    hi = mid - 1
            return lo + 1

        # Mask strings and comments so braces and keywords inside them are ignored
        masked_chars = list(source_code)
        for m in self._STRING_OR_COMMENT_RE.finditer(source_code):
            s_start, s_end = m.span()
            for idx in range(s_start, s_end):
                if masked_chars[idx] not in ("\r", "\n"):
                    masked_chars[idx] = " "

        masked_code = "".join(masked_chars)

        declarations: list[ExtractedDeclaration] = []

        # Find matching closing brace for a block starting at open_brace_idx
        def find_closing_brace(open_brace_idx: int) -> int:
            depth = 0
            for idx in range(open_brace_idx, len(masked_code)):
                char = masked_code[idx]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        return idx
            return len(masked_code) - 1

        # Helper to parse TS parameter strings
        def parse_param_string(param_str: str) -> tuple[ParameterInfo, ...]:
            clean = " ".join(param_str.split()).strip()
            if not clean:
                return ()

            # Naive token splitter balancing (), <>, and {}
            params: list[ParameterInfo] = []
            curr: list[str] = []
            depth = 0
            for ch in clean:
                if ch in "([{<":
                    depth += 1
                    curr.append(ch)
                elif ch in ")]}>":
                    depth -= 1
                    curr.append(ch)
                elif ch == "," and depth == 0:
                    param_token = "".join(curr).strip()
                    if param_token:
                        params.append(_parse_single_param(param_token))
                    curr = []
                else:
                    curr.append(ch)

            param_token = "".join(curr).strip()
            if param_token:
                params.append(_parse_single_param(param_token))
            return tuple(params)

        def _parse_single_param(token: str) -> ParameterInfo:
            # Strip visibility modifiers like 'public', 'private', 'readonly'
            clean_tok = re.sub(
                r"^(?:public|private|protected|readonly)\s+",
                "",
                token.strip(),
            )
            has_default = "=" in clean_tok
            name_and_type = clean_tok.split("=")[0].strip()

            if ":" in name_and_type:
                parts = name_and_type.split(":", 1)
                p_name = parts[0].strip().lstrip("?")
                p_type = parts[1].strip()
            else:
                p_name = name_and_type.strip().lstrip("?")
                p_type = None

            return ParameterInfo(name=p_name, type_annotation=p_type, has_default=has_default)

        # 1. Match Classes: class Name [extends Base] { ... }
        class_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?"
            r"(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)"
            r"(?:\s+extends\s+[A-Za-z_$][\w$.]*)?"
            r"(?:\s+implements\s+[A-Za-z_$,\s]*)?\s*\{"
        )

        for match in class_pattern.finditer(masked_code):
            cls_name = match.group(1)
            header_start = match.start(1)
            brace_idx = masked_code.find("{", match.end(1))
            if brace_idx == -1:
                continue

            cls_start_line = get_line_num(header_start)
            cls_end_idx = find_closing_brace(brace_idx)
            cls_end_line = get_line_num(cls_end_idx)

            cls_decl_id = f"{file_path}::{cls_name}::class::{cls_start_line}"
            declarations.append(
                ExtractedDeclaration(
                    declaration_id=cls_decl_id,
                    name=cls_name,
                    qualified_name=cls_name,
                    declaration_type="class",
                    file_path=file_path,
                    start_line=cls_start_line,
                    end_line=cls_end_line,
                    parent_name=None,
                    visibility="public",
                    parameters=(),
                    return_type=None,
                    decorators=(),
                )
            )

            # Scan methods inside class body
            class_body = masked_code[brace_idx + 1 : cls_end_idx]
            # Match class methods: [modifiers] name(...) [: returnType] {
            method_pattern = re.compile(
                r"(?:^|[\r\n;])\s*"
                r"((?:(?:public|private|protected|static|readonly|async|override|abstract|get|set)\s+)*)"
                r"\*?([A-Za-z_$#][\w$]*)\s*"
                r"\(([^)]*)\)\s*(?::\s*([^{;]+))?\s*\{"
            )

            for m_match in method_pattern.finditer(class_body):
                mods = m_match.group(1) or ""
                m_name = m_match.group(2)
                p_str = m_match.group(3) or ""
                ret_str = m_match.group(4)

                if m_name in {"if", "for", "while", "switch", "catch"}:
                    continue

                abs_header_start = brace_idx + 1 + m_match.start(2)
                m_brace_idx = masked_code.find("{", abs_header_start)
                if m_brace_idx == -1:
                    continue

                m_start_line = get_line_num(abs_header_start)
                m_end_idx = find_closing_brace(m_brace_idx)
                m_end_line = get_line_num(m_end_idx)

                # Determine method type & visibility
                if m_name == "constructor":
                    m_type = "constructor"
                elif "get " in mods:
                    m_type = "getter"
                elif "set " in mods:
                    m_type = "setter"
                elif "async " in mods:
                    m_type = "async_method"
                else:
                    m_type = "method"

                if m_name.startswith("#") or "private " in mods:
                    m_vis = "private"
                elif "protected " in mods:
                    m_vis = "protected"
                else:
                    m_vis = "public"

                q_name = f"{cls_name}.{m_name}"
                m_decl_id = f"{file_path}::{q_name}::{m_type}::{m_start_line}"

                declarations.append(
                    ExtractedDeclaration(
                        declaration_id=m_decl_id,
                        name=m_name,
                        qualified_name=q_name,
                        declaration_type=m_type,
                        file_path=file_path,
                        start_line=m_start_line,
                        end_line=m_end_line,
                        parent_name=cls_name,
                        visibility=m_vis,
                        parameters=parse_param_string(p_str),
                        return_type=ret_str.strip() if ret_str else None,
                        decorators=(),
                    )
                )

        # 2. Match Top-Level & Exported Functions: function name(...) { ... }
        fn_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?"
            r"(async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*"
            r"\(([^)]*)\)\s*(?::\s*([^{;]+))?\s*\{"
        )
        for match in fn_pattern.finditer(masked_code):
            is_async = bool(match.group(1))
            fn_name = match.group(2)
            p_str = match.group(3) or ""
            ret_str = match.group(4)

            header_start = match.start(2)
            brace_idx = masked_code.find("{", match.end(2))
            if brace_idx == -1:
                continue

            fn_start_line = get_line_num(header_start)
            fn_end_idx = find_closing_brace(brace_idx)
            fn_end_line = get_line_num(fn_end_idx)

            fn_type = "async_function" if is_async else "function"
            fn_decl_id = f"{file_path}::{fn_name}::{fn_type}::{fn_start_line}"

            declarations.append(
                ExtractedDeclaration(
                    declaration_id=fn_decl_id,
                    name=fn_name,
                    qualified_name=fn_name,
                    declaration_type=fn_type,
                    file_path=file_path,
                    start_line=fn_start_line,
                    end_line=fn_end_line,
                    parent_name=None,
                    visibility="public",
                    parameters=parse_param_string(p_str),
                    return_type=ret_str.strip() if ret_str else None,
                    decorators=(),
                )
            )

        # 3. Match Arrow Functions Assigned to Constants: const name = (...) => { ... }
        arrow_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*"
            r"(?::\s*[^=]+)?=\s*(async\s+)?\(([^)]*)\)\s*"
            r"(?::\s*([^={]+?))?\s*=>\s*\{"
        )
        for match in arrow_pattern.finditer(masked_code):
            fn_name = match.group(1)
            is_async = bool(match.group(2))
            p_str = match.group(3) or ""
            ret_str = match.group(4)

            header_start = match.start(1)
            brace_idx = masked_code.find("{", match.end(1))
            if brace_idx == -1:
                continue

            fn_start_line = get_line_num(header_start)
            fn_end_idx = find_closing_brace(brace_idx)
            fn_end_line = get_line_num(fn_end_idx)

            decl_type = "arrow_function"
            decl_id = f"{file_path}::{fn_name}::{decl_type}::{fn_start_line}"

            declarations.append(
                ExtractedDeclaration(
                    declaration_id=decl_id,
                    name=fn_name,
                    qualified_name=fn_name,
                    declaration_type=decl_type,
                    file_path=file_path,
                    start_line=fn_start_line,
                    end_line=fn_end_line,
                    parent_name=None,
                    visibility="public",
                    parameters=parse_param_string(p_str),
                    return_type=ret_str.strip() if ret_str else None,
                    decorators=(),
                )
            )

        # 4. Match Function Expressions Assigned to Constants: const name = function(...) { ... }
        fn_expr_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*"
            r"(?::\s*[^=]+)?=\s*(async\s+)?function\s*\*?\s*\(([^)]*)\)\s*"
            r"(?::\s*([^{;]+))?\s*\{"
        )
        for match in fn_expr_pattern.finditer(masked_code):
            fn_name = match.group(1)
            is_async = bool(match.group(2))
            p_str = match.group(3) or ""
            ret_str = match.group(4)

            header_start = match.start(1)
            brace_idx = masked_code.find("{", match.end(1))
            if brace_idx == -1:
                continue

            fn_start_line = get_line_num(header_start)
            fn_end_idx = find_closing_brace(brace_idx)
            fn_end_line = get_line_num(fn_end_idx)

            decl_type = "async_function" if is_async else "function"
            decl_id = f"{file_path}::{fn_name}::{decl_type}::{fn_start_line}"

            declarations.append(
                ExtractedDeclaration(
                    declaration_id=decl_id,
                    name=fn_name,
                    qualified_name=fn_name,
                    declaration_type=decl_type,
                    file_path=file_path,
                    start_line=fn_start_line,
                    end_line=fn_end_line,
                    parent_name=None,
                    visibility="public",
                    parameters=parse_param_string(p_str),
                    return_type=ret_str.strip() if ret_str else None,
                    decorators=(),
                )
            )

        # 4. Match TypeScript Interfaces: interface Name { ... }
        iface_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:export\s+)?(?:declare\s+)?interface\s+([A-Za-z_$][\w$]*)"
            r"(?:\s+extends\s+[A-Za-z_$,\s]*)?\s*\{"
        )
        for match in iface_pattern.finditer(masked_code):
            iface_name = match.group(1)
            header_start = match.start(1)
            brace_idx = masked_code.find("{", match.end(1))
            if brace_idx == -1:
                continue

            start_line = get_line_num(header_start)
            end_idx = find_closing_brace(brace_idx)
            end_line = get_line_num(end_idx)
            decl_id = f"{file_path}::{iface_name}::interface::{start_line}"

            declarations.append(
                ExtractedDeclaration(
                    declaration_id=decl_id,
                    name=iface_name,
                    qualified_name=iface_name,
                    declaration_type="interface",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    parent_name=None,
                    visibility="public",
                    parameters=(),
                    return_type=None,
                    decorators=(),
                )
            )

        # 5. Match TypeScript Type Aliases: type Name = ...;
        type_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:export\s+)?(?:declare\s+)?type\s+([A-Za-z_$][\w$]*)\s*"
            r"(?:<[^>=]*>)?\s*="
        )
        for match in type_pattern.finditer(masked_code):
            type_name = match.group(1)
            header_start = match.start(1)
            start_line = get_line_num(header_start)

            # Find ending semicolon or newline
            semi_idx = masked_code.find(";", header_start)
            if semi_idx != -1 and semi_idx - header_start < 500:
                end_line = get_line_num(semi_idx)
            else:
                end_line = start_line

            decl_id = f"{file_path}::{type_name}::type_alias::{start_line}"
            declarations.append(
                ExtractedDeclaration(
                    declaration_id=decl_id,
                    name=type_name,
                    qualified_name=type_name,
                    declaration_type="type_alias",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    parent_name=None,
                    visibility="public",
                    parameters=(),
                    return_type=None,
                    decorators=(),
                )
            )

        # 6. Match TypeScript Enums: enum Name { ... }
        enum_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:export\s+)?(?:declare\s+)?(?:const\s+)?enum\s+([A-Za-z_$][\w$]*)\s*\{"
        )
        for match in enum_pattern.finditer(masked_code):
            enum_name = match.group(1)
            header_start = match.start(1)
            brace_idx = masked_code.find("{", match.end(1))
            if brace_idx == -1:
                continue

            start_line = get_line_num(header_start)
            end_idx = find_closing_brace(brace_idx)
            end_line = get_line_num(end_idx)
            decl_id = f"{file_path}::{enum_name}::enum::{start_line}"

            declarations.append(
                ExtractedDeclaration(
                    declaration_id=decl_id,
                    name=enum_name,
                    qualified_name=enum_name,
                    declaration_type="enum",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    parent_name=None,
                    visibility="public",
                    parameters=(),
                    return_type=None,
                    decorators=(),
                )
            )

        # Sort deterministically
        sorted_decls = tuple(
            sorted(
                declarations,
                key=lambda d: (d.start_line, d.end_line, d.qualified_name),
            )
        )
        return FileDeclarationsResult(file_path=file_path, declarations=sorted_decls)


# ---------------------------------------------------------------------------
# Unified Declaration Extractor
# ---------------------------------------------------------------------------


class DeclarationExtractor:
    """Dispatches extraction to Python or JS/TS extractor based on file extension."""

    def __init__(self) -> None:
        self.py_extractor = PythonDeclarationExtractor()
        self.js_extractor = JsTsDeclarationExtractor()

    def extract(self, source_code: str, file_path: str) -> FileDeclarationsResult:
        norm = file_path.replace("\\", "/").lower()
        ext = posixpath.splitext(norm)[1]

        if ext == ".py":
            return self.py_extractor.extract(source_code, file_path)
        if ext in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"}:
            return self.js_extractor.extract(source_code, file_path)

        return FileDeclarationsResult(file_path=file_path, declarations=())
