from __future__ import annotations

import ast
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractedImport:
    """Represents a single syntactic import declaration extracted from source code."""

    source_file: str
    start_line: int
    end_line: int
    raw_statement: str
    module_name: str | None
    symbol_name: str | None
    alias: str | None
    import_kind: str  # "import" | "import_from" | "future"
    relative_level: int  # 0 for absolute, 1 for '.', 2 for '..', etc.
    is_type_only: bool = False
    enclosing_scope: str = "module"  # module, function, class, conditional, try_except


@dataclass(frozen=True)
class PythonExtractionResult:
    """Result of extracting imports from a Python source file."""

    imports: tuple[ExtractedImport, ...]
    syntax_error: str | None = None


class _ImportVisitor(ast.NodeVisitor):
    def __init__(self, source_lines: list[str], file_path: str) -> None:
        self.source_lines = source_lines
        self.file_path = file_path
        self.extracted: list[ExtractedImport] = []
        self._scope_stack: list[str] = ["module"]
        self._type_checking_depth = 0

    def _get_raw_statement(self, start_line: int, end_line: int) -> str:
        if not self.source_lines:
            return ""
        lo = max(0, start_line - 1)
        hi = min(len(self.source_lines), end_line)
        return "\n".join(self.source_lines[lo:hi]).strip()

    def _current_scope(self) -> str:
        for scope in reversed(self._scope_stack):
            if scope != "module":
                return scope
        return "module"

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scope_stack.append("function")
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scope_stack.append("function")
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope_stack.append("class")
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_If(self, node: ast.If) -> None:
        is_type_checking = self._is_type_checking_guard(node.test)
        if is_type_checking:
            self._type_checking_depth += 1

        self._scope_stack.append("conditional")
        self.generic_visit(node)
        self._scope_stack.pop()

        if is_type_checking:
            self._type_checking_depth -= 1

    def visit_Try(self, node: ast.Try) -> None:
        self._scope_stack.append("try_except")
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        start_line = node.lineno
        end_line = getattr(node, "end_lineno", start_line) or start_line
        raw_stmt = self._get_raw_statement(start_line, end_line)
        scope = self._current_scope()
        is_type_only = self._type_checking_depth > 0

        for alias in node.names:
            self.extracted.append(
                ExtractedImport(
                    source_file=self.file_path,
                    start_line=start_line,
                    end_line=end_line,
                    raw_statement=raw_stmt,
                    module_name=alias.name,
                    symbol_name=None,
                    alias=alias.asname,
                    import_kind="import",
                    relative_level=0,
                    is_type_only=is_type_only,
                    enclosing_scope=scope,
                )
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        start_line = node.lineno
        end_line = getattr(node, "end_lineno", start_line) or start_line
        raw_stmt = self._get_raw_statement(start_line, end_line)
        scope = self._current_scope()
        is_type_only = self._type_checking_depth > 0

        module_name = node.module
        relative_level = node.level or 0
        import_kind = "future" if module_name == "__future__" else "import_from"

        for alias in node.names:
            self.extracted.append(
                ExtractedImport(
                    source_file=self.file_path,
                    start_line=start_line,
                    end_line=end_line,
                    raw_statement=raw_stmt,
                    module_name=module_name,
                    symbol_name=alias.name,
                    alias=alias.asname,
                    import_kind=import_kind,
                    relative_level=relative_level,
                    is_type_only=is_type_only,
                    enclosing_scope=scope,
                )
            )

    @staticmethod
    def _is_type_checking_guard(test_node: ast.AST) -> bool:
        """Detect `if TYPE_CHECKING:` or `if typing.TYPE_CHECKING:`."""
        if isinstance(test_node, ast.Name) and test_node.id == "TYPE_CHECKING":
            return True
        if isinstance(test_node, ast.Attribute) and test_node.attr == "TYPE_CHECKING":
            return True
        return False


class PythonImportExtractor:
    """Extracts deterministic syntactic imports from Python source code using `ast`."""

    def extract(self, source_code: str, file_path: str = "") -> PythonExtractionResult:
        if not source_code or not source_code.strip():
            return PythonExtractionResult(imports=())

        lines = source_code.splitlines()

        try:
            tree = ast.parse(source_code, filename=file_path or "<string>")
        except SyntaxError as exc:
            logger.warning(
                "Python AST syntax error in %s (line %s): %s",
                file_path or "<string>",
                exc.lineno,
                exc.msg,
            )
            return PythonExtractionResult(
                imports=(),
                syntax_error=f"SyntaxError at line {exc.lineno}: {exc.msg}",
            )

        visitor = _ImportVisitor(lines, file_path)
        visitor.visit(tree)

        # Deterministic sorting: by start line, then by declaration index
        # We preserve exact source declaration order for items within the same statement
        sorted_imports = sorted(
            visitor.extracted,
            key=lambda x: (
                x.start_line,
                x.end_line,
            ),
        )

        return PythonExtractionResult(imports=tuple(sorted_imports))
