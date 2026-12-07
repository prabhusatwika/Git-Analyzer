from __future__ import annotations

import ast
import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.declaration_extractor import ExtractedDeclaration

logger = logging.getLogger(__name__)

# Patterns for sensitive variables and parameters
SENSITIVE_IDENTIFIER_PATTERN = re.compile(
    r"(?i)(password|passwd|secret|token|api_key|apikey|private_key|auth_token|"
    r"access_token|refresh_token|credential|ssn|credit_card)"
)

# Patterns for command injection sinks
COMMAND_EXEC_FUNCTIONS = {
    "system",
    "popen",
    "spawn",
    "exec",
    "execSync",
    "spawnSync",
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
    "os.system",
    "os.popen",
    "child_process.exec",
    "child_process.spawn",
}

# Secret sanitization pattern
SECRET_VALUE_PATTERN = re.compile(
    r"(?i)(password|secret|token|key|credential)\s*[:=]\s*['\"]([^'\"]+)['\"]"
)


def sanitize_evidence_secrets(evidence: str) -> str:
    """Masks secret values in evidence strings to prevent credential leakage."""
    if not evidence:
        return ""
    return SECRET_VALUE_PATTERN.sub(r"\1=***REDACTED***", evidence)


def _compute_hash_id(*parts: str) -> str:
    h = hashlib.sha256("::".join(parts).encode("utf-8")).hexdigest()
    return h[:16]


@dataclass(frozen=True)
class EntryPoint:
    """Represents an application entry point (API route, CLI, background task, event)."""

    entry_point_id: str
    name: str
    entry_type: str  # api_route, cli, background_job, event_handler, scheduled_task
    file_path: str
    line_number: int
    handler_declaration_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    evidence: str = ""


@dataclass(frozen=True)
class FunctionCallEdge:
    """Represents a static function/method invocation edge between caller and callee."""

    call_id: str
    caller_file: str
    caller_name: str
    callee_name: str
    callee_file: str | None = None
    line_number: int = 1
    is_external: bool = False
    is_dynamic: bool = False
    confidence: float = 1.0
    evidence: str = ""


@dataclass(frozen=True)
class DataSource:
    """Represents an origin of data flowing into the application."""

    source_id: str
    source_type: str  # http_param, http_body, database_read, env_var, file_read, external_api
    name: str
    file_path: str
    line_number: int
    details: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    evidence: str = ""


@dataclass(frozen=True)
class DataSink:
    """Represents a destination or execution point where data is consumed or dispatched."""

    sink_id: str
    sink_type: str  # db_write, http_response, external_api, file_write, logging, command_exec
    name: str
    file_path: str
    line_number: int
    details: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    evidence: str = ""


@dataclass(frozen=True)
class DataFlowTrace:
    """Represents an analyzed path tracing data movement from source to sink."""

    flow_id: str
    source: DataSource
    sink: DataSink
    is_sensitive: bool = False
    sensitivity_category: str | None = None  # credential, token, pii, secret
    transformations: tuple[str, ...] = field(default_factory=tuple)
    call_path: tuple[str, ...] = field(default_factory=tuple)
    risk_level: str = "info"  # critical, high, medium, low, info
    confidence: float = 1.0
    evidence: str = ""


@dataclass(frozen=True)
class ExecutionFlowDiagnostic:
    """Represents security diagnostics, injection risks, or static analysis limitations."""

    diagnostic_id: str
    category: str  # command_injection_risk, sensitive_data_exposure, unresolved_dynamic_dispatch
    severity: str  # critical, high, medium, low, info
    message: str
    file_path: str
    line_number: int
    evidence: str = ""


@dataclass(frozen=True)
class ClientRequestEvidence:
    """A statically observed outbound HTTP request call site."""

    request_id: str
    repository_id: str
    source_file: str
    line_number: int
    enclosing_function: str | None
    client: str
    http_method: str | None
    method_resolution_status: str
    raw_url_expression: str
    resolved_url: str | None
    resolution_status: str
    evidence: str = ""
    path_template: str | None = None
    path_template_resolution_status: str = "unresolved"
    dynamic_path_segments: tuple[int, ...] = field(default_factory=tuple)
    origin: str | None = None


def _mask_javascript_comments_and_strings(source: str) -> str:
    """Mask comments and quoted text while preserving source offsets/newlines."""
    chars = list(source)
    i = 0
    while i < len(source):
        if source.startswith("//", i):
            end = source.find("\n", i)
            end = len(source) if end < 0 else end
            for pos in range(i, end):
                chars[pos] = " "
            i = end
            continue
        if source.startswith("/*", i):
            end = source.find("*/", i + 2)
            end = len(source) if end < 0 else end + 2
            for pos in range(i, end):
                if chars[pos] not in "\r\n":
                    chars[pos] = " "
            i = end
            continue
        if source[i] in "'\"`":
            quote = source[i]
            start = i
            i += 1
            while i < len(source):
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                i += 1
            for pos in range(start, min(i, len(source))):
                if chars[pos] not in "\r\n":
                    chars[pos] = " "
            continue
        i += 1
    return "".join(chars)


def _split_javascript_top_level(expression: str, delimiter: str = ",") -> list[str]:
    parts: list[str] = []
    start = 0
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    i = 0
    matching = {")": "(", "]": "[", "}": "{"}
    while i < len(expression):
        char = expression[i]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif expression.startswith("//", i):
            end = expression.find("\n", i)
            i = len(expression) if end < 0 else end
            continue
        elif expression.startswith("/*", i):
            end = expression.find("*/", i + 2)
            i = len(expression) if end < 0 else end + 2
            continue
        elif char in "'\"`":
            quote = char
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if stack and stack[-1] == matching[char]:
                stack.pop()
        elif char == delimiter and not stack:
            parts.append(expression[start:i].strip())
            start = i + 1
        i += 1
    parts.append(expression[start:].strip())
    return parts


def _extract_call_arguments(source: str, open_paren: int) -> tuple[list[str], int] | None:
    depth = 0
    quote: str | None = None
    escaped = False
    i = open_paren
    while i < len(source):
        char = source[i]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif source.startswith("//", i):
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
            continue
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            i = len(source) if end < 0 else end + 2
            continue
        elif char in "'\"`":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return _split_javascript_top_level(source[open_paren + 1 : i]), i
        i += 1
    return None


def _javascript_object_properties(expression: str) -> dict[str, str] | None:
    value = expression.strip()
    if not (value.startswith("{") and value.endswith("}")):
        return None
    properties: dict[str, str] = {}
    for part in _split_javascript_top_level(value[1:-1]):
        pair = _split_javascript_top_level(part, delimiter=":")
        if len(pair) == 2:
            key = pair[0].strip().strip("'\"` ")
            if re.fullmatch(r"[A-Za-z_$][\w$]*", key):
                properties[key] = pair[1].strip()
    return properties


def _resolve_literal_url(expression: str) -> str | None:
    value = expression.strip()
    if len(value) < 2 or value[0] not in "'\"`" or value[-1] != value[0]:
        return None
    content = value[1:-1]
    if "\\" in content or (value[0] == "`" and "${" in content):
        return None
    return content


def normalize_url_origin(url: str) -> str | None:
    """Return a canonical static HTTP(S) origin, never inferring one from a path."""
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return None
        if parsed.username or parsed.password:
            return None
        scheme = parsed.scheme.lower()
        hostname = parsed.hostname.lower()
        port = parsed.port
    except ValueError:
        return None
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        return f"{scheme}://{hostname}"
    return f"{scheme}://{hostname}:{port}"


def _extract_client_url_structure(
    expression: str,
) -> tuple[str | None, tuple[int, ...], str | None]:
    """Resolve only the URL path shape; interpolation values remain unknown."""
    literal_url = _resolve_literal_url(expression)
    if literal_url is not None:
        try:
            parsed = urlsplit(literal_url)
        except ValueError:
            return None, (), None
        if not parsed.path.startswith("/") or parsed.path.startswith("//"):
            return None, (), normalize_url_origin(literal_url)
        if parsed.path in {"<dynamic>", ""}:
            return None, (), normalize_url_origin(literal_url)
        path_segments = parsed.path.strip("/").split("/")
        if any(re.fullmatch(r"\{[^{}]+\}", segment) for segment in path_segments):
            # Braces in a quoted URL are literal characters, not JS substitutions.
            dynamic_segments: tuple[int, ...] = ()
        else:
            dynamic_segments = ()
        return parsed.path, dynamic_segments, normalize_url_origin(literal_url)

    raw = expression.strip()
    if len(raw) < 2 or raw[0] != "`" or raw[-1] != "`":
        return None, (), None
    template = raw[1:-1]
    interpolation = re.compile(r"\$\{([^{}]+)\}")
    matches = list(interpolation.finditer(template))
    if not matches:
        return None, (), None

    replacements: list[str] = []
    cursor = 0
    for index, match in enumerate(matches):
        expression_text = match.group(1).strip()
        if not re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", expression_text):
            return None, (), None
        replacements.append(template[cursor : match.start()])
        replacements.append(f"__CLIENT_DYNAMIC_{index}__")
        cursor = match.end()
    replacements.append(template[cursor:])
    substituted = "".join(replacements)
    try:
        parsed = urlsplit(substituted)
    except ValueError:
        return None, (), None

    origin = normalize_url_origin(substituted)
    if not parsed.path.startswith("/") or parsed.path.startswith("//"):
        return None, (), origin
    segments = parsed.path.strip("/").split("/")
    dynamic_indexes: list[int] = []
    for segment_index, segment in enumerate(segments):
        if re.fullmatch(r"__CLIENT_DYNAMIC_\d+__", segment):
            dynamic_indexes.append(segment_index)
        elif "__CLIENT_DYNAMIC_" in segment:
            return None, (), origin
    if re.search(r"__CLIENT_DYNAMIC_\d+__", parsed.scheme) or re.search(
        r"__CLIENT_DYNAMIC_\d+__", parsed.netloc
    ):
        return None, (), None
    path_template = re.sub(
        r"__CLIENT_DYNAMIC_\d+__", "{dynamic}", parsed.path
    )
    return path_template, tuple(dynamic_indexes), origin


class ClientRequestExtractor:
    """Extract a bounded set of direct fetch/Axios call expressions."""

    _CALL_PATTERN = re.compile(
        r"(?<![\w$.])(?:fetch\s*\(|axios(?:\.([A-Za-z_$][\w$]*))?\s*\()",
        re.IGNORECASE,
    )
    _HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options"}
    _AXIOS_NON_REQUEST_MEMBERS = {
        "create", "isCancel", "all", "spread", "cancelToken", "defaults", "interceptors"
    }

    def extract(
        self,
        source_code: str,
        file_path: str,
        repository_id: str,
        declarations: list[ExtractedDeclaration] | tuple[ExtractedDeclaration, ...] = (),
    ) -> list[ClientRequestEvidence]:
        if not source_code.strip():
            return []

        masked = _mask_javascript_comments_and_strings(source_code)
        declaration_candidates = [
            declaration
            for declaration in declarations
            if declaration.file_path.replace("\\", "/").lower()
            == file_path.replace("\\", "/").lower()
        ]
        function_spans = self._function_spans(source_code, file_path)
        requests: list[ClientRequestEvidence] = []
        seen_spans: set[tuple[int, int]] = set()

        for match in self._CALL_PATTERN.finditer(masked):
            start = match.start()
            opening = match.end() - 1
            parsed = _extract_call_arguments(source_code, opening)
            if parsed is None:
                continue
            arguments, close = parsed
            if (start, close) in seen_spans:
                continue
            seen_spans.add((start, close))

            prefix = masked[start : opening].strip().lower()
            method_helper = match.group(1)
            is_fetch = prefix == "fetch"
            client = "fetch" if is_fetch else "axios"
            raw_url = ""
            method: str | None = None
            method_status = "unresolved"

            if is_fetch:
                if arguments:
                    raw_url = arguments[0]
                if len(arguments) == 1:
                    method, method_status = "GET", "resolved_default"
                elif len(arguments) > 1:
                    if _javascript_object_properties(arguments[1]) is not None:
                        method, method_status = self._resolve_object_method(arguments[1])
            elif method_helper and method_helper.lower() != "request":
                member = method_helper.lower()
                if member in self._AXIOS_NON_REQUEST_MEMBERS:
                    continue
                method = member.upper() if member in self._HTTP_METHODS else None
                method_status = "resolved" if method else "unresolved"
                raw_url = arguments[0] if arguments else ""
            elif arguments:
                # Axios config-object form, with the library's GET default when
                # a literal config omits `method`.
                properties = _javascript_object_properties(arguments[0])
                if properties is not None:
                    raw_url = properties.get("url", "")
                    method, method_status = self._resolve_object_method(arguments[0])
                else:
                    raw_url = arguments[0]
                    if len(arguments) == 1:
                        method, method_status = "GET", "resolved_default"
                    else:
                        if _javascript_object_properties(arguments[1]) is not None:
                            method, method_status = self._resolve_object_method(arguments[1])

            resolved_url = _resolve_literal_url(raw_url) if raw_url else None
            path_template, dynamic_path_segments, origin = (
                _extract_client_url_structure(raw_url) if raw_url else (None, (), None)
            )
            line_number = source_code.count("\n", 0, start) + 1
            enclosing = [
                declaration
                for declaration in declaration_candidates
                if declaration.start_line <= line_number <= declaration.end_line
            ]
            enclosing.sort(
                key=lambda declaration: (
                    declaration.end_line - declaration.start_line,
                    declaration.start_line,
                    declaration.name,
                )
            )
            containing_functions = [
                function
                for function in function_spans
                if function[0] <= start < function[1]
            ]
            if containing_functions:
                enclosing_name = min(containing_functions, key=lambda item: item[1] - item[0])[2]
            else:
                enclosing_name = enclosing[0].qualified_name if enclosing else None
            request_text = source_code[start : close + 1]
            requests.append(
                ClientRequestEvidence(
                    request_id=_compute_hash_id(
                        repository_id,
                        file_path,
                        str(start),
                        client,
                        raw_url,
                    ),
                    repository_id=str(repository_id),
                    source_file=file_path.replace("\\", "/").lstrip("/"),
                    line_number=line_number,
                    enclosing_function=enclosing_name,
                    client=client,
                    http_method=method,
                    method_resolution_status=method_status,
                    raw_url_expression=raw_url,
                    resolved_url=resolved_url,
                    resolution_status="resolved" if resolved_url is not None else "unresolved",
                    evidence=sanitize_evidence_secrets(request_text),
                    path_template=path_template,
                    path_template_resolution_status=(
                        "resolved" if path_template is not None else "unresolved"
                    ),
                    dynamic_path_segments=dynamic_path_segments,
                    origin=origin,
                )
            )
        return requests

    @classmethod
    def _resolve_method_literal(cls, expression: str) -> str | None:
        value = _resolve_literal_url(expression)
        if value and re.fullmatch(r"[A-Za-z]+", value.strip()):
            method = value.strip().upper()
            return method if method.lower() in cls._HTTP_METHODS else None
        return None

    @classmethod
    def _resolve_object_method(cls, expression: str) -> tuple[str | None, str]:
        properties = _javascript_object_properties(expression)
        if properties is None:
            return None, "unresolved"
        parts = _split_javascript_top_level(expression.strip()[1:-1])
        method_index = next(
            (
                index
                for index, part in enumerate(parts)
                if re.match(r"\s*(?:['\"]method['\"]|method)\s*:", part)
            ),
            None,
        )
        if method_index is None:
            if any(part.strip() == "method" or part.startswith("...") for part in parts):
                return None, "unresolved"
            return "GET", "resolved_default"
        if any(part.startswith("...") for part in parts[method_index + 1 :]):
            return None, "unresolved"
        method = cls._resolve_method_literal(properties.get("method", ""))
        return (method, "resolved") if method else (None, "unresolved")

    @staticmethod
    def _function_spans(source: str, file_path: str) -> list[tuple[int, int, str]]:
        masked = _mask_javascript_comments_and_strings(source)
        spans: list[tuple[int, int, str]] = []
        patterns = (
            re.compile(r"\b(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\("),
            re.compile(
                r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*"
                r"(?:async\s*)?(?:\([^;\n]*?\)|[A-Za-z_$][\w$]*)\s*=>\s*\{"
            ),
        )
        for pattern in patterns:
            for match in pattern.finditer(masked):
                if "function" in pattern.pattern:
                    open_paren = masked.find("(", match.start(), match.end())
                    parsed = _extract_call_arguments(source, open_paren)
                    if parsed is None:
                        continue
                    _, signature_end = parsed
                    open_brace = masked.find("{", signature_end + 1)
                else:
                    open_brace = masked.find("{", match.end() - 1)
                if open_brace < 0:
                    continue
                close_brace = ClientRequestExtractor._matching_brace(masked, open_brace)
                if close_brace is not None:
                    spans.append((match.start(), close_brace + 1, match.group(1)))
        return spans

    @staticmethod
    def _matching_brace(masked: str, opening: int) -> int | None:
        depth = 0
        for position in range(opening, len(masked)):
            if masked[position] == "{":
                depth += 1
            elif masked[position] == "}":
                depth -= 1
                if depth == 0:
                    return position
        return None


class PythonExecutionFlowExtractor:
    """Statically extracts execution entry points, call graphs, sources, and sinks from Python."""

    def extract(
        self,
        file_path: str,
        code: str,
    ) -> tuple[
        list[EntryPoint],
        list[FunctionCallEdge],
        list[DataSource],
        list[DataSink],
        list[ExecutionFlowDiagnostic],
    ]:
        entry_points: list[EntryPoint] = []
        call_edges: list[FunctionCallEdge] = []
        sources: list[DataSource] = []
        sinks: list[DataSink] = []
        diagnostics: list[ExecutionFlowDiagnostic] = []

        try:
            tree = ast.parse(code, filename=file_path)
        except SyntaxError:
            return entry_points, call_edges, sources, sinks, diagnostics

        lines = code.splitlines()

        def get_line_snippet(line_no: int) -> str:
            if 1 <= line_no <= len(lines):
                return sanitize_evidence_secrets(lines[line_no - 1].strip())
            return ""

        current_function = "<module>"

        for node in ast.walk(tree):
            # 1. CLI Entry Points (if __name__ == "__main__")
            if isinstance(node, ast.If):
                test = node.test
                if isinstance(test, ast.Compare):
                    left = test.left
                    if isinstance(left, ast.Name) and left.id == "__name__":
                        for comp in test.comparators:
                            if isinstance(comp, ast.Constant) and comp.value == "__main__":
                                ep_id = _compute_hash_id(file_path, str(node.lineno), "cli_main")
                                entry_points.append(
                                    EntryPoint(
                                        entry_point_id=ep_id,
                                        name="__main__",
                                        entry_type="cli",
                                        file_path=file_path,
                                        line_number=node.lineno,
                                        details={"framework": "builtin_main"},
                                        evidence=get_line_snippet(node.lineno),
                                    )
                                )

            # 2. Function / Method definitions & Decorators
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                current_function = node.name

                for dec in node.decorator_list:
                    dec_name = self._get_decorator_name(dec)
                    dec_line = getattr(dec, "lineno", node.lineno)

                    # CLI: @click.command(), @app.command()
                    if any(c in dec_name.lower() for c in ("click.command", "app.command")):
                        ep_id = _compute_hash_id(file_path, str(dec_line), node.name, "cli")
                        entry_points.append(
                            EntryPoint(
                                entry_point_id=ep_id,
                                name=node.name,
                                entry_type="cli",
                                file_path=file_path,
                                line_number=dec_line,
                                details={"decorator": dec_name, "framework": "click_typer"},
                                evidence=get_line_snippet(dec_line),
                            )
                        )

                    # Background Jobs: @celery.task, @shared_task, @rq.job
                    elif any(
                        b in dec_name.lower() for b in ("celery.task", "shared_task", "rq.job")
                    ):
                        ep_id = _compute_hash_id(file_path, str(dec_line), node.name, "job")
                        entry_points.append(
                            EntryPoint(
                                entry_point_id=ep_id,
                                name=node.name,
                                entry_type="background_job",
                                file_path=file_path,
                                line_number=dec_line,
                                details={"decorator": dec_name, "framework": "celery_rq"},
                                evidence=get_line_snippet(dec_line),
                            )
                        )

                    # Event Handlers: @app.on_event("startup"|"shutdown")
                    elif "on_event" in dec_name.lower():
                        ep_id = _compute_hash_id(file_path, str(dec_line), node.name, "event")
                        entry_points.append(
                            EntryPoint(
                                entry_point_id=ep_id,
                                name=node.name,
                                entry_type="event_handler",
                                file_path=file_path,
                                line_number=dec_line,
                                details={"decorator": dec_name, "framework": "fastapi_events"},
                                evidence=get_line_snippet(dec_line),
                            )
                        )

                    # Scheduled Tasks: @scheduler.scheduled_job, @crontab
                    elif any(s in dec_name.lower() for s in ("scheduled_job", "cron")):
                        ep_id = _compute_hash_id(file_path, str(dec_line), node.name, "scheduled")
                        entry_points.append(
                            EntryPoint(
                                entry_point_id=ep_id,
                                name=node.name,
                                entry_type="scheduled_task",
                                file_path=file_path,
                                line_number=dec_line,
                                details={"decorator": dec_name, "framework": "scheduler"},
                                evidence=get_line_snippet(dec_line),
                            )
                        )

            # 3. Call Expressions (Call graph, sources, sinks)
            if isinstance(node, ast.Call):
                func_name = self._resolve_call_name(node.func)
                call_line = getattr(node, "lineno", 1)
                snippet = get_line_snippet(call_line)

                # Dynamic calls via getattr / eval
                is_dynamic = False
                if func_name in ("getattr", "eval", "exec"):
                    is_dynamic = True
                    diag_id = _compute_hash_id(file_path, str(call_line), "dynamic_call")
                    diagnostics.append(
                        ExecutionFlowDiagnostic(
                            diagnostic_id=diag_id,
                            category="unresolved_dynamic_dispatch",
                            severity="medium",
                            message=f"Dynamic dispatch or execution via '{func_name}' detected.",
                            file_path=file_path,
                            line_number=call_line,
                            evidence=snippet,
                        )
                    )

                # Record call edge
                if func_name:
                    is_external = self._is_standard_library_or_external(func_name)
                    edge_id = _compute_hash_id(
                        file_path, str(call_line), current_function, func_name
                    )
                    call_edges.append(
                        FunctionCallEdge(
                            call_id=edge_id,
                            caller_file=file_path,
                            caller_name=current_function,
                            callee_name=func_name,
                            line_number=call_line,
                            is_external=is_external,
                            is_dynamic=is_dynamic,
                            confidence=0.9 if not is_dynamic else 0.6,
                            evidence=snippet,
                        )
                    )

                # Sources identification
                source_item = self._identify_python_source(func_name, node, file_path, snippet)
                if source_item:
                    sources.append(source_item)

                # Sinks identification
                sink_item, sink_diag = self._identify_python_sink(
                    func_name, node, file_path, snippet
                )
                if sink_item:
                    sinks.append(sink_item)
                if sink_diag:
                    diagnostics.append(sink_diag)

            # 4. Attribute access as sources (e.g. os.environ, request.args, request.query_params)
            if isinstance(node, ast.Attribute):
                attr_name = self._resolve_call_name(node)
                attr_line = getattr(node, "lineno", 1)
                snippet = get_line_snippet(attr_line)

                if attr_name in (
                    "os.environ",
                    "request.query_params",
                    "request.args",
                    "request.body",
                ):
                    stype = "env_var" if "environ" in attr_name else "http_param"
                    src_id = _compute_hash_id(file_path, str(attr_line), attr_name, "attr")
                    sources.append(
                        DataSource(
                            source_id=src_id,
                            source_type=stype,
                            name=attr_name,
                            file_path=file_path,
                            line_number=attr_line,
                            details={"attribute": attr_name},
                            evidence=snippet,
                        )
                    )

        return entry_points, call_edges, sources, sinks, diagnostics

    def _get_decorator_name(self, dec: ast.AST) -> str:
        if isinstance(dec, ast.Name):
            return dec.id
        if isinstance(dec, ast.Attribute):
            return self._resolve_call_name(dec)
        if isinstance(dec, ast.Call):
            return self._get_decorator_name(dec.func)
        return ""

    def _resolve_call_name(self, expr: ast.AST) -> str:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            value_name = self._resolve_call_name(expr.value)
            return f"{value_name}.{expr.attr}" if value_name else expr.attr
        return ""

    def _is_standard_library_or_external(self, name: str) -> bool:
        stdlib_prefixes = (
            "os.",
            "sys.",
            "json.",
            "re.",
            "subprocess.",
            "logging.",
            "logger.",
            "pathlib.",
            "time.",
            "datetime.",
            "requests.",
            "httpx.",
            "urllib.",
        )
        return name.startswith(stdlib_prefixes) or name in (
            "print",
            "open",
            "len",
            "range",
            "str",
            "int",
            "dict",
            "list",
            "set",
        )

    def _identify_python_source(
        self,
        func_name: str,
        node: ast.Call,
        file_path: str,
        snippet: str,
    ) -> DataSource | None:
        line_no = getattr(node, "lineno", 1)

        # Environment variable read
        if func_name in ("os.getenv", "os.environ.get"):
            var_name = "ENV_VAR"
            if node.args and isinstance(node.args[0], ast.Constant):
                var_name = str(node.args[0].value)
            src_id = _compute_hash_id(file_path, str(line_no), "env", var_name)
            return DataSource(
                source_id=src_id,
                source_type="env_var",
                name=f"env:{var_name}",
                file_path=file_path,
                line_number=line_no,
                details={"variable": var_name},
                evidence=snippet,
            )

        # File read
        if func_name in ("open", "Path.read_text", "Path.read_bytes"):
            is_read = True
            if func_name == "open" and len(node.args) >= 2:
                mode_arg = node.args[1]
                if isinstance(mode_arg, ast.Constant) and any(
                    m in str(mode_arg.value) for m in ("w", "a", "x")
                ):
                    is_read = False
            if is_read:
                src_id = _compute_hash_id(file_path, str(line_no), "file_read")
                return DataSource(
                    source_id=src_id,
                    source_type="file_read",
                    name="file_read",
                    file_path=file_path,
                    line_number=line_no,
                    details={"function": func_name},
                    evidence=snippet,
                )

        # Database read: session.query, Model.objects.filter, etc.
        if func_name.endswith((".query", ".filter", ".all", ".first", ".get")):
            if any(term in func_name.lower() for term in ("db", "session", "objects")):
                src_id = _compute_hash_id(file_path, str(line_no), "db_read", func_name)
                return DataSource(
                    source_id=src_id,
                    source_type="database_read",
                    name=func_name,
                    file_path=file_path,
                    line_number=line_no,
                    details={"query_call": func_name},
                    evidence=snippet,
                )

        # External HTTP API GET
        if func_name in ("requests.get", "httpx.get", "client.get"):
            src_id = _compute_hash_id(file_path, str(line_no), "ext_api_get", func_name)
            return DataSource(
                source_id=src_id,
                source_type="external_api",
                name=func_name,
                file_path=file_path,
                line_number=line_no,
                details={"method": "GET", "client": func_name},
                evidence=snippet,
            )

        return None

    def _identify_python_sink(
        self,
        func_name: str,
        node: ast.Call,
        file_path: str,
        snippet: str,
    ) -> tuple[DataSink | None, ExecutionFlowDiagnostic | None]:
        line_no = getattr(node, "lineno", 1)

        # 1. Command Execution Sinks (Subprocess / os.system)
        if func_name in (
            "os.system",
            "os.popen",
            "subprocess.run",
            "subprocess.Popen",
            "subprocess.call",
        ):
            sink_id = _compute_hash_id(file_path, str(line_no), "cmd_exec", func_name)
            sink = DataSink(
                sink_id=sink_id,
                sink_type="command_exec",
                name=func_name,
                file_path=file_path,
                line_number=line_no,
                details={"command_runner": func_name},
                confidence=1.0,
                evidence=snippet,
            )

            # Check for shell=True or unquoted command injection danger
            has_shell_true = any(
                kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            )
            diag = None
            if has_shell_true or func_name == "os.system":
                diag_id = _compute_hash_id(file_path, str(line_no), "cmd_inj_risk")
                diag = ExecutionFlowDiagnostic(
                    diagnostic_id=diag_id,
                    category="command_injection_risk",
                    severity="critical",
                    message=(
                        f"Potential command injection risk detected in '{func_name}' "
                        f"with shell execution enabled."
                    ),
                    file_path=file_path,
                    line_number=line_no,
                    evidence=snippet,
                )
            return sink, diag

        # 2. Database Write Sinks: session.add, session.commit, Model.save
        if func_name.endswith((".add", ".commit", ".save", ".delete", ".create", ".bulk_create")):
            if any(term in func_name.lower() for term in ("db", "session", "objects")):
                sink_id = _compute_hash_id(file_path, str(line_no), "db_write", func_name)
                sink = DataSink(
                    sink_id=sink_id,
                    sink_type="db_write",
                    name=func_name,
                    file_path=file_path,
                    line_number=line_no,
                    details={"write_call": func_name},
                    evidence=snippet,
                )
                return sink, None

        # 3. File Write Sinks: open(..., 'w'), Path.write_text
        if func_name in ("Path.write_text", "Path.write_bytes"):
            sink_id = _compute_hash_id(file_path, str(line_no), "file_write")
            sink = DataSink(
                sink_id=sink_id,
                sink_type="file_write",
                name=func_name,
                file_path=file_path,
                line_number=line_no,
                details={"function": func_name},
                evidence=snippet,
            )
            return sink, None

        if func_name == "open" and len(node.args) >= 2:
            mode_arg = node.args[1]
            if isinstance(mode_arg, ast.Constant) and any(
                m in str(mode_arg.value) for m in ("w", "a", "x")
            ):
                sink_id = _compute_hash_id(file_path, str(line_no), "file_write")
                sink = DataSink(
                    sink_id=sink_id,
                    sink_type="file_write",
                    name="open_write",
                    file_path=file_path,
                    line_number=line_no,
                    details={"mode": str(mode_arg.value)},
                    evidence=snippet,
                )
                return sink, None

        # 4. External HTTP API POST/PUT
        if func_name in (
            "requests.post",
            "requests.put",
            "httpx.post",
            "httpx.put",
            "client.post",
        ):
            sink_id = _compute_hash_id(file_path, str(line_no), "ext_api_post", func_name)
            sink = DataSink(
                sink_id=sink_id,
                sink_type="external_api",
                name=func_name,
                file_path=file_path,
                line_number=line_no,
                details={"method": "POST", "client": func_name},
                evidence=snippet,
            )
            return sink, None

        # 5. Logging Sinks: logger.info, logging.error, print
        if (
            func_name.startswith(("logger.", "logging.", "log."))
            or func_name in ("print",)
        ):
            sink_id = _compute_hash_id(file_path, str(line_no), "logging", func_name)
            sink = DataSink(
                sink_id=sink_id,
                sink_type="logging",
                name=func_name,
                file_path=file_path,
                line_number=line_no,
                details={"logger": func_name},
                evidence=snippet,
            )
            return sink, None

        return None, None


class JsTsExecutionFlowExtractor:
    """Statically extracts execution entry points, calls, sources, and sinks from JS/TS."""

    # Regex matchers for JS/TS patterns
    CLI_PATTERNS = [
        re.compile(r"process\.argv", re.IGNORECASE),
        re.compile(r"from\s+['\"]commander['\"]", re.IGNORECASE),
        re.compile(r"from\s+['\"]yargs['\"]", re.IGNORECASE),
    ]

    JOB_PATTERNS = [
        re.compile(r"\bqueue\.add\s*\(", re.IGNORECASE),
        re.compile(r"\bagenda\.define\s*\(", re.IGNORECASE),
    ]

    EVENT_PATTERNS = [
        re.compile(r"\b(?:app|process|emitter)\.on\s*\(\s*['\"]([^'\"]+)['\"]", re.IGNORECASE),
    ]

    SCHEDULE_PATTERNS = [
        re.compile(r"\bcron\.schedule\s*\(", re.IGNORECASE),
    ]

    ENV_PATTERNS = [
        re.compile(r"process\.env\.([A-Z0-9_]+)", re.IGNORECASE),
    ]

    CMD_EXEC_PATTERNS = [
        re.compile(r"\b(?:child_process\.)?(?:exec|execSync|spawn|spawnSync)\s*\(", re.IGNORECASE),
    ]

    HTTP_SOURCE_PATTERNS = [
        re.compile(r"\breq\.(?:body|query|params|headers)\b", re.IGNORECASE),
        re.compile(r"\brequest\.(?:body|query|json\(\))\b", re.IGNORECASE),
    ]

    HTTP_SINK_PATTERNS = [
        re.compile(r"\bres\.(?:json|send|status)\s*\(", re.IGNORECASE),
        re.compile(r"\bNextResponse\.json\s*\(", re.IGNORECASE),
    ]

    LOGGING_PATTERNS = [
        re.compile(r"\bconsole\.(?:log|warn|error|info|debug)\s*\(", re.IGNORECASE),
    ]

    DB_WRITE_PATTERNS = [
        re.compile(r"\bprisma\.\w+\.(?:create|update|upsert|delete)\s*\(", re.IGNORECASE),
    ]

    DB_READ_PATTERNS = [
        re.compile(r"\bprisma\.\w+\.(?:findMany|findUnique|findFirst)\s*\(", re.IGNORECASE),
    ]

    CALL_PATTERNS = [
        re.compile(r"\b([a-zA-Z_$][a-zA-Z0-9_$]*)\s*\((.*?)\)", re.IGNORECASE),
    ]

    def extract(
        self,
        file_path: str,
        code: str,
    ) -> tuple[
        list[EntryPoint],
        list[FunctionCallEdge],
        list[DataSource],
        list[DataSink],
        list[ExecutionFlowDiagnostic],
    ]:
        entry_points: list[EntryPoint] = []
        call_edges: list[FunctionCallEdge] = []
        sources: list[DataSource] = []
        sinks: list[DataSink] = []
        diagnostics: list[ExecutionFlowDiagnostic] = []

        lines = code.splitlines()

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*")):
                continue

            snippet = sanitize_evidence_secrets(stripped)

            # CLI Shebang or CLI library
            if idx == 1 and stripped.startswith("#!/usr/bin/env node"):
                ep_id = _compute_hash_id(file_path, str(idx), "shebang_cli")
                entry_points.append(
                    EntryPoint(
                        entry_point_id=ep_id,
                        name="node_cli_script",
                        entry_type="cli",
                        file_path=file_path,
                        line_number=idx,
                        details={"runner": "node_shebang"},
                        evidence=snippet,
                    )
                )
            for pat in self.CLI_PATTERNS:
                if pat.search(stripped):
                    ep_id = _compute_hash_id(file_path, str(idx), "cli_pattern")
                    entry_points.append(
                        EntryPoint(
                            entry_point_id=ep_id,
                            name="cli_argument_handler",
                            entry_type="cli",
                            file_path=file_path,
                            line_number=idx,
                            details={"pattern": pat.pattern},
                            evidence=snippet,
                        )
                    )
                    break

            # Background Jobs
            for pat in self.JOB_PATTERNS:
                if pat.search(stripped):
                    ep_id = _compute_hash_id(file_path, str(idx), "background_job")
                    entry_points.append(
                        EntryPoint(
                            entry_point_id=ep_id,
                            name="background_job_dispatcher",
                            entry_type="background_job",
                            file_path=file_path,
                            line_number=idx,
                            details={"framework": "bullmq_agenda"},
                            evidence=snippet,
                        )
                    )
                    break

            # Event Listeners
            for pat in self.EVENT_PATTERNS:
                m = pat.search(stripped)
                if m:
                    event_name = m.group(1)
                    ep_id = _compute_hash_id(file_path, str(idx), "event", event_name)
                    entry_points.append(
                        EntryPoint(
                            entry_point_id=ep_id,
                            name=f"event:{event_name}",
                            entry_type="event_handler",
                            file_path=file_path,
                            line_number=idx,
                            details={"event": event_name},
                            evidence=snippet,
                        )
                    )
                    break

            # Scheduled tasks
            for pat in self.SCHEDULE_PATTERNS:
                if pat.search(stripped):
                    ep_id = _compute_hash_id(file_path, str(idx), "cron_schedule")
                    entry_points.append(
                        EntryPoint(
                            entry_point_id=ep_id,
                            name="scheduled_cron",
                            entry_type="scheduled_task",
                            file_path=file_path,
                            line_number=idx,
                            details={"framework": "node_cron"},
                            evidence=snippet,
                        )
                    )
                    break

            # Sources: env vars
            for pat in self.ENV_PATTERNS:
                for match in pat.finditer(stripped):
                    var_name = match.group(1)
                    src_id = _compute_hash_id(file_path, str(idx), "env", var_name)
                    sources.append(
                        DataSource(
                            source_id=src_id,
                            source_type="env_var",
                            name=f"env:{var_name}",
                            file_path=file_path,
                            line_number=idx,
                            details={"variable": var_name},
                            evidence=snippet,
                        )
                    )

            # Sources: HTTP params / body
            for pat in self.HTTP_SOURCE_PATTERNS:
                if pat.search(stripped):
                    src_id = _compute_hash_id(file_path, str(idx), "http_source")
                    sources.append(
                        DataSource(
                            source_id=src_id,
                            source_type="http_param",
                            name="request_param",
                            file_path=file_path,
                            line_number=idx,
                            details={"source": "req_object"},
                            evidence=snippet,
                        )
                    )
                    break

            # Sources: DB reads
            for pat in self.DB_READ_PATTERNS:
                if pat.search(stripped):
                    src_id = _compute_hash_id(file_path, str(idx), "db_read")
                    sources.append(
                        DataSource(
                            source_id=src_id,
                            source_type="database_read",
                            name="prisma_read",
                            file_path=file_path,
                            line_number=idx,
                            details={"orm": "prisma"},
                            evidence=snippet,
                        )
                    )
                    break

            # Sinks: Command execution
            for pat in self.CMD_EXEC_PATTERNS:
                if pat.search(stripped):
                    sink_id = _compute_hash_id(file_path, str(idx), "cmd_exec")
                    sinks.append(
                        DataSink(
                            sink_id=sink_id,
                            sink_type="command_exec",
                            name="child_process_exec",
                            file_path=file_path,
                            line_number=idx,
                            details={"runner": "child_process"},
                            confidence=1.0,
                            evidence=snippet,
                        )
                    )
                    diag_id = _compute_hash_id(file_path, str(idx), "js_cmd_inj")
                    diagnostics.append(
                        ExecutionFlowDiagnostic(
                            diagnostic_id=diag_id,
                            category="command_injection_risk",
                            severity="high",
                            message="Child process execution detected. Ensure args are sanitized.",
                            file_path=file_path,
                            line_number=idx,
                            evidence=snippet,
                        )
                    )
                    break

            # Sinks: HTTP responses
            for pat in self.HTTP_SINK_PATTERNS:
                if pat.search(stripped):
                    sink_id = _compute_hash_id(file_path, str(idx), "http_response")
                    sinks.append(
                        DataSink(
                            sink_id=sink_id,
                            sink_type="http_response",
                            name="http_response",
                            file_path=file_path,
                            line_number=idx,
                            details={"response": "res_or_next"},
                            evidence=snippet,
                        )
                    )
                    break

            # Sinks: DB writes
            for pat in self.DB_WRITE_PATTERNS:
                if pat.search(stripped):
                    sink_id = _compute_hash_id(file_path, str(idx), "db_write")
                    sinks.append(
                        DataSink(
                            sink_id=sink_id,
                            sink_type="db_write",
                            name="prisma_write",
                            file_path=file_path,
                            line_number=idx,
                            details={"orm": "prisma"},
                            evidence=snippet,
                        )
                    )
                    break

            # Sinks: Logging
            for pat in self.LOGGING_PATTERNS:
                if pat.search(stripped):
                    sink_id = _compute_hash_id(file_path, str(idx), "console_log")
                    sinks.append(
                        DataSink(
                            sink_id=sink_id,
                            sink_type="logging",
                            name="console.log",
                            file_path=file_path,
                            line_number=idx,
                            details={"logger": "console"},
                            evidence=snippet,
                        )
                    )
                    break

        return entry_points, call_edges, sources, sinks, diagnostics


class ExecutionFlowExtractor:
    """
    Coordinates multi-language execution flow and data flow analysis.
    Correlates API endpoints, declarations, database models, and authentication findings.
    """

    def __init__(self) -> None:
        self.py_extractor = PythonExecutionFlowExtractor()
        self.jsts_extractor = JsTsExecutionFlowExtractor()
        self.client_request_extractor = ClientRequestExtractor()

    def extract_client_requests(
        self,
        files: dict[str, str],
        repository_id: str,
        declarations: list[ExtractedDeclaration] | None = None,
    ) -> list[ClientRequestEvidence]:
        """Collect direct JS/TS client requests with the owning repository key."""
        declarations = declarations or []
        requests: list[ClientRequestEvidence] = []
        supported_extensions = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts"}
        for file_path, source_code in files.items():
            extension = file_path.lower().rsplit(".", 1)[-1] if "." in file_path else ""
            if f".{extension}" not in supported_extensions:
                continue
            requests.extend(
                self.client_request_extractor.extract(
                    source_code=source_code,
                    file_path=file_path,
                    repository_id=str(repository_id),
                    declarations=declarations,
                )
            )
        return requests

    def extract(
        self,
        files: dict[str, str],
        endpoints: list[DiscoveredEndpoint] | None = None,
        declarations: list[ExtractedDeclaration] | None = None,
    ) -> tuple[
        list[EntryPoint],
        list[FunctionCallEdge],
        list[DataSource],
        list[DataSink],
        list[DataFlowTrace],
        list[ExecutionFlowDiagnostic],
    ]:
        all_entry_points: list[EntryPoint] = []
        all_call_edges: list[FunctionCallEdge] = []
        all_sources: list[DataSource] = []
        all_sinks: list[DataSink] = []
        all_flows: list[DataFlowTrace] = []
        all_diagnostics: list[ExecutionFlowDiagnostic] = []

        # 1. Correlate API Endpoints from Stage 4.5 as primary API Route entry points
        if endpoints:
            for ep in endpoints:
                ep_id = _compute_hash_id(
                    ep.file_path, str(ep.start_line), ep.http_method, ep.route_path
                )
                all_entry_points.append(
                    EntryPoint(
                        entry_point_id=ep_id,
                        name=f"{ep.http_method} {ep.route_path}",
                        entry_type="api_route",
                        file_path=ep.file_path,
                        line_number=ep.start_line,
                        handler_declaration_id=ep.handler_declaration_id,
                        details={
                            "http_method": ep.http_method,
                            "route_path": ep.route_path,
                            "framework": ep.framework,
                            "handler_name": ep.handler_name,
                        },
                        evidence=f"{ep.http_method} {ep.route_path} -> {ep.handler_name}",
                    )
                )

        # 2. Extract per-file components
        for file_path, code in sorted(files.items()):
            ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""

            if ext == "py":
                eps, calls, srcs, snks, diags = self.py_extractor.extract(file_path, code)
                all_entry_points.extend(eps)
                all_call_edges.extend(calls)
                all_sources.extend(srcs)
                all_sinks.extend(snks)
                all_diagnostics.extend(diags)

            elif ext in ("js", "jsx", "ts", "tsx", "mjs", "cjs"):
                eps, calls, srcs, snks, diags = self.jsts_extractor.extract(file_path, code)
                all_entry_points.extend(eps)
                all_call_edges.extend(calls)
                all_sources.extend(srcs)
                all_sinks.extend(snks)
                all_diagnostics.extend(diags)

        # 3. Resolve declaration targets for call edges where declarations are provided
        if declarations:
            decl_map = {(d.file_path, d.name): d for d in declarations}
            resolved_calls: list[FunctionCallEdge] = []
            for call in all_call_edges:
                target_decl = decl_map.get((call.caller_file, call.callee_name))
                if target_decl:
                    resolved_calls.append(
                        FunctionCallEdge(
                            call_id=call.call_id,
                            caller_file=call.caller_file,
                            caller_name=call.caller_name,
                            callee_name=call.callee_name,
                            callee_file=target_decl.file_path,
                            line_number=call.line_number,
                            is_external=False,
                            is_dynamic=call.is_dynamic,
                            confidence=0.95,
                            evidence=call.evidence,
                        )
                    )
                else:
                    resolved_calls.append(call)
            all_call_edges = resolved_calls

        # 4. Construct Data Flow Traces (Intra-file correlation between sources and sinks)
        all_flows = self._synthesize_data_flows(all_sources, all_sinks, all_diagnostics)

        return (
            all_entry_points,
            all_call_edges,
            all_sources,
            all_sinks,
            all_flows,
            all_diagnostics,
        )

    def _synthesize_data_flows(
        self,
        sources: list[DataSource],
        sinks: list[DataSink],
        diagnostics: list[ExecutionFlowDiagnostic],
    ) -> list[DataFlowTrace]:
        flows: list[DataFlowTrace] = []

        # Group sources and sinks by file_path
        sources_by_file: dict[str, list[DataSource]] = {}
        sinks_by_file: dict[str, list[DataSink]] = {}

        for src in sources:
            sources_by_file.setdefault(src.file_path, []).append(src)
        for snk in sinks:
            sinks_by_file.setdefault(snk.file_path, []).append(snk)

        for file_path, file_sources in sources_by_file.items():
            file_sinks = sinks_by_file.get(file_path, [])
            if not file_sinks:
                continue

            for src in file_sources:
                # Determine sensitive nature of source
                is_sensitive = False
                sensitivity_category = None
                evidence_lower = src.evidence.lower()

                has_sensitive_match = bool(
                    SENSITIVE_IDENTIFIER_PATTERN.search(evidence_lower)
                    or SENSITIVE_IDENTIFIER_PATTERN.search(src.name.lower())
                )
                if has_sensitive_match:
                    is_sensitive = True
                    if any(c in evidence_lower for c in ("token", "jwt", "bearer")):
                        sensitivity_category = "token"
                    elif any(c in evidence_lower for c in ("password", "passwd")):
                        sensitivity_category = "credential"
                    else:
                        sensitivity_category = "secret"

                for snk in file_sinks:
                    # Flows occur when sink is in proximity or subsequent in line order
                    # within +/- 30 lines or within same module/function scope
                    line_diff = abs(snk.line_number - src.line_number)
                    if line_diff <= 35:
                        risk_level = "info"

                        # Sensitive data in logging
                        if is_sensitive and snk.sink_type == "logging":
                            risk_level = "high"
                            diag_id = _compute_hash_id(
                                file_path, str(snk.line_number), "sensitive_log"
                            )
                            diagnostics.append(
                                ExecutionFlowDiagnostic(
                                    diagnostic_id=diag_id,
                                    category="sensitive_data_exposure",
                                    severity="high",
                                    message=(
                                        f"Sensitive data ({sensitivity_category}) logged "
                                        f"at line {snk.line_number}."
                                    ),
                                    file_path=file_path,
                                    line_number=snk.line_number,
                                    evidence=snk.evidence,
                                )
                            )

                        # User source to command execution
                        if src.source_type == "http_param" and snk.sink_type == "command_exec":
                            risk_level = "critical"

                        # Sensitive data in response or external request
                        elif is_sensitive and snk.sink_type in ("http_response", "external_api"):
                            risk_level = "medium"

                        flow_id = _compute_hash_id(src.source_id, snk.sink_id, "flow")
                        flows.append(
                            DataFlowTrace(
                                flow_id=flow_id,
                                source=src,
                                sink=snk,
                                is_sensitive=is_sensitive,
                                sensitivity_category=sensitivity_category,
                                transformations=("input_assignment",),
                                call_path=(f"{file_path}:{src.line_number}->{snk.line_number}",),
                                risk_level=risk_level,
                                confidence=0.85,
                                evidence=(
                                    f"{src.name} -> {snk.name} "
                                    f"({src.file_path}:{src.line_number})"
                                ),
                            )
                        )

        return flows
