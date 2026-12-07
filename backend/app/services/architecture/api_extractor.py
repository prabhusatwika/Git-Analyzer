from __future__ import annotations

import ast
import logging
import posixpath
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Supported HTTP methods canonicalized
VALID_HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD", "ALL"}

AUTH_KEYWORDS = {
    "auth",
    "authenticate",
    "authentication",
    "login",
    "jwt",
    "token",
    "protect",
    "protected",
    "permission",
    "permissions",
    "verify",
    "verified",
    "session",
    "security",
    "roles",
    "bearer",
}


@dataclass(frozen=True)
class EndpointParameter:
    """Represents a request parameter in an API endpoint."""

    name: str
    param_type: str = "query"  # "path" | "query" | "header" | "body"
    type_annotation: str | None = None
    has_default: bool = False
    default_value: str | None = None


@dataclass(frozen=True)
class DiscoveredEndpoint:
    """Represents a discovered API endpoint extracted from source code."""

    endpoint_id: str
    http_method: str  # "GET" | "POST" | "PUT" | "DELETE" | "PATCH" | "OPTIONS" | "HEAD" | "ALL"
    route_path: str  # e.g. "/api/v1/users/{id}"
    handler_name: str
    handler_declaration_id: str | None
    file_path: str
    start_line: int
    end_line: int
    framework: str  # "fastapi" | "flask" | "django_rest" | "express" | "nextjs"
    parameters: tuple[EndpointParameter, ...] = field(default_factory=tuple)
    request_body_schema: str | None = None
    response_schema: str | None = None
    auth_indicators: tuple[str, ...] = field(default_factory=tuple)
    middlewares: tuple[str, ...] = field(default_factory=tuple)
    docstring: str | None = None
    is_dynamic: bool = False
    is_duplicate: bool = False
    warning: str | None = None
    original_route_path: str | None = None
    router_expression: str | None = None
    effective_route_path: str | None = None
    effective_route_status: str = "resolved"
    route_prefix_provenance: tuple[str, ...] = field(default_factory=tuple)


def normalize_route_path(path: str) -> str:
    """
    Normalizes route paths across frameworks:
    - Converts Flask '<type:var>' or '<var>' to '{var}'
    - Converts Express ':var' to '{var}'
    - Converts Next.js '[var]' to '{var}' and '[...var]' to '{*var}'
    - Collapses double slashes and handles trailing slashes
    """
    if not path or path == "<dynamic>":
        return path

    clean = path.strip()

    # Flask: <converter:param> or <param>
    clean = re.sub(r"<(?:\w+:)?(\w+)>", r"{\1}", clean)

    # Express: :param
    clean = re.sub(r":([A-Za-z0-9_]+)", r"{\1}", clean)

    # Next.js: [...param] -> {*param}, [param] -> {param}
    clean = re.sub(r"\[\.\.\.(\w+)\]", r"{*\1}", clean)
    clean = re.sub(r"\[(\w+)\]", r"{\1}", clean)

    # Normalize slashes
    clean = re.sub(r"/+", "/", clean)
    if not clean.startswith("/"):
        clean = "/" + clean

    if len(clean) > 1 and clean.endswith("/"):
        clean = clean.rstrip("/")

    return clean


def check_is_dynamic(route_path: str) -> bool:
    """Checks whether a route path has dynamic segments."""
    if route_path == "<dynamic>":
        return True
    return bool(re.search(r"[{<:\[]", route_path))


def _mask_comments_and_strings(code: str) -> str:
    """
    Replaces comments and string literals with whitespace of equal length
    in JavaScript/TypeScript source code to avoid false positives.
    """
    chars = list(code)
    i = 0
    n = len(chars)

    while i < n:
        if i + 1 < n and chars[i] == "/" and chars[i + 1] == "/":
            start = i
            while i < n and chars[i] not in ("\n", "\r"):
                i += 1
            for k in range(start, i):
                chars[k] = " "
        elif i + 1 < n and chars[i] == "/" and chars[i + 1] == "*":
            start = i
            i += 2
            while i + 1 < n and not (chars[i] == "*" and chars[i + 1] == "/"):
                if chars[i] not in ("\n", "\r"):
                    chars[i] = " "
                i += 1
            if i + 1 < n:
                chars[i] = " "
                chars[i + 1] = " "
                i += 2
        elif chars[i] in ('"', "'", "`"):
            quote = chars[i]
            start = i
            i += 1
            while i < n and chars[i] != quote:
                if chars[i] == "\\" and i + 1 < n:
                    if chars[i] not in ("\n", "\r"):
                        chars[i] = " "
                    i += 1
                if chars[i] not in ("\n", "\r"):
                    chars[i] = " "
                i += 1
            if i < n:
                chars[i] = " "
                i += 1
        else:
            i += 1

    return "".join(chars)


# ===========================================================================
# Python API Extractor (FastAPI, Flask, Django REST Framework)
# ===========================================================================


class PythonApiExtractor:
    """Extracts API endpoints from Python source code via AST."""

    def extract(self, source_code: str, file_path: str) -> list[DiscoveredEndpoint]:
        if not source_code or not source_code.strip():
            return []

        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return []

        endpoints: list[DiscoveredEndpoint] = []

        # 1. Inspect function definitions for FastAPI, Flask, and DRF @api_view
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._inspect_function_node(node, file_path, endpoints)
            elif isinstance(node, ast.ClassDef):
                self._inspect_class_node(node, file_path, endpoints)

        return endpoints

    def _inspect_function_node(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        file_path: str,
        endpoints: list[DiscoveredEndpoint],
    ) -> None:
        fn_name = node.name
        start_line = node.lineno
        end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
        docstring = ast.get_docstring(node)

        # Check decorators
        for dec in node.decorator_list:
            # 1. FastAPI: @router.get("/path"), @app.post("/path"), etc.
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                method_attr = dec.func.attr.lower()
                fastapi_methods = {
                    "get",
                    "post",
                    "put",
                    "delete",
                    "patch",
                    "options",
                    "head",
                    "api_route",
                }

                if method_attr in fastapi_methods:
                    self._extract_fastapi_endpoint(
                        node=node,
                        dec=dec,
                        method_attr=method_attr,
                        fn_name=fn_name,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        docstring=docstring,
                        endpoints=endpoints,
                    )
                elif method_attr == "route":
                    # 2. Flask: @app.route("/path", methods=["GET", "POST"])
                    self._extract_flask_endpoint(
                        node=node,
                        dec=dec,
                        fn_name=fn_name,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        docstring=docstring,
                        endpoints=endpoints,
                    )

            # 3. DRF: @api_view(["GET", "POST"])
            elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name):
                if dec.func.id == "api_view":
                    self._extract_drf_function_endpoint(
                        node=node,
                        dec=dec,
                        fn_name=fn_name,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=end_line,
                        docstring=docstring,
                        endpoints=endpoints,
                    )

    def _extract_fastapi_endpoint(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        dec: ast.Call,
        method_attr: str,
        fn_name: str,
        file_path: str,
        start_line: int,
        end_line: int,
        docstring: str | None,
        endpoints: list[DiscoveredEndpoint],
    ) -> None:
        methods: list[str] = []
        route_path = "<dynamic>"
        warning = None

        # Determine path
        if (
            dec.args
            and isinstance(dec.args[0], ast.Constant)
            and isinstance(dec.args[0].value, str)
        ):
            route_path = dec.args[0].value
        else:
            for kw in dec.keywords:
                if (
                    kw.arg == "path"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    route_path = kw.value.value
                    break

        if route_path == "<dynamic>":
            warning = "Unresolved dynamic route path"

        # Determine HTTP methods
        if method_attr == "api_route":
            for kw in dec.keywords:
                if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            m = elt.value.upper()
                            if m in VALID_HTTP_METHODS:
                                methods.append(m)
            if not methods:
                methods = ["GET"]
        else:
            methods = [method_attr.upper()]

        # Schemas & Middlewares
        response_schema = None
        middlewares: list[str] = []
        auth_indicators: list[str] = []

        for kw in dec.keywords:
            if kw.arg == "response_model":
                response_schema = ast.unparse(kw.value)
            elif kw.arg == "dependencies":
                dep_unparsed = ast.unparse(kw.value)
                middlewares.append(dep_unparsed)
                if any(k in dep_unparsed.lower() for k in AUTH_KEYWORDS):
                    auth_indicators.append(dep_unparsed)

        # Inspect parameters & request body
        parameters: list[EndpointParameter] = []
        request_body_schema = None

        norm_path = normalize_route_path(route_path)
        path_param_names = set(re.findall(r"\{(\w+)\}", norm_path))

        primitive_types = ("str", "int", "float", "bool", "list", "dict")
        for idx, arg in enumerate(node.args.args):
            arg_name = arg.arg
            if arg_name in ("self", "cls"):
                continue

            type_ann = ast.unparse(arg.annotation) if arg.annotation else None
            has_default = False
            default_val = None

            # Align defaults
            num_pos = len(node.args.args)
            num_defaults = len(node.args.defaults)
            def_idx = idx - (num_pos - num_defaults)
            if def_idx >= 0:
                has_default = True
                default_val = ast.unparse(node.args.defaults[def_idx])

            # Check for Depends / Security in default value
            if default_val and ("Depends(" in default_val or "Security(" in default_val):
                middlewares.append(f"{arg_name}={default_val}")
                is_auth_kw = any(k in default_val.lower() for k in AUTH_KEYWORDS)
                if is_auth_kw or "auth" in arg_name.lower():
                    auth_indicators.append(f"{arg_name}={default_val}")
                continue

            if arg_name in path_param_names:
                p_type = "path"
            elif (
                type_ann
                and not any(type_ann.lower().startswith(p) for p in primitive_types)
                and not has_default
            ):
                # Likely a Pydantic body model
                request_body_schema = type_ann
                p_type = "body"
            else:
                p_type = "query"

            parameters.append(
                EndpointParameter(
                    name=arg_name,
                    param_type=p_type,
                    type_annotation=type_ann,
                    has_default=has_default,
                    default_value=default_val,
                )
            )

        for m in methods:
            endpoint_id = f"{file_path}::{m}::{norm_path}::{start_line}"
            endpoints.append(
                DiscoveredEndpoint(
                    endpoint_id=endpoint_id,
                    http_method=m,
                    route_path=norm_path,
                    handler_name=fn_name,
                    handler_declaration_id=None,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    framework="fastapi",
                    parameters=tuple(parameters),
                    request_body_schema=request_body_schema,
                    response_schema=response_schema,
                    auth_indicators=tuple(auth_indicators),
                    middlewares=tuple(middlewares),
                    docstring=docstring,
                    is_dynamic=check_is_dynamic(norm_path),
                    is_duplicate=False,
                    warning=warning,
                    original_route_path=route_path,
                    router_expression=ast.unparse(dec.func.value),
                    effective_route_path=None,
                    effective_route_status="unresolved",
                )
            )

    def _extract_flask_endpoint(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        dec: ast.Call,
        fn_name: str,
        file_path: str,
        start_line: int,
        end_line: int,
        docstring: str | None,
        endpoints: list[DiscoveredEndpoint],
    ) -> None:
        methods: list[str] = []
        route_path = "<dynamic>"
        warning = None

        if (
            dec.args
            and isinstance(dec.args[0], ast.Constant)
            and isinstance(dec.args[0].value, str)
        ):
            route_path = dec.args[0].value
        else:
            for kw in dec.keywords:
                if (
                    kw.arg == "path"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    route_path = kw.value.value
                    break

        if route_path == "<dynamic>":
            warning = "Unresolved dynamic route path"

        for kw in dec.keywords:
            if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                for elt in kw.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        m = elt.value.upper()
                        if m in VALID_HTTP_METHODS:
                            methods.append(m)

        if not methods:
            methods = ["GET"]

        # Check auth decorators
        auth_indicators: list[str] = []
        for other_dec in node.decorator_list:
            dec_str = ast.unparse(other_dec)
            if any(k in dec_str.lower() for k in AUTH_KEYWORDS):
                auth_indicators.append(dec_str)

        norm_path = normalize_route_path(route_path)

        # Extract path parameters from route_path
        parameters: list[EndpointParameter] = []
        path_param_names = set(re.findall(r"\{(\w+)\}", norm_path))
        for p_name in sorted(path_param_names):
            parameters.append(
                EndpointParameter(
                    name=p_name,
                    param_type="path",
                    type_annotation=None,
                    has_default=False,
                )
            )

        for m in methods:
            endpoint_id = f"{file_path}::{m}::{norm_path}::{start_line}"
            endpoints.append(
                DiscoveredEndpoint(
                    endpoint_id=endpoint_id,
                    http_method=m,
                    route_path=norm_path,
                    handler_name=fn_name,
                    handler_declaration_id=None,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    framework="flask",
                    parameters=tuple(parameters),
                    request_body_schema=None,
                    response_schema=None,
                    auth_indicators=tuple(auth_indicators),
                    middlewares=(),
                    docstring=docstring,
                    is_dynamic=check_is_dynamic(norm_path),
                    is_duplicate=False,
                    warning=warning,
                )
            )

    def _extract_drf_function_endpoint(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        dec: ast.Call,
        fn_name: str,
        file_path: str,
        start_line: int,
        end_line: int,
        docstring: str | None,
        endpoints: list[DiscoveredEndpoint],
    ) -> None:
        methods: list[str] = []
        if dec.args and isinstance(dec.args[0], (ast.List, ast.Tuple)):
            for elt in dec.args[0].elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    m = elt.value.upper()
                    if m in VALID_HTTP_METHODS:
                        methods.append(m)

        if not methods:
            methods = ["GET"]

        auth_indicators: list[str] = []
        for other_dec in node.decorator_list:
            dec_str = ast.unparse(other_dec)
            if any(k in dec_str.lower() for k in AUTH_KEYWORDS):
                auth_indicators.append(dec_str)

        # Path is mapped via urls.py in DRF, so default to function name route
        route_path = f"/{fn_name}"
        norm_path = normalize_route_path(route_path)

        for m in methods:
            endpoint_id = f"{file_path}::{m}::{norm_path}::{start_line}"
            endpoints.append(
                DiscoveredEndpoint(
                    endpoint_id=endpoint_id,
                    http_method=m,
                    route_path=norm_path,
                    handler_name=fn_name,
                    handler_declaration_id=None,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    framework="django_rest",
                    parameters=(),
                    request_body_schema=None,
                    response_schema=None,
                    auth_indicators=tuple(auth_indicators),
                    middlewares=(),
                    docstring=docstring,
                    is_dynamic=False,
                    is_duplicate=False,
                    warning=None,
                )
            )

    def _inspect_class_node(
        self,
        node: ast.ClassDef,
        file_path: str,
        endpoints: list[DiscoveredEndpoint],
    ) -> None:
        # Check if class inherits from DRF ViewSet or APIView
        base_names = {ast.unparse(b) for b in node.bases}
        drf_bases = {
            "APIView",
            "GenericAPIView",
            "viewsets.ViewSet",
            "viewsets.ModelViewSet",
            "viewsets.ReadOnlyModelViewSet",
            "ViewSet",
            "ModelViewSet",
            "ReadOnlyModelViewSet",
        }
        base_match = any(
            b in drf_bases or b.endswith("APIView") or b.endswith("ViewSet") for b in base_names
        )
        if not base_match:
            return

        cls_name = node.name
        docstring = ast.get_docstring(node)

        # Extract class-level auth and serializer
        auth_indicators: list[str] = []
        serializer_name = None

        for item in node.body:
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        if target.id == "permission_classes":
                            auth_indicators.append(ast.unparse(item.value))
                        elif target.id == "serializer_class":
                            serializer_name = ast.unparse(item.value)

        # Standard HTTP method handlers on APIView
        standard_methods = {
            "get": "GET",
            "post": "POST",
            "put": "PUT",
            "delete": "DELETE",
            "patch": "PATCH",
            "options": "OPTIONS",
            "head": "HEAD",
        }

        stem = cls_name.lower().replace("viewset", "").replace("view", "").rstrip("s")
        base_route = f"/{stem}s" if stem else f"/{cls_name}"

        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                m_name = item.name.lower()
                m_start = item.lineno
                m_end = getattr(item, "end_lineno", item.lineno) or item.lineno
                m_doc = ast.get_docstring(item) or docstring

                if m_name in standard_methods:
                    http_m = standard_methods[m_name]
                    endpoint_id = f"{file_path}::{http_m}::{base_route}::{m_start}"
                    endpoints.append(
                        DiscoveredEndpoint(
                            endpoint_id=endpoint_id,
                            http_method=http_m,
                            route_path=base_route,
                            handler_name=f"{cls_name}.{item.name}",
                            handler_declaration_id=None,
                            file_path=file_path,
                            start_line=m_start,
                            end_line=m_end,
                            framework="django_rest",
                            parameters=(),
                            request_body_schema=serializer_name,
                            response_schema=serializer_name,
                            auth_indicators=tuple(auth_indicators),
                            middlewares=(),
                            docstring=m_doc,
                            is_dynamic=False,
                            is_duplicate=False,
                            warning=None,
                        )
                    )
                # DRF @action decorator
                for dec in item.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Name)
                        and dec.func.id == "action"
                    ):
                        action_methods = ["POST"]
                        detail = False
                        url_path = item.name

                        for kw in dec.keywords:
                            if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                                action_methods = [
                                    elt.value.upper()
                                    for elt in kw.value.elts
                                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                                ]
                            elif kw.arg == "detail" and isinstance(kw.value, ast.Constant):
                                detail = bool(kw.value.value)
                            elif kw.arg == "url_path" and isinstance(kw.value, ast.Constant):
                                url_path = str(kw.value.value)

                        if detail:
                            action_route = f"{base_route}/{{id}}/{url_path}"
                        else:
                            action_route = f"{base_route}/{url_path}"
                        action_route = normalize_route_path(action_route)

                        for act_m in action_methods:
                            act_id = f"{file_path}::{act_m}::{action_route}::{m_start}"
                            endpoints.append(
                                DiscoveredEndpoint(
                                    endpoint_id=act_id,
                                    http_method=act_m,
                                    route_path=action_route,
                                    handler_name=f"{cls_name}.{item.name}",
                                    handler_declaration_id=None,
                                    file_path=file_path,
                                    start_line=m_start,
                                    end_line=m_end,
                                    framework="django_rest",
                                    parameters=(),
                                    request_body_schema=serializer_name,
                                    response_schema=serializer_name,
                                    auth_indicators=tuple(auth_indicators),
                                    middlewares=(),
                                    docstring=m_doc,
                                    is_dynamic=check_is_dynamic(action_route),
                                    is_duplicate=False,
                                    warning=None,
                                )
                            )


# ===========================================================================
# JS / TS API Extractor (Express.js, Next.js Route Handlers & API Routes)
# ===========================================================================


class JsTsApiExtractor:
    """Extracts API endpoints from JavaScript/TypeScript source code."""

    def extract(self, source_code: str, file_path: str) -> list[DiscoveredEndpoint]:
        if not source_code or not source_code.strip():
            return []

        norm_path = file_path.replace("\\", "/").lstrip("/")

        # 1. Check Next.js App Router: app/**/route.ts|js
        if re.search(r"(?:^|/)(?:src/)?app/(.+)/route\.(?:ts|js|tsx|jsx)$", norm_path):
            return self._extract_nextjs_app_route(source_code, norm_path)

        # 2. Check Next.js Pages Router: pages/api/**/*
        if re.search(r"(?:^|/)(?:src/)?pages/api/(.+)\.(?:ts|js|tsx|jsx)$", norm_path):
            return self._extract_nextjs_pages_route(source_code, norm_path)

        # 3. Check Express.js routes
        return self._extract_express_endpoints(source_code, norm_path)

    def _extract_nextjs_app_route(
        self, source_code: str, file_path: str
    ) -> list[DiscoveredEndpoint]:
        # Derive route path from directory structure
        m = re.search(r"(?:^|/)(?:src/)?app/(.+)/route\.(?:ts|js|tsx|jsx)$", file_path)
        if not m:
            return []

        raw_route_segment = m.group(1)
        # Strip route groups e.g. (auth), (dashboard)
        clean_route = re.sub(r"\([^)]+\)/?", "", raw_route_segment).strip("/")
        route_path = normalize_route_path("/" + clean_route if clean_route else "/")

        masked = _mask_comments_and_strings(source_code)

        def get_line_num(idx: int) -> int:
            return source_code[:idx].count("\n") + 1

        # Check auth indicators in full source
        auth_indicators: list[str] = []
        for kw in AUTH_KEYWORDS:
            if re.search(rf"\b{kw}\b", source_code, re.IGNORECASE):
                auth_indicators.append(kw)

        # Look for exported HTTP methods:
        # export (async )?function (GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)
        fn_pattern = re.compile(
            r"(?:^|[\r\n;])\s*export\s+(?:async\s+)?function\s+(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\b"
        )
        const_pattern = re.compile(
            r"(?:^|[\r\n;])\s*export\s+const\s+(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s*="
        )

        endpoints: list[DiscoveredEndpoint] = []
        matched_methods: set[str] = set()

        for match in fn_pattern.finditer(masked):
            method = match.group(1)
            matched_methods.add(method)
            start_l = get_line_num(match.start(1))
            endpoint_id = f"{file_path}::{method}::{route_path}::{start_l}"
            endpoints.append(
                DiscoveredEndpoint(
                    endpoint_id=endpoint_id,
                    http_method=method,
                    route_path=route_path,
                    handler_name=method,
                    handler_declaration_id=None,
                    file_path=file_path,
                    start_line=start_l,
                    end_line=start_l,
                    framework="nextjs",
                    parameters=(),
                    request_body_schema=None,
                    response_schema=None,
                    auth_indicators=tuple(auth_indicators[:5]),
                    middlewares=(),
                    docstring=None,
                    is_dynamic=check_is_dynamic(route_path),
                    is_duplicate=False,
                    warning=None,
                )
            )

        for match in const_pattern.finditer(masked):
            method = match.group(1)
            if method not in matched_methods:
                matched_methods.add(method)
                start_l = get_line_num(match.start(1))
                endpoint_id = f"{file_path}::{method}::{route_path}::{start_l}"
                endpoints.append(
                    DiscoveredEndpoint(
                        endpoint_id=endpoint_id,
                        http_method=method,
                        route_path=route_path,
                        handler_name=method,
                        handler_declaration_id=None,
                        file_path=file_path,
                        start_line=start_l,
                        end_line=start_l,
                        framework="nextjs",
                        parameters=(),
                        request_body_schema=None,
                        response_schema=None,
                        auth_indicators=tuple(auth_indicators[:5]),
                        middlewares=(),
                        docstring=None,
                        is_dynamic=check_is_dynamic(route_path),
                        is_duplicate=False,
                        warning=None,
                    )
                )

        return endpoints

    def _extract_nextjs_pages_route(
        self, source_code: str, file_path: str
    ) -> list[DiscoveredEndpoint]:
        m = re.search(r"(?:^|/)(?:src/)?pages/api/(.+)\.(?:ts|js|tsx|jsx)$", file_path)
        if not m:
            return []

        raw_route_segment = m.group(1)
        if raw_route_segment.endswith("/index"):
            raw_route_segment = raw_route_segment[:-6]

        route_path = normalize_route_path("/api/" + raw_route_segment)

        # Inspect source code for method checks: req.method === 'POST', switch (req.method)
        detected_methods: list[str] = []
        method_checks = re.findall(
            r"req\.method\s*===?\s*['\"](GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)['\"]",
            source_code,
        )
        case_checks = re.findall(
            r"case\s*['\"](GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)['\"]:",
            source_code,
        )
        for meth in method_checks + case_checks:
            if meth not in detected_methods:
                detected_methods.append(meth)

        if not detected_methods:
            detected_methods = ["ALL"]

        auth_indicators: list[str] = []
        for kw in AUTH_KEYWORDS:
            if re.search(rf"\b{kw}\b", source_code, re.IGNORECASE):
                auth_indicators.append(kw)

        endpoints: list[DiscoveredEndpoint] = []
        for meth in detected_methods:
            endpoint_id = f"{file_path}::{meth}::{route_path}::1"
            endpoints.append(
                DiscoveredEndpoint(
                    endpoint_id=endpoint_id,
                    http_method=meth,
                    route_path=route_path,
                    handler_name="handler",
                    handler_declaration_id=None,
                    file_path=file_path,
                    start_line=1,
                    end_line=source_code.count("\n") + 1,
                    framework="nextjs",
                    parameters=(),
                    request_body_schema=None,
                    response_schema=None,
                    auth_indicators=tuple(auth_indicators[:5]),
                    middlewares=(),
                    docstring=None,
                    is_dynamic=check_is_dynamic(route_path),
                    is_duplicate=False,
                    warning=None,
                )
            )

        return endpoints

    def _extract_express_endpoints(
        self, source_code: str, file_path: str
    ) -> list[DiscoveredEndpoint]:
        endpoints: list[DiscoveredEndpoint] = []

        def get_line_num(idx: int) -> int:
            return source_code[:idx].count("\n") + 1

        # Match app.get('/path', ...), router.post('/path', ...)
        express_pattern = re.compile(
            r"(?:^|[\r\n;])\s*(?:const\s+\w+\s*=\s*)?"
            r"([A-Za-z0-9_$]+)\.(get|post|put|delete|patch|options|head)\s*\(\s*"
            r"(['\"][^'\"]+['\"]|[A-Za-z0-9_$.]+)"
        )

        non_router_callers = {
            "axios",
            "http",
            "https",
            "request",
            "fetch",
            "mock",
            "stub",
            "logger",
        }

        for match in express_pattern.finditer(source_code):
            caller_name = match.group(1)
            method = match.group(2).upper()
            raw_path_arg = match.group(3)

            # Ignore non-router callers like axios, http, lodash, requests, etc.
            if caller_name.lower() in non_router_callers:
                continue

            start_l = get_line_num(match.start(2))
            route_path = "<dynamic>"
            warning = None

            if (raw_path_arg.startswith('"') and raw_path_arg.endswith('"')) or (
                raw_path_arg.startswith("'") and raw_path_arg.endswith("'")
            ):
                route_path = raw_path_arg[1:-1]
            else:
                warning = "Unresolved dynamic route path"

            norm_path = normalize_route_path(route_path)

            # Check parameters from route path
            parameters: list[EndpointParameter] = []
            path_params = re.findall(r"\{(\w+)\}", norm_path)
            for p in path_params:
                parameters.append(
                    EndpointParameter(
                        name=p,
                        param_type="path",
                        type_annotation=None,
                        has_default=False,
                    )
                )

            # Look ahead for middleware or auth indicators in the arguments
            arg_window = source_code[match.end() : match.end() + 200]
            auth_indicators: list[str] = []
            arg_lower = arg_window.lower()
            for kw in sorted(AUTH_KEYWORDS):
                if kw in arg_lower:
                    auth_indicators.append(kw)

            endpoint_id = f"{file_path}::{method}::{norm_path}::{start_l}"
            endpoints.append(
                DiscoveredEndpoint(
                    endpoint_id=endpoint_id,
                    http_method=method,
                    route_path=norm_path,
                    handler_name=f"{caller_name}.{match.group(2)}",
                    handler_declaration_id=None,
                    file_path=file_path,
                    start_line=start_l,
                    end_line=start_l,
                    framework="express",
                    parameters=tuple(parameters),
                    request_body_schema=None,
                    response_schema=None,
                    auth_indicators=tuple(auth_indicators),
                    middlewares=(),
                    docstring=None,
                    is_dynamic=check_is_dynamic(norm_path),
                    is_duplicate=False,
                    warning=warning,
                )
            )

        return endpoints


# ===========================================================================
# Unified API Extractor Dispatcher
# ===========================================================================


class ApiExtractor:
    """Unified multi-language API endpoint extractor."""

    def __init__(self) -> None:
        self.py_extractor = PythonApiExtractor()
        self.jsts_extractor = JsTsApiExtractor()

    def extract(self, source_code: str, file_path: str) -> list[DiscoveredEndpoint]:
        if not source_code or not file_path:
            return []

        norm_path = file_path.replace("\\", "/").lower()
        _, ext = posixpath.splitext(norm_path)

        if ext == ".py":
            return self.py_extractor.extract(source_code, file_path)
        elif ext in {".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs"}:
            return self.jsts_extractor.extract(source_code, file_path)

        return []
