"""
Deterministic, AST-based FastAPI API parameter and Pydantic request schema extractor.

Distinguishes API request inputs (path, query, body/schema fields) from FastAPI
Depends(...) providers, internal service arguments, and application Settings.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.services.rag.file_detector import normalize_repo_path

_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})

_API_PARAM_EXPLICIT_RE = re.compile(
    r"(?:\b(?:request|query|path|body|header|api|endpoint|route)\s+parameters?\b|"
    r"\brequest/input\s+parameters?\b|"
    r"\bparameters?\s+accepted\s+by\b|\bgroup(?:ed)?\s+by\s+endpoint\b)",
    re.IGNORECASE,
)
_API_SURFACE_CUE_RE = re.compile(
    r"\b(?:api|endpoints?|routes?|routers?|http|request\s+bod(?:y|ies)|payloads?)\b",
    re.IGNORECASE,
)
_PARAM_OR_INPUT_WORD_RE = re.compile(
    r"\b(?:parameters?|input\s+parameters?|inputs?\s+(?:accepted|expected|required))\b",
    re.IGNORECASE,
)
_ML_PARAM_CUE_RE = re.compile(
    r"(?:\bhyperparameters?\b|\bmodel\s+inputs?\b|\bmodel\s+features?\b|"
    r"\binput\s+features?\b|\btarget\s+variable\b|"
    r"\bfeatures?\s+(?:used|passed|extracted)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SchemaFieldInfo:
    name: str
    type_annotation: str
    required: bool
    default: str | None = None
    constraints: tuple[str, ...] = ()
    file_path: str = ""
    start_line: int = 1
    end_line: int = 1


@dataclass(frozen=True)
class PydanticSchemaInfo:
    name: str
    file_path: str
    start_line: int
    end_line: int
    fields: tuple[SchemaFieldInfo, ...] = ()


@dataclass(frozen=True)
class EndpointParamInfo:
    name: str
    location: str  # "path" | "query" | "body" | "header"
    type_annotation: str
    required: bool
    default: str | None = None
    constraints: tuple[str, ...] = ()
    schema_name: str | None = None


@dataclass(frozen=True)
class ExtractedAPIEndpoint:
    http_method: str
    path: str
    handler_name: str
    file_path: str
    start_line: int
    end_line: int
    parameters: tuple[EndpointParamInfo, ...] = ()
    dependencies: tuple[str, ...] = ()
    body_schema: PydanticSchemaInfo | None = None


def classify_parameter_query_scope(question: str) -> str:
    """
    Distinguish parameter question scopes without over-classifying broad project
    input questions as API-only:
    - "api": explicit API/endpoint/route/request/query/path/body/header parameter queries
    - "ml": ML model input features / hyperparameters queries without API cues
    - "broad": general project-wide "input parameters" / "parameters used" queries
    """
    q = question or ""
    if _API_PARAM_EXPLICIT_RE.search(q) or (
        _API_SURFACE_CUE_RE.search(q) and _PARAM_OR_INPUT_WORD_RE.search(q)
    ):
        return "api"
    if _ML_PARAM_CUE_RE.search(q):
        return "ml"
    return "broad"


def is_api_parameter_query(question: str) -> bool:
    return classify_parameter_query_scope(question) == "api"


def _unparse(node: ast.AST | None) -> str:
    if node is None:
        return "Any"
    try:
        return ast.unparse(node)
    except Exception:
        return "Any"


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _extract_field_or_param_meta(
    call_node: ast.Call,
) -> tuple[bool, str | None, tuple[str, ...]]:
    """Extract (required, default_repr, constraints) from Field(...)/Query(...)/Path(...)."""
    required = False
    default_val: str | None = None
    constraints: list[str] = []

    if call_node.args:
        arg0 = call_node.args[0]
        if isinstance(arg0, ast.Constant) and arg0.value is Ellipsis:
            required = True
        else:
            default_val = _unparse(arg0)

    for kw in call_node.keywords:
        if kw.arg == "default":
            if isinstance(kw.value, ast.Constant) and kw.value.value is Ellipsis:
                required = True
            else:
                default_val = _unparse(kw.value)
        elif kw.arg in {"min_length", "max_length", "ge", "le", "gt", "lt", "pattern", "regex"}:
            constraints.append(f"{kw.arg}={_unparse(kw.value)}")

    if not call_node.args and not any(kw.arg == "default" for kw in call_node.keywords):
        required = True

    return required, default_val, tuple(constraints)


def extract_pydantic_schemas(
    python_sources: dict[str, str],
) -> dict[str, PydanticSchemaInfo]:
    """Extract BaseModel subclasses and their fields from Python source files."""
    schemas: dict[str, PydanticSchemaInfo] = {}
    for raw_path, source in sorted(python_sources.items()):
        file_path = normalize_repo_path(raw_path)
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            base_names = {_dotted_name(b).rsplit(".", 1)[-1] for b in node.bases}
            if "BaseModel" not in base_names:
                continue

            fields: list[SchemaFieldInfo] = []
            for stmt in node.body:
                if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
                    continue
                fname = stmt.target.id
                ftype = _unparse(stmt.annotation)
                s_line = stmt.lineno
                e_line = getattr(stmt, "end_lineno", s_line) or s_line
                required = True
                default_val: str | None = None
                constraints: tuple[str, ...] = ()

                if stmt.value is not None:
                    if isinstance(stmt.value, ast.Call) and _dotted_name(stmt.value.func).rsplit(".", 1)[-1] == "Field":
                        required, default_val, constraints = _extract_field_or_param_meta(stmt.value)
                    else:
                        required = False
                        default_val = _unparse(stmt.value)

                fields.append(
                    SchemaFieldInfo(
                        name=fname,
                        type_annotation=ftype,
                        required=required,
                        default=default_val,
                        constraints=constraints,
                        file_path=file_path,
                        start_line=s_line,
                        end_line=e_line,
                    )
                )

            schemas[node.name] = PydanticSchemaInfo(
                name=node.name,
                file_path=file_path,
                start_line=node.lineno,
                end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                fields=tuple(fields),
            )
    return schemas


def _discover_router_prefixes(python_sources: dict[str, str]) -> dict[str, str]:
    """Map router module/alias (e.g. 'stock', 'ai') to include_router prefix."""
    prefixes: dict[str, str] = {}
    for source in python_sources.values():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _dotted_name(node.func).endswith("include_router"):
                if not node.args:
                    continue
                target = _dotted_name(node.args[0])
                mod_key = target.split(".")[0]
                prefix = ""
                for kw in node.keywords:
                    if kw.arg == "prefix" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        prefix = kw.value.value
                if prefix:
                    prefixes[mod_key] = prefix
    return prefixes


def extract_fastapi_endpoints(
    python_sources: dict[str, str],
) -> list[ExtractedAPIEndpoint]:
    """Extract FastAPI route endpoints and their exact request/input parameters."""
    schemas = extract_pydantic_schemas(python_sources)
    prefixes = _discover_router_prefixes(python_sources)
    endpoints: list[ExtractedAPIEndpoint] = []

    for raw_path, source in sorted(python_sources.items()):
        file_path = normalize_repo_path(raw_path)
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        mod_stem = Path(file_path).stem
        prefix = prefixes.get(mod_stem, "")

        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            route_dec = None
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    dotted = _dotted_name(dec.func)
                    if "." in dotted and dotted.rsplit(".", 1)[-1].lower() in _HTTP_METHODS:
                        route_dec = (dotted.rsplit(".", 1)[-1].upper(), dec)
                        break
            if route_dec is None:
                continue

            http_method, dec_call = route_dec
            raw_route = "<dynamic>"
            if dec_call.args and isinstance(dec_call.args[0], ast.Constant) and isinstance(dec_call.args[0].value, str):
                raw_route = dec_call.args[0].value
            full_path = f"{prefix}{raw_route}" if prefix and raw_route.startswith("/") else raw_route
            if full_path != "/" and full_path.endswith("/") and prefix and raw_route == "/":
                full_path = prefix

            path_vars = set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", full_path))

            pos_args = list(node.args.posonlyargs) + list(node.args.args)
            defaults = list(node.args.defaults)
            default_offset = len(pos_args) - len(defaults)

            params: list[EndpointParamInfo] = []
            deps: list[str] = []
            body_schema: PydanticSchemaInfo | None = None

            all_args = [
                (arg, defaults[idx - default_offset] if idx - default_offset >= 0 else None)
                for idx, arg in enumerate(pos_args)
            ] + list(zip(node.args.kwonlyargs, node.args.kw_defaults))

            for arg, default_node in all_args:
                if arg.arg in {"self", "cls", "request", "response", "background_tasks"}:
                    continue
                ann_str = _unparse(arg.annotation)

                # Exclude FastAPI Depends(...) providers from API inputs
                if isinstance(default_node, ast.Call):
                    fn_short = _dotted_name(default_node.func).rsplit(".", 1)[-1]
                    if fn_short == "Depends":
                        dep_target = _dotted_name(default_node.args[0]) if default_node.args else "unknown"
                        deps.append(f"{arg.arg}: {dep_target}")
                        continue
                    if fn_short in {"Query", "Path", "Header", "Body"}:
                        loc = fn_short.lower()
                        req, dval, cons = _extract_field_or_param_meta(default_node)
                        params.append(
                            EndpointParamInfo(
                                name=arg.arg,
                                location=loc,
                                type_annotation=ann_str,
                                required=req,
                                default=dval,
                                constraints=cons,
                            )
                        )
                        continue

                # Check if parameter type is a Pydantic BaseModel request body
                clean_ann = ann_str.rsplit(".", 1)[-1]
                if clean_ann in schemas:
                    body_schema = schemas[clean_ann]
                    params.append(
                        EndpointParamInfo(
                            name=arg.arg,
                            location="body",
                            type_annotation=clean_ann,
                            required=default_node is None,
                            default=None if default_node is None else _unparse(default_node),
                            schema_name=clean_ann,
                        )
                    )
                    continue

                loc = "path" if arg.arg in path_vars else "query"
                params.append(
                    EndpointParamInfo(
                        name=arg.arg,
                        location=loc,
                        type_annotation=ann_str,
                        required=default_node is None,
                        default=None if default_node is None else _unparse(default_node),
                    )
                )

            endpoints.append(
                ExtractedAPIEndpoint(
                    http_method=http_method,
                    path=full_path,
                    handler_name=node.name,
                    file_path=file_path,
                    start_line=node.lineno,
                    end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                    parameters=tuple(params),
                    dependencies=tuple(deps),
                    body_schema=body_schema,
                )
            )

    return endpoints


def _find_covering_handle(
    file_path: str,
    start_line: int,
    end_line: int,
    packed_units: tuple | list | None,
) -> str | None:
    if not packed_units:
        return None
    from app.services.rag.context_packer import build_citation_handle

    norm_target = normalize_repo_path(file_path)
    for u in packed_units:
        u_start = getattr(u, "start_line", None)
        u_end = getattr(u, "end_line", None)
        if (
            u_start is not None
            and u_end is not None
            and normalize_repo_path(u.file_path) == norm_target
            and u_start <= start_line
            and end_line <= u_end
        ):
            handle = build_citation_handle(u)
            if handle:
                return handle
    return None


def _format_endpoint_lines(
    ep: ExtractedAPIEndpoint,
    *,
    ep_cite: str,
    schema_cite: str | None,
    include_schema_fields: bool = True,
) -> list[str]:
    lines: list[str] = [f"- **`{ep.http_method} {ep.path}`** (`{ep.handler_name}`) {ep_cite}"]
    if not ep.parameters:
        lines.append("  - No request/input parameters.")
    else:
        for p in ep.parameters:
            req_lbl = "required" if p.required else f"optional, default={p.default}"
            cons_str = f", constraints: {', '.join(p.constraints)}" if p.constraints else ""
            lines.append(
                f"  - `{p.name}` ({p.location}, `{p.type_annotation}`, {req_lbl}{cons_str})"
            )
            if include_schema_fields and p.location == "body" and ep.body_schema is not None and schema_cite:
                sc = ep.body_schema
                lines.append(f"    - Schema `{sc.name}` {schema_cite}:")
                for fld in sc.fields:
                    f_req = "required" if fld.required else f"optional, default={fld.default}"
                    f_cons = f", {', '.join(fld.constraints)}" if fld.constraints else ""
                    lines.append(
                        f"      - `{fld.name}`: `{fld.type_annotation}` ({f_req}{f_cons})"
                    )
    if ep.dependencies:
        lines.append(
            f"  - Internal `Depends(...)` injections (not API inputs): {', '.join(ep.dependencies)}"
        )
    return lines


def format_api_parameter_facts(
    endpoints: list[ExtractedAPIEndpoint],
    *,
    packed_units: tuple | list | None,
    max_chars: int = 800,
) -> str:
    """
    Format AST-verified FastAPI endpoint parameters and `Depends(...)` exclusions
    for inclusion in `VERIFIED CODE FACTS` during normal LLM generation.

    Strictly omits any endpoint or schema that is not covered by a unit in
    `packed_units` so zero unverified handles or ungrounded claims are emitted.
    """
    if not endpoints or not packed_units or max_chars <= 0:
        return ""

    out_lines: list[str] = []
    total_len = 0

    for ep in endpoints:
        ep_cite = _find_covering_handle(ep.file_path, ep.start_line, ep.end_line, packed_units)
        if not ep_cite:
            continue

        schema_cite: str | None = None
        if ep.body_schema is not None:
            sc = ep.body_schema
            schema_cite = _find_covering_handle(sc.file_path, sc.start_line, sc.end_line, packed_units)

        ep_lines = _format_endpoint_lines(
            ep,
            ep_cite=ep_cite,
            schema_cite=schema_cite,
            include_schema_fields=bool(schema_cite),
        )
        block = "\n".join(ep_lines)
        added = len(block) + (1 if out_lines else 0)
        if total_len + added > max_chars:
            if not out_lines:
                # Fit at least the endpoint header line if budget is tight
                header_only = ep_lines[0]
                if len(header_only) <= max_chars:
                    out_lines.append(header_only)
            break
        out_lines.extend(ep_lines)
        total_len += added

    return "\n".join(out_lines)


def format_settings_parameter_facts(
    python_sources: dict[str, str],
    *,
    packed_units: tuple | list | None,
    max_chars: int = 400,
) -> str:
    """
    Extract `BaseSettings` / `Settings` configuration fields from Python config
    files, strictly limited to fields covered by `packed_units` so every emitted
    citation handle is guaranteed valid.
    """
    if not python_sources or not packed_units or max_chars <= 0:
        return ""

    by_handle: dict[tuple[str, str], list[str]] = {}
    for raw_path in sorted(python_sources):
        norm_fp = normalize_repo_path(raw_path)
        fp_low = norm_fp.lower()
        fp_slashed = f"/{fp_low}"
        if not (
            fp_low.endswith(("config.py", "settings.py"))
            or "/config/" in fp_slashed
        ):
            continue
        source = python_sources[raw_path]
        if not source:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            base_names = {_dotted_name(b).rsplit(".", 1)[-1] for b in node.bases}
            if node.name != "Settings" and "BaseSettings" not in base_names:
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    field_name = stmt.target.id
                    if field_name.startswith("_") or field_name == "model_config":
                        continue
                    s_line = getattr(stmt, "lineno", node.lineno)
                    e_line = getattr(stmt, "end_lineno", s_line) or s_line
                    handle = _find_covering_handle(norm_fp, s_line, e_line, packed_units)
                    if not handle:
                        continue
                    ann = _unparse(stmt.annotation)
                    key = (node.name, handle)
                    by_handle.setdefault(key, [])
                    entry = f"`{field_name}` (`{ann}`)"
                    if entry not in by_handle[key]:
                        by_handle[key].append(entry)

    if not by_handle:
        return ""

    lines: list[str] = []
    total_len = 0
    for (cls_name, handle), fields in by_handle.items():
        line = f"- Configuration / Environment Variables (`{cls_name}`): {', '.join(fields)} {handle}"
        if len(line) > max_chars and not lines:
            # Trim field list to fit budget while preserving the exact handle
            kept: list[str] = []
            for f in fields:
                cand = f"- Configuration / Environment Variables (`{cls_name}`): {', '.join([*kept, f])} {handle}"
                if len(cand) <= max_chars:
                    kept.append(f)
                else:
                    break
            if kept:
                line = f"- Configuration / Environment Variables (`{cls_name}`): {', '.join(kept)} {handle}"
            else:
                continue
        added = len(line) + (1 if lines else 0)
        if total_len + added > max_chars:
            break
        lines.append(line)
        total_len += added

    return "\n".join(lines)


def format_ml_parameter_facts(
    python_sources: dict[str, str],
    *,
    packed_units: tuple | list | None,
    max_chars: int = 500,
) -> str:
    """
    Deterministically extract ML feature lists (e.g. `features = [...]`) and
    target definitions (e.g. `df['target'] = ...`) from Python files, strictly
    restricted to statements covered by `packed_units`.
    """
    if not python_sources or not packed_units or max_chars <= 0:
        return ""

    lines: list[str] = []
    seen: set[str] = set()
    total_len = 0

    for raw_path in sorted(python_sources):
        norm_fp = normalize_repo_path(raw_path)
        source = python_sources[raw_path]
        if not source:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                s_line = getattr(node, "lineno", None)
                e_line = getattr(node, "end_lineno", s_line) or s_line
                if s_line is None:
                    continue
                for tgt in node.targets:
                    is_features = isinstance(tgt, ast.Name) and tgt.id.lower() in {
                        "features",
                        "feature_cols",
                        "feature_columns",
                        "model_features",
                    }
                    is_target = (
                        isinstance(tgt, ast.Name) and tgt.id.lower() in {"target", "y"}
                    ) or (
                        isinstance(tgt, ast.Subscript)
                        and isinstance(tgt.slice, ast.Constant)
                        and isinstance(tgt.slice.value, str)
                        and tgt.slice.value.lower() == "target"
                    )
                    if not (is_features or is_target):
                        continue
                    handle = _find_covering_handle(norm_fp, s_line, e_line, packed_units)
                    if not handle:
                        continue
                    if is_features and isinstance(node.value, (ast.List, ast.Tuple)):
                        items = [
                            str(el.value)
                            for el in node.value.elts
                            if isinstance(el, ast.Constant) and isinstance(el.value, str)
                        ]
                        if items:
                            line = f"- ML Input Features (`{tgt.id}`): {', '.join(f'`{i}`' for i in items)} {handle}"
                        else:
                            line = f"- ML Input Features (`{tgt.id}`): `{_unparse(node.value)}` {handle}"
                    elif is_target:
                        tgt_name = _unparse(tgt)
                        rhs = _unparse(node.value)
                        line = f"- ML Target Variable (`{tgt_name}`): `{rhs}` {handle}"
                    else:
                        continue

                    if line in seen:
                        continue
                    seen.add(line)
                    added = len(line) + (1 if lines else 0)
                    if total_len + added <= max_chars:
                        lines.append(line)
                        total_len += added

    return "\n".join(lines)


def format_api_parameters_fallback(
    endpoints: list[ExtractedAPIEndpoint],
    *,
    allowed_handles: set[str] | None = None,
    packed_units: tuple | list | None = None,
    reason: str | None = None,
) -> str:
    """
    Format a deterministic, source-grounded API parameter answer when LLM generation
    times out or fails. Only cites handles in allowed_handles / packed_units.
    """
    if not endpoints:
        return ""

    def _cite(fp: str, s: int, e: int) -> str:
        covered = _find_covering_handle(fp, s, e, packed_units)
        if covered:
            return covered
        h = f"[{fp}:L{s}-L{e}]" if s != e else f"[{fp}:L{s}]"
        if allowed_handles is not None and h not in allowed_handles:
            return f"`{fp}`"
        return h

    if reason == "timeout":
        header = (
            "Note: Live LLM generation exceeded the request deadline; the following "
            "verified API request parameters were extracted deterministically from "
            "repository router and schema definitions:"
        )
    elif reason:
        header = (
            f"Note: Live LLM generation failed ({reason}); the following verified API "
            "request parameters were extracted deterministically from repository router "
            "and schema definitions:"
        )
    else:
        header = (
            "Note: Deterministic fallback; the following verified API request parameters "
            "were extracted from repository router and schema definitions:"
        )

    lines = [
        header,
        "",
    ]
    for ep in endpoints:
        ep_cite = _cite(ep.file_path, ep.start_line, ep.end_line)
        schema_cite = (
            _cite(ep.body_schema.file_path, ep.body_schema.start_line, ep.body_schema.end_line)
            if ep.body_schema is not None
            else None
        )
        lines.extend(
            _format_endpoint_lines(
                ep,
                ep_cite=ep_cite,
                schema_cite=schema_cite,
                include_schema_fields=True,
            )
        )

    return "\n".join(lines)
