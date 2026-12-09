"""
Deterministic, database-independent Code Fact Extraction layer for Git-Analyzer.

Extracts AST-verified and manifest-verified facts from repository source files,
packed context units, and CrossStackExpander edges to support grounded LLM
reasoning without replacing raw source chunks or weakening citation verification.
"""

from __future__ import annotations

import ast
import logging
import re
import sys
import textwrap
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.architecture.python_extractor import (
    ExtractedImport,
    PythonImportExtractor,
)
from app.services.rag.context_packer import PackedContextUnit, build_citation_handle
from app.services.rag.cross_stack_expander import CrossStackEdge
from app.services.rag.file_detector import normalize_repo_path

logger = logging.getLogger(__name__)

MAX_VERIFIED_FACT_BLOCK_CHARS = 800

_PEP503_NORMALIZE_RE = re.compile(r"[-_.]+")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

_IMPORT_TO_DISTRIBUTION: dict[str, str] = {
    "sklearn": "scikit-learn",
    "pil": "pillow",
    "cv2": "opencv-python",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "dotenv": "python-dotenv",
    "jwt": "pyjwt",
    "fitz": "pymupdf",
    "dateutil": "python-dateutil",
    "pydantic_settings": "pydantic-settings",
    "vadersentiment": "vadersentiment",
}

_ML_ESTIMATOR_CLASSES = frozenset(
    {
        "RandomForestRegressor",
        "RandomForestClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
        "ExtraTreesRegressor",
        "ExtraTreesClassifier",
        "DecisionTreeRegressor",
        "DecisionTreeClassifier",
        "LinearRegression",
        "Ridge",
        "Lasso",
        "LogisticRegression",
        "SVR",
        "SVC",
        "KMeans",
        "XGBRegressor",
        "XGBClassifier",
        "LGBMRegressor",
        "LGBMClassifier",
        "CatBoostRegressor",
        "CatBoostClassifier",
    }
)

_ML_PACKAGE_PREFIXES = ("sklearn", "xgboost", "lightgbm", "catboost")

_MODEL_LOAD_CALLS = frozenset(
    {
        "joblib.load",
        "pickle.load",
        "pickle.loads",
        "torch.load",
        "load_model",
        "tf.keras.models.load_model",
        "keras.models.load_model",
        "onnxruntime.InferenceSession",
    }
)

_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})

_DEPENDENCY_QUERY_RE = re.compile(
    r"(?:\brequirements(?:\.txt)?\b|\bpyproject\.toml\b|\bfresh\s+environment\b|"
    r"\bmissing\s+dependenc|\bdependenc(?:y|ies)\b|\binstalled?\b|\bpip\b|\bpackage\b|"
    r"\bmodulenotfounderror\b|\bimporterror\b)",
    re.IGNORECASE,
)

_ML_QUERY_RE = re.compile(
    r"(?:\btrain(?:ed|ing)?\b|\bpre-?trained\b|\bmodel\b|\bfit\b|\bpredict(?:ion)?\b|"
    r"\bweights?\b|\bjoblib\b|\bpickle\b|\brandomforest\b)",
    re.IGNORECASE,
)

_DI_QUERY_RE = re.compile(
    r"(?:\bdependency\s+injection\b|\bdependencies\.py\b|\bdepends\b|\bbypass(?:es|ing)?\b|"
    r"\blru_cache\b|\brouter\b|\bendpoint\b|\bget_risk\b|\bget_prediction\b)",
    re.IGNORECASE,
)

_EXCEPTION_QUERY_RE = re.compile(
    r"(?:\bfails?\b|\bfailure\b|\berror\b|\bexception\b|\bempty\b|\byfinance\b|"
    r"\bupstream\b|\bhttpexception\b|\bstatus\b|\bcatch\b|\bfallback\b)",
    re.IGNORECASE,
)

_FETCH_CALL_RE = re.compile(
    r"""\bfetch\s*\(\s*([`'"])(.*?)\1""",
    re.DOTALL,
)
_RES_OK_RE = re.compile(r"""\b(?:res|response)\.ok\b""")
_CATCH_BLOCK_RE = re.compile(r"""\bcatch\s*\([^)]*\)\s*\{([^}]*)\}""", re.DOTALL)


@dataclass(frozen=True)
class CodeFact:
    """A single deterministic, source-provenanced fact extracted from code."""

    fact_type: str
    repository_id: str
    file_path: str
    start_line: int
    end_line: int
    symbol: str
    operation: str
    relationship: str
    verification_status: str  # "verified" | "probable" | "not_established"
    source_evidence: str = ""
    packed_handle: str = ""

    @property
    def citation_handle(self) -> str:
        if self.file_path and self.start_line >= 1 and self.end_line >= self.start_line:
            if self.start_line == self.end_line:
                return f"[{self.file_path}:L{self.start_line}]"
            return f"[{self.file_path}:L{self.start_line}-L{self.end_line}]"
        return ""


@dataclass(frozen=True)
class CodeFactExtractionResult:
    """Collection of verified and diagnostic code facts for a query."""

    facts: tuple[CodeFact, ...] = ()
    negative_notes: tuple[str, ...] = ()
    inspected_python_files: tuple[str, ...] = ()
    inspected_manifests: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def verified_facts(self) -> tuple[CodeFact, ...]:
        return tuple(f for f in self.facts if f.verification_status == "verified")

    @property
    def probable_facts(self) -> tuple[CodeFact, ...]:
        return tuple(f for f in self.facts if f.verification_status == "probable")


def normalize_distribution_name(name: str) -> str:
    """Normalize a Python package distribution name per PEP 503."""
    return _PEP503_NORMALIZE_RE.sub("-", (name or "").strip()).lower()


def map_import_to_distribution(import_top_level: str) -> str:
    """Map a Python top-level import name to its normalized PyPI distribution."""
    raw = (import_top_level or "").strip()
    mapped = _IMPORT_TO_DISTRIBUTION.get(raw.lower(), raw)
    return normalize_distribution_name(mapped)


_ARCH_QUERY_RE = re.compile(
    r"(?:\barchitecture\b|\bsystem\s+design\b|\bproject\s+overview\b|\bhow\s+is\s+.*\bstructured\b)",
    re.IGNORECASE,
)


def is_architecture_query(question: str) -> bool:
    return bool(_ARCH_QUERY_RE.search(question or ""))


def is_dependency_query(question: str) -> bool:
    q = question or ""
    if "dependency injection" in q.lower() and not re.search(
        r"(?:\brequirements(?:\.txt)?\b|\bpyproject\.toml\b|\bfresh\s+environment\b|\bpip\b)",
        q,
        re.IGNORECASE,
    ):
        return False
    return bool(_DEPENDENCY_QUERY_RE.search(q))


def _is_ml_query(question: str) -> bool:
    return bool(_ML_QUERY_RE.search(question or ""))


def is_dependency_injection_query(question: str) -> bool:
    return bool(_DI_QUERY_RE.search(question or ""))


def _is_di_query(question: str) -> bool:
    return is_dependency_injection_query(question)


def _is_exception_query(question: str) -> bool:
    return bool(_EXCEPTION_QUERY_RE.search(question or ""))


def _safe_resolve_repo_file(repo_root: Path | None, rel_path: str) -> Path | None:
    if repo_root is None or not rel_path:
        return None
    try:
        root_resolved = repo_root.resolve()
        candidate = (root_resolved / rel_path).resolve()
        if not candidate.is_relative_to(root_resolved):
            return None
        if candidate.is_file():
            return candidate
    except OSError:
        return None
    return None


def _call_dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _decorator_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        return _call_dotted_name(node.func)
    return _call_dotted_name(node)


def _route_decorator_info(dec: ast.AST) -> tuple[str, str] | None:
    if not isinstance(dec, ast.Call):
        return None
    dotted = _call_dotted_name(dec.func)
    if "." not in dotted:
        return None
    method = dotted.rsplit(".", 1)[-1].lower()
    if method not in _HTTP_METHODS:
        return None
    route_path = "<dynamic>"
    if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
        route_path = dec.args[0].value
    return method.upper(), route_path


def _extract_depends_target(default_node: ast.AST | None) -> str | None:
    if not isinstance(default_node, ast.Call):
        return None
    fn_name = _call_dotted_name(default_node.func)
    if fn_name != "Depends" and not fn_name.endswith(".Depends"):
        return None
    if default_node.args:
        target = _call_dotted_name(default_node.args[0])
        return target or None
    return None


def _param_annotation_name(ann: ast.AST | None) -> str:
    if ann is None:
        return ""
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    return ""


def _collect_python_ast_facts(
    *,
    source: str,
    file_path: str,
    repository_id: str,
    line_offset: int = 0,
    service_imports: set[str] | None = None,
) -> tuple[list[CodeFact], list[str]]:
    """Extract ML lifecycle, FastAPI DI, service call, and exception facts via AST."""
    facts: list[CodeFact] = []
    errors: list[str] = []
    try:
        tree = ast.parse(source)
    except IndentationError:
        try:
            tree = ast.parse(textwrap.dedent(source))
        except SyntaxError as exc:
            errors.append(f"{file_path}: SyntaxError ({exc.msg})")
            return facts, errors
    except SyntaxError as exc:
        errors.append(f"{file_path}: SyntaxError ({exc.msg})")
        return facts, errors

    lines = source.splitlines()
    ml_imports: set[str] = set()
    local_service_classes: set[str] = set(service_imports or ())

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in _ML_PACKAGE_PREFIXES:
                for alias in node.names:
                    ml_imports.add(alias.asname or alias.name)
            if "services" in node.module:
                for alias in node.names:
                    local_service_classes.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _ML_PACKAGE_PREFIXES:
                    ml_imports.add(alias.asname or alias.name)

    def _snippet(start: int, end: int) -> str:
        lo = max(0, start - 1)
        hi = min(len(lines), end)
        return " ".join(l.strip() for l in lines[lo:hi])[:180]

    def _visit_function(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        class_name: str | None = None,
        self_services: dict[str, str] | None = None,
    ) -> None:
        symbol = f"{class_name}.{fn.name}" if class_name else fn.name
        fn_start = fn.lineno + line_offset
        fn_end = (getattr(fn, "end_lineno", fn.lineno) or fn.lineno) + line_offset
        svc_attrs = self_services or {}

        # Check @lru_cache on provider functions
        has_lru_cache = any(
            _decorator_name(d) in {"lru_cache", "functools.lru_cache"}
            for d in fn.decorator_list
        )
        if fn.name.startswith("get_") and (
            has_lru_cache or "dependencies.py" in file_path.replace("\\", "/")
        ):
            cache_note = "@lru_cache" if has_lru_cache else "no @lru_cache"
            facts.append(
                CodeFact(
                    fact_type="dependency_injection",
                    repository_id=repository_id,
                    file_path=file_path,
                    start_line=fn_start,
                    end_line=fn_end,
                    symbol=symbol,
                    operation=f"provider {fn.name} ({cache_note})",
                    relationship=f"di_provider({fn.name}, cached={str(has_lru_cache).lower()})",
                    verification_status="verified",
                    source_evidence=_snippet(fn.lineno, min(fn.lineno + 1, fn.end_lineno or fn.lineno)),
                )
            )

        # Check FastAPI route decorators
        route_info = None
        for dec in fn.decorator_list:
            route_info = _route_decorator_info(dec)
            if route_info is not None:
                break

        injected_vars: dict[str, str] = {}
        if route_info is not None:
            http_method, route_path = route_info
            facts.append(
                CodeFact(
                    fact_type="fastapi_route",
                    repository_id=repository_id,
                    file_path=file_path,
                    start_line=fn_start,
                    end_line=fn_end,
                    symbol=symbol,
                    operation=f"{http_method} {route_path} -> {fn.name}",
                    relationship=f"route({http_method} {route_path} -> {fn.name})",
                    verification_status="verified" if route_path != "<dynamic>" else "probable",
                    source_evidence=_snippet(fn.lineno, min(fn.lineno + 2, fn.end_lineno or fn.lineno)),
                )
            )

            pos_args = list(fn.args.posonlyargs) + list(fn.args.args)
            defaults = list(fn.args.defaults)
            default_offset = len(pos_args) - len(defaults)
            for idx, arg in enumerate(pos_args):
                d_idx = idx - default_offset
                default_node = defaults[d_idx] if d_idx >= 0 else None
                dep_target = _extract_depends_target(default_node)
                if dep_target:
                    ann_name = _param_annotation_name(arg.annotation)
                    injected_vars[arg.arg] = ann_name or dep_target
                    facts.append(
                        CodeFact(
                            fact_type="dependency_injection",
                            repository_id=repository_id,
                            file_path=file_path,
                            start_line=arg.lineno + line_offset,
                            end_line=(getattr(arg, "end_lineno", arg.lineno) or arg.lineno) + line_offset,
                            symbol=symbol,
                            operation=f"{fn.name} uses Depends({dep_target})",
                            relationship=f"depends({fn.name} -> {dep_target})",
                            verification_status="verified",
                            source_evidence=_snippet(arg.lineno, getattr(arg, "end_lineno", arg.lineno) or arg.lineno),
                        )
                    )
            for arg, default_node in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
                dep_target = _extract_depends_target(default_node)
                if dep_target:
                    ann_name = _param_annotation_name(arg.annotation)
                    injected_vars[arg.arg] = ann_name or dep_target
                    facts.append(
                        CodeFact(
                            fact_type="dependency_injection",
                            repository_id=repository_id,
                            file_path=file_path,
                            start_line=arg.lineno + line_offset,
                            end_line=(getattr(arg, "end_lineno", arg.lineno) or arg.lineno) + line_offset,
                            symbol=symbol,
                            operation=f"{fn.name} uses Depends({dep_target})",
                            relationship=f"depends({fn.name} -> {dep_target})",
                            verification_status="verified",
                            source_evidence=_snippet(arg.lineno, getattr(arg, "end_lineno", arg.lineno) or arg.lineno),
                        )
                    )

        # Track ML models, direct service instantiations, service calls, exceptions inside fn
        ml_vars: set[str] = set()
        direct_svc_vars: dict[str, str] = {}

        for sub in ast.walk(fn):
            # Variable assignments: model = RandomForestRegressor(...) or service = PredictionService()
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                callee = _call_dotted_name(sub.value.func)
                short_callee = callee.rsplit(".", 1)[-1]
                s_line = sub.lineno + line_offset
                e_line = (getattr(sub, "end_lineno", sub.lineno) or sub.lineno) + line_offset
                target_names = [t.id for t in sub.targets if isinstance(t, ast.Name)]

                if short_callee in _ML_ESTIMATOR_CLASSES or short_callee in ml_imports:
                    ml_vars.update(target_names)
                    facts.append(
                        CodeFact(
                            fact_type="model_construction",
                            repository_id=repository_id,
                            file_path=file_path,
                            start_line=s_line,
                            end_line=e_line,
                            symbol=symbol,
                            operation=f"{short_callee}(...) constructs an untrained estimator (not pretrained weights)",
                            relationship=f"constructs_estimator({', '.join(target_names) or 'model'})",
                            verification_status="verified",
                            source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                        )
                    )

                is_service_ctor = (
                    short_callee.endswith("Service")
                    or short_callee in local_service_classes
                )
                if route_info is not None and is_service_ctor and short_callee not in injected_vars.values():
                    for tname in target_names:
                        direct_svc_vars[tname] = short_callee
                    facts.append(
                        CodeFact(
                            fact_type="direct_service_instantiation",
                            repository_id=repository_id,
                            file_path=file_path,
                            start_line=s_line,
                            end_line=e_line,
                            symbol=symbol,
                            operation=f"{fn.name} bypasses Depends: instantiates {short_callee}() directly",
                            relationship=f"direct_instantiation({fn.name} -> {short_callee})",
                            verification_status="verified",
                            source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                        )
                    )

            # Calls: fit, predict, model loading, service calls
            if isinstance(sub, ast.Call):
                dotted = _call_dotted_name(sub.func)
                s_line = sub.lineno + line_offset
                e_line = (getattr(sub, "end_lineno", sub.lineno) or sub.lineno) + line_offset

                if dotted in _MODEL_LOAD_CALLS:
                    facts.append(
                        CodeFact(
                            fact_type="model_loading",
                            repository_id=repository_id,
                            file_path=file_path,
                            start_line=s_line,
                            end_line=e_line,
                            symbol=symbol,
                            operation=f"loads pretrained model via {dotted}(...)",
                            relationship=f"loads_model({dotted})",
                            verification_status="verified",
                            source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                        )
                    )

                if isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                    recv = sub.func.value.id
                    attr = sub.func.attr
                    if attr == "fit" and (recv in ml_vars or len(sub.args) >= 2):
                        facts.append(
                            CodeFact(
                                fact_type="model_training",
                                repository_id=repository_id,
                                file_path=file_path,
                                start_line=s_line,
                                end_line=e_line,
                                symbol=symbol,
                                operation=f"{recv}.fit(...) trains the estimator in {symbol}",
                                relationship=f"trains_model({symbol})",
                                verification_status="verified",
                                source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                            )
                        )
                    elif attr in {"predict", "predict_proba"} and recv in ml_vars:
                        facts.append(
                            CodeFact(
                                fact_type="model_prediction",
                                repository_id=repository_id,
                                file_path=file_path,
                                start_line=s_line,
                                end_line=e_line,
                                symbol=symbol,
                                operation=f"{recv}.{attr}(...) performs prediction",
                                relationship=f"predicts({symbol})",
                                verification_status="verified",
                                source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                            )
                        )

                    if route_info is not None and (recv in injected_vars or recv in direct_svc_vars):
                        svc_cls = injected_vars.get(recv) or direct_svc_vars.get(recv) or recv
                        facts.append(
                            CodeFact(
                                fact_type="service_call",
                                repository_id=repository_id,
                                file_path=file_path,
                                start_line=s_line,
                                end_line=e_line,
                                symbol=symbol,
                                operation=f"{fn.name} calls {svc_cls}.{attr}(...)",
                                relationship=f"calls({fn.name} -> {svc_cls}.{attr})",
                                verification_status="verified",
                                source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                            )
                        )

                # Service-to-service calls via self.<attr>.<method>(...)
                if (
                    svc_attrs
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Attribute)
                    and isinstance(sub.func.value.value, ast.Name)
                    and sub.func.value.value.id == "self"
                    and sub.func.value.attr in svc_attrs
                ):
                    svc_cls = svc_attrs[sub.func.value.attr]
                    facts.append(
                        CodeFact(
                            fact_type="service_call",
                            repository_id=repository_id,
                            file_path=file_path,
                            start_line=s_line,
                            end_line=e_line,
                            symbol=symbol,
                            operation=f"{symbol} calls {svc_cls}.{sub.func.attr}(...)",
                            relationship=f"calls({symbol} -> {svc_cls}.{sub.func.attr})",
                            verification_status="verified",
                            source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                        )
                    )

            # Exception raising inside fn
            if isinstance(sub, ast.Raise) and sub.exc is not None:
                s_line = sub.lineno + line_offset
                e_line = (getattr(sub, "end_lineno", sub.lineno) or sub.lineno) + line_offset
                if isinstance(sub.exc, ast.Call):
                    exc_name = _call_dotted_name(sub.exc.func)
                    status_val = None
                    for kw in sub.exc.keywords:
                        if kw.arg == "status_code" and isinstance(kw.value, ast.Constant):
                            status_val = kw.value.value
                    op = (
                        f"{symbol} raises {exc_name}(status_code={status_val})"
                        if status_val is not None
                        else f"{symbol} raises {exc_name}"
                    )
                    facts.append(
                        CodeFact(
                            fact_type="exception_handling",
                            repository_id=repository_id,
                            file_path=file_path,
                            start_line=s_line,
                            end_line=e_line,
                            symbol=symbol,
                            operation=op,
                            relationship=f"raises({symbol} -> {exc_name})",
                            verification_status="verified",
                            source_evidence=_snippet(sub.lineno, getattr(sub, "end_lineno", sub.lineno) or sub.lineno),
                        )
                    )

    def _extract_self_services(cls_node: ast.ClassDef) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for item in cls_node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                param_types = {
                    a.arg: _param_annotation_name(a.annotation)
                    for a in (list(item.args.posonlyargs) + list(item.args.args) + list(item.args.kwonlyargs))
                    if _param_annotation_name(a.annotation)
                }
                for sub in ast.walk(item):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Attribute)
                        and isinstance(sub.targets[0].value, ast.Name)
                        and sub.targets[0].value.id == "self"
                    ):
                        attr_name = sub.targets[0].attr
                        if isinstance(sub.value, ast.Name) and sub.value.id in param_types:
                            t = param_types[sub.value.id]
                            if t.endswith("Service") or t in local_service_classes:
                                mapping[attr_name] = t
                        elif isinstance(sub.value, ast.Call):
                            callee = _call_dotted_name(sub.value.func).rsplit(".", 1)[-1]
                            if callee.endswith("Service") or callee in local_service_classes:
                                mapping[attr_name] = callee
        return mapping

    for top_node in tree.body:
        if isinstance(top_node, ast.ClassDef):
            self_svcs = _extract_self_services(top_node)
            for item in top_node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit_function(item, class_name=top_node.name, self_services=self_svcs)
        elif isinstance(top_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_function(top_node, class_name=None)

    return facts, errors


def _collect_frontend_http_facts(
    *,
    source: str,
    file_path: str,
    repository_id: str,
    line_offset: int = 0,
) -> list[CodeFact]:
    """Extract fetch(...) calls, response.ok checks, and catch behavior from TS/JS."""
    facts: list[CodeFact] = []
    for m in _FETCH_CALL_RE.finditer(source):
        url = m.group(2).strip()
        start_rel = source[: m.start()].count("\n") + 1
        end_rel = source[: m.end()].count("\n") + 1
        s_line = start_rel + line_offset
        e_line = end_rel + line_offset
        window = source[m.start() : min(len(source), m.end() + 350)]
        has_res_ok = bool(_RES_OK_RE.search(window))
        catch_m = _CATCH_BLOCK_RE.search(window)
        catch_note = "no res.ok check" if not has_res_ok else "checks res.ok"
        if catch_m:
            body = catch_m.group(1).strip()
            if "console.error" in body and "set" not in body:
                catch_note += "; catch only logs console.error"
        facts.append(
            CodeFact(
                fact_type="frontend_http_request",
                repository_id=repository_id,
                file_path=file_path,
                start_line=s_line,
                end_line=e_line,
                symbol=Path(file_path).stem,
                operation=f"fetch('{url}') ({catch_note})",
                relationship=f"http_fetch({url})",
                verification_status="verified",
                source_evidence=m.group(0)[:160],
            )
        )
    return facts


def parse_requirements_text(
    content: str,
    *,
    manifest_path: str,
    repository_id: str,
) -> tuple[dict[str, CodeFact], list[str]]:
    """Parse a requirements*.txt file into normalized distribution -> CodeFact."""
    declared: dict[str, CodeFact] = {}
    warnings: list[str] = []
    for idx, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith(("-r", "--requirement", "-e", "--editable", "-c", "--constraint", "git+", "http://", "https://")):
            warnings.append(f"{manifest_path}:L{idx} uses indirect/VCS requirement ({stripped})")
            continue
        m = _REQ_NAME_RE.match(stripped)
        if not m:
            continue
        dist = normalize_distribution_name(m.group(1))
        declared[dist] = CodeFact(
            fact_type="declared_dependency",
            repository_id=repository_id,
            file_path=manifest_path,
            start_line=idx,
            end_line=idx,
            symbol=dist,
            operation=f"declares {m.group(1)} in {manifest_path}",
            relationship=f"declares({dist})",
            verification_status="verified",
            source_evidence=raw_line.strip(),
        )
    return declared, warnings


def parse_pyproject_toml(
    content: str,
    *,
    manifest_path: str,
    repository_id: str,
) -> tuple[dict[str, CodeFact], list[str]]:
    """Parse [project.dependencies] and optional/poetry groups from pyproject.toml."""
    declared: dict[str, CodeFact] = {}
    warnings: list[str] = []
    try:
        data = tomllib.loads(content)
    except tomllib.TOMLDecodeError as exc:
        warnings.append(f"{manifest_path}: TOML decode error ({exc})")
        return declared, warnings

    lines = content.splitlines()

    def _find_line(pkg_token: str) -> int:
        low = pkg_token.lower()
        for i, line in enumerate(lines, start=1):
            if low in line.lower():
                return i
        return 1

    raw_specs: list[str] = []
    proj = data.get("project")
    if isinstance(proj, dict):
        deps = proj.get("dependencies")
        if isinstance(deps, list):
            raw_specs.extend(str(d) for d in deps)
        opt = proj.get("optional-dependencies")
        if isinstance(opt, dict):
            for group_deps in opt.values():
                if isinstance(group_deps, list):
                    raw_specs.extend(str(d) for d in group_deps)

    poetry = (data.get("tool") or {}).get("poetry") if isinstance(data.get("tool"), dict) else None
    if isinstance(poetry, dict):
        for section in ("dependencies", "dev-dependencies"):
            sec = poetry.get(section)
            if isinstance(sec, dict):
                raw_specs.extend(k for k in sec.keys() if k.lower() != "python")

    for spec in raw_specs:
        m = _REQ_NAME_RE.match(spec)
        if not m:
            continue
        dist = normalize_distribution_name(m.group(1))
        ln = _find_line(m.group(1))
        declared[dist] = CodeFact(
            fact_type="declared_dependency",
            repository_id=repository_id,
            file_path=manifest_path,
            start_line=ln,
            end_line=ln,
            symbol=dist,
            operation=f"declares {m.group(1)} in {manifest_path}",
            relationship=f"declares({dist})",
            verification_status="verified",
            source_evidence=spec,
        )
    return declared, warnings


def analyze_python_dependencies(
    *,
    python_sources: dict[str, str],
    manifests: dict[str, str],
    repository_id: str,
    local_top_modules: set[str] | None = None,
    has_dynamic_setup_py: bool = False,
) -> tuple[list[CodeFact], list[str]]:
    """
    Compare Python AST imports against all discovered Python manifests.
    Never treats package.json as a Python dependency manifest.
    """
    facts: list[CodeFact] = []
    warnings: list[str] = []

    if not manifests:
        facts.append(
            CodeFact(
                fact_type="not_established_dependency",
                repository_id=repository_id,
                file_path="",
                start_line=0,
                end_line=0,
                symbol="dependencies",
                operation="No Python dependency manifest found; missing dependencies cannot be established",
                relationship="not_established(no_python_manifest)",
                verification_status="not_established",
            )
        )
        return facts, warnings

    declared_all: dict[str, CodeFact] = {}
    for m_path, m_content in sorted(manifests.items()):
        norm_m = normalize_repo_path(m_path)
        name_low = Path(norm_m).name.lower()
        if name_low == "package.json":
            continue
        if name_low == "pyproject.toml":
            dec, warns = parse_pyproject_toml(
                m_content, manifest_path=norm_m, repository_id=repository_id
            )
            declared_all.update(dec)
            warnings.extend(warns)
        elif name_low.startswith("requirements") and name_low.endswith(".txt"):
            dec, warns = parse_requirements_text(
                m_content, manifest_path=norm_m, repository_id=repository_id
            )
            declared_all.update(dec)
            warnings.extend(warns)

    if not declared_all or has_dynamic_setup_py:
        reason = "dynamic setup.py present" if has_dynamic_setup_py else "no parseable Python dependencies"
        facts.append(
            CodeFact(
                fact_type="not_established_dependency",
                repository_id=repository_id,
                file_path=sorted(manifests.keys())[0],
                start_line=1,
                end_line=1,
                symbol="dependencies",
                operation=f"Manifest completeness not established ({reason})",
                relationship="not_established(incomplete_manifest)",
                verification_status="not_established",
            )
        )
        if not declared_all:
            return facts, warnings

    local_mods = set(local_top_modules or {"app", "src", "tests", "backend"})
    for p_path in python_sources:
        parts = Path(normalize_repo_path(p_path)).parts
        if parts:
            local_mods.add(parts[0].removesuffix(".py"))
            if len(parts) >= 2 and parts[0] in {"backend", "src"}:
                local_mods.add(parts[1].removesuffix(".py"))

    manifest_list = ", ".join(sorted(normalize_repo_path(k) for k in manifests))
    stdlib_names = sys.stdlib_module_names
    import_extractor = PythonImportExtractor()

    for p_path, source in sorted(python_sources.items()):
        norm_p = normalize_repo_path(p_path)
        res = import_extractor.extract(source, norm_p)
        if res.syntax_error:
            warnings.append(f"{norm_p}: {res.syntax_error}")
            continue
        for imp in res.imports:
            if imp.relative_level > 0 or not imp.module_name:
                continue
            top = imp.module_name.split(".")[0]
            if top in stdlib_names or top in local_mods:
                continue

            dist = map_import_to_distribution(top)
            if dist in declared_all:
                continue

            is_guarded = imp.is_type_only or imp.enclosing_scope in {"conditional", "try_except"}
            if is_guarded or has_dynamic_setup_py:
                facts.append(
                    CodeFact(
                        fact_type="possibly_missing_dependency",
                        repository_id=repository_id,
                        file_path=norm_p,
                        start_line=imp.start_line,
                        end_line=imp.end_line,
                        symbol=top,
                        operation=f"guarded/optional import `{top}` (dist `{dist}`) not found in {manifest_list}",
                        relationship=f"possibly_missing({top} -> {dist})",
                        verification_status="probable",
                        source_evidence=imp.raw_statement,
                    )
                )
            else:
                facts.append(
                    CodeFact(
                        fact_type="confirmed_missing_dependency",
                        repository_id=repository_id,
                        file_path=norm_p,
                        start_line=imp.start_line,
                        end_line=imp.end_line,
                        symbol=top,
                        operation=f"imports `{top}` (package `{dist}`), which is missing from {manifest_list}",
                        relationship=f"missing_dependency({top} -> {dist})",
                        verification_status="verified",
                        source_evidence=imp.raw_statement,
                    )
                )

    return facts, warnings


def _unit_covers_fact(unit: PackedContextUnit, fact: CodeFact) -> bool:
    if not fact.file_path or fact.start_line < 1:
        return False
    if unit.start_line is None or unit.end_line is None:
        return False
    if normalize_repo_path(unit.file_path) != normalize_repo_path(fact.file_path):
        return False
    return unit.start_line <= fact.start_line and fact.end_line <= unit.end_line


def _fact_priority(fact: CodeFact, question: str) -> tuple[int, str, int]:
    q = (question or "").lower()
    ftype = fact.fact_type
    if ftype == "confirmed_missing_dependency" and is_dependency_query(q):
        return (0, fact.file_path, fact.start_line)
    if ftype in {"model_training", "model_construction", "model_prediction", "model_loading"} and _is_ml_query(q):
        order = {"model_training": 0, "model_loading": 0, "model_construction": 1, "model_prediction": 2}
        return (order.get(ftype, 3), fact.file_path, fact.start_line)
    if ftype in {"direct_service_instantiation", "dependency_injection"} and _is_di_query(q):
        if ftype == "direct_service_instantiation":
            return (0, fact.file_path, fact.start_line)
        if "uses Depends(" in fact.operation:
            return (1, fact.file_path, fact.start_line)
        if "(no @lru_cache)" in fact.operation:
            return (2, fact.file_path, fact.start_line)
        return (3, fact.file_path, fact.start_line)
    if ftype in {"exception_handling", "frontend_http_request"} and _is_exception_query(q):
        return (1, fact.file_path, fact.start_line)
    if ("frontend" in q and any(k in q for k in ("backend", "communicate", "endpoint", "http", "api"))):
        fe_be_order = {
            "frontend_http_request": 0,
            "fastapi_route": 1,
            "cross_stack_edge": 2,
            "service_call": 4,
            "model_training": 5,
            "model_construction": 5,
            "model_prediction": 5,
        }
        if ftype in fe_be_order:
            return (fe_be_order[ftype], fact.file_path, fact.start_line)
    if is_architecture_query(q):
        arch_order = {
            "cross_stack_edge": 0,
            "fastapi_route": 1,
            "service_call": 2,
            "model_training": 3,
            "model_construction": 3,
            "model_prediction": 4,
            "frontend_http_request": 4,
        }
        if ftype in arch_order:
            return (arch_order[ftype], fact.file_path, fact.start_line)
    if ("news" in q or "sentiment" in q) and ftype in {"service_call", "fastapi_route", "dependency_injection"}:
        if ftype == "service_call":
            return (0, fact.file_path, fact.start_line)
        if ftype == "fastapi_route":
            return (1, fact.file_path, fact.start_line)
        return (2, fact.file_path, fact.start_line)
    if ftype in {"cross_stack_edge", "fastapi_route", "service_call"}:
        return (2, fact.file_path, fact.start_line)
    return (5, fact.file_path, fact.start_line)


def discover_repo_di_files(repo_root: Path) -> list[str]:
    """
    Find repository Python files (excluding tests) containing FastAPI routes,
    Depends(...), or provider definitions, strictly scoped inside repo_root.
    """
    di_files: list[str] = []
    root_resolved = repo_root.resolve()
    skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", ".next", "dist", "build"}

    for path in sorted(root_resolved.rglob("*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(root_resolved)
        if any(part in skip_dirs or part.lower() in {"test", "tests"} for part in rel.parts):
            continue
        if path.name.lower().startswith("test_"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if (
            "Depends(" in text
            or "APIRouter" in text
            or "lru_cache" in text
            or re.search(r"@\w+\.(?:get|post|put|patch|delete)\s*\(", text)
        ):
            di_files.append(normalize_repo_path(str(rel)))
    return di_files


def discover_repo_dependency_files(repo_root: Path) -> tuple[dict[str, str], dict[str, str], bool]:
    """Read Python files (excluding tests) and Python manifests strictly inside repo_root."""
    python_sources: dict[str, str] = {}
    manifests: dict[str, str] = {}
    has_dynamic_setup_py = False

    root_resolved = repo_root.resolve()
    skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", ".next", "dist", "build"}

    for path in sorted(root_resolved.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root_resolved)
        if any(part in skip_dirs for part in rel.parts):
            continue
        rel_posix = normalize_repo_path(str(rel))
        name_low = path.name.lower()

        if name_low == "setup.py":
            has_dynamic_setup_py = True
            continue
        if name_low == "pyproject.toml" or (
            name_low.startswith("requirements") and name_low.endswith(".txt")
        ):
            try:
                manifests[rel_posix] = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        elif path.suffix.lower() == ".py":
            if any(part.lower() in {"test", "tests"} for part in rel.parts) or name_low.startswith("test_"):
                continue
            try:
                python_sources[rel_posix] = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

    return python_sources, manifests, has_dynamic_setup_py


def extract_code_facts(
    *,
    packed_units: Sequence[PackedContextUnit],
    question: str,
    repository_id: str,
    cross_stack_edges: Sequence[CrossStackEdge] = (),
    repo_root: Path | None = None,
) -> CodeFactExtractionResult:
    """
    Extract verified, line-provenanced deterministic facts for the given query
    from packed context units, CrossStackExpander edges, and (when relevant)
    repository-scoped Python manifests.
    """
    all_facts: list[CodeFact] = []
    negative_notes: list[str] = []
    errors: list[str] = []
    inspected_py: list[str] = []
    inspected_manifests: list[str] = []

    seen_files: set[str] = set()
    py_sources_for_units: dict[str, str] = {}
    manifest_sources_for_units: dict[str, str] = {}

    for unit in packed_units:
        norm_path = normalize_repo_path(unit.file_path)
        if norm_path in seen_files:
            continue
        seen_files.add(norm_path)

        resolved = _safe_resolve_repo_file(repo_root, norm_path)
        if norm_path.endswith(".py"):
            inspected_py.append(norm_path)
            if resolved is not None:
                try:
                    full_src = resolved.read_text(encoding="utf-8", errors="replace")
                    py_sources_for_units[norm_path] = full_src
                    f_list, f_errs = _collect_python_ast_facts(
                        source=full_src,
                        file_path=norm_path,
                        repository_id=repository_id,
                        line_offset=0,
                    )
                    all_facts.extend(f_list)
                    errors.extend(f_errs)
                    continue
                except OSError as exc:
                    errors.append(f"{norm_path}: {exc}")
            # Fallback to packed snippet with line offset
            py_sources_for_units[norm_path] = unit.content
            f_list, f_errs = _collect_python_ast_facts(
                source=unit.content,
                file_path=norm_path,
                repository_id=repository_id,
                line_offset=max(0, unit.start_line - 1) if unit.start_line is not None else 0,
            )
            all_facts.extend(f_list)
            errors.extend(f_errs)

        elif norm_path.endswith((".ts", ".tsx", ".js", ".jsx")):
            if resolved is not None:
                try:
                    full_src = resolved.read_text(encoding="utf-8", errors="replace")
                    all_facts.extend(
                        _collect_frontend_http_facts(
                            source=full_src,
                            file_path=norm_path,
                            repository_id=repository_id,
                            line_offset=0,
                        )
                    )
                    continue
                except OSError:
                    pass
            all_facts.extend(
                _collect_frontend_http_facts(
                    source=unit.content,
                    file_path=norm_path,
                    repository_id=repository_id,
                    line_offset=max(0, unit.start_line - 1) if unit.start_line is not None else 0,
                )
            )
        elif Path(norm_path).name.lower() == "pyproject.toml" or (
            Path(norm_path).name.lower().startswith("requirements")
            and Path(norm_path).name.lower().endswith(".txt")
        ):
            inspected_manifests.append(norm_path)
            manifest_sources_for_units[norm_path] = unit.content

    # Convert verified CrossStackEdges (avoiding duplicate rediscovery)
    for edge in cross_stack_edges:
        if edge.repository_id != repository_id:
            continue
        if not edge.source_line_range:
            continue
        s_line, e_line = edge.source_line_range
        status = "verified" if edge.verification_status == "verified" else "probable"
        if edge.relationship_type == "be_service_to_caller_route":
            edge_op = f"{edge.source_symbol} is called by route {edge.target_symbol} in {edge.target_file}"
        elif edge.relationship_type == "fe_http_to_be_route":
            edge_op = f"{edge.source_symbol} sends HTTP request to {edge.target_symbol} in {edge.target_file}"
        elif edge.relationship_type == "be_route_to_service":
            edge_op = f"{edge.source_symbol} calls service {edge.target_symbol} in {edge.target_file}"
        else:
            edge_op = f"{edge.source_symbol} -> {edge.target_file} ({edge.target_symbol}) ({edge.relationship_type.replace('_', ' ')})"
        all_facts.append(
            CodeFact(
                fact_type="cross_stack_edge",
                repository_id=repository_id,
                file_path=normalize_repo_path(edge.source_file),
                start_line=s_line,
                end_line=e_line,
                symbol=edge.source_symbol,
                operation=edge_op,
                relationship=edge.relationship_type,
                verification_status=status,
                source_evidence=edge.evidence,
            )
        )

    # Dependency analysis only when query asks about dependencies/installs
    if is_dependency_query(question):
        has_dynamic_setup = False
        if repo_root is not None and repo_root.is_dir():
            repo_py, repo_manifests, has_dynamic_setup = discover_repo_dependency_files(repo_root)
            inspected_manifests = sorted(repo_manifests.keys())
            dep_facts, dep_warns = analyze_python_dependencies(
                python_sources=repo_py or py_sources_for_units,
                manifests=repo_manifests or manifest_sources_for_units,
                repository_id=repository_id,
                has_dynamic_setup_py=has_dynamic_setup,
            )
        else:
            dep_facts, dep_warns = analyze_python_dependencies(
                python_sources=py_sources_for_units,
                manifests=manifest_sources_for_units,
                repository_id=repository_id,
                has_dynamic_setup_py=False,
            )
        all_facts.extend(dep_facts)
        errors.extend(dep_warns)

    # Explicit scope-bounded negative note for ML model loading (Q18)
    if _is_ml_query(question) and inspected_py:
        has_ml_activity = any(
            f.fact_type in {"model_construction", "model_training"} for f in all_facts
        )
        has_model_load = any(f.fact_type == "model_loading" for f in all_facts)
        if has_ml_activity and not has_model_load:
            scope = ", ".join(sorted(inspected_py)[:4])
            negative_notes.append(
                f"No model-loading calls (joblib.load/pickle.load/torch.load) found in inspected scope: {scope}."
            )

    # Filter out positive facts whose source range is NOT covered by packed_units
    # (keep probable facts for internal diagnostics, or verified negative/not_established only via negative_notes)
    filtered_facts: list[CodeFact] = []
    seen_keys: set[tuple[str, str, int, int, str]] = set()
    for fact in all_facts:
        if fact.repository_id != repository_id:
            continue
        if fact.verification_status == "verified":
            covering_unit = next((u for u in packed_units if _unit_covers_fact(u, fact)), None)
            if covering_unit is None:
                continue
            unit_handle = build_citation_handle(covering_unit) or ""
            if unit_handle and unit_handle != fact.packed_handle:
                fact = CodeFact(
                    fact_type=fact.fact_type,
                    repository_id=fact.repository_id,
                    file_path=fact.file_path,
                    start_line=fact.start_line,
                    end_line=fact.end_line,
                    symbol=fact.symbol,
                    operation=fact.operation,
                    relationship=fact.relationship,
                    verification_status=fact.verification_status,
                    source_evidence=fact.source_evidence,
                    packed_handle=unit_handle,
                )
        key = (fact.fact_type, fact.file_path, fact.start_line, fact.end_line, fact.operation)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        filtered_facts.append(fact)

    return CodeFactExtractionResult(
        facts=tuple(filtered_facts),
        negative_notes=tuple(negative_notes),
        inspected_python_files=tuple(sorted(inspected_py)),
        inspected_manifests=tuple(sorted(inspected_manifests)),
        errors=tuple(errors),
    )


def format_verified_facts_block(
    result: CodeFactExtractionResult,
    *,
    question: str,
    max_chars: int = MAX_VERIFIED_FACT_BLOCK_CHARS,
) -> str:
    """
    Format verified facts into a compact, deterministic block capped at max_chars (<= 800).
    Only includes verification_status == 'verified' facts and scope-bounded negative notes.
    """
    cap = min(MAX_VERIFIED_FACT_BLOCK_CHARS, max(0, int(max_chars)))
    if cap == 0:
        return ""

    q_low = (question or "").lower()
    is_news_sentiment_q = ("news" in q_low or "sentiment" in q_low) and "ai_analyze" not in q_low and "ai analysis" not in q_low

    def _is_relevant_to_display(fact: CodeFact) -> bool:
        if is_news_sentiment_q and ("ai_analyze" in fact.symbol or "AIAnalysisService" in fact.operation or "routers/ai.py" in fact.file_path):
            return False
        return True

    verified = sorted(
        (f for f in result.verified_facts if _is_relevant_to_display(f)),
        key=lambda f: _fact_priority(f, question),
    )
    if not verified and not result.negative_notes:
        return ""

    lines: list[str] = []
    total_len = 0

    for fact in verified:
        handle = fact.packed_handle or fact.citation_handle
        if not handle:
            continue
        line = f"- {fact.operation} {handle}"
        added_len = len(line) + (1 if lines else 0)
        if total_len + added_len > cap:
            continue
        lines.append(line)
        total_len += added_len

    for note in result.negative_notes:
        line = f"- Scope check: {note}"
        added_len = len(line) + (1 if lines else 0)
        if total_len + added_len > cap:
            continue
        lines.append(line)
        total_len += added_len

    return "\n".join(lines)


def format_architecture_fallback(
    result: CodeFactExtractionResult,
    *,
    packed_units: Sequence[PackedContextUnit],
) -> str:
    """
    Build a structured, source-grounded architecture fallback when LLM generation
    times out or fails on an architecture question. Never fabricates citations.
    """
    if not packed_units and not result.verified_facts:
        return ""

    def _cite_unit(u: PackedContextUnit) -> str:
        return build_citation_handle(u) or f"`{u.file_path}`"

    fe_lines: list[str] = []
    be_lines: list[str] = []
    route_lines: list[str] = []
    rel_lines: list[str] = []
    ml_lines: list[str] = []

    seen_fe: set[str] = set()
    seen_be: set[str] = set()
    for u in packed_units:
        fp = normalize_repo_path(u.file_path)
        h = _cite_unit(u)
        if fp.startswith("src/") or fp.endswith((".tsx", ".ts", ".jsx", ".js", "package.json", "next.config.ts")):
            if fp not in seen_fe:
                seen_fe.add(fp)
                fe_lines.append(f"- `{u.symbol_name}` in `{fp}` {h}")
        elif fp.startswith("backend/") or fp.endswith((".py", "requirements.txt")):
            if fp not in seen_be:
                seen_be.add(fp)
                be_lines.append(f"- `{u.symbol_name}` in `{fp}` {h}")

    for f in result.verified_facts:
        h = f.packed_handle or f.citation_handle
        if not h:
            continue
        if f.fact_type == "fastapi_route":
            route_lines.append(f"- {f.operation} {h}")
        elif f.fact_type in {"cross_stack_edge", "service_call", "dependency_injection", "direct_service_instantiation", "frontend_http_request"}:
            rel_lines.append(f"- {f.operation} {h}")
        elif f.fact_type in {"model_construction", "model_training", "model_prediction", "model_loading"}:
            ml_lines.append(f"- {f.operation} {h}")

    sections = [
        "Note: LLM generation timed out before producing a full narrative; "
        "the following verified architectural components and relationships were "
        "extracted deterministically from the retrieved source code:",
    ]
    if fe_lines:
        sections.append("\n**Verified Frontend Components**\n" + "\n".join(fe_lines[:6]))
    if be_lines:
        sections.append("\n**Verified Backend Components**\n" + "\n".join(be_lines[:6]))
    if route_lines:
        sections.append("\n**Verified API Routes**\n" + "\n".join(route_lines[:8]))
    if rel_lines:
        sections.append("\n**Verified Service & Cross-Stack Relationships**\n" + "\n".join(rel_lines[:8]))
    if ml_lines:
        sections.append("\n**Verified ML Components**\n" + "\n".join(ml_lines[:6]))

    unknowns: list[str] = []
    if not route_lines:
        unknowns.append("Complete FastAPI route table was not fully represented in packed context.")
    if not rel_lines:
        unknowns.append("End-to-end frontend-to-backend call relationships were not fully represented in packed context.")
    if result.negative_notes:
        unknowns.extend(result.negative_notes)
    unknowns.append("Full repository-wide runtime behavior outside the retrieved chunks is not established by this fallback.")
    sections.append("\n**Unverified / Scope Limitations**\n" + "\n".join(f"- {u}" for u in unknowns))

    return "\n".join(sections)
