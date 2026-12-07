"""Conservatively compose statically declared FastAPI router prefixes."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import replace

from app.services.architecture.api_extractor import DiscoveredEndpoint, normalize_route_path


def _literal_prefix(node: ast.AST | None) -> str | None:
    if node is None:
        return ""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _join_paths(*parts: str) -> str:
    joined = "/".join(part.strip("/") for part in parts if part.strip("/"))
    return normalize_route_path("/" + joined) if joined else "/"


def resolve_fastapi_route_prefixes(
    files: dict[str, str], endpoints: list[DiscoveredEndpoint]
) -> list[DiscoveredEndpoint]:
    """Fill effective paths only when an unambiguous static app mount is proven.

    Supported imports are absolute Python imports resolving uniquely to a source file.
    Dynamic prefixes, unresolved imports, repeated mounts, and ambiguous module matches
    remain unresolved. Endpoint ``route_path`` is retained as the decorator path.
    """
    normalized_files = {name.replace("\\", "/").lstrip("/"): value for name, value in files.items()}
    module_paths: dict[str, list[str]] = defaultdict(list)
    for path in normalized_files:
        if path.endswith(".py"):
            module_paths[path[:-3].replace("/", ".")].append(path)

    parsed: dict[str, ast.Module] = {}
    for path, source in normalized_files.items():
        try:
            parsed[path] = ast.parse(source)
        except SyntaxError:
            continue

    def resolve_module(module: str) -> str | None:
        choices = [
            p
            for name, paths in module_paths.items()
            if name == module or name.endswith("." + module)
            for p in paths
        ]
        return choices[0] if len(set(choices)) == 1 else None

    imports: dict[str, dict[str, tuple[str, str | None]]] = {}
    for path, tree in parsed.items():
        aliases: dict[str, tuple[str, str | None]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local_name = alias.asname or alias.name.split(".")[0]
                    module = alias.name if alias.asname else alias.name.split(".")[0]
                    aliases[local_name] = (module, None)
            elif isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    aliases[alias.asname or alias.name] = (node.module, alias.name)
        imports[path] = aliases

    def target_for(path: str, expression: str) -> tuple[str, str] | None:
        parts = expression.split(".")
        binding = imports.get(path, {}).get(parts[0])
        if binding is None:
            return None
        module, imported = binding
        if imported is None:
            target = resolve_module(module)
            return (target, ".".join(parts[1:])) if target and len(parts) > 1 else None
        # from package import module.router, or from package.module import router
        module_target = resolve_module(f"{module}.{imported}")
        if module_target:
            if len(parts) > 1:
                return module_target, ".".join(parts[1:])
            return module_target, "router"
        module_target = resolve_module(module)
        if module_target and (len(parts) == 1 or parts[1] == imported):
            return module_target, ".".join(parts[2:]) or imported
        return None

    # Edges are (parent file, parent router variable) -> child router, prefix, provenance.
    edges: dict[tuple[str, str], list[tuple[str, str, str | None, str]]] = defaultdict(list)
    roots: list[tuple[str, str, str | None, str]] = []
    router_prefixes: dict[tuple[str, str], tuple[str | None, str]] = {}
    for path, tree in parsed.items():
        app_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                    names = [t.id for t in targets if isinstance(t, ast.Name)]
                    if value.func.id == "FastAPI":
                        app_names.update(names)
                    elif value.func.id == "APIRouter" and names:
                        prefix_node = next(
                            (kw.value for kw in value.keywords if kw.arg == "prefix"), None
                        )
                        prefix = _literal_prefix(prefix_node)
                        router_prefixes[(path, names[0])] = (prefix, f"{path}:{node.lineno}")
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "include_router":
                continue
            receiver = ast.unparse(node.func.value)
            child_expr = ast.unparse(node.args[0]) if node.args else ""
            prefix_node = next((kw.value for kw in node.keywords if kw.arg == "prefix"), None)
            prefix = _literal_prefix(prefix_node)
            if not child_expr:
                continue
            provenance = f"{path}:{node.lineno}"
            target = target_for(path, child_expr)
            if target is None:
                continue
            if receiver in app_names:
                roots.append((target[0], target[1], prefix, provenance))
            else:
                edges[(path, receiver)].append((target[0], target[1], prefix, provenance))

    results: list[DiscoveredEndpoint] = []
    for endpoint in endpoints:
        if endpoint.framework != "fastapi":
            results.append(endpoint)
            continue
        source_file = endpoint.file_path.replace("\\", "/").lstrip("/")
        declared = endpoint.original_route_path or endpoint.route_path
        router_expr = endpoint.router_expression or ""
        if not router_expr or declared == "<dynamic>":
            results.append(endpoint)
            continue
        if router_expr in {"app", "application"}:
            results.append(
                replace(
                    endpoint,
                    effective_route_path=normalize_route_path(declared),
                    effective_route_status="resolved",
                )
            )
            continue
        if (source_file, router_expr) not in router_prefixes:
            results.append(endpoint)
            continue

        paths: list[tuple[str, tuple[str, ...]]] = []
        for root_file, root_router, root_prefix, root_provenance in roots:
            root_router_prefix, root_router_provenance = router_prefixes.get(
                (root_file, root_router), ("", "")
            )
            root_evidence = (root_provenance,)
            if root_router_provenance:
                root_evidence += (root_router_provenance,)
            queue = deque(
                [
                    (
                        root_file,
                        root_router,
                        (
                            _join_paths(root_prefix, root_router_prefix)
                            if root_prefix is not None and root_router_prefix is not None
                            else None
                        ),
                        root_evidence,
                        frozenset(),
                    )
                ]
            )
            while queue:
                current_file, current_router, current_prefix, provenance, seen = queue.popleft()
                key = (current_file, current_router)
                if key in seen:
                    continue
                if key == (source_file, router_expr):
                    paths.append((current_prefix, provenance))
                    continue
                for (
                    child_file,
                    child_router,
                    nested_prefix,
                    nested_provenance,
                ) in edges.get(key, []):
                    child_router_prefix, child_prefix_provenance = router_prefixes.get(
                        (child_file, child_router), ("", "")
                    )
                    next_provenance = provenance + (nested_provenance,)
                    if child_prefix_provenance:
                        next_provenance += (child_prefix_provenance,)
                    queue.append(
                        (
                            child_file,
                            child_router,
                            (
                                _join_paths(
                                    current_prefix, nested_prefix, child_router_prefix
                                )
                                if current_prefix is not None
                                and nested_prefix is not None
                                and child_router_prefix is not None
                                else None
                            ),
                            next_provenance,
                            seen | {key},
                        )
                    )

        if len(paths) != 1:
            results.append(endpoint)
            continue
        mount_prefix, provenance = paths[0]
        if mount_prefix is None:
            results.append(endpoint)
            continue
        effective = _join_paths(mount_prefix, declared)
        all_provenance = tuple(p for p in provenance if p)
        results.append(
            replace(
                endpoint,
                effective_route_path=effective,
                effective_route_status="resolved",
                route_prefix_provenance=all_provenance,
            )
        )
    return results
