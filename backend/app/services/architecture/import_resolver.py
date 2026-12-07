from __future__ import annotations

import json
import logging
import posixpath
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from app.services.architecture.python_extractor import ExtractedImport

logger = logging.getLogger(__name__)

NODE_BUILTINS = frozenset(
    {
        "assert",
        "async_hooks",
        "buffer",
        "child_process",
        "cluster",
        "console",
        "constants",
        "crypto",
        "dgram",
        "diagnostics_channel",
        "dns",
        "domain",
        "events",
        "fs",
        "fs/promises",
        "http",
        "http2",
        "https",
        "inspector",
        "module",
        "net",
        "os",
        "path",
        "path/posix",
        "path/win32",
        "perf_hooks",
        "process",
        "punycode",
        "querystring",
        "readline",
        "repl",
        "stream",
        "stream/consumers",
        "stream/promises",
        "stream/web",
        "string_decoder",
        "sys",
        "timers",
        "timers/promises",
        "tls",
        "trace_events",
        "tty",
        "url",
        "util",
        "util/types",
        "v8",
        "vm",
        "wasi",
        "worker_threads",
        "zlib",
    }
)


class ResolutionStatus:
    INTERNAL = "RESOLVED_INTERNAL"
    THIRD_PARTY = "RESOLVED_THIRD_PARTY"
    UNRESOLVED = "UNRESOLVED"
    AMBIGUOUS = "AMBIGUOUS"
    UNMANIFESTED_THIRD_PARTY = "UNMANIFESTED_THIRD_PARTY"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class ResolvedImport:
    extracted: ExtractedImport
    resolution_status: str
    resolved_target_file: str | None = None
    manifest_source: str | None = None
    is_standard_library: bool = False
    resolution_notes: str = ""


class ImportResolver:
    """
    Deterministic import resolution service.
    Resolves syntactic imports against actual repository files, manifests, and path aliases.
    """

    def __init__(
        self,
        repository_files: set[str],
        manifest_dependencies: dict[str, str] | None = None,
        tsconfig_paths: dict[str, list[str]] | None = None,
        tsconfig_base_url: str = ".",
    ) -> None:
        # Normalize all repo files to forward-slash relative paths
        self.repo_files: set[str] = {f.replace("\\", "/").lstrip("/") for f in repository_files}
        self.manifest_deps: dict[str, str] = manifest_dependencies or {}
        self.tsconfig_paths: dict[str, list[str]] = tsconfig_paths or {}
        self.tsconfig_base_url: str = tsconfig_base_url.replace("\\", "/").strip("./")

        # Discover candidate root prefixes for absolute Python imports
        self._python_roots: list[str] = [""]
        for candidate in ("backend", "src", "app", "lib", "backend/app", "src/app"):
            if any(f.startswith(candidate + "/") for f in self.repo_files):
                self._python_roots.append(candidate)

    def resolve(self, item: ExtractedImport) -> ResolvedImport:
        source_ext = posixpath.splitext(item.source_file)[1].lower()

        if source_ext in (".py", ".pyw"):
            return self._resolve_python(item)
        elif source_ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"):
            return self._resolve_js_ts(item)
        else:
            return ResolvedImport(
                extracted=item,
                resolution_status="UNSUPPORTED",
                resolution_notes=f"Unsupported file extension '{source_ext}'",
            )

    def _resolve_python(self, item: ExtractedImport) -> ResolvedImport:
        module = item.module_name
        rel_level = item.relative_level

        # Future imports
        if item.import_kind == "future" or module == "__future__":
            return ResolvedImport(
                extracted=item,
                resolution_status="RESOLVED_THIRD_PARTY",
                is_standard_library=True,
                resolution_notes="Python __future__ pseudo-module",
            )

        if not module and rel_level == 0:
            return ResolvedImport(
                extracted=item,
                resolution_status="UNRESOLVED",
                resolution_notes="Empty module specifier",
            )

        # 1. Relative Python imports
        if rel_level > 0:
            source_dir = posixpath.dirname(item.source_file.replace("\\", "/"))
            # Step up relative_level - 1 directories
            curr = source_dir
            for _ in range(rel_level - 1):
                curr = posixpath.dirname(curr)

            # Build relative target path
            rel_mod_path = module.replace(".", "/") if module else ""
            target_base = posixpath.normpath(posixpath.join(curr, rel_mod_path)).replace("\\", "/")

            candidates: list[str] = []
            if target_base and target_base != ".":
                candidates.extend(
                    [
                        f"{target_base}.py",
                        f"{target_base}/__init__.py",
                    ]
                )
                if item.symbol_name:
                    candidates.extend(
                        [
                            f"{target_base}/{item.symbol_name}.py",
                            f"{target_base}/{item.symbol_name}/__init__.py",
                        ]
                    )
            elif item.symbol_name:
                candidates.extend(
                    [
                        f"{curr}/{item.symbol_name}.py" if curr else f"{item.symbol_name}.py",
                        f"{curr}/{item.symbol_name}/__init__.py"
                        if curr
                        else f"{item.symbol_name}/__init__.py",
                    ]
                )

            matches = [c for c in candidates if c in self.repo_files]
            if len(matches) == 1:
                return ResolvedImport(
                    extracted=item,
                    resolution_status="RESOLVED_INTERNAL",
                    resolved_target_file=matches[0],
                    resolution_notes=f"Relative Python import resolved to '{matches[0]}'",
                )
            elif len(matches) > 1:
                return ResolvedImport(
                    extracted=item,
                    resolution_status="AMBIGUOUS",
                    resolved_target_file=matches[0],
                    resolution_notes=f"Multiple candidate files match: {matches}",
                )
            else:
                return ResolvedImport(
                    extracted=item,
                    resolution_status="UNRESOLVED",
                    resolution_notes=(
                        f"Relative import target '{target_base}' not found in repository"
                    ),
                )

        # 2. Absolute Python imports
        assert module is not None
        mod_rel_path = module.replace(".", "/")
        internal_candidates: list[str] = []

        for root in self._python_roots:
            prefix = f"{root}/" if root else ""
            base = f"{prefix}{mod_rel_path}"
            internal_candidates.extend(
                [
                    f"{base}.py",
                    f"{base}/__init__.py",
                ]
            )
            if item.symbol_name:
                internal_candidates.extend(
                    [
                        f"{base}/{item.symbol_name}.py",
                        f"{base}/{item.symbol_name}/__init__.py",
                    ]
                )

        internal_matches = [c for c in internal_candidates if c in self.repo_files]
        if len(internal_matches) == 1:
            return ResolvedImport(
                extracted=item,
                resolution_status="RESOLVED_INTERNAL",
                resolved_target_file=internal_matches[0],
                resolution_notes=(
                    f"Absolute import resolved to internal file '{internal_matches[0]}'"
                ),
            )
        elif len(internal_matches) > 1:
            return ResolvedImport(
                extracted=item,
                resolution_status="AMBIGUOUS",
                resolved_target_file=internal_matches[0],
                resolution_notes=f"Multiple internal files match: {internal_matches}",
            )

        # 3. Third-party or Standard Library
        root_pkg = module.split(".")[0]
        if root_pkg in sys.stdlib_module_names:
            return ResolvedImport(
                extracted=item,
                resolution_status="RESOLVED_THIRD_PARTY",
                is_standard_library=True,
                resolution_notes=f"Python standard library module '{root_pkg}'",
            )

        # Check manifests
        normalized_root = root_pkg.lower().replace("-", "_")
        for dep_name, manifest in self.manifest_deps.items():
            if dep_name.lower().replace("-", "_") == normalized_root:
                return ResolvedImport(
                    extracted=item,
                    resolution_status="RESOLVED_THIRD_PARTY",
                    manifest_source=manifest,
                    resolution_notes=f"Declared dependency in '{manifest}'",
                )

        return ResolvedImport(
            extracted=item,
            resolution_status="UNMANIFESTED_THIRD_PARTY",
            resolution_notes=(
                f"Third-party import '{root_pkg}' not declared in repository manifests"
            ),
        )

    def _resolve_js_ts(self, item: ExtractedImport) -> ResolvedImport:
        specifier = item.module_name
        if not specifier:
            return ResolvedImport(
                extracted=item,
                resolution_status="UNRESOLVED",
                resolution_notes="Dynamic or empty module specifier",
            )

        # 1. Relative JS/TS imports
        if specifier.startswith("./") or specifier.startswith("../"):
            source_dir = posixpath.dirname(item.source_file.replace("\\", "/"))
            norm_target = posixpath.normpath(posixpath.join(source_dir, specifier)).replace(
                "\\", "/"
            )
            return self._match_js_ts_candidate(norm_target, item)

        # 2. Path Aliases (tsconfig.json / jsconfig.json)
        for alias_pat, target_pats in self.tsconfig_paths.items():
            if alias_pat.endswith("/*"):
                prefix = alias_pat[:-2]  # e.g. "@"
                if specifier.startswith(prefix + "/"):
                    sub_path = specifier[len(prefix) + 1 :]
                    for t_pat in target_pats:
                        t_prefix = t_pat.replace("/*", "")
                        combined = posixpath.join(self.tsconfig_base_url, t_prefix, sub_path)
                        norm_alias = posixpath.normpath(combined).replace("\\", "/")
                        res = self._match_js_ts_candidate(
                            norm_alias, item, note=f"Resolved via alias '{alias_pat}'"
                        )
                        if res.resolution_status == "RESOLVED_INTERNAL":
                            return res

        # 3. Third-party or Node.js Built-in
        if specifier.startswith("node:"):
            node_core = specifier[5:]
            return ResolvedImport(
                extracted=item,
                resolution_status="RESOLVED_THIRD_PARTY",
                is_standard_library=True,
                resolution_notes=f"Node.js built-in module '{node_core}'",
            )

        if specifier in NODE_BUILTINS or specifier.split("/")[0] in NODE_BUILTINS:
            return ResolvedImport(
                extracted=item,
                resolution_status="RESOLVED_THIRD_PARTY",
                is_standard_library=True,
                resolution_notes=f"Node.js built-in module '{specifier}'",
            )

        # Scoped package e.g. `@auth/core` or bare package `react`
        if specifier.startswith("@"):
            parts = specifier.split("/")
            pkg_name = f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else specifier
        else:
            pkg_name = specifier.split("/")[0]

        if pkg_name in self.manifest_deps:
            return ResolvedImport(
                extracted=item,
                resolution_status="RESOLVED_THIRD_PARTY",
                manifest_source=self.manifest_deps[pkg_name],
                resolution_notes=f"Declared dependency in '{self.manifest_deps[pkg_name]}'",
            )

        return ResolvedImport(
            extracted=item,
            resolution_status="UNMANIFESTED_THIRD_PARTY",
            resolution_notes=f"Package '{pkg_name}' not declared in repository package.json",
        )

    def _match_js_ts_candidate(
        self, norm_target: str, item: ExtractedImport, note: str = ""
    ) -> ResolvedImport:
        candidates = [
            norm_target,
            f"{norm_target}.ts",
            f"{norm_target}.tsx",
            f"{norm_target}.js",
            f"{norm_target}.jsx",
            f"{norm_target}.mjs",
            f"{norm_target}.cjs",
            f"{norm_target}.d.ts",
            f"{norm_target}/index.ts",
            f"{norm_target}/index.tsx",
            f"{norm_target}/index.js",
            f"{norm_target}/index.jsx",
        ]

        matches = [c for c in candidates if c in self.repo_files]
        if len(matches) == 1:
            return ResolvedImport(
                extracted=item,
                resolution_status="RESOLVED_INTERNAL",
                resolved_target_file=matches[0],
                resolution_notes=note or f"Resolved to internal file '{matches[0]}'",
            )
        elif len(matches) > 1:
            return ResolvedImport(
                extracted=item,
                resolution_status="AMBIGUOUS",
                resolved_target_file=matches[0],
                resolution_notes=f"Multiple matching candidates: {matches}",
            )
        else:
            return ResolvedImport(
                extracted=item,
                resolution_status="UNRESOLVED",
                resolution_notes=f"Target file for '{norm_target}' not found in repository",
            )


def parse_manifest_dependencies(
    repo_root_or_dict: Path | str | dict[str, str],
    repo_files: set[str] | None = None,
) -> dict[str, str]:
    """Extract declared third-party package dependencies from repository manifests."""
    if isinstance(repo_root_or_dict, dict):
        all_files = set(repo_root_or_dict.keys())

        def get_content(f: str) -> str:
            return repo_root_or_dict.get(f, "")
    else:
        root = Path(repo_root_or_dict)
        all_files = repo_files or set()

        def get_content(f: str) -> str:
            full_p = root / f
            if full_p.is_file():
                try:
                    return full_p.read_text(encoding="utf-8", errors="ignore")
                except Exception as exc:
                    logger.warning("Failed to read %s: %s", f, exc)
            return ""

    deps: dict[str, str] = {}

    # 1. requirements*.txt
    req_files = [f for f in all_files if re.match(r"(?:^|.*/)requirements(?:-[^/]+)?\.txt$", f)]
    for rel_f in req_files:
        raw = get_content(rel_f)
        if raw:
            for line in raw.splitlines():
                cleaned = line.strip()
                if not cleaned or cleaned.startswith(("#", "-", "@")):
                    continue
                m = re.match(r"^([A-Za-z0-9_.\-]+)", cleaned)
                if m:
                    pkg = m.group(1).lower().replace("-", "_")
                    deps[pkg] = rel_f

    # 2. package.json
    pkg_files = [f for f in all_files if posixpath.basename(f) == "package.json"]
    for rel_f in pkg_files:
        raw = get_content(rel_f)
        if raw:
            try:
                data = json.loads(raw)
                for section in ("dependencies", "devDependencies", "peerDependencies"):
                    sec_dict = data.get(section)
                    if isinstance(sec_dict, dict):
                        for pkg in sec_dict.keys():
                            deps[pkg] = rel_f
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", rel_f, exc)

    return deps


def parse_tsconfig_aliases(
    repo_root_or_dict: Path | str | dict[str, str],
    repo_files: set[str] | None = None,
) -> tuple[str, dict[str, list[str]]]:
    """Parse baseUrl and paths from tsconfig.json or jsconfig.json."""
    if isinstance(repo_root_or_dict, dict):
        all_files = set(repo_root_or_dict.keys())

        def get_content(f: str) -> str:
            return repo_root_or_dict.get(f, "")
    else:
        root = Path(repo_root_or_dict)
        all_files = repo_files or set()

        def get_content(f: str) -> str:
            full_p = root / f
            if full_p.is_file():
                try:
                    return full_p.read_text(encoding="utf-8", errors="ignore")
                except Exception as exc:
                    logger.warning("Failed to read %s: %s", f, exc)
            return ""

    for conf_name in ("tsconfig.json", "jsconfig.json"):
        candidates = [f for f in all_files if posixpath.basename(f) == conf_name]
        for rel_f in candidates:
            raw_text = get_content(rel_f)
            if raw_text:
                try:
                    # Strip single-line and multi-line comments from json
                    clean_text = re.sub(r"//[^\n]*", "", raw_text)
                    clean_text = re.sub(r"/\*[\s\S]*?\*/", "", clean_text)
                    # Strip trailing commas
                    clean_text = re.sub(r",\s*([}\]])", r"\1", clean_text)
                    data = json.loads(clean_text)
                    opts = data.get("compilerOptions") or {}
                    base_url = opts.get("baseUrl", ".")
                    paths = opts.get("paths") or {}
                    if paths:
                        prefix_dir = posixpath.dirname(rel_f)
                        resolved_base = (
                            posixpath.normpath(posixpath.join(prefix_dir, base_url))
                            if prefix_dir
                            else base_url
                        )
                        return (resolved_base, paths)
                except Exception as exc:
                    logger.warning("Failed to parse %s: %s", rel_f, exc)

    return (".", {})
