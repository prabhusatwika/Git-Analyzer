from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path

from sqlalchemy import func
from sqlalchemy.orm import Session, selectinload

from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureEvidenceRecord,
    ArchitectureGraphRecord,
    ArchitectureNodeRecord,
)
from app.models.connected_repository import ConnectedRepository
from app.services.architecture.api_discovery_service import ApiDiscoveryService
from app.services.architecture.auth_flow_service import AuthFlowService
from app.services.architecture.database_schema_service import DatabaseSchemaService
from app.services.architecture.declaration_service import DeclarationMappingService
from app.services.architecture.dependency_graph import (
    BoundedGraphCache,
    DependencyGraph,
)
from app.services.architecture.execution_flow_service import ExecutionFlowService
from app.services.architecture.impact_analysis_service import ImpactAnalysisService
from app.services.architecture.import_resolver import (
    ImportResolver,
    ResolutionStatus,
    parse_manifest_dependencies,
    parse_tsconfig_aliases,
)
from app.services.architecture.js_ts_extractor import JsTsImportExtractor
from app.services.architecture.python_extractor import (
    ExtractedImport,
    PythonImportExtractor,
)
from app.services.parser.file_parser import FileParser
from app.services.repository.clone_service import repository_storage_path

logger = logging.getLogger(__name__)

# In-process mutexes keyed by (connected_repository_id, schema_version) to serialize promotions
_promotion_locks: dict[tuple[uuid.UUID, str], threading.Lock] = {}
_promotion_locks_guard = threading.Lock()


def _get_promotion_lock(repo_id: uuid.UUID, schema_version: str) -> threading.Lock:
    key = (repo_id, schema_version)
    with _promotion_locks_guard:
        if key not in _promotion_locks:
            _promotion_locks[key] = threading.Lock()
        return _promotion_locks[key]


def classify_layer(rel_path: str) -> str:
    """Classifies a relative file path into an architectural layer."""
    norm = rel_path.replace("\\", "/").lower()
    parts = norm.split("/")
    filename = parts[-1]
    stem, ext = os.path.splitext(filename)
    all_tokens = set(parts[:-1]) | {stem}

    if any(p in {"api", "routes", "routers", "controllers", "endpoints"} for p in all_tokens):
        return "api"
    if any(p in {"services", "service", "domain", "usecases"} for p in all_tokens):
        return "service"
    if any(p in {"models", "model", "entities", "schemas"} for p in all_tokens):
        return "model"
    if any(p in {"db", "database", "migrations", "repositories", "dao"} for p in all_tokens):
        return "database"
    if any(p in {"components", "pages", "views", "ui"} for p in all_tokens) or ext in {
        ".tsx",
        ".jsx",
    }:
        return "ui"
    if any(p in {"config", "settings", "env", "configuration"} for p in all_tokens):
        return "config"
    if (
        any(p in {"tests", "test", "spec", "__tests__"} for p in all_tokens)
        or stem.startswith("test_")
        or stem.endswith("_test")
    ):
        return "test"
    if any(p in {"utils", "util", "helpers", "common", "lib", "core"} for p in all_tokens):
        return "util"

    return "module"


class ArchitectureGraphService:
    def __init__(
        self,
        parser: FileParser | None = None,
        storage_root: Path | None = None,
    ):
        self.parser = parser or FileParser()
        self.py_extractor = PythonImportExtractor()
        self.js_extractor = JsTsImportExtractor()
        self.storage_root = (
            Path(storage_root).resolve() if storage_root else Path("storage/repositories").resolve()
        )
        self.graph_cache = BoundedGraphCache(max_entries=16)
        self.declaration_service = DeclarationMappingService(
            storage_root=self.storage_root, parser=self.parser
        )
        self.api_discovery_service = ApiDiscoveryService(
            storage_root=self.storage_root, parser=self.parser
        )
        self.database_schema_service = DatabaseSchemaService(
            storage_root=self.storage_root, parser=self.parser
        )
        self.auth_flow_service = AuthFlowService(
            storage_root=self.storage_root,
            parser=self.parser,
            api_discovery_service=self.api_discovery_service,
            declaration_service=self.declaration_service,
        )
        self.execution_flow_service = ExecutionFlowService(
            storage_root=self.storage_root,
            parser=self.parser,
            api_discovery_service=self.api_discovery_service,
            declaration_service=self.declaration_service,
            database_schema_service=self.database_schema_service,
            auth_flow_service=self.auth_flow_service,
        )
        self.impact_service = ImpactAnalysisService(
            storage_root=self.storage_root,
            parser=self.parser,
            declaration_service=self.declaration_service,
            api_discovery_service=self.api_discovery_service,
            database_schema_service=self.database_schema_service,
            auth_flow_service=self.auth_flow_service,
            execution_flow_service=self.execution_flow_service,
        )

    def invalidate_repository_cache(self, repository_id: uuid.UUID) -> None:
        """Evict all process-local architecture views for a disconnected repository."""
        self.graph_cache.invalidate_repository(repository_id)
        self.declaration_service.cache.invalidate_repository(repository_id)
        self.api_discovery_service.cache.invalidate_repository(repository_id)
        self.database_schema_service.cache.invalidate_repository(repository_id)
        self.auth_flow_service.cache.invalidate_repository(repository_id)
        self.execution_flow_service.cache.invalidate_repository(repository_id)
        self.impact_service.cache.invalidate_repository(repository_id)

    def resolve_and_validate_repo_path(
        self,
        repository: ConnectedRepository,
        candidate_path: str | Path | None = None,
    ) -> Path:
        """
        Resolves and verifies that the repository path is inside the configured storage
        root and strictly belongs to the requested connected repository. Prevents path
        traversal, external directory access, and symlink escapes in both caller-supplied
        and default path branches.
        """
        storage_root = self.storage_root.resolve()
        try:
            expected_repo_dir = repository_storage_path(
                storage_root,
                repository.name,
                f"github-repository-id:{repository.github_repo_id}",
            )
        except ValueError as exc:
            raise ValueError(
                "Repository path traversal rejected: directory must reside within "
                "the configured repository storage root."
            ) from exc

        # Enforce storage root boundary on expected default directory to prevent traversal
        # via malicious repository names (e.g. '../') or symlink escape from storage_root
        try:
            expected_repo_dir.relative_to(storage_root)
        except ValueError:
            raise ValueError(
                "Repository path traversal rejected: directory must reside within "
                "the configured repository storage root."
            )

        if expected_repo_dir == storage_root:
            raise ValueError(
                "Repository path traversal rejected: directory cannot be storage root itself."
            )

        if candidate_path:
            raw_p = Path(candidate_path)
            try:
                resolved = raw_p.resolve(strict=False)
            except Exception as e:
                raise ValueError("Invalid repository storage path format.") from e

            # 1. Enforce storage root boundary (reject traversal and external directories)
            try:
                resolved.relative_to(storage_root)
            except ValueError:
                raise ValueError(
                    "Repository path traversal rejected: directory must reside within "
                    "the configured repository storage root."
                )

            # 2. Enforce repository isolation (cannot point to another repository's directory)
            if resolved != expected_repo_dir:
                raise ValueError(
                    "Repository path isolation violation: specified path does not "
                    "belong to the requested connected repository."
                )

            if not resolved.exists() or not resolved.is_dir():
                raise FileNotFoundError(
                    f"Repository content directory not found for {repository.name}."
                )

            return resolved

        # No candidate path supplied: resolve to expected default clone directory
        if not expected_repo_dir.exists() or not expected_repo_dir.is_dir():
            raise FileNotFoundError(
                f"Repository content directory not found for {repository.name}."
            )

        return expected_repo_dir

    # Alias for API compatibility
    resolve_repository_path = resolve_and_validate_repo_path

    def resolve_commit_identity(
        self,
        repository_path: Path | None,
        candidate_commit: str | None,
    ) -> str:
        """
        Resolves a verified commit SHA from candidate input or the Git checkout.
        Strictly prevents branch names (such as 'main') from masquerading as commit hashes.
        """
        if candidate_commit and candidate_commit.strip():
            cleaned = candidate_commit.strip()
            # Valid commit SHA check (40 or 64 character hex string)
            if re.match(r"^[0-9a-fA-F]{40,64}$", cleaned):
                return cleaned.lower()
            # Branch names or non-SHA identifiers cannot masquerade as commit hashes
            logger.warning(
                "Provided commit_hash '%s' is not a valid commit SHA; "
                "falling back to Git inspection.",
                cleaned,
            )

        # Inspect Git checkout if available
        if repository_path and repository_path.is_dir():
            try:
                from git import Repo

                git_repo = Repo(str(repository_path))
                return git_repo.head.commit.hexsha
            except Exception as exc:
                logger.debug("Could not inspect Git commit SHA from %s: %s", repository_path, exc)

        return "unknown"

    def build_graph_from_files(
        self,
        files_dict: dict[str, str],
        repository_id: uuid.UUID,
        commit_hash: str = "unknown",
        db: Session | None = None,
    ) -> ArchitectureGraphRecord:
        """
        Builds, validates, and stages an architecture graph directly from in-memory
        or mapped files (file_path -> content). If db is provided, performs atomic promotion.
        """
        start_time = time.perf_counter()
        generation_id = str(uuid.uuid4())
        all_file_paths = list(files_dict.keys())

        # Clean commit identity: branch names must not masquerade as commit hashes
        verified_commit = commit_hash.strip().lower() if commit_hash else "unknown"
        if (
            verified_commit in {"main", "master", "develop", "dev", "trunk"}
            or "/" in verified_commit
        ):
            verified_commit = "unknown"

        # 1. Parse manifest dependencies
        manifest_deps = parse_manifest_dependencies(files_dict)

        # 2. Parse tsconfig aliases
        base_url, tsconfig_paths = parse_tsconfig_aliases(files_dict)

        # 3. Initialize ImportResolver
        resolver = ImportResolver(
            repository_files=set(all_file_paths),
            manifest_dependencies=manifest_deps,
            tsconfig_paths=tsconfig_paths,
            tsconfig_base_url=base_url,
        )

        nodes: list[ArchitectureNodeRecord] = []
        edges: list[ArchitectureEdgeRecord] = []
        created_node_ids: set[str] = set()

        # 4. Pass 1: Create all file nodes first so all internal targets are registered
        file_items: list[tuple[str, str, str, int]] = []
        for rel_path, content in files_dict.items():
            norm_path = rel_path.replace("\\", "/").lstrip("/")
            ext = os.path.splitext(norm_path)[1].lower()
            line_count = max(1, len(content.splitlines()))
            file_hash = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()
            layer = classify_layer(norm_path)
            node_id = f"file:{norm_path}"

            # Create file node
            file_node = ArchitectureNodeRecord(
                node_id=node_id,
                file_path=norm_path,
                name=os.path.basename(norm_path),
                node_type="file",
                layer=layer,
                start_line=1,
                end_line=line_count,
                file_hash=file_hash,
                meta_info=json.dumps({"line_count": line_count, "size": len(content)}),
            )
            nodes.append(file_node)
            created_node_ids.add(node_id)
            file_items.append((norm_path, ext, content, line_count))

        # 5. Pass 2: Extract symbols and resolve imports against all registered file nodes
        for norm_path, ext, content, line_count in file_items:
            node_id = f"file:{norm_path}"
            extracted_imports: tuple[ExtractedImport, ...] = ()
            if ext == ".py":
                py_result = self.py_extractor.extract(content, norm_path)
                extracted_imports = py_result.imports
            elif ext in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"}:
                js_result = self.js_extractor.extract(content, norm_path)
                extracted_imports = js_result.imports

            for idx, imp in enumerate(extracted_imports):
                resolved = resolver.resolve(imp)
                target_raw = imp.module_name or ""
                edge_id = (
                    f"{norm_path}->{target_raw}:"
                    f"{imp.symbol_name or '*'}:{imp.start_line}-{imp.end_line}:{idx}"
                )

                resolution_status = resolved.resolution_status
                resolved_target_file = resolved.resolved_target_file

                if resolution_status == ResolutionStatus.INTERNAL and resolved_target_file:
                    candidate_target = f"file:{resolved_target_file}"
                    if candidate_target in created_node_ids:
                        target_node_id = candidate_target
                    else:
                        # Internal target was outside scanned set: mark as unresolved
                        target_node_id = None
                        resolution_status = "UNRESOLVED"
                        resolved_target_file = None
                else:
                    pkg_name = target_raw or resolved.manifest_source or "external"
                    target_node_id = f"pkg:{pkg_name}"

                # Ensure target pkg node exists if external to prevent orphan edges
                if target_node_id and target_node_id.startswith("pkg:"):
                    if target_node_id not in created_node_ids:
                        pkg_node = ArchitectureNodeRecord(
                            node_id=target_node_id,
                            file_path=target_raw,
                            name=target_raw,
                            node_type="package",
                            layer="external",
                            start_line=1,
                            end_line=1,
                            file_hash="",
                            meta_info=json.dumps({"status": resolution_status}),
                        )
                        nodes.append(pkg_node)
                        created_node_ids.add(target_node_id)

                ev_end_line = min(line_count, max(imp.start_line, imp.end_line))

                evidence = ArchitectureEvidenceRecord(
                    evidence_type="SYNTACTIC_IMPORT",
                    source_file=norm_path,
                    start_line=imp.start_line,
                    end_line=ev_end_line,
                    raw_snippet=imp.raw_statement,
                    confidence="VERIFIED",
                    detail=f"Resolved as {resolution_status}",
                    meta_info=json.dumps(
                        {
                            "import_kind": imp.import_kind,
                            "scope": imp.enclosing_scope,
                            "relative_level": imp.relative_level,
                        }
                    ),
                )

                edge = ArchitectureEdgeRecord(
                    edge_id=edge_id,
                    source_node_id=node_id,
                    target_node_id=target_node_id,
                    source_file=norm_path,
                    target_raw=target_raw,
                    resolved_target_file=resolved_target_file,
                    symbol_name=imp.symbol_name,
                    dependency_type=imp.import_kind,
                    resolution_status=resolution_status,
                    is_type_only=imp.is_type_only,
                    meta_info=json.dumps(
                        {
                            "scope": imp.enclosing_scope,
                            "is_standard_library": resolved.is_standard_library,
                            "manifest_source": resolved.manifest_source,
                        }
                    ),
                    evidence=[evidence],
                )
                edges.append(edge)

        duration_ms = (time.perf_counter() - start_time) * 1000.0

        # 5. Structural Validation
        self.validate_graph_structure(nodes, edges)

        graph_record = ArchitectureGraphRecord(
            connected_repository_id=repository_id,
            commit_hash=verified_commit,
            schema_version="1.0",
            generation_id=generation_id,
            status="staged",
            total_nodes=len(nodes),
            total_edges=len(edges),
            meta_info=json.dumps({"duration_ms": duration_ms}),
            nodes=nodes,
            edges=edges,
        )

        if db is not None:
            self._atomically_persist_and_promote(db, graph_record, repository_id)

        return graph_record

    def validate_graph_structure(
        self,
        nodes: list[ArchitectureNodeRecord],
        edges: list[ArchitectureEdgeRecord],
    ) -> None:
        """
        Enforces complete structural integrity on graph nodes, edges, and evidence:
        - Detects duplicate node IDs and duplicate edge IDs.
        - Validates all source node references exist in nodes.
        - Validates all internal target node references exist in nodes and have node_type='file'.
        - Validates external package target nodes exist in nodes and have node_type='package'.
        - Validates all evidence records refer to existing file nodes.
        - Validates positive line numbers.
        - Validates evidence end_line does not exceed actual source file line count.
        - Permits legitimate unresolved imports that have no internal target.
        """
        node_map: dict[str, ArchitectureNodeRecord] = {}
        file_nodes_by_path: dict[str, ArchitectureNodeRecord] = {}
        seen_edge_ids: set[str] = set()

        # 1. Validate nodes
        for node in nodes:
            if not node.node_id or not node.file_path:
                raise ValueError(f"Invalid node missing ID or path: {node}")
            if node.node_id in node_map:
                raise ValueError(f"Duplicate node ID detected: '{node.node_id}'")
            if node.start_line < 1 or node.end_line < node.start_line:
                raise ValueError(
                    f"Invalid line range in node '{node.node_id}': "
                    f"{node.start_line}-{node.end_line}"
                )
            node_map[node.node_id] = node
            if node.node_type == "file":
                file_nodes_by_path[node.file_path] = node

        # 2. Validate edges and evidence
        for edge in edges:
            if not edge.edge_id:
                raise ValueError(f"Edge missing ID: {edge}")
            if edge.edge_id in seen_edge_ids:
                raise ValueError(f"Duplicate edge ID detected: '{edge.edge_id}'")
            seen_edge_ids.add(edge.edge_id)

            if edge.source_node_id not in node_map:
                raise ValueError(
                    f"Orphan edge source: '{edge.source_node_id}' not found in graph nodes"
                )

            if edge.target_node_id:
                if edge.target_node_id.startswith("file:"):
                    if edge.target_node_id not in node_map:
                        raise ValueError(
                            f"Internal target node not found in graph: '{edge.target_node_id}'"
                        )
                    target_node = node_map[edge.target_node_id]
                    if target_node.node_type != "file":
                        raise ValueError(
                            f"Internal target node '{edge.target_node_id}' must have "
                            f"node_type='file'"
                        )
                elif edge.target_node_id.startswith("pkg:"):
                    if edge.target_node_id not in node_map:
                        raise ValueError(
                            f"External package target node '{edge.target_node_id}' "
                            f"not found in graph nodes"
                        )
                    target_node = node_map[edge.target_node_id]
                    if target_node.node_type != "package":
                        raise ValueError(
                            f"Target node '{edge.target_node_id}' must have node_type='package'"
                        )
            elif edge.resolution_status == "RESOLVED_INTERNAL":
                raise ValueError(
                    f"Edge '{edge.edge_id}' marked RESOLVED_INTERNAL but missing target_node_id"
                )

            for ev in edge.evidence:
                if ev.start_line < 1 or ev.end_line < ev.start_line:
                    raise ValueError(
                        f"Invalid line range in evidence for edge '{edge.edge_id}': "
                        f"{ev.start_line}-{ev.end_line}"
                    )
                if ev.source_file not in file_nodes_by_path:
                    raise ValueError(
                        f"Evidence source file '{ev.source_file}' does not exist in graph nodes"
                    )
                file_node = file_nodes_by_path[ev.source_file]
                if ev.end_line > file_node.end_line:
                    raise ValueError(
                        f"Evidence end_line ({ev.end_line}) exceeds source file line count "
                        f"({file_node.end_line}) in '{ev.source_file}'"
                    )

    def _atomically_persist_and_promote(
        self,
        db: Session,
        staged_graph: ArchitectureGraphRecord,
        repository_id: uuid.UUID,
    ) -> None:
        """
        Persists staged graph and atomically supersedes previously active graphs in
        a single atomic database transaction. Serialized per repository and schema version
        and protected by database-level partial unique index constraint.
        """
        lock = _get_promotion_lock(repository_id, staged_graph.schema_version)
        with lock:
            try:
                # Row lock on ConnectedRepository to serialize transactions across processes
                if db.bind and db.bind.dialect.name == "postgresql":
                    db.query(ConnectedRepository).filter(
                        ConnectedRepository.id == repository_id
                    ).with_for_update().first()

                # Atomically supersede any active graphs for this repository and schema version
                active_graphs = (
                    db.query(ArchitectureGraphRecord)
                    .filter(
                        ArchitectureGraphRecord.connected_repository_id == repository_id,
                        ArchitectureGraphRecord.schema_version == staged_graph.schema_version,
                        ArchitectureGraphRecord.status == "active",
                    )
                    .all()
                )
                for old_graph in active_graphs:
                    old_graph.status = "superseded"

                # Promote staged graph to active
                staged_graph.status = "active"
                staged_graph.activated_at = func.now()

                db.add(staged_graph)
                db.commit()
                db.refresh(staged_graph)
                self.graph_cache.invalidate_repository(repository_id)
                self.declaration_service.cache.invalidate_repository(repository_id)
                self.api_discovery_service.cache.invalidate_repository(repository_id)
                self.database_schema_service.cache.invalidate_repository(repository_id)
                self.auth_flow_service.cache.invalidate_repository(repository_id)
                self.execution_flow_service.cache.invalidate_repository(repository_id)
                self.impact_service.cache.invalidate_repository(repository_id)
            except Exception as e:
                db.rollback()
                logger.error("Failed to persist and promote architecture graph: %s", e)
                raise

    def analyze_repository(
        self,
        db: Session,
        repository: ConnectedRepository,
        repository_path: str | Path | None = None,
        commit_hash: str | None = None,
    ) -> ArchitectureGraphRecord:
        """
        Analyzes a connected repository from disk and atomically creates/promotes
        its architecture graph. Enforces path isolation and verified commit SHA.
        """
        # Strictly validate repository directory path
        resolved_path = self.resolve_and_validate_repo_path(
            repository=repository,
            candidate_path=repository_path,
        )

        # Resolve verified commit SHA (rejects branch names)
        verified_commit = self.resolve_commit_identity(
            repository_path=resolved_path,
            candidate_commit=commit_hash,
        )

        # Discover files
        discovery = self.parser.discover_files(str(resolved_path))
        files_dict: dict[str, str] = {}
        for file_info in discovery.files:
            try:
                content = self.parser.read_file(file_info.path)
                files_dict[file_info.relative_path] = content
            except Exception as e:
                logger.warning("Could not read %s: %s", file_info.relative_path, e)

        return self.build_graph_from_files(
            files_dict=files_dict,
            repository_id=repository.id,
            commit_hash=verified_commit,
            db=db,
        )

    def get_active_graph(
        self, db: Session, repository_id: uuid.UUID
    ) -> ArchitectureGraphRecord | None:
        return (
            db.query(ArchitectureGraphRecord)
            .filter(
                ArchitectureGraphRecord.connected_repository_id == repository_id,
                ArchitectureGraphRecord.status == "active",
            )
            .order_by(ArchitectureGraphRecord.created_at.desc())
            .first()
        )

    def get_dependencies(
        self,
        db: Session,
        graph_id: uuid.UUID,
        layer: str | None = None,
        dependency_type: str | None = None,
        resolution_status: str | None = None,
        is_type_only: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ArchitectureEdgeRecord]:
        query = db.query(ArchitectureEdgeRecord).filter(ArchitectureEdgeRecord.graph_id == graph_id)
        if dependency_type:
            query = query.filter(ArchitectureEdgeRecord.dependency_type == dependency_type)
        if resolution_status:
            query = query.filter(ArchitectureEdgeRecord.resolution_status == resolution_status)
        if is_type_only is not None:
            query = query.filter(ArchitectureEdgeRecord.is_type_only == is_type_only)

        return query.offset(offset).limit(limit).all()

    def get_evidence(
        self,
        db: Session,
        graph_id: uuid.UUID,
        edge_id: str | None = None,
        source_file: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ArchitectureEvidenceRecord]:
        query = (
            db.query(ArchitectureEvidenceRecord)
            .join(
                ArchitectureEdgeRecord,
                ArchitectureEvidenceRecord.edge_id == ArchitectureEdgeRecord.id,
            )
            .filter(ArchitectureEdgeRecord.graph_id == graph_id)
        )
        if edge_id:
            query = query.filter(ArchitectureEdgeRecord.edge_id == edge_id)
        if source_file:
            query = query.filter(ArchitectureEvidenceRecord.source_file == source_file)

        return query.offset(offset).limit(limit).all()

    def get_dependency_graph(
        self,
        db: Session,
        repository_id: uuid.UUID,
    ) -> DependencyGraph | None:
        """
        Retrieves or constructs the active in-memory DependencyGraph for the repository,
        utilizing thread-safe LRU caching keyed by (repository_id, active_graph_id).
        """
        active_graph = self.get_active_graph(db, repository_id)
        if not active_graph:
            return None

        cached = self.graph_cache.get(repository_id, active_graph.id)
        if cached is not None:
            return cached

        # Eagerly load nodes, edges, and evidence to prevent N+1 queries
        graph_record = (
            db.query(ArchitectureGraphRecord)
            .options(
                selectinload(ArchitectureGraphRecord.nodes),
                selectinload(ArchitectureGraphRecord.edges).selectinload(
                    ArchitectureEdgeRecord.evidence
                ),
            )
            .filter(ArchitectureGraphRecord.id == active_graph.id)
            .first()
        )
        if not graph_record:
            return None

        dep_graph = DependencyGraph(
            nodes=graph_record.nodes,
            edges=graph_record.edges,
            commit_hash=graph_record.commit_hash,
            graph_id=graph_record.id,
        )
        self.graph_cache.put(repository_id, active_graph.id, dep_graph)
        return dep_graph
