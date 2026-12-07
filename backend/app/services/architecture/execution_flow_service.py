from __future__ import annotations

import collections
import logging
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy.orm import Session, selectinload

from app.models.architecture import ArchitectureGraphRecord
from app.models.connected_repository import ConnectedRepository
from app.services.architecture.api_discovery_service import ApiDiscoveryService, RepositoryApiIndex
from app.services.architecture.api_extractor import DiscoveredEndpoint, normalize_route_path
from app.services.architecture.auth_flow_service import AuthFlowService
from app.services.architecture.database_schema_extractor import DatabaseModel
from app.services.architecture.database_schema_service import DatabaseSchemaService
from app.services.architecture.declaration_extractor import ExtractedDeclaration
from app.services.architecture.declaration_service import DeclarationMappingService
from app.services.architecture.execution_flow_extractor import (
    ClientRequestEvidence,
    DataFlowTrace,
    DataSink,
    DataSource,
    EntryPoint,
    ExecutionFlowDiagnostic,
    ExecutionFlowExtractor,
    FunctionCallEdge,
    _extract_client_url_structure,
)
from app.services.parser.file_parser import FileParser
from app.services.repository.clone_service import repository_storage_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClientBackendRouteMatch:
    """A deterministic client-request to backend-route match with both provenances."""

    match_id: str
    repository_id: str
    graph_id: str
    client_request_id: str
    client_source_file: str
    client_line_number: int
    client_function: str | None
    http_method: str
    original_client_url: str
    client_url: str
    normalized_client_path: str
    backend_endpoint_id: str
    backend_method: str
    backend_route_path: str
    backend_handler: str
    backend_source_file: str
    backend_start_line: int
    backend_end_line: int
    match_status: str
    match_reason: str
    client_path_template: str = ""
    client_origin: str | None = None
    origin_mapping_source_file: str | None = None
    origin_mapping_line_number: int | None = None


def _path_segment_is_parameter(segment: str) -> tuple[bool, bool]:
    match = re.fullmatch(r"\{(\*?)[A-Za-z0-9_]+\}", segment)
    return (match is not None, bool(match and match.group(1)))


def _route_paths_match(
    client_path: str,
    route_path: str,
    client_dynamic_segments: tuple[int, ...] | None = None,
) -> bool:
    """Compare normalized paths without depending on parameter names."""
    client_segments = normalize_route_path(client_path).strip("/").split("/")
    route_segments = normalize_route_path(route_path).strip("/").split("/")
    if client_segments == [""] or route_segments == [""]:
        return client_segments == route_segments
    if len(client_segments) != len(route_segments):
        return False
    for segment_index, (client_segment, route_segment) in enumerate(
        zip(client_segments, route_segments, strict=True)
    ):
        if client_dynamic_segments is None:
            client_dynamic, client_catch_all = _path_segment_is_parameter(client_segment)
        else:
            client_dynamic = segment_index in client_dynamic_segments
            _, client_catch_all = _path_segment_is_parameter(client_segment)
        route_dynamic, route_catch_all = _path_segment_is_parameter(route_segment)
        if client_dynamic and not route_dynamic:
            return False
        if route_dynamic:
            if client_dynamic and client_catch_all != route_catch_all:
                return False
            if route_catch_all:
                # Catch-all routes need a richer path-shape proof than one segment.
                return False
            continue
        if client_segment != route_segment:
            return False
    return True


def _normalized_resolved_client_path(request: ClientRequestEvidence) -> str | None:
    if request.path_template_resolution_status == "resolved" and request.path_template:
        return normalize_route_path(request.path_template)
    if request.resolution_status != "resolved" or not request.resolved_url:
        return None
    url = request.resolved_url.strip()
    parsed = urlsplit(url)
    # Only root-relative URLs have a path that can be compared without an
    # unverified host, base URL, proxy, rewrite, or wrapper assumption.
    if parsed.scheme or parsed.netloc or not url.startswith("/") or not parsed.path:
        return None
    return normalize_route_path(parsed.path)


def _request_has_absolute_origin(request: ClientRequestEvidence) -> bool:
    """Detect absolute targets from all retained URL forms, not only a flag field."""
    if request.origin:
        return True
    for candidate in (request.resolved_url, request.raw_url_expression):
        if candidate:
            _, _, origin = _extract_client_url_structure(candidate)
            if origin:
                return True
            try:
                parsed = urlsplit(candidate.strip().strip("`\"'"))
            except ValueError:
                continue
            if parsed.scheme or parsed.netloc:
                return True
    return False


def match_client_requests_to_routes(
    execution_index: RepositoryExecutionFlowIndex,
    api_index: RepositoryApiIndex,
) -> list[ClientBackendRouteMatch]:
    """Match root-relative requests only; absolute origins await an internal verifier.

    There is currently no deployment-evidence producer in the application. Keeping
    mappings out of this interface prevents caller-created metadata or a claimed
    trust state from authorizing an absolute origin.
    """
    if (
        execution_index.repository_id != api_index.repository_id
        or execution_index.graph_id != api_index.graph_id
    ):
        return []

    matches: list[ClientBackendRouteMatch] = []
    valid_methods = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
    for request in execution_index.client_requests:
        if request.repository_id != str(execution_index.repository_id):
            continue
        if not request.source_file or request.line_number < 1:
            continue
        if request.method_resolution_status not in {"resolved", "resolved_default"}:
            continue
        method = (request.http_method or "").upper()
        if method not in valid_methods:
            continue
        client_path = _normalized_resolved_client_path(request)
        if client_path is None:
            continue
        # Path and method compatibility do not verify that an absolute host serves
        # this backend. Do not accept caller-supplied mapping records here.
        if _request_has_absolute_origin(request):
            continue

        candidates = [
            endpoint
            for endpoint in api_index.endpoints
            if endpoint.http_method.upper() == method
            and endpoint.effective_route_status == "resolved"
            and (endpoint.effective_route_path or endpoint.route_path) != "<dynamic>"
            and endpoint.file_path
            and endpoint.start_line >= 1
            and endpoint.end_line >= endpoint.start_line
            and endpoint.handler_name
            and not endpoint.is_duplicate
            and _route_paths_match(
                client_path,
                endpoint.effective_route_path or endpoint.route_path,
                (
                    request.dynamic_path_segments
                    if request.path_template_resolution_status == "resolved"
                    else None
                ),
            )
        ]
        # Multiple matching handlers are ambiguous; do not choose one arbitrarily.
        if len(candidates) != 1:
            continue
        endpoint = candidates[0]
        stable_key = "|".join(
            (
                str(execution_index.repository_id),
                str(execution_index.graph_id),
                request.request_id,
                endpoint.endpoint_id,
            )
        )
        match_id = uuid.uuid5(uuid.NAMESPACE_URL, stable_key).hex
        matches.append(
            ClientBackendRouteMatch(
                match_id=match_id,
                repository_id=str(execution_index.repository_id),
                graph_id=str(execution_index.graph_id),
                client_request_id=request.request_id,
                client_source_file=request.source_file,
                client_line_number=request.line_number,
                client_function=request.enclosing_function,
                http_method=method,
                original_client_url=request.raw_url_expression,
                client_url=request.resolved_url or "",
                normalized_client_path=client_path,
                backend_endpoint_id=endpoint.endpoint_id,
                backend_method=endpoint.http_method.upper(),
                backend_route_path=normalize_route_path(
                    endpoint.effective_route_path or endpoint.route_path
                ),
                backend_handler=endpoint.handler_name,
                backend_source_file=endpoint.file_path,
                backend_start_line=endpoint.start_line,
                backend_end_line=endpoint.end_line,
                match_status="matched",
                match_reason=(
                    "Resolved root-relative client path and HTTP method match one unique "
                    "backend route in the same repository graph."
                ),
                client_path_template=client_path,
                client_origin=None,
                origin_mapping_source_file=None,
                origin_mapping_line_number=None,
            )
        )
    return sorted(
        matches,
        key=lambda item: (
            item.client_source_file,
            item.client_line_number,
            item.match_id,
        ),
    )


class RepositoryExecutionFlowIndex:
    """
    Immutable in-memory index of discovered application entry points,
    function call relationships, data sources, data sinks, source-to-sink flows,
    and security diagnostics.
    """

    def __init__(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        entry_points: list[EntryPoint],
        call_edges: list[FunctionCallEdge],
        sources: list[DataSource],
        sinks: list[DataSink],
        flows: list[DataFlowTrace],
        diagnostics: list[ExecutionFlowDiagnostic],
        client_requests: list[ClientRequestEvidence] | None = None,
    ) -> None:
        self.repository_id = repository_id
        self.graph_id = graph_id

        # Sort all components deterministically
        self.entry_points = sorted(
            entry_points,
            key=lambda ep: (ep.file_path, ep.line_number, ep.entry_type, ep.name),
        )
        self.call_edges = sorted(
            call_edges,
            key=lambda c: (c.caller_file, c.line_number, c.caller_name, c.callee_name),
        )
        self.sources = sorted(
            sources,
            key=lambda s: (s.file_path, s.line_number, s.source_type, s.name),
        )
        self.sinks = sorted(
            sinks,
            key=lambda sk: (sk.file_path, sk.line_number, sk.sink_type, sk.name),
        )
        self.flows = sorted(
            flows,
            key=lambda f: (
                f.source.file_path,
                f.source.line_number,
                f.sink.file_path,
                f.sink.line_number,
                f.flow_id,
            ),
        )
        self.flows_by_id: dict[str, DataFlowTrace] = {f.flow_id: f for f in self.flows}
        self.diagnostics = sorted(
            diagnostics,
            key=lambda d: (d.severity, d.file_path, d.line_number, d.diagnostic_id),
        )
        self.client_requests = sorted(
            client_requests or [],
            key=lambda request: (request.source_file, request.line_number, request.request_id),
        )

        # Precompute summary metrics
        entry_points_by_type: dict[str, int] = collections.defaultdict(int)
        sources_by_type: dict[str, int] = collections.defaultdict(int)
        sinks_by_type: dict[str, int] = collections.defaultdict(int)
        diagnostics_by_severity: dict[str, int] = collections.defaultdict(int)

        for ep in self.entry_points:
            entry_points_by_type[ep.entry_type] += 1
        for s in self.sources:
            sources_by_type[s.source_type] += 1
        for sk in self.sinks:
            sinks_by_type[sk.sink_type] += 1
        for d in self.diagnostics:
            diagnostics_by_severity[d.severity] += 1

        sensitive_flows_count = sum(1 for f in self.flows if f.is_sensitive)

        self.summary: dict[str, Any] = {
            "repository_id": str(repository_id),
            "graph_id": str(graph_id),
            "total_entry_points": len(self.entry_points),
            "total_call_edges": len(self.call_edges),
            "total_sources": len(self.sources),
            "total_sinks": len(self.sinks),
            "total_flows": len(self.flows),
            "sensitive_flows_count": sensitive_flows_count,
            "total_diagnostics": len(self.diagnostics),
            "total_client_requests": len(self.client_requests),
            "entry_points_by_type": dict(entry_points_by_type),
            "sources_by_type": dict(sources_by_type),
            "sinks_by_type": dict(sinks_by_type),
            "diagnostics_by_severity": dict(diagnostics_by_severity),
        }

    def list_entry_points(
        self,
        entry_type: str | None = None,
        file_path: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[EntryPoint], int, bool]:
        filtered = self.entry_points
        if entry_type:
            filtered = [ep for ep in filtered if ep.entry_type.lower() == entry_type.lower()]
        if file_path:
            norm_path = file_path.replace("\\", "/").lower()
            filtered = [
                ep for ep in filtered if ep.file_path.replace("\\", "/").lower() == norm_path
            ]

        total = len(filtered)
        sliced = filtered[offset : offset + limit]
        is_truncated = (offset + limit) < total
        return sliced, total, is_truncated

    def list_call_edges(
        self,
        caller_file: str | None = None,
        callee_name: str | None = None,
        is_external: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[FunctionCallEdge], int, bool]:
        filtered = self.call_edges
        if caller_file:
            norm_path = caller_file.replace("\\", "/").lower()
            filtered = [
                c for c in filtered if c.caller_file.replace("\\", "/").lower() == norm_path
            ]
        if callee_name:
            cn_lower = callee_name.lower()
            filtered = [c for c in filtered if cn_lower in c.callee_name.lower()]
        if is_external is not None:
            filtered = [c for c in filtered if c.is_external == is_external]

        total = len(filtered)
        sliced = filtered[offset : offset + limit]
        is_truncated = (offset + limit) < total
        return sliced, total, is_truncated

    def list_data_flows(
        self,
        source_type: str | None = None,
        sink_type: str | None = None,
        is_sensitive: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[DataFlowTrace], int, bool]:
        filtered = self.flows
        if source_type:
            filtered = [
                f for f in filtered if f.source.source_type.lower() == source_type.lower()
            ]
        if sink_type:
            filtered = [f for f in filtered if f.sink.sink_type.lower() == sink_type.lower()]
        if is_sensitive is not None:
            filtered = [f for f in filtered if f.is_sensitive == is_sensitive]

        total = len(filtered)
        sliced = filtered[offset : offset + limit]
        is_truncated = (offset + limit) < total
        return sliced, total, is_truncated

    def get_flow_detail(self, flow_id: str) -> DataFlowTrace | None:
        return self.flows_by_id.get(flow_id)

    def list_diagnostics(
        self,
        category: str | None = None,
        severity: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ExecutionFlowDiagnostic], int, bool]:
        filtered = self.diagnostics
        if category:
            filtered = [d for d in filtered if d.category.lower() == category.lower()]
        if severity:
            filtered = [d for d in filtered if d.severity.lower() == severity.lower()]

        total = len(filtered)
        sliced = filtered[offset : offset + limit]
        is_truncated = (offset + limit) < total
        return sliced, total, is_truncated

    def get_overview(self) -> dict[str, Any]:
        return dict(self.summary)

    def list_client_requests(
        self,
        source_file: str | None = None,
        client: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ClientRequestEvidence], int, bool]:
        filtered = self.client_requests
        if source_file:
            normalized = source_file.replace("\\", "/").lower()
            filtered = [
                request
                for request in filtered
                if request.source_file.replace("\\", "/").lower() == normalized
            ]
        if client:
            filtered = [request for request in filtered if request.client.lower() == client.lower()]
        total = len(filtered)
        sliced = filtered[offset : offset + limit]
        return sliced, total, (offset + limit) < total


class BoundedExecutionFlowCache:
    """Thread-safe LRU cache storing up to max_entries execution flow indices."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self._cache: OrderedDict[tuple[uuid.UUID, uuid.UUID], RepositoryExecutionFlowIndex] = (
            OrderedDict()
        )
        self._lock = threading.Lock()

    def get(
        self, repository_id: uuid.UUID, graph_id: uuid.UUID
    ) -> RepositoryExecutionFlowIndex | None:
        key = (repository_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        index: RepositoryExecutionFlowIndex,
    ) -> None:
        key = (repository_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = index
            if len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)

    def invalidate_repository(self, repository_id: uuid.UUID) -> None:
        with self._lock:
            keys_to_remove = [k for k in self._cache if k[0] == repository_id]
            for k in keys_to_remove:
                del self._cache[k]

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()


class ExecutionFlowService:
    """
    Subsystem service for discovering application entry points, building function
    call graphs, tracking source-to-sink data flows, and surfacing diagnostics.
    """

    def __init__(
        self,
        storage_root: Path | None = None,
        parser: FileParser | None = None,
        api_discovery_service: ApiDiscoveryService | None = None,
        declaration_service: DeclarationMappingService | None = None,
        database_schema_service: DatabaseSchemaService | None = None,
        auth_flow_service: AuthFlowService | None = None,
    ) -> None:
        self.storage_root = (
            Path(storage_root).resolve() if storage_root else Path("storage/repositories").resolve()
        )
        self.parser = parser or FileParser()
        self.declaration_service = declaration_service or DeclarationMappingService(
            storage_root=self.storage_root, parser=self.parser
        )
        self.api_discovery_service = api_discovery_service or ApiDiscoveryService(
            storage_root=self.storage_root, parser=self.parser
        )
        self.database_schema_service = database_schema_service or DatabaseSchemaService(
            storage_root=self.storage_root, parser=self.parser
        )
        self.auth_flow_service = auth_flow_service or AuthFlowService(
            storage_root=self.storage_root,
            parser=self.parser,
            api_discovery_service=self.api_discovery_service,
            declaration_service=self.declaration_service,
        )
        self.extractor = ExecutionFlowExtractor()
        self.cache = BoundedExecutionFlowCache(max_entries=16)

    def get_execution_index(
        self,
        db: Session,
        repository: ConnectedRepository,
        declarations: list[ExtractedDeclaration] | None = None,
        endpoints: list[DiscoveredEndpoint] | None = None,
        models: list[DatabaseModel] | None = None,
    ) -> RepositoryExecutionFlowIndex | None:
        active_graph = (
            db.query(ArchitectureGraphRecord)
            .filter(
                ArchitectureGraphRecord.connected_repository_id == repository.id,
                ArchitectureGraphRecord.status == "active",
            )
            .first()
        )
        if not active_graph:
            return None

        cached = self.cache.get(repository.id, active_graph.id)
        if cached:
            return cached

        # Load graph nodes eagerly
        graph_record = (
            db.query(ArchitectureGraphRecord)
            .options(selectinload(ArchitectureGraphRecord.nodes))
            .filter(ArchitectureGraphRecord.id == active_graph.id)
            .first()
        )
        if not graph_record:
            return None

        repo_dir = repository_storage_path(
            self.storage_root,
            repository.name,
            f"github-repository-id:{repository.github_repo_id}",
        )

        if declarations is None:
            decl_idx = self.declaration_service.get_declaration_index(db, repository)
            declarations = list(decl_idx.declarations_by_id.values()) if decl_idx else []

        if endpoints is None:
            api_idx = self.api_discovery_service.get_api_index(
                db, repository, declarations=declarations
            )
            endpoints = api_idx.endpoints if api_idx else []

        if models is None:
            db_idx = self.database_schema_service.get_database_index(db, repository)
            models = db_idx.models if db_idx else []

        # Read repository files
        files_dict: dict[str, str] = {}
        file_nodes = [n for n in graph_record.nodes if n.node_type == "file"]
        for f_node in file_nodes:
            file_path = f_node.file_path
            abs_path = repo_dir / file_path
            if not abs_path.is_file():
                continue
            try:
                content = self.parser.read_file(abs_path)
                files_dict[file_path] = content
            except Exception as e:
                logger.warning("Could not read file %s for execution flow: %s", file_path, e)

        # Extract execution and data flow components
        eps, calls, srcs, snks, flows, diags = self.extractor.extract(
            files=files_dict,
            endpoints=endpoints,
            declarations=declarations,
        )
        client_requests = self.extractor.extract_client_requests(
            files=files_dict,
            repository_id=str(repository.id),
            declarations=declarations,
        )

        index = RepositoryExecutionFlowIndex(
            repository_id=repository.id,
            graph_id=active_graph.id,
            entry_points=eps,
            call_edges=calls,
            sources=srcs,
            sinks=snks,
            flows=flows,
            diagnostics=diags,
            client_requests=client_requests,
        )
        self.cache.put(repository.id, active_graph.id, index)
        return index

    def get_client_route_matches(
        self,
        db: Session,
        repository: ConnectedRepository,
    ) -> tuple[RepositoryExecutionFlowIndex | None, list[ClientBackendRouteMatch]]:
        """Build matches only from the active repository and graph's two indexes."""
        execution_index = self.get_execution_index(db, repository)
        if execution_index is None:
            return None, []
        api_index = self.api_discovery_service.get_api_index(db, repository)
        if api_index is None:
            return execution_index, []
        return execution_index, match_client_requests_to_routes(execution_index, api_index)

    def build_index_from_files(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        files_dict: dict[str, str],
        declarations: list[ExtractedDeclaration] | None = None,
        endpoints: list[DiscoveredEndpoint] | None = None,
        models: list[DatabaseModel] | None = None,
    ) -> RepositoryExecutionFlowIndex:
        """
        Builds a RepositoryExecutionFlowIndex directly from an in-memory dictionary of files,
        ideal for testing and standalone analysis without disk dependencies.
        """
        if declarations is None:
            declarations = []
            for file_path, content in files_dict.items():
                norm_path = file_path.replace("\\", "/").lstrip("/")
                res = self.declaration_service.extractor.extract(
                    source_code=content, file_path=norm_path
                )
                declarations.extend(res.declarations)

        if endpoints is None:
            api_idx = self.api_discovery_service.build_index_from_files(
                repository_id=repository_id,
                graph_id=graph_id,
                files_dict=files_dict,
                declarations=declarations,
            )
            endpoints = api_idx.endpoints

        if models is None:
            db_idx = self.database_schema_service.build_index_from_files(
                repository_id=repository_id,
                graph_id=graph_id,
                files_dict=files_dict,
            )
            models = db_idx.models

        eps, calls, srcs, snks, flows, diags = self.extractor.extract(
            files=files_dict,
            endpoints=endpoints,
            declarations=declarations,
        )
        client_requests = self.extractor.extract_client_requests(
            files=files_dict,
            repository_id=str(repository_id),
            declarations=declarations,
        )

        index = RepositoryExecutionFlowIndex(
            repository_id=repository_id,
            graph_id=graph_id,
            entry_points=eps,
            call_edges=calls,
            sources=srcs,
            sinks=snks,
            flows=flows,
            diagnostics=diags,
            client_requests=client_requests,
        )
        self.cache.put(repository_id, graph_id, index)
        return index
