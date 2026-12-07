from __future__ import annotations

import collections
import logging
import threading
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

from sqlalchemy.orm import Session, selectinload

from app.models.architecture import ArchitectureGraphRecord
from app.models.connected_repository import ConnectedRepository
from app.services.architecture.api_extractor import (
    ApiExtractor,
    DiscoveredEndpoint,
    EndpointParameter,
    normalize_route_path,
)
from app.services.architecture.declaration_extractor import ExtractedDeclaration
from app.services.architecture.router_prefix_resolver import resolve_fastapi_route_prefixes
from app.services.parser.file_parser import FileParser
from app.services.repository.clone_service import repository_storage_path

logger = logging.getLogger(__name__)


class RepositoryApiIndex:
    """
    Immutable in-memory index of discovered API endpoints for a repository graph.
    """

    def __init__(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        endpoints: list[DiscoveredEndpoint],
    ) -> None:
        self.repository_id = repository_id
        self.graph_id = graph_id
        self.endpoints = sorted(
            endpoints,
            key=lambda e: (e.file_path, e.start_line, e.http_method, e.route_path),
        )
        self.endpoints_by_id: dict[str, DiscoveredEndpoint] = {
            e.endpoint_id: e for e in self.endpoints
        }

        # Precompute summary metrics
        frameworks: dict[str, int] = collections.defaultdict(int)
        http_methods: dict[str, int] = collections.defaultdict(int)
        files_set: set[str] = set()
        duplicates_count = 0
        dynamic_count = 0
        warnings_count = 0

        for ep in self.endpoints:
            frameworks[ep.framework] += 1
            http_methods[ep.http_method] += 1
            files_set.add(ep.file_path)
            if ep.is_duplicate:
                duplicates_count += 1
            if ep.is_dynamic:
                dynamic_count += 1
            if ep.warning:
                warnings_count += 1

        self.summary: dict[str, object] = {
            "repository_id": str(repository_id),
            "graph_id": str(graph_id),
            "total_endpoints": len(self.endpoints),
            "frameworks": dict(sorted(frameworks.items())),
            "http_methods": dict(sorted(http_methods.items())),
            "total_duplicates": duplicates_count,
            "total_dynamic": dynamic_count,
            "total_warnings": warnings_count,
            "files_count": len(files_set),
        }

    def list_endpoints(
        self,
        framework: str | None = None,
        http_method: str | None = None,
        query: str | None = None,
        file_path: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[DiscoveredEndpoint], int, bool]:
        """
        Filters and paginates discovered API endpoints.
        """
        results = self.endpoints

        if file_path:
            norm_f = file_path.replace("\\", "/").lstrip("/")
            results = [e for e in results if e.file_path == norm_f]

        if framework:
            fw_lower = framework.strip().lower()
            results = [e for e in results if e.framework.lower() == fw_lower]

        if http_method:
            m_upper = http_method.strip().upper()
            results = [e for e in results if e.http_method == m_upper]

        if query:
            q_lower = query.strip().lower()
            results = [
                e
                for e in results
                if q_lower in e.route_path.lower()
                or q_lower in e.handler_name.lower()
                or (e.docstring and q_lower in e.docstring.lower())
            ]

        total = len(results)
        sliced = results[offset : offset + limit]
        is_truncated = (offset + limit) < total

        return sliced, total, is_truncated

    def get_summary(self) -> dict[str, object]:
        return self.summary

    def get_endpoint(self, endpoint_id: str) -> DiscoveredEndpoint | None:
        return self.endpoints_by_id.get(endpoint_id)


class BoundedApiCache:
    """Thread-safe bounded LRU cache for RepositoryApiIndex objects."""

    def __init__(self, max_entries: int = 16) -> None:
        self._max_entries = max_entries
        self._cache: OrderedDict[tuple[uuid.UUID, uuid.UUID], RepositoryApiIndex] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, repo_id: uuid.UUID, graph_id: uuid.UUID) -> RepositoryApiIndex | None:
        key = (repo_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(
        self,
        repo_id: uuid.UUID,
        graph_id: uuid.UUID,
        index: RepositoryApiIndex,
    ) -> None:
        key = (repo_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self._max_entries:
                    self._cache.popitem(last=False)
                self._cache[key] = index

    def invalidate_repository(self, repo_id: uuid.UUID) -> None:
        with self._lock:
            keys_to_remove = [k for k in self._cache if k[0] == repo_id]
            for k in keys_to_remove:
                del self._cache[k]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


class ApiDiscoveryService:
    """
    Coordinates API discovery, declaration linking, duplicate route detection,
    and LRU caching.
    """

    def __init__(
        self,
        storage_root: Path | None = None,
        parser: FileParser | None = None,
    ) -> None:
        self.storage_root = (
            Path(storage_root).resolve() if storage_root else Path("storage/repositories").resolve()
        )
        self.parser = parser or FileParser()
        self.extractor = ApiExtractor()
        self.cache = BoundedApiCache(max_entries=16)

    def _correlate_and_detect_duplicates(
        self,
        raw_endpoints: list[DiscoveredEndpoint],
        declarations: list[ExtractedDeclaration],
    ) -> list[DiscoveredEndpoint]:
        """
        Links endpoints to Stage 4.4 declarations and flags duplicate routes.
        """
        # 1. Index declarations by (file_path, name) and (file_path, qualified_name)
        decl_by_name: dict[tuple[str, str], ExtractedDeclaration] = {}
        for d in declarations:
            decl_by_name[(d.file_path, d.name)] = d
            decl_by_name[(d.file_path, d.qualified_name)] = d

        # 2. Count routes by (http_method, normalized_route_path)
        route_counts: dict[tuple[str, str], int] = collections.defaultdict(int)
        for e in raw_endpoints:
            route_for_match = (
                e.effective_route_path
                if e.effective_route_status == "resolved" and e.effective_route_path
                else e.route_path
            )
            if route_for_match != "<dynamic>":
                norm_p = normalize_route_path(route_for_match)
                route_counts[(e.http_method, norm_p)] += 1

        processed: list[DiscoveredEndpoint] = []
        for e in raw_endpoints:
            is_dup = False
            warning = e.warning
            route_for_match = (
                e.effective_route_path
                if e.effective_route_status == "resolved" and e.effective_route_path
                else e.route_path
            )
            norm_p = normalize_route_path(route_for_match)

            if route_for_match != "<dynamic>" and route_counts[(e.http_method, norm_p)] > 1:
                is_dup = True
                dup_msg = f"Duplicate route definition for {e.http_method} {e.route_path}"
                warning = f"{warning}; {dup_msg}" if warning else dup_msg

            # Match declaration in file
            decl_match = decl_by_name.get((e.file_path, e.handler_name))
            if not decl_match and "." in e.handler_name:
                short_name = e.handler_name.split(".")[-1]
                decl_match = decl_by_name.get((e.file_path, short_name))

            decl_id = e.handler_declaration_id
            docstring = e.docstring
            params = e.parameters

            if decl_match:
                decl_id = decl_match.declaration_id
                if not docstring and decl_match.docstring:
                    docstring = decl_match.docstring
                if not params and decl_match.parameters:
                    # Inherit declaration parameters
                    params = tuple(
                        EndpointParameter(
                            name=p.name,
                            param_type="query",
                            type_annotation=p.type_annotation,
                            has_default=p.has_default,
                        )
                        for p in decl_match.parameters
                    )

            processed.append(
                replace(
                    e,
                    handler_declaration_id=decl_id,
                    docstring=docstring,
                    parameters=params,
                    is_duplicate=is_dup,
                    warning=warning,
                )
            )

        return processed

    def get_api_index(
        self,
        db: Session,
        repository: ConnectedRepository,
        declarations: list[ExtractedDeclaration] | None = None,
    ) -> RepositoryApiIndex | None:
        """
        Retrieves or constructs the RepositoryApiIndex for the active graph of the repository.
        """
        active_graph = (
            db.query(ArchitectureGraphRecord)
            .filter(
                ArchitectureGraphRecord.connected_repository_id == repository.id,
                ArchitectureGraphRecord.status == "active",
            )
            .order_by(ArchitectureGraphRecord.created_at.desc())
            .first()
        )
        if not active_graph:
            return None

        # Check cache
        cached = self.cache.get(repository.id, active_graph.id)
        if cached is not None:
            return cached

        # Eagerly load nodes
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
        raw_endpoints: list[DiscoveredEndpoint] = []
        source_files: dict[str, str] = {}

        file_nodes = [n for n in graph_record.nodes if n.node_type == "file"]
        for f_node in file_nodes:
            file_path = f_node.file_path
            abs_path = repo_dir / file_path
            if not abs_path.is_file():
                continue

            try:
                content = self.parser.read_file(abs_path)
                source_files[file_path.replace("\\", "/").lstrip("/")] = content
                eps = self.extractor.extract(content, file_path)
                raw_endpoints.extend(eps)
            except Exception as e:
                logger.warning("Could not extract API endpoints from %s: %s", file_path, e)

        # Correlate with declarations
        composed_endpoints = resolve_fastapi_route_prefixes(source_files, raw_endpoints)
        processed_endpoints = self._correlate_and_detect_duplicates(
            raw_endpoints=composed_endpoints,
            declarations=declarations or [],
        )

        index = RepositoryApiIndex(
            repository_id=repository.id,
            graph_id=active_graph.id,
            endpoints=processed_endpoints,
        )
        self.cache.put(repository.id, active_graph.id, index)
        return index

    def build_index_from_files(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        files_dict: dict[str, str],
        declarations: list[ExtractedDeclaration] | None = None,
    ) -> RepositoryApiIndex:
        """
        Builds a RepositoryApiIndex directly from an in-memory dictionary of files,
        ideal for testing and standalone analysis without disk dependencies.
        """
        raw_endpoints: list[DiscoveredEndpoint] = []
        for file_path, content in files_dict.items():
            norm_path = file_path.replace("\\", "/").lstrip("/")
            eps = self.extractor.extract(content, norm_path)
            raw_endpoints.extend(eps)

        raw_endpoints = resolve_fastapi_route_prefixes(files_dict, raw_endpoints)

        processed = self._correlate_and_detect_duplicates(
            raw_endpoints=raw_endpoints,
            declarations=declarations or [],
        )

        index = RepositoryApiIndex(
            repository_id=repository_id,
            graph_id=graph_id,
            endpoints=processed,
        )
        self.cache.put(repository_id, graph_id, index)
        return index
