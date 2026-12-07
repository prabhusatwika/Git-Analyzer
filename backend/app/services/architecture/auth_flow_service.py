from __future__ import annotations

import collections
import logging
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, selectinload

from app.models.architecture import ArchitectureGraphRecord
from app.models.connected_repository import ConnectedRepository
from app.services.architecture.api_discovery_service import ApiDiscoveryService
from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.auth_flow_extractor import (
    AuthFlowEdge,
    AuthFlowExtractor,
    AuthProvider,
    AuthRequirement,
    DiscoveredRolePermission,
    ProtectedEndpoint,
    SecurityFinding,
)
from app.services.architecture.declaration_extractor import ExtractedDeclaration
from app.services.architecture.declaration_service import DeclarationMappingService
from app.services.parser.file_parser import FileParser
from app.services.repository.clone_service import repository_storage_path

logger = logging.getLogger(__name__)


class RepositoryAuthIndex:
    """
    Immutable in-memory index of discovered authentication providers,
    protected/public/unprotected endpoints, authorization requirements,
    RBAC definitions, authentication flows, and security diagnostics.
    """

    def __init__(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        providers: list[AuthProvider],
        protected_endpoints: list[ProtectedEndpoint],
        requirements: list[AuthRequirement],
        roles_and_permissions: list[DiscoveredRolePermission],
        flows: list[AuthFlowEdge],
        findings: list[SecurityFinding],
    ) -> None:
        self.repository_id = repository_id
        self.graph_id = graph_id

        # Sort all components deterministically
        self.providers = sorted(
            providers,
            key=lambda p: (p.file_path, p.line_number, p.name),
        )
        self.protected_endpoints = sorted(
            protected_endpoints,
            key=lambda e: (e.file_path, e.start_line, e.http_method, e.route_path),
        )
        self.endpoints_by_id: dict[str, ProtectedEndpoint] = {
            e.endpoint_id: e for e in self.protected_endpoints
        }
        self.requirements = sorted(
            requirements,
            key=lambda r: (r.file_path, r.line_number, r.name),
        )
        self.roles_and_permissions = sorted(
            roles_and_permissions,
            key=lambda rp: (rp.kind, rp.name, rp.file_path),
        )
        self.flows = sorted(
            flows,
            key=lambda f: (f.file_path, f.line_number, f.flow_type, f.source_node),
        )
        self.findings = sorted(
            findings,
            key=lambda fn: (fn.severity, fn.file_path, fn.line_number, fn.finding_id),
        )

        # Precompute summary metrics
        protected_count = 0
        public_count = 0
        unprotected_count = 0
        ambiguous_count = 0
        frameworks: dict[str, int] = collections.defaultdict(int)
        mechanisms: dict[str, int] = collections.defaultdict(int)
        findings_by_severity: dict[str, int] = collections.defaultdict(int)

        for ep in self.protected_endpoints:
            frameworks[ep.framework] += 1
            if ep.protection_status == "protected":
                protected_count += 1
            elif ep.protection_status == "public":
                public_count += 1
            elif ep.protection_status == "unprotected":
                unprotected_count += 1
            else:
                ambiguous_count += 1

            for m in ep.mechanisms:
                mechanisms[m] += 1

        for p in self.providers:
            for m in p.mechanisms:
                mechanisms[m] += 1

        for fn in self.findings:
            findings_by_severity[fn.severity] += 1

        total_roles = sum(1 for rp in self.roles_and_permissions if rp.kind == "role")
        total_permissions = sum(
            1 for rp in self.roles_and_permissions if rp.kind in ("permission", "scope")
        )

        self.summary: dict[str, Any] = {
            "repository_id": str(repository_id),
            "graph_id": str(graph_id),
            "total_providers": len(self.providers),
            "total_routes": len(self.protected_endpoints),
            "protected_routes": protected_count,
            "public_routes": public_count,
            "unprotected_routes": unprotected_count,
            "ambiguous_routes": ambiguous_count,
            "total_roles": total_roles,
            "total_permissions": total_permissions,
            "total_flows": len(self.flows),
            "total_findings": len(self.findings),
            "findings_by_severity": dict(sorted(findings_by_severity.items())),
            "mechanisms": dict(sorted(mechanisms.items())),
            "frameworks": dict(sorted(frameworks.items())),
        }

    def get_overview(self) -> dict[str, Any]:
        """Returns the high-level authentication overview for the repository."""
        return self.summary

    def list_providers(
        self,
        provider_type: str | None = None,
        mechanism: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AuthProvider], int, bool]:
        """Filters and paginates discovered authentication providers."""
        results = self.providers
        if provider_type:
            pt_clean = provider_type.strip().lower()
            results = [p for p in results if p.provider_type.lower() == pt_clean]
        if mechanism:
            m_clean = mechanism.strip().lower()
            results = [p for p in results if any(mech.lower() == m_clean for mech in p.mechanisms)]

        total = len(results)
        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        sliced = results[bounded_offset : bounded_offset + bounded_limit]
        is_truncated = (bounded_offset + len(sliced)) < total
        return sliced, total, is_truncated

    def list_protected_routes(
        self,
        protection_status: str | None = None,
        framework: str | None = None,
        mechanism: str | None = None,
        role: str | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ProtectedEndpoint], int, bool]:
        """Filters and paginates protected/public/unprotected routes."""
        results = self.protected_endpoints

        if protection_status:
            ps_clean = protection_status.strip().lower()
            results = [e for e in results if e.protection_status.lower() == ps_clean]

        if framework:
            fw_clean = framework.strip().lower()
            results = [e for e in results if e.framework.lower() == fw_clean]

        if mechanism:
            m_clean = mechanism.strip().lower()
            results = [e for e in results if any(mech.lower() == m_clean for mech in e.mechanisms)]

        if role:
            r_clean = role.strip().lower()
            results = [e for e in results if any(rl.lower() == r_clean for rl in e.roles_required)]

        if search:
            q_clean = search.strip().lower()
            results = [
                e
                for e in results
                if q_clean in e.route_path.lower()
                or q_clean in e.handler_name.lower()
                or q_clean in e.file_path.lower()
            ]

        total = len(results)
        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        sliced = results[bounded_offset : bounded_offset + bounded_limit]
        is_truncated = (bounded_offset + len(sliced)) < total
        return sliced, total, is_truncated

    def get_route_detail(self, endpoint_id: str) -> ProtectedEndpoint | None:
        """Looks up a specific route posture by endpoint_id."""
        return self.endpoints_by_id.get(endpoint_id)

    def list_permissions(
        self,
        kind: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[DiscoveredRolePermission], int, bool]:
        """Filters and paginates discovered roles and permissions."""
        results = self.roles_and_permissions
        if kind:
            k_clean = kind.strip().lower()
            results = [rp for rp in results if rp.kind.lower() == k_clean]

        total = len(results)
        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        sliced = results[bounded_offset : bounded_offset + bounded_limit]
        is_truncated = (bounded_offset + len(sliced)) < total
        return sliced, total, is_truncated

    def list_flows(
        self,
        flow_type: str | None = None,
        mechanism: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AuthFlowEdge], int, bool]:
        """Filters and paginates traced authentication flows."""
        results = self.flows
        if flow_type:
            ft_clean = flow_type.strip().lower()
            results = [f for f in results if f.flow_type.lower() == ft_clean]
        if mechanism:
            m_clean = mechanism.strip().lower()
            results = [f for f in results if f.mechanism.lower() == m_clean]

        total = len(results)
        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        sliced = results[bounded_offset : bounded_offset + bounded_limit]
        is_truncated = (bounded_offset + len(sliced)) < total
        return sliced, total, is_truncated

    def list_findings(
        self,
        category: str | None = None,
        severity: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[SecurityFinding], int, bool]:
        """Filters and paginates security diagnostics."""
        results = self.findings
        if category:
            c_clean = category.strip().lower()
            results = [fn for fn in results if fn.category.lower() == c_clean]
        if severity:
            s_clean = severity.strip().lower()
            results = [fn for fn in results if fn.severity.lower() == s_clean]

        total = len(results)
        bounded_limit = max(1, min(limit, 200))
        bounded_offset = max(0, offset)
        sliced = results[bounded_offset : bounded_offset + bounded_limit]
        is_truncated = (bounded_offset + len(sliced)) < total
        return sliced, total, is_truncated


class BoundedAuthFlowCache:
    """
    Thread-safe bounded LRU cache for RepositoryAuthIndex instances.
    Keyed by (repository_id, active_graph_id).
    """

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self._cache: OrderedDict[tuple[uuid.UUID, uuid.UUID], RepositoryAuthIndex] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, repository_id: uuid.UUID, graph_id: uuid.UUID) -> RepositoryAuthIndex | None:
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
        index: RepositoryAuthIndex,
    ) -> None:
        key = (repository_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = index
            if len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)

    def invalidate(self, repository_id: uuid.UUID) -> None:
        with self._lock:
            keys_to_remove = [k for k in self._cache if k[0] == repository_id]
            for k in keys_to_remove:
                del self._cache[k]

    def invalidate_repository(self, repository_id: uuid.UUID) -> None:
        self.invalidate(repository_id)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


class AuthFlowService:
    """
    Service managing static authentication and authorization analysis,
    caching indices, and correlating findings with Stage 4.4 and Stage 4.5.
    """

    def __init__(
        self,
        storage_root: Path | None = None,
        parser: FileParser | None = None,
        api_discovery_service: ApiDiscoveryService | None = None,
        declaration_service: DeclarationMappingService | None = None,
    ) -> None:
        self.storage_root = (
            Path(storage_root).resolve() if storage_root else Path("storage/repositories").resolve()
        )
        self.parser = parser or FileParser()
        self.extractor = AuthFlowExtractor()
        self.api_discovery_service = api_discovery_service or ApiDiscoveryService(
            storage_root=self.storage_root,
            parser=self.parser,
        )
        self.declaration_service = declaration_service or DeclarationMappingService(
            storage_root=self.storage_root,
            parser=self.parser,
        )
        self.cache = BoundedAuthFlowCache(max_entries=16)

    def invalidate_cache(self, repository_id: uuid.UUID) -> None:
        """Evicts cached auth flow indexes for a repository."""
        self.cache.invalidate(repository_id)

    def get_auth_index(
        self,
        db: Session,
        repository: ConnectedRepository,
        declarations: list[ExtractedDeclaration] | None = None,
        endpoints: list[DiscoveredEndpoint] | None = None,
    ) -> RepositoryAuthIndex | None:
        """
        Retrieves or constructs the RepositoryAuthIndex for the active graph of the repository.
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

        # Retrieve declarations and endpoints if not passed
        if declarations is None:
            decl_idx = self.declaration_service.get_declaration_index(db, repository)
            declarations = list(decl_idx.declarations_by_id.values()) if decl_idx else []

        if endpoints is None:
            api_idx = self.api_discovery_service.get_api_index(
                db, repository, declarations=declarations
            )
            endpoints = api_idx.endpoints if api_idx else []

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
                logger.warning("Could not read file %s for auth flow analysis: %s", file_path, e)

        # Also discover any frontend auth files or middleware if not in file_nodes
        extra_patterns = ["**/middleware.ts", "**/middleware.js", "**/auth.ts", "**/auth/config.ts"]
        for pat in extra_patterns:
            for extra_path in repo_dir.glob(pat):
                rel_path = extra_path.relative_to(repo_dir).as_posix()
                if rel_path not in files_dict and extra_path.is_file():
                    try:
                        files_dict[rel_path] = self.parser.read_file(extra_path)
                    except Exception:
                        pass

        # Extract auth postures and flows
        providers, protected_eps, reqs, roles_perms, flows, findings = self.extractor.extract(
            files=files_dict,
            endpoints=endpoints,
        )

        index = RepositoryAuthIndex(
            repository_id=repository.id,
            graph_id=active_graph.id,
            providers=providers,
            protected_endpoints=protected_eps,
            requirements=reqs,
            roles_and_permissions=roles_perms,
            flows=flows,
            findings=findings,
        )
        self.cache.put(repository.id, active_graph.id, index)
        return index

    def build_index_from_files(
        self,
        repository_id: uuid.UUID,
        graph_id: uuid.UUID,
        files_dict: dict[str, str],
        declarations: list[ExtractedDeclaration] | None = None,
        endpoints: list[DiscoveredEndpoint] | None = None,
    ) -> RepositoryAuthIndex:
        """
        Builds a RepositoryAuthIndex directly from an in-memory dictionary of files,
        ideal for testing and standalone analysis without disk dependencies.
        """
        if endpoints is None:
            api_idx = self.api_discovery_service.build_index_from_files(
                repository_id=repository_id,
                graph_id=graph_id,
                files_dict=files_dict,
                declarations=declarations,
            )
            endpoints = api_idx.endpoints

        providers, protected_eps, reqs, roles_perms, flows, findings = self.extractor.extract(
            files=files_dict,
            endpoints=endpoints,
        )

        index = RepositoryAuthIndex(
            repository_id=repository_id,
            graph_id=graph_id,
            providers=providers,
            protected_endpoints=protected_eps,
            requirements=reqs,
            roles_and_permissions=roles_perms,
            flows=flows,
            findings=findings,
        )
        self.cache.put(repository_id, graph_id, index)
        return index
