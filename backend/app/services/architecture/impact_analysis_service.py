from __future__ import annotations

import collections
import hashlib
import logging
import posixpath
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.models.connected_repository import ConnectedRepository
from app.services.architecture.api_discovery_service import ApiDiscoveryService
from app.services.architecture.auth_flow_service import AuthFlowService
from app.services.architecture.database_schema_service import DatabaseSchemaService
from app.services.architecture.declaration_service import DeclarationMappingService
from app.services.architecture.dependency_graph import (
    DependencyGraph,
    validate_and_canonicalize_path,
)
from app.services.architecture.execution_flow_service import ExecutionFlowService
from app.services.parser.file_parser import FileParser

logger = logging.getLogger(__name__)


def _compute_hash_id(*parts: str) -> str:
    h = hashlib.sha256("::".join(parts).encode("utf-8")).hexdigest()
    return h[:16]


@dataclass(frozen=True)
class ImpactedEntity:
    """Represents a discrete entity potentially affected by modifying a target component."""

    entity_id: str
    entity_type: str  # file, declaration, api_endpoint, database_model, auth_guard, execution_flow
    name: str
    file_path: str
    line_number: int = 1
    impact_type: str = "direct"  # direct, transitive
    relationship: str = "imports_directly"
    depth: int = 1
    confidence: float = 1.0
    risk_level: str = "medium"  # critical, high, medium, low, info
    explanation: str = ""
    evidence: str = ""


@dataclass(frozen=True)
class ImpactAnalysisResult:
    """Granular results of a cross-file impact traversal for a target entity."""

    target_id: str
    target_type: str  # file, declaration, api_endpoint, database_model
    target_name: str
    target_file: str
    max_depth_applied: int
    total_impacted: int
    direct_impact_count: int
    transitive_impact_count: int
    impact_by_type: dict[str, int]
    highest_risk_level: str
    impacted_entities: list[ImpactedEntity]


@dataclass(frozen=True)
class ImpactDiagnostic:
    """Diagnostic highlighting high blast radius, circular impact chains, or risk signals."""

    diagnostic_id: str
    category: str  # high_blast_radius, circular_impact_chain, sensitive_exposure_risk
    severity: str  # critical, high, medium, low, info
    message: str
    file_path: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImpactSummary:
    """Overview metrics of blast radius and dependency fan-in across the repository."""

    repository_id: str
    graph_id: str
    total_files: int
    total_declarations: int
    total_endpoints: int
    total_models: int
    avg_fan_in: float
    max_fan_in: int
    max_fan_in_file: str
    highest_impact_files: list[dict[str, Any]]
    circular_dependency_files_count: int


class BoundedImpactCache:
    """Thread-safe LRU cache storing up to max_entries impact analysis results."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self._cache: OrderedDict[tuple[uuid.UUID, uuid.UUID], Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, repository_id: uuid.UUID, graph_id: uuid.UUID) -> Any | None:
        key = (repository_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, repository_id: uuid.UUID, graph_id: uuid.UUID, value: Any) -> None:
        key = (repository_id, graph_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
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


class CrossFileImpactEngine:
    """
    Computes cross-file blast radius and impact relationships across files,
    functions, classes, API routes, database models, and execution flows.
    """

    def __init__(
        self,
        dep_graph: DependencyGraph,
        declarations: list[Any] | None = None,
        endpoints: list[Any] | None = None,
        models: list[Any] | None = None,
        auth_index: Any | None = None,
        exec_index: Any | None = None,
    ) -> None:
        self.dep_graph = dep_graph
        self.declarations = declarations or []
        self.endpoints = endpoints or []
        self.models = models or []
        self.auth_index = auth_index
        self.exec_index = exec_index

        # Index components for fast cross-correlation
        self.decls_by_file: dict[str, list[Any]] = collections.defaultdict(list)
        self.decls_by_id: dict[str, Any] = {}
        for d in self.declarations:
            self.decls_by_file[d.file_path].append(d)
            self.decls_by_id[d.declaration_id] = d

        self.endpoints_by_file: dict[str, list[Any]] = collections.defaultdict(list)
        self.endpoints_by_id: dict[str, Any] = {}
        for ep in self.endpoints:
            self.endpoints_by_file[ep.file_path].append(ep)
            self.endpoints_by_id[ep.endpoint_id] = ep

        self.models_by_file: dict[str, list[Any]] = collections.defaultdict(list)
        self.models_by_name: dict[str, Any] = {}
        for m in self.models:
            self.models_by_file[m.file_path].append(m)
            self.models_by_name[m.model_name.lower()] = m
            if m.table_name:
                self.models_by_name[m.table_name.lower()] = m

    def analyze_file_impact(self, file_path: str, max_depth: int = 3) -> ImpactAnalysisResult:
        """
        Determines what files, declarations, API routes, models, and flows are impacted
        if the specified file is modified.
        """
        bounded_depth = max(1, min(max_depth, 10))
        impacted_entities: list[ImpactedEntity] = []
        seen_entity_ids: set[str] = set()

        # 1. Reverse BFS on file-level dependency graph (Who imports file_path?)
        visited_depths: dict[str, int] = {}
        queue: collections.deque[tuple[str, int]] = collections.deque([(file_path, 0)])

        while queue:
            curr_file, depth = queue.popleft()
            if depth >= bounded_depth:
                continue

            # Dependent files are in reverse_adj (files that import curr_file)
            dependents = sorted(self.dep_graph.reverse_adj.get(curr_file, set()))
            for dep_file in dependents:
                next_depth = depth + 1
                if dep_file not in visited_depths or next_depth < visited_depths[dep_file]:
                    visited_depths[dep_file] = next_depth
                    queue.append((dep_file, next_depth))

                    is_direct = next_depth == 1
                    impact_type = "direct" if is_direct else "transitive"
                    rel = "imports_directly" if is_direct else "imports_transitively"
                    fan_in = len(self.dep_graph.reverse_adj.get(dep_file, set()))

                    # Risk assessment based on fan-in and depth
                    if is_direct and fan_in >= 5:
                        risk = "high"
                    elif is_direct:
                        risk = "medium"
                    else:
                        risk = "low"

                    explanation = (
                        f"Directly imports '{file_path}'"
                        if is_direct
                        else (
                            f"Transitively imports '{file_path}' "
                            f"via '{curr_file}' at depth {next_depth}"
                        )
                    )

                    entity_id = _compute_hash_id(dep_file, str(next_depth), "file_dep")
                    if entity_id not in seen_entity_ids:
                        seen_entity_ids.add(entity_id)
                        impacted_entities.append(
                            ImpactedEntity(
                                entity_id=entity_id,
                                entity_type="file",
                                name=dep_file,
                                file_path=dep_file,
                                line_number=1,
                                impact_type=impact_type,
                                relationship=rel,
                                depth=next_depth,
                                confidence=1.0 if is_direct else 0.85,
                                risk_level=risk,
                                explanation=explanation,
                                evidence=f"Import dependency from {dep_file} -> {curr_file}",
                            )
                        )

        # 2. Correlate local API routes defined in file_path
        local_eps = self.endpoints_by_file.get(file_path, [])
        for ep in local_eps:
            eid = _compute_hash_id(ep.endpoint_id, "api_local")
            if eid not in seen_entity_ids:
                seen_entity_ids.add(eid)
                impacted_entities.append(
                    ImpactedEntity(
                        entity_id=eid,
                        entity_type="api_endpoint",
                        name=f"{ep.http_method} {ep.route_path}",
                        file_path=file_path,
                        line_number=ep.start_line,
                        impact_type="direct",
                        relationship="handles_route",
                        depth=1,
                        confidence=1.0,
                        risk_level="high",
                        explanation=(
                            f"API contract for {ep.http_method} {ep.route_path} "
                            f"defined in this file"
                        ),
                        evidence=f"{ep.http_method} {ep.route_path} ({ep.framework})",
                    )
                )

        # 3. Correlate local database models defined in file_path
        local_models = self.models_by_file.get(file_path, [])
        for m in local_models:
            mid = _compute_hash_id(m.model_name, m.file_path, "model_local")
            if mid not in seen_entity_ids:
                seen_entity_ids.add(mid)
                m_start_line = getattr(m, "start_line", getattr(m, "line_number", 1))
                has_pk = any(getattr(c, "is_primary_key", False) for c in getattr(m, "columns", ()))
                impacted_entities.append(
                    ImpactedEntity(
                        entity_id=mid,
                        entity_type="database_model",
                        name=m.model_name,
                        file_path=file_path,
                        line_number=m_start_line,
                        impact_type="direct",
                        relationship="defines_model",
                        depth=1,
                        confidence=1.0,
                        risk_level="critical" if has_pk else "high",
                        explanation=f"Database model '{m.model_name}' schema defined in this file",
                        evidence=f"Table: {m.table_name or m.model_name} ({m.orm_framework})",
                    )
                )

        # 4. Correlate local declarations in file_path
        local_decls = self.decls_by_file.get(file_path, [])
        for d in local_decls:
            did = _compute_hash_id(d.declaration_id, "decl_local")
            if did not in seen_entity_ids:
                seen_entity_ids.add(did)
                impacted_entities.append(
                    ImpactedEntity(
                        entity_id=did,
                        entity_type="declaration",
                        name=d.name,
                        file_path=file_path,
                        line_number=d.start_line,
                        impact_type="direct",
                        relationship="defined_in_file",
                        depth=1,
                        confidence=1.0,
                        risk_level="medium",
                        explanation=(
                            f"Declaration '{d.name}' ({d.declaration_type}) defined in this file"
                        ),
                        evidence=f"{d.declaration_type} {d.qualified_name}",
                    )
                )

        # 5. Correlate caller declarations in directly dependent files
        if self.exec_index:
            for c in self.exec_index.call_edges:
                if c.callee_file == file_path or (
                    c.callee_name in {d.name for d in local_decls} and c.caller_file != file_path
                ):
                    cid = _compute_hash_id(c.call_id, "call_dependent")
                    if cid not in seen_entity_ids:
                        seen_entity_ids.add(cid)
                        impacted_entities.append(
                            ImpactedEntity(
                                entity_id=cid,
                                entity_type="declaration",
                                name=c.caller_name,
                                file_path=c.caller_file,
                                line_number=c.line_number,
                                impact_type="direct",
                                relationship="calls_function",
                                depth=1,
                                confidence=0.95,
                                risk_level="high",
                                explanation=(
                                    f"Function '{c.caller_name}' calls '{c.callee_name}' "
                                    f"defined in '{file_path}'"
                                ),
                                evidence=c.evidence or f"Call to {c.callee_name}",
                            )
                        )

        # Sort deterministically: depth asc, risk priority, file_path, line_number
        impacted_entities.sort(
            key=lambda e: (
                e.depth,
                {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}.get(e.risk_level, 5),
                e.file_path,
                e.line_number,
                e.name,
            )
        )

        return self._build_result(
            target_id=file_path,
            target_type="file",
            target_name=posixpath.basename(file_path),
            target_file=file_path,
            max_depth=bounded_depth,
            entities=impacted_entities,
        )

    def analyze_declaration_impact(
        self, declaration_id: str, max_depth: int = 3
    ) -> ImpactAnalysisResult:
        """
        Determines what callers, API routes, models, and flows are impacted
        if the specified declaration is modified.
        """
        bounded_depth = max(1, min(max_depth, 10))
        target_decl = self.decls_by_id.get(declaration_id)
        if not target_decl:
            raise KeyError(f"Declaration '{declaration_id}' not found.")

        impacted_entities: list[ImpactedEntity] = []
        seen_entity_ids: set[str] = set()

        # 1. Direct and transitive callers from execution flow call edges
        target_name = target_decl.name
        target_file = target_decl.file_path

        queue: collections.deque[tuple[str, str, int]] = collections.deque(
            [(target_file, target_name, 0)]
        )
        visited_callers: set[tuple[str, str]] = {(target_file, target_name)}

        if self.exec_index:
            while queue:
                curr_file, curr_name, depth = queue.popleft()
                if depth >= bounded_depth:
                    continue

                for c in self.exec_index.call_edges:
                    # Matches calls into curr_name
                    matches_call = False
                    if c.callee_file and c.callee_file == curr_file and c.callee_name == curr_name:
                        matches_call = True
                    elif not c.callee_file and c.callee_name == curr_name:
                        matches_call = True

                    if matches_call:
                        caller_key = (c.caller_file, c.caller_name)
                        if caller_key not in visited_callers:
                            visited_callers.add(caller_key)
                            next_depth = depth + 1
                            queue.append((c.caller_file, c.caller_name, next_depth))

                            is_direct = next_depth == 1
                            cid = _compute_hash_id(c.caller_file, c.caller_name, str(next_depth))
                            if cid not in seen_entity_ids:
                                seen_entity_ids.add(cid)
                                impacted_entities.append(
                                    ImpactedEntity(
                                        entity_id=cid,
                                        entity_type="declaration",
                                        name=c.caller_name,
                                        file_path=c.caller_file,
                                        line_number=c.line_number,
                                        impact_type="direct" if is_direct else "transitive",
                                        relationship="calls_function",
                                        depth=next_depth,
                                        confidence=0.95 if is_direct else 0.8,
                                        risk_level="high" if is_direct else "medium",
                                        explanation=(
                                            f"Direct caller invoking '{curr_name}'"
                                            if is_direct
                                            else (
                                                f"Transitive caller invoking '{curr_name}' "
                                                f"at depth {next_depth}"
                                            )
                                        ),
                                        evidence=c.evidence or f"Call to {curr_name}",
                                    )
                                )

        # 2. Correlate API endpoints exposed or handled by this declaration
        for ep in self.endpoints:
            if (
                ep.handler_declaration_id == declaration_id
                or (ep.file_path == target_file and ep.handler_name == target_name)
            ):
                epid = _compute_hash_id(ep.endpoint_id, "api_handler")
                if epid not in seen_entity_ids:
                    seen_entity_ids.add(epid)
                    impacted_entities.append(
                        ImpactedEntity(
                            entity_id=epid,
                            entity_type="api_endpoint",
                            name=f"{ep.http_method} {ep.route_path}",
                            file_path=ep.file_path,
                            line_number=ep.start_line,
                            impact_type="direct",
                            relationship="handles_route",
                            depth=1,
                            confidence=1.0,
                            risk_level="critical",
                            explanation=(
                                f"Direct handler for API endpoint "
                                f"{ep.http_method} {ep.route_path}"
                            ),
                            evidence=f"{ep.http_method} {ep.route_path} -> {target_name}",
                        )
                    )

        # 3. Correlate database models if declaration is a model class
        target_model = self.models_by_name.get(target_name.lower())
        if target_model and target_model.file_path == target_file:
            mid = _compute_hash_id(target_model.model_name, "model_decl")
            if mid not in seen_entity_ids:
                seen_entity_ids.add(mid)
                tm_start_line = getattr(
                    target_model, "start_line", getattr(target_model, "line_number", 1)
                )
                impacted_entities.append(
                    ImpactedEntity(
                        entity_id=mid,
                        entity_type="database_model",
                        name=target_model.model_name,
                        file_path=target_file,
                        line_number=tm_start_line,
                        impact_type="direct",
                        relationship="defines_model",
                        depth=1,
                        confidence=1.0,
                        risk_level="critical",
                        explanation=(
                            f"Declaration defines database model '{target_model.model_name}'"
                        ),
                        evidence=f"Table: {target_model.table_name}",
                    )
                )

        # Sort deterministically
        impacted_entities.sort(
            key=lambda e: (
                e.depth,
                {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}.get(e.risk_level, 5),
                e.file_path,
                e.line_number,
                e.name,
            )
        )

        return self._build_result(
            target_id=declaration_id,
            target_type="declaration",
            target_name=target_name,
            target_file=target_file,
            max_depth=bounded_depth,
            entities=impacted_entities,
        )

    def analyze_api_impact(self, endpoint_id: str, max_depth: int = 3) -> ImpactAnalysisResult:
        """
        Determines what declarations, downstream calls, database models, and auth guards
        are impacted by modifying an API endpoint contract.
        """
        bounded_depth = max(1, min(max_depth, 10))
        target_ep = self.endpoints_by_id.get(endpoint_id)
        if not target_ep:
            raise KeyError(f"API Endpoint '{endpoint_id}' not found.")

        impacted_entities: list[ImpactedEntity] = []
        seen_entity_ids: set[str] = set()

        # 1. Handler declaration
        handler_decl = None
        if target_ep.handler_declaration_id:
            handler_decl = self.decls_by_id.get(target_ep.handler_declaration_id)
        if not handler_decl:
            for d in self.decls_by_file.get(target_ep.file_path, []):
                if d.name == target_ep.handler_name:
                    handler_decl = d
                    break

        if handler_decl:
            hid = _compute_hash_id(handler_decl.declaration_id, "api_handler_decl")
            if hid not in seen_entity_ids:
                seen_entity_ids.add(hid)
                impacted_entities.append(
                    ImpactedEntity(
                        entity_id=hid,
                        entity_type="declaration",
                        name=handler_decl.name,
                        file_path=handler_decl.file_path,
                        line_number=handler_decl.start_line,
                        impact_type="direct",
                        relationship="handler_implementation",
                        depth=1,
                        confidence=1.0,
                        risk_level="high",
                        explanation=(
                            f"Direct handler implementation for "
                            f"{target_ep.http_method} {target_ep.route_path}"
                        ),
                        evidence=f"Function {handler_decl.qualified_name}",
                    )
                )

        # 2. Downstream calls executed by handler
        if handler_decl and self.exec_index:
            for c in self.exec_index.call_edges:
                if c.caller_file == handler_decl.file_path and c.caller_name == handler_decl.name:
                    cid = _compute_hash_id(c.call_id, "downstream_call")
                    if cid not in seen_entity_ids:
                        seen_entity_ids.add(cid)
                        impacted_entities.append(
                            ImpactedEntity(
                                entity_id=cid,
                                entity_type="declaration",
                                name=c.callee_name,
                                file_path=c.callee_file or c.caller_file,
                                line_number=c.line_number,
                                impact_type="direct",
                                relationship="called_by_handler",
                                depth=2,
                                confidence=0.9,
                                risk_level="medium",
                                explanation=f"Called downstream by handler '{handler_decl.name}'",
                                evidence=c.evidence or f"Invocation of {c.callee_name}",
                            )
                        )

        # 3. Security posture / Auth requirements
        if self.auth_index:
            auth_ep = self.auth_index.endpoints_by_id.get(endpoint_id)
            if auth_ep and auth_ep.requirements:
                for req in auth_ep.requirements:
                    rid = _compute_hash_id(req.requirement_id, "auth_req")
                    if rid not in seen_entity_ids:
                        seen_entity_ids.add(rid)
                        impacted_entities.append(
                            ImpactedEntity(
                                entity_id=rid,
                                entity_type="auth_guard",
                                name=req.name,
                                file_path=req.file_path,
                                line_number=req.line_number,
                                impact_type="direct",
                                relationship="auth_dependency",
                                depth=1,
                                confidence=1.0,
                                risk_level="critical",
                                explanation=(
                                    f"Security guard attached to route ({req.mechanism})"
                                ),
                                evidence=req.evidence or req.name,
                            )
                        )

        # Sort deterministically
        impacted_entities.sort(
            key=lambda e: (
                e.depth,
                {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}.get(e.risk_level, 5),
                e.file_path,
                e.line_number,
                e.name,
            )
        )

        return self._build_result(
            target_id=endpoint_id,
            target_type="api_endpoint",
            target_name=f"{target_ep.http_method} {target_ep.route_path}",
            target_file=target_ep.file_path,
            max_depth=bounded_depth,
            entities=impacted_entities,
        )

    def analyze_model_impact(
        self, model_identifier: str, max_depth: int = 3
    ) -> ImpactAnalysisResult:
        """
        Determines what related database models, declarations, and API routes are
        impacted if a database model schema is modified.
        """
        bounded_depth = max(1, min(max_depth, 10))
        target_model = self.models_by_name.get(model_identifier.lower())
        if not target_model:
            raise KeyError(f"Database Model '{model_identifier}' not found.")

        impacted_entities: list[ImpactedEntity] = []
        seen_entity_ids: set[str] = set()

        # 1. Related models through foreign keys / relationships
        for rel in target_model.relationships:
            related_m = self.models_by_name.get(rel.target_model.lower())
            if related_m:
                mid = _compute_hash_id(related_m.model_name, "related_model")
                if mid not in seen_entity_ids:
                    seen_entity_ids.add(mid)
                    rel_line = getattr(
                        related_m, "start_line", getattr(related_m, "line_number", 1)
                    )
                    impacted_entities.append(
                        ImpactedEntity(
                            entity_id=mid,
                            entity_type="database_model",
                            name=related_m.model_name,
                            file_path=related_m.file_path,
                            line_number=rel_line,
                            impact_type="direct",
                            relationship="foreign_key_relation",
                            depth=1,
                            confidence=0.95,
                            risk_level="high",
                            explanation=(
                                f"Direct {rel.relationship_type} relation with "
                                f"'{target_model.model_name}'"
                            ),
                            evidence=f"Relation '{rel.relationship_name}' -> {rel.target_model}",
                        )
                    )

        # 2. Connected declarations accessing or defining the model
        if target_model.declaration_id and target_model.declaration_id in self.decls_by_id:
            d = self.decls_by_id[target_model.declaration_id]
            did = _compute_hash_id(d.declaration_id, "model_declaration")
            if did not in seen_entity_ids:
                seen_entity_ids.add(did)
                impacted_entities.append(
                    ImpactedEntity(
                        entity_id=did,
                        entity_type="declaration",
                        name=d.name,
                        file_path=d.file_path,
                        line_number=d.start_line,
                        impact_type="direct",
                        relationship="defines_model",
                        depth=1,
                        confidence=1.0,
                        risk_level="high",
                        explanation=f"Declaration defining model '{target_model.model_name}'",
                        evidence=f"Declaration {d.qualified_name}",
                    )
                )

        for decl_name in getattr(target_model, "connected_declarations", ()):
            for d in self.declarations:
                if d.name == decl_name:
                    did = _compute_hash_id(d.declaration_id, "connected_decl")
                    if did not in seen_entity_ids:
                        seen_entity_ids.add(did)
                        impacted_entities.append(
                            ImpactedEntity(
                                entity_id=did,
                                entity_type="declaration",
                                name=d.name,
                                file_path=d.file_path,
                                line_number=d.start_line,
                                impact_type="direct",
                                relationship="accesses_model",
                                depth=1,
                                confidence=0.9,
                                risk_level="medium",
                                explanation=(
                                    f"Declaration accessing model '{target_model.model_name}'"
                                ),
                                evidence=f"Declaration {d.qualified_name}",
                            )
                        )

        # 3. Connected API endpoints exposing the model
        for ep_path in getattr(target_model, "connected_endpoints", ()):
            for ep in self.endpoints:
                if ep.route_path == ep_path:
                    epid = _compute_hash_id(ep.endpoint_id, "connected_api")
                    if epid not in seen_entity_ids:
                        seen_entity_ids.add(epid)
                        impacted_entities.append(
                            ImpactedEntity(
                                entity_id=epid,
                                entity_type="api_endpoint",
                                name=f"{ep.http_method} {ep.route_path}",
                                file_path=ep.file_path,
                                line_number=ep.start_line,
                                impact_type="direct",
                                relationship="exposes_model",
                                depth=1,
                                confidence=0.9,
                                risk_level="high",
                                explanation=(
                                    f"API route exposing operations for "
                                    f"'{target_model.model_name}'"
                                ),
                                evidence=f"{ep.http_method} {ep.route_path}",
                            )
                        )

        # Also discover API endpoints whose route or handler name refers to the model or table
        for ep in self.endpoints:
            ep_sig = f"{ep.route_path} {ep.handler_name}".lower()
            if target_model.model_name.lower() in ep_sig or (
                target_model.table_name and target_model.table_name.lower() in ep_sig
            ):
                epid = _compute_hash_id(ep.endpoint_id, "model_inferred_api")
                if epid not in seen_entity_ids:
                    seen_entity_ids.add(epid)
                    impacted_entities.append(
                        ImpactedEntity(
                            entity_id=epid,
                            entity_type="api_endpoint",
                            name=f"{ep.http_method} {ep.route_path}",
                            file_path=ep.file_path,
                            line_number=ep.start_line,
                            impact_type="direct",
                            relationship="exposes_model",
                            depth=1,
                            confidence=0.85,
                            risk_level="high",
                            explanation=(
                                f"API route associated with model '{target_model.model_name}'"
                            ),
                            evidence=f"{ep.http_method} {ep.route_path} -> {ep.handler_name}",
                        )
                    )

        # Sort deterministically
        impacted_entities.sort(
            key=lambda e: (
                e.depth,
                {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}.get(e.risk_level, 5),
                e.file_path,
                e.line_number,
                e.name,
            )
        )

        return self._build_result(
            target_id=target_model.model_name,
            target_type="database_model",
            target_name=target_model.model_name,
            target_file=target_model.file_path,
            max_depth=bounded_depth,
            entities=impacted_entities,
        )

    def generate_impact_summary(self, repository_id: str, graph_id: str) -> ImpactSummary:
        """
        Computes repository-wide fan-in metrics and identifies top blast radius files.
        """
        all_files = sorted(self.dep_graph.file_nodes.keys())
        total_files = len(all_files)
        total_decls = len(self.declarations)
        total_eps = len(self.endpoints)
        total_models = len(self.models)

        file_fan_ins: dict[str, int] = {}
        for f in all_files:
            file_fan_ins[f] = len(self.dep_graph.reverse_adj.get(f, set()))

        total_fan_in = sum(file_fan_ins.values())
        avg_fan_in = round(total_fan_in / max(1, total_files), 2)

        sorted_by_fan_in = sorted(file_fan_ins.items(), key=lambda item: (-item[1], item[0]))
        max_fan_in_file = sorted_by_fan_in[0][0] if sorted_by_fan_in else ""
        max_fan_in = sorted_by_fan_in[0][1] if sorted_by_fan_in else 0

        highest_impact = [
            {"file_path": fp, "fan_in": count, "blast_radius_rank": idx + 1}
            for idx, (fp, count) in enumerate(sorted_by_fan_in[:5])
        ]

        circular_files = set()
        for scc in self.dep_graph.sccs:
            circular_files.update(scc)

        return ImpactSummary(
            repository_id=repository_id,
            graph_id=graph_id,
            total_files=total_files,
            total_declarations=total_decls,
            total_endpoints=total_eps,
            total_models=total_models,
            avg_fan_in=avg_fan_in,
            max_fan_in=max_fan_in,
            max_fan_in_file=max_fan_in_file,
            highest_impact_files=highest_impact,
            circular_dependency_files_count=len(circular_files),
        )

    def generate_diagnostics(self) -> list[ImpactDiagnostic]:
        """
        Generates security and architecture diagnostics based on impact surface.
        """
        diagnostics: list[ImpactDiagnostic] = []

        # 1. High blast radius modules (fan-in >= 5)
        for f, fan_in in sorted(self.dep_graph.reverse_adj.items()):
            count = len(fan_in)
            if count >= 5:
                did = _compute_hash_id(f, str(count), "blast_radius")
                diagnostics.append(
                    ImpactDiagnostic(
                        diagnostic_id=did,
                        category="high_blast_radius",
                        severity="high",
                        message=(
                            f"File '{f}' is imported by {count} other files. "
                            f"Changes carry high architectural risk."
                        ),
                        file_path=f,
                        details={"fan_in_count": count},
                    )
                )

        # 2. Circular impact chains from Stage 4.3 SCCs
        for idx, scc in enumerate(self.dep_graph.sccs):
            did = _compute_hash_id(str(idx), scc[0], "circular_chain")
            diagnostics.append(
                ImpactDiagnostic(
                    diagnostic_id=did,
                    category="circular_impact_chain",
                    severity="medium",
                    message=(
                        f"Circular dependency cycle detected involving {len(scc)} files: "
                        f"{', '.join(scc[:3])}..."
                    ),
                    file_path=scc[0],
                    details={"cycle_members": list(scc)},
                )
            )

        return diagnostics

    def _build_result(
        self,
        target_id: str,
        target_type: str,
        target_name: str,
        target_file: str,
        max_depth: int,
        entities: list[ImpactedEntity],
    ) -> ImpactAnalysisResult:
        direct_count = sum(1 for e in entities if e.impact_type == "direct")
        transitive_count = sum(1 for e in entities if e.impact_type == "transitive")

        type_counts: dict[str, int] = collections.defaultdict(int)
        for e in entities:
            type_counts[e.entity_type] += 1

        highest_risk = "info"
        for r in ("critical", "high", "medium", "low"):
            if any(e.risk_level == r for e in entities):
                highest_risk = r
                break

        return ImpactAnalysisResult(
            target_id=target_id,
            target_type=target_type,
            target_name=target_name,
            target_file=target_file,
            max_depth_applied=max_depth,
            total_impacted=len(entities),
            direct_impact_count=direct_count,
            transitive_impact_count=transitive_count,
            impact_by_type=dict(type_counts),
            highest_risk_level=highest_risk,
            impacted_entities=entities,
        )


class ImpactAnalysisService:
    """
    Subsystem coordinator managing cross-file impact queries, caching,
    and integration with Stages 4.3 through 4.8.
    """

    def __init__(
        self,
        storage_root: Path | None = None,
        parser: FileParser | None = None,
        declaration_service: DeclarationMappingService | None = None,
        api_discovery_service: ApiDiscoveryService | None = None,
        database_schema_service: DatabaseSchemaService | None = None,
        auth_flow_service: AuthFlowService | None = None,
        execution_flow_service: ExecutionFlowService | None = None,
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
        self.execution_flow_service = execution_flow_service or ExecutionFlowService(
            storage_root=self.storage_root,
            parser=self.parser,
            api_discovery_service=self.api_discovery_service,
            declaration_service=self.declaration_service,
            database_schema_service=self.database_schema_service,
            auth_flow_service=self.auth_flow_service,
        )
        self.cache = BoundedImpactCache(max_entries=16)

    def _get_engine(
        self,
        db: Session,
        repository: ConnectedRepository,
        dep_graph: DependencyGraph,
    ) -> CrossFileImpactEngine:
        decl_idx = self.declaration_service.get_declaration_index(db, repository)
        decls = list(decl_idx.declarations_by_id.values()) if decl_idx else []

        api_idx = self.api_discovery_service.get_api_index(db, repository, declarations=decls)
        endpoints = api_idx.endpoints if api_idx else []

        db_idx = self.database_schema_service.get_database_index(
            db, repository, declarations=decls
        )
        models = db_idx.models if db_idx else []

        auth_idx = self.auth_flow_service.get_auth_index(
            db, repository, declarations=decls, endpoints=endpoints
        )

        exec_idx = self.execution_flow_service.get_execution_index(
            db, repository, declarations=decls, endpoints=endpoints, models=models
        )

        return CrossFileImpactEngine(
            dep_graph=dep_graph,
            declarations=decls,
            endpoints=endpoints,
            models=models,
            auth_index=auth_idx,
            exec_index=exec_idx,
        )

    def analyze_file_impact(
        self,
        db: Session,
        repository: ConnectedRepository,
        dep_graph: DependencyGraph,
        file_path: str,
        max_depth: int = 3,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[ImpactAnalysisResult, bool]:
        canonical_path = validate_and_canonicalize_path(
            file_path, set(dep_graph.file_nodes.keys())
        )
        engine = self._get_engine(db, repository, dep_graph)
        full_res = engine.analyze_file_impact(canonical_path, max_depth=max_depth)

        total = len(full_res.impacted_entities)
        sliced = full_res.impacted_entities[offset : offset + limit]
        is_truncated = (offset + limit) < total

        bounded_res = ImpactAnalysisResult(
            target_id=full_res.target_id,
            target_type=full_res.target_type,
            target_name=full_res.target_name,
            target_file=full_res.target_file,
            max_depth_applied=full_res.max_depth_applied,
            total_impacted=total,
            direct_impact_count=full_res.direct_impact_count,
            transitive_impact_count=full_res.transitive_impact_count,
            impact_by_type=full_res.impact_by_type,
            highest_risk_level=full_res.highest_risk_level,
            impacted_entities=sliced,
        )
        return bounded_res, is_truncated

    def analyze_declaration_impact(
        self,
        db: Session,
        repository: ConnectedRepository,
        dep_graph: DependencyGraph,
        declaration_id: str,
        max_depth: int = 3,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[ImpactAnalysisResult, bool]:
        engine = self._get_engine(db, repository, dep_graph)
        full_res = engine.analyze_declaration_impact(declaration_id, max_depth=max_depth)

        total = len(full_res.impacted_entities)
        sliced = full_res.impacted_entities[offset : offset + limit]
        is_truncated = (offset + limit) < total

        bounded_res = ImpactAnalysisResult(
            target_id=full_res.target_id,
            target_type=full_res.target_type,
            target_name=full_res.target_name,
            target_file=full_res.target_file,
            max_depth_applied=full_res.max_depth_applied,
            total_impacted=total,
            direct_impact_count=full_res.direct_impact_count,
            transitive_impact_count=full_res.transitive_impact_count,
            impact_by_type=full_res.impact_by_type,
            highest_risk_level=full_res.highest_risk_level,
            impacted_entities=sliced,
        )
        return bounded_res, is_truncated

    def analyze_api_impact(
        self,
        db: Session,
        repository: ConnectedRepository,
        dep_graph: DependencyGraph,
        endpoint_id: str,
        max_depth: int = 3,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[ImpactAnalysisResult, bool]:
        engine = self._get_engine(db, repository, dep_graph)
        full_res = engine.analyze_api_impact(endpoint_id, max_depth=max_depth)

        total = len(full_res.impacted_entities)
        sliced = full_res.impacted_entities[offset : offset + limit]
        is_truncated = (offset + limit) < total

        bounded_res = ImpactAnalysisResult(
            target_id=full_res.target_id,
            target_type=full_res.target_type,
            target_name=full_res.target_name,
            target_file=full_res.target_file,
            max_depth_applied=full_res.max_depth_applied,
            total_impacted=total,
            direct_impact_count=full_res.direct_impact_count,
            transitive_impact_count=full_res.transitive_impact_count,
            impact_by_type=full_res.impact_by_type,
            highest_risk_level=full_res.highest_risk_level,
            impacted_entities=sliced,
        )
        return bounded_res, is_truncated

    def analyze_model_impact(
        self,
        db: Session,
        repository: ConnectedRepository,
        dep_graph: DependencyGraph,
        model_id_or_name: str,
        max_depth: int = 3,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[ImpactAnalysisResult, bool]:
        engine = self._get_engine(db, repository, dep_graph)
        full_res = engine.analyze_model_impact(model_id_or_name, max_depth=max_depth)

        total = len(full_res.impacted_entities)
        sliced = full_res.impacted_entities[offset : offset + limit]
        is_truncated = (offset + limit) < total

        bounded_res = ImpactAnalysisResult(
            target_id=full_res.target_id,
            target_type=full_res.target_type,
            target_name=full_res.target_name,
            target_file=full_res.target_file,
            max_depth_applied=full_res.max_depth_applied,
            total_impacted=total,
            direct_impact_count=full_res.direct_impact_count,
            transitive_impact_count=full_res.transitive_impact_count,
            impact_by_type=full_res.impact_by_type,
            highest_risk_level=full_res.highest_risk_level,
            impacted_entities=sliced,
        )
        return bounded_res, is_truncated

    def get_impact_summary(
        self,
        db: Session,
        repository: ConnectedRepository,
        dep_graph: DependencyGraph,
    ) -> ImpactSummary:
        engine = self._get_engine(db, repository, dep_graph)
        return engine.generate_impact_summary(
            repository_id=str(repository.id),
            graph_id=str(dep_graph.graph_id),
        )

    def get_impact_diagnostics(
        self,
        db: Session,
        repository: ConnectedRepository,
        dep_graph: DependencyGraph,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ImpactDiagnostic], int, bool]:
        engine = self._get_engine(db, repository, dep_graph)
        all_diags = engine.generate_diagnostics()

        total = len(all_diags)
        sliced = all_diags[offset : offset + limit]
        is_truncated = (offset + limit) < total
        return sliced, total, is_truncated
