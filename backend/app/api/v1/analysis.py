import collections
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.auth import get_verified_repository
from app.core.database import get_db
from app.models.connected_repository import ConnectedRepository
from app.schemas.architecture import (
    AggregatedFileEdgeSchema,
    AnalyzeArchitectureRequest,
    AnalyzeArchitectureResponse,
    ApiEndpointsResponse,
    ApiImpactResponse,
    ApiSummaryResponse,
    ArchitectureDependenciesResponse,
    ArchitectureEdgeSchema,
    ArchitectureEvidenceListResponse,
    ArchitectureEvidenceSchema,
    ArchitectureGraphResponse,
    ArchitectureNodeSchema,
    ArchitectureStatusResponse,
    AuthDiagnosticsResponse,
    AuthFlowEdgeSchema,
    AuthFlowsResponse,
    AuthOverviewResponse,
    AuthPermissionsResponse,
    AuthProviderSchema,
    AuthProvidersResponse,
    AuthRequirementSchema,
    ClientBackendRouteMatchesResponse,
    ClientBackendRouteMatchSchema,
    ClientRequestEvidenceSchema,
    ClientRequestsResponse,
    DatabaseMigrationsResponse,
    DatabaseModelSchema,
    DatabaseModelsResponse,
    DatabaseOverviewResponse,
    DatabaseRelationshipsResponse,
    DataFlowDetailResponse,
    DataFlowsResponse,
    DataFlowTraceSchema,
    DataSinkSchema,
    DataSourceSchema,
    DeclarationConnectionSchema,
    DeclarationConnectionsResponse,
    DeclarationImpactResponse,
    DeclarationListResponse,
    DeclarationSchema,
    DeclarationTreeItemSchema,
    DependencyCyclesResponse,
    DependencyDiagnosticsResponse,
    DependencyEgoResponse,
    DependencyGraphOverviewResponse,
    DependencyNodeMetricSchema,
    DependencyPathResponse,
    DiscoveredEndpointSchema,
    DiscoveredRolePermissionSchema,
    EndpointParameterSchema,
    EntryPointSchema,
    EntryPointsResponse,
    EvidenceSpanSchema,
    ExecutionFlowDiagnosticSchema,
    ExecutionFlowDiagnosticsResponse,
    ExecutionFlowOverviewResponse,
    FileDeclarationsResponse,
    FileImpactResponse,
    FunctionCallEdgeSchema,
    FunctionCallsResponse,
    ImpactDiagnosticSchema,
    ImpactDiagnosticsResponse,
    ImpactedEntitySchema,
    ImpactSummaryResponse,
    MigrationFileSchema,
    ModelImpactResponse,
    ModelRelationshipSchema,
    ParameterSchema,
    ProtectedEndpointSchema,
    ProtectedRoutesResponse,
    QuarantinedEdgeSchema,
    SchemaColumnSchema,
    SchemaConstraintSchema,
    SchemaIndexSchema,
    SecurityFindingSchema,
    StronglyConnectedComponentSchema,
    UnresolvedDiagnosticSchema,
    construct_github_blob_url,
)
from app.services.architecture.api_extractor import DiscoveredEndpoint
from app.services.architecture.auth_flow_extractor import (
    AuthFlowEdge,
    AuthProvider,
    AuthRequirement,
    DiscoveredRolePermission,
    ProtectedEndpoint,
    SecurityFinding,
)
from app.services.architecture.database_schema_extractor import (
    DatabaseModel,
    MigrationFile,
    ModelRelationship,
    SchemaColumn,
    SchemaConstraint,
    SchemaIndex,
)
from app.services.architecture.declaration_extractor import ExtractedDeclaration
from app.services.architecture.dependency_graph import (
    AggregatedFileEdge,
    DependencyNodeMetric,
    validate_and_canonicalize_path,
)
from app.services.architecture.execution_flow_extractor import (
    ClientRequestEvidence,
    DataFlowTrace,
    DataSink,
    DataSource,
    EntryPoint,
    ExecutionFlowDiagnostic,
    FunctionCallEdge,
)
from app.services.architecture.execution_flow_service import ClientBackendRouteMatch
from app.services.architecture.graph_service import ArchitectureGraphService
from app.services.architecture.impact_analysis_service import (
    ImpactDiagnostic,
    ImpactedEntity,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/analysis",
    tags=["Analysis"],
)

graph_service = ArchitectureGraphService()
declaration_service = graph_service.declaration_service
api_discovery_service = graph_service.api_discovery_service
database_schema_service = graph_service.database_schema_service
auth_flow_service = graph_service.auth_flow_service
execution_flow_service = graph_service.execution_flow_service
impact_service = graph_service.impact_service


@router.get("/")
async def analysis_health():
    return {"message": "Analysis API is working"}


@router.post(
    "/architecture/{repository_id}/analyze",
    response_model=AnalyzeArchitectureResponse,
    status_code=status.HTTP_200_OK,
)
def analyze_architecture_endpoint(
    repository_id: str,
    payload: AnalyzeArchitectureRequest | None = None,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Triggers deterministic architecture graph extraction and atomic promotion
    for the specified repository.
    """
    repo_path = payload.repository_path if payload else None
    commit = payload.commit_hash if payload else None

    try:
        graph = graph_service.analyze_repository(
            db=db,
            repository=repo,
            repository_path=repo_path,
            commit_hash=commit,
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Repository content directory not found.",
        )
    except Exception as exc:
        logger.exception("Failed to analyze repository: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Architecture analysis failed.",
        )

    duration_ms = 0.0
    if graph.meta_info:
        try:
            meta = json.loads(graph.meta_info)
            duration_ms = float(meta.get("duration_ms", 0.0))
        except Exception:
            pass

    return AnalyzeArchitectureResponse(
        graph_id=str(graph.id),
        repository_id=str(repo.id),
        status=graph.status,
        commit_hash=graph.commit_hash,
        schema_version=graph.schema_version,
        total_nodes=graph.total_nodes,
        total_edges=graph.total_edges,
        duration_ms=duration_ms,
        message="Architecture graph analyzed and activated successfully.",
    )


@router.get(
    "/architecture/{repository_id}",
    response_model=ArchitectureGraphResponse,
)
def get_architecture_graph_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns the active architecture graph (nodes, edges, summary) for the repository.
    """
    graph = graph_service.get_active_graph(db, repo.id)
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    nodes = [
        ArchitectureNodeSchema(
            node_id=n.node_id,
            file_path=n.file_path,
            name=n.name,
            node_type=n.node_type,
            layer=n.layer,
            start_line=n.start_line,
            end_line=n.end_line,
            file_hash=n.file_hash,
            meta_info=n.meta_info,
        )
        for n in graph.nodes
    ]

    edges = [
        ArchitectureEdgeSchema(
            edge_id=e.edge_id,
            source_node_id=e.source_node_id,
            target_node_id=e.target_node_id,
            source_file=e.source_file,
            target_raw=e.target_raw,
            resolved_target_file=e.resolved_target_file,
            symbol_name=e.symbol_name,
            dependency_type=e.dependency_type,
            resolution_status=e.resolution_status,
            is_type_only=e.is_type_only,
            meta_info=e.meta_info,
        )
        for e in graph.edges
    ]

    summary = {
        "total_nodes": graph.total_nodes,
        "total_edges": graph.total_edges,
        "layers": {},
        "resolution_counts": {},
    }
    for n in nodes:
        summary["layers"][n.layer] = summary["layers"].get(n.layer, 0) + 1
    for e in edges:
        summary["resolution_counts"][e.resolution_status] = (
            summary["resolution_counts"].get(e.resolution_status, 0) + 1
        )

    return ArchitectureGraphResponse(
        graph_id=str(graph.id),
        repository_id=str(repo.id),
        commit_hash=graph.commit_hash,
        schema_version=graph.schema_version,
        status=graph.status,
        created_at=graph.created_at,
        activated_at=graph.activated_at,
        total_nodes=graph.total_nodes,
        total_edges=graph.total_edges,
        nodes=nodes,
        edges=edges,
        summary=summary,
    )


@router.get(
    "/architecture/{repository_id}/status",
    response_model=ArchitectureStatusResponse,
)
def get_architecture_status_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns the current status of the architecture graph for the repository.
    """
    graph = graph_service.get_active_graph(db, repo.id)
    if not graph:
        return ArchitectureStatusResponse(
            repository_id=str(repo.id),
            active_graph_id=None,
            status="not_analyzed",
            commit_hash=None,
            schema_version=None,
            total_nodes=0,
            total_edges=0,
            last_analyzed=None,
        )

    return ArchitectureStatusResponse(
        repository_id=str(repo.id),
        active_graph_id=str(graph.id),
        status=graph.status,
        commit_hash=graph.commit_hash,
        schema_version=graph.schema_version,
        total_nodes=graph.total_nodes,
        total_edges=graph.total_edges,
        last_analyzed=graph.activated_at or graph.created_at,
    )


@router.get(
    "/architecture/{repository_id}/dependencies",
    response_model=ArchitectureDependenciesResponse,
)
def get_architecture_dependencies_endpoint(
    repository_id: str,
    dependency_type: str | None = Query(default=None),
    resolution_status: str | None = Query(default=None),
    is_type_only: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns filtered dependency edges for the active architecture graph.
    """
    graph = graph_service.get_active_graph(db, repo.id)
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    edge_records = graph_service.get_dependencies(
        db=db,
        graph_id=graph.id,
        dependency_type=dependency_type,
        resolution_status=resolution_status,
        is_type_only=is_type_only,
        limit=limit,
        offset=offset,
    )

    edges = [
        ArchitectureEdgeSchema(
            edge_id=e.edge_id,
            source_node_id=e.source_node_id,
            target_node_id=e.target_node_id,
            source_file=e.source_file,
            target_raw=e.target_raw,
            resolved_target_file=e.resolved_target_file,
            symbol_name=e.symbol_name,
            dependency_type=e.dependency_type,
            resolution_status=e.resolution_status,
            is_type_only=e.is_type_only,
            meta_info=e.meta_info,
        )
        for e in edge_records
    ]

    return ArchitectureDependenciesResponse(
        repository_id=str(repo.id),
        graph_id=str(graph.id),
        total=len(edges),
        edges=edges,
    )


@router.get(
    "/architecture/{repository_id}/evidence",
    response_model=ArchitectureEvidenceListResponse,
)
def get_architecture_evidence_endpoint(
    repository_id: str,
    edge_id: str | None = Query(default=None),
    source_file: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns verified evidence records supporting architectural edges,
    with safe source navigation URLs.
    """
    graph = graph_service.get_active_graph(db, repo.id)
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    evidence_records = graph_service.get_evidence(
        db=db,
        graph_id=graph.id,
        edge_id=edge_id,
        source_file=source_file,
        limit=limit,
        offset=offset,
    )

    ev_list = [
        ArchitectureEvidenceSchema(
            id=str(ev.id),
            edge_id=str(ev.edge.edge_id) if ev.edge else str(ev.edge_id),
            evidence_type=ev.evidence_type,
            source_file=ev.source_file,
            start_line=ev.start_line,
            end_line=ev.end_line,
            raw_snippet=ev.raw_snippet,
            confidence=ev.confidence,
            detail=ev.detail,
            source_navigation_url=construct_github_blob_url(
                html_url=repo.html_url,
                default_branch=repo.default_branch,
                file_path=ev.source_file,
                start_line=ev.start_line,
                end_line=ev.end_line,
            ),
        )
        for ev in evidence_records
    ]

    return ArchitectureEvidenceListResponse(
        repository_id=str(repo.id),
        graph_id=str(graph.id),
        total=len(ev_list),
        evidence=ev_list,
    )


def _map_aggregated_edge(e: AggregatedFileEdge) -> AggregatedFileEdgeSchema:
    return AggregatedFileEdgeSchema(
        source_file=e.source_file,
        target=e.target,
        target_type=e.target_type,
        statement_count=e.statement_count,
        imported_symbol_count=e.imported_symbol_count,
        distinct_symbol_count=e.distinct_symbol_count,
        symbols=list(e.symbols),
        dependency_types=list(e.dependency_types),
        is_type_only=e.is_type_only,
        resolution_status=e.resolution_status,
        weight=e.weight,
        evidence_spans=[
            EvidenceSpanSchema(
                start_line=s.start_line,
                end_line=s.end_line,
                evidence_id=s.evidence_id,
            )
            for s in e.evidence_spans
        ],
        declaration_uids=list(e.declaration_uids),
    )


def _map_node_metric(m: DependencyNodeMetric) -> DependencyNodeMetricSchema:
    return DependencyNodeMetricSchema(
        file_path=m.file_path,
        layer=m.layer,
        in_degree=m.in_degree,
        out_degree=m.out_degree,
        external_out_degree=m.external_out_degree,
        is_leaf=m.is_leaf,
        is_root=m.is_root,
    )


# ===========================================================================
# Stage 4.3 — Dependency Graph & Traversal Endpoints
# ===========================================================================


@router.get(
    "/architecture/{repository_id}/graph/overview",
    response_model=DependencyGraphOverviewResponse,
)
def get_dependency_graph_overview_endpoint(
    repository_id: str,
    layer: str | None = Query(default=None),
    include_external: bool = Query(default=False),
    limit_nodes: int = Query(default=500, ge=1, le=5000),
    limit_edges: int = Query(default=1000, ge=1, le=10000),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns high-performance file-level aggregated dependency graph with
    degree metrics, external dependencies, and truncation metadata.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    (
        nodes,
        edges,
        is_truncated,
        total_m_nodes,
        ret_nodes,
        total_m_edges,
        ret_edges,
        total_internal,
        total_external,
    ) = dep_graph.get_overview(
        layer=layer,
        include_external=include_external,
        limit_nodes=limit_nodes,
        limit_edges=limit_edges,
    )

    return DependencyGraphOverviewResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        commit_hash=dep_graph.commit_hash,
        nodes=[_map_node_metric(m) for m in nodes],
        edges=[_map_aggregated_edge(e) for e in edges],
        is_truncated=is_truncated,
        total_matched_nodes=total_m_nodes,
        returned_nodes_count=ret_nodes,
        total_matched_edges=total_m_edges,
        returned_edges_count=ret_edges,
        total_internal_edges=total_internal,
        total_external_edges=total_external,
    )


@router.get(
    "/architecture/{repository_id}/graph/ego",
    response_model=DependencyEgoResponse,
)
def get_dependency_ego_endpoint(
    repository_id: str,
    file_path: str = Query(...),
    depth: int = Query(default=1, ge=1, le=5),
    direction: str = Query(default="both", pattern="^(dependencies|dependents|both)$"),
    max_nodes: int = Query(default=300, ge=1, le=1000),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns bounded ego network centered on focus_file, exploring upstream dependents,
    downstream dependencies, or both.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    active_files = set(dep_graph.file_nodes.keys())
    try:
        canonical_file = validate_and_canonicalize_path(file_path, active_files)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except FileNotFoundError as fe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(fe),
        )

    (
        direct_deps,
        direct_dependents,
        transitive_deps,
        transitive_dependents,
        subgraph_nodes,
        subgraph_edges,
        is_truncated,
    ) = dep_graph.get_file_ego(
        focus_file=canonical_file,
        depth=depth,
        direction=direction,
        max_subgraph_nodes=max_nodes,
    )

    return DependencyEgoResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        focus_file=canonical_file,
        depth=depth,
        direction=direction,
        direct_dependencies=[_map_aggregated_edge(e) for e in direct_deps],
        direct_dependents=[_map_aggregated_edge(e) for e in direct_dependents],
        transitive_dependencies=transitive_deps,
        transitive_dependents=transitive_dependents,
        subgraph_nodes=[_map_node_metric(m) for m in subgraph_nodes],
        subgraph_edges=[_map_aggregated_edge(e) for e in subgraph_edges],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/graph/path",
    response_model=DependencyPathResponse,
)
def get_dependency_path_endpoint(
    repository_id: str,
    source_file: str = Query(...),
    target_file: str = Query(...),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Calculates the shortest directed dependency path between source_file and target_file.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    active_files = set(dep_graph.file_nodes.keys())

    # Validate source_file
    try:
        canonical_source = validate_and_canonicalize_path(source_file, active_files)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid source_file: {ve}",
        )
    except FileNotFoundError as fe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source file not found: {fe}",
        )

    # Validate target_file
    try:
        canonical_target = validate_and_canonicalize_path(target_file, active_files)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid target_file: {ve}",
        )
    except FileNotFoundError as fe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Target file not found: {fe}",
        )

    found, distance, path, edges = dep_graph.find_path(canonical_source, canonical_target)

    return DependencyPathResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        source_file=canonical_source,
        target_file=canonical_target,
        found=found,
        distance=distance,
        path=path,
        edges=[_map_aggregated_edge(e) for e in edges],
    )


@router.get(
    "/architecture/{repository_id}/graph/cycles",
    response_model=DependencyCyclesResponse,
)
def get_dependency_cycles_endpoint(
    repository_id: str,
    include_sample_cycles: bool = Query(default=True),
    max_cycles: int = Query(default=50, ge=1, le=200),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns Strongly Connected Components (non-trivial cycles), self-loops, and
    bounded sample cycles computed using iterative Tarjan's algorithm.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    sccs, self_loops, sample_cycles, cycles_truncated = dep_graph.get_sccs_and_cycles(
        include_sample_cycles=include_sample_cycles,
        max_cycles=max_cycles,
    )

    return DependencyCyclesResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        strongly_connected_components=[
            StronglyConnectedComponentSchema(
                component_id=s.component_id,
                size=s.size,
                member_files=list(s.member_files),
                internal_edge_count=s.internal_edge_count,
            )
            for s in sccs
        ],
        self_loops=self_loops,
        sample_cycles=sample_cycles,
        cycles_truncated=cycles_truncated,
    )


@router.get(
    "/architecture/{repository_id}/graph/diagnostics",
    response_model=DependencyDiagnosticsResponse,
)
def get_dependency_diagnostics_endpoint(
    repository_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns paginated quarantined edge items and unresolved import diagnostics.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    quarantined, unresolved, total_q, total_u = dep_graph.get_diagnostics(
        limit=limit,
        offset=offset,
    )

    return DependencyDiagnosticsResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        total_quarantined=total_q,
        total_unresolved=total_u,
        quarantined_edges=[
            QuarantinedEdgeSchema(
                edge_id=q.edge_id,
                source_file=q.source_file,
                line_span=q.line_span,
                reason=q.reason,
                detail=q.detail,
            )
            for q in quarantined
        ],
        unresolved_imports=[
            UnresolvedDiagnosticSchema(
                source_file=u.source_file,
                target_raw=u.target_raw,
                import_statement=u.import_statement,
                start_line=u.start_line,
                end_line=u.end_line,
                resolution_status=u.resolution_status,
                notes=u.notes,
            )
            for u in unresolved
        ],
    )


# ===========================================================================
# Stage 4.4 — Function & Class Mapping Endpoints
# ===========================================================================


def _map_declaration(d: ExtractedDeclaration) -> DeclarationSchema:
    return DeclarationSchema(
        declaration_id=d.declaration_id,
        name=d.name,
        qualified_name=d.qualified_name,
        declaration_type=d.declaration_type,
        file_path=d.file_path,
        start_line=d.start_line,
        end_line=d.end_line,
        parent_name=d.parent_name,
        visibility=d.visibility,
        parameters=[
            ParameterSchema(
                name=p.name,
                type_annotation=p.type_annotation,
                has_default=p.has_default,
            )
            for p in d.parameters
        ],
        return_type=d.return_type,
        decorators=list(d.decorators),
        docstring=d.docstring,
    )


def _build_declaration_tree(
    declarations: tuple[ExtractedDeclaration, ...],
) -> list[DeclarationTreeItemSchema]:
    by_parent: dict[str, list[ExtractedDeclaration]] = collections.defaultdict(list)
    for d in declarations:
        if d.parent_name is not None:
            by_parent[d.parent_name].append(d)

    def _to_tree_item(decl: ExtractedDeclaration) -> DeclarationTreeItemSchema:
        children_decls = by_parent.get(decl.name, []) + by_parent.get(decl.qualified_name, [])
        seen_ids = set()
        unique_children: list[ExtractedDeclaration] = []
        for c in children_decls:
            if c.declaration_id not in seen_ids and c.declaration_id != decl.declaration_id:
                seen_ids.add(c.declaration_id)
                unique_children.append(c)

        unique_children.sort(key=lambda c: (c.start_line, c.end_line, c.qualified_name))

        return DeclarationTreeItemSchema(
            declaration_id=decl.declaration_id,
            name=decl.name,
            qualified_name=decl.qualified_name,
            declaration_type=decl.declaration_type,
            file_path=decl.file_path,
            start_line=decl.start_line,
            end_line=decl.end_line,
            parent_name=decl.parent_name,
            visibility=decl.visibility,
            parameters=[
                ParameterSchema(
                    name=p.name,
                    type_annotation=p.type_annotation,
                    has_default=p.has_default,
                )
                for p in decl.parameters
            ],
            return_type=decl.return_type,
            decorators=list(decl.decorators),
            docstring=decl.docstring,
            children=[_to_tree_item(c) for c in unique_children],
        )

    all_names = {d.name for d in declarations} | {d.qualified_name for d in declarations}
    top_level = [d for d in declarations if d.parent_name is None or d.parent_name not in all_names]
    top_level.sort(key=lambda d: (d.start_line, d.end_line, d.qualified_name))
    return [_to_tree_item(d) for d in top_level]


@router.get(
    "/architecture/{repository_id}/declarations",
    response_model=DeclarationListResponse,
)
def list_declarations_endpoint(
    repository_id: str,
    file_path: str | None = Query(default=None),
    declaration_type: str | None = Query(default=None),
    visibility: str | None = Query(default=None),
    query: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns a paginated list of declarations (functions, classes, methods)
    extracted for the active graph of the repository, filterable by file,
    declaration type, visibility, and name query.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    if not decl_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    canonical_file_path = None
    if file_path:
        dep_graph = graph_service.get_dependency_graph(db, repo.id)
        active_files = (
            set(dep_graph.file_nodes.keys())
            if dep_graph
            else set(decl_index.declarations_by_file.keys())
        )
        try:
            canonical_file_path = validate_and_canonicalize_path(file_path, active_files)
        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file_path: {ve}",
            )
        except FileNotFoundError as fe:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File not found: {fe}",
            )

    items, total, is_truncated = decl_index.list_declarations(
        file_path=canonical_file_path,
        declaration_type=declaration_type,
        visibility=visibility,
        query=query,
        limit=limit,
        offset=offset,
    )

    return DeclarationListResponse(
        repository_id=str(repo.id),
        graph_id=str(decl_index.graph_id),
        total=total,
        declarations=[_map_declaration(d) for d in items],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/declarations/file",
    response_model=FileDeclarationsResponse,
)
def get_file_declarations_endpoint(
    repository_id: str,
    file_path: str = Query(...),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns declaration breakdown and hierarchical declaration tree
    for a specific source file within the active architecture graph.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    if not decl_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    active_files = (
        set(dep_graph.file_nodes.keys())
        if dep_graph
        else set(decl_index.declarations_by_file.keys())
    )
    try:
        canonical_path = validate_and_canonicalize_path(file_path, active_files)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file_path: {ve}",
        )
    except FileNotFoundError as fe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {fe}",
        )

    summary = decl_index.get_file_summary(canonical_path)
    tree_items = _build_declaration_tree(summary.declarations)

    return FileDeclarationsResponse(
        repository_id=str(repo.id),
        graph_id=str(decl_index.graph_id),
        file_path=canonical_path,
        total_declarations=summary.total_declarations,
        classes_count=summary.classes_count,
        functions_count=summary.functions_count,
        methods_count=summary.methods_count,
        types_count=summary.types_count,
        declarations=tree_items,
    )


@router.get(
    "/architecture/{repository_id}/declarations/connections",
    response_model=DeclarationConnectionsResponse,
)
def list_declaration_connections_endpoint(
    repository_id: str,
    file_path: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns paginated connections between Stage 4.3 dependency graph edges
    and resolved declaration-level targets.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    if not decl_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    canonical_file_path = None
    if file_path:
        dep_graph = graph_service.get_dependency_graph(db, repo.id)
        active_files = (
            set(dep_graph.file_nodes.keys())
            if dep_graph
            else set(decl_index.declarations_by_file.keys())
        )
        try:
            canonical_file_path = validate_and_canonicalize_path(file_path, active_files)
        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file_path: {ve}",
            )
        except FileNotFoundError as fe:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File not found: {fe}",
            )

    connections, total, is_truncated = decl_index.list_connections(
        file_path=canonical_file_path,
        limit=limit,
        offset=offset,
    )

    return DeclarationConnectionsResponse(
        repository_id=str(repo.id),
        graph_id=str(decl_index.graph_id),
        total=total,
        connections=[
            DeclarationConnectionSchema(
                source_file=c.source_file,
                target_file=c.target_file,
                symbol_name=c.symbol_name,
                target_declaration_id=c.target_declaration_id,
                target_declaration_type=c.target_declaration_type,
                edge_id=c.edge_id,
                line_span=c.line_span,
                dependency_type=c.dependency_type,
            )
            for c in connections
        ],
        is_truncated=is_truncated,
    )


# ===========================================================================
# Stage 4.5 — API Discovery & Documentation Endpoints
# ===========================================================================


def _map_endpoint(e: DiscoveredEndpoint) -> DiscoveredEndpointSchema:
    return DiscoveredEndpointSchema(
        endpoint_id=e.endpoint_id,
        http_method=e.http_method,
        route_path=e.route_path,
        handler_name=e.handler_name,
        handler_declaration_id=e.handler_declaration_id,
        file_path=e.file_path,
        start_line=e.start_line,
        end_line=e.end_line,
        framework=e.framework,
        parameters=[
            EndpointParameterSchema(
                name=p.name,
                param_type=p.param_type,
                type_annotation=p.type_annotation,
                has_default=p.has_default,
                default_value=p.default_value,
            )
            for p in e.parameters
        ],
        request_body_schema=e.request_body_schema,
        response_schema=e.response_schema,
        auth_indicators=list(e.auth_indicators),
        middlewares=list(e.middlewares),
        docstring=e.docstring,
        is_dynamic=e.is_dynamic,
        is_duplicate=e.is_duplicate,
        warning=e.warning,
        original_route_path=e.original_route_path,
        router_expression=e.router_expression,
        effective_route_path=e.effective_route_path,
        effective_route_status=e.effective_route_status,
        route_prefix_provenance=list(e.route_prefix_provenance),
    )


@router.get(
    "/architecture/{repository_id}/apis",
    response_model=ApiEndpointsResponse,
)
def list_apis_endpoint(
    repository_id: str,
    framework: str | None = Query(default=None),
    http_method: str | None = Query(default=None),
    query: str | None = Query(default=None),
    file_path: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns a paginated list of discovered API endpoints (FastAPI, Flask,
    Django REST Framework, Express.js, Next.js) filterable by framework,
    HTTP method, route path / handler query, and file path.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    api_index = api_discovery_service.get_api_index(db, repo, declarations=decls)
    if not api_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    canonical_file_path = None
    if file_path:
        dep_graph = graph_service.get_dependency_graph(db, repo.id)
        active_files = (
            set(dep_graph.file_nodes.keys())
            if dep_graph
            else {e.file_path for e in api_index.endpoints}
        )
        try:
            canonical_file_path = validate_and_canonicalize_path(file_path, active_files)
        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file_path: {ve}",
            )
        except FileNotFoundError as fe:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File not found: {fe}",
            )

    endpoints, total, is_truncated = api_index.list_endpoints(
        framework=framework,
        http_method=http_method,
        query=query,
        file_path=canonical_file_path,
        limit=limit,
        offset=offset,
    )

    return ApiEndpointsResponse(
        repository_id=str(repo.id),
        graph_id=str(api_index.graph_id),
        total=total,
        endpoints=[_map_endpoint(e) for e in endpoints],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/apis/summary",
    response_model=ApiSummaryResponse,
)
def get_api_summary_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns discovery summary metrics for API endpoints across the repository,
    including framework breakdowns, HTTP method counts, and duplicate route metrics.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    api_index = api_discovery_service.get_api_index(db, repo, declarations=decls)
    if not api_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    summary = api_index.get_summary()

    return ApiSummaryResponse(
        repository_id=str(summary["repository_id"]),
        graph_id=str(summary["graph_id"]),
        total_endpoints=int(summary["total_endpoints"]),
        frameworks=dict(summary["frameworks"]),
        http_methods=dict(summary["http_methods"]),
        total_duplicates=int(summary["total_duplicates"]),
        total_dynamic=int(summary["total_dynamic"]),
        total_warnings=int(summary["total_warnings"]),
        files_count=int(summary["files_count"]),
    )


@router.get(
    "/architecture/{repository_id}/apis/{endpoint_id:path}",
    response_model=DiscoveredEndpointSchema,
)
def get_api_endpoint_detail(
    repository_id: str,
    endpoint_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns full details for a specific discovered API endpoint by endpoint ID.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    api_index = api_discovery_service.get_api_index(db, repo, declarations=decls)
    if not api_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    endpoint = api_index.get_endpoint(endpoint_id)
    if not endpoint:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"API endpoint not found: {endpoint_id}",
        )

    return _map_endpoint(endpoint)


# ===========================================================================
# Stage 4.6 — Database Schema Analysis Endpoints
# ===========================================================================


def _map_column(c: SchemaColumn) -> SchemaColumnSchema:
    return SchemaColumnSchema(
        name=c.name,
        data_type=c.data_type,
        is_primary_key=c.is_primary_key,
        is_nullable=c.is_nullable,
        is_unique=c.is_unique,
        default_value=c.default_value,
        foreign_key_target=c.foreign_key_target,
        check_constraint=c.check_constraint,
        is_inferred=c.is_inferred,
    )


def _map_index(idx: SchemaIndex) -> SchemaIndexSchema:
    return SchemaIndexSchema(
        name=idx.name,
        column_names=list(idx.column_names),
        is_unique=idx.is_unique,
        index_type=idx.index_type,
    )


def _map_constraint(ct: SchemaConstraint) -> SchemaConstraintSchema:
    return SchemaConstraintSchema(
        name=ct.name,
        constraint_type=ct.constraint_type,
        columns=list(ct.columns),
        details=ct.details,
    )


def _map_relationship(rel: ModelRelationship) -> ModelRelationshipSchema:
    return ModelRelationshipSchema(
        relationship_name=rel.relationship_name,
        source_model=rel.source_model,
        target_model=rel.target_model,
        relationship_type=rel.relationship_type,
        foreign_key=rel.foreign_key,
        backref=rel.backref,
        is_inferred=rel.is_inferred,
    )


def _map_model(m: DatabaseModel) -> DatabaseModelSchema:
    return DatabaseModelSchema(
        model_id=m.model_id,
        model_name=m.model_name,
        table_name=m.table_name,
        orm_framework=m.orm_framework,
        file_path=m.file_path,
        start_line=m.start_line,
        end_line=m.end_line,
        columns=[_map_column(c) for c in m.columns],
        indexes=[_map_index(idx) for idx in m.indexes],
        constraints=[_map_constraint(ct) for ct in m.constraints],
        relationships=[_map_relationship(rel) for rel in m.relationships],
        declaration_id=m.declaration_id,
        docstring=m.docstring,
        is_duplicate=m.is_duplicate,
        warning=m.warning,
    )


def _map_migration(mf: MigrationFile) -> MigrationFileSchema:
    return MigrationFileSchema(
        migration_id=mf.migration_id,
        file_path=mf.file_path,
        orm_framework=mf.orm_framework,
        version_or_name=mf.version_or_name,
        order_index=mf.order_index,
        depends_on=list(mf.depends_on),
        description=mf.description,
    )


@router.get(
    "/architecture/{repository_id}/database/overview",
    response_model=DatabaseOverviewResponse,
)
def get_database_overview_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns database schema overview summary metrics across models, tables,
    columns, relationships, indexes, constraints, and migrations.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    db_index = database_schema_service.get_database_index(db, repo, declarations=decls)
    if not db_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    summary = db_index.get_overview()
    return DatabaseOverviewResponse(
        repository_id=str(summary["repository_id"]),
        graph_id=str(summary["graph_id"]),
        total_models=int(summary["total_models"]),
        total_tables=int(summary["total_tables"]),
        total_columns=int(summary["total_columns"]),
        total_relationships=int(summary["total_relationships"]),
        total_indexes=int(summary["total_indexes"]),
        total_constraints=int(summary["total_constraints"]),
        total_migrations=int(summary["total_migrations"]),
        orm_frameworks=dict(summary["orm_frameworks"]),
        total_duplicates=int(summary["total_duplicates"]),
        total_warnings=int(summary["total_warnings"]),
    )


@router.get(
    "/architecture/{repository_id}/database/models",
    response_model=DatabaseModelsResponse,
)
def get_database_models_endpoint(
    repository_id: str,
    orm_framework: str | None = Query(default=None),
    query: str | None = Query(default=None),
    file_path: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates discovered database models and table schemas with
    filtering by ORM framework, query keyword, or source file path.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    db_index = database_schema_service.get_database_index(db, repo, declarations=decls)
    if not db_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    canonical_file_path = None
    if file_path:
        dep_graph = graph_service.get_dependency_graph(db, repo.id)
        active_files = (
            set(dep_graph.file_nodes.keys())
            if dep_graph
            else {m.file_path for m in db_index.models}
        )
        try:
            canonical_file_path = validate_and_canonicalize_path(file_path, active_files)
        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file_path: {ve}",
            )
        except FileNotFoundError as fe:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File not found: {fe}",
            )

    models, total, is_truncated = db_index.list_models(
        orm_framework=orm_framework,
        query=query,
        file_path=canonical_file_path,
        limit=limit,
        offset=offset,
    )

    return DatabaseModelsResponse(
        repository_id=str(repo.id),
        graph_id=str(db_index.graph_id),
        total=total,
        models=[_map_model(m) for m in models],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/database/models/{model_name:path}",
    response_model=DatabaseModelSchema,
)
def get_database_model_detail(
    repository_id: str,
    model_name: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns complete details of a specific database model or table schema.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    db_index = database_schema_service.get_database_index(db, repo, declarations=decls)
    if not db_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    model = db_index.get_model(model_name)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Database model not found: {model_name}",
        )

    return _map_model(model)


@router.get(
    "/architecture/{repository_id}/database/relationships",
    response_model=DatabaseRelationshipsResponse,
)
def get_database_relationships_endpoint(
    repository_id: str,
    source_model: str | None = Query(default=None),
    target_model: str | None = Query(default=None),
    relationship_type: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates model relationships across the repository database schema.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    db_index = database_schema_service.get_database_index(db, repo, declarations=decls)
    if not db_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    rels, total, is_truncated = db_index.list_relationships(
        source_model=source_model,
        target_model=target_model,
        relationship_type=relationship_type,
        limit=limit,
        offset=offset,
    )

    return DatabaseRelationshipsResponse(
        repository_id=str(repo.id),
        graph_id=str(db_index.graph_id),
        total=total,
        relationships=[_map_relationship(r) for r in rels],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/database/migrations",
    response_model=DatabaseMigrationsResponse,
)
def get_database_migrations_endpoint(
    repository_id: str,
    orm_framework: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates discovered database migration files across supported frameworks.
    """
    decl_index = declaration_service.get_declaration_index(db, repo)
    decls = list(decl_index.declarations_by_id.values()) if decl_index else []

    db_index = database_schema_service.get_database_index(db, repo, declarations=decls)
    if not db_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    migrations, total, is_truncated = db_index.list_migrations(
        orm_framework=orm_framework,
        limit=limit,
        offset=offset,
    )

    return DatabaseMigrationsResponse(
        repository_id=str(repo.id),
        graph_id=str(db_index.graph_id),
        total=total,
        migrations=[_map_migration(mf) for mf in migrations],
        is_truncated=is_truncated,
    )


# ===========================================================================
# Stage 4.7 — Authentication & Authorization Flow Analysis Endpoints
# ===========================================================================


def _map_auth_provider(p: AuthProvider) -> AuthProviderSchema:
    return AuthProviderSchema(
        provider_id=p.provider_id,
        name=p.name,
        provider_type=p.provider_type,
        file_path=p.file_path,
        line_number=p.line_number,
        mechanisms=list(p.mechanisms),
        auth_routes=list(p.auth_routes),
        details=dict(p.details),
    )


def _map_auth_requirement(r: AuthRequirement) -> AuthRequirementSchema:
    return AuthRequirementSchema(
        requirement_id=r.requirement_id,
        name=r.name,
        requirement_type=r.requirement_type,
        mechanism=r.mechanism,
        roles=list(r.roles),
        permissions=list(r.permissions),
        is_authenticated=r.is_authenticated,
        is_public=r.is_public,
        file_path=r.file_path,
        line_number=r.line_number,
        confidence=r.confidence,
    )


def _map_protected_endpoint(e: ProtectedEndpoint) -> ProtectedEndpointSchema:
    return ProtectedEndpointSchema(
        endpoint_id=e.endpoint_id,
        http_method=e.http_method,
        route_path=e.route_path,
        handler_name=e.handler_name,
        handler_declaration_id=e.handler_declaration_id,
        file_path=e.file_path,
        start_line=e.start_line,
        end_line=e.end_line,
        framework=e.framework,
        protection_status=e.protection_status,
        requirements=[_map_auth_requirement(req) for req in e.requirements],
        mechanisms=list(e.mechanisms),
        roles_required=list(e.roles_required),
        permissions_required=list(e.permissions_required),
        guard_chain=list(e.guard_chain),
        confidence=e.confidence,
        evidence=e.evidence,
    )


def _map_auth_flow(f: AuthFlowEdge) -> AuthFlowEdgeSchema:
    return AuthFlowEdgeSchema(
        flow_id=f.flow_id,
        source_node=f.source_node,
        target_node=f.target_node,
        flow_type=f.flow_type,
        mechanism=f.mechanism,
        file_path=f.file_path,
        line_number=f.line_number,
        confidence=f.confidence,
        evidence=f.evidence,
    )


def _map_security_finding(fn: SecurityFinding) -> SecurityFindingSchema:
    return SecurityFindingSchema(
        finding_id=fn.finding_id,
        category=fn.category,
        severity=fn.severity,
        message=fn.message,
        file_path=fn.file_path,
        line_number=fn.line_number,
        evidence=fn.evidence,
    )


def _map_role_permission(rp: DiscoveredRolePermission) -> DiscoveredRolePermissionSchema:
    return DiscoveredRolePermissionSchema(
        name=rp.name,
        kind=rp.kind,
        framework=rp.framework,
        file_path=rp.file_path,
        line_number=rp.line_number,
        associated_endpoints=list(rp.associated_endpoints),
    )


@router.get(
    "/architecture/{repository_id}/auth/overview",
    response_model=AuthOverviewResponse,
)
def get_auth_overview_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns high-level authentication & authorization posture overview,
    including provider counts, route protection stats, mechanisms, and findings.
    """
    auth_index = auth_flow_service.get_auth_index(db, repo)
    if not auth_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    summary = auth_index.get_overview()
    return AuthOverviewResponse(
        repository_id=str(summary["repository_id"]),
        graph_id=str(summary["graph_id"]),
        total_providers=int(summary["total_providers"]),
        total_routes=int(summary["total_routes"]),
        protected_routes=int(summary["protected_routes"]),
        public_routes=int(summary["public_routes"]),
        unprotected_routes=int(summary["unprotected_routes"]),
        ambiguous_routes=int(summary["ambiguous_routes"]),
        total_roles=int(summary["total_roles"]),
        total_permissions=int(summary["total_permissions"]),
        total_flows=int(summary["total_flows"]),
        total_findings=int(summary["total_findings"]),
        findings_by_severity=dict(summary["findings_by_severity"]),
        mechanisms=dict(summary["mechanisms"]),
        frameworks=dict(summary["frameworks"]),
    )


@router.get(
    "/architecture/{repository_id}/auth/providers",
    response_model=AuthProvidersResponse,
)
def get_auth_providers_endpoint(
    repository_id: str,
    provider_type: str | None = Query(default=None),
    mechanism: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates discovered authentication providers, strategies, and configs.
    """
    auth_index = auth_flow_service.get_auth_index(db, repo)
    if not auth_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    providers, total, is_truncated = auth_index.list_providers(
        provider_type=provider_type,
        mechanism=mechanism,
        limit=limit,
        offset=offset,
    )

    return AuthProvidersResponse(
        repository_id=str(repo.id),
        graph_id=str(auth_index.graph_id),
        total=total,
        providers=[_map_auth_provider(p) for p in providers],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/auth/routes",
    response_model=ProtectedRoutesResponse,
)
def get_auth_routes_endpoint(
    repository_id: str,
    protection_status: str | None = Query(default=None),
    framework: str | None = Query(default=None),
    mechanism: str | None = Query(default=None),
    role: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates routes classified by protection posture:
    protected, public, unprotected, or ambiguous.
    """
    auth_index = auth_flow_service.get_auth_index(db, repo)
    if not auth_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    routes, total, is_truncated = auth_index.list_protected_routes(
        protection_status=protection_status,
        framework=framework,
        mechanism=mechanism,
        role=role,
        search=search,
        limit=limit,
        offset=offset,
    )

    return ProtectedRoutesResponse(
        repository_id=str(repo.id),
        graph_id=str(auth_index.graph_id),
        total=total,
        routes=[_map_protected_endpoint(r) for r in routes],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/auth/routes/{endpoint_id:path}",
    response_model=ProtectedEndpointSchema,
)
def get_auth_route_detail_endpoint(
    repository_id: str,
    endpoint_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns detailed authentication and authorization posture for a specific endpoint.
    """
    auth_index = auth_flow_service.get_auth_index(db, repo)
    if not auth_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    route = auth_index.get_route_detail(endpoint_id)
    if not route:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Route not found: {endpoint_id}",
        )

    return _map_protected_endpoint(route)


@router.get(
    "/architecture/{repository_id}/auth/permissions",
    response_model=AuthPermissionsResponse,
)
def get_auth_permissions_endpoint(
    repository_id: str,
    kind: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates discovered roles, permissions, and scopes across the repository.
    """
    auth_index = auth_flow_service.get_auth_index(db, repo)
    if not auth_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    roles_perms, total, is_truncated = auth_index.list_permissions(
        kind=kind,
        limit=limit,
        offset=offset,
    )

    return AuthPermissionsResponse(
        repository_id=str(repo.id),
        graph_id=str(auth_index.graph_id),
        total=total,
        roles_and_permissions=[_map_role_permission(rp) for rp in roles_perms],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/auth/flows",
    response_model=AuthFlowsResponse,
)
def get_auth_flows_endpoint(
    repository_id: str,
    flow_type: str | None = Query(default=None),
    mechanism: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates traced authentication flows connecting frontend, middleware, and backend.
    """
    auth_index = auth_flow_service.get_auth_index(db, repo)
    if not auth_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    flows, total, is_truncated = auth_index.list_flows(
        flow_type=flow_type,
        mechanism=mechanism,
        limit=limit,
        offset=offset,
    )

    return AuthFlowsResponse(
        repository_id=str(repo.id),
        graph_id=str(auth_index.graph_id),
        total=total,
        flows=[_map_auth_flow(f) for f in flows],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/auth/diagnostics",
    response_model=AuthDiagnosticsResponse,
)
def get_auth_diagnostics_endpoint(
    repository_id: str,
    category: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates security diagnostics, warnings, unprotected sensitive routes,
    and hardcoded secret indicators.
    """
    auth_index = auth_flow_service.get_auth_index(db, repo)
    if not auth_index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    findings, total, is_truncated = auth_index.list_findings(
        category=category,
        severity=severity,
        limit=limit,
        offset=offset,
    )

    return AuthDiagnosticsResponse(
        repository_id=str(repo.id),
        graph_id=str(auth_index.graph_id),
        total=total,
        findings=[_map_security_finding(fn) for fn in findings],
        is_truncated=is_truncated,
    )


# ============================================================================
# Stage 4.8: Data Flow & Execution Flow Analysis Endpoints
# ============================================================================


def _map_entry_point(ep: EntryPoint) -> EntryPointSchema:
    return EntryPointSchema(
        entry_point_id=ep.entry_point_id,
        name=ep.name,
        entry_type=ep.entry_type,
        file_path=ep.file_path,
        line_number=ep.line_number,
        handler_declaration_id=ep.handler_declaration_id,
        details=dict(ep.details),
        evidence=ep.evidence,
    )


def _map_call_edge(c: FunctionCallEdge) -> FunctionCallEdgeSchema:
    return FunctionCallEdgeSchema(
        call_id=c.call_id,
        caller_file=c.caller_file,
        caller_name=c.caller_name,
        callee_name=c.callee_name,
        callee_file=c.callee_file,
        line_number=c.line_number,
        is_external=c.is_external,
        is_dynamic=c.is_dynamic,
        confidence=c.confidence,
        evidence=c.evidence,
    )


def _map_data_source(s: DataSource) -> DataSourceSchema:
    return DataSourceSchema(
        source_id=s.source_id,
        source_type=s.source_type,
        name=s.name,
        file_path=s.file_path,
        line_number=s.line_number,
        details=dict(s.details),
        confidence=s.confidence,
        evidence=s.evidence,
    )


def _map_data_sink(sk: DataSink) -> DataSinkSchema:
    return DataSinkSchema(
        sink_id=sk.sink_id,
        sink_type=sk.sink_type,
        name=sk.name,
        file_path=sk.file_path,
        line_number=sk.line_number,
        details=dict(sk.details),
        confidence=sk.confidence,
        evidence=sk.evidence,
    )


def _map_data_flow(f: DataFlowTrace) -> DataFlowTraceSchema:
    return DataFlowTraceSchema(
        flow_id=f.flow_id,
        source=_map_data_source(f.source),
        sink=_map_data_sink(f.sink),
        is_sensitive=f.is_sensitive,
        sensitivity_category=f.sensitivity_category,
        transformations=list(f.transformations),
        call_path=list(f.call_path),
        risk_level=f.risk_level,
        confidence=f.confidence,
        evidence=f.evidence,
    )


def _map_execution_diagnostic(d: ExecutionFlowDiagnostic) -> ExecutionFlowDiagnosticSchema:
    return ExecutionFlowDiagnosticSchema(
        diagnostic_id=d.diagnostic_id,
        category=d.category,
        severity=d.severity,
        message=d.message,
        file_path=d.file_path,
        line_number=d.line_number,
        evidence=d.evidence,
    )


def _map_client_request(
    request: ClientRequestEvidence,
) -> ClientRequestEvidenceSchema:
    return ClientRequestEvidenceSchema(
        request_id=request.request_id,
        repository_id=request.repository_id,
        source_file=request.source_file,
        line_number=request.line_number,
        enclosing_function=request.enclosing_function,
        client=request.client,
        http_method=request.http_method,
        method_resolution_status=request.method_resolution_status,
        raw_url_expression=request.raw_url_expression,
        resolved_url=request.resolved_url,
        resolution_status=request.resolution_status,
        evidence=request.evidence,
        path_template=request.path_template,
        path_template_resolution_status=request.path_template_resolution_status,
        dynamic_path_segments=list(request.dynamic_path_segments),
        origin=request.origin,
    )


def _map_client_backend_match(
    match: ClientBackendRouteMatch,
) -> ClientBackendRouteMatchSchema:
    return ClientBackendRouteMatchSchema(
        match_id=match.match_id,
        repository_id=match.repository_id,
        graph_id=match.graph_id,
        client_request_id=match.client_request_id,
        client_source_file=match.client_source_file,
        client_line_number=match.client_line_number,
        client_function=match.client_function,
        http_method=match.http_method,
        original_client_url=match.original_client_url,
        client_url=match.client_url,
        normalized_client_path=match.normalized_client_path,
        backend_endpoint_id=match.backend_endpoint_id,
        backend_method=match.backend_method,
        backend_route_path=match.backend_route_path,
        backend_handler=match.backend_handler,
        backend_source_file=match.backend_source_file,
        backend_start_line=match.backend_start_line,
        backend_end_line=match.backend_end_line,
        match_status=match.match_status,
        match_reason=match.match_reason,
        client_path_template=match.client_path_template,
        client_origin=match.client_origin,
        origin_mapping_source_file=match.origin_mapping_source_file,
        origin_mapping_line_number=match.origin_mapping_line_number,
    )


@router.get(
    "/architecture/{repository_id}/execution/overview",
    response_model=ExecutionFlowOverviewResponse,
)
def get_execution_overview_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns high-level execution flow and data flow analysis metrics across the repository.
    """
    index = execution_flow_service.get_execution_index(db, repo)
    if not index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    summary = index.get_overview()
    return ExecutionFlowOverviewResponse(
        repository_id=str(summary["repository_id"]),
        graph_id=str(summary["graph_id"]),
        total_entry_points=int(summary["total_entry_points"]),
        total_call_edges=int(summary["total_call_edges"]),
        total_sources=int(summary["total_sources"]),
        total_sinks=int(summary["total_sinks"]),
        total_flows=int(summary["total_flows"]),
        sensitive_flows_count=int(summary["sensitive_flows_count"]),
        total_diagnostics=int(summary["total_diagnostics"]),
        entry_points_by_type=dict(summary["entry_points_by_type"]),
        sources_by_type=dict(summary["sources_by_type"]),
        sinks_by_type=dict(summary["sinks_by_type"]),
        diagnostics_by_severity=dict(summary["diagnostics_by_severity"]),
    )


@router.get(
    "/architecture/{repository_id}/execution/entry-points",
    response_model=EntryPointsResponse,
)
def get_execution_entry_points_endpoint(
    repository_id: str,
    entry_type: str | None = Query(default=None),
    file_path: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates application entry points (API routes, CLI commands,
    background jobs, events).
    """
    index = execution_flow_service.get_execution_index(db, repo)
    if not index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    canonical_file_path = None
    if file_path:
        dep_graph = graph_service.get_dependency_graph(db, repo.id)
        active_files = (
            set(dep_graph.file_nodes.keys())
            if dep_graph
            else {ep.file_path for ep in index.entry_points}
        )
        try:
            canonical_file_path = validate_and_canonicalize_path(file_path, active_files)
        except ValueError as ve:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file_path: {ve}",
            )
        except FileNotFoundError as fe:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File not found: {fe}",
            )

    eps, total, is_truncated = index.list_entry_points(
        entry_type=entry_type,
        file_path=canonical_file_path,
        limit=limit,
        offset=offset,
    )

    return EntryPointsResponse(
        repository_id=str(repo.id),
        graph_id=str(index.graph_id),
        total=total,
        entry_points=[_map_entry_point(ep) for ep in eps],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/execution/calls",
    response_model=FunctionCallsResponse,
)
def get_function_calls_endpoint(
    repository_id: str,
    caller_file: str | None = Query(default=None),
    callee_name: str | None = Query(default=None),
    is_external: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates static function call relationships across modules.
    """
    index = execution_flow_service.get_execution_index(db, repo)
    if not index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    calls, total, is_truncated = index.list_call_edges(
        caller_file=caller_file,
        callee_name=callee_name,
        is_external=is_external,
        limit=limit,
        offset=offset,
    )

    return FunctionCallsResponse(
        repository_id=str(repo.id),
        graph_id=str(index.graph_id),
        total=total,
        call_edges=[_map_call_edge(c) for c in calls],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/execution/client-requests",
    response_model=ClientRequestsResponse,
)
def get_client_requests_endpoint(
    repository_id: str,
    source_file: str | None = Query(default=None),
    client: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """List statically extracted outbound fetch/Axios request call sites."""
    index = execution_flow_service.get_execution_index(db, repo)
    if not index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    requests, total, is_truncated = index.list_client_requests(
        source_file=source_file,
        client=client,
        limit=limit,
        offset=offset,
    )
    return ClientRequestsResponse(
        repository_id=str(repo.id),
        graph_id=str(index.graph_id),
        total=total,
        client_requests=[_map_client_request(request) for request in requests],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/execution/client-route-matches",
    response_model=ClientBackendRouteMatchesResponse,
)
def get_client_route_matches_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """List only unambiguous, same-graph frontend request to API route matches."""
    index, matches = execution_flow_service.get_client_route_matches(db, repo)
    if index is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )
    return ClientBackendRouteMatchesResponse(
        repository_id=str(repo.id),
        graph_id=str(index.graph_id),
        total=len(matches),
        matches=[_map_client_backend_match(match) for match in matches],
    )


@router.get(
    "/architecture/{repository_id}/execution/flows",
    response_model=DataFlowsResponse,
)
def get_data_flows_endpoint(
    repository_id: str,
    source_type: str | None = Query(default=None),
    sink_type: str | None = Query(default=None),
    is_sensitive: bool | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates traced source-to-sink data movements and transformations.
    """
    index = execution_flow_service.get_execution_index(db, repo)
    if not index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    flows, total, is_truncated = index.list_data_flows(
        source_type=source_type,
        sink_type=sink_type,
        is_sensitive=is_sensitive,
        limit=limit,
        offset=offset,
    )

    return DataFlowsResponse(
        repository_id=str(repo.id),
        graph_id=str(index.graph_id),
        total=total,
        flows=[_map_data_flow(f) for f in flows],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/execution/flows/{flow_id:path}",
    response_model=DataFlowDetailResponse,
)
def get_data_flow_detail_endpoint(
    repository_id: str,
    flow_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Retrieves granular details of a specific source-to-sink data flow trace.
    """
    index = execution_flow_service.get_execution_index(db, repo)
    if not index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    flow = index.get_flow_detail(flow_id)
    if not flow:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Data flow '{flow_id}' not found.",
        )

    return DataFlowDetailResponse(
        repository_id=str(repo.id),
        graph_id=str(index.graph_id),
        flow=_map_data_flow(flow),
    )


@router.get(
    "/architecture/{repository_id}/execution/diagnostics",
    response_model=ExecutionFlowDiagnosticsResponse,
)
def get_execution_diagnostics_endpoint(
    repository_id: str,
    category: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Lists and paginates execution and data flow security diagnostics and static
    analysis limitations.
    """
    index = execution_flow_service.get_execution_index(db, repo)
    if not index:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    diags, total, is_truncated = index.list_diagnostics(
        category=category,
        severity=severity,
        limit=limit,
        offset=offset,
    )

    return ExecutionFlowDiagnosticsResponse(
        repository_id=str(repo.id),
        graph_id=str(index.graph_id),
        total=total,
        diagnostics=[_map_execution_diagnostic(d) for d in diags],
        is_truncated=is_truncated,
    )


# ============================================================================
# Stage 4.9: Cross-File Impact Analysis Endpoints
# ============================================================================


def _map_impacted_entity(e: ImpactedEntity) -> ImpactedEntitySchema:
    return ImpactedEntitySchema(
        entity_id=e.entity_id,
        entity_type=e.entity_type,
        name=e.name,
        file_path=e.file_path,
        line_number=e.line_number,
        impact_type=e.impact_type,
        relationship=e.relationship,
        depth=e.depth,
        confidence=e.confidence,
        risk_level=e.risk_level,
        explanation=e.explanation,
        evidence=e.evidence,
    )


def _map_impact_diagnostic(d: ImpactDiagnostic) -> ImpactDiagnosticSchema:
    return ImpactDiagnosticSchema(
        diagnostic_id=d.diagnostic_id,
        category=d.category,
        severity=d.severity,
        message=d.message,
        file_path=d.file_path,
        details=dict(d.details),
    )


@router.get(
    "/architecture/{repository_id}/impact/file",
    response_model=FileImpactResponse,
)
def get_file_impact_endpoint(
    repository_id: str,
    file_path: str = Query(...),
    max_depth: int = Query(default=3, ge=1, le=10),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Computes cross-file blast radius and dependent entities impacted by modifying a file.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    try:
        res, is_truncated = impact_service.analyze_file_impact(
            db=db,
            repository=repo,
            dep_graph=dep_graph,
            file_path=file_path,
            max_depth=max_depth,
            limit=limit,
            offset=offset,
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file_path: {ve}",
        )
    except FileNotFoundError as fe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {fe}",
        )

    return FileImpactResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        target_file=res.target_file,
        max_depth_applied=res.max_depth_applied,
        total_impacted=res.total_impacted,
        direct_impact_count=res.direct_impact_count,
        transitive_impact_count=res.transitive_impact_count,
        impact_by_type=res.impact_by_type,
        highest_risk_level=res.highest_risk_level,
        impacted_entities=[_map_impacted_entity(e) for e in res.impacted_entities],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/impact/declaration/{declaration_id:path}",
    response_model=DeclarationImpactResponse,
)
def get_declaration_impact_endpoint(
    repository_id: str,
    declaration_id: str,
    max_depth: int = Query(default=3, ge=1, le=10),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Computes callers, APIs, and models impacted by modifying a function or class declaration.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    try:
        res, is_truncated = impact_service.analyze_declaration_impact(
            db=db,
            repository=repo,
            dep_graph=dep_graph,
            declaration_id=declaration_id,
            max_depth=max_depth,
            limit=limit,
            offset=offset,
        )
    except KeyError as ke:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(ke),
        )

    return DeclarationImpactResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        target_declaration_id=res.target_id,
        target_name=res.target_name,
        target_file=res.target_file,
        max_depth_applied=res.max_depth_applied,
        total_impacted=res.total_impacted,
        direct_impact_count=res.direct_impact_count,
        transitive_impact_count=res.transitive_impact_count,
        impact_by_type=res.impact_by_type,
        highest_risk_level=res.highest_risk_level,
        impacted_entities=[_map_impacted_entity(e) for e in res.impacted_entities],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/impact/api/{endpoint_id:path}",
    response_model=ApiImpactResponse,
)
def get_api_impact_endpoint(
    repository_id: str,
    endpoint_id: str,
    max_depth: int = Query(default=3, ge=1, le=10),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Computes downstream calls, models, and auth guards impacted by modifying an API route.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    try:
        res, is_truncated = impact_service.analyze_api_impact(
            db=db,
            repository=repo,
            dep_graph=dep_graph,
            endpoint_id=endpoint_id,
            max_depth=max_depth,
            limit=limit,
            offset=offset,
        )
    except KeyError as ke:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(ke),
        )

    parts = res.target_name.split(" ", 1)
    http_method = parts[0] if len(parts) > 1 else "GET"
    route_path = parts[1] if len(parts) > 1 else res.target_name

    return ApiImpactResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        target_endpoint_id=res.target_id,
        route_path=route_path,
        http_method=http_method,
        target_file=res.target_file,
        max_depth_applied=res.max_depth_applied,
        total_impacted=res.total_impacted,
        direct_impact_count=res.direct_impact_count,
        transitive_impact_count=res.transitive_impact_count,
        impact_by_type=res.impact_by_type,
        highest_risk_level=res.highest_risk_level,
        impacted_entities=[_map_impacted_entity(e) for e in res.impacted_entities],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/impact/model/{model_id:path}",
    response_model=ModelImpactResponse,
)
def get_model_impact_endpoint(
    repository_id: str,
    model_id: str,
    max_depth: int = Query(default=3, ge=1, le=10),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Computes related models, accessing functions, and APIs impacted by modifying a database model.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    try:
        res, is_truncated = impact_service.analyze_model_impact(
            db=db,
            repository=repo,
            dep_graph=dep_graph,
            model_id_or_name=model_id,
            max_depth=max_depth,
            limit=limit,
            offset=offset,
        )
    except KeyError as ke:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(ke),
        )

    return ModelImpactResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        target_model_name=res.target_name,
        target_file=res.target_file,
        max_depth_applied=res.max_depth_applied,
        total_impacted=res.total_impacted,
        direct_impact_count=res.direct_impact_count,
        transitive_impact_count=res.transitive_impact_count,
        impact_by_type=res.impact_by_type,
        highest_risk_level=res.highest_risk_level,
        impacted_entities=[_map_impacted_entity(e) for e in res.impacted_entities],
        is_truncated=is_truncated,
    )


@router.get(
    "/architecture/{repository_id}/impact/summary",
    response_model=ImpactSummaryResponse,
)
def get_impact_summary_endpoint(
    repository_id: str,
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns repository-wide blast radius metrics, fan-in rankings, and high-impact modules.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    summary = impact_service.get_impact_summary(
        db=db,
        repository=repo,
        dep_graph=dep_graph,
    )

    return ImpactSummaryResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        total_files=summary.total_files,
        total_declarations=summary.total_declarations,
        total_endpoints=summary.total_endpoints,
        total_models=summary.total_models,
        avg_fan_in=summary.avg_fan_in,
        max_fan_in=summary.max_fan_in,
        max_fan_in_file=summary.max_fan_in_file,
        highest_impact_files=summary.highest_impact_files,
        circular_dependency_files_count=summary.circular_dependency_files_count,
    )


@router.get(
    "/architecture/{repository_id}/impact/diagnostics",
    response_model=ImpactDiagnosticsResponse,
)
def get_impact_diagnostics_endpoint(
    repository_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    repo: ConnectedRepository = Depends(get_verified_repository),
    db: Session = Depends(get_db),
):
    """
    Returns architecture diagnostics for high blast radius modules and circular impact chains.
    """
    dep_graph = graph_service.get_dependency_graph(db, repo.id)
    if not dep_graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active architecture graph found for this repository.",
        )

    diags, total, is_truncated = impact_service.get_impact_diagnostics(
        db=db,
        repository=repo,
        dep_graph=dep_graph,
        limit=limit,
        offset=offset,
    )

    return ImpactDiagnosticsResponse(
        repository_id=str(repo.id),
        graph_id=str(dep_graph.graph_id),
        total=total,
        diagnostics=[_map_impact_diagnostic(d) for d in diags],
        is_truncated=is_truncated,
    )
