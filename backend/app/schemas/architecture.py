from __future__ import annotations

import posixpath
import re
from datetime import datetime
from typing import Any
from urllib.parse import quote, urlsplit

from pydantic import BaseModel, Field

_GITHUB_REPO_PATH_RE = re.compile(r"^/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+$")


def construct_github_blob_url(
    html_url: str,
    default_branch: str,
    file_path: str,
    start_line: int,
    end_line: int,
) -> str:
    """
    Constructs a safe, validated GitHub web URL for source code navigation.
    Permits only HTTPS GitHub URLs, validates against path traversal, encodes
    branch and path components safely, and validates line number ranges.
    """
    # 1. Validate repository URL origin
    parsed = urlsplit(html_url.strip())
    if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "github.com":
        raise ValueError(
            f"Invalid or untrusted repository URL: must be an HTTPS GitHub URL (got '{html_url}')"
        )

    clean_path = parsed.path.rstrip("/")
    if not _GITHUB_REPO_PATH_RE.match(clean_path):
        raise ValueError(
            f"Invalid GitHub repository URL path: expected '/owner/repo' (got '{parsed.path}')"
        )

    base_origin = f"https://github.com{clean_path}"

    # 2. Validate and normalize file path
    if not file_path or not file_path.strip() or "\x00" in file_path:
        raise ValueError("Invalid file path: path cannot be empty or contain null bytes.")

    raw_norm = file_path.replace("\\", "/").strip()
    norm_path = posixpath.normpath(raw_norm)

    if norm_path.startswith("../") or norm_path == ".." or norm_path == ".":
        raise ValueError(f"Path traversal detected in file path: '{file_path}'")

    clean_rel_path = norm_path.lstrip("/")

    # 3. Safely encode branch and path segments
    raw_branch = default_branch.strip() if default_branch and default_branch.strip() else "main"
    if "/" in raw_branch:
        safe_branch = "/".join(quote(part, safe="@_.-") for part in raw_branch.split("/"))
    else:
        safe_branch = quote(raw_branch, safe="@_.-")

    safe_file_path = "/".join(quote(segment, safe="@_.-") for segment in clean_rel_path.split("/"))

    # 4. Validate line numbers
    if not isinstance(start_line, int) or not isinstance(end_line, int):
        raise ValueError("Line numbers must be integers.")
    if start_line < 1 or end_line < start_line:
        raise ValueError(
            f"Invalid line range: start_line must be >= 1 and <= end_line "
            f"(got {start_line}-{end_line})"
        )

    # 5. Build URL
    if start_line == end_line:
        return f"{base_origin}/blob/{safe_branch}/{safe_file_path}#L{start_line}"
    return f"{base_origin}/blob/{safe_branch}/{safe_file_path}#L{start_line}-L{end_line}"


class AnalyzeArchitectureRequest(BaseModel):
    commit_hash: str | None = Field(default=None, description="Commit hash to tag this graph with")
    repository_path: str | None = Field(
        default=None, description="Local directory path to scan, if available"
    )


class AnalyzeArchitectureResponse(BaseModel):
    graph_id: str
    repository_id: str
    status: str
    commit_hash: str
    schema_version: str
    total_nodes: int
    total_edges: int
    duration_ms: float
    message: str


class ArchitectureNodeSchema(BaseModel):
    node_id: str
    file_path: str
    name: str
    node_type: str
    layer: str
    start_line: int
    end_line: int
    file_hash: str
    meta_info: str | None = None


class ArchitectureEdgeSchema(BaseModel):
    edge_id: str
    source_node_id: str
    target_node_id: str | None = None
    source_file: str
    target_raw: str
    resolved_target_file: str | None = None
    symbol_name: str | None = None
    dependency_type: str
    resolution_status: str
    is_type_only: bool
    meta_info: str | None = None


class ArchitectureEvidenceSchema(BaseModel):
    id: str
    edge_id: str
    evidence_type: str
    source_file: str
    start_line: int
    end_line: int
    raw_snippet: str
    confidence: str
    detail: str | None = None
    source_navigation_url: str | None = None


class ArchitectureGraphResponse(BaseModel):
    graph_id: str
    repository_id: str
    commit_hash: str
    schema_version: str
    status: str
    created_at: datetime
    activated_at: datetime | None = None
    total_nodes: int
    total_edges: int
    nodes: list[ArchitectureNodeSchema]
    edges: list[ArchitectureEdgeSchema]
    summary: dict[str, Any] = Field(default_factory=dict)


class ArchitectureStatusResponse(BaseModel):
    repository_id: str
    active_graph_id: str | None = None
    status: str
    commit_hash: str | None = None
    schema_version: str | None = None
    total_nodes: int = 0
    total_edges: int = 0
    last_analyzed: datetime | None = None


class ArchitectureDependenciesResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    edges: list[ArchitectureEdgeSchema]


class ArchitectureEvidenceListResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    evidence: list[ArchitectureEvidenceSchema]


# ===========================================================================
# Stage 4.3 — Dependency Graph & Traversal Schemas
# ===========================================================================


class EvidenceSpanSchema(BaseModel):
    start_line: int
    end_line: int
    evidence_id: str


class AggregatedFileEdgeSchema(BaseModel):
    source_file: str
    target: str
    target_type: str  # "internal" | "external"
    statement_count: int
    imported_symbol_count: int
    distinct_symbol_count: int
    symbols: list[str] = Field(default_factory=list)
    dependency_types: list[str] = Field(default_factory=list)
    is_type_only: bool = False
    resolution_status: str
    weight: int = 1
    evidence_spans: list[EvidenceSpanSchema] = Field(default_factory=list)
    declaration_uids: list[str] = Field(default_factory=list)


class DependencyNodeMetricSchema(BaseModel):
    file_path: str
    layer: str
    in_degree: int = 0
    out_degree: int = 0
    external_out_degree: int = 0
    is_leaf: bool = False
    is_root: bool = False


class DependencyGraphOverviewResponse(BaseModel):
    repository_id: str
    graph_id: str
    commit_hash: str
    nodes: list[DependencyNodeMetricSchema]
    edges: list[AggregatedFileEdgeSchema]
    is_truncated: bool = False
    total_matched_nodes: int = 0
    returned_nodes_count: int = 0
    total_matched_edges: int = 0
    returned_edges_count: int = 0
    total_internal_edges: int = 0
    total_external_edges: int = 0


class DependencyEgoResponse(BaseModel):
    repository_id: str
    graph_id: str
    focus_file: str
    depth: int
    direction: str
    direct_dependencies: list[AggregatedFileEdgeSchema]
    direct_dependents: list[AggregatedFileEdgeSchema]
    transitive_dependencies: list[str]
    transitive_dependents: list[str]
    subgraph_nodes: list[DependencyNodeMetricSchema]
    subgraph_edges: list[AggregatedFileEdgeSchema]
    is_truncated: bool = False


class DependencyPathResponse(BaseModel):
    repository_id: str
    graph_id: str
    source_file: str
    target_file: str
    found: bool
    distance: int = 0
    path: list[str] = Field(default_factory=list)
    edges: list[AggregatedFileEdgeSchema] = Field(default_factory=list)


class StronglyConnectedComponentSchema(BaseModel):
    component_id: int
    size: int
    member_files: list[str]
    internal_edge_count: int


class DependencyCyclesResponse(BaseModel):
    repository_id: str
    graph_id: str
    strongly_connected_components: list[StronglyConnectedComponentSchema]
    self_loops: list[str]
    sample_cycles: list[list[str]]
    cycles_truncated: bool = False


class QuarantinedEdgeSchema(BaseModel):
    edge_id: str
    source_file: str
    line_span: str
    reason: str
    detail: str


class UnresolvedDiagnosticSchema(BaseModel):
    source_file: str
    target_raw: str
    import_statement: str
    start_line: int
    end_line: int
    resolution_status: str
    notes: str | None = None


class DependencyDiagnosticsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total_quarantined: int = 0
    total_unresolved: int = 0
    quarantined_edges: list[QuarantinedEdgeSchema]
    unresolved_imports: list[UnresolvedDiagnosticSchema]


# ===========================================================================
# Stage 4.4 — Function & Class Mapping Schemas
# ===========================================================================


class ParameterSchema(BaseModel):
    name: str
    type_annotation: str | None = None
    has_default: bool = False


class DeclarationSchema(BaseModel):
    declaration_id: str
    name: str
    qualified_name: str
    declaration_type: str
    file_path: str
    start_line: int
    end_line: int
    parent_name: str | None = None
    visibility: str = "public"
    parameters: list[ParameterSchema] = Field(default_factory=list)
    return_type: str | None = None
    decorators: list[str] = Field(default_factory=list)
    docstring: str | None = None


class DeclarationTreeItemSchema(DeclarationSchema):
    children: list[DeclarationTreeItemSchema] = Field(default_factory=list)


class DeclarationListResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    declarations: list[DeclarationSchema]
    is_truncated: bool = False


class FileDeclarationsResponse(BaseModel):
    repository_id: str
    graph_id: str
    file_path: str
    total_declarations: int
    classes_count: int
    functions_count: int
    methods_count: int
    types_count: int
    declarations: list[DeclarationTreeItemSchema]


class DeclarationConnectionSchema(BaseModel):
    source_file: str
    target_file: str
    symbol_name: str
    target_declaration_id: str
    target_declaration_type: str
    edge_id: str
    line_span: str
    dependency_type: str


class DeclarationConnectionsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    connections: list[DeclarationConnectionSchema]
    is_truncated: bool = False


# ===========================================================================
# Stage 4.5 — API Discovery & Documentation Schemas
# ===========================================================================


class EndpointParameterSchema(BaseModel):
    name: str
    param_type: str = "query"  # "path" | "query" | "header" | "body"
    type_annotation: str | None = None
    has_default: bool = False
    default_value: str | None = None


class DiscoveredEndpointSchema(BaseModel):
    endpoint_id: str
    http_method: str
    route_path: str
    handler_name: str
    handler_declaration_id: str | None = None
    file_path: str
    start_line: int
    end_line: int
    framework: str
    parameters: list[EndpointParameterSchema] = Field(default_factory=list)
    request_body_schema: str | None = None
    response_schema: str | None = None
    auth_indicators: list[str] = Field(default_factory=list)
    middlewares: list[str] = Field(default_factory=list)
    docstring: str | None = None
    is_dynamic: bool = False
    is_duplicate: bool = False
    warning: str | None = None
    original_route_path: str | None = None
    router_expression: str | None = None
    effective_route_path: str | None = None
    effective_route_status: str = "resolved"
    route_prefix_provenance: list[str] = Field(default_factory=list)


class ApiSummaryResponse(BaseModel):
    repository_id: str
    graph_id: str
    total_endpoints: int
    frameworks: dict[str, int] = Field(default_factory=dict)
    http_methods: dict[str, int] = Field(default_factory=dict)
    total_duplicates: int = 0
    total_dynamic: int = 0
    total_warnings: int = 0
    files_count: int = 0


class ApiEndpointsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    endpoints: list[DiscoveredEndpointSchema]
    is_truncated: bool = False


# ===========================================================================
# Stage 4.6 — Database Schema Analysis Schemas
# ===========================================================================


class SchemaColumnSchema(BaseModel):
    name: str
    data_type: str
    is_primary_key: bool = False
    is_nullable: bool = True
    is_unique: bool = False
    default_value: str | None = None
    foreign_key_target: str | None = None
    check_constraint: str | None = None
    is_inferred: bool = False


class SchemaIndexSchema(BaseModel):
    name: str
    column_names: list[str] = Field(default_factory=list)
    is_unique: bool = False
    index_type: str = "btree"


class SchemaConstraintSchema(BaseModel):
    name: str
    constraint_type: str  # "primary_key" | "foreign_key" | "unique" | "check"
    columns: list[str] = Field(default_factory=list)
    details: str | None = None


class ModelRelationshipSchema(BaseModel):
    relationship_name: str
    source_model: str
    target_model: str
    relationship_type: str  # "one_to_one" | "one_to_many" | "many_to_one" | "many_to_many"
    foreign_key: str | None = None
    backref: str | None = None
    is_inferred: bool = False


class DatabaseModelSchema(BaseModel):
    model_id: str
    model_name: str
    table_name: str
    orm_framework: str
    file_path: str
    start_line: int
    end_line: int
    columns: list[SchemaColumnSchema] = Field(default_factory=list)
    indexes: list[SchemaIndexSchema] = Field(default_factory=list)
    constraints: list[SchemaConstraintSchema] = Field(default_factory=list)
    relationships: list[ModelRelationshipSchema] = Field(default_factory=list)
    declaration_id: str | None = None
    docstring: str | None = None
    is_duplicate: bool = False
    warning: str | None = None


class MigrationFileSchema(BaseModel):
    migration_id: str
    file_path: str
    orm_framework: str
    version_or_name: str
    order_index: int = 0
    depends_on: list[str] = Field(default_factory=list)
    description: str | None = None


class DatabaseOverviewResponse(BaseModel):
    repository_id: str
    graph_id: str
    total_models: int
    total_tables: int
    total_columns: int
    total_relationships: int
    total_indexes: int
    total_constraints: int
    total_migrations: int
    orm_frameworks: dict[str, int] = Field(default_factory=dict)
    total_duplicates: int = 0
    total_warnings: int = 0


class DatabaseModelsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    models: list[DatabaseModelSchema]
    is_truncated: bool = False


class DatabaseRelationshipsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    relationships: list[ModelRelationshipSchema]
    is_truncated: bool = False


class DatabaseMigrationsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    migrations: list[MigrationFileSchema]
    is_truncated: bool = False


# ===========================================================================
# Stage 4.7 — Authentication & Authorization Flow Analysis Schemas
# ===========================================================================


class AuthProviderSchema(BaseModel):
    provider_id: str
    name: str
    provider_type: str
    file_path: str
    line_number: int
    mechanisms: list[str] = Field(default_factory=list)
    auth_routes: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class AuthRequirementSchema(BaseModel):
    requirement_id: str
    name: str
    requirement_type: str
    mechanism: str
    roles: list[str] = Field(default_factory=list)
    permissions: list[str] = Field(default_factory=list)
    is_authenticated: bool = True
    is_public: bool = False
    file_path: str = ""
    line_number: int = 1
    confidence: float = 1.0


class ProtectedEndpointSchema(BaseModel):
    endpoint_id: str
    http_method: str
    route_path: str
    handler_name: str
    handler_declaration_id: str | None = None
    file_path: str
    start_line: int
    end_line: int
    framework: str
    protection_status: str  # "protected" | "public" | "unprotected" | "ambiguous"
    requirements: list[AuthRequirementSchema] = Field(default_factory=list)
    mechanisms: list[str] = Field(default_factory=list)
    roles_required: list[str] = Field(default_factory=list)
    permissions_required: list[str] = Field(default_factory=list)
    guard_chain: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    evidence: str = ""


class AuthFlowEdgeSchema(BaseModel):
    flow_id: str
    source_node: str
    target_node: str
    flow_type: str  # login_flow, logout_flow, token_refresh, protected_call, middleware_guard
    mechanism: str
    file_path: str
    line_number: int
    confidence: float = 1.0
    evidence: str = ""


class SecurityFindingSchema(BaseModel):
    finding_id: str
    category: str
    severity: str  # "critical" | "high" | "medium" | "low" | "info"
    message: str
    file_path: str
    line_number: int
    evidence: str = ""


class DiscoveredRolePermissionSchema(BaseModel):
    name: str
    kind: str  # "role" | "permission" | "scope"
    framework: str
    file_path: str
    line_number: int
    associated_endpoints: list[str] = Field(default_factory=list)


class AuthOverviewResponse(BaseModel):
    repository_id: str
    graph_id: str
    total_providers: int
    total_routes: int
    protected_routes: int
    public_routes: int
    unprotected_routes: int
    ambiguous_routes: int
    total_roles: int
    total_permissions: int
    total_flows: int
    total_findings: int
    findings_by_severity: dict[str, int] = Field(default_factory=dict)
    mechanisms: dict[str, int] = Field(default_factory=dict)
    frameworks: dict[str, int] = Field(default_factory=dict)


class AuthProvidersResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    providers: list[AuthProviderSchema]
    is_truncated: bool = False


class ProtectedRoutesResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    routes: list[ProtectedEndpointSchema]
    is_truncated: bool = False


class AuthPermissionsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    roles_and_permissions: list[DiscoveredRolePermissionSchema]
    is_truncated: bool = False


class AuthFlowsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    flows: list[AuthFlowEdgeSchema]
    is_truncated: bool = False


class AuthDiagnosticsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    findings: list[SecurityFindingSchema]
    is_truncated: bool = False


# ============================================================================
# Stage 4.8: Data Flow & Execution Flow Analysis Schemas
# ============================================================================


class EntryPointSchema(BaseModel):
    entry_point_id: str
    name: str
    entry_type: str  # api_route, cli, background_job, event_handler, scheduled_task
    file_path: str
    line_number: int
    handler_declaration_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    evidence: str = ""


class FunctionCallEdgeSchema(BaseModel):
    call_id: str
    caller_file: str
    caller_name: str
    callee_name: str
    callee_file: str | None = None
    line_number: int = 1
    is_external: bool = False
    is_dynamic: bool = False
    confidence: float = 1.0
    evidence: str = ""


class DataSourceSchema(BaseModel):
    source_id: str
    source_type: str  # http_param, http_body, database_read, env_var, file_read, external_api
    name: str
    file_path: str
    line_number: int
    details: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0
    evidence: str = ""


class DataSinkSchema(BaseModel):
    sink_id: str
    sink_type: str  # db_write, http_response, external_api, file_write, logging, command_exec
    name: str
    file_path: str
    line_number: int
    details: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0
    evidence: str = ""


class DataFlowTraceSchema(BaseModel):
    flow_id: str
    source: DataSourceSchema
    sink: DataSinkSchema
    is_sensitive: bool = False
    sensitivity_category: str | None = None
    transformations: list[str] = Field(default_factory=list)
    call_path: list[str] = Field(default_factory=list)
    risk_level: str = "info"  # critical, high, medium, low, info
    confidence: float = 1.0
    evidence: str = ""


class ExecutionFlowDiagnosticSchema(BaseModel):
    diagnostic_id: str
    category: str
    severity: str  # critical, high, medium, low, info
    message: str
    file_path: str
    line_number: int
    evidence: str = ""


class ExecutionFlowOverviewResponse(BaseModel):
    repository_id: str
    graph_id: str
    total_entry_points: int
    total_call_edges: int
    total_sources: int
    total_sinks: int
    total_flows: int
    sensitive_flows_count: int
    total_diagnostics: int
    entry_points_by_type: dict[str, int] = Field(default_factory=dict)
    sources_by_type: dict[str, int] = Field(default_factory=dict)
    sinks_by_type: dict[str, int] = Field(default_factory=dict)
    diagnostics_by_severity: dict[str, int] = Field(default_factory=dict)


class EntryPointsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    entry_points: list[EntryPointSchema]
    is_truncated: bool = False


class FunctionCallsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    call_edges: list[FunctionCallEdgeSchema]
    is_truncated: bool = False


class ClientRequestEvidenceSchema(BaseModel):
    request_id: str
    repository_id: str
    source_file: str
    line_number: int
    enclosing_function: str | None = None
    client: str
    http_method: str | None = None
    method_resolution_status: str
    raw_url_expression: str
    resolved_url: str | None = None
    resolution_status: str
    evidence: str = ""
    path_template: str | None = None
    path_template_resolution_status: str = "unresolved"
    dynamic_path_segments: list[int] = Field(default_factory=list)
    origin: str | None = None


class ClientRequestsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    client_requests: list[ClientRequestEvidenceSchema]
    is_truncated: bool = False


class ClientBackendRouteMatchSchema(BaseModel):
    match_id: str
    repository_id: str
    graph_id: str
    client_request_id: str
    client_source_file: str
    client_line_number: int
    client_function: str | None = None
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


class ClientBackendRouteMatchesResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    matches: list[ClientBackendRouteMatchSchema]


class DataFlowsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    flows: list[DataFlowTraceSchema]
    is_truncated: bool = False


class DataFlowDetailResponse(BaseModel):
    repository_id: str
    graph_id: str
    flow: DataFlowTraceSchema


class ExecutionFlowDiagnosticsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    diagnostics: list[ExecutionFlowDiagnosticSchema]
    is_truncated: bool = False


# ============================================================================
# Stage 4.9: Cross-File Impact Analysis Schemas
# ============================================================================


class ImpactedEntitySchema(BaseModel):
    entity_id: str
    entity_type: str  # file, declaration, api_endpoint, database_model, auth_guard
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


class FileImpactResponse(BaseModel):
    repository_id: str
    graph_id: str
    target_file: str
    max_depth_applied: int
    total_impacted: int
    direct_impact_count: int
    transitive_impact_count: int
    impact_by_type: dict[str, int] = Field(default_factory=dict)
    highest_risk_level: str = "low"
    impacted_entities: list[ImpactedEntitySchema]
    is_truncated: bool = False


class DeclarationImpactResponse(BaseModel):
    repository_id: str
    graph_id: str
    target_declaration_id: str
    target_name: str
    target_file: str
    max_depth_applied: int
    total_impacted: int
    direct_impact_count: int
    transitive_impact_count: int
    impact_by_type: dict[str, int] = Field(default_factory=dict)
    highest_risk_level: str = "low"
    impacted_entities: list[ImpactedEntitySchema]
    is_truncated: bool = False


class ApiImpactResponse(BaseModel):
    repository_id: str
    graph_id: str
    target_endpoint_id: str
    route_path: str
    http_method: str
    target_file: str
    max_depth_applied: int
    total_impacted: int
    direct_impact_count: int
    transitive_impact_count: int
    impact_by_type: dict[str, int] = Field(default_factory=dict)
    highest_risk_level: str = "low"
    impacted_entities: list[ImpactedEntitySchema]
    is_truncated: bool = False


class ModelImpactResponse(BaseModel):
    repository_id: str
    graph_id: str
    target_model_name: str
    target_file: str
    max_depth_applied: int
    total_impacted: int
    direct_impact_count: int
    transitive_impact_count: int
    impact_by_type: dict[str, int] = Field(default_factory=dict)
    highest_risk_level: str = "low"
    impacted_entities: list[ImpactedEntitySchema]
    is_truncated: bool = False


class ImpactSummaryResponse(BaseModel):
    repository_id: str
    graph_id: str
    total_files: int
    total_declarations: int
    total_endpoints: int
    total_models: int
    avg_fan_in: float
    max_fan_in: int
    max_fan_in_file: str
    highest_impact_files: list[dict[str, Any]] = Field(default_factory=list)
    circular_dependency_files_count: int = 0


class ImpactDiagnosticSchema(BaseModel):
    diagnostic_id: str
    category: str
    severity: str  # critical, high, medium, low, info
    message: str
    file_path: str
    details: dict[str, Any] = Field(default_factory=dict)


class ImpactDiagnosticsResponse(BaseModel):
    repository_id: str
    graph_id: str
    total: int
    diagnostics: list[ImpactDiagnosticSchema]
    is_truncated: bool = False
