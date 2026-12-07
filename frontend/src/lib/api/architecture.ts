import type { AuthUser } from "@/auth/types";
import { backendFetch } from "@/lib/api/client";

// ============================================================================
// Stage 4.2 & 4.3 — Architecture Graph & Dependency Types
// ============================================================================

export interface ArchitectureStatusResponse {
  repository_id: string;
  active_graph_id: string | null;
  status: string; // "not_analyzed" | "active" | "staged" | "failed"
  commit_hash: string | null;
  schema_version: string | null;
  total_nodes: number;
  total_edges: number;
  last_analyzed: string | null;
}

export interface AnalyzeArchitectureResponse {
  graph_id: string;
  repository_id: string;
  status: string;
  commit_hash: string;
  schema_version: string;
  total_nodes: number;
  total_edges: number;
  duration_ms: number;
  message?: string;
}

export interface DependencyNodeMetricSchema {
  file_path: string;
  layer: string;
  in_degree: number;
  out_degree: number;
  external_out_degree: number;
  is_leaf: boolean;
  is_root: boolean;
}

export interface AggregatedFileEdgeSchema {
  source_file: string;
  target: string;
  target_type: string;
  statement_count: number;
  imported_symbol_count: number;
  distinct_symbol_count: number;
  symbols: string[];
  dependency_types: string[];
  is_type_only: boolean;
  resolution_status: string;
  weight: number;
  evidence_spans: unknown[];
  declaration_uids: string[];
}

export interface DependencyGraphOverviewResponse {
  repository_id: string;
  graph_id: string;
  commit_hash: string;
  nodes: DependencyNodeMetricSchema[];
  edges: AggregatedFileEdgeSchema[];
  is_truncated: boolean;
  total_matched_nodes: number;
  returned_nodes_count: number;
  total_matched_edges: number;
  returned_edges_count: number;
  total_internal_edges: number;
  total_external_edges: number;
}

export interface StronglyConnectedComponentSchema {
  component_id: string;
  size: number;
  member_files: string[];
  internal_edge_count: number;
}

export interface DependencyCyclesResponse {
  repository_id: string;
  graph_id: string;
  strongly_connected_components: StronglyConnectedComponentSchema[];
  self_loops: string[];
  sample_cycles: string[][];
  cycles_truncated: boolean;
}

export interface QuarantinedEdgeSchema {
  source_file: string;
  target_raw: string;
  reason: string;
  evidence?: string;
}

export interface UnresolvedDiagnosticSchema {
  source_file: string;
  import_target: string;
  reason: string;
  line_number?: number;
}

export interface DependencyDiagnosticsResponse {
  repository_id: string;
  graph_id: string;
  total_quarantined: number;
  total_unresolved: number;
  quarantined_edges: QuarantinedEdgeSchema[];
  unresolved_imports: UnresolvedDiagnosticSchema[];
}

// ============================================================================
// Stage 4.4 — Declarations & Module Explorer Types
// ============================================================================

export interface ParameterSchema {
  name: string;
  type_annotation?: string | null;
  default_value?: string | null;
}

export interface DeclarationSchema {
  declaration_id: string;
  name: string;
  qualified_name: string;
  declaration_type: string; // "class" | "function" | "method" | "type"
  file_path: string;
  start_line: number;
  end_line: number;
  parent_name?: string | null;
  visibility: string; // "public" | "private" | "protected"
  parameters: ParameterSchema[];
  return_type?: string | null;
  decorators: string[];
  docstring?: string | null;
}

export interface DeclarationListResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  declarations: DeclarationSchema[];
  is_truncated: boolean;
}

export interface FileDeclarationsResponse {
  repository_id: string;
  graph_id: string;
  file_path: string;
  total_declarations: number;
  classes_count: number;
  functions_count: number;
  methods_count: number;
  types_count: number;
  declarations: DeclarationSchema[];
}

// ============================================================================
// Stage 4.5 — API Discovery Types
// ============================================================================

export interface EndpointParameterSchema {
  name: string;
  location: string;
  type_annotation?: string | null;
  required: boolean;
  default_value?: string | null;
  description?: string | null;
}

export interface DiscoveredEndpointSchema {
  endpoint_id: string;
  http_method: string;
  route_path: string;
  handler_name: string;
  handler_declaration_id?: string | null;
  file_path: string;
  start_line: number;
  end_line: number;
  framework: string;
  parameters: EndpointParameterSchema[];
  request_body_schema?: string | null;
  response_schema?: string | null;
  auth_indicators: string[];
  middlewares: string[];
  docstring?: string | null;
  is_dynamic: boolean;
  is_duplicate: boolean;
  warning?: string | null;
}

export interface ApiSummaryResponse {
  repository_id: string;
  graph_id: string;
  total_endpoints: number;
  frameworks: string[];
  http_methods: Record<string, number>;
  total_duplicates: number;
  total_dynamic: number;
  total_warnings: number;
  files_count: number;
}

export interface ApiEndpointsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  endpoints: DiscoveredEndpointSchema[];
  is_truncated: boolean;
}

// ============================================================================
// Stage 4.6 — Database Schema Types
// ============================================================================

export interface SchemaColumnSchema {
  name: string;
  data_type: string;
  is_primary_key: boolean;
  is_nullable: boolean;
  is_unique: boolean;
  default_value?: string | null;
  foreign_key_target?: string | null;
  check_constraint?: string | null;
  is_inferred: boolean;
}

export interface SchemaIndexSchema {
  name: string;
  column_names: string[];
  is_unique: boolean;
  index_type?: string | null;
}

export interface SchemaConstraintSchema {
  name: string;
  constraint_type: string;
  columns: string[];
  details?: string | null;
}

export interface DatabaseModelSchema {
  model_id: string;
  model_name: string;
  table_name: string;
  orm_framework: string;
  file_path: string;
  start_line: number;
  end_line: number;
  columns: SchemaColumnSchema[];
  indexes: SchemaIndexSchema[];
  constraints: SchemaConstraintSchema[];
  relationships: string[];
  declaration_id?: string | null;
  docstring?: string | null;
  is_duplicate: boolean;
  warning?: string | null;
}

export interface DatabaseOverviewResponse {
  repository_id: string;
  graph_id: string;
  total_models: number;
  total_tables: number;
  total_columns: number;
  total_relationships: number;
  total_indexes: number;
  total_constraints: number;
  total_migrations: number;
  orm_frameworks: string[];
  total_duplicates: number;
  total_warnings: number;
}

export interface DatabaseModelsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  models: DatabaseModelSchema[];
  is_truncated: boolean;
}

export interface ModelRelationshipSchema {
  relationship_name: string;
  source_model: string;
  target_model: string;
  relationship_type: string;
  foreign_key?: string | null;
  backref?: string | null;
  is_inferred: boolean;
}

export interface DatabaseRelationshipsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  relationships: ModelRelationshipSchema[];
  is_truncated: boolean;
}

export interface MigrationFileSchema {
  migration_id: string;
  file_path: string;
  orm_framework: string;
  version_or_name: string;
  order_index: number;
  depends_on: string[];
  description?: string | null;
}

export interface DatabaseMigrationsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  migrations: MigrationFileSchema[];
  is_truncated: boolean;
}

// ============================================================================
// Stage 4.7 — Authentication Flow Types
// ============================================================================

export interface AuthProviderSchema {
  provider_id: string;
  name: string;
  provider_type: string;
  file_path: string;
  line_number: number;
  mechanisms: string[];
  auth_routes: string[];
  details: Record<string, unknown>;
}

export interface ProtectedEndpointSchema {
  endpoint_id: string;
  http_method: string;
  route_path: string;
  handler_name: string;
  handler_declaration_id?: string | null;
  file_path: string;
  start_line: number;
  end_line: number;
  framework: string;
  protection_status: "protected" | "public" | "unprotected" | "ambiguous";
  requirements: string[];
  mechanisms: string[];
  roles_required: string[];
  permissions_required: string[];
  guard_chain: string[];
  confidence: number;
  evidence?: string | string[] | null;
}

export interface AuthFlowEdgeSchema {
  flow_id: string;
  source_node: string;
  target_node: string;
  flow_type: string;
  mechanism: string;
  file_path: string;
  line_number: number;
  confidence: number;
  evidence?: string | string[] | null;
}

export interface SecurityFindingSchema {
  finding_id: string;
  category: string;
  severity: "critical" | "high" | "medium" | "low" | "info";
  message: string;
  file_path: string;
  line_number: number;
  evidence?: string | null;
}

export interface AuthOverviewResponse {
  repository_id: string;
  graph_id: string;
  total_providers: number;
  total_routes: number;
  protected_routes: number;
  public_routes: number;
  unprotected_routes: number;
  ambiguous_routes: number;
  total_roles: number;
  total_permissions: number;
  total_flows: number;
  total_findings: number;
  findings_by_severity: Record<string, number>;
  mechanisms: string[];
  frameworks: string[];
}

export interface AuthProvidersResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  providers: AuthProviderSchema[];
  is_truncated: boolean;
}

export interface ProtectedRoutesResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  routes: ProtectedEndpointSchema[];
  is_truncated: boolean;
}

export interface AuthFlowsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  flows: AuthFlowEdgeSchema[];
  is_truncated: boolean;
}

export interface AuthDiagnosticsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  findings: SecurityFindingSchema[];
  is_truncated: boolean;
}

// ============================================================================
// Stage 4.8 — Execution Flow & Data Flow Types
// ============================================================================

export interface EntryPointSchema {
  entry_point_id: string;
  name: string;
  entry_type: string;
  file_path: string;
  line_number: number;
  handler_declaration_id?: string | null;
  details: Record<string, unknown>;
  evidence: string[];
}

export interface FunctionCallEdgeSchema {
  call_id: string;
  caller_file: string;
  caller_name: string;
  callee_name: string;
  callee_file?: string | null;
  line_number: number;
  is_external: boolean;
  is_dynamic: boolean;
  confidence: number;
  evidence: string[];
}

export interface DataSourceSchema {
  source_id: string;
  source_type: string;
  name: string;
  file_path: string;
  line_number: number;
  details: Record<string, unknown>;
  confidence: number;
  evidence: string[];
}

export interface DataSinkSchema {
  sink_id: string;
  sink_type: string;
  name: string;
  file_path: string;
  line_number: number;
  details: Record<string, unknown>;
  confidence: number;
  evidence: string[];
}

export interface DataFlowTraceSchema {
  flow_id: string;
  source: DataSourceSchema;
  sink: DataSinkSchema;
  is_sensitive: boolean;
  sensitivity_category?: string | null;
  transformations: string[];
  call_path: string[];
  risk_level: string;
  confidence: number;
  evidence: string[];
}

export interface ExecutionFlowDiagnosticSchema {
  diagnostic_id: string;
  category: string;
  severity: string;
  message: string;
  file_path: string;
  line_number: number;
  evidence?: string | null;
}

export interface ExecutionFlowOverviewResponse {
  repository_id: string;
  graph_id: string;
  total_entry_points: number;
  total_call_edges: number;
  total_sources: number;
  total_sinks: number;
  total_flows: number;
  sensitive_flows_count: number;
  total_diagnostics: number;
  entry_points_by_type: Record<string, number>;
  sources_by_type: Record<string, number>;
  sinks_by_type: Record<string, number>;
  diagnostics_by_severity: Record<string, number>;
}

export interface EntryPointsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  entry_points: EntryPointSchema[];
  is_truncated: boolean;
}

export interface FunctionCallsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  call_edges: FunctionCallEdgeSchema[];
  is_truncated: boolean;
}

export interface DataFlowsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  flows: DataFlowTraceSchema[];
  is_truncated: boolean;
}

export interface ExecutionFlowDiagnosticsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  diagnostics: ExecutionFlowDiagnosticSchema[];
  is_truncated: boolean;
}

// ============================================================================
// Stage 4.9 — Cross-File Impact Types
// ============================================================================

export interface ImpactedEntitySchema {
  entity_id: string;
  entity_type: string;
  name: string;
  file_path: string;
  line_number?: number | null;
  impact_type: "direct" | "transitive";
  relationship: string;
  depth: number;
  confidence: number;
  risk_level: "critical" | "high" | "medium" | "low" | "info";
  explanation: string;
  evidence: string[];
}

export interface FileImpactResponse {
  repository_id: string;
  graph_id: string;
  target_file: string;
  max_depth_applied: number;
  total_impacted: number;
  direct_impact_count: number;
  transitive_impact_count: number;
  impact_by_type: Record<string, number>;
  highest_risk_level: string;
  impacted_entities: ImpactedEntitySchema[];
  is_truncated: boolean;
}

export interface HighestImpactFileItem {
  file_path: string;
  fan_in: number;
  risk_score: number;
}

export interface ImpactSummaryResponse {
  repository_id: string;
  graph_id: string;
  total_files: number;
  total_declarations: number;
  total_endpoints: number;
  total_models: number;
  avg_fan_in: number;
  max_fan_in: number;
  max_fan_in_file?: string | null;
  highest_impact_files: HighestImpactFileItem[];
  circular_dependency_files_count: number;
}

export interface ImpactDiagnosticSchema {
  diagnostic_id: string;
  category: string;
  severity: string;
  message: string;
  file_path?: string | null;
}

export interface ImpactDiagnosticsResponse {
  repository_id: string;
  graph_id: string;
  total: number;
  diagnostics: ImpactDiagnosticSchema[];
  is_truncated: boolean;
}

// ============================================================================
// Architecture Backend Client Functions
// ============================================================================

function buildQuery(params: Record<string, string | number | boolean | undefined | null>): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") {
      query.set(key, String(value));
    }
  }
  const qStr = query.toString();
  return qStr ? `?${qStr}` : "";
}

export async function getArchitectureStatus(
  user: AuthUser,
  repositoryId: string,
): Promise<ArchitectureStatusResponse> {
  return backendFetch<ArchitectureStatusResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/status`,
    user,
  });
}

export async function triggerArchitectureAnalysis(
  user: AuthUser,
  repositoryId: string,
  payload?: { repository_path?: string; commit_hash?: string },
): Promise<AnalyzeArchitectureResponse> {
  return backendFetch<AnalyzeArchitectureResponse>({
    method: "POST",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/analyze`,
    user,
    body: payload,
  });
}

export async function getDependencyOverview(
  user: AuthUser,
  repositoryId: string,
  options?: {
    layer?: string;
    include_external?: boolean;
    limit_nodes?: number;
    limit_edges?: number;
  },
): Promise<DependencyGraphOverviewResponse> {
  const query = buildQuery({
    layer: options?.layer,
    include_external: options?.include_external,
    limit_nodes: options?.limit_nodes ?? 500,
    limit_edges: options?.limit_edges ?? 1000,
  });

  return backendFetch<DependencyGraphOverviewResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/graph/overview${query}`,
    user,
  });
}

export async function getDependencyCycles(
  user: AuthUser,
  repositoryId: string,
): Promise<DependencyCyclesResponse> {
  return backendFetch<DependencyCyclesResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/graph/cycles`,
    user,
  });
}

export async function getDependencyDiagnostics(
  user: AuthUser,
  repositoryId: string,
): Promise<DependencyDiagnosticsResponse> {
  return backendFetch<DependencyDiagnosticsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/graph/diagnostics`,
    user,
  });
}

export async function getDeclarations(
  user: AuthUser,
  repositoryId: string,
  options?: {
    file_path?: string;
    declaration_type?: string;
    visibility?: string;
    query?: string;
    limit?: number;
    offset?: number;
  },
): Promise<DeclarationListResponse> {
  const query = buildQuery({
    file_path: options?.file_path,
    declaration_type: options?.declaration_type,
    visibility: options?.visibility,
    query: options?.query,
    limit: options?.limit ?? 100,
    offset: options?.offset ?? 0,
  });

  return backendFetch<DeclarationListResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/declarations${query}`,
    user,
  });
}

export async function getFileDeclarations(
  user: AuthUser,
  repositoryId: string,
  filePath: string,
): Promise<FileDeclarationsResponse> {
  const query = buildQuery({ file_path: filePath });

  return backendFetch<FileDeclarationsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/declarations/file${query}`,
    user,
  });
}

export async function getApiSummary(
  user: AuthUser,
  repositoryId: string,
): Promise<ApiSummaryResponse> {
  return backendFetch<ApiSummaryResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/apis/summary`,
    user,
  });
}

export async function getApiEndpoints(
  user: AuthUser,
  repositoryId: string,
  options?: {
    framework?: string;
    http_method?: string;
    query?: string;
    file_path?: string;
    limit?: number;
    offset?: number;
  },
): Promise<ApiEndpointsResponse> {
  const query = buildQuery({
    framework: options?.framework,
    http_method: options?.http_method,
    query: options?.query,
    file_path: options?.file_path,
    limit: options?.limit ?? 100,
    offset: options?.offset ?? 0,
  });

  return backendFetch<ApiEndpointsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/apis${query}`,
    user,
  });
}

export async function getDatabaseOverview(
  user: AuthUser,
  repositoryId: string,
): Promise<DatabaseOverviewResponse> {
  return backendFetch<DatabaseOverviewResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/database/overview`,
    user,
  });
}

export async function getDatabaseModels(
  user: AuthUser,
  repositoryId: string,
  options?: {
    orm_framework?: string;
    query?: string;
    file_path?: string;
    limit?: number;
    offset?: number;
  },
): Promise<DatabaseModelsResponse> {
  const query = buildQuery({
    orm_framework: options?.orm_framework,
    query: options?.query,
    file_path: options?.file_path,
    limit: options?.limit ?? 100,
    offset: options?.offset ?? 0,
  });

  return backendFetch<DatabaseModelsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/database/models${query}`,
    user,
  });
}

export async function getDatabaseRelationships(
  user: AuthUser,
  repositoryId: string,
): Promise<DatabaseRelationshipsResponse> {
  return backendFetch<DatabaseRelationshipsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/database/relationships`,
    user,
  });
}

export async function getDatabaseMigrations(
  user: AuthUser,
  repositoryId: string,
): Promise<DatabaseMigrationsResponse> {
  return backendFetch<DatabaseMigrationsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/database/migrations`,
    user,
  });
}

export async function getAuthOverview(
  user: AuthUser,
  repositoryId: string,
): Promise<AuthOverviewResponse> {
  return backendFetch<AuthOverviewResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/auth/overview`,
    user,
  });
}

export async function getAuthProviders(
  user: AuthUser,
  repositoryId: string,
): Promise<AuthProvidersResponse> {
  return backendFetch<AuthProvidersResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/auth/providers`,
    user,
  });
}

export async function getAuthRoutes(
  user: AuthUser,
  repositoryId: string,
  options?: {
    protection_status?: string;
    framework?: string;
    mechanism?: string;
    role?: string;
    search?: string;
    limit?: number;
    offset?: number;
  },
): Promise<ProtectedRoutesResponse> {
  const query = buildQuery({
    protection_status: options?.protection_status,
    framework: options?.framework,
    mechanism: options?.mechanism,
    role: options?.role,
    search: options?.search,
    limit: options?.limit ?? 100,
    offset: options?.offset ?? 0,
  });

  return backendFetch<ProtectedRoutesResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/auth/routes${query}`,
    user,
  });
}

export async function getAuthFlows(
  user: AuthUser,
  repositoryId: string,
): Promise<AuthFlowsResponse> {
  return backendFetch<AuthFlowsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/auth/flows`,
    user,
  });
}

export async function getAuthDiagnostics(
  user: AuthUser,
  repositoryId: string,
): Promise<AuthDiagnosticsResponse> {
  return backendFetch<AuthDiagnosticsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/auth/diagnostics`,
    user,
  });
}

export async function getExecutionOverview(
  user: AuthUser,
  repositoryId: string,
): Promise<ExecutionFlowOverviewResponse> {
  return backendFetch<ExecutionFlowOverviewResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/execution/overview`,
    user,
  });
}

export async function getExecutionEntryPoints(
  user: AuthUser,
  repositoryId: string,
  options?: {
    entry_type?: string;
    file_path?: string;
    limit?: number;
    offset?: number;
  },
): Promise<EntryPointsResponse> {
  const query = buildQuery({
    entry_type: options?.entry_type,
    file_path: options?.file_path,
    limit: options?.limit ?? 100,
    offset: options?.offset ?? 0,
  });

  return backendFetch<EntryPointsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/execution/entry-points${query}`,
    user,
  });
}

export async function getFunctionCalls(
  user: AuthUser,
  repositoryId: string,
  options?: {
    caller_file?: string;
    callee_name?: string;
    is_external?: boolean;
    limit?: number;
    offset?: number;
  },
): Promise<FunctionCallsResponse> {
  const query = buildQuery({
    caller_file: options?.caller_file,
    callee_name: options?.callee_name,
    is_external: options?.is_external,
    limit: options?.limit ?? 100,
    offset: options?.offset ?? 0,
  });

  return backendFetch<FunctionCallsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/execution/calls${query}`,
    user,
  });
}

export async function getDataFlows(
  user: AuthUser,
  repositoryId: string,
  options?: {
    source_type?: string;
    sink_type?: string;
    is_sensitive?: boolean;
    limit?: number;
    offset?: number;
  },
): Promise<DataFlowsResponse> {
  const query = buildQuery({
    source_type: options?.source_type,
    sink_type: options?.sink_type,
    is_sensitive: options?.is_sensitive,
    limit: options?.limit ?? 100,
    offset: options?.offset ?? 0,
  });

  return backendFetch<DataFlowsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/execution/flows${query}`,
    user,
  });
}

export async function getExecutionDiagnostics(
  user: AuthUser,
  repositoryId: string,
): Promise<ExecutionFlowDiagnosticsResponse> {
  return backendFetch<ExecutionFlowDiagnosticsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/execution/diagnostics`,
    user,
  });
}

export async function getFileImpact(
  user: AuthUser,
  repositoryId: string,
  filePath: string,
  maxDepth: number = 3,
): Promise<FileImpactResponse> {
  const query = buildQuery({
    file_path: filePath,
    max_depth: maxDepth,
  });

  return backendFetch<FileImpactResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/impact/file${query}`,
    user,
  });
}

export async function getImpactSummary(
  user: AuthUser,
  repositoryId: string,
): Promise<ImpactSummaryResponse> {
  return backendFetch<ImpactSummaryResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/impact/summary`,
    user,
  });
}

export async function getImpactDiagnostics(
  user: AuthUser,
  repositoryId: string,
): Promise<ImpactDiagnosticsResponse> {
  return backendFetch<ImpactDiagnosticsResponse>({
    method: "GET",
    path: `/analysis/architecture/${encodeURIComponent(repositoryId)}/impact/diagnostics`,
    user,
  });
}
