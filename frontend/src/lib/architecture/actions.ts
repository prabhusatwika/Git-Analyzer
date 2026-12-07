"use server";

import { revalidatePath } from "next/cache";

import { requireAuth } from "@/lib/auth/session";
import {
  getArchitectureStatus,
  triggerArchitectureAnalysis,
  getDependencyOverview,
  getDependencyCycles,
  getDependencyDiagnostics,
  getDeclarations,
  getFileDeclarations,
  getApiSummary,
  getApiEndpoints,
  getDatabaseOverview,
  getDatabaseModels,
  getDatabaseRelationships,
  getDatabaseMigrations,
  getAuthOverview,
  getAuthProviders,
  getAuthRoutes,
  getAuthFlows,
  getAuthDiagnostics,
  getExecutionOverview,
  getExecutionEntryPoints,
  getFunctionCalls,
  getDataFlows,
  getExecutionDiagnostics,
  getFileImpact,
  getImpactSummary,
  getImpactDiagnostics,
  type ArchitectureStatusResponse,
  type AnalyzeArchitectureResponse,
  type DependencyGraphOverviewResponse,
  type DependencyCyclesResponse,
  type DependencyDiagnosticsResponse,
  type DeclarationListResponse,
  type FileDeclarationsResponse,
  type ApiSummaryResponse,
  type ApiEndpointsResponse,
  type DatabaseOverviewResponse,
  type DatabaseModelsResponse,
  type DatabaseRelationshipsResponse,
  type DatabaseMigrationsResponse,
  type AuthOverviewResponse,
  type AuthProvidersResponse,
  type ProtectedRoutesResponse,
  type AuthFlowsResponse,
  type AuthDiagnosticsResponse,
  type ExecutionFlowOverviewResponse,
  type EntryPointsResponse,
  type FunctionCallsResponse,
  type DataFlowsResponse,
  type ExecutionFlowDiagnosticsResponse,
  type FileImpactResponse,
  type ImpactSummaryResponse,
  type ImpactDiagnosticsResponse,
} from "@/lib/api/architecture";
import { BackendApiError } from "@/lib/api/types";

export type ActionResult<T> =
  | { success: true; data: T }
  | { success: false; error: string };

function formatErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof BackendApiError) {
    return error.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return fallback;
}

export async function getArchitectureStatusAction(
  repositoryId: string,
): Promise<ActionResult<ArchitectureStatusResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getArchitectureStatus(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load architecture status.") };
  }
}

export async function triggerArchitectureAnalysisAction(
  repositoryId: string,
): Promise<ActionResult<AnalyzeArchitectureResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await triggerArchitectureAnalysis(user, repositoryId);
    revalidatePath("/dashboard/architecture");
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Architecture analysis failed.") };
  }
}

export async function getDependencyOverviewAction(
  repositoryId: string,
  options?: {
    layer?: string;
    include_external?: boolean;
    limit_nodes?: number;
    limit_edges?: number;
  },
): Promise<ActionResult<DependencyGraphOverviewResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDependencyOverview(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load dependency graph.") };
  }
}

export async function getDependencyCyclesAction(
  repositoryId: string,
): Promise<ActionResult<DependencyCyclesResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDependencyCycles(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load cycle analysis.") };
  }
}

export async function getDependencyDiagnosticsAction(
  repositoryId: string,
): Promise<ActionResult<DependencyDiagnosticsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDependencyDiagnostics(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load dependency diagnostics.") };
  }
}

export async function getDeclarationsAction(
  repositoryId: string,
  options?: {
    file_path?: string;
    declaration_type?: string;
    visibility?: string;
    query?: string;
    limit?: number;
    offset?: number;
  },
): Promise<ActionResult<DeclarationListResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDeclarations(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load declarations.") };
  }
}

export async function getFileDeclarationsAction(
  repositoryId: string,
  filePath: string,
): Promise<ActionResult<FileDeclarationsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId || !filePath) {
      return { success: false, error: "Repository ID and file path are required." };
    }
    const data = await getFileDeclarations(user, repositoryId, filePath);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load file declarations.") };
  }
}

export async function getApiSummaryAction(
  repositoryId: string,
): Promise<ActionResult<ApiSummaryResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getApiSummary(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load API summary.") };
  }
}

export async function getApiEndpointsAction(
  repositoryId: string,
  options?: {
    framework?: string;
    http_method?: string;
    query?: string;
    file_path?: string;
    limit?: number;
    offset?: number;
  },
): Promise<ActionResult<ApiEndpointsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getApiEndpoints(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load API endpoints.") };
  }
}

export async function getDatabaseOverviewAction(
  repositoryId: string,
): Promise<ActionResult<DatabaseOverviewResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDatabaseOverview(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load database overview.") };
  }
}

export async function getDatabaseModelsAction(
  repositoryId: string,
  options?: {
    orm_framework?: string;
    query?: string;
    file_path?: string;
    limit?: number;
    offset?: number;
  },
): Promise<ActionResult<DatabaseModelsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDatabaseModels(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load database models.") };
  }
}

export async function getDatabaseRelationshipsAction(
  repositoryId: string,
): Promise<ActionResult<DatabaseRelationshipsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDatabaseRelationships(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load database relationships.") };
  }
}

export async function getDatabaseMigrationsAction(
  repositoryId: string,
): Promise<ActionResult<DatabaseMigrationsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDatabaseMigrations(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load database migrations.") };
  }
}

export async function getAuthOverviewAction(
  repositoryId: string,
): Promise<ActionResult<AuthOverviewResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getAuthOverview(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load authentication overview.") };
  }
}

export async function getAuthProvidersAction(
  repositoryId: string,
): Promise<ActionResult<AuthProvidersResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getAuthProviders(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load authentication providers.") };
  }
}

export async function getAuthRoutesAction(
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
): Promise<ActionResult<ProtectedRoutesResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getAuthRoutes(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load protected routes.") };
  }
}

export async function getAuthFlowsAction(
  repositoryId: string,
): Promise<ActionResult<AuthFlowsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getAuthFlows(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load authentication flows.") };
  }
}

export async function getAuthDiagnosticsAction(
  repositoryId: string,
): Promise<ActionResult<AuthDiagnosticsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getAuthDiagnostics(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load authentication diagnostics.") };
  }
}

export async function getExecutionOverviewAction(
  repositoryId: string,
): Promise<ActionResult<ExecutionFlowOverviewResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getExecutionOverview(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load execution overview.") };
  }
}

export async function getExecutionEntryPointsAction(
  repositoryId: string,
  options?: {
    entry_type?: string;
    file_path?: string;
    limit?: number;
    offset?: number;
  },
): Promise<ActionResult<EntryPointsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getExecutionEntryPoints(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load entry points.") };
  }
}

export async function getFunctionCallsAction(
  repositoryId: string,
  options?: {
    caller_file?: string;
    callee_name?: string;
    is_external?: boolean;
    limit?: number;
    offset?: number;
  },
): Promise<ActionResult<FunctionCallsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getFunctionCalls(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load function calls.") };
  }
}

export async function getDataFlowsAction(
  repositoryId: string,
  options?: {
    source_type?: string;
    sink_type?: string;
    is_sensitive?: boolean;
    limit?: number;
    offset?: number;
  },
): Promise<ActionResult<DataFlowsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getDataFlows(user, repositoryId, options);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load data flows.") };
  }
}

export async function getExecutionDiagnosticsAction(
  repositoryId: string,
): Promise<ActionResult<ExecutionFlowDiagnosticsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getExecutionDiagnostics(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load execution diagnostics.") };
  }
}

export async function getFileImpactAction(
  repositoryId: string,
  filePath: string,
  maxDepth: number = 3,
): Promise<ActionResult<FileImpactResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId || !filePath) {
      return { success: false, error: "Repository ID and file path are required." };
    }
    const data = await getFileImpact(user, repositoryId, filePath, maxDepth);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to calculate file impact.") };
  }
}

export async function getImpactSummaryAction(
  repositoryId: string,
): Promise<ActionResult<ImpactSummaryResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getImpactSummary(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load impact summary.") };
  }
}

export async function getImpactDiagnosticsAction(
  repositoryId: string,
): Promise<ActionResult<ImpactDiagnosticsResponse>> {
  try {
    const user = await requireAuth();
    if (!repositoryId) {
      return { success: false, error: "Repository ID is required." };
    }
    const data = await getImpactDiagnostics(user, repositoryId);
    return { success: true, data };
  } catch (err) {
    return { success: false, error: formatErrorMessage(err, "Failed to load impact diagnostics.") };
  }
}
