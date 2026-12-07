import type { AuthUser } from "@/auth/types";
import { backendFetch } from "@/lib/api/client";
import type { ConnectRepositoryPayload } from "@/lib/api/types";

export interface AnalyzeRepositoryResponse {
  repository: {
    github_id: number;
    name: string;
    full_name: string;
    owner: string;
    description: string | null;
    language: string | null;
    stars: number;
    forks: number;
    open_issues: number;
    default_branch: string;
    visibility: string;
    clone_url: string;
    html_url: string;
  };
  local_path?: string;
  connected_repository_id?: string | null;
  status?: string;
  stage?: string | null;
  progress_pct?: number;
  message?: string;
}

export interface ConnectedRepositoryData {
  id: string;
  github_repo_id: number;
  name: string;
  full_name: string;
  description: string | null;
  language: string | null;
  stars: number;
  forks: number;
  is_private: boolean;
  default_branch: string;
  html_url: string;
  updated_at_github: string | null;
  connected_at: string;
  is_active: boolean;
  status?: string;
  stage?: string | null;
  progress_pct?: number;
  error_message?: string | null;
}

export interface RepositoryStatusData {
  repository_id: string;
  github_repo_id: number | null;
  name: string;
  full_name: string;
  status: "connected" | "indexing" | "ready" | "failed" | string;
  stage: string | null;
  progress_pct: number;
  error_message: string | null;
  indexing_started_at: string | null;
  indexing_completed_at: string | null;
  is_active: boolean;
}

export async function connectRepository(
  user: AuthUser,
  payload: ConnectRepositoryPayload,
  githubAccessToken?: string,
): Promise<AnalyzeRepositoryResponse> {
  return backendFetch<AnalyzeRepositoryResponse>({
    method: "POST",
    path: "/repositories/public?background=true",
    user,
    body: payload,
    githubAccessToken,
  });
}

export async function getUserRepositories(
  user: AuthUser,
): Promise<ConnectedRepositoryData[]> {
  return backendFetch<ConnectedRepositoryData[]>({
    method: "GET",
    path: "/repositories/user",
    user,
  });
}

export async function selectActiveRepository(
  user: AuthUser,
  repositoryId: string,
): Promise<ConnectedRepositoryData> {
  return backendFetch<ConnectedRepositoryData>({
    method: "POST",
    path: `/repositories/${repositoryId}/select`,
    user,
  });
}

export async function disconnectRepositoryById(
  user: AuthUser,
  repositoryId: string,
): Promise<{ success: boolean; message: string }> {
  return backendFetch<{ success: boolean; message: string }>({
    method: "DELETE",
    path: `/repositories/${repositoryId}`,
    user,
  });
}

export async function getCurrentRepositoryStatus(
  user: AuthUser,
): Promise<RepositoryStatusData> {
  return backendFetch<RepositoryStatusData>({
    method: "GET",
    path: "/repositories/current/status",
    user,
  });
}

export async function getRepositoryStatus(
  user: AuthUser,
  repositoryId: string,
): Promise<RepositoryStatusData> {
  return backendFetch<RepositoryStatusData>({
    method: "GET",
    path: `/repositories/${repositoryId}/status`,
    user,
  });
}
