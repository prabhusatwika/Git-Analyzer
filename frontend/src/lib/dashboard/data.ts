import { cache } from "react";

import { requireAuth } from "@/lib/auth/session";
import { backendFetch } from "@/lib/api/client";
import {
  buildDashboardData,
  type ConnectedRepository,
} from "@/lib/dashboard/types";

interface CurrentRepositoryResponse {
  id?: string;
  github_id: number;
  name: string;
  full_name: string;
  owner: string;
  description: string | null;
  language: string | null;
  stars: number;
  forks: number;
  default_branch: string;
  visibility: string;
  html_url: string;
  updated_at?: string | null;
  is_active?: boolean;
  status?: string;
  stage?: string | null;
  progress_pct?: number;
  error_message?: string | null;
  indexing_started_at?: string | null;
  indexing_completed_at?: string | null;
}

export const getDashboardData = cache(async function getDashboardData() {
  const user = await requireAuth();

  try {
    const repo = await backendFetch<CurrentRepositoryResponse>({
      method: "GET",
      path: "/repositories/current",
      user,
    });

    if (!repo) {
      return buildDashboardData(null);
    }

    const connectedRepository: ConnectedRepository = {
      id: repo.id ?? String(repo.github_id),
      name: repo.name,
      fullName: repo.full_name,
      owner: repo.owner,
      description: repo.description,
      language: repo.language,
      stars: repo.stars,
      forks: repo.forks,
      defaultBranch: repo.default_branch,
      updatedAt: repo.updated_at ?? "",
      isPrivate: repo.visibility === "private",
      htmlUrl: repo.html_url,
      connectedAt: new Date().toISOString(),
      status: repo.status ?? "connected",
      stage: repo.stage ?? "connected",
      progressPct: repo.progress_pct ?? 0,
      errorMessage: repo.error_message ?? null,
      indexingStartedAt: repo.indexing_started_at ?? null,
      indexingCompletedAt: repo.indexing_completed_at ?? null,
    };

    return buildDashboardData(connectedRepository);
  } catch (error) {
    console.error("Failed to load current repository:", error);
    return buildDashboardData(null);
  }
});
