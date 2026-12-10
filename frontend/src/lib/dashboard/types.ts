
/** Dashboard types for repository connection. */

export interface ConnectedRepository {
  id: string;
  name: string;
  fullName: string;
  owner: string;
  description: string | null;
  language: string | null;
  stars: number;
  forks: number;
  defaultBranch: string;
  updatedAt: string;
  isPrivate: boolean;
  htmlUrl: string;
  connectedAt?: string;
  status?: string;
  stage?: string | null;
  progressPct?: number;
  errorMessage?: string | null;
  indexingStartedAt?: string | null;
  indexingCompletedAt?: string | null;
}

export interface RepositoryStats {
  filesMapped: number | null;
  codeRelationships: number | null;
  functionsDetected: number | null;
  classesDetected: number | null;

  // Retained for compatibility
  commitsAnalyzed: number | null;
  pullRequests: number | null;
  activeBranches: number | null;
}

export interface ActivityEvent {
  id: string;
  type: "commit" | "pull_request" | "branch" | "analysis";
  title: string;
  description: string;
  repository: string;
  timestamp: string;
}

export interface DashboardData {
  connectedRepository: ConnectedRepository | null;
  stats: RepositoryStats;
  recentActivity: ActivityEvent[];
  hasConnectedRepository: boolean;
}

export const EMPTY_REPOSITORY_STATS: RepositoryStats = {
  filesMapped: null,
  codeRelationships: null,
  functionsDetected: null,
  classesDetected: null,

  commitsAnalyzed: null,
  pullRequests: null,
  activeBranches: null,
};

export const EMPTY_DASHBOARD_DATA: DashboardData = {
  connectedRepository: null,
  stats: { ...EMPTY_REPOSITORY_STATS },
  recentActivity: [],
  hasConnectedRepository: false,
};

export function buildDashboardData(
  connectedRepository: ConnectedRepository | null,
  stats: Partial<RepositoryStats> = {},
): DashboardData {
  return {
    connectedRepository,
    stats: {
      ...EMPTY_REPOSITORY_STATS,
      ...stats,
    },
    recentActivity: [],
    hasConnectedRepository: connectedRepository !== null,
  };
}
