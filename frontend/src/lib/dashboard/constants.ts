
import type { LucideIcon } from "lucide-react";

import {
  Braces,
  Code2,
  Files,
  GitBranch,
  LayoutDashboard,
  MessageSquareText,
  Network,
  Settings,
} from "lucide-react";

export interface DashboardNavItem {
  label: string;
  href: string;
  icon: LucideIcon;
  disabled?: boolean;
}

export const DASHBOARD_NAV_ITEMS: DashboardNavItem[] = [
  {
    label: "Overview",
    href: "/dashboard",
    icon: LayoutDashboard,
  },
  {
    label: "Repositories",
    href: "/dashboard#repositories",
    icon: GitBranch,
  },
  {
    label: "Architecture",
    href: "/dashboard/architecture",
    icon: Network,
  },
  {
    label: "AI Chat",
    href: "/dashboard/ai-chat",
    icon: MessageSquareText,
  },
  {
    label: "Settings",
    href: "/dashboard#settings",
    icon: Settings,
    disabled: true,
  },
];

export interface StatDefinition {
  id: string;
  label: string;
  icon: LucideIcon;
  emptyValue: string;
  emptyHint: string;
}

export const REPO_STAT_DEFINITIONS: StatDefinition[] = [
  {
    id: "filesMapped",
    label: "Files mapped",
    icon: Files,
    emptyValue: "—",
    emptyHint: "Connect a repository to begin",
  },
  {
    id: "codeRelationships",
    label: "Code relationships",
    icon: Network,
    emptyValue: "—",
    emptyHint: "Connect a repository to begin",
  },
  {
    id: "functionsDetected",
    label: "Functions detected",
    icon: Code2,
    emptyValue: "—",
    emptyHint: "Connect a repository to begin",
  },
  {
    id: "classesDetected",
    label: "Classes detected",
    icon: Braces,
    emptyValue: "—",
    emptyHint: "Connect a repository to begin",
  },
];

export const AI_CHAT_DISABLED_MESSAGE =
  "Connect a GitHub repository to unlock AI-powered analysis and chat.";

export const RECENT_ACTIVITY_EMPTY_MESSAGE =
  "Repository analysis and activity will appear here once a repository is connected.";

export const RECENT_REPOS_EMPTY_MESSAGE =
  "No repositories connected yet. Link a GitHub repository to explore your codebase.";
