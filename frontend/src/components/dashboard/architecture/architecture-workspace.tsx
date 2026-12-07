"use client";

import React, { useEffect, useState } from "react";
import {
  Layers,
  Network,
  Boxes,
  Server,
  Database,
  ShieldCheck,
  Workflow,
  Flame,
  FileText,
  RotateCw,
  Play,
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Lock,
  Unlock,
} from "lucide-react";

import type { AuthUser } from "@/auth/types";
import type { ConnectedRepository } from "@/lib/dashboard/types";
import {
  getArchitectureStatusAction,
  triggerArchitectureAnalysisAction,
} from "@/lib/architecture/actions";
import type { ArchitectureStatusResponse } from "@/lib/api/architecture";

import { OverviewTab } from "./tabs/overview-tab";
import { DependencyGraphTab } from "./tabs/dependency-graph-tab";
import { ModuleExplorerTab } from "./tabs/module-explorer-tab";
import { ApiExplorerTab } from "./tabs/api-explorer-tab";
import { DatabaseExplorerTab } from "./tabs/database-explorer-tab";
import { AuthExplorerTab } from "./tabs/auth-explorer-tab";
import { ExecutionFlowTab } from "./tabs/execution-flow-tab";
import { ImpactAnalysisTab } from "./tabs/impact-analysis-tab";
import { TechDocsTab } from "./tabs/tech-docs-tab";

interface ArchitectureWorkspaceProps {
  repo: ConnectedRepository;
  user?: AuthUser;
}

type TabType =
  | "overview"
  | "dependencies"
  | "modules"
  | "apis"
  | "database"
  | "auth"
  | "execution"
  | "impact"
  | "docs";

const TABS: Array<{ id: TabType; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "overview", label: "Overview", icon: Network },
  { id: "dependencies", label: "Dependency Graph", icon: Layers },
  { id: "modules", label: "Modules & Symbols", icon: Boxes },
  { id: "apis", label: "API Endpoints", icon: Server },
  { id: "database", label: "Database Schema", icon: Database },
  { id: "auth", label: "Auth & Security", icon: ShieldCheck },
  { id: "execution", label: "Execution & Data Flow", icon: Workflow },
  { id: "impact", label: "Impact Analysis", icon: Flame },
  { id: "docs", label: "Technical Docs", icon: FileText },
];

export function ArchitectureWorkspace({ repo }: ArchitectureWorkspaceProps) {
  const [activeTab, setActiveTab] = useState<TabType>("overview");
  const [status, setStatus] = useState<ArchitectureStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [successMessage, setSuccessMessage] = useState<string | null>(null);

  // Load status
  const loadStatus = async () => {
    setLoading(true);
    setErrorMessage(null);
    try {
      const res = await getArchitectureStatusAction(repo.id);
      if (res.success) {
        setStatus(res.data);
      } else {
        setErrorMessage(res.error);
      }
    } catch {
      setErrorMessage("Failed to load architecture status.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStatus();
  }, [repo.id]);

  // Trigger analysis handler
  const handleTriggerAnalysis = async () => {
    if (isAnalyzing) return;
    setIsAnalyzing(true);
    setErrorMessage(null);
    setSuccessMessage(null);
    try {
      const res = await triggerArchitectureAnalysisAction(repo.id);
      if (res.success) {
        setSuccessMessage(
          `Analysis completed successfully in ${(res.data.duration_ms / 1000).toFixed(1)}s. Discovered ${res.data.total_nodes} nodes and ${res.data.total_edges} dependencies.`
        );
        await loadStatus();
      } else {
        setErrorMessage(res.error);
      }
    } catch {
      setErrorMessage("Architecture analysis failed.");
    } finally {
      setIsAnalyzing(false);
    }
  };

  const isAnalyzed = status?.status === "active";

  return (
    <div className="space-y-6">
      {/* Top Repository Context & Header */}
      <div className="rounded-2xl border border-[#DEDCD1] bg-[#FFFEFA] p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2.5">
              <span className="flex size-8 items-center justify-center rounded-lg bg-[#52634D] text-xs font-bold text-white shadow-xs">
                AI
              </span>
              <h2 className="text-xl font-bold tracking-tight text-[#303A32]">
                {repo.fullName || repo.name}
              </h2>
              <span className="inline-flex items-center gap-1 rounded-md bg-[#ECEAE2] px-2 py-0.5 text-xs font-medium text-[#465342]">
                {repo.isPrivate ? (
                  <>
                    <Lock className="size-3 text-[#B45309]" />
                    <span>Private</span>
                  </>
                ) : (
                  <>
                    <Unlock className="size-3 text-[#52634D]" />
                    <span>Public</span>
                  </>
                )}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs text-[#777B72]">
              {repo.defaultBranch && (
                <span className="flex items-center gap-1 font-mono">
                  <GitBranch className="size-3.5 text-[#52634D]" />
                  {repo.defaultBranch}
                </span>
              )}
              {repo.language && (
                <span className="rounded bg-[#FAF9F5] px-1.5 py-0.5 font-medium text-[#303A32]">
                  {repo.language}
                </span>
              )}
              <span className="text-[#DEDCD1]">&bull;</span>
              <span>Architecture Intelligence Workspace</span>
            </div>
          </div>

          {/* Trigger Button & Status Badge */}
          <div className="flex items-center gap-3">
            {status && (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                  isAnalyzed
                    ? "bg-[#DCFCE7] text-[#166534]"
                    : isAnalyzing
                    ? "bg-[#FEF3C7] text-[#92400E]"
                    : "bg-[#F4F2E9] text-[#777B72]"
                }`}
              >
                {isAnalyzed ? (
                  <>
                    <CheckCircle2 className="size-3.5" />
                    <span>Analyzed</span>
                  </>
                ) : isAnalyzing ? (
                  <>
                    <RotateCw className="size-3.5 animate-spin" />
                    <span>Analyzing...</span>
                  </>
                ) : (
                  <>
                    <span className="size-2 rounded-full bg-[#92958A]" />
                    <span>Not Analyzed</span>
                  </>
                )}
              </span>
            )}

            <button
              onClick={handleTriggerAnalysis}
              disabled={isAnalyzing}
              className="flex items-center gap-2 rounded-xl bg-[#52634D] px-4 py-2.5 text-xs font-semibold text-white shadow-xs transition-all hover:bg-[#43523e] active:scale-95 disabled:opacity-50"
            >
              {isAnalyzing ? (
                <>
                  <RotateCw className="size-3.5 animate-spin" />
                  <span>Analyzing Codebase...</span>
                </>
              ) : (
                <>
                  <Play className="size-3.5 fill-current" />
                  <span>{isAnalyzed ? "Re-run Analysis" : "Analyze Repository"}</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Success Banner */}
        {successMessage && (
          <div className="mt-4 flex items-center justify-between rounded-xl border border-[#A7F3D0] bg-[#ECFDF5] p-3 text-xs text-[#065F46]">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="size-4 text-[#10B981]" />
              <span>{successMessage}</span>
            </div>
            <button onClick={() => setSuccessMessage(null)} className="font-bold text-[#065F46] hover:underline">
              Dismiss
            </button>
          </div>
        )}

        {/* Error Banner */}
        {errorMessage && (
          <div className="mt-4 flex items-center justify-between rounded-xl border border-[#FECACA] bg-[#FEF2F2] p-3 text-xs text-[#991B1B]">
            <div className="flex items-center gap-2">
              <AlertTriangle className="size-4 text-[#DC2626]" />
              <span>{errorMessage}</span>
            </div>
            <button onClick={() => setErrorMessage(null)} className="font-bold text-[#991B1B] hover:underline">
              Dismiss
            </button>
          </div>
        )}
      </div>

      {/* Navigation Sub-Tabs Bar */}
      <div className="flex items-center overflow-x-auto border-b border-[#DEDCD1] pb-px">
        <nav className="flex space-x-1">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex shrink-0 items-center gap-2 border-b-2 px-4 py-3 text-xs font-semibold transition-all ${
                  isActive
                    ? "border-[#52634D] text-[#52634D]"
                    : "border-transparent text-[#777B72] hover:border-[#DEDCD1] hover:text-[#303A32]"
                }`}
              >
                <Icon className="size-4" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Active Tab Panel */}
      <div>
        {loading ? (
          <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-2xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
            <RotateCw className="size-8 animate-spin text-[#52634D]" />
            <p className="text-sm font-medium text-[#303A32]">Loading architecture metadata...</p>
          </div>
        ) : !status ? (
          <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-2xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
            <AlertTriangle className="size-8 text-[#B94D43]" />
            <p className="text-sm font-semibold text-[#303A32]">Unable to fetch repository status</p>
          </div>
        ) : (
          <>
            {activeTab === "overview" && (
              <OverviewTab
                repositoryId={repo.id}
                status={status}
                onNavigateTab={(tab) => setActiveTab(tab as TabType)}
                onTriggerAnalysis={handleTriggerAnalysis}
                isAnalyzing={isAnalyzing}
              />
            )}

            {activeTab === "dependencies" && (
              <DependencyGraphTab repositoryId={repo.id} />
            )}

            {activeTab === "modules" && (
              <ModuleExplorerTab repositoryId={repo.id} />
            )}

            {activeTab === "apis" && (
              <ApiExplorerTab repositoryId={repo.id} />
            )}

            {activeTab === "database" && (
              <DatabaseExplorerTab repositoryId={repo.id} />
            )}

            {activeTab === "auth" && (
              <AuthExplorerTab repositoryId={repo.id} />
            )}

            {activeTab === "execution" && (
              <ExecutionFlowTab repositoryId={repo.id} />
            )}

            {activeTab === "impact" && (
              <ImpactAnalysisTab repositoryId={repo.id} />
            )}

            {activeTab === "docs" && (
              <TechDocsTab
                repositoryId={repo.id}
                repositoryName={repo.fullName || repo.name}
                status={status}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}
