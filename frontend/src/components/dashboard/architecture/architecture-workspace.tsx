"use client";

import React, { useEffect, useState } from "react";
import {
  Layers,
  Network,
  Boxes,
  Server,
  Database,
  ShieldCheck,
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
  | "auth";

const TABS: Array<{ id: TabType; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "dependencies", label: "Dependency Graph", icon: Layers },
  { id: "modules", label: "Modules & Symbols", icon: Boxes },
  { id: "apis", label: "API Endpoints", icon: Server },
  { id: "database", label: "Database Schema", icon: Database },
  { id: "auth", label: "Auth & Security", icon: ShieldCheck },
  { id: "overview", label: "Overview", icon: Network },
];

export function ArchitectureWorkspace({ repo }: ArchitectureWorkspaceProps) {
  const [activeTab, setActiveTab] = useState<TabType>("dependencies");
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
    <div className="min-w-0 space-y-5">
      {/* Top Repository Context & Header */}
      <div className="relative isolate overflow-hidden rounded-[26px] border border-[#82977A]/60 bg-gradient-to-br from-[#304831] via-[#4B6547] to-[#71866A] p-5 shadow-[0_14px_36px_rgba(48,72,49,0.19)] backdrop-blur-xl sm:p-6">
        <div aria-hidden="true" className="pointer-events-none absolute -right-16 -top-32 size-80 rounded-full bg-[#D5E8C4]/25 blur-[90px]" />
        <div aria-hidden="true" className="pointer-events-none absolute -bottom-32 left-0 size-72 rounded-full bg-[#B9CBAE]/20 blur-[80px]" />
        <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/70 to-transparent" />
        <div className="relative flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-0 space-y-2">
            <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#DCE8D4]">Architecture intelligence</p>
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="flex size-11 shrink-0 items-center justify-center rounded-xl border border-white/30 bg-white/15 text-white shadow-md backdrop-blur-xl">
                <Network className="size-6" strokeWidth={1.7} />
              </span>
              <h2 className="min-w-0 break-all text-xl font-bold tracking-tight text-[#FFFEF6] sm:text-2xl">
                {repo.fullName || repo.name}
              </h2>
              <span className="inline-flex items-center gap-1 rounded-full border border-white/25 bg-white/15 px-2.5 py-1 text-xs font-semibold text-[#F5F8EF]">
                {repo.isPrivate ? (
                  <>
                    <Lock className="size-3 text-[#F0D9B2]" />
                    <span>Private</span>
                  </>
                ) : (
                  <>
                    <Unlock className="size-3 text-[#DCE8D4]" />
                    <span>Public</span>
                  </>
                )}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs font-medium text-[#E1EBD9]">
              {repo.defaultBranch && (
                <span className="flex items-center gap-1 font-mono">
                  <GitBranch className="size-3.5 text-[#DCE8D4]" />
                  {repo.defaultBranch}
                </span>
              )}
              {repo.language && (
                <span className="rounded-md border border-white/20 bg-white/10 px-2 py-1 font-medium text-[#F5F8EF]">
                  {repo.language}
                </span>
              )}
            </div>
          </div>

          {/* Trigger Button & Status Badge */}
          <div className="flex flex-wrap items-center gap-3">
            {(status || isAnalyzing) && (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                  isAnalyzing
                    ? "bg-[#F0DFC0] text-[#745522]"
                    : isAnalyzed
                    ? "bg-[#DCE9CE] text-[#354C36]"
                    : "bg-[#F4F2E9] text-[#777B72]"
                }`}
              >
                {isAnalyzing ? (
                  <>
                    <RotateCw className="size-3.5 animate-spin" />
                    <span>Analyzing...</span>
                  </>
                ) : isAnalyzed ? (
                  <>
                    <CheckCircle2 className="size-3.5" />
                    <span>Analyzed</span>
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
              type="button"
              onClick={handleTriggerAnalysis}
              disabled={isAnalyzing}
              className="flex items-center gap-2 rounded-xl border border-white/40 bg-[#E5EDDE] px-4 py-2.5 text-xs font-bold text-[#304831] shadow-md transition-all duration-300 hover:bg-[#F5F8EF] motion-safe:hover:-translate-y-0.5 active:scale-95 disabled:opacity-50"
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
          <div className="relative mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#A7F3D0] bg-[#ECFDF5] p-3 text-xs text-[#065F46]">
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
          <div className="relative mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#FECACA] bg-[#FEF2F2] p-3 text-xs text-[#991B1B]">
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
      <div className="rounded-[20px] border border-white/90 bg-white/55 p-2 shadow-[0_6px_22px_rgba(65,88,58,0.08)] backdrop-blur-2xl">
        <nav aria-label="Architecture sections" className="grid grid-cols-2 gap-2 sm:grid-cols-3 2xl:grid-cols-6">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                 aria-pressed={isActive}
                 onClick={() => setActiveTab(tab.id)}
                className={`flex min-w-0 items-center justify-center gap-2 rounded-xl border px-2 py-3 text-center text-xs font-semibold transition-all duration-300 ${
                  isActive
                    ? "border-[#526B50]/30 bg-gradient-to-br from-[#71866A] to-[#304831] text-white shadow-[0_5px_14px_rgba(48,72,49,0.20)]"
                    : "border-transparent bg-white/25 text-[#526B50] hover:border-[#C7D6BE] hover:bg-[#E5EDDE]/80 hover:text-[#304831]"
                }`}
              >
                <Icon className="size-4 shrink-0" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Active Tab Panel */}
      <div className="architecture-filter-scope min-w-0">
        <style jsx global>{`
          .architecture-filter-scope input[type="text"],
          .architecture-filter-scope input[type="search"] {
            background: #FFFEFA !important;
            border: 1.5px solid #71866A !important;
            border-radius: 10px !important;
            color: #304831 !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            min-height: 40px;
            box-shadow: 0 2px 5px rgba(48, 72, 49, 0.09);
          }
          .architecture-filter-scope input::placeholder {
            color: #52634D !important;
            opacity: 1 !important;
          }
          .architecture-filter-scope select {
            background-color: #40583E !important;
            color: #FFFFFF !important;
            border: 1.5px solid #304831 !important;
            border-radius: 10px !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            min-height: 40px;
            max-width: 100%;
            color-scheme: dark;
            cursor: pointer;
            box-shadow: 0 2px 5px rgba(48, 72, 49, 0.15);
          }
          .architecture-filter-scope select option {
            background-color: #40583E;
            color: #FFFFFF;
          }
          .architecture-filter-scope input[type="text"]:focus,
          .architecture-filter-scope input[type="search"]:focus,
          .architecture-filter-scope select:focus {
            outline: 2px solid #526B50 !important;
            outline-offset: 2px;
          }
          .architecture-filter-scope .relative:has(> input[type="text"]) > svg,
          .architecture-filter-scope .relative:has(> input[type="search"]) > svg {
            color: #40583E !important;
            width: 16px;
            height: 16px;
            pointer-events: none;
          }
        `}</style>
        {loading ? (
          <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-[24px] border border-[#C7D6BE] bg-white/65 p-8 text-center shadow-sm backdrop-blur-xl">
            <RotateCw className="size-8 animate-spin text-[#526B50]" />
            <p className="text-sm font-medium text-[#304831]">Loading architecture metadata...</p>
          </div>
        ) : !status ? (
          <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-[24px] border border-[#C7D6BE] bg-white/65 p-8 text-center shadow-sm backdrop-blur-xl">
            <AlertTriangle className="size-8 text-[#B94D43]" />
            <p className="text-sm font-semibold text-[#304831]">Unable to fetch repository status</p>
          </div>
        ) : (
          <>
            {activeTab === "overview" && (
              <OverviewTab
                repositoryId={repo.id}
                status={status}
                onNavigateTab={(tab) => {
                  const target = TABS.find((item) => item.id === tab);
                  if (target) setActiveTab(target.id);
                }}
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



          </>
        )}
      </div>
    </div>
  );
}