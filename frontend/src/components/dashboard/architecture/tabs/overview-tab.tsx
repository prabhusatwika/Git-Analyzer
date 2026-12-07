"use client";

import React, { useEffect, useState } from "react";
import {
  Network,
  Database,
  ShieldCheck,
  Workflow,
  Flame,
  Clock,
  GitCommitHorizontal,
  CheckCircle2,
  FileCode2,
  Server,
  Play,
  RotateCw,
} from "lucide-react";

import {
  getApiSummaryAction,
  getDatabaseOverviewAction,
  getAuthOverviewAction,
  getExecutionOverviewAction,
  getImpactSummaryAction,
} from "@/lib/architecture/actions";
import type {
  ArchitectureStatusResponse,
  ApiSummaryResponse,
  DatabaseOverviewResponse,
  AuthOverviewResponse,
  ExecutionFlowOverviewResponse,
  ImpactSummaryResponse,
} from "@/lib/api/architecture";

interface OverviewTabProps {
  repositoryId: string;
  status: ArchitectureStatusResponse;
  onNavigateTab: (tabId: string) => void;
  onTriggerAnalysis: () => void;
  isAnalyzing: boolean;
}

export function OverviewTab({
  repositoryId,
  status,
  onNavigateTab,
  onTriggerAnalysis,
  isAnalyzing,
}: OverviewTabProps) {
  const [apiSummary, setApiSummary] = useState<ApiSummaryResponse | null>(null);
  const [dbOverview, setDbOverview] = useState<DatabaseOverviewResponse | null>(null);
  const [authOverview, setAuthOverview] = useState<AuthOverviewResponse | null>(null);
  const [execOverview, setExecOverview] = useState<ExecutionFlowOverviewResponse | null>(null);
  const [impactSummary, setImpactSummary] = useState<ImpactSummaryResponse | null>(null);

  useEffect(() => {
    let isMounted = true;
    async function loadSummaries() {
      if (status.status !== "active") {
        return;
      }
      try {
        const [apiRes, dbRes, authRes, execRes, impactRes] = await Promise.all([
          getApiSummaryAction(repositoryId),
          getDatabaseOverviewAction(repositoryId),
          getAuthOverviewAction(repositoryId),
          getExecutionOverviewAction(repositoryId),
          getImpactSummaryAction(repositoryId),
        ]);

        if (!isMounted) return;

        if (apiRes.success) setApiSummary(apiRes.data);
        if (dbRes.success) setDbOverview(dbRes.data);
        if (authRes.success) setAuthOverview(authRes.data);
        if (execRes.success) setExecOverview(execRes.data);
        if (impactRes.success) setImpactSummary(impactRes.data);
      } catch (err) {
        console.error("Error loading architecture summaries:", err);
      }
    }
    loadSummaries();
    return () => {
      isMounted = false;
    };
  }, [repositoryId, status.status]);

  const isNotAnalyzed = status.status === "not_analyzed" || !status.active_graph_id;

  if (isNotAnalyzed) {
    return (
      <div className="flex min-h-[460px] flex-col items-center justify-center rounded-2xl border-2 border-dashed border-[#DEDCD1] bg-[#FFFEFA] p-10 text-center">
        <div className="mb-4 flex size-16 items-center justify-center rounded-2xl bg-[#E5EBCF] text-[#52634D] shadow-sm">
          <Network className="size-8" />
        </div>
        <h3 className="text-xl font-bold tracking-tight text-[#303A32]">Repository Architecture Not Analyzed</h3>
        <p className="mt-2 max-w-lg text-sm text-[#777B72]">
          Run a comprehensive, deterministic architecture extraction to discover dependency graphs, declarations, REST APIs, database schemas, authentication flows, data flows, and cross-file blast radii.
        </p>
        <button
          onClick={onTriggerAnalysis}
          disabled={isAnalyzing}
          className="mt-6 flex items-center gap-2 rounded-xl bg-[#52634D] px-6 py-3 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#43523e] active:scale-95 disabled:opacity-50"
        >
          {isAnalyzing ? (
            <>
              <RotateCw className="size-4 animate-spin" />
              <span>Analyzing Architecture...</span>
            </>
          ) : (
            <>
              <Play className="size-4 fill-current" />
              <span>Initiate Architecture Analysis</span>
            </>
          )}
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Top Banner / Analysis Status Card */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
        <div className="flex items-center gap-4">
          <div className="flex size-12 items-center justify-center rounded-xl bg-[#E5EBCF] text-[#52634D]">
            <Network className="size-6" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-base font-semibold text-[#303A32]">Active Architecture Graph</h3>
              <span className="inline-flex items-center gap-1 rounded-full bg-[#DCFCE7] px-2.5 py-0.5 text-xs font-semibold text-[#166534]">
                <CheckCircle2 className="size-3" />
                Active
              </span>
            </div>
            <div className="mt-1 flex flex-wrap items-center gap-4 text-xs text-[#777B72]">
              {status.commit_hash && (
                <span className="flex items-center gap-1 font-mono">
                  <GitCommitHorizontal className="size-3.5 text-[#52634D]" />
                  {status.commit_hash.substring(0, 8)}
                </span>
              )}
              {status.last_analyzed && (
                <span className="flex items-center gap-1">
                  <Clock className="size-3.5 text-[#52634D]" />
                  {new Date(status.last_analyzed).toLocaleString()}
                </span>
              )}
              {status.schema_version && (
                <span className="rounded bg-[#ECEAE2] px-1.5 py-0.5 text-[10px] font-medium text-[#465342]">
                  v{status.schema_version}
                </span>
              )}
            </div>
          </div>
        </div>

        <button
          onClick={onTriggerAnalysis}
          disabled={isAnalyzing}
          className="flex items-center gap-2 rounded-lg border border-[#DEDCD1] bg-[#F4F2E9] px-4 py-2 text-xs font-semibold text-[#52634D] hover:bg-[#E8E8DC] active:scale-95 disabled:opacity-50"
        >
          <RotateCw className={`size-3.5 ${isAnalyzing ? "animate-spin" : ""}`} />
          <span>{isAnalyzing ? "Re-analyzing..." : "Re-analyze Architecture"}</span>
        </button>
      </div>

      {/* Metric Cards Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {/* Source Files & Nodes */}
        <div
          onClick={() => onNavigateTab("dependencies")}
          className="group cursor-pointer rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs transition-all hover:border-[#52634D] hover:shadow-md"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#777B72]">Source Files</span>
            <FileCode2 className="size-5 text-[#3B82F6] transition-transform group-hover:scale-110" />
          </div>
          <p className="mt-3 text-2xl font-bold tracking-tight text-[#303A32]">{status.total_nodes}</p>
          <p className="mt-1 text-xs text-[#777B72]">
            {status.total_edges} dependencies identified
          </p>
        </div>

        {/* REST API Endpoints */}
        <div
          onClick={() => onNavigateTab("apis")}
          className="group cursor-pointer rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs transition-all hover:border-[#52634D] hover:shadow-md"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#777B72]">API Endpoints</span>
            <Server className="size-5 text-[#10B981] transition-transform group-hover:scale-110" />
          </div>
          <p className="mt-3 text-2xl font-bold tracking-tight text-[#303A32]">
            {apiSummary?.total_endpoints ?? "—"}
          </p>
          <p className="mt-1 text-xs text-[#777B72]">
            {apiSummary?.frameworks?.length ? apiSummary.frameworks.join(", ") : "Multi-framework discovery"}
          </p>
        </div>

        {/* Database Entities */}
        <div
          onClick={() => onNavigateTab("database")}
          className="group cursor-pointer rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs transition-all hover:border-[#52634D] hover:shadow-md"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#777B72]">Database Models</span>
            <Database className="size-5 text-[#8B5CF6] transition-transform group-hover:scale-110" />
          </div>
          <p className="mt-3 text-2xl font-bold tracking-tight text-[#303A32]">
            {dbOverview?.total_models ?? "—"}
          </p>
          <p className="mt-1 text-xs text-[#777B72]">
            {dbOverview?.total_relationships ?? 0} ER relationships, {dbOverview?.total_migrations ?? 0} migrations
          </p>
        </div>

        {/* Auth Posture */}
        <div
          onClick={() => onNavigateTab("auth")}
          className="group cursor-pointer rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs transition-all hover:border-[#52634D] hover:shadow-md"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#777B72]">Auth & Security</span>
            <ShieldCheck className="size-5 text-[#F59E0B] transition-transform group-hover:scale-110" />
          </div>
          <p className="mt-3 text-2xl font-bold tracking-tight text-[#303A32]">
            {authOverview?.protected_routes ?? "—"} Protected
          </p>
          <p className="mt-1 text-xs text-[#777B72]">
            {authOverview?.total_providers ?? 0} providers, {authOverview?.total_findings ?? 0} security diagnostics
          </p>
        </div>
      </div>

      {/* Subsystems Deep-Dive Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Execution Flow & Data Flow Highlights */}
        <div
          onClick={() => onNavigateTab("execution")}
          className="group cursor-pointer rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-6 shadow-xs transition-all hover:border-[#52634D]"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <Workflow className="size-5 text-[#52634D]" />
              <h4 className="font-semibold text-[#303A32]">Execution Flow & Call Graph</h4>
            </div>
            <span className="text-xs font-medium text-[#52634D] group-hover:underline">Explore &rarr;</span>
          </div>

          <p className="mt-2 text-xs text-[#777B72]">
            Synthesized entry points, function call graphs, and source-to-sink data flow traces.
          </p>

          <div className="mt-4 grid grid-cols-3 gap-3">
            <div className="rounded-lg bg-[#FAF9F5] p-3 text-center">
              <span className="text-[11px] text-[#777B72]">Entry Points</span>
              <p className="mt-1 text-lg font-bold text-[#303A32]">{execOverview?.total_entry_points ?? "—"}</p>
            </div>
            <div className="rounded-lg bg-[#FAF9F5] p-3 text-center">
              <span className="text-[11px] text-[#777B72]">Call Edges</span>
              <p className="mt-1 text-lg font-bold text-[#303A32]">{execOverview?.total_call_edges ?? "—"}</p>
            </div>
            <div className="rounded-lg bg-[#FAF9F5] p-3 text-center">
              <span className="text-[11px] text-[#777B72]">Sensitive Flows</span>
              <p className="mt-1 text-lg font-bold text-[#EF4444]">{execOverview?.sensitive_flows_count ?? 0}</p>
            </div>
          </div>
        </div>

        {/* Cross-File Impact & Blast Radius Highlights */}
        <div
          onClick={() => onNavigateTab("impact")}
          className="group cursor-pointer rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-6 shadow-xs transition-all hover:border-[#52634D]"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <Flame className="size-5 text-[#EF4444]" />
              <h4 className="font-semibold text-[#303A32]">Cross-File Impact & Blast Radius</h4>
            </div>
            <span className="text-xs font-medium text-[#52634D] group-hover:underline">Analyze &rarr;</span>
          </div>

          <p className="mt-2 text-xs text-[#777B72]">
            Predict the blast radius of code edits across modules, declarations, APIs, and models.
          </p>

          <div className="mt-4 grid grid-cols-3 gap-3">
            <div className="rounded-lg bg-[#FAF9F5] p-3 text-center">
              <span className="text-[11px] text-[#777B72]">Max Fan-In</span>
              <p className="mt-1 text-lg font-bold text-[#303A32]">{impactSummary?.max_fan_in ?? "—"}</p>
            </div>
            <div className="rounded-lg bg-[#FAF9F5] p-3 text-center">
              <span className="text-[11px] text-[#777B72]">Avg Fan-In</span>
              <p className="mt-1 text-lg font-bold text-[#303A32]">{impactSummary?.avg_fan_in ? impactSummary.avg_fan_in.toFixed(1) : "—"}</p>
            </div>
            <div className="rounded-lg bg-[#FAF9F5] p-3 text-center">
              <span className="text-[11px] text-[#777B72]">Circular Files</span>
              <p className="mt-1 text-lg font-bold text-[#B45309]">{impactSummary?.circular_dependency_files_count ?? 0}</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
