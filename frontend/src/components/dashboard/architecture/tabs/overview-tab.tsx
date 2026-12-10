"use client";

import React, { useEffect, useState } from "react";
import {
  Network,
  Boxes,
  ArrowUpRight,
  Database,
  ShieldCheck,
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
} from "@/lib/architecture/actions";
import type {
  ArchitectureStatusResponse,
  ApiSummaryResponse,
  DatabaseOverviewResponse,
  AuthOverviewResponse,
} from "@/lib/api/architecture";

function normalizeFrameworks(value: unknown): string[] {
  if (Array.isArray(value)) return value.filter((item): item is string => typeof item === "string" && item.trim().length > 0);
  if (typeof value === "string") return value.trim() ? [value.trim()] : [];
  if (value && typeof value === "object") return Object.keys(value);
  return [];
}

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
  useEffect(() => {
    let isMounted = true;
    setApiSummary(null);
    setDbOverview(null);
    setAuthOverview(null);
    if (status.status === "active") {
      void Promise.allSettled([
        getApiSummaryAction(repositoryId).then((res) => {
          if (isMounted && res.success) setApiSummary(res.data);
        }),
        getDatabaseOverviewAction(repositoryId).then((res) => {
          if (isMounted && res.success) setDbOverview(res.data);
        }),
        getAuthOverviewAction(repositoryId).then((res) => {
          if (isMounted && res.success) setAuthOverview(res.data);
        }),
      ]);
    }
    return () => { isMounted = false; };
  }, [repositoryId, status.status, status.active_graph_id, status.last_analyzed]);

  const isNotAnalyzed = status.status === "not_analyzed" || !status.active_graph_id;

  if (isNotAnalyzed) {
    return (
      <div className="flex min-h-[460px] flex-col items-center justify-center rounded-[28px] border border-white/90 bg-gradient-to-br from-[#FDFCF7] via-[#E4EDDC] to-[#C8DBB9] shadow-lg p-10 text-center">
        <div className="mb-4 flex size-16 items-center justify-center rounded-2xl bg-[#40583E] text-white shadow-sm">
          <Network className="size-8" />
        </div>
        <h3 className="text-xl font-bold tracking-tight text-[#303A32]">Repository Architecture Not Analyzed</h3>
        <p className="mt-2 max-w-lg text-sm text-[#777B72]">
          Run a comprehensive, deterministic architecture extraction to discover dependency graphs, declarations, REST APIs, database schemas, and authentication indicators.
        </p>
        <button
          onClick={onTriggerAnalysis}
          disabled={isAnalyzing}
          className="mt-6 flex items-center gap-2 rounded-xl bg-[#40583E] px-6 py-3 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#43523e] active:scale-95 disabled:opacity-50"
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

  const metrics = [
    { id: "dependencies", label: "Source Files", value: status.total_nodes, detail: `${status.total_edges ?? "—"} dependencies identified`, icon: FileCode2, surface: "from-[#F8FBF4] to-[#BCD2AE]" },
    { id: "apis", label: "API Endpoints", value: apiSummary?.total_endpoints, detail: apiSummary ? (normalizeFrameworks(apiSummary.frameworks).join(", ") || "No frameworks detected") : "Summary unavailable", icon: Server, surface: "from-[#FFFEFA] to-[#DCE8D4]" },
    { id: "database", label: "Database Models", value: dbOverview?.total_models, detail: dbOverview ? `${dbOverview.total_relationships} relationships · ${dbOverview.total_migrations} migrations` : "Summary unavailable", icon: Database, surface: "from-[#FFFEFA] to-[#E8DDC7]" },
    { id: "auth", label: "Protected Routes", value: authOverview?.protected_routes, detail: authOverview ? `${authOverview.total_providers} providers · ${authOverview.total_findings} findings` : "Summary unavailable", icon: ShieldCheck, surface: "from-[#EDF4E7] to-[#C8DBB9]" },
  ];

  return (
    <div className="space-y-6">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[#657B5D]">Architecture intelligence</p>
        <h2 className="mt-1 text-2xl font-bold tracking-tight text-[#304831]">Overview</h2>
        <p className="mt-1 text-sm text-[#526B50]">A consolidated view of your repository architecture.</p>
      </div>
      <div className="relative isolate overflow-hidden rounded-[26px] border border-[#82977A] bg-gradient-to-br from-[#304831] via-[#526B50] to-[#819477] p-6 text-white shadow-lg">
        <div aria-hidden="true" className="pointer-events-none absolute -right-12 -top-24 -z-10 size-64 rounded-full bg-white/15 blur-3xl" />
        <div className="flex flex-wrap items-center justify-between gap-5">
          <div className="flex min-w-0 items-start gap-4">
            <div className="flex size-14 shrink-0 items-center justify-center rounded-2xl border border-white/30 bg-white/15"><Network className="size-7" /></div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-lg font-bold">Architecture Graph</h3>
                <span className="inline-flex items-center gap-1 rounded-full bg-[#DCE8D4] px-3 py-1 text-xs font-semibold text-[#304831]">
                  {isAnalyzing ? <RotateCw className="size-3 animate-spin" /> : <CheckCircle2 className="size-3" />}
                  {isAnalyzing ? "Analyzing" : status.status === "active" ? "Active" : status.status}
                </span>
              </div>
              <div className="mt-3 flex flex-wrap gap-2 text-xs text-white">
                {status.commit_hash && <span className="flex items-center gap-1.5 rounded-lg bg-white/15 px-3 py-2 font-mono"><GitCommitHorizontal className="size-4" />{status.commit_hash.substring(0, 8)}</span>}
                {status.last_analyzed && <span className="flex items-center gap-1.5 rounded-lg bg-white/15 px-3 py-2"><Clock className="size-4" />{new Date(status.last_analyzed).toLocaleString()}</span>}
                {status.schema_version && <span className="rounded-lg bg-white/15 px-3 py-2">v{status.schema_version}</span>}
              </div>
            </div>
          </div>
          <button type="button" onClick={onTriggerAnalysis} disabled={isAnalyzing} className="flex items-center gap-2 rounded-xl border border-white/50 bg-[#E5EFDC] px-4 py-3 text-sm font-semibold text-[#304831] transition hover:bg-white disabled:opacity-50">
            <RotateCw className={`size-4 ${isAnalyzing ? "animate-spin" : ""}`} />{isAnalyzing ? "Re-analyzing..." : "Re-analyze Architecture"}
          </button>
        </div>
      </div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 2xl:grid-cols-4">
        {metrics.map(({ id, label, value, detail, icon: Icon, surface }) => (
          <button key={id} type="button" onClick={() => onNavigateTab(id)} className={`group min-w-0 rounded-[22px] border border-white/90 bg-gradient-to-br ${surface} p-5 text-left shadow-sm transition-all hover:-translate-y-1 hover:shadow-lg focus-visible:outline-2 focus-visible:outline-[#40583E]`}>
            <div className="flex items-center justify-between gap-2">
              <span className="flex size-11 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><Icon className="size-5" /></span>
              <ArrowUpRight className="size-4 text-[#526B50] transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
            </div>
            <p className="mt-4 text-sm font-semibold text-[#526B50]">{label}</p>
            <p className="mt-1 text-3xl font-bold tabular-nums tracking-tight text-[#304831]"><AnimatedMetric value={value} /></p>
            <p className="mt-2 break-words text-xs leading-relaxed text-[#526B50]">{detail}</p>
          </button>
        ))}
      </div>
      <button type="button" onClick={() => onNavigateTab("modules")} className="group flex w-full flex-wrap items-center gap-4 rounded-[22px] border border-white/90 bg-gradient-to-r from-[#DCE8D4] via-[#F8FAF3] to-[#F0E8D5] p-5 text-left shadow-sm transition hover:shadow-md focus-visible:outline-2 focus-visible:outline-[#40583E]">
        <span className="flex size-12 shrink-0 items-center justify-center rounded-2xl bg-[#526B50] text-white"><Boxes className="size-6" /></span>
        <span className="min-w-0 flex-1"><span className="block text-base font-bold text-[#304831]">Modules &amp; Symbols</span><span className="mt-1 block text-sm text-[#526B50]">Explore classes, functions, methods and declarations in your codebase.</span></span>
        <ArrowUpRight className="size-5 text-[#40583E]" />
      </button>
      <p className="px-1 text-xs leading-relaxed text-[#526B50]">Metrics reflect the available static architecture analysis. Missing summaries are shown as a dash; security classifications do not guarantee runtime authorization.</p>
    </div>
  );
}

function AnimatedMetric({ value }: { value: number | null | undefined }) {
  const [display, setDisplay] = useState(0);
  useEffect(() => {
    if (value == null) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setDisplay(value);
      return;
    }
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / 700);
      setDisplay(Math.round(value * (1 - Math.pow(1 - progress, 3))));
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value]);
  return <>{value == null ? "—" : display.toLocaleString()}</>;
}
