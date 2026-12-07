"use client";

import React, { useEffect, useState } from "react";
import {
  Workflow,
  ArrowRight,
  FileCode2,
  RotateCw,
  AlertTriangle,
  Play,
  CheckCircle2,
} from "lucide-react";

import {
  getExecutionOverviewAction,
  getExecutionEntryPointsAction,
  getFunctionCallsAction,
  getDataFlowsAction,
  getExecutionDiagnosticsAction,
} from "@/lib/architecture/actions";
import type {
  ExecutionFlowOverviewResponse,
  EntryPointsResponse,
  FunctionCallsResponse,
  DataFlowsResponse,
  ExecutionFlowDiagnosticsResponse,
  DataFlowTraceSchema,
} from "@/lib/api/architecture";

interface ExecutionFlowTabProps {
  repositoryId: string;
}

export function ExecutionFlowTab({ repositoryId }: ExecutionFlowTabProps) {
  const [overview, setOverview] = useState<ExecutionFlowOverviewResponse | null>(null);
  const [entryPointsData, setEntryPointsData] = useState<EntryPointsResponse | null>(null);
  const [callsData, setCallsData] = useState<FunctionCallsResponse | null>(null);
  const [flowsData, setDataFlowsData] = useState<DataFlowsResponse | null>(null);
  const [diagnosticsData, setDiagnosticsData] = useState<ExecutionFlowDiagnosticsResponse | null>(null);
  const [selectedFlow, setSelectedFlow] = useState<DataFlowTraceSchema | null>(null);
  const [activeSubView, setActiveSubView] = useState<"flows" | "entries" | "calls" | "diagnostics">("flows");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
  const [onlySensitive, setOnlySensitive] = useState(false);

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      setLoading(true);
      setError(null);
      try {
        const [overRes, entRes, callRes, flowRes, diagRes] = await Promise.all([
          getExecutionOverviewAction(repositoryId),
          getExecutionEntryPointsAction(repositoryId, { limit: 150 }),
          getFunctionCallsAction(repositoryId, { limit: 150 }),
          getDataFlowsAction(repositoryId, {
            is_sensitive: onlySensitive ? true : undefined,
            limit: 150,
          }),
          getExecutionDiagnosticsAction(repositoryId),
        ]);

        if (!isMounted) return;

        if (overRes.success) setOverview(overRes.data);
        if (entRes.success) setEntryPointsData(entRes.data);
        if (callRes.success) setCallsData(callRes.data);
        if (diagRes.success) setDiagnosticsData(diagRes.data);

        if (flowRes.success) {
          setDataFlowsData(flowRes.data);
          if (flowRes.data.flows.length > 0 && !selectedFlow) {
            setSelectedFlow(flowRes.data.flows[0]);
          }
        } else {
          setError(flowRes.error);
        }
      } catch {
        if (isMounted) setError("Failed to fetch execution and data flow data.");
      } finally {
        if (isMounted) setLoading(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, [repositoryId, onlySensitive]);

  if (loading && !flowsData) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#303A32]">Synthesizing call graphs and source-to-sink data traces...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#303A32]">Failed to load execution & data flows</p>
        <p className="text-xs text-[#777B72]">{error}</p>
      </div>
    );
  }

  const flows = flowsData?.flows ?? [];
  const entries = entryPointsData?.entry_points ?? [];
  const calls = callsData?.call_edges ?? [];
  const diagnostics = diagnosticsData?.diagnostics ?? [];

  return (
    <div className="space-y-4">
      {/* Top Stat Bar */}
      {overview && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Entry Points</span>
            <p className="mt-1 text-xl font-bold text-[#303A32]">{overview.total_entry_points}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Call Graph Edges</span>
            <p className="mt-1 text-xl font-bold text-[#3B82F6]">{overview.total_call_edges}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Data Flow Traces</span>
            <p className="mt-1 text-xl font-bold text-[#10B981]">{overview.total_flows}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Sensitive Flows</span>
            <p className={`mt-1 text-xl font-bold ${overview.sensitive_flows_count > 0 ? "text-[#EF4444]" : "text-[#10B981]"}`}>
              {overview.sensitive_flows_count}
            </p>
          </div>
        </div>
      )}

      {/* Sub-view Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3 shadow-xs">
        <div className="flex items-center gap-1 rounded-lg bg-[#F4F2E9] p-1 text-xs">
          <button
            onClick={() => setActiveSubView("flows")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "flows"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <Workflow className="size-3.5" />
            <span>Data Flows ({flows.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("entries")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "entries"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <Play className="size-3.5" />
            <span>Entry Points ({entries.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("calls")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "calls"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <FileCode2 className="size-3.5" />
            <span>Function Calls ({calls.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("diagnostics")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "diagnostics"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <AlertTriangle className="size-3.5" />
            <span>Diagnostics ({diagnostics.length})</span>
          </button>
        </div>

        {activeSubView === "flows" && (
          <label className="flex items-center gap-2 text-xs font-medium text-[#303A32]">
            <input
              type="checkbox"
              checked={onlySensitive}
              onChange={(e) => setOnlySensitive(e.target.checked)}
              className="size-4 rounded border-[#DEDCD1] text-[#52634D] focus:ring-[#52634D]"
            />
            <span>Sensitive Data Flows Only</span>
          </label>
        )}
      </div>

      {/* Sub-view 1: Data Flows List + Detail */}
      {activeSubView === "flows" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Flows List */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-6">
            <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Source &rarr; Sink Flows</h4>
            </div>

            <div className="flex-1 space-y-1 overflow-y-auto p-2">
              {flows.length === 0 ? (
                <div className="p-8 text-center text-xs text-[#92958A]">No data flows match the filter.</div>
              ) : (
                flows.map((fl) => {
                  const isSelected = selectedFlow?.flow_id === fl.flow_id;
                  return (
                    <div
                      key={fl.flow_id}
                      onClick={() => setSelectedFlow(fl)}
                      className={`group flex cursor-pointer items-start justify-between rounded-lg p-2.5 text-xs transition-all ${
                        isSelected
                          ? "border border-[#52634D] bg-[#E5EBCF]/40 text-[#303A32]"
                          : "border border-transparent hover:bg-[#FAF9F5]"
                      }`}
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-1.5 font-mono">
                          <span className="rounded bg-[#EFF6FF] px-1.5 py-0.5 text-[10px] font-bold text-[#1D4ED8]">
                            {fl.source.source_type}
                          </span>
                          <ArrowRight className="size-3 text-[#52634D]" />
                          <span className="rounded bg-[#ECFDF5] px-1.5 py-0.5 text-[10px] font-bold text-[#047857]">
                            {fl.sink.sink_type}
                          </span>
                        </div>
                        <p className="truncate font-mono text-[11px] text-[#303A32]">
                          {fl.source.name} &rarr; {fl.sink.name}
                        </p>
                      </div>

                      <div className="flex shrink-0 items-center gap-1.5">
                        {fl.is_sensitive && (
                          <span className="rounded bg-[#FEE2E2] px-1.5 py-0.5 text-[10px] font-semibold text-[#DC2626]">
                            Sensitive
                          </span>
                        )}
                        <span className="text-[10px] text-[#777B72]">{fl.risk_level}</span>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {/* Flow Detail */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-6">
            <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-5 py-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Data Trace Detail</h4>
            </div>

            {selectedFlow ? (
              <div className="flex-1 space-y-4 overflow-y-auto p-5 text-xs">
                {/* Header */}
                <div className="border-b border-[#DEDCD1] pb-3">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-[#52634D] px-2 py-0.5 font-mono text-[10px] font-bold text-white">
                      Risk: {selectedFlow.risk_level.toUpperCase()}
                    </span>
                    {selectedFlow.is_sensitive && (
                      <span className="rounded bg-[#FEE2E2] px-2 py-0.5 font-mono text-[10px] font-bold text-[#DC2626]">
                        Sensitive ({selectedFlow.sensitivity_category || "Credentials / Tokens"})
                      </span>
                    )}
                  </div>
                  <h3 className="mt-2 font-mono text-sm font-bold text-[#303A32]">
                    {selectedFlow.source.name} &rarr; {selectedFlow.sink.name}
                  </h3>
                </div>

                {/* Source & Sink Boxes */}
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg bg-[#FAF9F5] p-3 text-[11px]">
                    <span className="font-semibold text-[#1D4ED8]">Data Source</span>
                    <p className="mt-1 font-mono font-bold text-[#303A32]">{selectedFlow.source.name}</p>
                    <p className="mt-0.5 font-mono text-[10px] text-[#777B72]">Type: {selectedFlow.source.source_type}</p>
                    <p className="mt-0.5 font-mono text-[10px] text-[#52634D]">
                      {selectedFlow.source.file_path}:{selectedFlow.source.line_number}
                    </p>
                  </div>

                  <div className="rounded-lg bg-[#FAF9F5] p-3 text-[11px]">
                    <span className="font-semibold text-[#047857]">Data Sink</span>
                    <p className="mt-1 font-mono font-bold text-[#303A32]">{selectedFlow.sink.name}</p>
                    <p className="mt-0.5 font-mono text-[10px] text-[#777B72]">Type: {selectedFlow.sink.sink_type}</p>
                    <p className="mt-0.5 font-mono text-[10px] text-[#52634D]">
                      {selectedFlow.sink.file_path}:{selectedFlow.sink.line_number}
                    </p>
                  </div>
                </div>

                {/* Call Path */}
                {selectedFlow.call_path?.length > 0 && (
                  <div>
                    <h5 className="mb-1.5 font-semibold text-[#303A32]">Inter-Procedural Call Chain</h5>
                    <div className="space-y-1 rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3 font-mono text-[11px]">
                      {selectedFlow.call_path.map((step, i) => (
                        <div key={i} className="flex items-center gap-2 text-[#303A32]">
                          <span className="text-[#92958A]">{i + 1}.</span>
                          <span>{step}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Transformations */}
                {selectedFlow.transformations?.length > 0 && (
                  <div>
                    <h5 className="mb-1.5 font-semibold text-[#303A32]">Transformations Applied</h5>
                    <div className="flex flex-wrap gap-1.5">
                      {selectedFlow.transformations.map((t, i) => (
                        <span key={i} className="rounded bg-[#ECEAE2] px-2 py-0.5 font-mono text-[10px] text-[#465342]">
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#92958A]">
                Select a data flow trace to inspect its source, sink, and call path.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Sub-view 2: Entry Points */}
      {activeSubView === "entries" && (
        <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#303A32]">
            Application Entry Points ({entries.length})
          </h4>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {entries.map((ep) => (
              <div key={ep.entry_point_id} className="rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3 text-xs">
                <div className="flex items-center justify-between font-semibold">
                  <span className="font-mono text-[#303A32]">{ep.name}</span>
                  <span className="rounded bg-[#52634D] px-1.5 py-0.5 font-mono text-[10px] uppercase text-white">
                    {ep.entry_type}
                  </span>
                </div>
                <p className="mt-1 font-mono text-[11px] text-[#777B72]">
                  {ep.file_path}:{ep.line_number}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Sub-view 3: Function Calls */}
      {activeSubView === "calls" && (
        <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#303A32]">
            Inter-Procedural Function Call Edges ({calls.length})
          </h4>
          <div className="max-h-[500px] space-y-1.5 overflow-y-auto">
            {calls.map((c) => (
              <div
                key={c.call_id}
                className="flex items-center justify-between rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-2.5 text-xs font-mono"
              >
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-[#303A32]">{c.caller_name}()</span>
                  <ArrowRight className="size-3 text-[#52634D]" />
                  <span className="font-semibold text-[#10B981]">{c.callee_name}()</span>
                  {c.is_external && (
                    <span className="rounded bg-[#F3E8FF] px-1.5 py-0.5 text-[9px] text-[#7E22CE]">
                      External
                    </span>
                  )}
                </div>
                <span className="text-[11px] text-[#777B72]">{c.caller_file}:{c.line_number}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Sub-view 4: Execution Diagnostics */}
      {activeSubView === "diagnostics" && (
        <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#303A32]">
            Execution Flow Diagnostics ({diagnostics.length})
          </h4>
          {diagnostics.length === 0 ? (
            <div className="flex items-center gap-2 p-8 text-xs text-[#166534]">
              <CheckCircle2 className="size-4" />
              <span>Zero execution flow diagnostics or command injection warnings detected.</span>
            </div>
          ) : (
            <div className="space-y-3">
              {diagnostics.map((d) => (
                <div key={d.diagnostic_id} className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] p-4 text-xs">
                  <div className="flex items-center justify-between font-semibold text-[#92400E]">
                    <span className="capitalize">{d.category}</span>
                    <span className="rounded bg-[#FEF3C7] px-2 py-0.5 text-[10px] uppercase font-bold text-[#B45309]">
                      {d.severity}
                    </span>
                  </div>
                  <p className="mt-1 text-[#78350F]">{d.message}</p>
                  <p className="mt-2 font-mono text-[11px] text-[#92400E]">
                    {d.file_path}:{d.line_number}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
