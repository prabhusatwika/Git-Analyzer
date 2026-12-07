"use client";

import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  AlertTriangle,
  RotateCw,
  FileCode2,
  X,
  CheckCircle2,
  ArrowDownLeft,
} from "lucide-react";

import {
  getDependencyOverviewAction,
  getDependencyCyclesAction,
  getDependencyDiagnosticsAction,
} from "@/lib/architecture/actions";
import type {
  DependencyGraphOverviewResponse,
  DependencyCyclesResponse,
  DependencyDiagnosticsResponse,
  DependencyNodeMetricSchema,
} from "@/lib/api/architecture";
import { InteractiveGraphCanvas } from "./interactive-graph-canvas";

interface DependencyGraphTabProps {
  repositoryId: string;
}

export function DependencyGraphTab({ repositoryId }: DependencyGraphTabProps) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [graphData, setGraphData] = useState<DependencyGraphOverviewResponse | null>(null);
  const [cyclesData, setCyclesData] = useState<DependencyCyclesResponse | null>(null);
  const [diagnosticsData, setDiagnosticsData] = useState<DependencyDiagnosticsResponse | null>(null);
  const [selectedNode, setSelectedNode] = useState<DependencyNodeMetricSchema | null>(null);
  const [showCyclesModal, setShowCyclesModal] = useState(false);
  const [showDiagnosticsModal, setShowDiagnosticsModal] = useState(false);

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      setLoading(true);
      setError(null);
      try {
        const [overviewRes, cyclesRes, diagRes] = await Promise.all([
          getDependencyOverviewAction(repositoryId, { limit_nodes: 500, limit_edges: 1000 }),
          getDependencyCyclesAction(repositoryId),
          getDependencyDiagnosticsAction(repositoryId),
        ]);

        if (!isMounted) return;

        if (overviewRes.success) {
          setGraphData(overviewRes.data);
        } else {
          setError(overviewRes.error);
        }

        if (cyclesRes.success) {
          setCyclesData(cyclesRes.data);
        }

        if (diagRes.success) {
          setDiagnosticsData(diagRes.data);
        }
      } catch {
        if (isMounted) setError("Failed to fetch dependency graph data.");
      } finally {
        if (isMounted) setLoading(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, [repositoryId]);

  // Set of circular edges (source->target) for highlighting in canvas
  const circularEdgesSet = React.useMemo(() => {
    const set = new Set<string>();
    if (cyclesData?.strongly_connected_components) {
      cyclesData.strongly_connected_components.forEach((scc) => {
        const memberSet = new Set(scc.member_files);
        graphData?.edges.forEach((e) => {
          if (memberSet.has(e.source_file) && memberSet.has(e.target)) {
            set.add(`${e.source_file}->${e.target}`);
          }
        });
      });
    }
    return set;
  }, [cyclesData, graphData]);

  // Connected edges for the selected node
  const selectedNodeDetails = React.useMemo(() => {
    if (!selectedNode || !graphData) return null;
    const incoming = graphData.edges.filter((e) => e.target === selectedNode.file_path);
    const outgoing = graphData.edges.filter((e) => e.source_file === selectedNode.file_path);
    return { incoming, outgoing };
  }, [selectedNode, graphData]);

  if (loading) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#303A32]">Loading dependency graph topology...</p>
        <p className="text-xs text-[#777B72]">Parsing import graph, calculating node centralities & SCC cycles</p>
      </div>
    );
  }

  if (error || !graphData) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#303A32]">Failed to load dependency graph</p>
        <p className="max-w-md text-xs text-[#777B72]">{error ?? "Please ensure architecture analysis has completed."}</p>
      </div>
    );
  }

  const sccCount = cyclesData?.strongly_connected_components?.length ?? 0;
  const quarantinedCount = diagnosticsData?.total_quarantined ?? 0;
  const unresolvedCount = diagnosticsData?.total_unresolved ?? 0;

  return (
    <div className="space-y-4">
      {/* Subheader with Metrics and Diagnostic Buttons */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold tracking-tight text-[#303A32]">Interactive Dependency Topology</h3>
          <p className="text-xs text-[#777B72]">
            Visualizing {graphData.total_matched_nodes} source files and {graphData.total_matched_edges} dependency relationships.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {sccCount > 0 ? (
            <button
              onClick={() => setShowCyclesModal(true)}
              className="flex items-center gap-1.5 rounded-lg border border-[#FCA5A5] bg-[#FEF2F2] px-3 py-1.5 text-xs font-medium text-[#B91C1C] hover:bg-[#FEE2E2]"
            >
              <RotateCw className="size-3.5" />
              <span>{sccCount} Circular {sccCount === 1 ? "Cycle" : "Cycles"}</span>
            </button>
          ) : (
            <span className="flex items-center gap-1.5 rounded-lg border border-[#DEDCD1] bg-[#F4F2E9] px-3 py-1.5 text-xs text-[#52634D]">
              <CheckCircle2 className="size-3.5 text-[#10B981]" />
              <span>Zero Cycles (DAG)</span>
            </span>
          )}

          {(quarantinedCount > 0 || unresolvedCount > 0) && (
            <button
              onClick={() => setShowDiagnosticsModal(true)}
              className="flex items-center gap-1.5 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3 py-1.5 text-xs font-medium text-[#B45309] hover:bg-[#FEF3C7]"
            >
              <AlertTriangle className="size-3.5" />
              <span>{quarantinedCount + unresolvedCount} Diagnostics</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Graph Grid with Side Inspector */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
        <div className={selectedNode ? "lg:col-span-3" : "lg:col-span-4"}>
          <InteractiveGraphCanvas
            nodes={graphData.nodes}
            edges={graphData.edges}
            selectedNode={selectedNode}
            onSelectNode={setSelectedNode}
            circularEdges={circularEdgesSet}
          />
        </div>

        {/* Selected Node Details Side Panel */}
        {selectedNode && (
          <div className="flex h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-sm">
            <div className="flex items-center justify-between border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-3">
              <div className="flex items-center gap-2">
                <FileCode2 className="size-4 text-[#52634D]" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Node Details</h4>
              </div>
              <button
                onClick={() => setSelectedNode(null)}
                className="text-[#777B72] hover:text-[#303A32]"
                title="Close Inspector"
              >
                <X className="size-4" />
              </button>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
              <div>
                <p className="font-semibold text-[#777B72]">File Path</p>
                <p className="break-all font-mono text-xs font-medium text-[#303A32]">{selectedNode.file_path}</p>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-lg bg-[#F4F2E9] p-2.5">
                  <span className="text-[#777B72]">In-Degree</span>
                  <p className="text-base font-bold text-[#303A32]">{selectedNode.in_degree}</p>
                  <span className="text-[10px] text-[#92958A]">imported by {selectedNode.in_degree} files</span>
                </div>
                <div className="rounded-lg bg-[#F4F2E9] p-2.5">
                  <span className="text-[#777B72]">Out-Degree</span>
                  <p className="text-base font-bold text-[#303A32]">{selectedNode.out_degree}</p>
                  <span className="text-[10px] text-[#92958A]">imports {selectedNode.out_degree} files</span>
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                <span className="rounded-md bg-[#ECEAE2] px-2 py-0.5 text-[10px] font-medium text-[#465342]">
                  Layer: {selectedNode.layer || "Default"}
                </span>
                {selectedNode.is_leaf && (
                  <span className="rounded-md bg-[#DCFCE7] px-2 py-0.5 text-[10px] font-medium text-[#166534]">
                    Leaf Node
                  </span>
                )}
                {selectedNode.is_root && (
                  <span className="rounded-md bg-[#DBEAFE] px-2 py-0.5 text-[10px] font-medium text-[#1E40AF]">
                    Root Node
                  </span>
                )}
                {selectedNode.external_out_degree > 0 && (
                  <span className="rounded-md bg-[#F3E8FF] px-2 py-0.5 text-[10px] font-medium text-[#6B21A8]">
                    {selectedNode.external_out_degree} External Libs
                  </span>
                )}
              </div>

              {/* Incoming Dependencies */}
              <div>
                <p className="mb-1.5 font-semibold text-[#303A32]">
                  Incoming Dependents ({selectedNodeDetails?.incoming.length ?? 0})
                </p>
                {selectedNodeDetails?.incoming && selectedNodeDetails.incoming.length > 0 ? (
                  <div className="max-h-36 space-y-1 overflow-y-auto rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-2">
                    {selectedNodeDetails.incoming.map((inc, i) => (
                      <div key={i} className="flex items-start gap-1 font-mono text-[11px] text-[#303A32]">
                        <ArrowDownLeft className="mt-0.5 size-3 shrink-0 text-[#10B981]" />
                        <span className="break-all">{inc.source_file}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="italic text-[#92958A]">No internal incoming dependencies.</p>
                )}
              </div>

              {/* Outgoing Dependencies */}
              <div>
                <p className="mb-1.5 font-semibold text-[#303A32]">
                  Outgoing Dependencies ({selectedNodeDetails?.outgoing.length ?? 0})
                </p>
                {selectedNodeDetails?.outgoing && selectedNodeDetails.outgoing.length > 0 ? (
                  <div className="max-h-40 space-y-2 overflow-y-auto rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-2">
                    {selectedNodeDetails.outgoing.map((outg, i) => (
                      <div key={i} className="space-y-0.5 text-[11px]">
                        <div className="flex items-start gap-1 font-mono text-[#303A32]">
                          <ArrowRight className="mt-0.5 size-3 shrink-0 text-[#3B82F6]" />
                          <span className="break-all">{outg.target}</span>
                        </div>
                        {outg.symbols && outg.symbols.length > 0 && (
                          <div className="pl-4 text-[10px] text-[#777B72]">
                            Symbols: {outg.symbols.slice(0, 5).join(", ")}
                            {outg.symbols.length > 5 ? ` +${outg.symbols.length - 5} more` : ""}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="italic text-[#92958A]">No outgoing internal dependencies.</p>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Circular Dependencies Modal */}
      {showCyclesModal && cyclesData && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-xs">
          <div className="max-h-[85vh] w-full max-w-2xl overflow-hidden rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xl">
            <div className="flex items-center justify-between border-b border-[#DEDCD1] bg-[#F4F2E9] px-6 py-4">
              <div className="flex items-center gap-2">
                <RotateCw className="size-4 text-[#B91C1C]" />
                <h3 className="font-semibold text-[#303A32]">
                  Circular Dependencies ({cyclesData.strongly_connected_components.length})
                </h3>
              </div>
              <button onClick={() => setShowCyclesModal(false)} className="text-[#777B72] hover:text-[#303A32]">
                <X className="size-4" />
              </button>
            </div>
            <div className="space-y-4 overflow-y-auto p-6 text-xs">
              <p className="text-[#777B72]">
                Detected Strongly Connected Components (SCCs) via Tarjan&apos;s algorithm. Circular dependencies can increase coupling and cause runtime import order issues.
              </p>
              {cyclesData.strongly_connected_components.map((scc, idx) => (
                <div key={idx} className="rounded-lg border border-[#FCA5A5] bg-[#FEF2F2] p-4">
                  <div className="mb-2 flex items-center justify-between font-semibold text-[#991B1B]">
                    <span>Component #{idx + 1} ({scc.size} files)</span>
                    <span className="text-[11px] font-normal">{scc.internal_edge_count} internal edges</span>
                  </div>
                  <ul className="space-y-1 font-mono text-[11px] text-[#7F1D1D]">
                    {scc.member_files.map((file, fIdx) => (
                      <li key={fIdx} className="flex items-center gap-1.5">
                        <span className="size-1.5 rounded-full bg-[#EF4444]" />
                        <span>{file}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Diagnostics Modal */}
      {showDiagnosticsModal && diagnosticsData && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-xs">
          <div className="max-h-[85vh] w-full max-w-2xl overflow-hidden rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xl">
            <div className="flex items-center justify-between border-b border-[#DEDCD1] bg-[#F4F2E9] px-6 py-4">
              <div className="flex items-center gap-2">
                <AlertTriangle className="size-4 text-[#B45309]" />
                <h3 className="font-semibold text-[#303A32]">Dependency Diagnostics</h3>
              </div>
              <button onClick={() => setShowDiagnosticsModal(false)} className="text-[#777B72] hover:text-[#303A32]">
                <X className="size-4" />
              </button>
            </div>
            <div className="space-y-4 overflow-y-auto p-6 text-xs">
              {diagnosticsData.quarantined_edges.length > 0 && (
                <div>
                  <h4 className="mb-2 font-semibold text-[#303A32]">Quarantined Edges ({diagnosticsData.quarantined_edges.length})</h4>
                  <div className="space-y-2">
                    {diagnosticsData.quarantined_edges.map((qe, i) => (
                      <div key={i} className="rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3">
                        <div className="font-mono font-medium text-[#303A32]">{qe.source_file} &rarr; {qe.target_raw}</div>
                        <p className="mt-1 text-[#777B72]">{qe.reason}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {diagnosticsData.unresolved_imports.length > 0 && (
                <div>
                  <h4 className="mb-2 font-semibold text-[#303A32]">Unresolved Imports ({diagnosticsData.unresolved_imports.length})</h4>
                  <div className="space-y-2">
                    {diagnosticsData.unresolved_imports.map((ui, i) => (
                      <div key={i} className="rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3">
                        <div className="font-mono font-medium text-[#303A32]">{ui.source_file}</div>
                        <p className="text-[11px] text-[#B45309]">Target: {ui.import_target}</p>
                        <p className="mt-0.5 text-[#777B72]">{ui.reason}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
