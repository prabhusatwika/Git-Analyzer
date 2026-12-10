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
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-[26px] border border-white/80 bg-gradient-to-br from-white/85 to-[#DCE8D4]/70 p-8 text-center shadow-sm backdrop-blur-xl">
        <RotateCw className="size-8 animate-spin text-[#40583E]" />
        <p className="text-sm font-medium text-[#304831]">Loading dependency graph topology...</p>
        <p className="text-xs text-[#526B50]">Parsing import graph, calculating node centralities & SCC cycles</p>
      </div>
    );
  }

  if (error || !graphData) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-[26px] border border-[#D6DFCE] bg-white/75 p-8 text-center shadow-sm backdrop-blur-xl">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#304831]">Failed to load dependency graph</p>
        <p className="max-w-md text-xs text-[#526B50]">{error ?? "Please ensure architecture analysis has completed."}</p>
      </div>
    );
  }

  const sccCount = cyclesData?.strongly_connected_components?.length ?? 0;
  const quarantinedCount = diagnosticsData?.total_quarantined ?? 0;
  const unresolvedCount = diagnosticsData?.total_unresolved ?? 0;

  return (
    <div className="min-w-0 space-y-5">
      {/* Subheader with Metrics and Diagnostic Buttons */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="mb-1 text-[10px] font-bold uppercase tracking-[0.18em] text-[#657B5D]">Codebase connections</p>
          <h3 className="text-2xl font-bold tracking-tight text-[#304831]">Interactive Dependency Topology</h3>
          <p className="text-xs text-[#526B50]">
            Visualizing {graphData.total_matched_nodes} source files and {graphData.total_matched_edges} dependency relationships.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!cyclesData ? (
            <span className="rounded-xl border border-[#D6DFCE] bg-white/70 px-3 py-2 text-xs text-[#526B50]">Cycle data unavailable</span>
          ) : sccCount > 0 ? (
            <button
              onClick={() => setShowCyclesModal(true)}
              className="flex items-center gap-1.5 rounded-lg border border-[#FCA5A5] bg-[#FEF2F2] px-3 py-1.5 text-xs font-medium text-[#B91C1C] hover:bg-[#FEE2E2]"
            >
              <RotateCw className="size-3.5" />
              <span>{sccCount} Circular {sccCount === 1 ? "Cycle" : "Cycles"}</span>
            </button>
          ) : (
            <span className="flex items-center gap-1.5 rounded-xl border border-white/90 bg-[#DCE8D4]/80 px-3 py-2 text-xs font-semibold text-[#40583E] shadow-sm">
              <CheckCircle2 className="size-3.5 text-[#10B981]" />
              <span>No cycles detected</span>
            </span>
          )}

          {!diagnosticsData && (
            <span className="text-xs text-[#526B50]">Diagnostics unavailable</span>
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

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-[20px] border border-white/90 bg-gradient-to-br from-[#F7FAF3] to-[#BFD3B1]/85 p-4 shadow-[0_6px_20px_rgba(48,72,49,0.08)] backdrop-blur-lg">
          <p className="text-xs font-semibold text-[#526B50]">Source files</p>
          <p className="mt-1 text-3xl font-bold tabular-nums text-[#304831]">{graphData.total_matched_nodes}</p>
        </div>
        <div className="rounded-[20px] border border-white/90 bg-gradient-to-br from-white/90 to-[#E8E1D1]/75 p-4 shadow-[0_6px_20px_rgba(48,72,49,0.06)] backdrop-blur-lg">
          <p className="text-xs font-semibold text-[#526B50]">Dependency relationships</p>
          <p className="mt-1 text-3xl font-bold tabular-nums text-[#304831]">{graphData.total_matched_edges}</p>
        </div>
      </div>

      {/* Main Graph Grid with Side Inspector */}
      <div className="grid min-w-0 grid-cols-1 gap-4 xl:grid-cols-4">
        <div className={selectedNode ? "min-w-0 xl:col-span-3" : "min-w-0 xl:col-span-4"}>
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
          <div className="flex h-[620px] min-w-0 flex-col overflow-hidden rounded-[22px] border border-white/90 bg-white/75 shadow-[0_10px_30px_rgba(48,72,49,0.10)] backdrop-blur-xl">
            <div className="flex items-center justify-between bg-gradient-to-r from-[#40583E] to-[#71866A] px-4 py-4 text-white">
              <div className="flex items-center gap-2">
                <FileCode2 className="size-4 text-[#DCE8D4]" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-white">Node Details</h4>
              </div>
              <button
                onClick={() => setSelectedNode(null)}
                className="rounded-lg p-1 text-white/80 hover:bg-white/20 hover:text-white"
                aria-label="Close inspector"
                title="Close Inspector"
              >
                <X className="size-4" />
              </button>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
              <div>
                <p className="font-semibold text-[#526B50]">File Path</p>
                <p className="break-all font-mono text-xs font-medium text-[#304831]">{selectedNode.file_path}</p>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-xl border border-white/80 bg-gradient-to-br from-[#EAF1E4] to-[#C8DBB9] p-3">
                  <span className="text-[#526B50]">In-Degree</span>
                  <p className="text-base font-bold text-[#304831]">{selectedNode.in_degree}</p>
                  <span className="text-[10px] text-[#657B5D]">imported by {selectedNode.in_degree} files</span>
                </div>
                <div className="rounded-xl border border-white/80 bg-gradient-to-br from-[#EAF1E4] to-[#C8DBB9] p-3">
                  <span className="text-[#526B50]">Out-Degree</span>
                  <p className="text-base font-bold text-[#304831]">{selectedNode.out_degree}</p>
                  <span className="text-[10px] text-[#657B5D]">imports {selectedNode.out_degree} files</span>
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
                <p className="mb-1.5 font-semibold text-[#304831]">
                  Incoming Dependents ({selectedNodeDetails?.incoming.length ?? 0})
                </p>
                {selectedNodeDetails?.incoming && selectedNodeDetails.incoming.length > 0 ? (
                  <div className="max-h-36 space-y-1 overflow-y-auto rounded-xl border border-[#D6DFCE] bg-[#F8F7F0]/85 p-2">
                    {selectedNodeDetails.incoming.map((inc, i) => (
                      <div key={i} className="flex items-start gap-1 font-mono text-xs text-[#304831]">
                        <ArrowDownLeft className="mt-0.5 size-3 shrink-0 text-[#10B981]" />
                        <span className="break-all">{inc.source_file}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="italic text-[#657B5D]">No internal incoming dependencies.</p>
                )}
              </div>

              {/* Outgoing Dependencies */}
              <div>
                <p className="mb-1.5 font-semibold text-[#304831]">
                  Outgoing Dependencies ({selectedNodeDetails?.outgoing.length ?? 0})
                </p>
                {selectedNodeDetails?.outgoing && selectedNodeDetails.outgoing.length > 0 ? (
                  <div className="max-h-40 space-y-2 overflow-y-auto rounded-xl border border-[#D6DFCE] bg-[#F8F7F0]/85 p-2">
                    {selectedNodeDetails.outgoing.map((outg, i) => (
                      <div key={i} className="space-y-0.5 text-[11px]">
                        <div className="flex items-start gap-1 font-mono text-[#304831]">
                          <ArrowRight className="mt-0.5 size-3 shrink-0 text-[#3B82F6]" />
                          <span className="break-all">{outg.target}</span>
                        </div>
                        {outg.symbols && outg.symbols.length > 0 && (
                          <div className="pl-4 text-[10px] text-[#526B50]">
                            Symbols: {outg.symbols.slice(0, 5).join(", ")}
                            {outg.symbols.length > 5 ? ` +${outg.symbols.length - 5} more` : ""}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="italic text-[#657B5D]">No outgoing internal dependencies.</p>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Circular Dependencies Modal */}
      {showCyclesModal && cyclesData && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#263B29]/45 p-4 backdrop-blur-md">
          <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-[26px] border border-white/90 bg-[#F5F3EC]/95 shadow-2xl backdrop-blur-2xl">
            <div className="flex items-center justify-between shrink-0 border-b border-[#C7D6BE] bg-gradient-to-r from-[#DCE8D4] to-[#F5F3EC] px-6 py-4">
              <div className="flex items-center gap-2">
                <RotateCw className="size-4 text-[#B91C1C]" />
                <h3 className="font-semibold text-[#304831]">
                  Circular Dependencies ({cyclesData.strongly_connected_components.length})
                </h3>
              </div>
              <button onClick={() => setShowCyclesModal(false)} aria-label="Close circular dependencies" className="text-[#526B50] hover:text-[#304831]">
                <X className="size-4" />
              </button>
            </div>
            <div className="min-h-0 space-y-4 overflow-y-auto p-6 text-sm">
              <p className="text-[#526B50]">
                Detected Strongly Connected Components (SCCs) via Tarjan&apos;s algorithm. Circular dependencies can increase coupling and cause runtime import order issues.
              </p>
              {cyclesData.strongly_connected_components.map((scc, idx) => (
                <div key={idx} className="rounded-lg border border-[#FCA5A5] bg-[#FEF2F2] p-4">
                  <div className="mb-2 flex items-center justify-between font-semibold text-[#991B1B]">
                    <span>Component #{idx + 1} ({scc.size} files)</span>
                    <span className="text-[11px] font-normal">{scc.internal_edge_count} internal edges</span>
                  </div>
                  <ul className="space-y-1 font-mono text-xs text-[#7F1D1D]">
                    {scc.member_files.map((file, fIdx) => (
                      <li key={fIdx} className="flex items-center gap-1.5">
                        <span className="size-1.5 rounded-full bg-[#EF4444]" />
                        <span className="break-all">{file}</span>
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
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#263B29]/45 p-4 backdrop-blur-md">
          <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-[26px] border border-white/90 bg-[#F5F3EC]/95 shadow-2xl backdrop-blur-2xl">
            <div className="flex items-center justify-between shrink-0 border-b border-[#C7D6BE] bg-gradient-to-r from-[#DCE8D4] to-[#F5F3EC] px-6 py-4">
              <div className="flex items-center gap-2">
                <AlertTriangle className="size-4 text-[#B45309]" />
                <h3 className="font-semibold text-[#304831]">Dependency Diagnostics</h3>
              </div>
              <button onClick={() => setShowDiagnosticsModal(false)} aria-label="Close diagnostics" className="text-[#526B50] hover:text-[#304831]">
                <X className="size-4" />
              </button>
            </div>
            <div className="min-h-0 space-y-4 overflow-y-auto p-6 text-sm">
              {diagnosticsData.quarantined_edges.length > 0 && (
                <div>
                  <h4 className="mb-2 font-semibold text-[#304831]">Quarantined Edges ({diagnosticsData.quarantined_edges.length})</h4>
                  <div className="space-y-2">
                    {diagnosticsData.quarantined_edges.map((qe, i) => (
                      <div key={i} className="rounded-xl border border-[#D6DFCE] bg-[#F8F7F0]/85 p-3">
                        <div className="break-all font-mono font-medium text-[#304831]">{qe.source_file} &rarr; {qe.target_raw}</div>
                        <p className="mt-1 text-[#526B50]">{qe.reason}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {diagnosticsData.unresolved_imports.length > 0 && (
                <div>
                  <h4 className="mb-2 font-semibold text-[#304831]">Unresolved Imports ({diagnosticsData.unresolved_imports.length})</h4>
                  <div className="space-y-2">
                    {diagnosticsData.unresolved_imports.map((ui, i) => (
                      <div key={i} className="rounded-xl border border-[#D6DFCE] bg-[#F8F7F0]/85 p-3">
                        <div className="break-all font-mono font-medium text-[#304831]">{ui.source_file}</div>
                        <p className="text-[11px] text-[#B45309]">Target: {ui.import_target}</p>
                        <p className="mt-0.5 text-[#526B50]">{ui.reason}</p>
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