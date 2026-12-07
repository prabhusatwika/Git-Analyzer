"use client";

import React, { useEffect, useState } from "react";
import {
  Flame,
  RotateCw,
} from "lucide-react";

import {
  getImpactSummaryAction,
  getFileImpactAction,
  getDependencyOverviewAction,
} from "@/lib/architecture/actions";
import type {
  ImpactSummaryResponse,
  FileImpactResponse,
  ImpactedEntitySchema,
} from "@/lib/api/architecture";

interface ImpactAnalysisTabProps {
  repositoryId: string;
}

const RISK_BADGES: Record<string, { bg: string; text: string }> = {
  critical: { bg: "bg-[#FEF2F2]", text: "text-[#DC2626]" },
  high: { bg: "bg-[#FFF1F2]", text: "text-[#E11D48]" },
  medium: { bg: "bg-[#FFFBEB]", text: "text-[#D97706]" },
  low: { bg: "bg-[#ECFDF5]", text: "text-[#059669]" },
  info: { bg: "bg-[#EFF6FF]", text: "text-[#2563EB]" },
};

export function ImpactAnalysisTab({ repositoryId }: ImpactAnalysisTabProps) {
  const [summary, setSummary] = useState<ImpactSummaryResponse | null>(null);
  const [fileList, setFileList] = useState<string[]>([]);
  const [selectedFile, setSelectedFile] = useState<string>("");
  const [maxDepth, setMaxDepth] = useState<number>(3);
  const [impactResult, setImpactResult] = useState<FileImpactResponse | null>(null);
  const [selectedEntity, setSelectedEntity] = useState<ImpactedEntitySchema | null>(null);

  const [loadingSummary, setLoadingSummary] = useState(true);
  const [calculating, setCalculating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Load summary and initial file list from graph overview
  useEffect(() => {
    let isMounted = true;
    async function loadInitial() {
      setLoadingSummary(true);
      setError(null);
      try {
        const [sumRes, graphRes] = await Promise.all([
          getImpactSummaryAction(repositoryId),
          getDependencyOverviewAction(repositoryId, { limit_nodes: 500 }),
        ]);

        if (!isMounted) return;

        if (sumRes.success) {
          setSummary(sumRes.data);
          if (sumRes.data.highest_impact_files?.length > 0) {
            setSelectedFile(sumRes.data.highest_impact_files[0].file_path);
          }
        }

        if (graphRes.success && graphRes.data.nodes?.length > 0) {
          const files = graphRes.data.nodes.map((n) => n.file_path).sort();
          setFileList(files);
          if (!selectedFile && files.length > 0) {
            setSelectedFile(files[0]);
          }
        }
      } catch {
        if (isMounted) setError("Failed to load impact overview.");
      } finally {
        if (isMounted) setLoadingSummary(false);
      }
    }
    loadInitial();
    return () => {
      isMounted = false;
    };
  }, [repositoryId]);

  // Run impact calculation for selected file
  const handleCalculateImpact = async (targetPath?: string) => {
    const fileToAnalyze = targetPath || selectedFile;
    if (!fileToAnalyze) return;

    setCalculating(true);
    setError(null);
    try {
      const res = await getFileImpactAction(repositoryId, fileToAnalyze, maxDepth);
      if (res.success) {
        setImpactResult(res.data);
        if (res.data.impacted_entities?.length > 0) {
          setSelectedEntity(res.data.impacted_entities[0]);
        } else {
          setSelectedEntity(null);
        }
      } else {
        setError(res.error);
      }
    } catch {
      setError("Failed to calculate blast radius.");
    } finally {
      setCalculating(false);
    }
  };

  // Run automatically when selectedFile is set on first load
  useEffect(() => {
    if (selectedFile && !impactResult) {
      handleCalculateImpact(selectedFile);
    }
  }, [selectedFile]);

  if (loadingSummary && !summary) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#303A32]">Calculating impact graph & blast radius...</p>
      </div>
    );
  }

  const entities = impactResult?.impacted_entities ?? [];

  return (
    <div className="space-y-4">
      {/* Top Impact Summary Stats */}
      {summary && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Max Fan-In</span>
            <p className="mt-1 text-xl font-bold text-[#303A32]">{summary.max_fan_in}</p>
            <p className="mt-0.5 truncate font-mono text-[10px] text-[#777B72]">
              {summary.max_fan_in_file ? summary.max_fan_in_file.split("/").pop() : "—"}
            </p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Avg Fan-In</span>
            <p className="mt-1 text-xl font-bold text-[#3B82F6]">
              {summary.avg_fan_in ? summary.avg_fan_in.toFixed(1) : "0"}
            </p>
            <p className="mt-0.5 text-[10px] text-[#777B72]">Inward coupling density</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Total Declarations</span>
            <p className="mt-1 text-xl font-bold text-[#10B981]">{summary.total_declarations}</p>
            <p className="mt-0.5 text-[10px] text-[#777B72]">Classes, methods, funcs</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Circular Files</span>
            <p className={`mt-1 text-xl font-bold ${summary.circular_dependency_files_count > 0 ? "text-[#EF4444]" : "text-[#10B981]"}`}>
              {summary.circular_dependency_files_count}
            </p>
            <p className="mt-0.5 text-[10px] text-[#777B72]">Files in cyclic loops</p>
          </div>
        </div>
      )}

      {/* Error Message */}
      {error && (
        <div className="rounded-xl border border-[#FECACA] bg-[#FEF2F2] p-3 text-xs text-[#991B1B]">
          {error}
        </div>
      )}

      {/* Target Selector & Depth Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-4 shadow-xs">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-[#303A32]">Target File:</span>
            <select
              value={selectedFile}
              onChange={(e) => setSelectedFile(e.target.value)}
              className="h-9 max-w-xs truncate rounded-lg border border-[#DEDCD1] bg-white px-3 font-mono text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none sm:max-w-md"
            >
              {fileList.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-[#303A32]">Max Depth:</span>
            <select
              value={maxDepth}
              onChange={(e) => setMaxDepth(Number(e.target.value))}
              className="h-9 rounded-lg border border-[#DEDCD1] bg-white px-3 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
            >
              <option value={1}>1 Hop (Direct Only)</option>
              <option value={2}>2 Hops</option>
              <option value={3}>3 Hops (Recommended)</option>
              <option value={4}>4 Hops</option>
              <option value={5}>5 Hops (Deep Trace)</option>
            </select>
          </div>
        </div>

        <button
          onClick={() => handleCalculateImpact()}
          disabled={calculating || !selectedFile}
          className="flex items-center gap-2 rounded-lg bg-[#52634D] px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-[#43523e] active:scale-95 disabled:opacity-50"
        >
          {calculating ? (
            <>
              <RotateCw className="size-3.5 animate-spin" />
              <span>Analyzing...</span>
            </>
          ) : (
            <>
              <Flame className="size-3.5 fill-current" />
              <span>Calculate Blast Radius</span>
            </>
          )}
        </button>
      </div>

      {/* Highest Impact Files Shortcut Bar */}
      {summary?.highest_impact_files && summary.highest_impact_files.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3 text-xs">
          <span className="font-semibold text-[#777B72]">High-Risk Hotspots:</span>
          {summary.highest_impact_files.slice(0, 4).map((hf, i) => (
            <button
              key={i}
              onClick={() => {
                setSelectedFile(hf.file_path);
                handleCalculateImpact(hf.file_path);
              }}
              className="flex items-center gap-1.5 rounded-md border border-[#DEDCD1] bg-white px-2.5 py-1 font-mono text-[11px] text-[#303A32] shadow-2xs hover:border-[#52634D]"
            >
              <span className="truncate max-w-[140px]">{hf.file_path.split("/").pop()}</span>
              <span className="rounded bg-[#FEF2F2] px-1 text-[9px] font-bold text-[#DC2626]">
                {hf.fan_in} in
              </span>
            </button>
          ))}
        </div>
      )}

      {/* Results View */}
      {impactResult ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Left: Impact Score & Entity List */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-7">
            {/* Impact Metric Header */}
            <div className="flex items-center justify-between border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-3">
              <div className="flex items-center gap-3">
                <span
                  className={`rounded px-2.5 py-1 text-xs font-bold uppercase ${
                    RISK_BADGES[impactResult.highest_risk_level.toLowerCase()]?.bg || "bg-gray-100"
                  } ${RISK_BADGES[impactResult.highest_risk_level.toLowerCase()]?.text || "text-gray-800"}`}
                >
                  Risk: {impactResult.highest_risk_level}
                </span>
                <span className="font-semibold text-[#303A32]">
                  {impactResult.total_impacted} Impacted Entities
                </span>
              </div>
              <div className="flex items-center gap-3 text-xs text-[#777B72]">
                <span>
                  Direct: <strong className="text-[#303A32]">{impactResult.direct_impact_count}</strong>
                </span>
                <span>
                  Transitive: <strong className="text-[#303A32]">{impactResult.transitive_impact_count}</strong>
                </span>
              </div>
            </div>

            {/* Impact Entities List */}
            <div className="flex-1 space-y-1 overflow-y-auto p-2">
              {entities.length === 0 ? (
                <div className="p-8 text-center text-xs text-[#92958A]">
                  No dependents impacted. This file is a safe leaf node in the architecture graph.
                </div>
              ) : (
                entities.map((ent) => {
                  const isSelected = selectedEntity?.entity_id === ent.entity_id;
                  const isDirect = ent.impact_type === "direct";

                  return (
                    <div
                      key={ent.entity_id}
                      onClick={() => setSelectedEntity(ent)}
                      className={`group flex cursor-pointer items-start justify-between rounded-lg p-2.5 text-xs transition-all ${
                        isSelected
                          ? "border border-[#52634D] bg-[#E5EBCF]/40 text-[#303A32]"
                          : "border border-transparent hover:bg-[#FAF9F5]"
                      }`}
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span
                            className={`rounded px-1.5 py-0.2 font-mono text-[9px] font-bold uppercase ${
                              isDirect ? "bg-[#DCFCE7] text-[#166534]" : "bg-[#F3E8FF] text-[#6B21A8]"
                            }`}
                          >
                            {ent.impact_type} &bull; {ent.depth} {ent.depth === 1 ? "hop" : "hops"}
                          </span>
                          <span className="truncate font-mono font-bold text-[#303A32]">{ent.name}</span>
                          <span className="rounded bg-[#ECEAE2] px-1 font-mono text-[9px] text-[#465342]">
                            {ent.entity_type}
                          </span>
                        </div>
                        <p className="truncate font-mono text-[11px] text-[#777B72]">{ent.file_path}</p>
                      </div>

                      <span
                        className={`rounded px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                          RISK_BADGES[ent.risk_level]?.bg || "bg-gray-100"
                        } ${RISK_BADGES[ent.risk_level]?.text || "text-gray-800"}`}
                      >
                        {ent.risk_level}
                      </span>
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {/* Right: Entity Detail & Explanation */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-5">
            <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-5 py-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Impact Propagation Explanation</h4>
            </div>

            {selectedEntity ? (
              <div className="flex-1 space-y-4 overflow-y-auto p-5 text-xs">
                <div className="border-b border-[#DEDCD1] pb-3">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-[#52634D] px-2 py-0.5 font-mono text-[10px] font-bold text-white">
                      {selectedEntity.impact_type.toUpperCase()} IMPACT
                    </span>
                    <span className="rounded bg-[#ECEAE2] px-2 py-0.5 font-mono text-[10px] text-[#465342]">
                      Depth: {selectedEntity.depth}
                    </span>
                    <span className="text-[10px] text-[#777B72]">
                      Confidence: {Math.round((selectedEntity.confidence ?? 1) * 100)}%
                    </span>
                  </div>
                  <h3 className="mt-2 font-mono text-base font-bold text-[#303A32]">{selectedEntity.name}</h3>
                  <p className="mt-0.5 font-mono text-xs text-[#52634D]">{selectedEntity.file_path}</p>
                </div>

                {/* Explanation */}
                <div className="rounded-lg bg-[#FAF9F5] p-3 text-xs leading-relaxed text-[#303A32]">
                  <span className="text-[11px] font-semibold text-[#777B72]">Propagation Explanation</span>
                  <p className="mt-1">{selectedEntity.explanation}</p>
                </div>

                {/* Relationship */}
                <div className="rounded-lg bg-[#FAF9F5] p-3 text-[11px]">
                  <span className="font-semibold text-[#777B72]">Relationship Type</span>
                  <p className="mt-0.5 font-mono font-bold text-[#303A32]">{selectedEntity.relationship}</p>
                </div>

                {/* Evidence Spans */}
                {selectedEntity.evidence?.length > 0 && (
                  <div>
                    <h5 className="mb-1.5 font-semibold text-[#777B72]">Evidence References</h5>
                    <div className="space-y-1 rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-2.5 font-mono text-[10px] text-[#303A32]">
                      {selectedEntity.evidence.map((ev, i) => (
                        <div key={i} className="break-all">{ev}</div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#92958A]">
                Select an impacted entity to inspect how changes propagate through the codebase.
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
          <Flame className="size-8 text-[#52634D]" />
          <p className="text-sm font-semibold text-[#303A32]">Select a target file to calculate blast radius</p>
          <p className="max-w-md text-xs text-[#777B72]">
            Antigravity Static Impact Engine traces upstream callers, dependent classes, API endpoints, and database models across the dependency graph.
          </p>
        </div>
      )}
    </div>
  );
}
