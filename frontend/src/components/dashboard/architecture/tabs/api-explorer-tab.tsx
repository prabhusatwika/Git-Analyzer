"use client";

import React, { useEffect, useState } from "react";
import {
  Search,
  AlertTriangle,
  RotateCw,
  FileCode2,
  Lock,
  Copy,
  Check,
  Code2,
} from "lucide-react";

import {
  getApiSummaryAction,
  getApiEndpointsAction,
} from "@/lib/architecture/actions";
import type {
  ApiSummaryResponse,
  ApiEndpointsResponse,
  DiscoveredEndpointSchema,
} from "@/lib/api/architecture";

interface ApiExplorerTabProps {
  repositoryId: string;
}

const METHOD_STYLES: Record<string, { bg: string; text: string; border: string }> = {
  GET: { bg: "bg-[#ECFDF5]", text: "text-[#059669]", border: "border-[#A7F3D0]" },
  POST: { bg: "bg-[#EFF6FF]", text: "text-[#2563EB]", border: "border-[#BFDBFE]" },
  PUT: { bg: "bg-[#FFFBEB]", text: "text-[#D97706]", border: "border-[#FDE68A]" },
  PATCH: { bg: "bg-[#FAF5FF]", text: "text-[#7C3AED]", border: "border-[#E9D5FF]" },
  DELETE: { bg: "bg-[#FEF2F2]", text: "text-[#DC2626]", border: "border-[#FECACA]" },
  DEFAULT: { bg: "bg-[#F3F4F6]", text: "text-[#4B5563]", border: "border-[#E5E7EB]" },
};

export function ApiExplorerTab({ repositoryId }: ApiExplorerTabProps) {
  const [summary, setSummary] = useState<ApiSummaryResponse | null>(null);
  const [endpointsData, setEndpointsData] = useState<ApiEndpointsResponse | null>(null);
  const [selectedEndpoint, setSelectedEndpoint] = useState<DiscoveredEndpointSchema | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedMethod, setSelectedMethod] = useState<string>("all");
  const [selectedFramework, setSelectedFramework] = useState<string>("all");
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      setLoading(true);
      setError(null);
      try {
        const [sumRes, endRes] = await Promise.all([
          getApiSummaryAction(repositoryId),
          getApiEndpointsAction(repositoryId, {
            query: searchQuery || undefined,
            http_method: selectedMethod !== "all" ? selectedMethod : undefined,
            framework: selectedFramework !== "all" ? selectedFramework : undefined,
            limit: 200,
          }),
        ]);

        if (!isMounted) return;

        if (sumRes.success) setSummary(sumRes.data);
        if (endRes.success) {
          setEndpointsData(endRes.data);
          if (endRes.data.endpoints.length > 0 && !selectedEndpoint) {
            setSelectedEndpoint(endRes.data.endpoints[0]);
          }
        } else {
          setError(endRes.error);
        }
      } catch {
        if (isMounted) setError("Failed to fetch API discovery data.");
      } finally {
        if (isMounted) setLoading(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, [repositoryId, searchQuery, selectedMethod, selectedFramework]);

  const handleCopyPath = (path: string, id: string) => {
    navigator.clipboard.writeText(path);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  if (loading && !endpointsData) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#303A32]">Discovering API routes across frameworks...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#303A32]">Failed to load API endpoints</p>
        <p className="text-xs text-[#777B72]">{error}</p>
      </div>
    );
  }

  const endpoints = endpointsData?.endpoints ?? [];
  const frameworks = summary?.frameworks ?? [];

  return (
    <div className="space-y-4">
      {/* Summary Header Cards */}
      {summary && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Total Routes</span>
            <p className="mt-1 text-xl font-bold text-[#303A32]">{summary.total_endpoints}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Frameworks</span>
            <p className="mt-1 text-sm font-bold text-[#10B981]">
              {frameworks.length > 0 ? frameworks.join(", ") : "None detected"}
            </p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Duplicate Routes</span>
            <p className={`mt-1 text-xl font-bold ${summary.total_duplicates > 0 ? "text-[#EF4444]" : "text-[#10B981]"}`}>
              {summary.total_duplicates}
            </p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Dynamic Routes</span>
            <p className="mt-1 text-xl font-bold text-[#3B82F6]">{summary.total_dynamic}</p>
          </div>
        </div>
      )}

      {/* Search & Filter Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-4 shadow-xs">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-[#777B72]" />
            <input
              type="text"
              placeholder="Search route (e.g. /api/users)..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-9 w-60 rounded-lg border border-[#DEDCD1] bg-white pl-9 pr-3 text-xs text-[#303A32] placeholder:text-[#92958A] focus:border-[#52634D] focus:outline-none sm:w-72"
            />
          </div>

          <div className="flex items-center gap-2">
            <select
              value={selectedMethod}
              onChange={(e) => setSelectedMethod(e.target.value)}
              className="h-9 rounded-lg border border-[#DEDCD1] bg-white px-3 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
            >
              <option value="all">All Methods</option>
              <option value="GET">GET</option>
              <option value="POST">POST</option>
              <option value="PUT">PUT</option>
              <option value="PATCH">PATCH</option>
              <option value="DELETE">DELETE</option>
            </select>

            {frameworks.length > 0 && (
              <select
                value={selectedFramework}
                onChange={(e) => setSelectedFramework(e.target.value)}
                className="h-9 rounded-lg border border-[#DEDCD1] bg-white px-3 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
              >
                <option value="all">All Frameworks</option>
                {frameworks.map((fw) => (
                  <option key={fw} value={fw}>
                    {fw}
                  </option>
                ))}
              </select>
            )}
          </div>
        </div>

        <div className="text-xs text-[#777B72]">
          Showing <strong className="font-semibold text-[#303A32]">{endpoints.length}</strong> routes
        </div>
      </div>

      {/* Main Grid: Endpoints Table + Detail Drawer */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Route List */}
        <div className="flex max-h-[640px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-7">
          <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Discovered Endpoints</h4>
          </div>

          <div className="flex-1 space-y-1 overflow-y-auto p-2">
            {endpoints.length === 0 ? (
              <div className="p-8 text-center text-xs text-[#92958A]">No API endpoints match the selected filters.</div>
            ) : (
              endpoints.map((ep) => {
                const isSelected = selectedEndpoint?.endpoint_id === ep.endpoint_id;
                const style = METHOD_STYLES[ep.http_method] || METHOD_STYLES.DEFAULT;

                return (
                  <div
                    key={ep.endpoint_id}
                    onClick={() => setSelectedEndpoint(ep)}
                    className={`group flex cursor-pointer items-center justify-between rounded-lg p-2.5 text-xs transition-all ${
                      isSelected
                        ? "border border-[#52634D] bg-[#E5EBCF]/40 text-[#303A32]"
                        : "border border-transparent hover:bg-[#FAF9F5]"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span
                        className={`inline-flex w-16 shrink-0 items-center justify-center rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-bold ${style.bg} ${style.text} ${style.border}`}
                      >
                        {ep.http_method}
                      </span>
                      <div className="min-w-0">
                        <p className="truncate font-mono font-semibold text-[#303A32]">{ep.route_path}</p>
                        <p className="truncate font-mono text-[11px] text-[#777B72]">
                          {ep.framework} &bull; {ep.handler_name}
                        </p>
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      {ep.auth_indicators?.length > 0 && (
                        <span title="Protected by auth indicators">
                          <Lock className="size-3.5 text-[#F59E0B]" />
                        </span>
                      )}
                      {ep.is_duplicate && (
                        <span className="rounded bg-[#FEF2F2] px-1.5 py-0.5 text-[9px] font-semibold text-[#DC2626]">
                          Duplicate
                        </span>
                      )}
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleCopyPath(ep.route_path, ep.endpoint_id);
                        }}
                        className="text-[#92958A] opacity-0 group-hover:opacity-100 hover:text-[#303A32]"
                        title="Copy route path"
                      >
                        {copiedId === ep.endpoint_id ? (
                          <Check className="size-3.5 text-[#10B981]" />
                        ) : (
                          <Copy className="size-3.5" />
                        )}
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Route Details Panel */}
        <div className="flex max-h-[640px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-5">
          <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-5 py-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Endpoint Specification</h4>
          </div>

          {selectedEndpoint ? (
            <div className="flex-1 space-y-4 overflow-y-auto p-5 text-xs">
              {/* Route Path & Method Header */}
              <div className="border-b border-[#DEDCD1] pb-3">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded px-2 py-0.5 font-mono text-xs font-bold ${
                      METHOD_STYLES[selectedEndpoint.http_method]?.bg || "bg-gray-100"
                    } ${METHOD_STYLES[selectedEndpoint.http_method]?.text || "text-gray-800"}`}
                  >
                    {selectedEndpoint.http_method}
                  </span>
                  <span className="rounded bg-[#ECEAE2] px-2 py-0.5 font-mono text-[10px] text-[#465342]">
                    {selectedEndpoint.framework}
                  </span>
                  {selectedEndpoint.is_duplicate && (
                    <span className="rounded bg-[#FEF2F2] px-1.5 py-0.5 text-[10px] font-semibold text-[#DC2626]">
                      Duplicate Path Conflict
                    </span>
                  )}
                </div>
                <h3 className="mt-2 break-all font-mono text-sm font-bold text-[#303A32]">
                  {selectedEndpoint.route_path}
                </h3>
              </div>

              {/* Source & Handler Location */}
              <div className="space-y-1.5 rounded-lg bg-[#FAF9F5] p-3 text-[11px]">
                <div className="flex items-start gap-1 font-mono text-[#303A32]">
                  <FileCode2 className="mt-0.5 size-3.5 shrink-0 text-[#52634D]" />
                  <span className="break-all">{selectedEndpoint.file_path}:{selectedEndpoint.start_line}</span>
                </div>
                <div className="flex items-center gap-1 font-mono text-[#777B72]">
                  <Code2 className="size-3.5 shrink-0 text-[#777B72]" />
                  <span>Handler: <strong className="text-[#303A32]">{selectedEndpoint.handler_name}</strong></span>
                </div>
              </div>

              {/* Docstring */}
              {selectedEndpoint.docstring && (
                <div className="rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3">
                  <span className="text-[11px] font-semibold text-[#777B72]">Endpoint Documentation</span>
                  <p className="mt-1 whitespace-pre-wrap text-[11px] text-[#303A32]">
                    {selectedEndpoint.docstring}
                  </p>
                </div>
              )}

              {/* Parameters */}
              <div>
                <h5 className="mb-2 font-semibold text-[#303A32]">
                  Parameters ({selectedEndpoint.parameters?.length ?? 0})
                </h5>
                {selectedEndpoint.parameters && selectedEndpoint.parameters.length > 0 ? (
                  <div className="overflow-hidden rounded-lg border border-[#DEDCD1]">
                    <table className="w-full text-left font-mono text-[11px]">
                      <thead className="border-b border-[#DEDCD1] bg-[#F4F2E9] text-[#777B72]">
                        <tr>
                          <th className="p-2">Name</th>
                          <th className="p-2">Location</th>
                          <th className="p-2">Type</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#DEDCD1]">
                        {selectedEndpoint.parameters.map((param, i) => (
                          <tr key={i} className="hover:bg-[#FAF9F5]">
                            <td className="p-2 font-semibold text-[#303A32]">
                              {param.name} {param.required && <span className="text-[#EF4444]">*</span>}
                            </td>
                            <td className="p-2 capitalize text-[#777B72]">{param.location}</td>
                            <td className="p-2 text-[#3B82F6]">{param.type_annotation || "any"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="italic text-[#92958A]">No explicit parameters detected.</p>
                )}
              </div>

              {/* Auth Indicators & Middlewares */}
              <div className="space-y-2">
                <div className="rounded-lg bg-[#FAF9F5] p-3">
                  <span className="text-[11px] font-semibold text-[#777B72]">Auth Indicators</span>
                  <div className="mt-1 flex flex-wrap gap-1">
                    {selectedEndpoint.auth_indicators?.length > 0 ? (
                      selectedEndpoint.auth_indicators.map((ai, i) => (
                        <span key={i} className="rounded bg-[#FEF3C7] px-2 py-0.5 text-[10px] font-medium text-[#92400E]">
                          {ai}
                        </span>
                      ))
                    ) : (
                      <span className="text-[#92958A]">No authentication indicators detected</span>
                    )}
                  </div>
                </div>

                {selectedEndpoint.middlewares?.length > 0 && (
                  <div className="rounded-lg bg-[#FAF9F5] p-3">
                    <span className="text-[11px] font-semibold text-[#777B72]">Middlewares</span>
                    <div className="mt-1 flex flex-wrap gap-1">
                      {selectedEndpoint.middlewares.map((mw, i) => (
                        <span key={i} className="rounded bg-[#ECEAE2] px-2 py-0.5 text-[10px] font-medium text-[#465342]">
                          {mw}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#92958A]">
              Select an endpoint to inspect its parameters, handler, and schemas.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
