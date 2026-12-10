"use client";

import { ArchitectureSelect } from "../architecture-select";

import { useEffect, useState } from "react";
import {
  Search,
  AlertTriangle,
  RotateCw,
  FileCode2,
  Lock,
  Copy,
  Check,
  Code2,
  Server,
  Layers,
  GitBranch,
  Route,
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
  GET: { bg: "bg-[#DCEBDD]", text: "text-[#356B4B]", border: "border-[#A7F3D0]" },
  POST: { bg: "bg-[#E0E9F2]", text: "text-[#47658A]", border: "border-[#BFDBFE]" },
  PUT: { bg: "bg-[#F4E8D0]", text: "text-[#94612D]", border: "border-[#FDE68A]" },
  PATCH: { bg: "bg-[#EAE2F0]", text: "text-[#70568D]", border: "border-[#E9D5FF]" },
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

        setSummary(sumRes.success ? sumRes.data : null);
        if (endRes.success) {
          setEndpointsData(endRes.data);
          setSelectedEndpoint((previous) =>
            endRes.data.endpoints.find((ep) => ep.endpoint_id === previous?.endpoint_id)
            ?? endRes.data.endpoints[0] ?? null
          );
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

  const handleCopyPath = async (path: string, id: string) => {
    try {
      await navigator.clipboard.writeText(path);
    } catch {
      setCopiedId(null);
      return;
    }
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  if (loading && !endpointsData) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-[24px] border border-white/80 bg-white/60 p-8 backdrop-blur-xl text-center">
        <RotateCw className="size-8 animate-spin text-[#40583E]" />
        <p className="text-sm font-medium text-[#304831]">Discovering API routes across frameworks...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-[24px] border border-white/80 bg-white/60 p-8 backdrop-blur-xl text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#304831]">Failed to load API endpoints</p>
        <p className="text-xs text-[#526B50]">{error}</p>
      </div>
    );
  }

  const endpoints = endpointsData?.endpoints ?? [];
  const frameworks = summary?.frameworks ?? [];

  return (
    <div className="space-y-5">
      <div>
        <p className="text-xs font-bold uppercase tracking-[0.18em] text-[#657B5D]">Interface intelligence</p>
        <h3 className="mt-1 text-2xl font-bold tracking-tight text-[#304831]">API Endpoints</h3>
        <p className="mt-1 text-sm text-[#526B50]">Explore discovered routes, handlers, parameters and authentication indicators.</p>
      </div>
      {/* Summary Header Cards */}
      {summary && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="min-w-0 rounded-[22px] border border-white/90 bg-gradient-to-br from-[#F7FAF3] to-[#BCD2AE] p-4 shadow-[0_8px_24px_rgba(48,72,49,0.08)] backdrop-blur-xl">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><Route className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Total Routes</span>
            <p className="mt-1 text-3xl font-bold tabular-nums text-[#304831]">{summary.total_endpoints}</p>
          </div>
          <div className="min-w-0 rounded-[22px] border border-white/90 bg-gradient-to-br from-[#FFFEFA] to-[#E1EBD7] p-4 shadow-[0_8px_24px_rgba(48,72,49,0.08)] backdrop-blur-xl">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><Layers className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Frameworks</span>
            <p className="mt-2 break-words text-sm font-bold text-[#356B4B]">
              {frameworks.length > 0 ? frameworks.join(", ") : "None detected"}
            </p>
          </div>
          <div className="min-w-0 rounded-[22px] border border-white/90 bg-gradient-to-br from-[#FFFEFA] to-[#E8DDC7] p-4 shadow-[0_8px_24px_rgba(48,72,49,0.08)] backdrop-blur-xl">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><Copy className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Duplicate Routes</span>
            <p className={`mt-1 text-3xl font-bold tabular-nums ${summary.total_duplicates > 0 ? "text-[#B94D43]" : "text-[#356B4B]"}`}>
              {summary.total_duplicates}
            </p>
          </div>
          <div className="min-w-0 rounded-[22px] border border-white/90 bg-gradient-to-br from-[#EAF1E4] to-[#C8DBB9] p-4 shadow-[0_8px_24px_rgba(48,72,49,0.08)] backdrop-blur-xl">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><GitBranch className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Dynamic Routes</span>
            <p className="mt-1 text-3xl font-bold tabular-nums text-[#47658A]">{summary.total_dynamic}</p>
          </div>
        </div>
      )}

      {/* Search & Filter Toolbar */}
      <div className="relative z-30 flex flex-wrap items-center justify-between gap-3 rounded-[22px] border border-white/90 bg-gradient-to-r from-[#E1EBD7] via-[#F4F2E9] to-[#E9DFC9] p-4 shadow-sm backdrop-blur-xl">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-[#526B50]" />
            <input
              type="text"
              placeholder="Search route (e.g. /api/users)..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-10 w-full rounded-xl border border-white/90 bg-white/75 pl-9 pr-3 text-sm text-[#304831] placeholder:text-[#657B5D] focus:border-[#71866A] focus:outline-none focus:ring-2 focus:ring-[#71866A]/25 sm:w-72"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <ArchitectureSelect
              ariaLabel="HTTP method"
              value={selectedMethod}
              onChange={setSelectedMethod}
              options={[
                { value: "all", label: "All Methods" },
                { value: "GET", label: "GET" },
                { value: "POST", label: "POST" },
                { value: "PUT", label: "PUT" },
                { value: "PATCH", label: "PATCH" },
                { value: "DELETE", label: "DELETE" },
              ]}
            />

            {frameworks.length > 0 && (
              <ArchitectureSelect
                ariaLabel="API framework"
                value={selectedFramework}
                onChange={setSelectedFramework}
                options={[
                  { value: "all", label: "All Frameworks" },
                  ...frameworks.map((fw) => ({ value: fw, label: fw })),
                ]}
              />
            )}
          </div>
        </div>

        <div className="text-xs text-[#526B50]">
          Showing <strong className="font-semibold text-[#304831]">{endpoints.length}</strong> routes
        </div>
      </div>

      {/* Main Grid: Endpoints Table + Detail Drawer */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Route List */}
        <div className="flex min-h-[420px] min-w-0 max-h-[640px] flex-col overflow-hidden rounded-[24px] border border-white/90 bg-gradient-to-br from-[#E8F0E1]/90 to-[#C8DBB9]/75 shadow-[0_10px_30px_rgba(48,72,49,0.09)] backdrop-blur-xl lg:col-span-7">
          <div className="bg-gradient-to-r from-[#304831] to-[#71866A] px-5 py-4">
            <h4 className="flex items-center gap-2 text-sm font-bold text-white"><Server className="size-4" />Discovered Endpoints</h4>
          </div>

          <div className="flex-1 space-y-2 overflow-y-auto p-3">
            {endpoints.length === 0 ? (
              <div className="flex min-h-[280px] flex-col items-center justify-center gap-3 p-6 text-center">
                <div className="flex size-14 items-center justify-center rounded-2xl border border-white bg-white/60 text-[#526B50]"><Server className="size-7" /></div>
                <p className="text-sm font-bold text-[#304831]">No matching endpoints</p>
                <p className="max-w-xs text-sm text-[#526B50]">No routes match the current search and filters. Try adjusting them.</p>
              </div>
            ) : (
              endpoints.map((ep) => {
                const isSelected = selectedEndpoint?.endpoint_id === ep.endpoint_id;
                const style = METHOD_STYLES[ep.http_method] || METHOD_STYLES.DEFAULT;

                return (
                  <div
                    key={ep.endpoint_id}
                    onClick={() => setSelectedEndpoint(ep)}
                    tabIndex={0}
                    role="group"
                    onKeyDown={(e) => {
                      if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) {
                        e.preventDefault();
                        setSelectedEndpoint(ep);
                      }
                    }}
                    className={`group flex cursor-pointer items-center justify-between gap-2 rounded-xl p-3 text-sm transition-all focus-visible:outline-2 focus-visible:outline-[#40583E] ${
                      isSelected
                        ? "border border-[#829B76] bg-white/95 text-[#304831] shadow-sm"
                        : "border border-white/60 bg-white/45 hover:bg-white/80"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span
                        className={`inline-flex w-16 shrink-0 items-center justify-center rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-bold ${style.bg} ${style.text} ${style.border}`}
                      >
                        {ep.http_method}
                      </span>
                      <div className="min-w-0">
                        <p className="truncate font-mono font-semibold text-[#304831]">{ep.route_path}</p>
                        <p className="truncate font-mono text-xs text-[#526B50]">
                          {ep.framework} &bull; {ep.handler_name}
                        </p>
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      {ep.auth_indicators?.length > 0 && (
                        <span title="Authentication indicators detected">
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
                        className="text-[#657B5D] opacity-80 group-hover:opacity-100 hover:text-[#304831]"
                        title="Copy route path"
                      >
                        {copiedId === ep.endpoint_id ? (
                          <Check className="size-3.5 text-[#356B4B]" />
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
        <div className="flex min-h-[420px] min-w-0 max-h-[640px] flex-col overflow-hidden rounded-[24px] border border-white/90 bg-[#FFFEFA]/80 shadow-[0_10px_30px_rgba(48,72,49,0.08)] backdrop-blur-xl lg:col-span-5">
          <div className="border-b border-[#CBD8C3] bg-gradient-to-r from-[#C8DBB9] to-[#E8EFDF] px-5 py-4">
            <h4 className="flex items-center gap-2 text-sm font-bold text-[#304831]"><FileCode2 className="size-4" />Endpoint Specification</h4>
          </div>

          {selectedEndpoint ? (
            <div className="flex-1 space-y-4 overflow-y-auto p-5 text-sm">
              {/* Route Path & Method Header */}
              <div className="rounded-2xl border border-[#D1DEC8] bg-gradient-to-br from-[#E1EBD7] to-[#F7F8F1] p-4">
                <div className="flex flex-wrap items-center gap-2">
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
                <h3 className="mt-2 break-all font-mono text-sm font-bold text-[#304831]">
                  {selectedEndpoint.route_path}
                </h3>
              </div>

              {/* Source & Handler Location */}
              <div className="space-y-1.5 rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3 text-xs">
                <div className="flex items-start gap-1 font-mono text-[#304831]">
                  <FileCode2 className="mt-0.5 size-3.5 shrink-0 text-[#40583E]" />
                  <span className="break-all">{selectedEndpoint.file_path}:{selectedEndpoint.start_line}</span>
                </div>
                <div className="flex items-center gap-1 font-mono text-[#526B50]">
                  <Code2 className="size-3.5 shrink-0 text-[#526B50]" />
                  <span>Handler: <strong className="text-[#304831]">{selectedEndpoint.handler_name}</strong></span>
                </div>
              </div>

              {/* Docstring */}
              {selectedEndpoint.docstring && (
                <div className="rounded-xl border border-[#E5DAC4] bg-[#F4EEDF] p-3">
                  <span className="text-xs font-semibold text-[#526B50]">Endpoint Documentation</span>
                  <p className="mt-1 whitespace-pre-wrap text-xs text-[#304831]">
                    {selectedEndpoint.docstring}
                  </p>
                </div>
              )}

              {/* Parameters */}
              <div>
                <h5 className="mb-2 font-semibold text-[#304831]">
                  Parameters ({selectedEndpoint.parameters?.length ?? 0})
                </h5>
                {selectedEndpoint.parameters && selectedEndpoint.parameters.length > 0 ? (
                  <div className="overflow-x-auto rounded-xl border border-[#CBD8C3]">
                    <table className="w-full text-left font-mono text-xs">
                      <thead className="border-b border-[#CBD8C3] bg-[#DCE8D4] text-[#40583E]">
                        <tr>
                          <th className="p-2">Name</th>
                          <th className="p-2">Location</th>
                          <th className="p-2">Type</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D5E0CE]">
                        {selectedEndpoint.parameters.map((param, i) => (
                          <tr key={i} className="hover:bg-[#FAF9F5]">
                            <td className="p-2 font-semibold text-[#304831]">
                              {param.name} {param.required && <span className="text-[#B94D43]">*</span>}
                            </td>
                            <td className="p-2 capitalize text-[#526B50]">{param.location}</td>
                            <td className="p-2 text-[#47658A]">{param.type_annotation || "any"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="italic text-[#657B5D]">No explicit parameters detected.</p>
                )}
              </div>

              {/* Auth Indicators & Middlewares */}
              <div className="space-y-2">
                <div className="rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3">
                  <span className="text-xs font-semibold text-[#526B50]">Auth Indicators</span>
                  <div className="mt-1 flex flex-wrap gap-1">
                    {selectedEndpoint.auth_indicators?.length > 0 ? (
                      selectedEndpoint.auth_indicators.map((ai, i) => (
                        <span key={i} className="rounded bg-[#FEF3C7] px-2 py-0.5 text-[10px] font-medium text-[#92400E]">
                          {ai}
                        </span>
                      ))
                    ) : (
                      <span className="text-[#657B5D]">No authentication indicators detected</span>
                    )}
                  </div>
                </div>

                {selectedEndpoint.middlewares?.length > 0 && (
                  <div className="rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3">
                    <span className="text-xs font-semibold text-[#526B50]">Middlewares</span>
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
            <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center text-sm text-[#526B50]">
              <div className="flex size-14 items-center justify-center rounded-2xl bg-[#E1EBD7] text-[#40583E]"><FileCode2 className="size-7" /></div>
              <p className="font-bold text-[#304831]">Endpoint details</p>
              <p>Select an endpoint to inspect its parameters, handler, and schemas.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}