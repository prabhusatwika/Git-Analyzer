"use client";

import React, { useEffect, useState } from "react";
import {
  ShieldAlert,
  Lock,
  Unlock,
  AlertTriangle,
  RotateCw,
  Search,
  CheckCircle2,
  HelpCircle,
  Key,
  Info,
} from "lucide-react";

import {
  getAuthOverviewAction,
  getAuthProvidersAction,
  getAuthRoutesAction,
  getAuthDiagnosticsAction,
} from "@/lib/architecture/actions";
import { normalizeAuthEvidence } from "@/lib/architecture/auth-evidence.mjs";
import type {
  AuthOverviewResponse,
  AuthProvidersResponse,
  ProtectedRoutesResponse,
  AuthDiagnosticsResponse,
  ProtectedEndpointSchema,
} from "@/lib/api/architecture";

interface AuthExplorerTabProps {
  repositoryId: string;
}

const STATUS_BADGES: Record<string, { bg: string; text: string; label: string; icon: typeof Lock }> = {
  protected: { bg: "bg-[#DCFCE7]", text: "text-[#166534]", label: "Protected", icon: Lock },
  public: { bg: "bg-[#EFF6FF]", text: "text-[#1E40AF]", label: "Explicit Public", icon: Unlock },
  unprotected: { bg: "bg-[#FEE2E2]", text: "text-[#991B1B]", label: "Unprotected", icon: ShieldAlert },
  ambiguous: { bg: "bg-[#FEF3C7]", text: "text-[#92400E]", label: "Ambiguous Guard", icon: HelpCircle },
};

export function AuthExplorerTab({ repositoryId }: AuthExplorerTabProps) {
  const [overview, setOverview] = useState<AuthOverviewResponse | null>(null);
  const [providersData, setProvidersData] = useState<AuthProvidersResponse | null>(null);
  const [routesData, setRoutesData] = useState<ProtectedRoutesResponse | null>(null);
  const [diagnosticsData, setDiagnosticsData] = useState<AuthDiagnosticsResponse | null>(null);
  const [selectedRoute, setSelectedRoute] = useState<ProtectedEndpointSchema | null>(null);
  const [activeSubView, setActiveSubView] = useState<"routes" | "providers" | "findings">("routes");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<string>("all");

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      setLoading(true);
      setError(null);
      try {
        const [overRes, provRes, routRes, diagRes] = await Promise.all([
          getAuthOverviewAction(repositoryId),
          getAuthProvidersAction(repositoryId),
          getAuthRoutesAction(repositoryId, {
            search: searchQuery || undefined,
            protection_status: statusFilter !== "all" ? statusFilter : undefined,
            limit: 200,
          }),
          getAuthDiagnosticsAction(repositoryId),
        ]);

        if (!isMounted) return;

        if (overRes.success) setOverview(overRes.data);
        if (provRes.success) setProvidersData(provRes.data);
        if (diagRes.success) setDiagnosticsData(diagRes.data);

        if (routRes.success) {
          setRoutesData(routRes.data);
          if (routRes.data.routes.length > 0 && !selectedRoute) {
            setSelectedRoute(routRes.data.routes[0]);
          }
        } else {
          setError(routRes.error);
        }
      } catch {
        if (isMounted) setError("Failed to fetch authentication analysis.");
      } finally {
        if (isMounted) setLoading(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, [repositoryId, searchQuery, statusFilter]);

  if (loading && !routesData) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#303A32]">Analyzing authentication postures, RBAC & guard chains...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#303A32]">Failed to load authentication posture</p>
        <p className="text-xs text-[#777B72]">{error}</p>
      </div>
    );
  }

  const routes = routesData?.routes ?? [];
  const providers = providersData?.providers ?? [];
  const findings = diagnosticsData?.findings ?? [];

  return (
    <div className="space-y-4">
      {/* Mandatory Heuristic Disclaimer Alert */}
      <div className="flex items-start gap-3 rounded-xl border border-[#DEDCD1] bg-[#F4F2E9] p-4 text-xs text-[#465342]">
        <Info className="mt-0.5 size-4 shrink-0 text-[#52634D]" />
        <div>
          <strong className="font-semibold text-[#303A32]">Static Heuristic Analysis:</strong> Findings reflect static AST parsing, decorator inspections, and middleware guard chains. They do not constitute a formal proof of runtime authorization or security.
        </div>
      </div>

      {/* Top Posture Metrics Bar */}
      {overview && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Protected Routes</span>
            <p className="mt-1 text-xl font-bold text-[#166534]">{overview.protected_routes}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Explicit Public</span>
            <p className="mt-1 text-xl font-bold text-[#1E40AF]">{overview.public_routes}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Unprotected Routes</span>
            <p className={`mt-1 text-xl font-bold ${overview.unprotected_routes > 0 ? "text-[#991B1B]" : "text-[#166534]"}`}>
              {overview.unprotected_routes}
            </p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Security Findings</span>
            <p className={`mt-1 text-xl font-bold ${overview.total_findings > 0 ? "text-[#B45309]" : "text-[#166534]"}`}>
              {overview.total_findings}
            </p>
          </div>
        </div>
      )}

      {/* Sub-view Selector & Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3 shadow-xs">
        <div className="flex items-center gap-1 rounded-lg bg-[#F4F2E9] p-1 text-xs">
          <button
            onClick={() => setActiveSubView("routes")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "routes"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <Lock className="size-3.5" />
            <span>Routes Classification ({routes.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("providers")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "providers"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <Key className="size-3.5" />
            <span>Auth Providers ({providers.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("findings")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "findings"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <AlertTriangle className="size-3.5" />
            <span>Security Diagnostics ({findings.length})</span>
          </button>
        </div>

        {activeSubView === "routes" && (
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-[#777B72]" />
              <input
                type="text"
                placeholder="Search route..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="h-8 w-44 rounded-lg border border-[#DEDCD1] bg-white pl-8 pr-2.5 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
              />
            </div>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="h-8 rounded-lg border border-[#DEDCD1] bg-white px-2 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
            >
              <option value="all">All Classifications</option>
              <option value="protected">Protected</option>
              <option value="public">Public</option>
              <option value="unprotected">Unprotected</option>
              <option value="ambiguous">Ambiguous</option>
            </select>
          </div>
        )}
      </div>

      {/* Sub-view 1: Routes Classification */}
      {activeSubView === "routes" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Routes Table */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-6">
            <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Route Security Classification</h4>
            </div>

            <div className="flex-1 space-y-1 overflow-y-auto p-2">
              {routes.length === 0 ? (
                <div className="p-8 text-center text-xs text-[#92958A]">No routes match the selected filters.</div>
              ) : (
                routes.map((rt) => {
                  const isSelected = selectedRoute?.endpoint_id === rt.endpoint_id;
                  const badge = STATUS_BADGES[rt.protection_status] || STATUS_BADGES.ambiguous;
                  const Icon = badge.icon;

                  return (
                    <div
                      key={rt.endpoint_id}
                      onClick={() => setSelectedRoute(rt)}
                      className={`group flex cursor-pointer items-center justify-between rounded-lg p-2.5 text-xs transition-all ${
                        isSelected
                          ? "border border-[#52634D] bg-[#E5EBCF]/40 text-[#303A32]"
                          : "border border-transparent hover:bg-[#FAF9F5]"
                      }`}
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-bold text-[#303A32]">{rt.http_method}</span>
                          <span className="truncate font-mono font-medium text-[#303A32]">{rt.route_path}</span>
                        </div>
                        <p className="truncate font-mono text-[11px] text-[#777B72]">
                          {rt.framework} &bull; {rt.handler_name}
                        </p>
                      </div>

                      <div className="flex shrink-0 items-center gap-1.5">
                        <span
                          className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-[10px] font-semibold ${badge.bg} ${badge.text}`}
                        >
                          <Icon className="size-3" />
                          <span>{badge.label}</span>
                        </span>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {/* Route Detail Drawer */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-6">
            <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-5 py-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Route Security Posture</h4>
            </div>

            {selectedRoute ? (
              <div className="flex-1 space-y-4 overflow-y-auto p-5 text-xs">
                <div className="border-b border-[#DEDCD1] pb-3">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-bold text-[#303A32]">{selectedRoute.http_method}</span>
                    <span
                      className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
                        STATUS_BADGES[selectedRoute.protection_status]?.bg ?? "bg-gray-100"
                      } ${STATUS_BADGES[selectedRoute.protection_status]?.text ?? "text-gray-800"}`}
                    >
                      {selectedRoute.protection_status.toUpperCase()}
                    </span>
                    <span className="text-[10px] text-[#777B72]">
                      Confidence: {Math.round((selectedRoute.confidence ?? 1) * 100)}%
                    </span>
                  </div>
                  <h3 className="mt-1 break-all font-mono text-sm font-bold text-[#303A32]">
                    {selectedRoute.route_path}
                  </h3>
                </div>

                <div className="rounded-lg bg-[#FAF9F5] p-3 text-[11px]">
                  <p className="font-mono text-[#303A32]">
                    Location: {selectedRoute.file_path}:{selectedRoute.start_line}
                  </p>
                  <p className="mt-0.5 font-mono text-[#777B72]">Handler: {selectedRoute.handler_name}</p>
                </div>

                {/* Guard Chain */}
                <div>
                  <h5 className="mb-1.5 font-semibold text-[#303A32]">Guard Chain & Middlewares</h5>
                  {selectedRoute.guard_chain?.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {selectedRoute.guard_chain.map((g, i) => (
                        <span key={i} className="rounded-md border border-[#DEDCD1] bg-[#FAF9F5] px-2 py-1 font-mono text-[11px] text-[#303A32]">
                          {g}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="italic text-[#92958A]">No explicit security guard chain detected.</p>
                  )}
                </div>

                {/* Mechanisms & Requirements */}
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg bg-[#FAF9F5] p-3">
                    <span className="text-[11px] font-semibold text-[#777B72]">Mechanisms</span>
                    <ul className="mt-1 space-y-1 font-mono text-[10px] text-[#303A32]">
                      {selectedRoute.mechanisms?.length > 0 ? (
                        selectedRoute.mechanisms.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li className="text-[#92958A]">None</li>
                      )}
                    </ul>
                  </div>

                  <div className="rounded-lg bg-[#FAF9F5] p-3">
                    <span className="text-[11px] font-semibold text-[#777B72]">Required Roles/Perms</span>
                    <ul className="mt-1 space-y-1 font-mono text-[10px] text-[#303A32]">
                      {selectedRoute.roles_required?.length > 0 ? (
                        selectedRoute.roles_required.map((r, i) => <li key={i}>{r}</li>)
                      ) : (
                        <li className="text-[#92958A]">None</li>
                      )}
                    </ul>
                  </div>
                </div>

                {/* Evidence */}
                {(() => {
                  const evidenceItems = normalizeAuthEvidence(selectedRoute.evidence);
                  return (
                    <div>
                      <h5 className="mb-1.5 font-semibold text-[#777B72]">Evidence Spans</h5>
                      {evidenceItems.length > 0 ? (
                        <div className="space-y-1 rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-2.5 font-mono text-[10px] text-[#303A32]">
                          {evidenceItems.map((ev, i) => (
                            <div key={i} className="break-all">{ev}</div>
                          ))}
                        </div>
                      ) : (
                        <p className="italic text-[#92958A]">No evidence spans recorded for this route.</p>
                      )}
                    </div>
                  );
                })()}
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#92958A]">
                Select a route to view its guard chain and authorization requirements.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Sub-view 2: Auth Providers */}
      {activeSubView === "providers" && (
        <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#303A32]">
            Detected Authentication Providers ({providers.length})
          </h4>
          {providers.length === 0 ? (
            <p className="p-8 text-center text-xs text-[#92958A]">No authentication providers detected in codebase.</p>
          ) : (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {providers.map((prov) => (
                <div key={prov.provider_id} className="rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-4 text-xs">
                  <div className="flex items-center justify-between font-semibold text-[#303A32]">
                    <span className="font-mono text-sm">{prov.name}</span>
                    <span className="rounded bg-[#ECEAE2] px-2 py-0.5 font-mono text-[10px] text-[#465342]">
                      {prov.provider_type}
                    </span>
                  </div>
                  <p className="mt-2 font-mono text-[11px] text-[#52634D]">{prov.file_path}:{prov.line_number}</p>
                  {prov.mechanisms?.length > 0 && (
                    <div className="mt-3">
                      <span className="text-[10px] font-semibold text-[#777B72]">Mechanisms:</span>
                      <div className="mt-1 flex flex-wrap gap-1">
                        {prov.mechanisms.map((m, i) => (
                          <span key={i} className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-[#303A32] shadow-2xs">
                            {m}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Sub-view 3: Security Findings */}
      {activeSubView === "findings" && (
        <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#303A32]">
            Security Diagnostic Warnings ({findings.length})
          </h4>
          {findings.length === 0 ? (
            <div className="flex items-center gap-2 p-8 text-xs text-[#166534]">
              <CheckCircle2 className="size-4" />
              <span>Zero heuristic authentication warnings detected.</span>
            </div>
          ) : (
            <div className="space-y-3">
              {findings.map((f) => (
                <div key={f.finding_id} className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] p-4 text-xs">
                  <div className="flex items-center justify-between font-semibold text-[#92400E]">
                    <span className="capitalize">{f.category}</span>
                    <span className="rounded bg-[#FEF3C7] px-2 py-0.5 text-[10px] uppercase font-bold text-[#B45309]">
                      {f.severity}
                    </span>
                  </div>
                  <p className="mt-1 text-[#78350F]">{f.message}</p>
                  <p className="mt-2 font-mono text-[11px] text-[#92400E]">
                    {f.file_path}:{f.line_number}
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
