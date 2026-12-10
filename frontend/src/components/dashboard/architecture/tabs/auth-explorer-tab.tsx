"use client";

import { ArchitectureSelect } from "../architecture-select";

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

        setOverview(overRes.success ? overRes.data : null);
        setProvidersData(provRes.success ? provRes.data : null);
        setDiagnosticsData(diagRes.success ? diagRes.data : null);

        if (routRes.success) {
          setRoutesData(routRes.data);
          setSelectedRoute((previous) => routRes.data.routes.find((route) => route.endpoint_id === previous?.endpoint_id) ?? routRes.data.routes[0] ?? null);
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
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-2xl border border-white/90 bg-gradient-to-br from-[#FFFEFA] to-[#DCE8D4] p-8 text-center shadow-sm">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#304831]">Analyzing authentication postures, RBAC & guard chains...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-2xl border border-white/90 bg-gradient-to-br from-[#FFFEFA] to-[#DCE8D4] p-8 text-center shadow-sm">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#304831]">Failed to load authentication posture</p>
        <p className="text-xs text-[#526B50]">{error}</p>
      </div>
    );
  }

  const routes = routesData?.routes ?? [];
  const providers = providersData?.providers ?? [];
  const findings = diagnosticsData?.findings ?? [];

  return (
    <div className="space-y-5">
      <div>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[#657B5D]">Security intelligence</p>
        <h2 className="mt-1 text-2xl font-bold tracking-tight text-[#304831]">Auth &amp; Security</h2>
        <p className="mt-1 text-sm text-[#526B50]">Explore route classifications, authentication providers and static security findings.</p>
      </div>
      {/* Mandatory Heuristic Disclaimer Alert */}
      <div className="flex items-start gap-3 rounded-2xl border border-[#D8CDB5] bg-gradient-to-r from-[#F4EEDF] to-[#FFFEFA]/80 p-4 text-sm text-[#465342]">
        <Info className="mt-0.5 size-4 shrink-0 text-[#52634D]" />
        <div>
          <strong className="font-semibold text-[#304831]">Static Heuristic Analysis:</strong> Findings reflect static AST parsing, decorator inspections, and middleware guard chains. They do not constitute a formal proof of runtime authorization or security.
        </div>
      </div>

      {/* Top Posture Metrics Bar */}
      {overview && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-2xl border border-white/80 bg-gradient-to-br from-[#F7FAF3] to-[#BCD2AE] p-4 shadow-sm backdrop-blur-md transition-shadow hover:shadow-md">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white"><Lock className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Protected Routes</span>
            <p className="mt-1 text-xl font-bold text-[#166534]">{overview.protected_routes}</p>
          </div>
          <div className="rounded-2xl border border-white/80 bg-gradient-to-br from-[#FFFEFA] to-[#DCE8D4] p-4 shadow-sm backdrop-blur-md transition-shadow hover:shadow-md">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white"><Unlock className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Explicit Public</span>
            <p className="mt-1 text-xl font-bold text-[#1E40AF]">{overview.public_routes}</p>
          </div>
          <div className="rounded-2xl border border-white/80 bg-gradient-to-br from-[#F8FAF5] to-[#C8DBB9] p-4 shadow-sm backdrop-blur-md transition-shadow hover:shadow-md">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white"><ShieldAlert className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Unprotected Routes</span>
            <p className={`mt-1 text-xl font-bold ${overview.unprotected_routes > 0 ? "text-[#991B1B]" : "text-[#304831]"}`}>
              {overview.unprotected_routes}
            </p>
          </div>
          <div className="rounded-2xl border border-white/80 bg-gradient-to-br from-[#FFFEFA] to-[#E8DDC7] p-4 shadow-sm backdrop-blur-md transition-shadow hover:shadow-md">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white"><AlertTriangle className="size-4" /></div>
            <span className="text-xs font-semibold uppercase tracking-wider text-[#526B50]">Security Findings</span>
            <p className={`mt-1 text-xl font-bold ${overview.total_findings > 0 ? "text-[#B45309]" : "text-[#304831]"}`}>
              {overview.total_findings}
            </p>
          </div>
        </div>
      )}

      {/* Sub-view Selector & Filters */}
      <div className="relative z-30 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/80 bg-gradient-to-r from-[#DCE8D4] via-[#F5F3EC] to-[#E8DDC7] p-3 shadow-sm backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-1 rounded-xl bg-white/40 p-1 text-sm">
          <button
            onClick={() => setActiveSubView("routes")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "routes"
                ? "bg-gradient-to-r from-[#304831] to-[#526B50] text-white shadow-sm"
                : "text-[#526B50] hover:text-[#304831]"
            }`}
          >
            <Lock className="size-3.5" />
            <span>Routes Classification ({routes.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("providers")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "providers"
                ? "bg-gradient-to-r from-[#304831] to-[#526B50] text-white shadow-sm"
                : "text-[#526B50] hover:text-[#304831]"
            }`}
          >
            <Key className="size-3.5" />
            <span>Auth Providers ({providersData ? providers.length : "—"})</span>
          </button>
          <button
            onClick={() => setActiveSubView("findings")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "findings"
                ? "bg-gradient-to-r from-[#304831] to-[#526B50] text-white shadow-sm"
                : "text-[#526B50] hover:text-[#304831]"
            }`}
          >
            <AlertTriangle className="size-3.5" />
            <span>Security Diagnostics ({diagnosticsData ? findings.length : "—"})</span>
          </button>
        </div>

        {activeSubView === "routes" && (
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-[#526B50]" />
              <input
                type="text"
                placeholder="Search route..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="h-10 w-44 rounded-xl border border-white/90 bg-white/70 pl-8 pr-2.5 text-xs text-[#304831] focus:border-[#52634D] focus:outline-none"
              />
            </div>
            <ArchitectureSelect
              ariaLabel="Route classification"
              value={statusFilter}
              onChange={setStatusFilter}
              options={[
                { value: "all", label: "All Classifications" },
                { value: "protected", label: "Protected" },
                { value: "public", label: "Public" },
                { value: "unprotected", label: "Unprotected" },
                { value: "ambiguous", label: "Ambiguous" },
              ]}
            />
          </div>
        )}
      </div>

      {/* Sub-view 1: Routes Classification */}
      {activeSubView === "routes" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Routes Table */}
          <div className="flex min-h-[340px] max-h-[620px] min-w-0 flex-col overflow-hidden rounded-2xl border border-white/80 bg-gradient-to-br from-[#E8F0E1] to-[#C8DBB9] shadow-sm backdrop-blur-md lg:col-span-6">
            <div className="bg-gradient-to-r from-[#304831] to-[#71866A] px-4 py-4">
              <h4 className="text-sm font-semibold text-white">Route Security Classification</h4>
            </div>

            <div className="flex-1 space-y-1 overflow-y-auto p-2">
              {routes.length === 0 ? (
                <div className="flex flex-col items-center gap-3 p-10 text-center text-sm text-[#526B50]"><Search className="size-7" /><strong>No matching routes</strong><span>Try another search or classification filter.</span></div>
              ) : (
                routes.map((rt) => {
                  const isSelected = selectedRoute?.endpoint_id === rt.endpoint_id;
                  const badge = STATUS_BADGES[rt.protection_status] || STATUS_BADGES.ambiguous;
                  const Icon = badge.icon;

                  return (
                    <div
                      key={rt.endpoint_id}
                      onClick={() => setSelectedRoute(rt)}
                      role="button"
                      tabIndex={0}
                      aria-pressed={isSelected}
                      onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); setSelectedRoute(rt); } }}
                      className={`group flex cursor-pointer items-center justify-between rounded-xl p-3 text-sm transition-all focus-visible:outline-2 focus-visible:outline-[#40583E] ${
                        isSelected
                          ? "border border-[#829B76] bg-white/95 text-[#304831] shadow-sm"
                          : "border border-white/60 bg-white/45 hover:bg-white/80"
                      }`}
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-bold text-[#304831]">{rt.http_method}</span>
                          <span className="truncate font-mono font-medium text-[#304831]">{rt.route_path}</span>
                        </div>
                        <p className="truncate font-mono text-xs text-[#526B50]">
                          {rt.framework} &bull; {rt.handler_name}
                        </p>
                      </div>

                      <div className="flex shrink-0 items-center gap-1.5">
                        <span
                          className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-xs font-semibold ${badge.bg} ${badge.text}`}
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
          <div className="flex min-h-[340px] max-h-[620px] min-w-0 flex-col overflow-hidden rounded-2xl border border-white/90 bg-[#FFFEFA]/85 shadow-sm backdrop-blur-md lg:col-span-6">
            <div className="bg-gradient-to-r from-[#C8DBB9] to-[#E8EFDF] px-5 py-4">
              <h4 className="text-sm font-semibold text-[#304831]">Route Security Posture</h4>
            </div>

            {selectedRoute ? (
              <div className="flex-1 space-y-4 overflow-y-auto p-5 text-sm">
                <div className="rounded-xl border border-[#D1DEC8] bg-gradient-to-br from-[#E1EBD7] to-[#F7F8F1] p-4">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-bold text-[#304831]">{selectedRoute.http_method}</span>
                    <span
                      className={`rounded px-2 py-0.5 font-mono text-xs font-bold ${
                        STATUS_BADGES[selectedRoute.protection_status]?.bg ?? "bg-gray-100"
                      } ${STATUS_BADGES[selectedRoute.protection_status]?.text ?? "text-gray-800"}`}
                    >
                      {selectedRoute.protection_status.toUpperCase()}
                    </span>
                    <span className="text-xs text-[#526B50]">
                      Confidence: {selectedRoute.confidence == null ? "Unavailable" : `${Math.round(selectedRoute.confidence * 100)}%`}
                    </span>
                  </div>
                  <h3 className="mt-1 break-all font-mono text-sm font-bold text-[#304831]">
                    {selectedRoute.route_path}
                  </h3>
                </div>

                <div className="rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3 text-xs">
                  <p className="font-mono text-[#304831]">
                    Location: {selectedRoute.file_path}:{selectedRoute.start_line}
                  </p>
                  <p className="mt-0.5 font-mono text-[#526B50]">Handler: {selectedRoute.handler_name}</p>
                </div>

                {/* Guard Chain */}
                <div>
                  <h5 className="mb-1.5 font-semibold text-[#304831]">Guard Chain & Middlewares</h5>
                  {selectedRoute.guard_chain?.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {selectedRoute.guard_chain.map((g, i) => (
                        <span key={i} className="rounded-md border border-[#DEDCD1] bg-[#FAF9F5] px-2 py-1 font-mono text-xs text-[#304831]">
                          {g}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="italic text-[#657B5D]">No explicit security guard chain detected.</p>
                  )}
                </div>

                {/* Mechanisms & Requirements */}
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3">
                    <span className="text-xs font-semibold text-[#526B50]">Mechanisms</span>
                    <ul className="mt-1 space-y-1 font-mono text-xs text-[#304831]">
                      {selectedRoute.mechanisms?.length > 0 ? (
                        selectedRoute.mechanisms.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li className="text-[#657B5D]">None</li>
                      )}
                    </ul>
                  </div>

                  <div className="rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3">
                    <span className="text-xs font-semibold text-[#526B50]">Required Roles/Perms</span>
                    <ul className="mt-1 space-y-1 font-mono text-xs text-[#304831]">
                      {selectedRoute.roles_required?.length > 0 ? (
                        selectedRoute.roles_required.map((r, i) => <li key={i}>{r}</li>)
                      ) : (
                        <li className="text-[#657B5D]">None</li>
                      )}
                    </ul>
                  </div>
                </div>

                {/* Evidence */}
                {(() => {
                  const evidenceItems = normalizeAuthEvidence(selectedRoute.evidence);
                  return (
                    <div>
                      <h5 className="mb-1.5 font-semibold text-[#526B50]">Evidence Spans</h5>
                      {evidenceItems.length > 0 ? (
                        <div className="space-y-1 rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-2.5 font-mono text-xs text-[#304831]">
                          {evidenceItems.map((ev, i) => (
                            <div key={i} className="break-all">{ev}</div>
                          ))}
                        </div>
                      ) : (
                        <p className="italic text-[#657B5D]">No evidence spans recorded for this route.</p>
                      )}
                    </div>
                  );
                })()}
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#657B5D]">
                Select a route to view its guard chain and authorization requirements.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Sub-view 2: Auth Providers */}
      {activeSubView === "providers" && (
        <div className="rounded-2xl border border-white/90 bg-[#FFFEFA]/85 p-5 shadow-sm backdrop-blur-md">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#304831]">
            Detected Authentication Providers ({providersData ? providers.length : "—"})
          </h4>
          {!providersData ? (
            <p className="p-8 text-center text-sm text-[#526B50]">Authentication provider data is unavailable.</p>
          ) : providers.length === 0 ? (
            <p className="p-8 text-center text-xs text-[#657B5D]">No authentication providers detected in codebase.</p>
          ) : (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {providers.map((prov) => (
                <div key={prov.provider_id} className="rounded-xl border border-white/90 bg-gradient-to-br from-[#F7FAF3] to-[#DCE8D4] p-4 text-sm shadow-sm">
                  <div className="flex items-center justify-between font-semibold text-[#304831]">
                    <span className="font-mono text-sm">{prov.name}</span>
                    <span className="rounded bg-[#ECEAE2] px-2 py-0.5 font-mono text-xs text-[#465342]">
                      {prov.provider_type}
                    </span>
                  </div>
                  <p className="mt-2 font-mono text-xs text-[#52634D]">{prov.file_path}:{prov.line_number}</p>
                  {prov.mechanisms?.length > 0 && (
                    <div className="mt-3">
                      <span className="text-xs font-semibold text-[#526B50]">Mechanisms:</span>
                      <div className="mt-1 flex flex-wrap gap-1">
                        {prov.mechanisms.map((m, i) => (
                          <span key={i} className="rounded bg-white px-1.5 py-0.5 font-mono text-xs text-[#304831] shadow-2xs">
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
        <div className="rounded-2xl border border-white/90 bg-[#FFFEFA]/85 p-5 shadow-sm backdrop-blur-md">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#304831]">
            Security Diagnostic Warnings ({diagnosticsData ? findings.length : "—"})
          </h4>
          {!diagnosticsData ? (
            <p className="p-8 text-center text-sm text-[#526B50]">Security diagnostic data is unavailable.</p>
          ) : findings.length === 0 ? (
            <div className="flex items-center gap-2 p-8 text-xs text-[#166534]">
              <CheckCircle2 className="size-4" />
              <span>No heuristic authentication warnings detected. This does not establish runtime security.</span>
            </div>
          ) : (
            <div className="space-y-3">
              {findings.map((f) => (
                <div key={f.finding_id} className="rounded-xl border border-[#E3CFA4] bg-gradient-to-br from-[#FFFEFA] to-[#F4E8D0] p-4 text-sm">
                  <div className="flex items-center justify-between font-semibold text-[#92400E]">
                    <span className="capitalize">{f.category}</span>
                    <span className="rounded bg-[#FEF3C7] px-2 py-0.5 text-xs uppercase font-bold text-[#B45309]">
                      {f.severity}
                    </span>
                  </div>
                  <p className="mt-1 text-[#78350F]">{f.message}</p>
                  <p className="mt-2 font-mono text-xs text-[#92400E]">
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