"use client";

import { ArchitectureSelect } from "../architecture-select";

import React, { useEffect, useState } from "react";
import {
  Database,
  Key,
  Link2,
  Search,
  RotateCw,
  AlertTriangle,
  History,
  Table as TableIcon,
  ArrowRight,
  ChevronRight,
} from "lucide-react";

import {
  getDatabaseOverviewAction,
  getDatabaseModelsAction,
  getDatabaseRelationshipsAction,
  getDatabaseMigrationsAction,
} from "@/lib/architecture/actions";
import type {
  DatabaseOverviewResponse,
  DatabaseModelsResponse,
  DatabaseRelationshipsResponse,
  DatabaseMigrationsResponse,
  DatabaseModelSchema,
} from "@/lib/api/architecture";

interface DatabaseExplorerTabProps {
  repositoryId: string;
}

export function DatabaseExplorerTab({ repositoryId }: DatabaseExplorerTabProps) {
  const [overview, setOverview] = useState<DatabaseOverviewResponse | null>(null);
  const [modelsData, setModelsData] = useState<DatabaseModelsResponse | null>(null);
  const [relationshipsData, setRelationshipsData] = useState<DatabaseRelationshipsResponse | null>(null);
  const [migrationsData, setMigrationsData] = useState<DatabaseMigrationsResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState<DatabaseModelSchema | null>(null);
  const [activeSubView, setActiveSubView] = useState<"models" | "relationships" | "migrations">("models");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedOrm, setSelectedOrm] = useState<string>("all");

  useEffect(() => {
    let isMounted = true;
    async function loadData() {
      setLoading(true);
      setError(null);
      try {
        const [overRes, modRes, relRes, migRes] = await Promise.all([
          getDatabaseOverviewAction(repositoryId),
          getDatabaseModelsAction(repositoryId, {
            query: searchQuery || undefined,
            orm_framework: selectedOrm !== "all" ? selectedOrm : undefined,
            limit: 200,
          }),
          getDatabaseRelationshipsAction(repositoryId),
          getDatabaseMigrationsAction(repositoryId),
        ]);

        if (!isMounted) return;

        setOverview(overRes.success ? overRes.data : null);
        setRelationshipsData(relRes.success ? relRes.data : null);
        setMigrationsData(migRes.success ? migRes.data : null);

        if (modRes.success) {
          setModelsData(modRes.data);
          setSelectedModel((previous) => modRes.data.models.find((model) => model.model_id === previous?.model_id) ?? modRes.data.models[0] ?? null);
        } else {
          setError(modRes.error);
        }
      } catch {
        if (isMounted) setError("Failed to fetch database schema.");
      } finally {
        if (isMounted) setLoading(false);
      }
    }
    loadData();
    return () => {
      isMounted = false;
    };
  }, [repositoryId, searchQuery, selectedOrm]);

  if (loading && !modelsData) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-2xl border border-white/90 bg-[#FFFEFA]/80 p-8 text-center shadow-sm backdrop-blur-md">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#304831]">Analyzing ORM models, tables & schema columns...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-2xl border border-white/90 bg-[#FFFEFA]/80 p-8 text-center shadow-sm backdrop-blur-md">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#304831]">Failed to load database schema</p>
        <p className="text-xs text-[#526B50]">{error}</p>
      </div>
    );
  }

  const models = modelsData?.models ?? [];
  const relationships = relationshipsData?.relationships ?? [];
  const migrations = migrationsData?.migrations ?? [];
  const orms = overview?.orm_frameworks ?? [];

  return (
    <div className="min-w-0 space-y-5">
      <div className="space-y-1">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[#657B5D]">Data architecture</p>
        <h3 className="text-2xl font-bold tracking-tight text-[#304831]">Database Schema</h3>
        <p className="text-sm text-[#526B50]">Explore discovered models, table structures, relationships and migrations.</p>
      </div>
      {/* Overview Stat Cards */}
      {overview && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="min-w-0 rounded-2xl border border-white/90 bg-gradient-to-br from-[#F7FAF3] to-[#BCD2AE] p-4 shadow-sm backdrop-blur-md transition-transform hover:-translate-y-0.5">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><Database className="size-4" /></div>
            <span className="text-xs font-semibold text-[#526B50]">Database Models</span>
            <p className="mt-1 text-xl font-bold text-[#304831]">{overview.total_models}</p>
          </div>
          <div className="min-w-0 rounded-2xl border border-white/90 bg-gradient-to-br from-[#FFFEFA] to-[#DCE8D4] p-4 shadow-sm backdrop-blur-md transition-transform hover:-translate-y-0.5">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><TableIcon className="size-4" /></div>
            <span className="text-xs font-semibold text-[#526B50]">ORMs Detected</span>
            <p className="mt-1 text-sm font-bold text-[#70568D]">
              {orms.length > 0 ? orms.join(", ") : "None detected"}
            </p>
          </div>
          <div className="min-w-0 rounded-2xl border border-white/90 bg-gradient-to-br from-[#F8FAF5] to-[#C8DBB9] p-4 shadow-sm backdrop-blur-md transition-transform hover:-translate-y-0.5">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><Link2 className="size-4" /></div>
            <span className="text-xs font-semibold text-[#526B50]">Relationships</span>
            <p className="mt-1 text-xl font-bold text-[#47658A]">{overview.total_relationships}</p>
          </div>
          <div className="min-w-0 rounded-2xl border border-white/90 bg-gradient-to-br from-[#FFFEFA] to-[#E8DDC7] p-4 shadow-sm backdrop-blur-md transition-transform hover:-translate-y-0.5">
            <div className="mb-3 flex size-9 items-center justify-center rounded-xl bg-[#40583E] text-white shadow-sm"><History className="size-4" /></div>
            <span className="text-xs font-semibold text-[#526B50]">Migrations Tracked</span>
            <p className="mt-1 text-xl font-bold text-[#356B4B]">{overview.total_migrations}</p>
          </div>
        </div>
      )}

      {/* Sub-view Selector & Filters */}
      <div className="relative z-30 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/90 bg-gradient-to-r from-[#DCE8D4]/90 via-[#F5F3EC]/90 to-[#E8DDC7]/80 p-3 shadow-sm backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/80 bg-white/50 p-1 text-sm">
          <button
            onClick={() => setActiveSubView("models")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-2 font-semibold transition-colors ${
              activeSubView === "models"
                ? "bg-[#40583E] text-white shadow-sm"
                : "text-[#526B50] hover:bg-white/70 hover:text-[#304831]"
            }`}
          >
            <TableIcon className="size-3.5" />
            <span>Models & Tables ({models.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("relationships")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-2 font-semibold transition-colors ${
              activeSubView === "relationships"
                ? "bg-[#40583E] text-white shadow-sm"
                : "text-[#526B50] hover:bg-white/70 hover:text-[#304831]"
            }`}
          >
            <Link2 className="size-3.5" />
            <span>Relationships ({relationships.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("migrations")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-2 font-semibold transition-colors ${
              activeSubView === "migrations"
                ? "bg-[#40583E] text-white shadow-sm"
                : "text-[#526B50] hover:bg-white/70 hover:text-[#304831]"
            }`}
          >
            <History className="size-3.5" />
            <span>Migrations ({migrations.length})</span>
          </button>
        </div>

        {activeSubView === "models" && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-[#526B50]" />
              <input
                type="text"
                placeholder="Search table..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="h-8 w-44 rounded-lg border border-[#DEDCD1] bg-white/80 pl-8 pr-2.5 text-xs text-[#304831] focus:border-[#52634D] focus:outline-none"
              />
            </div>
            {orms.length > 0 && (
              <ArchitectureSelect
                ariaLabel="ORM framework"
                value={selectedOrm}
                onChange={setSelectedOrm}
                options={[
                  { value: "all", label: "All ORMs" },
                  ...orms.map((o) => ({ value: o, label: o })),
                ]}
              />
            )}
          </div>
        )}
      </div>

      {/* Sub-view 1: Models & Schema Explorer */}
      {activeSubView === "models" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Models List */}
          <div className="flex min-h-[360px] min-w-0 max-h-[620px] flex-col overflow-hidden rounded-2xl border border-white/90 bg-gradient-to-br from-[#E8F0E1]/95 to-[#C8DBB9]/90 shadow-md backdrop-blur-md lg:col-span-5">
            <div className="bg-gradient-to-r from-[#304831] to-[#71866A] px-4 py-4 text-white">
              <h4 className="flex items-center gap-2 text-sm font-semibold text-white"><TableIcon className="size-4" />Discovered Tables</h4>
            </div>
            <div className="flex-1 space-y-1 overflow-y-auto p-2">
              {models.length === 0 ? (
                <div className="p-8 text-center text-xs text-[#657B5D]"><TableIcon className="mx-auto mb-3 size-8 text-[#71866A]" /><p className="font-semibold text-[#40583E]">No matching models</p><p className="mt-2 text-sm text-[#526B50]">No database models match the current search and filters.</p></div>
              ) : (
                models.map((mod) => {
                  const isSelected = selectedModel?.model_id === mod.model_id;
                  return (
                    <button
                      type="button"
                      aria-pressed={isSelected}
                      key={mod.model_id}
                      onClick={() => setSelectedModel(mod)}
                      className={`group flex w-full cursor-pointer items-center justify-between rounded-xl p-3 text-left text-sm transition-all focus-visible:outline-2 focus-visible:outline-[#40583E] ${
                        isSelected
                          ? "border border-[#829B76] bg-white/95 text-[#304831] shadow-sm"
                          : "border border-white/70 bg-white/40 hover:bg-white/80"
                      }`}
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-bold text-[#304831]">{mod.table_name || mod.model_name}</span>
                          <span className="rounded bg-[#ECEAE2] px-1.5 py-0.5 font-mono text-[9px] text-[#465342]">
                            {mod.orm_framework}
                          </span>
                        </div>
                        <p className="truncate font-mono text-xs text-[#526B50]">
                          Class: {mod.model_name} &bull; {mod.columns?.length ?? 0} cols
                        </p>
                      </div>
                      <ChevronRight className="size-3.5 shrink-0 text-[#657B5D]" />
                    </button>
                  );
                })
              )}
            </div>
          </div>

          {/* Model Columns & Schema Details */}
          <div className="flex min-h-[360px] min-w-0 max-h-[620px] flex-col overflow-hidden rounded-2xl border border-white/90 bg-[#FFFEFA]/85 shadow-md backdrop-blur-md lg:col-span-7">
            <div className="bg-gradient-to-r from-[#C8DBB9] to-[#E8EFDF] px-5 py-4">
              <h4 className="flex items-center gap-2 text-sm font-semibold text-[#304831]"><Database className="size-4" />Table Schema Specification</h4>
            </div>

            {selectedModel ? (
              <div className="flex-1 space-y-5 overflow-y-auto p-5 text-xs">
                {/* Header */}
                <div className="rounded-xl border border-[#D1DEC8] bg-gradient-to-br from-[#E1EBD7] to-[#F7F8F1] p-4">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-[#70568D] px-2 py-0.5 font-mono text-xs font-bold text-white">
                      {selectedModel.orm_framework}
                    </span>
                    <span className="font-mono text-xs text-[#526B50]">
                      Lines {selectedModel.start_line}–{selectedModel.end_line}
                    </span>
                  </div>
                  <h3 className="mt-2 break-all font-mono text-lg font-bold text-[#304831]">
                    {selectedModel.table_name || selectedModel.model_name}
                  </h3>
                  <p className="mt-0.5 font-mono text-xs text-[#52634D]">{selectedModel.file_path}</p>
                </div>

                {/* Columns Table */}
                <div>
                  <h5 className="mb-2 font-semibold text-[#304831]">Columns ({selectedModel.columns?.length ?? 0})</h5>
                  <div className="overflow-x-auto rounded-xl border border-[#D1DEC8]">
                    <table className="w-full text-left font-mono text-xs">
                      <thead className="border-b border-[#D1DEC8] bg-[#DCE8D4] text-[#40583E]">
                        <tr>
                          <th className="p-2">Name</th>
                          <th className="p-2">Type</th>
                          <th className="p-2">Attributes</th>
                          <th className="p-2">Foreign Key</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#DEDCD1]">
                        {selectedModel.columns?.map((col, idx) => (
                          <tr key={idx} className="hover:bg-[#FAF9F5]">
                            <td className="p-2 font-semibold text-[#304831]">
                              <div className="flex items-center gap-1.5">
                                {col.is_primary_key && (
                                  <span title="Primary Key">
                                    <Key className="size-3 text-[#94612D]" />
                                  </span>
                                )}
                                <span>{col.name}</span>
                              </div>
                            </td>
                            <td className="p-2 text-[#47658A]">{col.data_type}</td>
                            <td className="p-2 text-xs">
                              {col.is_primary_key && <span className="mr-1 text-[#94612D]">PK</span>}
                              {!col.is_nullable && <span className="mr-1 text-[#B94D43]">NOT NULL</span>}
                              {col.is_unique && <span className="text-[#356B4B]">UNIQUE</span>}
                            </td>
                            <td className="p-2 text-[#526B50]">
                              {col.foreign_key_target ? (
                                <span className="text-[#70568D]">&rarr; {col.foreign_key_target}</span>
                              ) : (
                                "—"
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Indexes & Constraints */}
                <div className="grid grid-cols-2 gap-3">
                  <div className="min-w-0 break-words rounded-xl border border-white/90 bg-gradient-to-br from-[#F8FAF4] to-[#E1EBD7] p-4">
                    <span className="text-xs font-semibold text-[#526B50]">
                      Indexes ({selectedModel.indexes?.length ?? 0})
                    </span>
                    <ul className="mt-1 space-y-1 font-mono text-xs text-[#304831]">
                      {selectedModel.indexes?.length > 0 ? (
                        selectedModel.indexes.map((idx, i) => (
                          <li key={i}>
                            {idx.name} ({idx.column_names.join(", ")})
                          </li>
                        ))
                      ) : (
                        <li className="italic text-[#657B5D]">No custom indexes defined</li>
                      )}
                    </ul>
                  </div>

                  <div className="min-w-0 break-words rounded-xl border border-white/90 bg-gradient-to-br from-[#F8FAF4] to-[#E1EBD7] p-4">
                    <span className="text-xs font-semibold text-[#526B50]">
                      Constraints ({selectedModel.constraints?.length ?? 0})
                    </span>
                    <ul className="mt-1 space-y-1 font-mono text-xs text-[#304831]">
                      {selectedModel.constraints?.length > 0 ? (
                        selectedModel.constraints.map((c, i) => (
                          <li key={i}>
                            {c.name} ({c.constraint_type})
                          </li>
                        ))
                      ) : (
                        <li className="italic text-[#657B5D]">No custom constraints defined</li>
                      )}
                    </ul>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#657B5D]">
                Select a table model to inspect its schema, columns, and foreign keys.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Sub-view 2: Relationships */}
      {activeSubView === "relationships" && (
        <div className="min-h-[300px] rounded-2xl border border-white/90 bg-[#FFFEFA]/85 p-5 shadow-md backdrop-blur-md">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#304831]">
            Model Entity-Relationship Graph ({relationships.length})
          </h4>
          {relationships.length === 0 ? (
            <p className="p-8 text-center text-xs text-[#657B5D]">{relationshipsData ? "No inter-model relationships detected." : "Relationship data is unavailable."}</p>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {relationships.map((rel, idx) => (
                <div key={idx} className="min-w-0 break-words rounded-xl border border-[#D1DEC8] bg-gradient-to-br from-[#F8FAF4] to-[#DCE8D4] p-4 text-sm shadow-sm">
                  <div className="flex items-center justify-between font-semibold text-[#304831]">
                    <span>{rel.source_model}</span>
                    <ArrowRight className="size-3.5 text-[#52634D]" />
                    <span>{rel.target_model}</span>
                  </div>
                  <div className="mt-2 flex items-center justify-between text-xs text-[#526B50]">
                    <span className="rounded bg-[#ECEAE2] px-1.5 py-0.5 font-medium text-[#465342]">
                      {rel.relationship_type}
                    </span>
                    {rel.foreign_key && <span className="font-mono text-[#70568D]">FK: {rel.foreign_key}</span>}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Sub-view 3: Migrations */}
      {activeSubView === "migrations" && (
        <div className="min-h-[300px] rounded-2xl border border-white/90 bg-[#FFFEFA]/85 p-5 shadow-md backdrop-blur-md">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#304831]">
            Database Migration History ({migrations.length})
          </h4>
          {migrations.length === 0 ? (
            <p className="p-8 text-center text-xs text-[#657B5D]">{migrationsData ? "No migration files identified in repository." : "Migration data is unavailable."}</p>
          ) : (
            <div className="space-y-2">
              {migrations.map((mig) => (
                <div
                  key={mig.migration_id}
                  className="flex items-center justify-between min-w-0 break-words rounded-xl border border-[#D1DEC8] bg-gradient-to-br from-[#F8FAF4] to-[#DCE8D4] p-4 text-sm shadow-sm"
                >
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-[#52634D] px-1.5 py-0.5 font-mono text-xs font-bold text-white">
                        #{mig.order_index}
                      </span>
                      <span className="font-mono font-semibold text-[#304831]">{mig.version_or_name}</span>
                      <span className="rounded bg-[#ECEAE2] px-1.5 py-0.5 text-xs text-[#465342]">
                        {mig.orm_framework}
                      </span>
                    </div>
                    <p className="font-mono text-xs text-[#526B50]">{mig.file_path}</p>
                  </div>

                  {mig.depends_on?.length > 0 && (
                    <div className="text-xs text-[#657B5D]">
                      Depends on: {mig.depends_on.join(", ")}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}