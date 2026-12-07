"use client";

import React, { useEffect, useState } from "react";
import {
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

        if (overRes.success) setOverview(overRes.data);
        if (relRes.success) setRelationshipsData(relRes.data);
        if (migRes.success) setMigrationsData(migRes.data);

        if (modRes.success) {
          setModelsData(modRes.data);
          if (modRes.data.models.length > 0 && !selectedModel) {
            setSelectedModel(modRes.data.models[0]);
          }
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
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#303A32]">Analyzing ORM models, tables & schema columns...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#303A32]">Failed to load database schema</p>
        <p className="text-xs text-[#777B72]">{error}</p>
      </div>
    );
  }

  const models = modelsData?.models ?? [];
  const relationships = relationshipsData?.relationships ?? [];
  const migrations = migrationsData?.migrations ?? [];
  const orms = overview?.orm_frameworks ?? [];

  return (
    <div className="space-y-4">
      {/* Overview Stat Cards */}
      {overview && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Database Models</span>
            <p className="mt-1 text-xl font-bold text-[#303A32]">{overview.total_models}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">ORMs Detected</span>
            <p className="mt-1 text-sm font-bold text-[#8B5CF6]">
              {orms.length > 0 ? orms.join(", ") : "Raw SQL / None"}
            </p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Relationships</span>
            <p className="mt-1 text-xl font-bold text-[#3B82F6]">{overview.total_relationships}</p>
          </div>
          <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3.5 shadow-xs">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#777B72]">Migrations Tracked</span>
            <p className="mt-1 text-xl font-bold text-[#10B981]">{overview.total_migrations}</p>
          </div>
        </div>
      )}

      {/* Sub-view Selector & Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-3 shadow-xs">
        <div className="flex items-center gap-1 rounded-lg bg-[#F4F2E9] p-1 text-xs">
          <button
            onClick={() => setActiveSubView("models")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "models"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <TableIcon className="size-3.5" />
            <span>Models & Tables ({models.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("relationships")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "relationships"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <Link2 className="size-3.5" />
            <span>Relationships ({relationships.length})</span>
          </button>
          <button
            onClick={() => setActiveSubView("migrations")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition-colors ${
              activeSubView === "migrations"
                ? "bg-[#FFFEFA] text-[#303A32] shadow-xs"
                : "text-[#777B72] hover:text-[#303A32]"
            }`}
          >
            <History className="size-3.5" />
            <span>Migrations ({migrations.length})</span>
          </button>
        </div>

        {activeSubView === "models" && (
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-[#777B72]" />
              <input
                type="text"
                placeholder="Search table..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="h-8 w-44 rounded-lg border border-[#DEDCD1] bg-white pl-8 pr-2.5 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
              />
            </div>
            {orms.length > 0 && (
              <select
                value={selectedOrm}
                onChange={(e) => setSelectedOrm(e.target.value)}
                className="h-8 rounded-lg border border-[#DEDCD1] bg-white px-2 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
              >
                <option value="all">All ORMs</option>
                {orms.map((o) => (
                  <option key={o} value={o}>
                    {o}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
      </div>

      {/* Sub-view 1: Models & Schema Explorer */}
      {activeSubView === "models" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Models List */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-5">
            <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Discovered Tables</h4>
            </div>
            <div className="flex-1 space-y-1 overflow-y-auto p-2">
              {models.length === 0 ? (
                <div className="p-8 text-center text-xs text-[#92958A]">No database models discovered.</div>
              ) : (
                models.map((mod) => {
                  const isSelected = selectedModel?.model_id === mod.model_id;
                  return (
                    <div
                      key={mod.model_id}
                      onClick={() => setSelectedModel(mod)}
                      className={`group flex cursor-pointer items-center justify-between rounded-lg p-2.5 text-xs transition-all ${
                        isSelected
                          ? "border border-[#52634D] bg-[#E5EBCF]/40 text-[#303A32]"
                          : "border border-transparent hover:bg-[#FAF9F5]"
                      }`}
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-bold text-[#303A32]">{mod.table_name || mod.model_name}</span>
                          <span className="rounded bg-[#ECEAE2] px-1.5 py-0.5 font-mono text-[9px] text-[#465342]">
                            {mod.orm_framework}
                          </span>
                        </div>
                        <p className="truncate font-mono text-[11px] text-[#777B72]">
                          Class: {mod.model_name} &bull; {mod.columns?.length ?? 0} cols
                        </p>
                      </div>
                      <ChevronRight className="size-3.5 text-[#92958A]" />
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {/* Model Columns & Schema Details */}
          <div className="flex max-h-[620px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-7">
            <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-5 py-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Table Schema Specification</h4>
            </div>

            {selectedModel ? (
              <div className="flex-1 space-y-5 overflow-y-auto p-5 text-xs">
                {/* Header */}
                <div className="border-b border-[#DEDCD1] pb-3">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-[#8B5CF6] px-2 py-0.5 font-mono text-[10px] font-bold text-white">
                      {selectedModel.orm_framework}
                    </span>
                    <span className="font-mono text-xs text-[#777B72]">
                      Lines {selectedModel.start_line}–{selectedModel.end_line}
                    </span>
                  </div>
                  <h3 className="mt-2 font-mono text-base font-bold text-[#303A32]">
                    {selectedModel.table_name || selectedModel.model_name}
                  </h3>
                  <p className="mt-0.5 font-mono text-xs text-[#52634D]">{selectedModel.file_path}</p>
                </div>

                {/* Columns Table */}
                <div>
                  <h5 className="mb-2 font-semibold text-[#303A32]">Columns ({selectedModel.columns?.length ?? 0})</h5>
                  <div className="overflow-hidden rounded-lg border border-[#DEDCD1]">
                    <table className="w-full text-left font-mono text-[11px]">
                      <thead className="border-b border-[#DEDCD1] bg-[#F4F2E9] text-[#777B72]">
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
                            <td className="p-2 font-semibold text-[#303A32]">
                              <div className="flex items-center gap-1.5">
                                {col.is_primary_key && (
                                  <span title="Primary Key">
                                    <Key className="size-3 text-[#F59E0B]" />
                                  </span>
                                )}
                                <span>{col.name}</span>
                              </div>
                            </td>
                            <td className="p-2 text-[#3B82F6]">{col.data_type}</td>
                            <td className="p-2 text-[10px]">
                              {col.is_primary_key && <span className="mr-1 text-[#F59E0B]">PK</span>}
                              {!col.is_nullable && <span className="mr-1 text-[#B94D43]">NOT NULL</span>}
                              {col.is_unique && <span className="text-[#10B981]">UNIQUE</span>}
                            </td>
                            <td className="p-2 text-[#777B72]">
                              {col.foreign_key_target ? (
                                <span className="text-[#8B5CF6]">&rarr; {col.foreign_key_target}</span>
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
                  <div className="rounded-lg bg-[#FAF9F5] p-3">
                    <span className="text-[11px] font-semibold text-[#777B72]">
                      Indexes ({selectedModel.indexes?.length ?? 0})
                    </span>
                    <ul className="mt-1 space-y-1 font-mono text-[10px] text-[#303A32]">
                      {selectedModel.indexes?.length > 0 ? (
                        selectedModel.indexes.map((idx, i) => (
                          <li key={i}>
                            {idx.name} ({idx.column_names.join(", ")})
                          </li>
                        ))
                      ) : (
                        <li className="italic text-[#92958A]">No custom indexes defined</li>
                      )}
                    </ul>
                  </div>

                  <div className="rounded-lg bg-[#FAF9F5] p-3">
                    <span className="text-[11px] font-semibold text-[#777B72]">
                      Constraints ({selectedModel.constraints?.length ?? 0})
                    </span>
                    <ul className="mt-1 space-y-1 font-mono text-[10px] text-[#303A32]">
                      {selectedModel.constraints?.length > 0 ? (
                        selectedModel.constraints.map((c, i) => (
                          <li key={i}>
                            {c.name} ({c.constraint_type})
                          </li>
                        ))
                      ) : (
                        <li className="italic text-[#92958A]">No custom constraints defined</li>
                      )}
                    </ul>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#92958A]">
                Select a table model to inspect its schema, columns, and foreign keys.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Sub-view 2: Relationships */}
      {activeSubView === "relationships" && (
        <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#303A32]">
            Model Entity-Relationship Graph ({relationships.length})
          </h4>
          {relationships.length === 0 ? (
            <p className="p-8 text-center text-xs text-[#92958A]">No inter-model relationships detected.</p>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {relationships.map((rel, idx) => (
                <div key={idx} className="rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3 text-xs">
                  <div className="flex items-center justify-between font-semibold text-[#303A32]">
                    <span>{rel.source_model}</span>
                    <ArrowRight className="size-3.5 text-[#52634D]" />
                    <span>{rel.target_model}</span>
                  </div>
                  <div className="mt-2 flex items-center justify-between text-[11px] text-[#777B72]">
                    <span className="rounded bg-[#ECEAE2] px-1.5 py-0.5 font-medium text-[#465342]">
                      {rel.relationship_type}
                    </span>
                    {rel.foreign_key && <span className="font-mono text-[#8B5CF6]">FK: {rel.foreign_key}</span>}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Sub-view 3: Migrations */}
      {activeSubView === "migrations" && (
        <div className="rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-5 shadow-xs">
          <h4 className="mb-4 text-xs font-semibold uppercase tracking-wider text-[#303A32]">
            Database Migration History ({migrations.length})
          </h4>
          {migrations.length === 0 ? (
            <p className="p-8 text-center text-xs text-[#92958A]">No migration files identified in repository.</p>
          ) : (
            <div className="space-y-2">
              {migrations.map((mig) => (
                <div
                  key={mig.migration_id}
                  className="flex items-center justify-between rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3 text-xs"
                >
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-[#52634D] px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                        #{mig.order_index}
                      </span>
                      <span className="font-mono font-semibold text-[#303A32]">{mig.version_or_name}</span>
                      <span className="rounded bg-[#ECEAE2] px-1.5 py-0.5 text-[10px] text-[#465342]">
                        {mig.orm_framework}
                      </span>
                    </div>
                    <p className="font-mono text-[11px] text-[#777B72]">{mig.file_path}</p>
                  </div>

                  {mig.depends_on?.length > 0 && (
                    <div className="text-[11px] text-[#92958A]">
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
