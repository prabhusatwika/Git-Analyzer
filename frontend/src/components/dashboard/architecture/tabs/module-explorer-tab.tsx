"use client";

import React, { useEffect, useState } from "react";
import {
  Search,
  RotateCw,
  AlertTriangle,
} from "lucide-react";

import {
  getDeclarationsAction,
  getFileDeclarationsAction,
} from "@/lib/architecture/actions";
import type {
  DeclarationListResponse,
  FileDeclarationsResponse,
  DeclarationSchema,
} from "@/lib/api/architecture";

interface ModuleExplorerTabProps {
  repositoryId: string;
}

export function ModuleExplorerTab({ repositoryId }: ModuleExplorerTabProps) {
  const [declarationsData, setDeclarationsData] = useState<DeclarationListResponse | null>(null);
  const [selectedDeclaration, setSelectedDeclaration] = useState<DeclarationSchema | null>(null);
  const [fileDetails, setFileDetails] = useState<FileDeclarationsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedType, setSelectedType] = useState<string>("all");
  const [selectedVisibility, setSelectedVisibility] = useState<string>("all");

  useEffect(() => {
    let isMounted = true;
    async function loadDeclarations() {
      setLoading(true);
      setError(null);
      try {
        const res = await getDeclarationsAction(repositoryId, {
          query: searchQuery || undefined,
          declaration_type: selectedType !== "all" ? selectedType : undefined,
          visibility: selectedVisibility !== "all" ? selectedVisibility : undefined,
          limit: 150,
        });

        if (!isMounted) return;

        if (res.success) {
          setDeclarationsData(res.data);
          if (res.data.declarations.length > 0 && !selectedDeclaration) {
            setSelectedDeclaration(res.data.declarations[0]);
          }
        } else {
          setError(res.error);
        }
      } catch {
        if (isMounted) setError("Failed to fetch declarations.");
      } finally {
        if (isMounted) setLoading(false);
      }
    }
    loadDeclarations();
    return () => {
      isMounted = false;
    };
  }, [repositoryId, searchQuery, selectedType, selectedVisibility]);

  // Load file details when a declaration is selected
  useEffect(() => {
    if (!selectedDeclaration) {
      setFileDetails(null);
      return;
    }

    let isMounted = true;
    async function loadFile() {
      try {
        const res = await getFileDeclarationsAction(repositoryId, selectedDeclaration!.file_path);
        if (isMounted && res.success) {
          setFileDetails(res.data);
        }
      } catch (err) {
        console.error("Failed to load file declarations:", err);
      }
    }
    loadFile();
    return () => {
      isMounted = false;
    };
  }, [repositoryId, selectedDeclaration?.file_path]);

  if (loading && !declarationsData) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#303A32]">Extracting classes, functions, and symbols...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-8 text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#303A32]">Failed to load declarations</p>
        <p className="text-xs text-[#777B72]">{error}</p>
      </div>
    );
  }

  const declarations = declarationsData?.declarations ?? [];

  return (
    <div className="space-y-4">
      {/* Search & Filter Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] p-4 shadow-xs">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-[#777B72]" />
            <input
              type="text"
              placeholder="Search symbol or function..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-9 w-60 rounded-lg border border-[#DEDCD1] bg-white pl-9 pr-3 text-xs text-[#303A32] placeholder:text-[#92958A] focus:border-[#52634D] focus:outline-none sm:w-72"
            />
          </div>

          <div className="flex items-center gap-2">
            <select
              value={selectedType}
              onChange={(e) => setSelectedType(e.target.value)}
              className="h-9 rounded-lg border border-[#DEDCD1] bg-white px-3 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
            >
              <option value="all">All Types</option>
              <option value="class">Classes</option>
              <option value="function">Functions</option>
              <option value="method">Methods</option>
              <option value="type">Types / Interfaces</option>
            </select>

            <select
              value={selectedVisibility}
              onChange={(e) => setSelectedVisibility(e.target.value)}
              className="h-9 rounded-lg border border-[#DEDCD1] bg-white px-3 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
            >
              <option value="all">All Visibilities</option>
              <option value="public">Public</option>
              <option value="private">Private</option>
              <option value="protected">Protected</option>
            </select>
          </div>
        </div>

        <div className="text-xs text-[#777B72]">
          Showing <strong className="font-semibold text-[#303A32]">{declarations.length}</strong> of {declarationsData?.total ?? 0} declarations
        </div>
      </div>

      {/* Main Grid: Declarations List + Detailed Inspector */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left List of Declarations */}
        <div className="flex max-h-[640px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-5">
          <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Symbol Catalog</h4>
          </div>
          <div className="flex-1 space-y-1 overflow-y-auto p-2">
            {declarations.length === 0 ? (
              <div className="p-8 text-center text-xs text-[#92958A]">No matching declarations found.</div>
            ) : (
              declarations.map((decl) => {
                const isSelected = selectedDeclaration?.declaration_id === decl.declaration_id;
                return (
                  <div
                    key={decl.declaration_id}
                    onClick={() => setSelectedDeclaration(decl)}
                    className={`group flex cursor-pointer items-start justify-between rounded-lg p-2.5 text-xs transition-all ${
                      isSelected
                        ? "border border-[#52634D] bg-[#E5EBCF]/40 text-[#303A32]"
                        : "border border-transparent hover:bg-[#FAF9F5]"
                    }`}
                  >
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center gap-2">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                            decl.declaration_type === "class"
                              ? "bg-[#EDE9FE] text-[#6D28D9]"
                              : decl.declaration_type === "function"
                              ? "bg-[#D1FAE5] text-[#047857]"
                              : decl.declaration_type === "method"
                              ? "bg-[#DBEAFE] text-[#1D4ED8]"
                              : "bg-[#ECEAE2] text-[#465342]"
                          }`}
                        >
                          {decl.declaration_type}
                        </span>
                        <span className="truncate font-mono font-semibold text-[#303A32]">{decl.name}</span>
                      </div>
                      <p className="truncate font-mono text-[11px] text-[#777B72]">{decl.file_path}</p>
                    </div>

                    <div className="ml-2 flex shrink-0 items-center gap-1 text-[11px] font-mono text-[#92958A]">
                      L{decl.start_line}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right Detail Pane */}
        <div className="flex max-h-[640px] flex-col rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-xs lg:col-span-7">
          <div className="border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-5 py-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-[#303A32]">Declaration Details</h4>
          </div>

          {selectedDeclaration ? (
            <div className="flex-1 space-y-5 overflow-y-auto p-5 text-xs">
              {/* Header Badge & Name */}
              <div className="border-b border-[#DEDCD1] pb-4">
                <div className="flex items-center gap-2">
                  <span className="rounded bg-[#52634D] px-2 py-0.5 text-[10px] font-bold uppercase text-white">
                    {selectedDeclaration.declaration_type}
                  </span>
                  <span className="rounded bg-[#ECEAE2] px-2 py-0.5 text-[10px] font-medium text-[#465342]">
                    {selectedDeclaration.visibility}
                  </span>
                  <span className="font-mono text-xs text-[#777B72]">
                    Lines {selectedDeclaration.start_line}–{selectedDeclaration.end_line}
                  </span>
                </div>
                <h3 className="mt-2 font-mono text-base font-bold text-[#303A32]">
                  {selectedDeclaration.qualified_name || selectedDeclaration.name}
                </h3>
                <p className="mt-1 font-mono text-xs text-[#52634D]">{selectedDeclaration.file_path}</p>
              </div>

              {/* Docstring */}
              {selectedDeclaration.docstring && (
                <div className="rounded-lg border border-[#DEDCD1] bg-[#FAF9F5] p-3.5">
                  <span className="text-[11px] font-semibold text-[#777B72]">Docstring</span>
                  <pre className="mt-1 whitespace-pre-wrap font-sans text-xs text-[#303A32]">
                    {selectedDeclaration.docstring}
                  </pre>
                </div>
              )}

              {/* Parameters Table */}
              <div>
                <h5 className="mb-2 font-semibold text-[#303A32]">
                  Parameters ({selectedDeclaration.parameters?.length ?? 0})
                </h5>
                {selectedDeclaration.parameters && selectedDeclaration.parameters.length > 0 ? (
                  <div className="overflow-hidden rounded-lg border border-[#DEDCD1]">
                    <table className="w-full text-left font-mono text-[11px]">
                      <thead className="border-b border-[#DEDCD1] bg-[#F4F2E9] text-[#777B72]">
                        <tr>
                          <th className="p-2">Name</th>
                          <th className="p-2">Type</th>
                          <th className="p-2">Default</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#DEDCD1]">
                        {selectedDeclaration.parameters.map((param, i) => (
                          <tr key={i} className="hover:bg-[#FAF9F5]">
                            <td className="p-2 font-semibold text-[#303A32]">{param.name}</td>
                            <td className="p-2 text-[#3B82F6]">{param.type_annotation || "—"}</td>
                            <td className="p-2 text-[#777B72]">{param.default_value || "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="italic text-[#92958A]">No parameters.</p>
                )}
              </div>

              {/* Return Type & Decorators */}
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-lg bg-[#FAF9F5] p-3">
                  <span className="text-[11px] font-semibold text-[#777B72]">Return Type</span>
                  <p className="mt-1 font-mono text-xs font-medium text-[#10B981]">
                    {selectedDeclaration.return_type || "None / Void"}
                  </p>
                </div>
                <div className="rounded-lg bg-[#FAF9F5] p-3">
                  <span className="text-[11px] font-semibold text-[#777B72]">Decorators</span>
                  <p className="mt-1 font-mono text-xs text-[#303A32]">
                    {selectedDeclaration.decorators?.length
                      ? selectedDeclaration.decorators.join(", ")
                      : "None"}
                  </p>
                </div>
              </div>

              {/* File Sibling Declarations */}
              {fileDetails && (
                <div className="border-t border-[#DEDCD1] pt-4">
                  <h5 className="mb-2 font-semibold text-[#303A32]">
                    Other Declarations in this File ({fileDetails.total_declarations})
                  </h5>
                  <div className="flex flex-wrap gap-2 text-[11px]">
                    <span className="rounded bg-[#F4F2E9] px-2 py-1 text-[#303A32]">
                      Classes: {fileDetails.classes_count}
                    </span>
                    <span className="rounded bg-[#F4F2E9] px-2 py-1 text-[#303A32]">
                      Functions: {fileDetails.functions_count}
                    </span>
                    <span className="rounded bg-[#F4F2E9] px-2 py-1 text-[#303A32]">
                      Methods: {fileDetails.methods_count}
                    </span>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex flex-1 items-center justify-center p-8 text-center text-xs text-[#92958A]">
              Select a declaration to inspect its signature, parameters, and docstrings.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
