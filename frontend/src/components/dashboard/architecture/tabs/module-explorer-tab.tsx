"use client";

import { ArchitectureSelect } from "../architecture-select";

import React, { useEffect, useState } from "react";
import {
  Search,
  Boxes,
  FileCode2,
  Code2,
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
          setSelectedDeclaration((previous) =>
            res.data.declarations.find((item) => item.declaration_id === previous?.declaration_id)
            ?? res.data.declarations[0] ?? null
          );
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

    setFileDetails(null);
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
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-[24px] border border-white/80 bg-[#FFFEFA]/85 p-8 shadow-sm backdrop-blur-xl text-center">
        <RotateCw className="size-8 animate-spin text-[#52634D]" />
        <p className="text-sm font-medium text-[#304831]">Extracting classes, functions, and symbols...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-[24px] border border-white/80 bg-[#FFFEFA]/85 p-8 shadow-sm backdrop-blur-xl text-center">
        <AlertTriangle className="size-8 text-[#B94D43]" />
        <p className="text-sm font-semibold text-[#304831]">Failed to load declarations</p>
        <p className="text-xs text-[#526B50]">{error}</p>
      </div>
    );
  }

  const declarations = declarationsData?.declarations ?? [];

  return (
    <div className="space-y-4">
      <div className="px-1">
        <p className="text-[11px] font-bold uppercase tracking-[0.18em] text-[#657B5D]">Codebase structure</p>
        <h3 className="mt-1 text-2xl font-bold tracking-tight text-[#304831]">Modules &amp; Symbols</h3>
        <p className="mt-1 text-sm text-[#526B50]">Explore declarations, signatures and file-level structure.</p>
      </div>
      {/* Search & Filter Toolbar */}
      <div className="relative z-30 flex flex-wrap items-center justify-between gap-3 rounded-[22px] border border-white/80 bg-gradient-to-r from-[#C8DBB9]/80 via-[#EAF0E4]/80 to-[#F3EBDD]/80 p-4 shadow-[0_8px_24px_rgba(48,72,49,0.08)] backdrop-blur-xl">
        <div className="flex min-w-0 flex-wrap items-center gap-3">
          <div className="relative w-full sm:w-auto">
            <Search className="absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-[#526B50]" />
            <input
              type="text"
              aria-label="Search declarations"
              placeholder="Search symbol or function..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-10 w-full rounded-xl border border-white/90 bg-white/75 pl-9 pr-3 text-sm text-[#304831] placeholder:text-[#657B5D] focus:border-[#52634D] focus:outline-none sm:w-72"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <ArchitectureSelect
              ariaLabel="Declaration type"
              value={selectedType}
              onChange={setSelectedType}
              options={[
                { value: "all", label: "All Types" },
                { value: "class", label: "Classes" },
                { value: "function", label: "Functions" },
                { value: "method", label: "Methods" },
                { value: "type", label: "Types / Interfaces" },
              ]}
            />

            <ArchitectureSelect
              ariaLabel="Declaration visibility"
              value={selectedVisibility}
              onChange={setSelectedVisibility}
              options={[
                { value: "all", label: "All Visibilities" },
                { value: "public", label: "Public" },
                { value: "private", label: "Private" },
                { value: "protected", label: "Protected" },
              ]}
            />
          </div>
        </div>

        <div className="text-xs text-[#526B50]">
          {loading ? "Updating… · " : ""}Showing <strong className="font-semibold text-[#304831]">{declarations.length}</strong> of {declarationsData?.total ?? 0} declarations
        </div>
      </div>

      {/* Main Grid: Declarations List + Detailed Inspector */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left List of Declarations */}
        <div className="flex min-h-[340px] max-h-[640px] min-w-0 flex-col overflow-hidden rounded-[24px] border border-white/80 bg-gradient-to-br from-[#E5EFDC]/90 to-[#C8DBB9]/65 shadow-[0_10px_30px_rgba(48,72,49,0.09)] backdrop-blur-xl lg:col-span-5">
          <div className="border-b border-white/20 bg-gradient-to-r from-[#40583E] to-[#71866A] px-4 py-4">
            <h4 className="flex items-center gap-2 text-sm font-bold text-white"><Boxes className="size-4" />Symbol Catalog</h4>
          </div>
          <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3">
            {declarations.length === 0 ? (
              <div className="flex flex-col items-center gap-3 px-5 py-12 text-center text-sm text-[#526B50]"><Search className="size-8 text-[#71866A]" /><p className="font-semibold text-[#304831]">No matching declarations</p><p>Try different filters or check whether your repository contains supported declarations.</p></div>
            ) : (
              declarations.map((decl) => {
                const isSelected = selectedDeclaration?.declaration_id === decl.declaration_id;
                return (
                  <button
                    type="button"
                    aria-pressed={isSelected}
                    key={decl.declaration_id}
                    onClick={() => setSelectedDeclaration(decl)}
                    className={`group flex w-full cursor-pointer items-start justify-between rounded-xl p-3 text-left text-sm transition-all focus-visible:outline-2 focus-visible:outline-[#40583E] ${
                      isSelected
                        ? "border border-[#829B76] bg-white/90 text-[#304831] shadow-sm"
                        : "border border-white/50 bg-white/35 hover:bg-white/75"
                    }`}
                  >
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center gap-2">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold uppercase ${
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
                        <span className="truncate font-mono font-semibold text-[#304831]">{decl.name}</span>
                      </div>
                      <p className="truncate font-mono text-[11px] text-[#526B50]">{decl.file_path}</p>
                    </div>

                    <div className="ml-2 flex shrink-0 items-center gap-1 text-[11px] font-mono text-[#657B5D]">
                      L{decl.start_line}
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* Right Detail Pane */}
        <div className="flex min-h-[340px] max-h-[640px] min-w-0 flex-col overflow-hidden rounded-[24px] border border-white/90 bg-[#FFFEFA]/85 shadow-[0_10px_30px_rgba(48,72,49,0.08)] backdrop-blur-xl lg:col-span-7">
          <div className="border-b border-white/30 bg-gradient-to-r from-[#D0DFC5] to-[#E8EEDD] px-5 py-4">
            <h4 className="flex items-center gap-2 text-sm font-bold text-[#304831]"><FileCode2 className="size-4" />Declaration Details</h4>
          </div>

          {selectedDeclaration ? (
            <div className="min-h-0 flex-1 space-y-5 overflow-y-auto p-5 text-sm">
              {/* Header Badge & Name */}
              <div className="rounded-2xl border border-[#D1DEC8] bg-gradient-to-br from-[#E4EFDA] to-[#F6F7EE] p-4">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded bg-[#52634D] px-2 py-0.5 text-[11px] font-bold uppercase text-white">
                    {selectedDeclaration.declaration_type}
                  </span>
                  <span className="rounded bg-[#ECEAE2] px-2 py-0.5 text-[11px] font-medium text-[#465342]">
                    {selectedDeclaration.visibility}
                  </span>
                  <span className="font-mono text-xs text-[#526B50]">
                    Lines {selectedDeclaration.start_line}–{selectedDeclaration.end_line}
                  </span>
                </div>
                <h3 className="mt-3 break-all font-mono text-lg font-bold text-[#304831]">
                  {selectedDeclaration.qualified_name || selectedDeclaration.name}
                </h3>
                <p className="mt-1 break-all font-mono text-xs text-[#52634D]">{selectedDeclaration.file_path}</p>
              </div>

              {/* Docstring */}
              {selectedDeclaration.docstring && (
                <div className="rounded-2xl border border-[#E2D9C6] bg-[#F4EEDF]/70 p-4">
                  <span className="text-[11px] font-semibold text-[#526B50]">Docstring</span>
                  <pre className="mt-1 whitespace-pre-wrap break-words font-sans text-sm text-[#304831]">
                    {selectedDeclaration.docstring}
                  </pre>
                </div>
              )}

              {/* Parameters Table */}
              <div>
                <h5 className="mb-2 font-semibold text-[#304831]">
                  Parameters ({selectedDeclaration.parameters?.length ?? 0})
                </h5>
                {selectedDeclaration.parameters && selectedDeclaration.parameters.length > 0 ? (
                  <div className="overflow-x-auto rounded-xl border border-[#D1DEC8]">
                    <table className="w-full text-left font-mono text-xs">
                      <thead className="border-b border-[#DEDCD1] bg-[#DCE8D4] text-[#40583E]">
                        <tr>
                          <th className="p-2">Name</th>
                          <th className="p-2">Type</th>
                          <th className="p-2">Default</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#DEDCD1]">
                        {selectedDeclaration.parameters.map((param, i) => (
                          <tr key={i} className="hover:bg-[#FAF9F5]">
                            <td className="p-2 font-semibold text-[#304831]">{param.name}</td>
                            <td className="p-2 text-[#47658A]">{param.type_annotation || "—"}</td>
                            <td className="p-2 text-[#526B50]">{param.default_value ?? "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="italic text-[#657B5D]">No parameters.</p>
                )}
              </div>

              {/* Return Type & Decorators */}
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3">
                  <span className="text-[11px] font-semibold text-[#526B50]">Return Type</span>
                  <p className="mt-1 font-mono text-xs font-medium text-[#356B4B]">
                    {selectedDeclaration.return_type || "Not specified"}
                  </p>
                </div>
                <div className="rounded-xl border border-[#D5E0CE] bg-[#EAF0E4]/80 p-3">
                  <span className="text-[11px] font-semibold text-[#526B50]">Decorators</span>
                  <p className="mt-1 font-mono text-xs text-[#304831]">
                    {selectedDeclaration.decorators?.length
                      ? selectedDeclaration.decorators.join(", ")
                      : "None"}
                  </p>
                </div>
              </div>

              {/* File Sibling Declarations */}
              {fileDetails && (
                <div className="border-t border-[#DEDCD1] pt-4">
                  <h5 className="mb-2 font-semibold text-[#304831]">
                    Declarations in this File ({fileDetails.total_declarations})
                  </h5>
                  <div className="flex flex-wrap gap-2 text-[11px]">
                    <span className="rounded bg-[#F4F2E9] px-2 py-1 text-[#304831]">
                      Classes: {fileDetails.classes_count}
                    </span>
                    <span className="rounded bg-[#F4F2E9] px-2 py-1 text-[#304831]">
                      Functions: {fileDetails.functions_count}
                    </span>
                    <span className="rounded bg-[#F4F2E9] px-2 py-1 text-[#304831]">
                      Methods: {fileDetails.methods_count}
                    </span>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center text-sm text-[#526B50]">
              <Code2 className="size-9 text-[#71866A]" />
              <p className="font-semibold text-[#304831]">Explore a declaration</p>
              <p>Select a declaration to inspect its signature, parameters, and docstrings.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}