
"use client";

import {
  ChevronLeft,
  ChevronRight,
  Loader2,
  Search,
  GitBranch,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useState, useTransition } from "react";

import { RepoPickerList } from "@/components/dashboard/repo-picker-item";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import type { GitHubDisplayRepository } from "@/lib/github/repositories";
import { toConnectPayload } from "@/lib/github/repositories";
import {
  connectRepositoryAction,
  fetchGitHubRepositoriesAction,
} from "@/lib/repositories/actions";

interface ConnectRepoDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onConnected?: () => void;
}

function toGitHubRepository(repo: GitHubDisplayRepository) {
  return {
    id: Number(repo.id),
    name: repo.name,
    full_name: repo.fullName,
    description: repo.description,
    language: repo.language,
    stargazers_count: repo.stars,
    forks_count: repo.forks,
    private: repo.isPrivate,
    default_branch: repo.defaultBranch,
    html_url: repo.htmlUrl,
    updated_at: repo.updatedAt,
    owner: { login: repo.owner },
  };
}

export function ConnectRepoDialog({
  open,
  onOpenChange,
  onConnected,
}: ConnectRepoDialogProps) {
  const [repos, setRepos] = useState<GitHubDisplayRepository[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [hasNextPage, setHasNextPage] = useState(false);
  const [search, setSearch] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [connectingRepository, setConnectingRepository] =
    useState<GitHubDisplayRepository | null>(null);

  const [isLoading, startLoadTransition] = useTransition();
  const [isConnecting, startConnectTransition] = useTransition();

  const loadRepositories = useCallback(
    (targetPage: number, query: string) => {
      startLoadTransition(async () => {
        setError(null);

        const result = await fetchGitHubRepositoriesAction({
          page: targetPage,
          search: query || undefined,
        });

        if (!result.success) {
          setError(result.error);
          setRepos([]);
          return;
        }

        setRepos(result.data.repositories);
        setPage(result.data.page);
        setHasNextPage(result.data.hasNextPage);
        setSelectedId(null);
      });
    },
    [],
  );

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedSearch(search), 400);

    return () => clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    if (open) {
      loadRepositories(1, debouncedSearch);
    } else {
      setSearch("");
      setDebouncedSearch("");
      setSelectedId(null);
      setError(null);
      setPage(1);
      setConnectingRepository(null);
    }
  }, [open, debouncedSearch, loadRepositories]);

  function handleConnect() {
    const selected = repos.find((r) => r.id === selectedId);

    if (!selected) return;

    startConnectTransition(async () => {
      setError(null);
      setConnectingRepository(selected);

      const result = await connectRepositoryAction(
        toConnectPayload(toGitHubRepository(selected)),
      );

      if (!result.success) {
        setError(result.error);
        setConnectingRepository(null);
        return;
      }

      setConnectingRepository(null);
      onOpenChange(false);
      onConnected?.();
    });
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        className="
          flex max-h-[88vh] max-w-2xl flex-col gap-0 overflow-hidden
          rounded-[28px] border border-[#D7E2D0]
          bg-[#F8F8F1] p-0
          text-[#303A32]
          shadow-[0_25px_90px_rgba(47,65,42,0.22)]
          sm:rounded-[28px]
        "
      >
        {/* Header */}
        <DialogHeader
          className="
            relative overflow-hidden border-b border-[#DCE5D5]
            bg-gradient-to-br from-[#E5EDDE] via-[#EDF2E8] to-[#F4F6EF]
            px-6 py-6 text-left
          "
        >
          <div className="pointer-events-none absolute -right-10 -top-16 size-40 rounded-full bg-[#A5B895]/25 blur-3xl" />
          <div className="pointer-events-none absolute -bottom-16 left-1/3 size-36 rounded-full bg-white/70 blur-3xl" />

          <div className="relative flex items-center gap-3">
            <div className="flex size-11 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-[#718B65] to-[#405B3B] text-white shadow-lg shadow-[#526B50]/20">
              <GitBranch className="size-5" />
            </div>

            <div className="min-w-0 flex-1">
              <DialogTitle className="text-xl font-bold tracking-tight text-[#303A32]">
                Connect a repository
              </DialogTitle>

              <div className="mt-1 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.13em] text-[#71836A]">
                <Sparkles className="size-3.5" />
                <span>Your development workspace</span>
              </div>
            </div>
          </div>

          <DialogDescription className="relative mt-3 max-w-lg text-sm leading-relaxed text-[#6F796A]">
            Select exactly one GitHub repository to analyze. You can
            disconnect and switch repositories whenever you need.
          </DialogDescription>
        </DialogHeader>

        {/* Connecting status */}
        {isConnecting && connectingRepository && (
          <div
            className="border-b border-[#D4E2CD] bg-gradient-to-r from-[#E6EFDF] to-[#F0F4E9] px-6 py-4"
            role="status"
            aria-live="polite"
            aria-busy="true"
          >
            <div className="flex items-start gap-3">
              <div className="flex size-9 shrink-0 items-center justify-center rounded-xl bg-[#526B50] text-white shadow-md shadow-[#526B50]/20">
                <Loader2 className="size-4 animate-spin" />
              </div>

              <div className="min-w-0">
                <p className="text-sm font-bold text-[#354A33]">
                  Connecting {connectingRepository.fullName}…
                </p>

                <p className="mt-1 text-xs leading-relaxed text-[#71806C]">
                  Git-Analyzer is confirming repository access and
                  queueing the indexing job. The dashboard will show
                  each backend-confirmed processing stage when the
                  job starts.
                </p>

                <p className="mt-2 text-xs font-medium text-[#65755F]">
                  {[
                    connectingRepository.language,
                    connectingRepository.isPrivate
                      ? "Private repository"
                      : "Public repository",
                    `${connectingRepository.stars.toLocaleString()} stars`,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Search */}
        <div className="border-b border-[#E0E5D9] bg-[#F5F6EF] px-6 py-4">
          <div className="mb-2.5 flex items-center justify-between">
            <p className="text-[11px] font-bold uppercase tracking-[0.15em] text-[#788873]">
              Your repositories
            </p>

            <span className="rounded-full border border-[#D7E2D0] bg-[#E8EFE2] px-2.5 py-1 text-[10px] font-semibold text-[#526B50]">
              GitHub
            </span>
          </div>

          <div className="group relative">
            <Search className="absolute left-3.5 top-1/2 size-[17px] -translate-y-1/2 text-[#82927B] transition-colors group-focus-within:text-[#526B50]" />

            <Input
              placeholder="Search repositories by name or description..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="
                h-11 rounded-xl border border-[#D7E1D0]
                bg-white/85 pl-10 pr-4
                text-sm text-[#303A32]
                shadow-[0_2px_8px_rgba(65,88,58,0.035)]
                placeholder:text-[#9AA395]
                transition-all duration-200
                focus-visible:border-[#809976]
                focus-visible:ring-2
                focus-visible:ring-[#A5B895]/35
                focus-visible:ring-offset-0
              "
            />
          </div>
        </div>

        {/* Repository list */}
        <div className="min-h-0 flex-1 overflow-y-auto bg-gradient-to-b from-[#F4F5EE] to-[#F8F8F2] px-6 py-5">
          {error && (
            <div
              role="alert"
              className="
                mb-4 rounded-xl border border-red-200
                bg-red-50 px-4 py-3 text-sm text-red-700
              "
            >
              {error}
            </div>
          )}

          {isLoading ? (
            <RepoListSkeleton />
          ) : repos.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-14 text-center">
              <div className="mb-4 flex size-14 items-center justify-center rounded-2xl border border-[#D8E3D1] bg-[#E8EFE3] text-[#627D58]">
                <GitBranch className="size-6" />
              </div>

              <p className="text-sm font-semibold text-[#43523F]">
                {debouncedSearch
                  ? "No matching repositories"
                  : "No repositories found"}
              </p>

              <p className="mt-2 max-w-xs text-xs leading-relaxed text-[#879182]">
                {debouncedSearch
                  ? `We couldn't find any repositories matching "${debouncedSearch}". Try another search.`
                  : "There are no repositories available on your GitHub account."}
              </p>
            </div>
          ) : (
            <RepoPickerList
              repos={repos}
              selectedId={selectedId}
              onSelect={setSelectedId}
            />
          )}
        </div>

        {/* Footer */}
        <DialogFooter
          className="
            flex-row items-center justify-between gap-3
            border-t border-[#DCE4D6]
            bg-gradient-to-r from-[#EDF2E8] to-[#F4F6EF]
            px-5 py-4
            sm:justify-between
          "
        >
          <div className="flex min-w-0 items-center gap-1.5">
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={page <= 1 || isLoading || isConnecting}
              onClick={() => loadRepositories(page - 1, debouncedSearch)}
              className="
                h-9 rounded-xl border-[#D4DFCD] bg-white/75
                px-2.5 text-[#65755F] shadow-sm
                hover:border-[#9FB394] hover:bg-[#E5EDDF]
                hover:text-[#405B3B]
                disabled:opacity-40
              "
            >
              <ChevronLeft className="size-4" />
              <span className="hidden sm:inline">Previous</span>
            </Button>

            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={!hasNextPage || isLoading || isConnecting}
              onClick={() => loadRepositories(page + 1, debouncedSearch)}
              className="
                h-9 rounded-xl border-[#D4DFCD] bg-white/75
                px-2.5 text-[#65755F] shadow-sm
                hover:border-[#9FB394] hover:bg-[#E5EDDF]
                hover:text-[#405B3B]
                disabled:opacity-40
              "
            >
              <span className="hidden sm:inline">Next</span>
              <ChevronRight className="size-4" />
            </Button>

            <span className="ml-1 whitespace-nowrap text-xs font-medium text-[#788873]">
              Page {page}
            </span>
          </div>

          <Button
            type="button"
            disabled={!selectedId || isConnecting || isLoading}
            onClick={handleConnect}
            className="
              h-10 shrink-0 gap-2 rounded-xl
              bg-gradient-to-r from-[#607D56] to-[#405B3B]
              px-4 font-semibold text-white
              shadow-[0_5px_14px_rgba(67,90,61,0.20)]
              transition-all duration-200
              hover:-translate-y-0.5
              hover:from-[#526F4B] hover:to-[#354F32]
              hover:shadow-[0_7px_18px_rgba(67,90,61,0.25)]
              disabled:translate-y-0 disabled:opacity-45
              disabled:shadow-none
            "
          >
            {isConnecting && (
              <Loader2
                className="size-4 animate-spin"
                aria-hidden="true"
              />
            )}

            {isConnecting ? "Queueing indexing…" : "Connect selected"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function RepoListSkeleton() {
  return (
    <div className="space-y-3">
      {Array.from({ length: 4 }).map((_, i) => (
        <div
          key={i}
          className="
            flex gap-3 rounded-2xl border border-[#DCE4D6]
            bg-white/75 p-4 shadow-sm
          "
        >
          <Skeleton className="size-4 shrink-0 rounded-full bg-[#DDE6D7]" />

          <div className="flex-1 space-y-2">
            <Skeleton className="h-4 w-48 bg-[#E1E9DB]" />
            <Skeleton className="h-3 w-full bg-[#E8EDE3]" />
            <Skeleton className="h-3 w-32 bg-[#E8EDE3]" />
          </div>
        </div>
      ))}
    </div>
  );
}
