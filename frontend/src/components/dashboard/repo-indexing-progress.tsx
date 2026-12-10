
"use client";

import {
  AlertCircle,
  Check,
  Circle,
  Clock3,
  Code2,
  Loader2,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import type { RepositoryStatusData } from "@/lib/api/repositories";
import { getCurrentRepositoryStatusAction } from "@/lib/repositories/actions";

interface RepoIndexingProgressProps {
  initialStatus?: RepositoryStatusData | null;
  className?: string;
}

const INDEXING_STAGES = [
  {
    key: "queued",
    title: "Queued",
    description: "The indexing worker has accepted the job.",
  },
  {
    key: "cloning",
    title: "Cloning repository",
    description: "Fetching a shallow copy of the selected GitHub repository.",
  },
  {
    key: "parsing",
    title: "Discovering files",
    description: "Scanning the repository and applying file and size limits.",
  },
  {
    key: "chunking",
    title: "Parsing and organizing code",
    description: "Parsing supported source files and creating semantic code chunks.",
  },
  {
    key: "embedding",
    title: "Generating embeddings",
    description: "Generating embeddings and writing vectors in bounded batches.",
  },
  {
    key: "vector_indexing",
    title: "Building repository search indexes",
    description: "Building the BM25 index and saving the repository profile.",
  },
  {
    key: "architecture_analysis",
    title: "Extracting architecture",
    description: "Analyzing source structure and relationships for the architecture workspace.",
  },
  {
    key: "completed",
    title: "Finalizing workspace",
    description: "The backend has marked indexing complete; analysis tools are ready.",
  },
] as const;

const LONG_RUNNING_AFTER_MS = 120_000;
const STATUS_POLL_INTERVAL_MS = 5_000;

export function RepoIndexingProgress({
  initialStatus,
  className = "",
}: RepoIndexingProgressProps) {
  const [statusData, setStatusData] =
    useState<RepositoryStatusData | null>(initialStatus ?? null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [isTakingLonger, setIsTakingLonger] = useState(false);
  const [showCompletion, setShowCompletion] = useState(false);

  const refreshInFlight = useRef(false);
  const completionRefreshRequested = useRef(false);
  const router = useRouter();

  const fetchStatus = useCallback(async () => {
    if (refreshInFlight.current) return;

    refreshInFlight.current = true;
    setIsRefreshing(true);

    try {
      const res = await getCurrentRepositoryStatusAction();

      if (!res.success || !res.data) {
        setRefreshError(
          "Status could not be refreshed. Try again in a moment."
        );
        return;
      }

      setRefreshError(null);
      setStatusData(res.data);

      if (
        res.data.status === "ready" &&
        res.data.stage === "completed" &&
        !completionRefreshRequested.current
      ) {
        completionRefreshRequested.current = true;
        setShowCompletion(true);
        router.refresh();
      }
    } catch {
      setRefreshError(
        "Status could not be refreshed. Try again in a moment."
      );
    } finally {
      refreshInFlight.current = false;
      setIsRefreshing(false);
    }
  }, [router]);

  useEffect(() => {
    if (!showCompletion) return;

    const timer = setTimeout(() => setShowCompletion(false), 8_000);

    return () => clearTimeout(timer);
  }, [showCompletion]);

  useEffect(() => {
    if (!initialStatus) return;

    setStatusData(initialStatus);
  }, [initialStatus]);

  useEffect(() => {
    if (!statusData || statusData.status === "failed" ||
        (statusData.status === "ready" && statusData.stage === "completed")) return;

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;

    const poll = async () => {
      await fetchStatus();

      if (!cancelled) {
        timer = setTimeout(poll, STATUS_POLL_INTERVAL_MS);
      }
    };

    timer = setTimeout(poll, STATUS_POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [statusData?.status, statusData?.stage, fetchStatus]);

  useEffect(() => {
    setIsTakingLonger(false);

    if (
      statusData?.status !== "indexing" ||
      !statusData.indexing_started_at
    ) {
      return;
    }

    const startedAt = Date.parse(statusData.indexing_started_at);

    if (!Number.isFinite(startedAt)) return;

    const remaining =
      LONG_RUNNING_AFTER_MS - (Date.now() - startedAt);

    if (remaining <= 0) {
      setIsTakingLonger(true);
      return;
    }

    const timer = setTimeout(
      () => setIsTakingLonger(true),
      remaining
    );

    return () => clearTimeout(timer);
  }, [statusData?.status, statusData?.indexing_started_at]);

  if (
    !statusData ||
    (statusData.status === "ready" &&
      statusData.stage === "completed" &&
      !showCompletion)
  ) {
    return null;
  }

  const isIndexing = statusData.status === "indexing";
  const isFailed = statusData.status === "failed";
  const isConnected = statusData.status === "connected";
  const isReady =
    statusData.status === "ready" &&
    statusData.stage === "completed";

  const repositoryName =
    statusData.full_name || statusData.name;

  const currentStage = statusData.stage ?? "queued";

  const activeStageKey =
    statusData.status === "ready" ? "completed" : currentStage;

  const activeIndex = INDEXING_STAGES.findIndex(
    (stage) => stage.key === activeStageKey
  );

  const rawProgress = Number(statusData.progress_pct ?? 0);

  const progress = isReady
    ? 100
    : Math.min(100, Math.max(0, Number.isFinite(rawProgress) ? rawProgress : 0));

  const visibleStages = INDEXING_STAGES.slice(0, -1);

  return (
    <section
      aria-live="polite"
      aria-label={`Repository indexing status for ${repositoryName}`}
      className={`relative overflow-hidden rounded-[22px] border border-[#DDE5D7] bg-gradient-to-br from-[#FFFEFA] via-[#FBFCF7] to-[#EEF3E9] shadow-[0_16px_50px_rgba(65,78,55,0.08)] ${className}`}
    >
      {/* Decorative background */}
      <div className="pointer-events-none absolute -right-24 -top-28 size-72 rounded-full bg-[#A3B18A]/15 blur-[90px]" />
      <div className="pointer-events-none absolute -bottom-32 left-1/3 size-72 rounded-full bg-[#D8C8A8]/20 blur-[100px]" />

      <div className="relative p-4 sm:p-5">
        {/* Header */}
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
          <div className="flex min-w-0 items-start gap-3">
            <div
              className={`flex size-10 shrink-0 items-center justify-center rounded-2xl shadow-sm ${
                isFailed
                  ? "bg-[#FCEAE7] text-[#B75B4B]"
                  : isConnected
                    ? "bg-[#E9EDE5] text-[#71816A]"
                    : "bg-gradient-to-br from-[#71866A] to-[#465D40] text-white shadow-[#52634D]/20"
              }`}
            >
              {isFailed ? (
                <AlertCircle className="size-5" />
              ) : isConnected ? (
                <Code2 className="size-5" />
              ) : isIndexing ? (
                <Loader2 className="size-5 animate-spin" />
              ) : (
                <Check className="size-5" />
              )}
            </div>

            <div className="min-w-0 flex-1">
              <div className="mb-1.5 flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#DCE5D5] bg-[#EDF2E9] px-2.5 py-1 text-[10px] font-bold uppercase tracking-[0.13em] text-[#607957]">
                  <Sparkles className="size-3" />
                  Repository workspace
                </span>

                {isIndexing && (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-[#E8F0E3] px-2.5 py-1 text-[10px] font-bold uppercase tracking-wide text-[#58744E]">
                    <span className="size-1.5 animate-pulse rounded-full bg-[#718F62]" />
                    Processing
                  </span>
                )}

                {isFailed && (
                  <span className="rounded-full bg-[#FCEAE7] px-2.5 py-1 text-[10px] font-bold uppercase tracking-wide text-[#B75B4B]">
                    Failed
                  </span>
                )}

                {isReady && (
                  <span className="rounded-full bg-[#E5F0E2] px-2.5 py-1 text-[10px] font-bold uppercase tracking-wide text-[#52734A]">
                    Ready
                  </span>
                )}
              </div>

              <h2 className="break-words text-lg font-bold tracking-tight text-[#303A32] sm:text-xl">
                {isIndexing
                  ? "Preparing your repository"
                  : isFailed
                    ? "Repository indexing failed"
                    : isConnected
                      ? "Waiting to prepare your repository"
                      : "Your workspace is ready"}
              </h2>

              <p className="mt-1.5 break-all text-sm font-semibold text-[#607957]">
                {repositoryName}
              </p>

              <p className="mt-2 max-w-2xl text-sm leading-6 text-[#858A7F]">
                {isIndexing
                  ? "We're analyzing your codebase and preparing it for intelligent search and AI-powered insights."
                  : isFailed
                    ? "Something interrupted the indexing process. Check the details below."
                    : isConnected
                      ? "Your repository is selected. Indexing has not started yet."
                      : "Repository processing is complete. Your analysis workspace is ready to explore."}
              </p>
            </div>
          </div>

          <Button
            variant="outline"
            size="sm"
            onClick={fetchStatus}
            disabled={isRefreshing}
            aria-label="Refresh repository indexing status"
            className="h-9 shrink-0 self-start rounded-xl border-[#D8E2D1] bg-white/80 px-3 text-xs font-semibold text-[#526B50] shadow-sm transition-all hover:border-[#9BAD91] hover:bg-[#EDF2E9] hover:text-[#43543D]"
          >
            <RefreshCw
              className={`mr-2 size-3.5 ${
                isRefreshing ? "animate-spin" : ""
              }`}
              aria-hidden="true"
            />
            Refresh status
          </Button>
        </div>

        {/* Progress overview */}
        {isIndexing && (
          <div className="mt-4 rounded-2xl border border-[#DFE7D9] bg-white/75 p-3 shadow-[0_5px_20px_rgba(65,78,55,0.04)] sm:p-4">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.15em] text-[#89947F]">
                  Overall progress
                </p>
                <p className="mt-1.5 text-sm font-semibold text-[#43543D]">
                  {activeIndex >= 0
                    ? INDEXING_STAGES[activeIndex].title
                    : "Preparing indexing job"}
                </p>
              </div>

              <div className="text-right">
                <span className="text-2xl font-bold tracking-tight text-[#526B50] tabular-nums">
                  {progress}
                </span>
                <span className="ml-0.5 text-lg font-semibold text-[#849777]">
                  %
                </span>
              </div>
            </div>

            <div
              className="mt-3 h-2 overflow-hidden rounded-full bg-[#E9EDE4]"
              role="progressbar"
              aria-label="Repository indexing progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progress}
            >
              <div
                className="h-full rounded-full bg-gradient-to-r from-[#879B7C] via-[#6F8865] to-[#526B50] shadow-[0_0_12px_rgba(82,107,80,0.22)] transition-all duration-700 ease-out"
                style={{ width: `${progress}%` }}
              />
            </div>

            <div className="mt-2 flex items-center justify-between gap-2 text-[11px] font-medium text-[#92998D]">
              <span>Repository analysis in progress</span>
              <span>Please keep this workspace available</span>
            </div>
          </div>
        )}

        {/* Indexing timeline */}
        {isIndexing && activeIndex >= 0 && (
          <div className="mt-4">
            <div className="mb-3 flex items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-bold text-[#43543D]">
                  Indexing journey
                </h3>
                <p className="mt-1 text-xs text-[#92998D]">
                  Follow each step as your repository gets prepared.
                </p>
              </div>

              <span className="rounded-full border border-[#DCE5D5] bg-white/75 px-3 py-1.5 text-[11px] font-bold text-[#607957]">
                Step {Math.min(activeIndex + 1, visibleStages.length)} of{" "}
                {visibleStages.length}
              </span>
            </div>

            <ol
              className="grid gap-2 sm:grid-cols-2"
              aria-label="Confirmed indexing stages"
            >
              {visibleStages.map((stage, index) => {
                const complete = activeIndex > index;
                const active = activeIndex === index;

                return (
                  <li
                    key={stage.key}
                    aria-current={active ? "step" : undefined}
                    className={`group relative flex items-start gap-2.5 overflow-hidden rounded-xl border p-3 transition-all duration-300 ${
                      active
                        ? "border-[#9BAD91] bg-gradient-to-br from-[#EDF3E9] to-[#F8FAF5] shadow-[0_6px_22px_rgba(82,107,80,0.10)] ring-1 ring-[#A3B18A]/30"
                        : complete
                          ? "border-[#DDE8D7] bg-[#F5F8F2]/90"
                          : "border-[#E8E8DF] bg-white/55"
                    }`}
                  >
                    {active && (
                      <div className="absolute inset-y-0 left-0 w-1 rounded-l-2xl bg-gradient-to-b from-[#91A985] to-[#526B50]" />
                    )}

                    <div
                      className={`relative z-10 flex size-8 shrink-0 items-center justify-center rounded-xl transition-colors ${
                        active
                          ? "bg-gradient-to-br from-[#71866A] to-[#465D40] text-white shadow-md shadow-[#52634D]/20"
                          : complete
                            ? "bg-[#E2EBDD] text-[#5E7B53]"
                            : "bg-[#F0F0E9] text-[#A3A69B]"
                      }`}
                    >
                      {complete ? (
                        <Check className="size-4" strokeWidth={2.8} />
                      ) : active ? (
                        <Loader2 className="size-4 animate-spin" />
                      ) : (
                        <Circle className="size-4" />
                      )}
                    </div>

                    <div className="min-w-0 flex-1 pt-0.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <p
                          className={`text-xs font-bold leading-5 ${
                            active
                              ? "text-[#43543D]"
                              : complete
                                ? "text-[#607957]"
                                : "text-[#8C9186]"
                          }`}
                        >
                          {stage.title}
                        </p>

                        {active && (
                          <span className="rounded-full bg-[#DDE9D6] px-2 py-0.5 text-[9px] font-bold uppercase tracking-wider text-[#526B50]">
                            In progress
                          </span>
                        )}

                        {complete && (
                          <span className="text-[9px] font-bold uppercase tracking-wider text-[#819578]">
                            Completed
                          </span>
                        )}
                      </div>

                      <p className="mt-1 text-[11px] leading-[1.45] text-[#92998D]">
                        {stage.description}
                      </p>
                    </div>
                  </li>
                );
              })}
            </ol>
          </div>
        )}

        {/* Connected but not started */}
        {isConnected && (
          <div className="mt-4 flex items-start gap-3 rounded-2xl border border-[#E1E7DA] bg-white/70 p-4">
            <div className="flex size-8 shrink-0 items-center justify-center rounded-xl bg-[#E9EDE5] text-[#71816A]">
              <Clock3 className="size-4" />
            </div>
            <div>
              <p className="text-sm font-bold text-[#43543D]">
                Waiting for indexing to begin
              </p>
              <p className="mt-1 text-xs leading-5 text-[#858A7F]">
                Your repository is selected. The indexing worker has not
                started processing it yet.
              </p>
            </div>
          </div>
        )}

        {/* Long-running notice */}
        {isTakingLonger && (
          <div className="mt-3 flex items-start gap-3 rounded-2xl border border-[#E9DDC7] bg-[#FBF6EC] p-4">
            <Clock3 className="mt-0.5 size-4 shrink-0 text-[#A47C47]" />

            <div>
              <p className="text-xs font-bold text-[#85683F]">
                Taking a little longer than expected
              </p>
              <p className="mt-1 text-xs leading-5 text-[#927F62]">
                This repository has been processing for more than two
                minutes. Large repositories or local embedding workloads
                can take longer. Indexing is still active, and you can
                return later.
              </p>
            </div>
          </div>
        )}

        {/* Completion */}
        {isReady && showCompletion && (
          <div
            className="mt-4 flex items-center gap-3 rounded-2xl border border-[#D5E5CE] bg-gradient-to-r from-[#EDF5E9] to-[#F8FAF5] p-4"
            role="status"
          >
            <div className="flex size-10 shrink-0 items-center justify-center rounded-xl bg-[#DCEAD5] text-[#52734A]">
              <Check className="size-5" strokeWidth={2.8} />
            </div>

            <div>
              <p className="text-sm font-bold text-[#435E3D]">
                Indexing completed successfully!
              </p>
              <p className="mt-1 text-xs text-[#71866A]">
                Your {repositoryName} workspace is ready for exploration.
              </p>
            </div>
          </div>
        )}

        {/* Error details */}
        {isFailed && statusData.error_message && (
          <div className="mt-4 rounded-2xl border border-[#EED6D1] bg-[#FFF7F5] p-4">
            <div className="flex items-center gap-2 text-[#B75B4B]">
              <AlertCircle className="size-4" />
              <p className="text-xs font-bold">Error details</p>
            </div>

            <p className="mt-2 break-words text-xs leading-6 text-[#9B655B]">
              {statusData.error_message}
            </p>
          </div>
        )}

        {/* Refresh error */}
        {refreshError && (
          <p
            className="mt-4 rounded-xl border border-[#EED6D1] bg-[#FFF7F5] p-3 text-xs font-medium text-[#B75B4B]"
            role="alert"
          >
            {refreshError}
          </p>
        )}
      </div>
    </section>
  );
}
