"use client";

import { AlertCircle, Check, Circle, Loader2, RefreshCw } from "lucide-react";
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
  const [statusData, setStatusData] = useState<RepositoryStatusData | null>(initialStatus ?? null);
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
        setRefreshError("Status could not be refreshed. Try again in a moment.");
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
      setRefreshError("Status could not be refreshed. Try again in a moment.");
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
    if (statusData?.status !== "indexing") return;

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
  }, [statusData?.status, fetchStatus]);

  useEffect(() => {
    setIsTakingLonger(false);
    if (statusData?.status !== "indexing" || !statusData.indexing_started_at) return;

    const startedAt = Date.parse(statusData.indexing_started_at);
    if (!Number.isFinite(startedAt)) return;

    const remaining = LONG_RUNNING_AFTER_MS - (Date.now() - startedAt);
    if (remaining <= 0) {
      setIsTakingLonger(true);
      return;
    }

    const timer = setTimeout(() => setIsTakingLonger(true), remaining);
    return () => clearTimeout(timer);
  }, [statusData?.status, statusData?.indexing_started_at]);

  if (
    !statusData ||
    (statusData.status === "ready" && statusData.stage === "completed" && !showCompletion)
  ) {
    return null;
  }

  const isIndexing = statusData.status === "indexing";
  const isFailed = statusData.status === "failed";
  const isConnected = statusData.status === "connected";
  const isReady = statusData.status === "ready" && statusData.stage === "completed";
  const currentStage = statusData.stage ?? "queued";
  const activeStageKey = statusData.status === "ready" ? "completed" : currentStage;
  const activeIndex = INDEXING_STAGES.findIndex((stage) => stage.key === activeStageKey);

  return (
    <section
      aria-live="polite"
      aria-label={`Repository indexing status for ${statusData.full_name || statusData.name}`}
      className={`rounded-xl border p-4 shadow-sm ${
        isFailed
          ? "border-destructive/40 bg-destructive/5 text-destructive"
          : isConnected
            ? "border-muted-foreground/20 bg-muted/30 text-foreground"
            : "border-primary/20 bg-primary/5 text-foreground"
      } ${className}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          {isIndexing && <Loader2 className="text-primary mt-0.5 size-5 animate-spin" aria-hidden="true" />}
          {isFailed && <AlertCircle className="text-destructive mt-0.5 size-5" aria-hidden="true" />}
          {isConnected && <Circle className="text-muted-foreground mt-0.5 size-5" aria-hidden="true" />}
          {!isIndexing && !isFailed && !isConnected && <Check className="mt-0.5 size-5 text-emerald-600" aria-hidden="true" />}

          <div>
            <h2 className="text-sm font-semibold">
              {isIndexing
                ? `Indexing ${statusData.full_name || statusData.name}…`
                : isFailed
                  ? `Indexing failed for ${statusData.full_name || statusData.name}`
                  : isConnected
                    ? `${statusData.full_name || statusData.name} is connected`
                    : `Repository ${statusData.full_name || statusData.name} is ready`}
            </h2>
            <p className="text-muted-foreground mt-1 text-xs">
              {isIndexing
                ? "You can stay on this page or return later; the dashboard restores the current status."
                : isFailed
                  ? "The indexing job stopped before completion. Use Retry Indexing to try again."
                  : isConnected
                    ? "Indexing has not started yet."
                    : "Repository processing is complete."}
            </p>
          </div>
        </div>

        <Button
          variant="ghost"
          size="sm"
          onClick={fetchStatus}
          disabled={isRefreshing}
          className="h-8 px-2 text-xs"
          aria-label="Refresh repository indexing status"
        >
          <RefreshCw className={`size-3.5 ${isRefreshing ? "animate-spin" : ""}`} aria-hidden="true" />
          <span className="ml-1">Refresh</span>
        </Button>
      </div>

      {isIndexing && activeIndex >= 0 && (
        <>
          <p className="text-muted-foreground mt-4 text-xs" aria-live="polite">
            Current stage: {INDEXING_STAGES[activeIndex].title}. {INDEXING_STAGES[activeIndex].description}
          </p>
          <ol className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-4" aria-label="Confirmed indexing stages">
            {INDEXING_STAGES.slice(0, -1).map((stage, index) => {
              const complete = activeIndex > index;
              const active = activeIndex === index;
              return (
                <li
                  key={stage.key}
                  aria-current={active ? "step" : undefined}
                  className={`flex items-start gap-2 rounded-md border p-2 text-xs ${
                    active
                      ? "border-primary/40 bg-background font-medium"
                      : complete
                        ? "border-emerald-600/20 bg-emerald-600/5 text-emerald-800"
                        : "border-border text-muted-foreground"
                  }`}
                >
                  {complete ? (
                    <Check className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                  ) : active ? (
                    <Loader2 className="mt-0.5 size-3.5 shrink-0 animate-spin" aria-hidden="true" />
                  ) : (
                    <Circle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span>{stage.title}</span>
                </li>
              );
            })}
          </ol>
          {isTakingLonger && (
            <p className="mt-3 rounded-md bg-background/70 p-3 text-xs text-muted-foreground">
              This repository is taking longer than two minutes to process. Indexing is still active; large repositories or local embedding workloads can take longer. You can refresh status or return later.
            </p>
          )}
        </>
      )}

      {isReady && showCompletion && (
        <p className="mt-3 rounded-md bg-background/70 p-3 text-sm" role="status">
          Indexing complete. The {statusData.full_name || statusData.name} workspace is ready.
        </p>
      )}

      {isFailed && statusData.error_message && (
        <div className="border-destructive/20 bg-background/50 text-destructive mt-3 rounded-lg border p-3 text-xs">
          <p className="font-medium">Error details</p>
          <p className="mt-0.5 break-words">{statusData.error_message}</p>
        </div>
      )}

      {refreshError && (
        <p className="mt-3 text-xs text-destructive" role="alert">
          {refreshError}
        </p>
      )}
    </section>
  );
}
