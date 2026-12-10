
"use client";

import {
  AlertCircle,
  ArrowRight,
  Clock3,
  Code2,
  ExternalLink,
  FolderGit2,
  GitBranch,
  GitFork,
  Globe,
  Loader2,
  Lock,
  MessageSquareText,
  Sparkles,
  Star,
  Unplug,
} from "lucide-react";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, useTransition } from "react";

import { RepoIndexingProgress } from "@/components/dashboard/repo-indexing-progress";
import { Button } from "@/components/ui/button";
import type { ConnectedRepository } from "@/lib/dashboard/types";
import { disconnectRepositoryAction } from "@/lib/chat/actions";
import type { AuthUser } from "@/auth/types";

interface ConnectedRepoCardProps {
  repository: ConnectedRepository;
  user: AuthUser;
}

export function formatRelativeTime(
  dateString?: string | null
): string | null {
  if (!dateString || !dateString.trim()) {
    return null;
  }

  const parsedMs = Date.parse(dateString);

  if (Number.isNaN(parsedMs)) {
    return null;
  }

  const diffDays = Math.max(
    0,
    Math.floor(
      (Date.now() - parsedMs) / (1000 * 60 * 60 * 24)
    )
  );

  if (diffDays === 0) return "today";
  if (diffDays === 1) return "yesterday";
  if (diffDays < 30) return `${diffDays} days ago`;

  if (diffDays < 365) {
    const months = Math.floor(diffDays / 30);

    return months === 1
      ? "1 month ago"
      : `${months} months ago`;
  }

  const years = Math.floor(diffDays / 365);

  return years === 1
    ? "1 year ago"
    : `${years} years ago`;
}

export function ConnectedRepoCard({
  repository,
}: ConnectedRepoCardProps) {
  const router = useRouter();

  const [error, setError] = useState<string | null>(null);

  const [isDisconnecting, startDisconnectTransition] =
    useTransition();

  const formattedUpdatedAt = formatRelativeTime(
    repository.updatedAt
  );

  const [ownerName, repositoryName] =
    repository.fullName.split("/");

  const isReady =
    repository.status === "ready" &&
    repository.stage === "completed";

  const isFailed = repository.status === "failed";

  async function handleDisconnect() {
    startDisconnectTransition(async () => {
      setError(null);

      try {
        const result = await disconnectRepositoryAction();

        if (!result.success) {
          setError(
            result.message ||
              "Failed to disconnect repository."
          );
          return;
        }

        router.refresh();
      } catch {
        setError("Failed to disconnect repository.");
      }
    });
  }

  if (!isReady) {
    return (
      <div className="space-y-4">
      <RepoIndexingProgress
        key={repository.id}
        initialStatus={{
          repository_id: repository.id,
          github_repo_id: null,
          name: repository.name,
          full_name: repository.fullName,
          status: repository.status ?? "connected",
          stage: repository.stage ?? "connected",
          progress_pct: repository.progressPct ?? 0,
          error_message: repository.errorMessage ?? null,
          indexing_started_at: repository.indexingStartedAt ?? null,
          indexing_completed_at: repository.indexingCompletedAt ?? null,
          is_active: true,
        }}
      />
      </div>
    );
  }

  const metadata = [
    {
      icon: Star,
      label: "Repository stars",
      value: repository.stars.toLocaleString(),
    },
    {
      icon: GitFork,
      label: "Repository forks",
      value: repository.forks.toLocaleString(),
    },
    {
      icon: GitBranch,
      label: "Default branch",
      value: repository.defaultBranch || "Unavailable",
    },
  ];

  return (
    <div className="space-y-4">

      {/* Main connected repository card */}
      <section className="relative isolate overflow-hidden rounded-[26px] border border-[#82977A]/50 bg-gradient-to-br from-[#304831] via-[#4B6547] to-[#71866A] text-white shadow-[0_16px_40px_rgba(48,72,49,0.20)]">

        {/* Ambient lighting */}
        <div className="pointer-events-none absolute -right-24 -top-32 size-[380px] rounded-full bg-[#C5DDB0]/25 blur-[100px]" />

        <div className="pointer-events-none absolute -bottom-40 -left-20 size-[360px] rounded-full bg-[#A6B98B]/20 blur-[100px]" />

        <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white/70 to-transparent" />

        <div className="relative p-5 sm:p-6 lg:p-7">

          {/* Repository identity */}
          <div className="flex flex-wrap items-start justify-between gap-4">

            <div className="flex min-w-0 flex-1 items-start gap-4">

              <div className="relative flex size-14 shrink-0 items-center justify-center rounded-[18px] border border-white/30 bg-white/15 shadow-lg backdrop-blur-xl sm:size-16">

                <div className="absolute inset-1.5 rounded-[13px] border border-white/10" />

                <FolderGit2
                  className="size-7 text-[#EAF3E2]"
                  strokeWidth={1.6}
                />
              </div>

              <div className="min-w-0 flex-1">

                <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-[#D5E5C9]">
                  Connected codebase
                </p>

                <h3 className="mt-1.5 break-words text-xl font-bold tracking-tight text-[#FFFEF6] sm:text-2xl lg:text-[28px]">
                  {repositoryName || repository.fullName}
                </h3>

                {repositoryName && (
                  <p className="mt-1 break-all text-sm font-medium text-[#D5E5C9]">
                    {ownerName}
                  </p>
                )}
              </div>
            </div>

            {/* Active indicator */}
            <span className="inline-flex shrink-0 items-center gap-2 rounded-full border border-[#E1EFD5]/60 bg-[#DCE9CE] px-3 py-1.5 text-xs font-bold text-[#354C36] shadow-sm">

              <span className="relative flex size-2">
                <span className="absolute inline-flex h-full w-full rounded-full bg-[#718F62] opacity-60 motion-safe:animate-ping" />

                <span className="relative inline-flex size-2 rounded-full bg-[#526B50]" />
              </span>

              Active
            </span>
          </div>

          {/* Repository description */}
          {repository.description && (
            <p className="mt-4 max-w-3xl text-sm font-medium leading-6 text-[#E1EBD9]">
              {repository.description}
            </p>
          )}

          {/* Visibility and language */}
          <div className="mt-5 flex flex-wrap items-center gap-2">

            <span className="inline-flex items-center gap-2 rounded-full border border-white/20 bg-white/10 px-3 py-1.5 text-xs font-semibold text-[#F1F6EB] backdrop-blur-lg">

              {repository.isPrivate ? (
                <Lock className="size-3.5 text-[#D5E5C9]" />
              ) : (
                <Globe className="size-3.5 text-[#D5E5C9]" />
              )}

              {repository.isPrivate ? "Private" : "Public"}
            </span>

            {repository.language && (
              <span className="inline-flex items-center gap-2 rounded-full border border-white/20 bg-white/10 px-3 py-1.5 text-xs font-semibold text-[#F1F6EB] backdrop-blur-lg">

                <Code2 className="size-3.5 text-[#D5E5C9]" />

                {repository.language}
              </span>
            )}
          </div>

          {/* Compact metadata cards */}
          <div className="mt-5 grid gap-3 sm:grid-cols-3">

            {metadata.map((item) => (
              <div
                key={item.label}
                className="group relative flex min-w-0 items-center gap-3 overflow-hidden rounded-2xl border border-white/20 bg-white/10 p-3.5 shadow-sm backdrop-blur-xl transition-all duration-300 hover:-translate-y-0.5 hover:border-white/40 hover:bg-white/20 sm:p-4"
              >

                {/* Glass reflection */}
                <div className="pointer-events-none absolute -right-8 -top-8 size-20 rounded-full bg-white/10 blur-2xl" />

                {/* Icon */}
                <div className="relative flex size-11 shrink-0 items-center justify-center rounded-xl border border-white/15 bg-white/10 text-[#DCEAD3] transition-transform duration-300 group-hover:scale-105">

                  <item.icon
                    className="size-5"
                    strokeWidth={1.8}
                  />
                </div>

                {/* Value and label */}
                <div className="relative min-w-0">

                  <p className="break-words text-xl font-bold tracking-tight text-[#FFFEF6] sm:text-2xl">
                    {item.value}
                  </p>

                  <p className="mt-0.5 text-xs font-medium leading-5 text-[#D5E5C9]">
                    {item.label}
                  </p>
                </div>
              </div>
            ))}
          </div>

          {/* Last updated */}
          <div className="mt-4 flex items-center gap-2 text-xs font-medium text-[#D5E5C9]">

            <Clock3 className="size-4" />

            <span>
              Updated {formattedUpdatedAt ?? "date unavailable"}
            </span>
          </div>

          {/* Error state */}
          {error && (
            <div
              role="alert"
              className="mt-4 flex items-start gap-3 rounded-2xl border border-[#F1C5BB]/40 bg-[#F1C5BB]/10 p-4 text-sm text-[#FFE5DF]"
            >
              <AlertCircle className="mt-0.5 size-5 shrink-0" />

              <p>{error}</p>
            </div>
          )}

          {/* Repository actions */}
          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/20 pt-4">

            {/* GitHub button */}
            <a
              href={repository.htmlUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="group inline-flex min-h-10 items-center gap-2 rounded-xl border border-white/25 bg-white/10 px-4 py-2.5 text-sm font-semibold text-[#FFFEF6] backdrop-blur-xl transition-all duration-300 hover:-translate-y-0.5 hover:bg-white/20"
            >

              <ExternalLink className="size-4 transition-transform duration-300 group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />

              View on GitHub
            </a>

            {/* Burgundy disconnect button */}
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={isDisconnecting}
              onClick={handleDisconnect}
              className="h-10 gap-2 rounded-xl border border-[#D18A80]/70 bg-gradient-to-r from-[#B65E58] to-[#8C393B] px-4 text-xs font-semibold text-[#FFF3EF] shadow-[0_5px_16px_rgba(110,35,38,0.25)] transition-all duration-300 hover:-translate-y-0.5 hover:from-[#C16A63] hover:to-[#9B4244] hover:text-white hover:shadow-[0_7px_20px_rgba(110,35,38,0.35)]"
            >

              {isDisconnecting ? (
                <Loader2 className="size-4 animate-spin" />
              ) : (
                <Unplug className="size-4" />
              )}

              {isDisconnecting
                ? "Disconnecting..."
                : "Disconnect repository"}
            </Button>
          </div>
        </div>
      </section>

      {/* AI Chat call-to-action */}
      <section className="group relative isolate overflow-hidden rounded-[22px] border border-[#B9CBAF]/80 bg-gradient-to-r from-[#F4F8EF] via-[#E5EEDC] to-[#D1E2C4] p-4 shadow-[0_8px_25px_rgba(65,88,58,0.07)] backdrop-blur-xl sm:p-5">

        {/* Ambient lighting */}
        <div className="pointer-events-none absolute -right-12 -top-20 size-48 rounded-full bg-white/60 blur-3xl" />

        <div className="pointer-events-none absolute -bottom-20 left-1/3 size-48 rounded-full bg-[#A3B18A]/25 blur-3xl" />

        <div className="relative flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">

          {/* AI Chat information */}
          <div className="flex min-w-0 items-center gap-4">

            <div className="relative flex size-12 shrink-0 items-center justify-center rounded-2xl border border-white/40 bg-gradient-to-br from-[#71866A] to-[#405B3B] text-white shadow-lg shadow-[#526B50]/20 transition-transform duration-300 group-hover:scale-105">

              <Sparkles
                className="size-6"
                strokeWidth={1.7}
              />

              <span className="absolute -right-1 -top-1 size-2.5 rounded-full border-2 border-[#E5EEDC] bg-[#A3B98F] motion-safe:animate-pulse" />
            </div>

            <div className="min-w-0">

              <p className="text-[10px] font-bold uppercase tracking-[0.16em] text-[#71866A]">
                AI-powered workspace
              </p>

              <h4 className="mt-1 text-base font-bold tracking-tight text-[#354C36] sm:text-lg">
                Let&apos;s talk about your code.
              </h4>

              <p className="mt-1 text-xs font-medium leading-5 text-[#60745A] sm:text-sm">
                {isReady
                  ? "Your codebase. Your questions. Intelligent answers."
                  : isFailed
                    ? "Retry repository indexing to unlock AI-powered analysis."
                    : "AI-powered analysis will be available once repository indexing is complete."}
              </p>
            </div>
          </div>

          {/* Start AI Chat button */}
          {isReady && !isDisconnecting ? (
            <Link
              href="/dashboard/ai-chat"
              className="group/chat inline-flex min-h-11 shrink-0 items-center justify-center gap-2.5 rounded-xl border border-white/25 bg-gradient-to-r from-[#526B50] to-[#304831] px-5 py-3 text-sm font-semibold text-white shadow-[0_6px_18px_rgba(53,76,54,0.22)] transition-all duration-300 hover:-translate-y-0.5 hover:from-[#607B58] hover:to-[#435E40] hover:shadow-lg"
            >

              <MessageSquareText className="size-4" />

              Start AI Chat

              <ArrowRight className="size-4 transition-transform duration-300 group-hover/chat:translate-x-1" />
            </Link>
          ) : (
            <Button
              type="button"
              disabled
              className="h-11 shrink-0 gap-2 rounded-xl border border-[#C1D0B7] bg-[#DCE7D4] px-5 text-sm font-semibold text-[#657B5D] shadow-none"
            >

              {isDisconnecting ? (
                <Loader2 className="size-4 animate-spin" />
              ) : isFailed ? (
                <AlertCircle className="size-4" />
              ) : (
                <Clock3 className="size-4" />
              )}

              {isDisconnecting
                ? "Disconnecting..."
                : isFailed
                  ? "Indexing required"
                  : "Awaiting indexing"}
            </Button>
          )}
        </div>
      </section>
    </div>
  );
}
