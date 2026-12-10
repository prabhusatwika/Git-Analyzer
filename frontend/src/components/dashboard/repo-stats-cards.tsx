
"use client";

import { useEffect, useState } from "react";

import {
  Files,
  Network,
  Code2,
  Braces,
  Sparkles,
} from "lucide-react";

import type { RepositoryStats } from "@/lib/dashboard/types";

interface RepoStatsCardsProps {
  stats: RepositoryStats;
  hasConnectedRepository: boolean;
}

function AnimatedNumber({
  value,
}: {
  value: number | null;
}) {
  const [displayValue, setDisplayValue] = useState(0);

  useEffect(() => {
    if (value === null) return;

    const reducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;

    if (reducedMotion || value === 0) {
      setDisplayValue(value);
      return;
    }

    const duration = 850;
    const startTime = performance.now();

    let animationFrame: number;

    const animate = (currentTime: number) => {
      const elapsed = currentTime - startTime;

      const progress = Math.min(
        elapsed / duration,
        1,
      );

      const easedProgress =
        1 - Math.pow(1 - progress, 3);

      setDisplayValue(
        Math.round(value * easedProgress),
      );

      if (progress < 1) {
        animationFrame =
          requestAnimationFrame(animate);
      }
    };

    animationFrame =
      requestAnimationFrame(animate);

    return () =>
      cancelAnimationFrame(animationFrame);
  }, [value]);

  return (
    <span
      className="tabular-nums"
      aria-label={
        value === null
          ? "Unavailable"
          : value.toLocaleString()
      }
    >
      {value === null
        ? "—"
        : displayValue.toLocaleString()}
    </span>
  );
}

export function RepoStatsCards({
  stats,
  hasConnectedRepository,
}: RepoStatsCardsProps) {
  const cards = [
    {
      id: "files",
      icon: Files,
      label: "Files mapped",
      value: stats.filesMapped,
    },
    {
      id: "relationships",
      icon: Network,
      label: "Code relationships",
      value: stats.codeRelationships,
    },
    {
      id: "functions",
      icon: Code2,
      label: "Functions detected",
      value: stats.functionsDetected,
    },
    {
      id: "classes",
      icon: Braces,
      label: "Classes detected",
      value: stats.classesDetected,
    },
  ];

  const availableCount = cards.filter(
    (card) => card.value !== null,
  ).length;

  const hasInsights = availableCount > 0;

  return (
    <section
      aria-label="Repository intelligence"
      className="space-y-3"
    >
      {/* Minimal section heading */}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Sparkles className="size-4 text-[#71866A]" />

            <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#71866A]">
              Codebase intelligence
            </p>
          </div>

          <h2 className="mt-1.5 text-xl font-bold tracking-tight text-[#304831] sm:text-2xl">
            Repository insights
          </h2>
        </div>

        {/* Analysis status */}

        <div className="inline-flex items-center gap-2 rounded-full border border-[#C7D6BE] bg-[#E5EDDE] px-3 py-1.5 text-xs font-semibold text-[#526B50]">
          <span
            className={`size-2 rounded-full ${
              hasInsights
                ? "bg-[#718F62]"
                : "bg-[#A5AD9D]"
            }`}
          />

          {!hasConnectedRepository
            ? "Getting started"
            : availableCount === cards.length
              ? "Analysis available"
              : hasInsights
                ? "Partial insights"
                : "Awaiting insights"}
        </div>
      </div>

      {/* Compact statistics cards */}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {cards.map((card) => {
          const Icon = card.icon;

          return (
            <article
              key={card.id}
              className="
                group relative isolate overflow-hidden
                rounded-[20px]
                border border-[#C7D6BE]/90
                bg-gradient-to-br
                from-[#FAFCF7]
                via-[#EDF3E7]
                to-[#DCE8D4]
                p-4
                shadow-[0_5px_20px_rgba(65,88,58,0.06)]
                backdrop-blur-xl
                transition-all duration-300
                motion-safe:hover:-translate-y-1
                hover:border-[#9DB594]
                hover:shadow-[0_12px_30px_rgba(65,88,58,0.13)]
              "
            >
              {/* Soft ambient glass lighting */}

              <div
                aria-hidden="true"
                className="
                  pointer-events-none absolute
                  -right-12 -top-12
                  size-36 rounded-full
                  bg-white/80 blur-3xl
                "
              />

              <div
                aria-hidden="true"
                className="
                  pointer-events-none absolute
                  -bottom-16 -left-12
                  size-36 rounded-full
                  bg-[#A5BB95]/25 blur-3xl
                "
              />

              <div className="relative">
                <div className="flex items-center gap-3">

                  {/* Icon */}

                  <div
                    className="
                      flex size-10 shrink-0
                      items-center justify-center
                      rounded-[12px]
                      border border-white/40
                      bg-gradient-to-br
                      from-[#71866A]
                      to-[#405B3B]
                      text-[#F5F8EF]
                      shadow-[0_5px_12px_rgba(65,88,58,0.18)]
                      transition-transform duration-300
                      motion-safe:group-hover:scale-110
                    "
                  >
                    <Icon
                      className="size-5"
                      strokeWidth={1.8}
                    />
                  </div>

                  {/* Animated statistic */}

                  <p className="min-w-0 break-all text-[28px] font-bold leading-none tracking-tight text-[#304831]">
                    <AnimatedNumber
                      value={card.value}
                    />
                  </p>
                </div>

                {/* Statistic label */}

                <h3 className="mt-3 text-sm font-bold tracking-tight text-[#405B3B]">
                  {card.label}
                </h3>

                {/* Show additional information only when necessary */}

                {(!hasConnectedRepository ||
                  card.value === null) && (
                  <p className="mt-1 text-xs font-medium leading-5 text-[#657B5D]">
                    {!hasConnectedRepository
                      ? "Connect a repository to begin"
                      : "Analysis pending or unavailable"}
                  </p>
                )}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
