
import Link from "next/link";

import {
  ArrowUpRight,
  Sparkles,
  Database,
  Search,
  Bot,
  type LucideIcon,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { siteConfig } from "@/lib/constants";

export function Hero() {
  return (
    <section className="relative overflow-hidden bg-[#F5F3EC]">

      {/* Original background decoration */}
      <div
        className="pointer-events-none absolute inset-0"
        aria-hidden="true"
      >
        <div className="absolute -top-40 left-1/2 h-[560px] w-[900px] -translate-x-1/2 rounded-full bg-[#DDE5D2]/60 blur-[110px]" />

        <div className="absolute right-[-100px] top-48 h-[350px] w-[350px] rounded-full bg-[#E6E9D2]/50 blur-[100px]" />

        <div className="absolute bottom-0 left-[-100px] h-[300px] w-[300px] rounded-full bg-[#E7E3D8]/70 blur-[100px]" />
      </div>

      <div className="relative mx-auto flex max-w-7xl flex-col items-center gap-14 px-6 pb-24 pt-20 text-center sm:pt-28 lg:px-10">

        {/* Updated badge */}
        <Badge
          variant="outline"
          className="relative gap-2 rounded-full border-[#C9D2BD] bg-[#EDF0E5] px-4 py-2 text-xs font-medium tracking-wide text-[#52634D]"
        >
          <Sparkles className="size-3.5" />
          YOUR INTELLIGENT CODE COMPANION
        </Badge>

        {/* Main heading */}
        <div className="relative isolate max-w-4xl space-y-7">

          {/* Soft circular green tint behind the quote */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -z-10 left-1/2 top-[35%] size-[300px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#A3B18A]/25 blur-[80px] sm:size-[420px] lg:size-[520px] lg:blur-[100px]"
          />

          {/* Original headline retained */}
          <h1 className="relative text-5xl font-semibold leading-[1.08] tracking-[-0.045em] text-[#303A32] text-balance sm:text-6xl lg:text-[76px]">

            Your code tells a story.

            <br />

            <span className="font-serif font-medium italic text-[#718566]">
              Understand every bit.
            </span>

          </h1>

          {/* Updated application description */}
          <p className="relative mx-auto max-w-2xl text-base leading-8 text-[#777B72] sm:text-lg">
            {siteConfig.description}
          </p>

        </div>

        {/* Get Started button */}
        <div className="relative flex items-center justify-center">

          <Button
            size="lg"
            className="group h-12 gap-3 rounded-xl bg-[#52634D] px-8 font-semibold text-white shadow-sm transition-all duration-300 hover:bg-[#3F503B] hover:shadow-md"
            render={<Link href="/login" prefetch={false} />}
          >
            Get Started

            <ArrowUpRight className="size-5 transition-transform duration-300 group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />

          </Button>

        </div>

        {/* Glassy RAG workflow preview */}
        <div className="relative w-full max-w-5xl pt-4">

          {/* Ambient glass lighting */}
          <div className="pointer-events-none absolute -left-16 top-20 size-64 rounded-full bg-[#A3B18A]/25 blur-[90px]" />

          <div className="pointer-events-none absolute -right-16 bottom-12 size-72 rounded-full bg-[#B9CEAF]/30 blur-[100px]" />

          <div className="relative overflow-hidden rounded-2xl border border-white/90 bg-gradient-to-br from-white/80 via-[#F4F7EF]/75 to-[#DCE8D4]/65 text-left shadow-[0_30px_90px_-35px_rgba(65,82,61,0.30)] backdrop-blur-2xl">

            {/* Window bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#D5E0CE]/80 bg-gradient-to-r from-white/60 to-[#E5EDDE]/70 px-5 py-4 sm:px-7">

              <div className="flex items-center gap-3">

                <div className="flex gap-1.5">
                  <span className="size-2.5 rounded-full bg-[#D5A49B]" />
                  <span className="size-2.5 rounded-full bg-[#D7C58A]" />
                  <span className="size-2.5 rounded-full bg-[#A3B18A]" />
                </div>

                <span className="font-mono text-xs font-medium text-[#657260]">
                  repomind-ai / workflow
                </span>

              </div>

              <Badge
                variant="outline"
                className="border-[#C8D8BF] bg-[#E5EDDE]/80 text-[10px] text-[#52634D]"
              >
                <span className="mr-1.5 size-1.5 rounded-full bg-[#718566]" />
                WORKFLOW PREVIEW
              </Badge>

            </div>

            {/* Workflow content */}
            <div className="space-y-6 p-5 sm:p-8">

              <div className="flex flex-wrap items-center justify-between gap-3">

                <div>

                  <p className="text-xs font-medium uppercase tracking-[0.16em] text-[#71866A]">
                    Intelligent repository workspace
                  </p>

                  <h2 className="mt-1 text-xl font-semibold tracking-tight text-[#303A32]">
                    From source code to understanding.
                  </h2>

                </div>

                <span className="rounded-lg border border-[#D5E0CE] bg-white/60 px-3 py-2 text-xs font-medium text-[#657260] shadow-sm backdrop-blur-xl">
                  RAG-powered workflow
                </span>

              </div>

              {/* Three actual application workflow cards */}
              <div className="grid auto-rows-fr gap-4 sm:grid-cols-3">

                <WorkflowCard
                  icon={Database}
                  step="01"
                  title="Repository Indexing"
                  description="Parse, chunk and embed supported source files into a searchable repository index."
                  detail="Code parsing · Embeddings · ChromaDB"
                  variant="light"
                />

                <WorkflowCard
                  icon={Search}
                  step="02"
                  title="Hybrid Code Retrieval"
                  description="Find relevant source code using semantic search and keyword-based retrieval."
                  detail="Vector search · BM25 · RRF"
                  variant="sage"
                />

                <WorkflowCard
                  icon={Bot}
                  step="03"
                  title="Grounded AI Answers"
                  description="Get technical explanations using retrieved code evidence and verifiable source citations."
                  detail="Code context · LLM · Citations"
                  variant="olive"
                />

              </div>

              {/* Source-grounded intelligence panel */}
              <div className="relative flex flex-col gap-4 overflow-hidden rounded-xl border border-[#82977A]/70 bg-gradient-to-r from-[#40583E] via-[#607957] to-[#849777] p-5 shadow-[0_8px_25px_rgba(65,88,58,0.18)] backdrop-blur-xl sm:flex-row sm:items-center">

                {/* Glass reflections */}
                <div className="pointer-events-none absolute -right-10 -top-24 size-52 rounded-full bg-white/15 blur-3xl" />

                <div className="pointer-events-none absolute -bottom-24 left-1/3 size-48 rounded-full bg-[#C8DBB9]/20 blur-3xl" />

                <div className="relative flex size-11 shrink-0 items-center justify-center rounded-xl border border-white/25 bg-white/20 text-white shadow-sm backdrop-blur-xl">

                  <Sparkles className="size-5" />

                </div>

                <div className="relative flex-1 space-y-1">

                  <p className="text-xs font-semibold uppercase tracking-wider text-[#E3EDDB]">
                    Source-grounded intelligence
                  </p>

                  <p className="text-sm leading-6 text-[#FFFEFA]">
                    Technical answers built from your actual repository
                    code, with source evidence you can explore and verify.
                  </p>

                </div>

                <span className="relative w-fit shrink-0 rounded-full border border-white/25 bg-white/20 px-3 py-1 text-[10px] font-semibold text-white backdrop-blur-xl">
                  RAG POWERED
                </span>

              </div>

            </div>

          </div>

          <p className="relative mt-5 text-center text-xs tracking-wide text-[#71866A]">
            From repository indexing to evidence-based code understanding.
          </p>

        </div>

      </div>
    </section>
  );
}


/* ========================================
   WORKFLOW CARD COMPONENT
======================================== */

function WorkflowCard({
  icon: Icon,
  step,
  title,
  description,
  detail,
  variant = "light",
}: {
  icon: LucideIcon;
  step: string;
  title: string;
  description: string;
  detail: string;
  variant?: "light" | "sage" | "olive";
}) {

  const glassVariants = {
    light:
      "from-white/90 via-[#F4F8EF]/85 to-[#DCE8D4]/90",

    sage:
      "from-[#F8FBF4]/90 via-[#E5EDDE]/85 to-[#C8DBB9]/90",

    olive:
      "from-[#F5F8EF]/90 via-[#DCE8D4]/85 to-[#B9CEAF]/90",
  };

  return (
    <div
      className={`group relative flex h-full flex-col overflow-hidden rounded-xl border border-white/90 bg-gradient-to-br ${glassVariants[variant]} p-5 shadow-[0_8px_25px_rgba(65,88,58,0.08)] backdrop-blur-xl transition-all duration-300 hover:-translate-y-1 hover:border-[#A3B18A] hover:shadow-[0_15px_35px_rgba(65,88,58,0.16)]`}
    >

      {/* Soft glass reflection */}
      <div className="pointer-events-none absolute -right-12 -top-12 size-36 rounded-full bg-white/50 blur-2xl transition-all duration-500 group-hover:bg-white/70" />

      {/* Top glass highlight */}
      <div className="pointer-events-none absolute inset-x-5 top-0 h-px bg-gradient-to-r from-transparent via-white to-transparent" />

      <div className="relative flex items-center justify-between">

        <p className="font-mono text-[11px] font-semibold tracking-wider text-[#71866A]">
          STEP {step}
        </p>

        <span className="flex size-9 shrink-0 items-center justify-center rounded-full border border-white/30 bg-gradient-to-br from-[#71866A] to-[#40583E] text-white shadow-sm transition-transform duration-300 group-hover:scale-110">

          <Icon
            className="size-[19px]"
            strokeWidth={1.8}
            aria-hidden="true"
          />

        </span>

      </div>

      {/* Workflow title */}
      <h3 className="relative mt-4 text-lg font-bold tracking-tight text-[#303A32]">
        {title}
      </h3>

      {/* Workflow description */}
      <p className="relative mt-2 flex-1 text-[13px] leading-6 text-[#52634D]">
        {description}
      </p>

      {/* Technologies used */}
      <div className="relative mt-4 border-t border-[#A3B18A]/30 pt-3">

        <p className="text-[10px] font-semibold leading-5 text-[#607957]">
          {detail}
        </p>

      </div>

    </div>
  );
}
