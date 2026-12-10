
import {
  Code2,
  FolderGit2,
  GitBranch,
  Layers,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

import { ConnectedRepoCard } from "@/components/dashboard/connected-repo-card";
import { ConnectRepoButton } from "@/components/dashboard/connect-repo-button";
import type { ConnectedRepository } from "@/lib/dashboard/types";
import type { AuthUser } from "@/auth/types";

interface RecentReposSectionProps {
  connectedRepository: ConnectedRepository | null;
  user: AuthUser;
}

export function RecentReposSection({
  user,
  connectedRepository,
}: RecentReposSectionProps) {
  const hasConnected = connectedRepository !== null;

  const buttonClassName =
    "rounded-xl border border-white/20 bg-gradient-to-r from-[#526B50] to-[#354C36] font-semibold text-white shadow-[0_6px_20px_rgba(53,76,54,0.20)] transition-all duration-300 hover:-translate-y-0.5 hover:from-[#607B58] hover:to-[#435E40] hover:text-white hover:shadow-lg";

  return (
    <section
      className="relative isolate scroll-mt-20 overflow-hidden rounded-[30px] border border-[#C7D6BE] bg-gradient-to-br from-[#DCE8D4] via-[#EFF4E8] to-[#CFDEC5] shadow-[0_16px_45px_rgba(65,78,55,0.09)]"
    >
      {/* Ambient glass lighting */}
      <div className="pointer-events-none absolute -right-20 -top-32 size-[380px] rounded-full bg-white/60 blur-[100px]" />

      <div className="pointer-events-none absolute -bottom-32 -left-20 size-[380px] rounded-full bg-[#A3B18A]/35 blur-[100px]" />

      <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white to-transparent" />

      <div className="relative p-5 sm:p-7 lg:p-9">

        {/* Workspace header */}
        <div className="flex flex-wrap items-center justify-between gap-4">

          <div className="flex items-center gap-3">

            <div className="flex size-11 shrink-0 items-center justify-center rounded-2xl border border-white/80 bg-white/55 text-[#526B50] shadow-sm backdrop-blur-xl">
              <Layers className="size-5" />
            </div>

            <div>
              <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#657B5D]">
                Your intelligent workspace
              </p>

              <h2 className="mt-1 text-base font-bold tracking-tight text-[#354C36] sm:text-lg">
                Repository management
              </h2>
            </div>
          </div>

          {hasConnected ? (
            <ConnectRepoButton
              user={user}
              hasConnectedRepository={true}
              indexingFailed={connectedRepository?.status === "failed"}
              size="sm"
              variant="default"
              className={`${buttonClassName} h-10 px-4`}
            />
          ) : (
            <span className="inline-flex items-center gap-2 rounded-full border border-white/80 bg-white/45 px-3 py-1.5 text-xs font-semibold text-[#607957] backdrop-blur-lg">
              <span className="size-2 rounded-full bg-[#849777]" />
              Ready to connect
            </span>
          )}
        </div>

        {/* Connected repository */}
        {connectedRepository ? (
          <div className="mt-6">
            <ConnectedRepoCard
              repository={connectedRepository}
              user={user}
            />
          </div>
        ) : (
          <>
            {/* Repository connection hero */}
            <div className="grid min-h-[340px] items-center gap-8 py-8 lg:grid-cols-[1.15fr_0.85fr] lg:gap-12 lg:py-12">

              {/* Left content */}
              <div className="relative z-10">

                <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-white/80 bg-white/50 px-3 py-1.5 text-xs font-semibold text-[#526B50] backdrop-blur-xl">
                  <Sparkles className="size-3.5" />
                  Unlock your codebase
                </div>

                <h3 className="max-w-xl text-3xl font-bold leading-[1.2] tracking-tight text-[#304831] sm:text-4xl lg:text-[44px]">
                  Great insights start with{" "}
                  <span className="text-[#71866A]">
                    your code.
                  </span>
                </h3>

                <p className="mt-5 max-w-lg text-sm font-medium leading-7 text-[#526B50] sm:text-base">
                  Connect your GitHub repository and discover
                  a smarter way to understand your codebase.
                  Explore commits, analyze architecture, and
                  ask questions with AI-powered assistance.
                </p>

                <div className="mt-7">
                  <ConnectRepoButton
                    user={user}
                    hasConnectedRepository={false}
                    size="lg"
                    variant="default"
                    className={`${buttonClassName} h-12 px-7 text-sm`}
                  />
                </div>

                <p className="mt-4 flex items-center gap-2 text-xs font-medium text-[#657B5D]">
                  <ShieldCheck className="size-4" />
                  Secure, authenticated GitHub access
                </p>
              </div>

              {/* Floating repository illustration */}
              <div
                aria-hidden="true"
                className="relative mx-auto flex h-[280px] w-full max-w-[350px] items-center justify-center sm:h-[320px]"
              >

                {/* Outer orbital rings */}
                <div className="absolute size-[245px] rounded-full border border-dashed border-[#8FA784]/60 sm:size-[290px]" />

                <div className="absolute size-[195px] rounded-full border border-white/70 bg-[#B7CDAC]/35 backdrop-blur-md sm:size-[230px]" />

                <div className="absolute size-[150px] rounded-full border border-white/70 bg-white/30 shadow-[0_0_60px_rgba(255,255,255,0.5)] sm:size-[175px]" />

                {/* Connecting lines */}
                <svg
                  viewBox="0 0 320 320"
                  className="pointer-events-none absolute inset-0 h-full w-full"
                  fill="none"
                >
                  <path
                    d="M65 65 L160 160 L255 65 M65 255 L160 160 L255 255"
                    stroke="#91AA84"
                    strokeWidth="1.5"
                    strokeDasharray="5 7"
                    opacity="0.7"
                  />
                </svg>

                {/* Main repository icon */}
                <div className="relative z-10 flex size-28 items-center justify-center rounded-[30px] border border-white/35 bg-gradient-to-br from-[#71866A] via-[#526B50] to-[#354C36] shadow-[0_20px_45px_rgba(53,76,54,0.28)] motion-safe:animate-[bounce_5s_ease-in-out_infinite] sm:size-32">

                  <div className="absolute inset-2 rounded-[24px] border border-white/15" />

                  <FolderGit2
                    className="size-14 text-[#EAF3E2]"
                    strokeWidth={1.5}
                  />
                </div>

                {/* Floating code icon */}
                <div className="absolute left-[8%] top-[10%] z-20 flex size-14 items-center justify-center rounded-2xl border border-white/90 bg-white/65 text-[#526B50] shadow-lg backdrop-blur-xl motion-safe:animate-[bounce_4s_ease-in-out_infinite]">
                  <Code2 className="size-6" />
                </div>

                {/* Floating branch icon */}
                <div className="absolute right-[8%] top-[10%] z-20 flex size-14 items-center justify-center rounded-2xl border border-white/90 bg-white/65 text-[#526B50] shadow-lg backdrop-blur-xl motion-safe:animate-[bounce_5s_ease-in-out_infinite] [animation-delay:0.5s]">
                  <GitBranch className="size-6" />
                </div>

                {/* Floating security icon */}
                <div className="absolute bottom-[10%] left-[8%] z-20 flex size-14 items-center justify-center rounded-2xl border border-white/90 bg-white/65 text-[#526B50] shadow-lg backdrop-blur-xl motion-safe:animate-[bounce_5s_ease-in-out_infinite] [animation-delay:1s]">
                  <ShieldCheck className="size-6" />
                </div>

                {/* Floating AI icon */}
                <div className="absolute bottom-[10%] right-[8%] z-20 flex size-14 items-center justify-center rounded-2xl border border-white/90 bg-white/65 text-[#526B50] shadow-lg backdrop-blur-xl motion-safe:animate-[bounce_4s_ease-in-out_infinite] [animation-delay:1.5s]">
                  <Sparkles className="size-6" />
                </div>

                {/* Decorative particles */}
                <span className="absolute left-[24%] top-[4%] size-2 animate-pulse rounded-full bg-[#849777]" />

                <span className="absolute bottom-[5%] right-[30%] size-2 animate-pulse rounded-full bg-[#A3B18A]" />

                <span className="absolute right-[3%] top-[48%] size-1.5 rounded-full bg-[#71866A]" />

                <span className="absolute left-[2%] top-[55%] size-1.5 rounded-full bg-[#A3B18A]" />
              </div>
            </div>

            {/* Feature strip */}
            <div className="grid gap-3 border-t border-[#B9CBAF]/70 pt-5 sm:grid-cols-3">

              {[
                {
                  icon: ShieldCheck,
                  title: "Secure connection",
                  description: "Authenticated access",
                },
                {
                  icon: Sparkles,
                  title: "AI-powered insights",
                  description: "Understand your code",
                },
                {
                  icon: GitBranch,
                  title: "Repository intelligence",
                  description: "Explore your codebase",
                },
              ].map((feature) => (
                <div
                  key={feature.title}
                  className="flex items-center gap-3 rounded-2xl border border-white/70 bg-white/35 p-3 backdrop-blur-lg transition-all duration-300 hover:-translate-y-0.5 hover:bg-white/60"
                >
                  <div className="flex size-9 shrink-0 items-center justify-center rounded-xl bg-[#D4E2CB] text-[#526B50]">
                    <feature.icon className="size-4" />
                  </div>

                  <div>
                    <p className="text-xs font-bold text-[#435E40]">
                      {feature.title}
                    </p>

                    <p className="mt-0.5 text-[11px] font-medium text-[#657B5D]">
                      {feature.description}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
