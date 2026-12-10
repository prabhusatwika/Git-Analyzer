
import { RecentReposSection } from "@/components/dashboard/recent-repos-section";
import { RepoStatsCards } from "@/components/dashboard/repo-stats-cards";
import { SignedRepositoryAccessDiagnostic } from "@/components/dashboard/signed-repository-access-diagnostic";
import { requireAuth } from "@/lib/auth/session";
import { getDashboardData } from "@/lib/dashboard/data";
import { Bot, Sparkles } from "lucide-react";

export default async function DashboardPage() {
  const user = await requireAuth();
  const data = await getDashboardData();

  const connectedRepository = data.connectedRepository;

  const hasRepository = Boolean(
    data.hasConnectedRepository && connectedRepository
  );

  return (
    <div className="relative min-h-full overflow-hidden bg-[#F5F3EC]">

      {/* Ambient background */}
      <div className="pointer-events-none absolute -right-32 top-0 size-[420px] rounded-full bg-[#A3B18A]/10 blur-[120px]" />

      <div className="pointer-events-none absolute -left-32 top-[500px] size-[360px] rounded-full bg-[#D8C8A8]/15 blur-[120px]" />

      <div className="relative mx-auto max-w-[1500px] space-y-6 px-4 py-5 sm:px-6 lg:px-9 lg:py-6">

        {/* 01. Compact Welcome Section */}
        <section className="relative overflow-hidden rounded-[26px] border border-white/80 bg-gradient-to-br from-[#FFFFFF]/90 via-[#F9F8F1]/90 to-[#EAF0E5]/80 p-5 shadow-[0_12px_40px_rgba(65,78,55,0.06)] backdrop-blur-xl sm:p-6">

          {/* Ambient glass lighting */}
          <div className="pointer-events-none absolute -right-12 -top-20 size-64 rounded-full bg-[#A3B18A]/15 blur-3xl" />

          <div className="pointer-events-none absolute -bottom-24 left-1/3 size-64 rounded-full bg-[#D8C8A8]/20 blur-3xl" />

          <div className="relative flex flex-col justify-between gap-4 md:flex-row md:items-center">

            <div className="min-w-0 max-w-3xl">

              <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-[#DCE5D5] bg-white/70 px-3 py-1.5 text-[11px] font-semibold tracking-wide text-[#607957] shadow-sm">
                <Sparkles className="size-3.5" />
                YOUR DEVELOPMENT WORKSPACE
              </div>

              <h1 className="text-2xl font-bold tracking-tight text-[#303A32] sm:text-3xl">
                Welcome back, {user.name ?? user.username}
                <span className="ml-2 inline-block">✦</span>
              </h1>

              <p className="mt-2 break-words text-sm font-medium leading-6 text-[#687463]">
                {connectedRepository?.fullName
                  ? `Your repository ${connectedRepository.fullName} is connected. Here's your development overview.`
                  : "Connect a GitHub repository to unlock intelligent code analysis, repository insights, and AI-powered assistance."}
              </p>

            </div>

            {/* RepoMind AI Workspace Badge */}
            <div className="group flex shrink-0 items-center gap-3 self-start rounded-2xl border border-[#DCE5D5] bg-[#EDF3E7]/80 px-4 py-3 shadow-sm backdrop-blur-xl md:self-center">

              {/* Consistent RepoMind AI Robot Logo */}
              <div className="flex size-10 shrink-0 items-center justify-center rounded-full border border-white/30 bg-gradient-to-br from-[#71866A] to-[#40583E] text-white shadow-lg shadow-[#526B50]/25 transition-transform duration-300 group-hover:scale-105">

                <Bot
                  className="size-[23px]"
                  strokeWidth={1.8}
                  aria-hidden="true"
                />

              </div>

              <div>
                <p className="text-xs font-medium text-[#71866A]">
                  Workspace
                </p>

                <p className="text-sm font-bold text-[#43543D]">
                  RepoMind AI
                </p>
              </div>

            </div>
          </div>
        </section>

        {/* 02. Repository Workspace */}
        <section
          id="repositories"
          className="scroll-mt-6 space-y-4"
        >

          {/* Repository workspace heading */}
          <div>
            <p className="text-[11px] font-bold uppercase tracking-[0.2em] text-[#849777]">
              Your codebase
            </p>

            <h2 className="mt-1 text-xl font-bold tracking-tight text-[#303A32] sm:text-2xl">
              Repository workspace
            </h2>

            <p className="mt-1 text-sm font-medium text-[#778371]">
              Manage your connected repository and explore your projects.
            </p>
          </div>

          {/* Complete repository management workspace */}
          <div className="overflow-hidden rounded-[26px] border border-white/90 bg-white/65 p-3 shadow-[0_12px_40px_rgba(65,78,55,0.06)] backdrop-blur-xl sm:p-5">

            {/*
              RecentReposSection contains:
              - Connect / Change Repository
              - Connected repository details
              - Live repository indexing progress
              - Start AI Chat
            */}

            <RecentReposSection
              user={user}
              connectedRepository={connectedRepository}
            />

          </div>
        </section>

        {/* 03. Development Diagnostics */}
        {process.env.NODE_ENV === "development" &&
          hasRepository &&
          connectedRepository && (
            <SignedRepositoryAccessDiagnostic
              key={connectedRepository.id}
              repositoryId={connectedRepository.id}
            />
          )}

        {/* 04. Repository Insights */}
        <RepoStatsCards
          stats={data.stats}
          hasConnectedRepository={data.hasConnectedRepository}
        />

      </div>
    </div>
  );
}
