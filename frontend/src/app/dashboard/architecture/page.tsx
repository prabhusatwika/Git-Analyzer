
import Link from "next/link";
import {
  GitBranch,
  Network,
  ArrowRight,
  Sparkles,
} from "lucide-react";

import { requireAuth } from "@/lib/auth/session";
import { getDashboardData } from "@/lib/dashboard/data";
import { ArchitectureWorkspace } from "@/components/dashboard/architecture/architecture-workspace";

export const metadata = {
  title: "Architecture Intelligence — RepoMind AI",
  description:
    "Explore repository architecture, dependency graphs, code symbols, API endpoints, database schemas, and security insights.",
};

export default async function ArchitecturePage() {
  const user = await requireAuth();
  const data = await getDashboardData();

  return (
    <main className="relative isolate min-h-full w-full overflow-hidden bg-[#F5F3EC]">

      {/* Ambient botanical lighting */}

      <div
        aria-hidden="true"
        className="pointer-events-none absolute -right-32 -top-24 size-[480px] rounded-full bg-[#A3B98F]/25 blur-[120px]"
      />

      <div
        aria-hidden="true"
        className="pointer-events-none absolute -left-40 top-[350px] size-[420px] rounded-full bg-[#D8C8A8]/20 blur-[120px]"
      />

      <div
        aria-hidden="true"
        className="pointer-events-none absolute -right-32 bottom-0 size-[400px] rounded-full bg-[#B9CBAE]/20 blur-[110px]"
      />

      {/* Architecture workspace container */}

      <div className="relative mx-auto w-full min-w-0 px-4 py-5 sm:px-6 lg:px-7 lg:py-6">

        {!data.hasConnectedRepository ||
        !data.connectedRepository ? (

          /* No repository connected */

          <section className="relative isolate flex min-h-[480px] flex-col items-center justify-center overflow-hidden rounded-[30px] border border-[#C7D6BE]/80 bg-gradient-to-br from-white/80 via-[#EAF0E4]/70 to-[#D3E2C8]/80 px-6 py-12 text-center shadow-[0_15px_45px_rgba(65,88,58,0.09)] backdrop-blur-2xl">

            {/* Glass lighting */}

            <div
              aria-hidden="true"
              className="pointer-events-none absolute -right-20 -top-24 size-80 rounded-full bg-white/80 blur-[85px]"
            />

            <div
              aria-hidden="true"
              className="pointer-events-none absolute -bottom-32 -left-16 size-80 rounded-full bg-[#91AD80]/25 blur-[85px]"
            />

            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-white to-transparent"
            />

            <div className="relative flex flex-col items-center">

              {/* Architecture icon */}

              <div className="relative mb-6 flex size-24 items-center justify-center rounded-[28px] border border-white/50 bg-gradient-to-br from-[#829B76] via-[#607D56] to-[#304831] text-[#F5F8EF] shadow-[0_12px_30px_rgba(48,72,49,0.25)]">

                <div className="absolute inset-2 rounded-[22px] border border-white/20" />

                <Network
                  className="size-11"
                  strokeWidth={1.5}
                />

                <div className="absolute -right-2 -top-2 flex size-8 items-center justify-center rounded-xl border border-white/80 bg-[#F5F3EC] text-[#526B50] shadow-md">
                  <Sparkles className="size-4" />
                </div>

              </div>

              <p className="mb-2 text-[11px] font-bold uppercase tracking-[0.2em] text-[#71866A]">
                Architecture intelligence
              </p>

              <h2 className="text-2xl font-bold tracking-tight text-[#304831] sm:text-3xl">
                Discover the structure of your code.
              </h2>

              <p className="mt-3 max-w-lg text-sm font-medium leading-7 text-[#657B5D] sm:text-base">
                Connect a GitHub repository to explore its
                dependencies, code symbols, API endpoints,
                database schemas, and security insights.
              </p>

              <Link
                href="/dashboard#repositories"
                className="group mt-7 inline-flex items-center justify-center gap-3 rounded-2xl border border-white/25 bg-gradient-to-r from-[#526B50] to-[#304831] px-6 py-3.5 text-sm font-semibold text-white shadow-[0_8px_24px_rgba(48,72,49,0.22)] transition-all duration-300 motion-safe:hover:-translate-y-1 hover:from-[#607D56] hover:to-[#40583E] hover:shadow-[0_12px_30px_rgba(48,72,49,0.28)] active:scale-95"
              >
                <GitBranch className="size-4" />

                <span>Connect a repository</span>

                <ArrowRight className="size-4 transition-transform duration-300 group-hover:translate-x-1" />
              </Link>

              <p className="mt-5 text-xs font-medium text-[#657B5D]">
                Your codebase. A clearer perspective.
              </p>

            </div>
          </section>

        ) : (

          /* Connected repository workspace */

          <ArchitectureWorkspace
            key={data.connectedRepository.id}
            repo={data.connectedRepository}
            user={user}
          />

        )}

      </div>
    </main>
  );
}
