import Link from "next/link";
import { GitBranch, Network, ArrowRight } from "lucide-react";

import { requireAuth } from "@/lib/auth/session";
import { getDashboardData } from "@/lib/dashboard/data";
import { ArchitectureWorkspace } from "@/components/dashboard/architecture/architecture-workspace";

export const metadata = {
  title: "Architecture Intelligence — Git-Analyzer",
  description: "Deterministic repository architecture analysis, dependency graphs, API discovery, and blast radius calculation.",
};

export default async function ArchitecturePage() {
  const user = await requireAuth();
  const data = await getDashboardData();

  if (!data.hasConnectedRepository || !data.connectedRepository) {
    return (
      <div className="mx-auto max-w-7xl p-4 sm:p-6 lg:p-8">
        <div className="flex min-h-[460px] flex-col items-center justify-center rounded-2xl border-2 border-dashed border-[#DEDCD1] bg-[#FFFEFA] p-10 text-center">
          <div className="mb-4 flex size-16 items-center justify-center rounded-2xl bg-[#E5EBCF] text-[#52634D] shadow-sm">
            <Network className="size-8" />
          </div>
          <h2 className="text-xl font-bold tracking-tight text-[#303A32]">
            No Active Repository Selected
          </h2>
          <p className="mt-2 max-w-md text-sm text-[#777B72]">
            Connect or select a GitHub repository from your dashboard to unlock deterministic architecture analysis, dependency visualization, API catalogs, and blast radius impact insights.
          </p>
          <Link
            href="/dashboard#repositories"
            className="mt-6 flex items-center gap-2 rounded-xl bg-[#52634D] px-6 py-3 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#43523e] active:scale-95"
          >
            <GitBranch className="size-4" />
            <span>Connect a Repository</span>
            <ArrowRight className="size-4" />
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl p-4 sm:p-6 lg:p-8">
      <ArchitectureWorkspace
        key={data.connectedRepository.id}
        repo={data.connectedRepository}
        user={user}
      />
    </div>
  );
}
