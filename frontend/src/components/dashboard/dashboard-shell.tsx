
"use client";

import type { AuthUser } from "@/auth/types";
import { DashboardSidebar } from "@/components/dashboard/dashboard-sidebar";
import { DashboardTopNav } from "@/components/dashboard/dashboard-top-nav";

interface DashboardShellProps {
  user: AuthUser;
  children: React.ReactNode;
  title?: string;
  hasConnectedRepository?: boolean;
}

export function DashboardShell({
  user,
  children,
  title,
  hasConnectedRepository = false,
}: DashboardShellProps) {
  return (
    <div className="flex h-dvh w-full overflow-hidden bg-[#F4F2E9]">

      {/* Stationary Sidebar */}
      <DashboardSidebar
        user={user}
        hasConnectedRepository={hasConnectedRepository}
        className="hidden h-dvh shrink-0 md:flex"
      />

      {/* Right Workspace */}
      <div className="flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden">

        {/* Constant Top Navigation */}
        <div className="relative z-30 shrink-0">
          <DashboardTopNav
            user={user}
            title={title}
            hasConnectedRepository={hasConnectedRepository}
          />
        </div>

        {/* Independently Scrollable Content */}
        <main className="min-h-0 min-w-0 flex-1 overflow-y-auto overflow-x-hidden">
          {children}
        </main>

      </div>
    </div>
  );
}
