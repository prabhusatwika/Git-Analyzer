
"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Bot } from "lucide-react";

import type { AuthUser } from "@/auth/types";
import { UserNav } from "@/components/auth/user-nav";
import { DASHBOARD_NAV_ITEMS } from "@/lib/dashboard/constants";
import { cn } from "@/lib/utils";

interface DashboardSidebarProps {
  user: AuthUser;
  hasConnectedRepository?: boolean;
  onNavigate?: () => void;
  className?: string;
}

function isNavItemActive(
  href: string,
  pathname: string,
) {
  const [path] = href.split("#");

  const normalizedPath =
    path.replace(/\/+$/, "") || "/";

  const normalizedPathname =
    pathname.replace(/\/+$/, "") || "/";

  if (normalizedPath === "/dashboard") {
    return normalizedPathname === "/dashboard";
  }

  return (
    normalizedPathname === normalizedPath ||
    normalizedPathname.startsWith(`${normalizedPath}/`)
  );
}

function getNavItems() {
  return DASHBOARD_NAV_ITEMS.filter(
    (item) =>
      item.label !== "Overview" &&
      item.label !== "Settings",
  );
}

function WorkspaceNavigation({
  hasConnectedRepository = false,
  onNavigate,
  className,
}: {
  hasConnectedRepository?: boolean;
  onNavigate?: () => void;
  className?: string;
}) {
  const pathname = usePathname();
  const navItems = getNavItems();

  return (
    <nav className={cn("space-y-1", className)}>
      {navItems.map((item) => {
        const Icon = item.icon;

        const requiresRepository =
          item.label === "AI Chat" ||
          item.label === "Architecture";

        const isDisabled =
          item.disabled ||
          (requiresRepository && !hasConnectedRepository);

        const isActive =
          !isDisabled &&
          isNavItemActive(item.href, pathname);

        if (isDisabled) {
          return (
            <span
              key={item.label}
              aria-disabled="true"
              className="flex cursor-not-allowed items-center gap-3 rounded-xl px-3 py-3 text-sm text-[#929E8D] opacity-70"
              title={
                requiresRepository
                  ? `Connect a repository to enable ${item.label}`
                  : "Coming soon"
              }
            >
              <Icon className="size-[18px] shrink-0" />
              <span>{item.label}</span>
            </span>
          );
        }

        return (
          <Link
            key={item.label}
            href={item.href}
            onClick={onNavigate}
            aria-current={isActive ? "page" : undefined}
            className={cn(
              "group relative flex items-center gap-3 overflow-hidden rounded-xl border px-3 py-3 text-sm",
              "transition-all duration-300 ease-out",
              isActive
                ? "border-[#526B50]/20 bg-gradient-to-r from-[#607D56] via-[#526F4B] to-[#405B3B] font-semibold text-white shadow-[0_7px_20px_rgba(67,90,61,0.24)]"
                : "border-transparent text-[#657260] hover:translate-x-0.5 hover:border-[#D5E1CE] hover:bg-white/65 hover:text-[#405B3B] hover:shadow-sm",
            )}
          >
            {isActive && (
              <span className="absolute inset-y-2 left-0 w-[3px] rounded-full bg-[#E3EED8]" />
            )}

            <Icon
              className={cn(
                "size-[18px] shrink-0 transition-transform duration-300",
                !isActive && "group-hover:scale-110",
              )}
            />

            <span>{item.label}</span>

            {isActive && (
              <span className="ml-auto size-1.5 rounded-full bg-[#E3EED8] shadow-[0_0_8px_rgba(227,238,216,0.8)]" />
            )}
          </Link>
        );
      })}
    </nav>
  );
}

export function DashboardSidebar({
  user,
  hasConnectedRepository = false,
  onNavigate,
  className,
}: DashboardSidebarProps) {
  return (
    <aside
      className={cn(
        "sticky top-0 flex h-dvh w-64 shrink-0 self-start flex-col overflow-x-hidden overflow-y-auto",
        "border-r border-[#DCE5D5]/80",
        "bg-gradient-to-b from-[#F4F7EF]/95 via-[#EDF2E8]/95 to-[#E5ECDE]/95",
        "text-[#303A32]",
        "shadow-[8px_0_35px_rgba(65,88,58,0.07)]",
        "backdrop-blur-2xl",
        className,
      )}
    >
      {/* Ambient green background */}
      <div className="pointer-events-none absolute -left-20 top-20 size-48 rounded-full bg-[#A3B98F]/25 blur-[75px]" />

      <div className="pointer-events-none absolute -right-20 bottom-32 size-52 rounded-full bg-[#78936B]/15 blur-[85px]" />

      <div className="pointer-events-none absolute left-10 top-[45%] size-36 rounded-full bg-[#D7E3CC]/40 blur-[65px]" />

      {/* RepoMind AI Brand */}
      <div className="relative flex h-20 shrink-0 items-center border-b border-[#DCE5D5]/80 px-6">
        <Link
          href="/dashboard"
          className="group flex items-center gap-3"
          onClick={onNavigate}
        >
          {/* Robot brand logo */}
          <span className="flex size-10 shrink-0 items-center justify-center rounded-full border border-white/30 bg-gradient-to-br from-[#71866A] to-[#40583E] text-white shadow-lg shadow-[#526B50]/25 transition-transform duration-300 group-hover:scale-105">
            <Bot
              className="size-[23px]"
              strokeWidth={1.8}
              aria-hidden="true"
            />
          </span>

          <span className="whitespace-nowrap text-base font-bold tracking-tight text-[#303A32]">
            RepoMind AI
          </span>
        </Link>
      </div>

      {/* Workspace label */}
      <div className="relative shrink-0 px-5 pb-2 pt-7">
        <p className="px-3 text-[10px] font-bold uppercase tracking-[0.2em] text-[#788873]">
          Workspace
        </p>
      </div>

      {/* Desktop navigation */}
      <WorkspaceNavigation
        hasConnectedRepository={hasConnectedRepository}
        onNavigate={onNavigate}
        className="relative shrink-0 px-4 py-2"
      />

      {/* Profile section */}
      <div className="relative mt-5 shrink-0 border-t border-[#D5E0CE]/90 px-4 pb-5 pt-4">
        <p className="mb-3 px-2 text-[10px] font-bold uppercase tracking-[0.18em] text-[#788873]">
          Your Profile
        </p>

        <div className="rounded-2xl border border-[#D8E3D0] bg-gradient-to-br from-white/85 to-[#E6EEDF]/90 p-2 shadow-[0_5px_20px_rgba(65,88,58,0.07)] backdrop-blur-xl transition-all duration-300 hover:border-[#B9CBAE] hover:shadow-[0_8px_24px_rgba(65,88,58,0.11)]">
          <UserNav user={user} />
        </div>
      </div>
    </aside>
  );
}

export function DashboardSidebarNav({
  hasConnectedRepository,
  onNavigate,
}: {
  hasConnectedRepository?: boolean;
  onNavigate?: () => void;
}) {
  return (
    <WorkspaceNavigation
      hasConnectedRepository={hasConnectedRepository}
      onNavigate={onNavigate}
    />
  );
}
