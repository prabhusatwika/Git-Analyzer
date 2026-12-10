
"use client";

import { Menu } from "lucide-react";
import { useState } from "react";
import { Playfair_Display } from "next/font/google";

import type { AuthUser } from "@/auth/types";
import { UserNav } from "@/components/auth/user-nav";
import { DashboardSidebar } from "@/components/dashboard/dashboard-sidebar";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";

const playfair = Playfair_Display({
  subsets: ["latin"],
  weight: ["600", "700"],
  style: ["italic"],
  display: "swap",
});

interface DashboardTopNavProps {
  user: AuthUser;
  title?: string;
  hasConnectedRepository?: boolean;
}

export function DashboardTopNav({
  user,
  hasConnectedRepository = false,
}: DashboardTopNavProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const [lightPosition, setLightPosition] = useState({
    x: 50,
    y: 50,
  });

  return (
    <>
      <header
        onMouseMove={(event) => {
          const rect =
            event.currentTarget.getBoundingClientRect();

          setLightPosition({
            x: ((event.clientX - rect.left) / rect.width) * 100,
            y: ((event.clientY - rect.top) / rect.height) * 100,
          });
        }}
        onMouseLeave={() =>
          setLightPosition({ x: 50, y: 50 })
        }
        className="sticky top-0 z-40 flex h-[76px] shrink-0 items-center gap-4 overflow-hidden border-b border-[#71866A]/40 bg-gradient-to-r from-[#304831] via-[#526B50] to-[#40583E] px-4 shadow-[0_4px_18px_rgba(48,72,49,0.12)] sm:px-6 lg:px-8"
      >
        {/* Animated forest-green background */}

        <div
          aria-hidden="true"
          className="quote-gradient pointer-events-none absolute inset-0"
        />

        {/* Mouse-responsive lighting */}

        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 opacity-60"
          style={{
            background: `radial-gradient(circle at ${lightPosition.x}% ${lightPosition.y}%, rgba(213, 232, 196, 0.22), transparent 45%)`,
          }}
        />

        {/* Ambient lighting */}

        <div
          aria-hidden="true"
          className="pointer-events-none absolute -left-20 -top-32 size-64 rounded-full bg-[#B9CBAE]/15 blur-[70px]"
        />

        <div
          aria-hidden="true"
          className="pointer-events-none absolute -bottom-32 -right-20 size-64 rounded-full bg-[#D8C8A8]/10 blur-[70px]"
        />

        {/* Mobile navigation */}

        <Button
          type="button"
          variant="outline"
          size="icon"
          className="relative shrink-0 border-white/25 bg-white/10 text-[#F5F3EC] backdrop-blur-xl hover:bg-white/20 hover:text-white md:hidden"
          onClick={() => setMobileOpen(true)}
          aria-label="Open navigation menu"
        >
          <Menu className="size-4" />
        </Button>

        {/* Programming-inspired quote */}

        <div className="relative min-w-0 flex-1 text-center">
          <p
            className={`${playfair.className} quote-reveal break-words text-sm font-bold italic leading-relaxed tracking-wide text-[#F5F3EC] sm:text-xl lg:text-[27px]`}
          >
            <span className="text-[#D6C2EC]">connect</span>
            <span className="text-[#F5F3EC]">(yourCode).</span>
            <span className="text-[#EBD3A7]">unlock</span>
            <span className="text-[#F5F3EC]">(intelligence);</span>
          </p>
        </div>

        {/* Mobile user profile */}

        <div className="relative shrink-0 md:hidden">
          <UserNav user={user} />
        </div>
      </header>

      {/* Mobile sidebar */}

      <Sheet
        open={mobileOpen}
        onOpenChange={setMobileOpen}
      >
        <SheetContent
          side="left"
          className="w-64 border-[#DEDCD1] bg-[#F4F2E9] p-0"
        >
          <SheetHeader className="sr-only">
            <SheetTitle>Navigation</SheetTitle>
          </SheetHeader>

          <DashboardSidebar
            user={user}
            hasConnectedRepository={hasConnectedRepository}
            onNavigate={() => setMobileOpen(false)}
            className="border-0"
          />
        </SheetContent>
      </Sheet>

      {/* Quote animations */}

      <style jsx>{`
        .quote-gradient {
          background: linear-gradient(
            110deg,
            #304831,
            #40583e,
            #526b50,
            #40583e,
            #304831
          );

          background-size: 300% 300%;
          animation: gradientFlow 14s ease infinite;
        }

        .quote-reveal {
          animation: quoteReveal 0.9s ease-out both;
          text-shadow: 0 2px 12px rgba(0, 0, 0, 0.12);
        }

        @keyframes gradientFlow {
          0% {
            background-position: 0% 50%;
          }

          50% {
            background-position: 100% 50%;
          }

          100% {
            background-position: 0% 50%;
          }
        }

        @keyframes quoteReveal {
          from {
            opacity: 0;
            transform: translateY(7px);
            filter: blur(3px);
          }

          to {
            opacity: 1;
            transform: translateY(0);
            filter: blur(0);
          }
        }

        @media (prefers-reduced-motion: reduce) {
          .quote-gradient,
          .quote-reveal {
            animation: none;
          }
        }
      `}</style>
    </>
  );
}
