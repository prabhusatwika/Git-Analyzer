
"use client";

import Link from "next/link";
import { Bot, Menu, X } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { navLinks, siteConfig } from "@/lib/constants";
import { cn } from "@/lib/utils";
import { RobotMascot } from "./robot-mascot";

export function Header() {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-50 border-b border-[#DEDCD1]/80 bg-[#F5F3EC]/90 backdrop-blur-xl">

      <div className="relative mx-auto flex h-[76px] max-w-7xl items-center justify-between px-6 lg:grid lg:grid-cols-[1fr_auto_1fr] lg:gap-8 lg:px-10">

        {/* Left — Robot and Logo */}
        <div className="flex shrink-0 items-center justify-start gap-2">

          <RobotMascot />

          <Link
            href="/"
            className="group flex shrink-0 items-center gap-3"
          >

            {/* RepoMind AI Robot Logo */}
            <span className="flex size-10 shrink-0 items-center justify-center rounded-full border border-white/30 bg-gradient-to-br from-[#71866A] to-[#40583E] text-white shadow-lg shadow-[#526B50]/25 transition-transform duration-300 group-hover:scale-105">

              <Bot
                className="size-[23px]"
                strokeWidth={1.8}
                aria-hidden="true"
              />

            </span>

            <span className="whitespace-nowrap text-lg font-bold tracking-tight text-[#303A32]">
              {siteConfig.name}
              <span className="text-[#849777]">.</span>
            </span>

          </Link>

        </div>

        {/* Centre — Properly aligned navigation */}
        <nav className="hidden items-center justify-center gap-8 lg:flex xl:gap-10">

          {navLinks.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className="whitespace-nowrap text-[13px] font-medium text-[#777B72] transition-colors duration-200 hover:text-[#52634D]"
            >
              {link.label}
            </Link>
          ))}

        </nav>

        {/* Right — Sign In only */}
        <div className="hidden items-center justify-end lg:flex">

          <Button
            variant="ghost"
            size="sm"
            className="px-5 font-medium text-[#52634D] hover:bg-[#E7E3D8]"
            render={<Link href="/login" prefetch={false} />}
          >
            Sign In
          </Button>

        </div>

        {/* Mobile Menu */}
        <button
          type="button"
          className="inline-flex size-10 items-center justify-center rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] text-[#52634D] transition-colors hover:bg-[#E7E3D8] lg:hidden"
          onClick={() => setMobileOpen((open) => !open)}
          aria-label={mobileOpen ? "Close menu" : "Open menu"}
          aria-expanded={mobileOpen}
        >

          {mobileOpen ? (
            <X className="size-5" />
          ) : (
            <Menu className="size-5" />
          )}

        </button>

      </div>

      {/* Mobile Navigation */}
      <div
        className={cn(
          "border-t border-[#DEDCD1] bg-[#F5F3EC] lg:hidden",
          mobileOpen ? "block" : "hidden",
        )}
      >

        <nav className="mx-auto flex max-w-7xl flex-col gap-1 px-6 py-5">

          {navLinks.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className="rounded-lg px-4 py-3 text-sm font-medium text-[#777B72] transition-colors hover:bg-[#E7E3D8] hover:text-[#52634D]"
              onClick={() => setMobileOpen(false)}
            >
              {link.label}
            </Link>
          ))}

          <div className="mt-3 flex flex-col gap-2 border-t border-[#DEDCD1] pt-4">

            <Button
              variant="outline"
              className="border-[#DEDCD1] bg-[#FFFEFA] text-[#52634D]"
              render={<Link href="/login" prefetch={false} />}
            >
              Sign In
            </Button>

          </div>

        </nav>

      </div>

    </header>
  );
}
