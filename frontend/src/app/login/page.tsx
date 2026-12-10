
import Link from "next/link";

import {
  ArrowLeft,
  Bot,
  GitBranch,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

import { LoginButton } from "@/components/auth/login-button";
import { AlreadySignedInRedirect } from "@/components/auth/already-signed-in-redirect";
import { auth } from "@/auth";
import { siteConfig } from "@/lib/constants";
import { isAuthConfigured } from "@/lib/env.server";

export default async function LoginPage({
  searchParams,
}: {
  searchParams: Promise<{ error?: string }>;
}) {
  const configured = isAuthConfigured();
  const session = configured ? await auth() : null;
  const { error } = await searchParams;

  return (
    <main className="relative flex min-h-screen items-center justify-center overflow-hidden bg-[#F5F3EC] px-5 py-10">

      {/* Soft ambient background */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 overflow-hidden"
      >

        <div className="absolute left-1/2 top-1/2 size-[600px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#A3B18A]/30 blur-[120px]" />

        <div className="absolute -left-32 -top-32 size-[450px] rounded-full bg-[#DCE8D4]/60 blur-[100px]" />

        <div className="absolute -bottom-32 -right-32 size-[450px] rounded-full bg-[#D8C8A8]/25 blur-[110px]" />

      </div>

      {/* Login workspace */}
      <div className="relative w-full max-w-[440px]">

        {/* Top navigation */}
        <div className="mb-5 flex items-center justify-between gap-3">

          <Link
            href="/"
            className="group flex items-center gap-2 text-xs font-medium text-[#52634D] transition-colors hover:text-[#304831]"
          >

            <ArrowLeft className="size-4 transition-transform duration-300 group-hover:-translate-x-1" />

            Back to home

          </Link>

          <Link
            href="/"
            className="group flex items-center gap-2 text-sm font-semibold tracking-tight text-[#40583E]"
          >

            {/* Consistent RepoMind AI Robot Logo */}
            <span className="flex size-8 shrink-0 items-center justify-center rounded-full border border-white/30 bg-gradient-to-br from-[#71866A] to-[#40583E] text-white shadow-lg shadow-[#526B50]/25 transition-transform duration-300 group-hover:scale-105">

              <Bot
                className="size-[19px]"
                strokeWidth={1.8}
                aria-hidden="true"
              />

            </span>

            {siteConfig.name}
            <span className="-ml-2 text-[#849777]">.</span>

          </Link>

        </div>

        {/* Premium glass login card */}
        <div className="relative overflow-hidden rounded-[30px] border border-white/90 bg-gradient-to-br from-[#FFFEFA]/95 via-[#F4F7EF]/90 to-[#DCE8D4]/85 p-7 shadow-[0_25px_70px_-20px_rgba(65,88,58,0.25)] backdrop-blur-2xl sm:p-9">

          {/* Glass reflections */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 overflow-hidden"
          >

            <div className="absolute -right-20 -top-20 size-64 rounded-full bg-white/70 blur-3xl" />

            <div className="absolute -bottom-24 -left-20 size-64 rounded-full bg-[#A3B18A]/20 blur-3xl" />

            <div className="absolute inset-x-10 top-0 h-px bg-gradient-to-r from-transparent via-white to-transparent" />

          </div>

          <div className="relative">

            {/* Small welcome badge */}
            <div className="mb-4 flex justify-center">

              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#C5D2BB] bg-[#E5EDDE]/80 px-3 py-1.5 text-[9px] font-semibold tracking-[0.12em] text-[#52634D]">

                <Sparkles className="size-3" />

                YOUR INTELLIGENT CODE WORKSPACE

              </span>

            </div>

            {/* Welcome heading */}
            <div className="space-y-3 text-center">

              <h1 className="text-[30px] font-semibold leading-tight tracking-[-0.045em] text-[#303A32] sm:text-[34px]">

                Hello, developer.

                <span className="mt-1 block font-serif text-[27px] font-medium italic tracking-tight text-[#718566] sm:text-[30px]">

                  Let&apos;s explore your code.

                </span>

              </h1>

              <p className="mx-auto max-w-[320px] text-[13px] leading-6 text-[#657260]">

                Welcome to{" "}

                <span className="font-semibold text-[#40583E]">
                  {siteConfig.name}.
                </span>

                {" "}A smarter way to understand your repositories,
                one insight at a time.

              </p>

            </div>

            {/* Compact feature highlights */}
            <div className="my-6 grid grid-cols-1 gap-2.5 min-[380px]:grid-cols-2">

              <div className="flex items-center gap-2 rounded-xl border border-[#C5D2BB]/80 bg-white/50 p-2.5 shadow-sm backdrop-blur-xl">

                <span className="flex size-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-[#52634D] to-[#304831] text-white">

                  <GitBranch className="size-3.5" />

                </span>

                <span className="text-[11px] font-medium leading-4 text-[#52634D]">
                  Repository insights
                </span>

              </div>

              <div className="flex items-center gap-2 rounded-xl border border-[#C5D2BB]/80 bg-white/50 p-2.5 shadow-sm backdrop-blur-xl">

                <span className="flex size-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-[#52634D] to-[#304831] text-white">

                  <Sparkles className="size-3.5" />

                </span>

                <span className="text-[11px] font-medium leading-4 text-[#52634D]">
                  AI-powered analysis
                </span>

              </div>

            </div>

            {/* Original authentication logic — unchanged */}
            {session?.user ? (

              <AlreadySignedInRedirect />

            ) : configured ? (

              <>

                {error && (
                  <div
                    role="alert"
                    className="mb-4 rounded-xl border border-red-200 bg-red-50/90 p-3 text-xs leading-5 text-red-700"
                  >
                    GitHub sign-in could not be completed.
                    Please try again.
                  </div>
                )}

                <LoginButton />

              </>

            ) : (

              <div className="rounded-xl border border-dashed border-[#A3B18A] bg-white/50 p-4 text-left text-sm">

                <p className="font-semibold text-[#303A32]">
                  Authentication not configured
                </p>

                <p className="mt-2 text-xs leading-6 text-[#657260]">

                  Copy{" "}

                  <code className="rounded bg-[#DCE8D4] px-1 py-0.5">
                    .env.example
                  </code>

                  {" "}to{" "}

                  <code className="rounded bg-[#DCE8D4] px-1 py-0.5">
                    .env.local
                  </code>

                  {" "}and configure your GitHub OAuth credentials.

                </p>

              </div>

            )}

            {/* Security note */}
            <div className="mt-6 flex items-start justify-center gap-2 border-t border-[#C5D2BB]/80 pt-5">

              <ShieldCheck className="mt-0.5 size-4 shrink-0 text-[#52634D]" />

              <p className="max-w-[290px] text-center text-[11px] leading-5 text-[#657260]">

                Secure GitHub authentication. By signing in,
                you agree to grant access to your GitHub profile
                and repositories.

              </p>

            </div>

          </div>

        </div>

        {/* Bottom caption */}
        <div className="mt-6 flex items-center justify-center gap-2">

          <span className="size-1.5 rounded-full bg-[#849777]" />

          <p className="text-center text-[10px] font-medium tracking-[0.08em] text-[#71866A]">
            BUILT FOR TEAMS WHO CARE ABOUT CODE QUALITY
          </p>

        </div>

      </div>

    </main>
  );
}
