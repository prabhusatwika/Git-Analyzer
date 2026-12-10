
"use client";

import { useState } from "react";
import {
  ArrowUpRight,
  Check,
  AlertCircle,
  Loader2,
  ShieldCheck,
  LockKeyhole,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  isConnectedRepositoryId,
  isVerifiedRepositoryStatus,
} from "@/lib/repositories/identity-diagnostic.mjs";
import { getRepositoryStatusAction } from "@/lib/repositories/actions";

const PASS_MESSAGE =
  "PASS — Strict authentication and repository ownership verified";

const BLOCKED_MESSAGE =
  "BLOCKED — Unable to complete verification";

interface SignedRepositoryAccessDiagnosticProps {
  repositoryId: string;
}

export function SignedRepositoryAccessDiagnostic({
  repositoryId,
}: SignedRepositoryAccessDiagnosticProps) {
  const [isRunning, setIsRunning] = useState(false);
  const [outcome, setOutcome] = useState<string | null>(null);

  if (
    process.env.NODE_ENV !== "development" ||
    !isConnectedRepositoryId(repositoryId)
  ) {
    return null;
  }

  const verifyRepositoryAccess = async () => {
    setIsRunning(true);
    setOutcome(null);

    try {
      const result = await getRepositoryStatusAction(repositoryId);

      if (!result.success) {
        setOutcome(BLOCKED_MESSAGE);
      } else {
        setOutcome(
          isVerifiedRepositoryStatus(result.data, repositoryId)
            ? PASS_MESSAGE
            : BLOCKED_MESSAGE
        );
      }
    } catch {
      setOutcome(BLOCKED_MESSAGE);
    } finally {
      setIsRunning(false);
    }
  };

  const isVerified = outcome === PASS_MESSAGE;

  return (
    <section className="relative isolate overflow-hidden rounded-[24px] border border-[#CBD9C2] bg-gradient-to-br from-[#E2EBDD] via-[#EDF3E7] to-[#D9E5D1] p-5 shadow-[0_8px_30px_rgba(65,78,55,0.07)] sm:p-6">

      {/* Ambient lighting */}
      <div className="pointer-events-none absolute -right-12 -top-24 size-64 rounded-full bg-white/60 blur-[70px]" />

      <div className="pointer-events-none absolute -bottom-24 left-1/3 size-64 rounded-full bg-[#A3B18A]/25 blur-[80px]" />

      <div className="relative">

        {/* Header */}
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-center gap-3">

            <div className="flex size-12 shrink-0 items-center justify-center rounded-2xl border border-white/25 bg-gradient-to-br from-[#71866A] to-[#435E40] text-white shadow-lg shadow-[#52634D]/20">
              <ShieldCheck className="size-6" />
            </div>

            <div>
              <p className="text-[10px] font-bold uppercase tracking-[0.17em] text-[#71866A]">
                Security workspace
              </p>

              <h2 className="mt-1 text-base font-bold tracking-tight text-[#354C36] sm:text-lg">
                Development diagnostics
              </h2>

              <p className="mt-1 text-xs font-medium text-[#657B5D]">
                Repository access verification
              </p>
            </div>
          </div>

          <span className="inline-flex items-center gap-2 rounded-full border border-[#C3D3BA] bg-white/45 px-3 py-1.5 text-[11px] font-semibold text-[#526B50] backdrop-blur-lg">
            <span className="size-1.5 rounded-full bg-[#718F62]" />
            Dev mode
          </span>
        </div>

        {/* Verification panel */}
        <div className="mt-5 rounded-[20px] border border-white/90 bg-white/45 p-4 shadow-sm backdrop-blur-xl sm:p-5">

          <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-center">

            <div className="flex items-start gap-3">
              <div className="flex size-10 shrink-0 items-center justify-center rounded-xl border border-[#D2DFC9] bg-[#E3ECDD] text-[#526B50]">
                <LockKeyhole className="size-5" />
              </div>

              <div>
                <h3 className="text-sm font-bold text-[#354C36]">
                  Signed repository access
                </h3>

                <p className="mt-1.5 max-w-xl text-sm leading-6 text-[#60745A]">
                  Verify that your connected repository has secure,
                  authenticated access and valid ownership.
                </p>
              </div>
            </div>

            <Button
              type="button"
              onClick={verifyRepositoryAccess}
              disabled={isRunning}
              className="group h-11 shrink-0 self-start rounded-xl border border-white/15 bg-gradient-to-r from-[#526B50] to-[#3E583B] px-5 text-xs font-bold text-white shadow-[0_5px_15px_rgba(65,78,55,0.18)] transition-all duration-300 hover:-translate-y-0.5 hover:from-[#607B58] hover:to-[#4B6547] hover:shadow-lg disabled:translate-y-0 lg:self-center"
            >
              {isRunning ? (
                <Loader2 className="mr-2 size-4 animate-spin" />
              ) : (
                <ShieldCheck className="mr-2 size-4" />
              )}

              {isRunning
                ? "Verifying access..."
                : "Verify repository access"}

              {!isRunning && (
                <ArrowUpRight className="ml-2 size-3.5 transition-transform duration-300 group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />
              )}
            </Button>
          </div>

          {/* Verification result */}
          {outcome && (
            <div
              role="status"
              aria-live="polite"
              className={`mt-5 flex items-start gap-3 rounded-2xl border p-4 ${
                isVerified
                  ? "border-[#C3D9B8] bg-[#E5F0DF] text-[#435E3D]"
                  : "border-[#E7C9C1] bg-[#F9EBE7] text-[#9D5549]"
              }`}
            >
              <div
                className={`flex size-9 shrink-0 items-center justify-center rounded-xl ${
                  isVerified
                    ? "bg-[#CFE2C4] text-[#435E3D]"
                    : "bg-[#F0D6D0] text-[#9D5549]"
                }`}
              >
                {isVerified ? (
                  <Check className="size-5" strokeWidth={2.8} />
                ) : (
                  <AlertCircle className="size-5" />
                )}
              </div>

              <div>
                <p className="text-sm font-bold">
                  {isVerified
                    ? "Verification successful"
                    : "Verification blocked"}
                </p>

                <p className="mt-1 text-xs font-medium leading-5">
                  {outcome}
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
