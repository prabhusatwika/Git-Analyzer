
"use client";

import { useActionState } from "react";
import { useFormStatus } from "react-dom";
import { ArrowUpRight, LoaderCircle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { signInWithGitHub } from "@/lib/auth/actions";

function GitHubIcon({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="currentColor"
      className={className}
      aria-hidden="true"
    >
      <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12z" />
    </svg>
  );
}

export function LoginButton() {
  const [state, action] = useActionState(signInWithGitHub, {
    error: null,
  });

  return (
    <form action={action} className="w-full">

      <SubmitButton />

      {/* Authentication error */}
      {state.error && (
        <div
          role="alert"
          className="mt-3 rounded-xl border border-red-200 bg-red-50/90 px-4 py-3 text-xs leading-5 text-red-700"
        >
          {state.error}
        </div>
      )}

    </form>
  );
}

function SubmitButton() {
  const { pending } = useFormStatus();

  return (
    <Button
      type="submit"
      disabled={pending}
      aria-busy={pending}
      className="group relative h-[52px] w-full overflow-hidden rounded-[14px] border border-[#71866A]/60 bg-gradient-to-br from-[#607957] via-[#465D40] to-[#304831] px-4 text-white shadow-[0_6px_18px_rgba(48,72,49,0.22)] transition-all duration-300 ease-out hover:shadow-[0_10px_25px_rgba(48,72,49,0.32)] motion-safe:hover:-translate-y-0.5 motion-safe:active:scale-[0.98] disabled:cursor-wait disabled:opacity-80 disabled:translate-y-0"
    >

      {/* Subtle glossy reflection */}
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 top-0 h-1/2 bg-gradient-to-b from-white/10 to-transparent"
      />

      {/* Thin glass highlight */}
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-5 top-0 h-px bg-gradient-to-r from-transparent via-white/50 to-transparent"
      />

      {/* Smooth shine on hover */}
      {!pending && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 -left-1/2 w-1/3 -skew-x-12 bg-gradient-to-r from-transparent via-white/20 to-transparent transition-transform duration-700 ease-out motion-safe:group-hover:translate-x-[500%]"
        />
      )}

      {/* Button content */}
      <span className="relative z-10 flex w-full items-center justify-center gap-3">

        {pending ? (
          <>
            <LoaderCircle
              className="size-5 shrink-0 motion-safe:animate-spin"
              aria-hidden="true"
            />

            <span
              className="text-sm font-semibold tracking-tight"
              role="status"
              aria-live="polite"
            >
              Connecting to GitHub…
            </span>
          </>
        ) : (
          <>
            <GitHubIcon className="size-[21px] shrink-0" />

            <span className="text-sm font-semibold tracking-tight">
              Continue with GitHub
            </span>

            <ArrowUpRight
              aria-hidden="true"
              className="size-4 shrink-0 text-white/80 transition-transform duration-300 motion-safe:group-hover:-translate-y-0.5 motion-safe:group-hover:translate-x-0.5"
            />
          </>
        )}

      </span>

    </Button>
  );
}
