"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { LoaderCircle } from "lucide-react";
import { useEffect, useRef } from "react";

import { AUTH_ROUTES } from "@/lib/auth/constants";

export function AlreadySignedInRedirect() {
  const router = useRouter();
  const navigationStarted = useRef(false);

  useEffect(() => {
    if (navigationStarted.current) return;
    navigationStarted.current = true;
    router.replace(AUTH_ROUTES.dashboard);
  }, [router]);

  return (
    <div className="space-y-4 text-center" aria-live="polite">
      <p className="font-medium text-[#303A32]">
        You&apos;re already signed in. Opening your dashboard...
      </p>
      <LoaderCircle
        className="mx-auto size-6 animate-spin text-[#52634D]"
        role="status"
        aria-label="Opening dashboard"
      />
      <p className="text-sm text-[#777B72]">
        If the dashboard does not open, {" "}
        <Link className="underline" href={AUTH_ROUTES.dashboard}>
          go to it now
        </Link>
        .
      </p>
    </div>
  );
}
