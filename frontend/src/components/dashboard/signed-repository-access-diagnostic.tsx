"use client";

import { useState } from "react";

import { Button } from "@/components/ui/button";
import {
  isConnectedRepositoryId,
  isVerifiedRepositoryStatus,
} from "@/lib/repositories/identity-diagnostic.mjs";
import { getRepositoryStatusAction } from "@/lib/repositories/actions";

const PASS_MESSAGE = "PASS — Strict authentication and repository ownership verified";
const BLOCKED_MESSAGE = "BLOCKED — Unable to complete verification";

interface SignedRepositoryAccessDiagnosticProps {
  repositoryId: string;
}

export function SignedRepositoryAccessDiagnostic({
  repositoryId,
}: SignedRepositoryAccessDiagnosticProps) {
  const [isRunning, setIsRunning] = useState(false);
  const [outcome, setOutcome] = useState<string | null>(null);

  if (process.env.NODE_ENV !== "development" || !isConnectedRepositoryId(repositoryId)) {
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
          isVerifiedRepositoryStatus(result.data, repositoryId) ? PASS_MESSAGE : BLOCKED_MESSAGE,
        );
      }
    } catch {
      setOutcome(BLOCKED_MESSAGE);
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <section className="rounded-xl border border-dashed p-4">
      <p className="mb-2 text-sm font-medium">Development diagnostic</p>
      <Button type="button" variant="outline" onClick={verifyRepositoryAccess} disabled={isRunning}>
        {isRunning ? "Verifying…" : "Verify Signed Repository Access"}
      </Button>
      {outcome && (
        <p className="mt-2 text-sm" role="status" aria-live="polite">
          {outcome}
        </p>
      )}
    </section>
  );
}
