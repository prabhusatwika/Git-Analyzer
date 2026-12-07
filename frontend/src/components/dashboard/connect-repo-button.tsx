"use client";

import { Plus } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { ConnectRepoDialog } from "@/components/dashboard/connect-repo-dialog";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { AuthUser } from "@/auth/types";
import { disconnectRepositoryAction } from "@/lib/chat/actions";

interface ConnectRepoButtonProps {
  user: AuthUser;
  hasConnectedRepository: boolean;

  className?: string;
  size?: "default" | "sm" | "lg";
  variant?: "default" | "outline";
  disabledReason?: string;
  indexingFailed?: boolean;
}

export function ConnectRepoButton({
  hasConnectedRepository,
  indexingFailed = false,
  className,
  size = "default",
  variant = "default",
}: ConnectRepoButtonProps) {
  const [open, setOpen] = useState(false);
  const router = useRouter();

  return (
    <>
      <Button
  type="button"
  size={size}
  variant={variant}
  className={cn("gap-2", className)}
  title={
    hasConnectedRepository && !indexingFailed
      ? "Change the currently connected repository."
      : indexingFailed
        ? "Choose a repository to retry indexing."
      : undefined
  }
  onClick={async () => {
  if (!hasConnectedRepository || indexingFailed) {
    setOpen(true);
    return;
  }

  const confirmed = window.confirm(
    "Changing the repository will remove the current repository, its embeddings, and its local clone. Continue?"
  );

  if (!confirmed) {
    return;
  }

  try {
    await disconnectRepositoryAction();
    router.refresh();
    setOpen(true);
  } catch {
    alert("Failed to disconnect the current repository.");
  }
}}
>
  <Plus className="size-4" />
  {hasConnectedRepository
    ? indexingFailed ? "Retry Indexing" : "Change Repository"
    : "Connect Repository"}
</Button>

      <ConnectRepoDialog
  open={open}
  onOpenChange={setOpen}
  onConnected={() => router.refresh()}
/>
    </>
  );
}
