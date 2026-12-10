
import { AiChatSection } from "@/components/dashboard/ai-chat-section";
import { requireAuth } from "@/lib/auth/session";
import { getDashboardData } from "@/lib/dashboard/data";

export default async function AiChatPage() {
  const user = await requireAuth();
  const data = await getDashboardData();

  return (
    <div className="flex w-full min-w-0 min-h-0 flex-1 flex-col p-0 m-0">
      <AiChatSection
        key={data.connectedRepository?.fullName ?? "no-repo"}
        enabled={data.hasConnectedRepository}
        user={user}
        repositoryName={data.connectedRepository?.fullName ?? ""}
        repositoryId={data.connectedRepository?.id}
      />
    </div>
  );
}
