import type { AuthUser } from "@/auth/types";

import { backendFetch } from "./client";

export interface ChatSource {
  file_path: string;
  language: string;
  line_range?: string | null;
  verification_status?: string | null;
  cited?: boolean | null;
}

export interface ArchitectureEntity {
  entity_type: string;
  name: string;
  file_path?: string | null;
  details?: string | null;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatResponse {
  answer: string;
  context_used: number;
  sources: ChatSource[];
  source_details?: ChatSource[];
  completion_status?: string;
  citation_status?: string;
  citation_summary?: {
    total: number;
    valid: number;
    invalid: number;
  };
  architecture_context_used?: boolean;
  architecture_entities?: ArchitectureEntity[];
}

export async function askRepositoryAI(
  user: AuthUser,
  repositoryName: string,
  question: string,
  repositoryId?: string,
  options?: {
    conversationId?: string;
    history?: ChatTurn[];
  },
) {
  return backendFetch<ChatResponse>({
    method: "POST",
    path: "/chat",
    user,
    body: {
      repository_name: repositoryName,
      repository_id: repositoryId,
      question,
      ...(options?.conversationId !== undefined
        ? { conversation_id: options.conversationId }
        : {}),
      ...(options?.history !== undefined ? { history: options.history } : {}),
    },
  });
}

export async function disconnectRepository(
  user: AuthUser,
) {
  return backendFetch<{
    success: boolean;
    message: string;
  }>({
    method: "DELETE",
    path: "/repositories/current",
    user,
  });
}
