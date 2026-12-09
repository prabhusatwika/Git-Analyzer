"use server";

import { requireAuth } from "@/lib/auth/session";
import {
  askRepositoryAI,
  disconnectRepository,
  type ChatResponse,
  type ChatTurn,
} from "@/lib/api/chat";
import { BackendApiError } from "@/lib/api/types";

export type ChatActionResult =
  | { success: true; data: ChatResponse }
  | { success: false; error: string; statusCode?: number };

export async function askRepositoryAIAction(params: {
  repositoryName: string;
  question: string;
  repositoryId?: string;
  conversationId?: string;
  history?: ChatTurn[];
}): Promise<ChatActionResult> {
  try {
    const user = await requireAuth();
    const data = await askRepositoryAI(
      user,
      params.repositoryName,
      params.question,
      params.repositoryId,
      {
        conversationId: params.conversationId,
        history: params.history,
      },
    );
    return { success: true, data };
  } catch (error) {
    if (error instanceof BackendApiError) {
      return { success: false, error: error.message, statusCode: error.statusCode };
    }
    return {
      success: false,
      error: error instanceof Error ? error.message : "Failed to contact AI.",
    };
  }
}

export async function disconnectRepositoryAction(): Promise<{
  success: boolean;
  message: string;
}> {
  try {
    const user = await requireAuth();
    return await disconnectRepository(user);
  } catch (error) {
    return {
      success: false,
      message: error instanceof Error ? error.message : "Failed to disconnect repository.",
    };
  }
}
