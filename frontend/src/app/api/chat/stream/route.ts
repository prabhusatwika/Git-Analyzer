import { NextResponse } from "next/server";

import { buildBackendAuthHeaders } from "@/lib/api/client";
import { getCurrentUser } from "@/lib/auth/session";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const user = await getCurrentUser();
  if (!user) {
    return NextResponse.json(
      { detail: "Your session has expired. Please sign in again." },
      { status: 401 },
    );
  }

  let body: {
    repository_name?: string;
    repository_id?: string;
    question?: string;
    conversation_id?: string | null;
    history?: { role: "user" | "assistant"; content: string }[] | null;
  };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON payload." }, { status: 400 });
  }

  const { baseUrl, headers } = buildBackendAuthHeaders(user);

  let backendResponse: Response;
  try {
    backendResponse = await fetch(`${baseUrl}/api/v1/chat/stream`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        repository_name: body.repository_name,
        repository_id: body.repository_id,
        question: body.question,
        conversation_id: body.conversation_id,
        history: body.history,
      }),
      cache: "no-store",
      signal: request.signal,
    });
  } catch {
    return NextResponse.json(
      { detail: "Failed to connect to analysis backend." },
      { status: 502 },
    );
  }

  if (!backendResponse.ok || !backendResponse.body) {
    let detail = "Failed to contact AI.";
    try {
      const errJson = await backendResponse.json();
      if (typeof errJson?.detail === "string") {
        detail = errJson.detail;
      }
    } catch {
      // keep default detail
    }
    return NextResponse.json({ detail }, { status: backendResponse.status || 502 });
  }

  return new Response(backendResponse.body, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
    },
  });
}
