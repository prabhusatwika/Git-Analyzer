import crypto from "crypto";

import type { AuthUser } from "@/auth/types";
import { BackendApiError } from "@/lib/api/types";

function getBackendConfig() {
  const baseUrl = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
  const apiSecret = process.env.BACKEND_API_SECRET ?? "";
  const assertionSecret = process.env.USER_IDENTITY_ASSERTION_SECRET ?? "";
  return { baseUrl, apiSecret, assertionSecret };
}

interface BackendRequestOptions {
  method: "GET" | "POST" | "DELETE";
  path: string;
  user: AuthUser;
  body?: unknown;
  githubAccessToken?: string;
}

export function buildBackendAuthHeaders(
  user: AuthUser,
  githubAccessToken?: string,
): { baseUrl: string; headers: Record<string, string> } {
  const { baseUrl, apiSecret, assertionSecret } = getBackendConfig();

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "X-GitHub-User-Id": user.id,
    "X-GitHub-Username": user.username,
  };

  if (user.email) {
    headers["X-GitHub-Email"] = user.email;
  }

  if (githubAccessToken) {
    headers["X-GitHub-Access-Token"] = githubAccessToken;
  }

  if (apiSecret) {
    headers.Authorization = `Bearer ${apiSecret}`;
  }

  if (assertionSecret) {
    // Create a cryptographically signed identity assertion for the authenticated user
    const now = Math.floor(Date.now() / 1000);
    const headerB64 = Buffer.from(JSON.stringify({ alg: "HS256", typ: "JWT" })).toString(
      "base64url",
    );
    const payloadB64 = Buffer.from(
      JSON.stringify({
        sub: user.id,
        username: user.username,
        email: user.email,
        iat: now,
        exp: now + 300,
      }),
    ).toString("base64url");
    const signature = crypto
      .createHmac("sha256", assertionSecret)
      .update(`${headerB64}.${payloadB64}`)
      .digest("base64url");
    headers["X-User-Identity-Assertion"] = `${headerB64}.${payloadB64}.${signature}`;
  }

  return { baseUrl, headers };
}

export async function backendFetch<T>({
  method,
  path,
  user,
  body,
  githubAccessToken,
}: BackendRequestOptions): Promise<T> {
  const { baseUrl, headers } = buildBackendAuthHeaders(user, githubAccessToken);

  const url = `${baseUrl}/api/v1${path}`;

  let response: Response;

  try {
    response = await fetch(url, {
      method,
      headers,
      body: body ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
  } catch (err) {
    const isRepositoryStatusRequest =
      method === "GET" && /^\/repositories\/[0-9a-f-]{36}\/status$/i.test(path);
    const requestLabel = isRepositoryStatusRequest
      ? "repository status request"
      : `${method} ${path}`;
    console.error(`[API Error] Request failed for ${requestLabel}`);
    throw err;
  }

  if (response.status === 204) {
    return undefined as T;
  }

  if (!response.ok) {
    let message = `Backend API error (${response.status})`;

    try {
      const errorBody = (await response.json()) as { detail?: string };

      if (errorBody.detail) {
        message = errorBody.detail;
      }
    } catch {
      // Body was not JSON
    }

    throw new BackendApiError(message, response.status);
  }

  if (response.status === 204 || response.headers.get("content-length") === "0") {
    return undefined as T;
  }

  return response.json() as Promise<T>;
}
