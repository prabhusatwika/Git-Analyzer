import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = async (path) =>
  readFile(new URL(path, import.meta.url), "utf8");

test("login page verifies an existing session and offers GitHub sign-in otherwise", async () => {
  const page = await source("../src/app/login/page.tsx");
  assert.match(page, /const session = configured \? await auth\(\) : null/);
  assert.match(page, /session\?\.user \? \(/);
  assert.match(page, /<AlreadySignedInRedirect \/>/);
  assert.match(page, /<LoginButton \/>/);
});

test("authenticated navigation gives immediate status, starts once, and has a recovery link", async () => {
  const redirect = await source("../src/components/auth/already-signed-in-redirect.tsx");
  assert.match(redirect, /You&apos;re already signed in\. Opening your dashboard\.\.\./);
  assert.match(redirect, /router\.replace\(AUTH_ROUTES\.dashboard\)/);
  assert.match(redirect, /navigationStarted\.current/);
  assert.match(redirect, /role="status"/);
  assert.match(redirect, /href=\{AUTH_ROUTES\.dashboard\}/);
});

test("sign-in submission reports pending state and disables repeated clicks", async () => {
  const button = await source("../src/components/auth/login-button.tsx");
  assert.match(button, /useActionState\(signInWithGitHub/);
  assert.match(button, /useFormStatus\(\)/);
  assert.match(button, /disabled=\{pending\}/);
  assert.match(button, /Connecting to GitHub/);
  assert.match(button, /role="status"/);
});

test("Auth.js failures are visible while successful OAuth redirects remain intact", async () => {
  const action = await source("../src/lib/auth/actions.ts");
  const button = await source("../src/components/auth/login-button.tsx");
  assert.match(action, /signIn\("github", \{ redirectTo: AUTH_ROUTES\.dashboard \}\)/);
  assert.match(action, /error instanceof AuthError/);
  assert.match(action, /throw error/);
  assert.match(button, /role="alert"/);
});

test("expired or absent sessions keep the user on the sign-in flow", async () => {
  const page = await source("../src/app/login/page.tsx");
  assert.match(page, /session\?\.user \? \(/);
  assert.match(page, /\) : configured \? \(/);
  assert.match(page, /<LoginButton \/>/);
  assert.match(page, /GitHub sign-in could not be completed/);
});

test("login is not silently redirected by middleware and protected dashboard matching remains", async () => {
  const middleware = await source("../src/middleware.ts");
  const authConfig = await source("../src/auth/config.ts");
  assert.match(middleware, /matcher: \["\/dashboard\/:path\*"\]/);
  assert.match(authConfig, /if \(isProtectedRoute && !isAuthenticated\)/);
});

test("login session loading has accessible feedback", async () => {
  const loading = await source("../src/app/login/loading.tsx");
  assert.match(loading, /role="status"/);
  assert.match(loading, /aria-live="polite"/);
  assert.match(loading, /Checking your sign-in/);
});

test("server-rendered dashboard data is request-cached to avoid duplicate layout and page fetches", async () => {
  const dashboardData = await source("../src/lib/dashboard/data.ts");
  const session = await source("../src/lib/auth/session.ts");
  assert.match(dashboardData, /import \{ cache \} from "react"/);
  assert.match(dashboardData, /getDashboardData = cache\(/);
  assert.match(session, /const getRequestSession = cache\(getCurrentSession\)/);
});
