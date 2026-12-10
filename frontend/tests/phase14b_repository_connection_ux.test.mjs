import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = async (path) => readFile(new URL(path, import.meta.url), "utf8");

test("repository connection uses the backend's queued indexing path", async () => {
  const api = await source("../src/lib/api/repositories.ts");
  const action = await source("../src/lib/repositories/actions.ts");
  assert.match(api, /path: "\/repositories\/public\?background=true"/);
  assert.match(action, /const result = await connectRepository\(/);
});

test("connect action gives immediate repository-specific progress and disables repeat submission", async () => {
  const dialog = await source("../src/components/dashboard/connect-repo-dialog.tsx");
  assert.match(dialog, /Connecting \{connectingRepository\.fullName\}/);
  assert.match(dialog, /role="status"/);
  assert.match(dialog, /aria-busy="true"/);
  assert.match(dialog, /Queueing indexing/);
  assert.match(dialog, /disabled=\{!selectedId \|\| isConnecting \|\| isLoading\}/);
  assert.match(dialog, /connectingRepository\.language/);
  assert.match(dialog, /connectingRepository\.stars/);
});

test("dashboard stage names correspond to actual coordinator persisted stages", async () => {
  const progress = await source("../src/components/dashboard/repo-indexing-progress.tsx");
  const coordinator = await source("../../backend/app/services/indexing/indexing_coordinator.py");
  for (const stage of ["queued", "cloning", "parsing", "chunking", "embedding", "vector_indexing", "architecture_analysis", "completed"]) {
    assert.ok(progress.includes(`key: "${stage}"`), `missing UI stage ${stage}`);
    assert.ok(coordinator.includes(`"${stage}"`), `missing backend stage ${stage}`);
  }
  assert.match(progress, /statusData\.progress_pct/);
  assert.doesNotMatch(progress, /setInterval\(/);
});

test("dashboard restores backend start time and repository state after a refresh", async () => {
  const api = await source("../src/lib/api/repositories.ts");
  const data = await source("../src/lib/dashboard/data.ts");
  const page = await source("../src/app/dashboard/page.tsx");
  const card = await source("../src/components/dashboard/connected-repo-card.tsx");
  const progress = await source("../src/components/dashboard/repo-indexing-progress.tsx");
  assert.match(api, /indexing_started_at: string \| null/);
  assert.match(data, /indexingStartedAt: repo\.indexing_started_at/);
  assert.match(page, /connectedRepository=\{connectedRepository\}/);
  assert.match(card, /indexing_started_at: repository\.indexingStartedAt/);
  assert.match(progress, /useState<RepositoryStatusData \| null>\(initialStatus \?\? null\)/);
  assert.match(progress, /if \(!initialStatus\) return/);
});

test("status polling is sequential, refreshable, and reports a refresh failure", async () => {
  const progress = await source("../src/components/dashboard/repo-indexing-progress.tsx");
  assert.match(progress, /STATUS_POLL_INTERVAL_MS = 5_000/);
  assert.match(progress, /refreshInFlight\.current/);
  assert.match(progress, /setTimeout\(poll, STATUS_POLL_INTERVAL_MS\)/);
  assert.match(progress, /Status could not be refreshed/);
  assert.match(progress, /onClick=\{fetchStatus\}/);
});

test("long-running and failed jobs remain active/error states rather than false completion", async () => {
  const progress = await source("../src/components/dashboard/repo-indexing-progress.tsx");
  const connectButton = await source("../src/components/dashboard/connect-repo-button.tsx");
  const recentRepos = await source("../src/components/dashboard/recent-repos-section.tsx");
  assert.match(progress, /LONG_RUNNING_AFTER_MS = 120_000/);
  assert.match(progress, /Indexing is still active/);
  assert.match(progress, /isFailed && statusData\.error_message/);
  assert.match(connectButton, /indexingFailed/);
  assert.match(connectButton, /"Retry Indexing"/);
  assert.match(recentRepos, /indexingFailed=\{connectedRepository\?\.status === "failed"\}/);
});

test("completion is only hidden for backend-confirmed ready and completed state", async () => {
  const progress = await source("../src/components/dashboard/repo-indexing-progress.tsx");
  assert.match(progress, /statusData\.status === "ready" && statusData\.stage === "completed"/);
  assert.match(progress, /setStatusData\(res\.data\)/);
  assert.match(progress, /res\.data\.status === "ready"[\s\S]*res\.data\.stage === "completed"/);
  assert.match(progress, /completionRefreshRequested\.current = true;[\s\S]*router\.refresh\(\)/);
  assert.match(progress, /Indexing completed successfully!/);
  assert.match(progress, /setTimeout\(\(\) => setShowCompletion\(false\), 8_000\)/);
});

test("connect completion refreshes the dashboard to load authoritative status", async () => {
  const dialog = await source("../src/components/dashboard/connect-repo-dialog.tsx");
  const button = await source("../src/components/dashboard/connect-repo-button.tsx");
  assert.match(dialog, /onConnected\?\.\(\)/);
  assert.match(button, /onConnected=\{\(\) => router\.refresh\(\)\}/);
});
