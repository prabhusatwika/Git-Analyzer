import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  isConnectedRepositoryId,
  isVerifiedRepositoryStatus,
} from "../src/lib/repositories/identity-diagnostic.mjs";

const repositoryId = "123e4567-e89b-12d3-a456-426614174000";

test("identity diagnostic accepts a connected repository UUID, not GitHub identifiers", () => {
  assert.equal(isConnectedRepositoryId(repositoryId), true);
  assert.equal(isConnectedRepositoryId("1238892667"), false);
  assert.equal(isConnectedRepositoryId("prabhusatwika/stock-price-prediction"), false);
});

test("identity diagnostic passes only for the selected active completed repository", () => {
  const response = {
    repository_id: repositoryId,
    is_active: true,
    status: "ready",
    stage: "completed",
  };

  assert.equal(isVerifiedRepositoryStatus(response, repositoryId), true);
  assert.equal(
    isVerifiedRepositoryStatus({ ...response, repository_id: "other-id" }, repositoryId),
    false,
  );
  assert.equal(isVerifiedRepositoryStatus({ ...response, is_active: false }, repositoryId), false);
  assert.equal(
    isVerifiedRepositoryStatus({ ...response, status: "indexing" }, repositoryId),
    false,
  );
  assert.equal(isVerifiedRepositoryStatus({ ...response, stage: null }, repositoryId), false);
  assert.equal(isVerifiedRepositoryStatus(null, repositoryId), false);
});

test("diagnostic control is development-only, click-triggered, and does not render action errors", async () => {
  const component = await readFile(
    new URL("../src/components/dashboard/signed-repository-access-diagnostic.tsx", import.meta.url),
    "utf8",
  );
  const dashboard = await readFile(
    new URL("../src/app/dashboard/page.tsx", import.meta.url),
    "utf8",
  );
  const apiClient = await readFile(new URL("../src/lib/api/client.ts", import.meta.url), "utf8");

  assert.match(component, /process\.env\.NODE_ENV !== "development"/);
  assert.match(component, /onClick=\{verifyRepositoryAccess\}/);
  assert.match(component, /getRepositoryStatusAction\(repositoryId\)/);
  assert.doesNotMatch(component, /useEffect\(/);
  assert.doesNotMatch(component, /console\.(log|error)/);
  assert.doesNotMatch(component, /result\.error/);
  assert.match(apiClient, /isRepositoryStatusRequest/);
  assert.match(apiClient, /"repository status request"/);
  assert.match(dashboard, /process\.env\.NODE_ENV === "development"/);
  assert.match(dashboard, /const connectedRepository = data\.connectedRepository/);
  assert.match(dashboard, /repositoryId=\{connectedRepository\.id\}/);
  assert.match(dashboard, /requireAuth\(\)/);
});
