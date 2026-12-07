import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { normalizeAuthEvidence } from "../src/lib/architecture/auth-evidence.mjs";

test("Scenario 1: Normal evidence array with multiple references normalizes cleanly", () => {
  const input = ["app/main.py:12 (@app.get('/users'))", "app/auth.py:45 (Depends(get_current_user))"];
  assert.deepStrictEqual(normalizeAuthEvidence(input), [
    "app/main.py:12 (@app.get('/users'))",
    "app/auth.py:45 (Depends(get_current_user))",
  ]);
});

test("Scenario 2: Empty evidence (empty array or empty string) returns empty array", () => {
  assert.deepStrictEqual(normalizeAuthEvidence([]), []);
  assert.deepStrictEqual(normalizeAuthEvidence(""), []);
  assert.deepStrictEqual(normalizeAuthEvidence("   "), []);
});

test("Scenario 3: Missing evidence (undefined) returns empty array", () => {
  const routeWithoutEvidence = {
    endpoint_id: "ep-1",
    http_method: "GET",
    route_path: "/api/users/me",
  };
  assert.deepStrictEqual(normalizeAuthEvidence(routeWithoutEvidence.evidence), []);
  assert.deepStrictEqual(normalizeAuthEvidence(undefined), []);
});

test("Scenario 4: Null evidence returns empty array", () => {
  assert.deepStrictEqual(normalizeAuthEvidence(null), []);
});

test("Scenario 5: Actual backend string evidence response normalizes to single-item array", () => {
  // Matches backend ProtectedEndpointSchema(evidence: str = "") from /analysis/architecture/{id}/auth/routes
  const backendRoutePayload = {
    endpoint_id: "GET:/api/users/me",
    http_method: "GET",
    route_path: "/api/users/me",
    handler_name: "read_current_user",
    handler_declaration_id: null,
    file_path: "app/main.py",
    start_line: 18,
    end_line: 20,
    framework: "fastapi",
    protection_status: "protected",
    requirements: [],
    mechanisms: ["oauth2_bearer"],
    roles_required: [],
    permissions_required: [],
    guard_chain: ["get_current_user"],
    confidence: 0.95,
    evidence: "FastAPI handler read_current_user with 1 guards",
  };

  assert.deepStrictEqual(normalizeAuthEvidence(backendRoutePayload.evidence), [
    "FastAPI handler read_current_user with 1 guards",
  ]);
});

test("Malformed non-string evidence values are safely ignored without object stringification", () => {
  assert.deepStrictEqual(normalizeAuthEvidence({ unexpected: true }), []);
  assert.deepStrictEqual(normalizeAuthEvidence(42), []);
  assert.deepStrictEqual(normalizeAuthEvidence(["valid", { bad: 1 }, null, "  ", "also-valid"]), [
    "valid",
    "also-valid",
  ]);
});

test("AuthExplorerTab normalizes selectedRoute.evidence instead of calling .map directly", async () => {
  const tabSource = await readFile(
    new URL("../src/components/dashboard/architecture/tabs/auth-explorer-tab.tsx", import.meta.url),
    "utf-8",
  );
  assert.match(tabSource, /normalizeAuthEvidence\(selectedRoute\.evidence\)/);
  assert.doesNotMatch(tabSource, /selectedRoute\.evidence\.map\(/);
});
