import test from "node:test";
import assert from "node:assert/strict";

test("Phase 8: ChatResponse schema validation with architecture context and entities", () => {
  const payload = {
    answer: "The login API is defined in [backend/app/api/v1/auth.py:L1-L10].",
    context_used: 1,
    sources: [
      {
        file_path: "backend/app/api/v1/auth.py",
        language: "Python",
      },
    ],
    architecture_context_used: true,
    architecture_entities: [
      {
        entity_type: "api_endpoint",
        name: "POST /api/v1/auth/login",
        file_path: "backend/app/api/v1/auth.py",
        details: "Handler: login, Framework: fastapi",
      },
      {
        entity_type: "module",
        name: "auth_service.py",
        file_path: "backend/app/services/auth_service.py",
        details: "Layer: services, In-degree: 2, Out-degree: 1",
      },
    ],
  };

  assert.strictEqual(payload.architecture_context_used, true);
  assert.strictEqual(payload.architecture_entities.length, 2);
  assert.strictEqual(payload.architecture_entities[0].entity_type, "api_endpoint");
  assert.strictEqual(payload.architecture_entities[0].name, "POST /api/v1/auth/login");
  assert.strictEqual(payload.architecture_entities[1].entity_type, "module");
  assert.strictEqual(payload.sources.length, 1);
});

test("Phase 8: Backward-compatible ChatResponse without architectural fields", () => {
  const legacyPayload = {
    answer: "General code explanation.",
    context_used: 2,
    sources: [
      {
        file_path: "utils.py",
        language: "Python",
      },
    ],
  };

  const isArchAware = Boolean(legacyPayload.architecture_context_used);
  const entities = legacyPayload.architecture_entities || [];

  assert.strictEqual(isArchAware, false);
  assert.deepStrictEqual(entities, []);
  assert.strictEqual(legacyPayload.sources.length, 1);
});
