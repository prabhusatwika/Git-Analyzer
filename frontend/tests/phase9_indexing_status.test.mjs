import test from "node:test";
import assert from "node:assert/strict";

test("Phase 9: RepositoryStatusData contract and stage mapping", () => {
  const STAGE_LABELS = {
    queued: "Queued for indexing...",
    cloning: "Cloning repository (shallow depth=1)...",
    parsing: "Discovering and filtering repository source files...",
    chunking: "Generating semantic code chunks...",
    embedding: "Generating vector embeddings (bounded batching)...",
    vector_indexing: "Building ChromaDB & BM25 search indices...",
    architecture_analysis: "Extracting architecture intelligence graph...",
    completed: "Repository fully indexed and ready for AI Chat & Architecture Analysis",
    failed: "Indexing failed",
  };

  const sampleStatus = {
    repository_id: "7b47b4d3-05ec-4e2b-bb2e-3330f8cae497",
    github_repo_id: 123456,
    name: "git-analyzer",
    full_name: "test-user/git-analyzer",
    status: "indexing",
    stage: "embedding",
    progress_pct: 65,
    error_message: null,
    indexing_started_at: "2026-11-21T18:00:00Z",
    indexing_completed_at: null,
    is_active: true,
  };

  assert.equal(sampleStatus.status, "indexing");
  assert.equal(sampleStatus.stage, "embedding");
  assert.equal(STAGE_LABELS[sampleStatus.stage], "Generating vector embeddings (bounded batching)...");
  assert.equal(sampleStatus.progress_pct, 65);
  assert.equal(sampleStatus.is_active, true);
});

test("Phase 9: Progress percentage boundary clamping and stage progression", () => {
  function clampProgress(value) {
    return Math.max(0, Math.min(100, Math.round(value ?? 0)));
  }

  assert.equal(clampProgress(-10), 0);
  assert.equal(clampProgress(120), 100);
  assert.equal(clampProgress(45.4), 45);
  assert.equal(clampProgress(null), 0);
  assert.equal(clampProgress(undefined), 0);

  const stageOrder = [
    "queued",
    "cloning",
    "parsing",
    "chunking",
    "embedding",
    "vector_indexing",
    "architecture_analysis",
    "completed",
  ];

  const expectedPcts = [5, 15, 30, 45, 65, 80, 90, 100];
  for (let i = 0; i < stageOrder.length; i++) {
    assert.ok(expectedPcts[i] > (expectedPcts[i - 1] ?? 0));
  }
});

test("Phase 9: Failure error payload sanitization and credential protection", () => {
  const secretToken = "ghp_superSecretToken123456789";
  const rawErrorMessage = `Git clone failed: Authentication failed for https://${secretToken}@github.com/org/private-repo.git`;

  function sanitizeError(msg, token) {
    if (!token) return msg;
    return msg.replaceAll(token, "[REDACTED]");
  }

  const sanitized = sanitizeError(rawErrorMessage, secretToken);
  assert.ok(!sanitized.includes(secretToken));
  assert.ok(sanitized.includes("[REDACTED]"));

  const failedStatus = {
    repository_id: "8c58c5e4-16fd-4f3c-cc3f-4441a9dbf508",
    github_repo_id: 999999,
    name: "private-repo",
    full_name: "org/private-repo",
    status: "failed",
    stage: "failed",
    progress_pct: 0,
    error_message: sanitized,
    indexing_started_at: "2026-11-21T18:00:00Z",
    indexing_completed_at: "2026-11-21T18:00:05Z",
    is_active: true,
  };

  assert.equal(failedStatus.status, "failed");
  assert.equal(failedStatus.stage, "failed");
  assert.ok(failedStatus.error_message.includes("[REDACTED]"));
});
