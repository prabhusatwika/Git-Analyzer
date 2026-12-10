import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  applyProgressEvent,
  CHAT_PROGRESS_STAGE_DEFINITIONS,
  createInitialProgressState,
  finalizeProgressFailure,
  parseSseEvents,
} from "../src/lib/chat/progress.mjs";

test("Initial progress state starts with all 6 stages pending and no fake completion", () => {
  const state = createInitialProgressState();
  assert.strictEqual(state.stages.length, 6);
  assert.strictEqual(state.activeStageId, null);
  assert.strictEqual(state.outcome, "running");
  assert.ok(state.stages.every((s) => s.status === "pending"));
  assert.deepStrictEqual(
    state.stages.map((s) => s.id),
    CHAT_PROGRESS_STAGE_DEFINITIONS.map((d) => d.id),
  );
});

test("Progress events update active, completed, and skipped stages without advancing future stages", () => {
  let state = createInitialProgressState();
  state = applyProgressEvent(state, {
    type: "stage",
    stage: "understanding_question",
    status: "active",
  });
  assert.strictEqual(state.activeStageId, "understanding_question");
  assert.strictEqual(state.stages[0].status, "active");
  assert.strictEqual(state.stages[1].status, "pending");

  state = applyProgressEvent(state, {
    type: "stage",
    stage: "understanding_question",
    status: "completed",
  });
  state = applyProgressEvent(state, {
    type: "stage",
    stage: "searching_codebase",
    status: "active",
  });
  state = applyProgressEvent(state, {
    type: "stage",
    stage: "connecting_relationships",
    status: "skipped",
  });

  assert.strictEqual(state.stages[0].status, "completed");
  assert.strictEqual(state.stages[1].status, "active");
  assert.strictEqual(state.stages[2].status, "skipped");
  assert.strictEqual(state.stages[3].status, "pending");
  assert.strictEqual(state.stages[4].status, "pending");
  assert.strictEqual(state.stages[5].status, "pending");
});

test("finalizeProgressFailure marks only active stage failed and preserves completed stages", () => {
  let state = createInitialProgressState();
  state = applyProgressEvent(state, {
    type: "stage",
    stage: "understanding_question",
    status: "completed",
  });
  state = applyProgressEvent(state, {
    type: "stage",
    stage: "preparing_answer",
    status: "active",
  });

  const failed = finalizeProgressFailure(state, "failed");
  assert.strictEqual(failed.outcome, "failed");
  assert.strictEqual(failed.activeStageId, null);
  assert.strictEqual(failed.stages[0].status, "completed");
  assert.strictEqual(failed.stages[4].status, "failed");
  assert.strictEqual(failed.stages[5].status, "pending");

  const cancelled = finalizeProgressFailure(state, "cancelled");
  assert.strictEqual(cancelled.outcome, "cancelled");
  assert.strictEqual(cancelled.stages[4].status, "failed");
});

test("parseSseEvents parses split chunks cleanly and preserves incomplete trailing buffer", () => {
  const chunk1 = 'data: {"type":"stage","stage":"understanding_question","status":"active"}\n\ndata: {"type":"res';
  const res1 = parseSseEvents(chunk1);
  assert.strictEqual(res1.events.length, 1);
  assert.strictEqual(res1.events[0].stage, "understanding_question");

  const chunk2 = `${res1.rest}ult","data":{"answer":"ok","context_used":1,"sources":[]}}\n\n`;
  const res2 = parseSseEvents(chunk2);
  assert.strictEqual(res2.events.length, 1);
  assert.strictEqual(res2.events[0].type, "result");
  assert.strictEqual(res2.events[0].data.answer, "ok");
  assert.strictEqual(res2.rest, "");
});

test("AiChatSection uses real /api/chat/stream with multi-stage SSE progress and no timer fake progress", async () => {
  const src = await readFile(
    new URL("../src/components/dashboard/ai-chat-section.tsx", import.meta.url),
    "utf-8",
  );
  assert.match(src, /progress\.stages\.map/);
  assert.match(src, /applyProgressEvent/);
  assert.match(src, /parseSseEvents/);
  assert.match(src, /fetch\("\/api\/chat\/stream"/);
  assert.match(src, /AbortController/);
  assert.match(src, /message\.completion_status === "incomplete"[\s\S]*Partial response/);
  assert.match(src, /Retry/);
  assert.doesNotMatch(src, /setInterval\(/);
});
