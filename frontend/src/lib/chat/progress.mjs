/**
 * @typedef {"pending" | "active" | "completed" | "skipped" | "failed"} StageStatus
 *
 * @typedef {Object} ChatProgressStage
 * @property {string} id
 * @property {string} label
 * @property {string} description
 * @property {StageStatus} status
 *
 * @typedef {Object} ChatProgressState
 * @property {ChatProgressStage[]} stages
 * @property {string | null} activeStageId
 * @property {"running" | "complete" | "incomplete" | "failed" | "cancelled"} outcome
 */

export const CHAT_PROGRESS_STAGE_DEFINITIONS = [
  {
    id: "understanding_question",
    label: "Understanding your question",
    description: "Identifying your question type and what you need to know.",
  },
  {
    id: "searching_codebase",
    label: "Searching your codebase",
    description: "Finding relevant files, functions and code snippets.",
  },
  {
    id: "connecting_relationships",
    label: "Connecting code relationships",
    description: "Tracing dependencies and execution paths across files.",
  },
  {
    id: "analyzing_evidence",
    label: "Analyzing code evidence",
    description: "Checking whether retrieved code supports your question.",
  },
  {
    id: "preparing_answer",
    label: "Preparing your answer",
    description: "Generating an explanation using the selected code evidence.",
  },
  {
    id: "verifying_references",
    label: "Verifying source references",
    description: "Checking the source references included with your answer.",
  },
];

const VALID_STAGE_STATUSES = new Set(["pending", "active", "completed", "skipped", "failed"]);

/**
 * Create initial progress state with all stages pending (never pre-completed).
 * @returns {ChatProgressState}
 */
export function createInitialProgressState() {
  return {
    stages: CHAT_PROGRESS_STAGE_DEFINITIONS.map((def) => ({
      ...def,
      status: /** @type {StageStatus} */ ("pending"),
    })),
    activeStageId: null,
    outcome: /** @type {"running" | "complete" | "incomplete" | "failed" | "cancelled"} */ ("running"),
  };
}

/**
 * Apply a real backend stage event without fabricating future stage completions.
 *
 * @param {ChatProgressState} state
 * @param {{ type?: string; stage?: string; status?: string; label?: string; description?: string }} event
 * @returns {ChatProgressState}
 */
export function applyProgressEvent(state, event) {
  if (!event || event.type !== "stage" || typeof event.stage !== "string") {
    return state;
  }
  const nextStatus = typeof event.status === "string" && VALID_STAGE_STATUSES.has(event.status)
    ? /** @type {StageStatus} */ (event.status)
    : null;
  if (!nextStatus) {
    return state;
  }

  let matched = false;
  const stages = state.stages.map((stage) => {
    if (stage.id !== event.stage) {
      return stage;
    }
    matched = true;
    return {
      ...stage,
      label: typeof event.label === "string" && event.label ? event.label : stage.label,
      description:
        typeof event.description === "string" && event.description
          ? event.description
          : stage.description,
      status: nextStatus,
    };
  });

  if (!matched) {
    return state;
  }

  const activeStage = stages.find((s) => s.status === "active") ?? null;
  return {
    ...state,
    stages,
    activeStageId: activeStage ? activeStage.id : null,
  };
}

/**
 * Mark the currently active stage (if any) as failed or cancelled without altering completed stages.
 *
 * @param {ChatProgressState} state
 * @param {"failed" | "cancelled"} outcome
 * @returns {ChatProgressState}
 */
export function finalizeProgressFailure(state, outcome = "failed") {
  const stages = state.stages.map((stage) =>
    stage.status === "active"
      ? { ...stage, status: /** @type {StageStatus} */ ("failed") }
      : stage,
  );
  return {
    ...state,
    stages,
    activeStageId: null,
    outcome,
  };
}

/**
 * Parse incremental SSE `data: ...` frames from a text buffer.
 *
 * @param {string} buffer
 * @returns {{ events: any[]; rest: string }}
 */
export function parseSseEvents(buffer) {
  const frames = buffer.split("\n\n");
  const rest = frames.pop() ?? "";
  const events = [];

  for (const frame of frames) {
    const dataLines = frame
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart());
    if (dataLines.length === 0) continue;
    const raw = dataLines.join("\n").trim();
    if (!raw) continue;
    try {
      events.push(JSON.parse(raw));
    } catch {
      // Ignore malformed SSE frame
    }
  }

  return { events, rest };
}
