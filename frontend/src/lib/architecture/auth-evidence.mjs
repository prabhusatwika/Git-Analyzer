/**
 * Normalizes route authentication evidence into a safe array of display strings.
 *
 * Backend `ProtectedEndpointSchema.evidence` returns a `string` (default `""`),
 * while callers or fixtures may pass `string[]`, `null`, or `undefined`.
 * Non-string values (such as arbitrary objects) are ignored rather than coerced
 * via `String(...)` to avoid rendering `[object Object]`.
 *
 * @param {string | string[] | null | undefined} evidence
 * @returns {string[]}
 */
export function normalizeAuthEvidence(evidence) {
  if (evidence == null) {
    return [];
  }

  if (typeof evidence === "string") {
    const trimmed = evidence.trim();
    return trimmed.length > 0 ? [trimmed] : [];
  }

  if (Array.isArray(evidence)) {
    return evidence
      .filter((item) => typeof item === "string")
      .map((item) => item.trim())
      .filter((item) => item.length > 0);
  }

  return [];
}
