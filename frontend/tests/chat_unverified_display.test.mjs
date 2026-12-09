import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";

async function loadFormatter() {
  const source = await readFile(
    new URL("../src/components/dashboard/ai-chat-section.tsx", import.meta.url),
    "utf8",
  );
  const start = source.indexOf("const _CITE_TARGET =");
  const end = source.indexOf("export function AiChatSection(");
  assert.ok(start !== -1 && end !== -1 && end > start, "Formatter block not found");

  const block = source
    .slice(start, end)
    .replace(
      "function formatAssistantDisplayContent(content: string): string",
      "function formatAssistantDisplayContent(content)",
    );

  const context = {};
  vm.runInNewContext(`${block}\nthis.formatAssistantDisplayContent = formatAssistantDisplayContent;`, context);
  return context.formatAssistantDisplayContent;
}

test("formatAssistantDisplayContent preserves Unverified labels across paragraphs, lists, headings, and mixed claims", async () => {
  const formatAssistantDisplayContent = await loadFormatter();

  assert.strictEqual(
    formatAssistantDisplayContent("Unverified: Redis caching is enabled."),
    "Unverified: Redis caching is enabled.",
  );

  assert.strictEqual(
    formatAssistantDisplayContent("- Unverified: Redis caching is enabled."),
    "- Unverified: Redis caching is enabled.",
  );

  assert.strictEqual(
    formatAssistantDisplayContent("## Unverified\n- Unverified: Redis caching is enabled."),
    "## Unverified\n- Unverified: Redis caching is enabled.",
  );

  assert.strictEqual(
    formatAssistantDisplayContent("Verified claim; Unverified: unsupported claim."),
    "Verified claim; Unverified: unsupported claim.",
  );
});

test("formatAssistantDisplayContent preserves fenced code blocks and strips inline citations", async () => {
  const formatAssistantDisplayContent = await loadFormatter();

  const input = [
    "The limit is 4096 [backend/settings.py:L1-L3].",
    "```python",
    "token_limit = 4096  # [backend/settings.py:L1-L3]",
    "```",
  ].join("\n");

  const output = formatAssistantDisplayContent(input);
  assert.strictEqual(
    output,
    [
      "The limit is 4096.",
      "```python",
      "token_limit = 4096  # [backend/settings.py:L1-L3]",
      "```",
    ].join("\n"),
  );
});
