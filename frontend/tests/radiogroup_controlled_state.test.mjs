import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

test("RepoPickerList passes a defined string value to RadioGroup even when selectedId is null", async () => {
  const source = await readFile(
    new URL("../src/components/dashboard/repo-picker-item.tsx", import.meta.url),
    "utf-8",
  );

  assert.match(source, /<RadioGroup\s+value=\{selectedId \?\? ""\}/);
  assert.doesNotMatch(source, /value=\{selectedId \?\? undefined\}/);
});

test("Controlled RadioGroup value mapping never switches between undefined and string", () => {
  const toRadioValue = (selectedId) => selectedId ?? "";

  // Initial render (no repository selected)
  assert.strictEqual(toRadioValue(null), "");
  assert.notStrictEqual(toRadioValue(null), undefined);

  // User selects a repository
  assert.strictEqual(toRadioValue("123456"), "123456");

  // User switches selection
  assert.strictEqual(toRadioValue("789012"), "789012");

  // Selection reset (e.g. pagination or dialog close)
  assert.strictEqual(toRadioValue(null), "");
});
