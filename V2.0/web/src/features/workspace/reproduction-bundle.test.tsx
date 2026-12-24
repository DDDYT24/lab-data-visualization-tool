// @vitest-environment jsdom
import { act } from "react";
import { NextIntlClientProvider } from "next-intl";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { researchReuseApi } from "@/lib/api/research-reuse-api";
import messages from "@/messages/en.json";
import { ReproductionBundle } from "./reproduction-bundle";

const output = { id: "b1", kind: "reproduction" as const, boardId: "f1", sha256: "0".repeat(64), createdAt: "2026-12-20T00:00:00Z" };
let root: Root;
const onSaved = vi.fn();

async function click(name: string) {
  const button = [...document.querySelectorAll("button")].find((item) => item.textContent === name);
  await act(async () => button!.click());
}

beforeEach(async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  onSaved.mockReset();
  root = createRoot(document.body.appendChild(document.createElement("div")));
  await act(async () => root.render(<NextIntlClientProvider locale="en" messages={messages} timeZone="UTC">
    <ReproductionBundle projectId="p" board="f1" disabled={false} onSaved={onSaved} /></NextIntlClientProvider>));
});
afterEach(async () => {
  await act(async () => root.unmount());
  document.body.replaceChildren(); vi.unstubAllGlobals(); vi.restoreAllMocks();
});

it("says that the data are included before anything is written", async () => {
  const save = vi.spyOn(researchReuseApi, "saveBundle").mockResolvedValue({ ...output, notReproducible: ["Old panel"] });
  await click("Save reproduction bundle");
  const dialog = document.querySelector('[role="dialog"]')!;
  expect(document.getElementById(dialog.getAttribute("aria-describedby")!)!.textContent).toContain("every row and column");
  expect(save).not.toHaveBeenCalled();
  await click("Save with data");
  expect(onSaved).toHaveBeenCalledExactlyOnceWith(output);
  expect(document.querySelector('[role="status"]')!.textContent).toBe("Reproduction bundle saved.");
  expect(document.body.textContent).toContain("not computed again: Old panel");
});

it("writes nothing when cancelled, and keeps the notice open over a refusal", async () => {
  const save = vi.spyOn(researchReuseApi, "saveBundle").mockRejectedValue(new Error("Too large"));
  await click("Save reproduction bundle");
  await click("Cancel");
  expect(save).not.toHaveBeenCalled();
  await click("Save reproduction bundle");
  await click("Save with data");
  expect(document.querySelector('[role="dialog"] [role="alert"]')!.textContent).toBe("Too large");
  expect(onSaved).not.toHaveBeenCalled();
});
