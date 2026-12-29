// @vitest-environment jsdom
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";

import type { ProcessingJob } from "@/domain/api-contract";
import messages from "@/messages/en.json";

import { FileDifferences } from "./file-differences";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root;
const job = (id: string, more: Partial<ProcessingJob> = {}) => ({
  id, projectId: "p9", stage: "ready", progress: 100, message: "", errorCode: "project-file-differs",
  errorParams: { changed: 1, changedNames: "Growth", missing: 7, missingNames: "A, B, C, D, E" }, ...more,
}) as ProcessingJob;

async function shown(told: ProcessingJob) {
  document.body.innerHTML = "<div></div>";
  root = createRoot(document.body.firstElementChild!);
  await act(async () => root.render(<NextIntlClientProvider locale="en" messages={messages} timeZone="UTC"><FileDifferences job={told} /></NextIntlClientProvider>));
  return document.body.textContent;
}

beforeEach(() => localStorage.clear());
afterEach(async () => act(async () => root.unmount()));

it("names the charts that are not as in the file on every visit until it is closed", async () => {
  expect(await shown(job("a"))).toContain("1 chart has other numbers here than in the file: Growth.");
  await act(async () => root.unmount());
  expect(await shown(job("a"))).toContain("left out: A, B, C, D, E, ….");
  await act(async () => document.querySelector<HTMLElement>("button")!.click());
  expect(document.body.textContent).toBe("");
  await act(async () => root.unmount());
  expect(await shown(job("a"))).toBe("");
  await act(async () => root.unmount());
  expect(await shown(job("b"))).toContain("Growth");
});

it("says nothing of other jobs", async () => {
  expect(await shown(job("a", { errorCode: null, errorParams: {} }))).toBe("");
});
