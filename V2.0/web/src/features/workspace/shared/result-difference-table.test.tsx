// @vitest-environment jsdom
import { act } from "react";
import { NextIntlClientProvider } from "next-intl";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import type { ResultDifference } from "@/lib/api/research-reuse-api";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { ResultDifferenceTable } from "./result-difference-table";

const at = (value: number, lower: number | null = null, upper: number | null = null) => ({ value, lower, upper });
const header = { method: "repeated_anova", methodVersion: "1", unit: "experimental_unit" };
const difference: ResultDifference = {
  before: header, after: { ...header, method: "mixed_model" }, methodChanged: true, versionChanged: false, unitChanged: false, total: 5,
  rows: [
    { kind: "n", name: "n", group: "Control", other: null, level: null, before: at(8), after: at(7), change: -1 },
    { kind: "statistic", name: "repeated", group: null, other: null, level: null, before: at(12.5), after: at(11), change: null },
    { kind: "p", name: "comparison", group: "Control", other: "Diet", level: 30, before: at(0.04), after: at(0.00001), change: null },
    { kind: "summary", name: "mean_sem", group: "Extra", other: null, level: null, before: null, after: at(5, 4, 6), change: null },
    { kind: "fit", name: "EC50", group: "Control", other: null, level: null, before: at(1), after: at(1.25, 1, null), change: 0.25 },
  ],
};

async function rows(value: ResultDifference, locale: "en" | "zh" = "en") {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  await act(async () => root.render(<NextIntlClientProvider locale={locale} messages={locale === "zh" ? zh : en} timeZone="UTC">
    <ResultDifferenceTable compared name="Panel A" difference={value} /></NextIntlClientProvider>));
  const result = { alerts: [...container.querySelectorAll('[role="alert"]')].map((node) => node.textContent),
    cells: [...container.querySelectorAll("tbody tr")].map((row) => [...row.children].map((cell) => cell.textContent)), text: container.textContent };
  await act(async () => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
  return result;
}

it("shows the API's numbers and leaves out a change it did not give", async () => {
  const { alerts, cells, text } = await rows(difference);
  expect(alerts).toHaveLength(1);
  expect(alerts[0]).toContain("The test changed from");
  expect(cells[0]).toEqual(["n · Control", "8", "7", "−1"]);
  expect(cells[1]).toEqual(["F · Repeated factor", "12.5", "11", "—"]);
  expect(cells[2]).toEqual(["Adjusted P · Control − Diet · 30", "0.0400", "< 0.0001", "—"]);
  expect(cells[3]!.slice(1)).toEqual(["—", "5 (4 to 6)", "—"]);
  expect(cells[4]).toEqual(["EC50 · Control", "1", "1.25 (1 to ∞)", "+0.25"]);
  expect(text).not.toContain("too long");
});

it("names a changed unit and a shortened list in Chinese", async () => {
  const { alerts, text } = await rows({ ...difference, methodChanged: false, unitChanged: true, total: 900,
    after: { ...header, unit: "observation" } }, "zh");
  expect(alerts).toEqual(["n 原来按实验单位计数，现在按观测值计数，因此不计算两者的差。"]);
  expect(text).toContain("内容过长，列出 900 项中的 5 项。");
});
