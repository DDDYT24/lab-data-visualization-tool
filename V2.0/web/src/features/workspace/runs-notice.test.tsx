// @vitest-environment jsdom
import { NextIntlClientProvider } from "next-intl";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import type { ChartAnalysis } from "@/domain/api-contract";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";

import { RunsNotice } from "./runs-notice";

type Runs = ChartAnalysis["series"][number]["runs"];

function shown(locale: "en" | "zh", ...runs: Runs[]) {
  const series = runs.map((item, index) => ({
    field: "y", label: `y ${index}`, panel: 1, group: null, points: [], fit: null, uncertainty: null, warnings: [], runs: item,
  }));
  const container = document.createElement("div");
  container.innerHTML = renderToStaticMarkup(
    <NextIntlClientProvider locale={locale} messages={locale === "zh" ? zh : en} timeZone="UTC">
      <RunsNotice series={series} xLabel="Time" />
    </NextIntlClientProvider>,
  );
  return container.textContent;
}

const single: Runs = { source: "single", fields: [], count: 1 };
const unknown: Runs = { source: "unknown", fields: [], count: 0 };

it("names the columns that tell the runs apart, once for all groups", () => {
  const runs: Runs = { source: "columns", fields: ["dish", "plate"], count: 3 };
  expect(shown("en", runs, runs, single)).toBe("One line for each run, told apart by dish and plate.");
  expect(shown("zh", { source: "order", fields: [], count: 2 })).toBe("Time 重新开始处另起一条线。");
});

it("says why there is no line in both languages", () => {
  expect(shown("en", single, unknown)).toContain("Drawn without lines: Time repeats or turns back");
  expect(shown("zh", single, unknown)).toContain("未画连线：Time 有重复或折返");
});

it("is silent for one run and for charts from before 2.7", () => {
  expect(shown("en", single, undefined)).toBe("");
});
