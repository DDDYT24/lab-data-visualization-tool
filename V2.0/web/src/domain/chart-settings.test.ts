import { expect, it } from "vitest";

import { newChartSettings, storedChartSettings, type ChartSettings } from "./chart-settings";

/** Settings as 2.6 stored them: without an order of the groups, and with the summary it began with. */
const older = (part: Partial<ChartSettings> = {}): Partial<ChartSettings> => (
  { ...newChartSettings(), groupOrder: undefined, summary: "none", summaryUnit: "experimental_unit", ...part }
);

it("reads the summary that 2.6 began with as not chosen", () => {
  expect(storedChartSettings(older({ title: "Mine" }))).toEqual({ ...newChartSettings(), title: "Mine" });
});

it.each<Partial<ChartSettings>>([
  { summary: "mean_sem" }, { summary: "median_iqr", summaryUnit: "sample" }, { summaryUnit: "observation" },
])("keeps the summary chosen in 2.6: %o", (chosen) => {
  expect(storedChartSettings(older(chosen))).toMatchObject({ summary: "none", summaryUnit: "experimental_unit", ...chosen });
});

it("keeps what this version stored, also when it is what 2.6 began with", () => {
  const settings: ChartSettings = { ...newChartSettings(), summary: "none", summaryUnit: "experimental_unit" };
  expect(storedChartSettings(settings)).toEqual(settings);
});
