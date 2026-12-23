import { expect, it } from "vitest";

import { chartChoices, newChartSettings, settingsOfSpec, storedChartSettings, type ChartSettings } from "./chart-settings";
import type { ScientificChartSpec } from "./research-charts";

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

it("goes on from a saved chart: its settings ask for the same chart again", () => {
  const data = { mapping: { group: "arm", experimentalUnit: "mouse", factorB: "day" }, groups: ["Control", "Drug"], levels: ["1", "7"] };
  const chosen: ChartSettings = {
    ...newChartSettings(), kind: "bar_points", title: "Weights", seed: "mine", summary: "mean_sem", summaryUnit: "sample",
    groupOrder: ["Drug"], normalise: { control: "Control", scale: "percent" }, pointRendering: "vector",
    conditions: { groups: ["Control", "Drug"], rows: [{ label: "LPS", groups: ["Drug"] }] },
  };
  const { spec } = chartChoices(chosen, data, "en");
  const again = settingsOfSpec(spec as ScientificChartSpec);
  expect(again).toEqual(chosen);
  expect(chartChoices(again, data, "en").spec).toEqual(spec);
});

it("has no spec while a setting is missing", () => {
  const data = { mapping: {}, groups: ["Control"], levels: [] };
  expect(chartChoices(newChartSettings(), data, "en").spec).not.toBeNull();
  expect(chartChoices({ ...newChartSettings(), seed: "" }, data, "en").spec).toBeNull();
  expect(chartChoices({ ...newChartSettings(), normalise: { control: " ", scale: "fold" } }, data, "en").spec).toBeNull();
  expect(chartChoices({ ...newChartSettings(), kind: "xy", points: false }, data, "en")).toMatchObject({ spec: null, emptyXY: true, missingRoles: true });
});
