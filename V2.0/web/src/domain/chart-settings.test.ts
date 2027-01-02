import { expect, it } from "vitest";

import { layerKinds, layers } from "./capabilities";
import { changedKind, changedTest, chartChoices, chartSettingsEdit, namedControl, newChartSettings, settingsOfChart, storedChartSettings, withRenamedGroup, withRenamedGroups, type ChartSettings } from "./chart-settings";
import { defaultTest } from "./research-analysis";
import type { CategoryStyle } from "./research-charts";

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

it("asks for the bins of a histogram as typed, and leaves an empty width to the server", () => {
  const asked = (part: Partial<ChartSettings>) => chartChoices({ ...newChartSettings(), kind: "frequency", ...part }, { mapping: {}, groups: [], levels: [] }, "en");
  expect(asked({}).spec).toMatchObject({ bins: { height: "count" }, showPoints: false, summary: "none", test: null });
  expect(asked({ barWidth: "0.5", barHeight: "percent" }).spec?.bins).toEqual({ width: 0.5, height: "percent" });
  expect(asked({ barWidth: "-1" })).toMatchObject({ spec: null, badBarWidth: true });
  expect(chartChoices({ ...newChartSettings(), kind: "violin", barWidth: "-1" }, { mapping: {}, groups: [], levels: [] }, "en").spec).not.toHaveProperty("bins");
  const again = settingsOfChart(saved(asked({ barWidth: "0.5", barHeight: "percent" }).spec!));
  expect(again).toMatchObject({ kind: "frequency", barWidth: "0.5", barHeight: "percent" });
  expect(storedChartSettings({ ...newChartSettings(), barHeight: "density" as never }).barHeight).toBe("count");
});

it("asks for the step between curves as typed, 0 too, and leaves an empty one to the server", () => {
  const asked = (curveStep: string, kind: ChartSettings["kind"] = "offset_lines") => chartChoices({ ...newChartSettings(), kind, curveStep }, { mapping: { x: "x" }, groups: [], levels: [] }, "en");
  expect(asked("").spec).toMatchObject({ offset: {}, summary: "none", test: null });
  expect([asked("0").spec?.offset, asked("2.5").spec?.offset]).toEqual([{ step: 0 }, { step: 2.5 }]);
  expect(asked("-1")).toMatchObject({ spec: null, badCurveStep: true });
  expect(asked("-1", "xy")).toMatchObject({ badCurveStep: false });
  expect(settingsOfChart(saved(asked("0").spec!))).toMatchObject({ kind: "offset_lines", curveStep: "0" });
  expect(settingsOfChart(saved({ ...asked("").spec!, offset: { step: null } })).curveStep).toBe("");
});

it("asks for the peaks of each curve where they are wanted, without the places chosen for one", () => {
  const peakFit = { shape: "lorentzian" as const, baseline: "line" as const, positions: [3], low: 1 };
  const asked = (over: Partial<ChartSettings>) => chartChoices({ ...newChartSettings(), kind: "offset_lines", peakFit, ...over }, { mapping: { x: "x" }, groups: [], levels: [] }, "en").spec!;
  expect(asked({}).offset).toEqual({});
  expect(asked({ curvePeaks: true, curveStep: "2" }).offset).toEqual({ step: 2, peakFit: { shape: "lorentzian", baseline: "line", low: 1 } });
  expect(asked({ curvePeaks: true, kind: "xy" }).offset).toBeUndefined();
  expect(settingsOfChart(saved(asked({ curvePeaks: true })))).toMatchObject({ curvePeaks: true, peakFit: { ...peakFit, positions: null } });
  expect(settingsOfChart(saved(asked({}))).curvePeaks).toBe(false);
});

it("leaves the rows of a heat map to the table, and the levels of the next kind too", () => {
  const data = { mapping: { group: "sample", factorB: "gene" }, groups: ["S1"], levels: ["G1", "G2"] };
  const heat: ChartSettings = { ...newChartSettings(), kind: "heat_grid", cells: "pearson" };
  const { spec, coloursLevels } = chartChoices(heat, data, "en");
  expect(spec).toMatchObject({ heat: { show: "pearson" }, showPoints: false, summary: "none" });
  expect(spec).not.toHaveProperty("levelOrder");
  expect(coloursLevels).toBe(false);
  expect(chartChoices({ ...heat, levelOrder: ["G2"] }, data, "en").spec?.levelOrder).toEqual(["G2"]);
  const again = settingsOfChart(saved(spec!));
  expect(again.cells).toBe("pearson");
  expect(chartChoices({ ...again, kind: "factor_strip" }, data, "en").spec?.levelOrder).toBe("table");
  // A chart of 2.6 to 2.8 keeps the order it was saved in, also in the list of its levels.
  const before = settingsOfChart(saved({ ...spec!, kind: "factor_strip", heat: undefined, levelOrder: "natural" }));
  const kept = chartChoices(before, { ...data, levels: ["G10", "G2"] }, "en");
  expect([kept.spec?.levelOrder, kept.listedLevels]).toEqual(["natural", ["G2", "G10"]]);
});

it("shows how the groups correlate where there are too many rows for a map of means", () => {
  const rows = (count: number, groups = ["S1", "S2"]) => ({ mapping: { group: "sample", factorB: "gene" }, groups, levels: Array.from({ length: count }, (_, at) => `G${at}`) });
  const heat: ChartSettings = { ...newChartSettings(), kind: "heat_grid" };
  expect(chartChoices(heat, rows(100), "en").spec?.heat).toEqual({ show: "mean" });
  expect(chartChoices(heat, rows(101), "en").spec?.heat).toEqual({ show: "pearson" });
  expect(chartChoices(heat, rows(101, ["S1"]), "en").spec?.heat).toEqual({ show: "mean" });
  expect(chartChoices({ ...heat, cells: "mean" }, rows(101), "en").spec?.heat).toEqual({ show: "mean" });
});

it("leaves the points to the server until they are shown or hidden by hand", () => {
  const asked = (settings: Partial<ChartSettings>) => chartChoices({ ...newChartSettings(), ...settings }, { mapping: {}, groups: [], levels: [] }, "en").spec!;
  expect(asked({ kind: "violin" })).not.toHaveProperty("showPoints");
  for (const points of [true, false]) expect(asked({ kind: "violin", points }).showPoints).toBe(points);
  expect(asked({ kind: "bar_points" }).showPoints).toBe(true);
});

it("goes on from a saved chart: its settings ask for the same chart again", () => {
  const data = { mapping: { group: "arm", experimentalUnit: "mouse", factorB: "day" }, groups: ["Control", "Drug"], levels: ["1", "7"] };
  const chosen: ChartSettings = {
    ...newChartSettings(), kind: "bar_points", title: "Weights", seed: "mine", summary: "mean_sem", summaryUnit: "sample",
    groupOrder: ["Drug"], normalise: { control: "Control", scale: "percent" }, pointRendering: "vector", points: true,
    conditions: { groups: ["Control", "Drug"], rows: [{ label: "LPS", groups: ["Drug"] }] },
  };
  const { spec } = chartChoices(chosen, data, "en");
  // What the server writes into a new chart comes back with it.
  const filled = { ...spec, palette: "distinct_12", errorLabel: "below_axis", jitterMethod: "group_position", valueTitle: "", wording: "plain", notes: "full",
    marks: { show: "all", label: "p", control: "Control" }, countLabels: "n" };
  const again = settingsOfChart(saved(filled));
  expect(again).toEqual({ ...chosen, valueTitle: "", marks: { show: "all", label: "p" }, countLabels: "n", control: "Control", base: expect.anything() });
  expect(chartChoices(again, data, "en").spec).toEqual(filled);
});

/** A saved chart as the API answers it: what it has not is left out, and every label has a style. */
const saved = (spec: object, chosenStyles: CategoryStyle[] = [], groups = ["Control", "Drug"]) => ({
  spec: Object.fromEntries(Object.entries({ ...spec, categoryStyles: groups.map((group) => ({ group, color: "#1768ac", marker: "o" })) }).filter(([, value]) => value !== null)),
  groups: groups.map((label) => ({ label })), chosenStyles,
}) as unknown as Parameters<typeof settingsOfChart>[0];
const v25 = { schemaVersion: 1, kind: "bar_points", title: "Old", locale: "en", jitterSeed: "s", jitterWidth: 0.2, showPoints: true, summary: "mean", summaryUnit: "sample",
  pairTimes: [], bandwidth: null, densityScale: "equal_width", pointRendering: "auto" };
const red: CategoryStyle = { group: "Drug", color: "#c00000", marker: "s" };

it("keeps what the version of a saved chart left open, and what no control holds", () => {
  const data = { mapping: {}, groups: ["Drug", "Control"], levels: [] };
  const opened = settingsOfChart(saved(v25, [red]));
  const absent = { groupOrder: null, levelOrder: null, palette: null, errorLabel: null, jitterMethod: null, valueTitle: null, marks: null, countLabels: null, wording: null, notes: null };
  expect(chartChoices({ ...opened, title: "New" }, data, "en").spec).toEqual({ ...v25, ...absent, title: "New", categoryStyles: [red], test: null, normalise: null });
  // In a new chart nothing is said about them, so the server gives them today's defaults.
  const fresh = chartChoices(newChartSettings(), data, "en").spec!;
  for (const key of ["palette", "errorLabel", "jitterMethod", "valueTitle", "levelOrder", "categoryStyles", "summary", "marks", "countLabels", "wording", "notes"]) expect(fresh).not.toHaveProperty(key);
  const xy = { ...v25, kind: "xy", fit: { model: "four_parameter_logistic", confidence: 0.99, compareEc50: false }, auc: { baseline: "value", value: 3 } };
  expect(chartChoices({ ...settingsOfChart(saved(xy)), title: "New" }, { ...data, mapping: { x: "dose" } }, "en").spec)
    .toMatchObject({ fit: xy.fit, auc: xy.auc });
});

it("joins the means as the saved chart does, and leaves it to the server in a new one", () => {
  const data = { mapping: { x: "dose" }, groups: ["Drug"], levels: [] };
  const asked = (change: Partial<ChartSettings>) => chartChoices({ ...newChartSettings(), kind: "xy", ...change }, data, "en");
  expect(asked({}).spec).not.toHaveProperty("joinMeans");
  expect([asked({}).joinsMeans, asked({ fitModel: "linear" }).joinsMeans]).toEqual([true, false]);
  expect(asked({ fitModel: "linear", joinMeans: true }).spec).toMatchObject({ joinMeans: true });
  // A curve added to a saved chart takes the place of the line; one saved with both keeps both.
  const plain = settingsOfChart(saved({ ...v25, kind: "xy" }));
  expect(asked({ ...plain, fitModel: "linear" }).spec).toMatchObject({ joinMeans: false });
  const both = settingsOfChart(saved({ ...v25, kind: "xy", fit: { model: "linear" } }));
  expect(asked({ ...both, title: "New" }).spec).toMatchObject({ joinMeans: true });
  expect(asked({ ...both, kind: "violin" }).spec).not.toHaveProperty("joinMeans");
});

it("asks for another legend, lines and points only where they were chosen", () => {
  const data = { mapping: {}, groups: ["A", "B"], levels: [] };
  const plain = chartChoices(newChartSettings(), data, "en").spec;
  for (const name of ["legend", "lineScale", "markerScale"]) expect(plain).not.toHaveProperty(name);
  const sizes = { lineScale: 1.6, markerScale: 0.7 }, chosen = { ...sizes, legendPlace: "right" as const }, spec = { ...sizes, legend: "right" };
  expect(chartChoices({ ...newChartSettings(), ...chosen }, data, "en").spec).toMatchObject(spec);
  expect(settingsOfChart(saved({ ...v25, ...spec }))).toMatchObject(chosen);
});

it("weighs a line only where the table gives errors, and then has no band for a new value", () => {
  const data = (errorKind?: "mean_sd") => ({ mapping: { x: "dose", ...(errorKind && { error: "sd", errorKind }) }, groups: ["Drug"], levels: [] });
  const settings = { ...newChartSettings(), kind: "xy", fitModel: "linear", fitWeights: true, fitBand: "prediction" } as const;
  expect(chartChoices(settings, data("mean_sd"), "en").spec?.fit).toMatchObject({ weights: "error", band: "mean" });
  const plain = chartChoices(settings, data(), "en").spec?.fit;
  expect(plain).toMatchObject({ band: "prediction" });
  expect(plain).not.toHaveProperty("weights");
  expect(chartChoices({ ...settings, fitModel: "one_phase_decay" }, data("mean_sd"), "en").spec?.fit).not.toHaveProperty("weights");
  expect(settingsOfChart(saved({ ...v25, kind: "xy", fit: { model: "linear", weights: "error" } })).fitWeights).toBe(true);
});

it("keeps the band and the equation of a line, and leaves them out for a curve that has none", () => {
  const data = { mapping: { x: "dose" }, groups: ["Drug"], levels: [] };
  const fit = { model: "linear", confidence: 0.9, compareEc50: false, band: "prediction", equation: true };
  const opened = settingsOfChart(saved({ ...v25, kind: "xy", fit }));
  const asked = (change: Partial<ChartSettings>) => chartChoices({ ...opened, title: "New", ...change }, data, "en").spec?.fit;
  expect(asked({})).toEqual(fit);
  expect(asked({ fitModel: "michaelis_menten" })).toEqual({ model: "michaelis_menten", confidence: 0.9, compareEc50: false });
  expect(asked({ fitBand: null, fitEquation: false })).toEqual({ model: "linear", confidence: 0.9, compareEc50: false });
  expect(chartSettingsEdit(opened, { ...opened, fitBand: "mean" })).toEqual({ key: "fitBand" });
});

it("compares the groups of a saved chart as before when they are drawn in another order", () => {
  const data = { mapping: {}, groups: ["Vehicle", "Drug 1"], levels: [] };
  const old = settingsOfChart(saved({ ...v25, test: defaultTest("welch_t") }, [], ["Drug 1", "Vehicle"]));
  expect(chartChoices(old, data, "en").spec).not.toHaveProperty("comparisonOrder");
  const order = ["Vehicle", "Drug 1"];
  expect(chartChoices({ ...old, groupOrder: order }, data, "en").spec).toMatchObject({ groupOrder: order, comparisonOrder: ["Drug 1", "Vehicle"] });
  // Two groups named by hand say the direction themselves.
  expect(chartChoices({ ...old, groupOrder: order, test: { ...old.test!, groups: order } }, data, "en").spec).not.toHaveProperty("comparisonOrder");
  const later = settingsOfChart(saved({ ...v25, groupOrder: "table", comparisonOrder: ["Drug 1", "Vehicle"] }));
  expect(chartChoices({ ...later, groupOrder: order }, data, "en").spec).toMatchObject({ comparisonOrder: ["Drug 1", "Vehicle"] });
});

it("marks the comparisons a chart can show, and no comparison in a chart from before there were marks", () => {
  const data = { mapping: {}, groups: ["Vehicle", "Drug 1", "Drug 2"], levels: [] };
  const tested = (method: Parameters<typeof defaultTest>[0]) => ({ ...newChartSettings(), kind: "bar_points" as const, test: defaultTest(method) });
  expect(chartChoices(newChartSettings(), data, "en").markable).toBeNull();
  expect(chartChoices(tested("welch_t"), data, "en").markable).toBe("one");
  const tukey = { ...tested("one_way_anova"), test: { ...defaultTest("one_way_anova"), comparisons: "tukey" as const } };
  expect(chartChoices(tukey, data, "en")).toMatchObject({ markable: "several", marks: { show: "all", label: "p" } });
  expect(chartChoices({ ...tukey, test: { ...tukey.test, comparisons: "none" } }, data, "en").markable).toBeNull();
  // The control named in the list of groups is the one that is marked.
  expect(chartChoices({ ...tukey, marks: { show: "control", label: "stars" }, control: "Drug 1" }, data, "en").spec)
    .toMatchObject({ marks: { show: "control", label: "stars", control: "Drug 1" } });
  const old = settingsOfChart(saved({ ...v25, test: tukey.test }, [], data.groups));
  expect(chartChoices(old, data, "en")).toMatchObject({ marks: null, spec: { marks: null } });
  expect(chartChoices({ ...old, marks: { show: "all", label: "p" } }, data, "en").spec).toMatchObject({ marks: { show: "all", label: "p", control: null } });
});

it("has one control for the list, the test and the marks, and a choice of its own for the normalisation", () => {
  const data = { mapping: {}, groups: ["A", "B", "C"], levels: [] };
  const compared = (comparisons: "tukey" | "dunnett") => ({ ...defaultTest("one_way_anova"), comparisons });
  let settings: ChartSettings = { ...newChartSettings(), kind: "bar_points", marks: { show: "control", label: "p" } };
  const take = (part: Partial<ChartSettings>) => { settings = { ...settings, ...part }; };
  const normalised = (control: string) => take({ normalise: { control, scale: "fold" } });
  const agrees = (control: string, normalisedTo: string) => {
    const { control: listed, spec } = chartChoices(settings, data, "en");
    expect(listed).toBe(control);
    if (settings.control) expect(spec!.marks!.control).toBe(control);
    if (settings.test?.comparisons === "dunnett") expect(spec!.test!.control).toBe(control);
    expect(spec!.normalise!.control).toBe(normalisedTo);
  };
  // Nothing is named: the first group, whatever the values are normalised to.
  take(changedTest(settings, compared("tukey"), "A")); normalised("B"); agrees("A", "B");
  // One action names it for all of them.
  take(namedControl(settings, "B")); agrees("B", "B");
  normalised("C"); agrees("B", "C");
  // A test chosen now compares with it; another named beside the test leaves the normalisation.
  take(changedTest(settings, compared("dunnett"), chartChoices(settings, data, "en").control)); agrees("B", "C");
  take(changedTest(settings, { ...settings.test!, control: "A" }, "B")); agrees("A", "C");
  normalised("B"); agrees("A", "B");
  take(changedTest(settings, compared("tukey"), "A")); agrees("A", "B");
  // A field that was emptied compares with the first group again.
  take(changedTest(settings, compared("dunnett"), "C")); take(changedTest(settings, { ...settings.test!, control: null }, "C"));
  expect(chartChoices(settings, data, "en")).toMatchObject({ control: "A", spec: { test: { control: null }, marks: { control: null } } });
  take(namedControl(settings, "C")); agrees("C", "C");
  // A control that left the data is none.
  expect(chartChoices({ ...settings, test: null, normalise: null }, { ...data, groups: ["A", "B"] }, "en")).toMatchObject({ control: "A", spec: { marks: { control: null } } });
});

it("leaves a test between groups behind on the way to a numeric axis, and no other test", () => {
  const strip: ChartSettings = { ...newChartSettings(), kind: "grouped_strip", test: defaultTest("welch_t") };
  expect(changedKind(strip, "xy")).toEqual({ kind: "xy", test: null });
  expect(changedKind(strip, "violin")).toEqual({ kind: "violin" });
  expect(changedKind({ ...strip, aucEnabled: true }, "xy")).toEqual({ kind: "xy" });
  expect(changedKind({ ...strip, test: defaultTest("pearson") }, "xy")).toEqual({ kind: "xy" });
  // Chosen for the numeric chart itself, it stays.
  expect(changedKind({ ...strip, kind: "xy" }, "xy")).toEqual({ kind: "xy" });
});

it("opens a chart of 2.5 with another group for the test than for the normalisation, and keeps both while one is changed", () => {
  const data = { mapping: {}, groups: ["Untreated", "Vehicle", "Drug"], levels: [] };
  const dunnett = { ...defaultTest("one_way_anova"), comparisons: "dunnett" as const, control: "Vehicle" };
  const old = settingsOfChart(saved({ ...v25, normalise: { control: "Untreated", scale: "fold" }, test: dunnett }, [], data.groups));
  const of = (settings: ChartSettings) => { const { spec, control } = chartChoices(settings, data, "en"); return [spec!.normalise!.control, spec!.test!.control, control]; };
  expect(of(old)).toEqual(["Untreated", "Vehicle", "Vehicle"]);
  expect(of({ ...old, ...changedTest(old, { ...dunnett, control: "Drug" }, "Vehicle") })).toEqual(["Untreated", "Drug", "Drug"]);
  expect(of({ ...old, ...changedTest(old, { ...dunnett, confidence: 0.99 }, "Vehicle") })).toEqual(["Untreated", "Vehicle", "Vehicle"]);
  expect(of({ ...old, normalise: { control: "Drug", scale: "fold" } })).toEqual(["Drug", "Vehicle", "Vehicle"]);
  expect(of({ ...old, ...namedControl(old, "Drug") })).toEqual(["Drug", "Drug", "Drug"]);
});

it("takes all that was chosen for a group along to its new name, and nothing of one that is gone", () => {
  const style = (group: string, color: string) => ({ group, color, marker: "o" }) satisfies CategoryStyle;
  const welch = { ...defaultTest("welch_t"), groups: ["Drug", "Control"] };
  const spec = { ...v25, groupOrder: ["Drug", "Control", "Third"], comparisonOrder: ["Control", "Drug", "Third"], test: welch };
  const settings: ChartSettings = {
    ...settingsOfChart(saved(spec, [style("Drug", "#FF0000"), style("KO", "#00FF00")], ["Control", "Drug", "Third"])), kind: "bar_points",
    normalise: { control: "Drug", scale: "fold" }, control: "Drug", conditions: { groups: ["Drug", "Control"], rows: [{ label: "Dose", groups: ["Drug"] }] },
  };
  const data = { mapping: {}, groups: ["Control", "Drug", "Third"], levels: [] };
  const before = chartChoices(settings, data, "en").spec!;
  const after = chartChoices(withRenamedGroup(settings, "Drug", "KO"), { ...data, groups: ["Control", "KO", "Third"] }, "en").spec!;
  expect(before.comparisonOrder).toEqual(["Control", "Drug", "Third"]);
  const styles = [style("Drug", "#FF0000")];
  expect(JSON.stringify(after)).toBe(JSON.stringify({ ...before, categoryStyles: styles }).replaceAll("Drug", "KO"));
  // Where the colours are those of the levels, one of the same name keeps its own.
  expect(withRenamedGroup({ ...settings, kind: "factor_bar" }, "Drug", "KO").styles).toBe(settings.styles);
});

it("leaves the measurement to the server again when its name is cleared", () => {
  const data = { mapping: {}, groups: ["Control"], levels: [] };
  const named = settingsOfChart(saved({ ...v25, valueTitle: "Weight" }));
  expect(chartChoices(named, data, "en").spec).toMatchObject({ valueTitle: "Weight" });
  expect(chartChoices({ ...named, valueTitle: null }, data, "en").spec).not.toHaveProperty("valueTitle");
});

it("has no spec while a setting is missing", () => {
  const data = { mapping: {}, groups: ["Control"], levels: [] };
  expect(chartChoices(newChartSettings(), data, "en").spec).not.toBeNull();
  expect(chartChoices({ ...newChartSettings(), seed: "" }, data, "en").spec).toBeNull();
  expect(chartChoices({ ...newChartSettings(), normalise: { control: " ", scale: "fold" } }, data, "en").spec).toBeNull();
  expect(chartChoices({ ...newChartSettings(), kind: "xy", points: false }, data, "en")).toMatchObject({ spec: null, emptyXY: true, missingRoles: true });
});

it("asks for a lying chart only where it was chosen and the kind can lie, and goes on from one", () => {
  const upright = newChartSettings(), lying = { ...upright, orientation: "horizontal" as const };
  const data = { mapping: {}, groups: ["A", "B"], levels: [] };
  const specOf = (settings: ChartSettings) => chartChoices(settings, data, "en").spec!;
  expect(specOf(upright)).not.toHaveProperty("orientation");
  const can = layerKinds.filter((kind) => specOf({ ...lying, kind, summary: "mean_sd" }).orientation === "horizontal");
  expect(can).toEqual(layerKinds.filter((kind) => ["group", "groupFactorB"].includes(layers[kind].xAxis) && kind !== "heat_grid"));
  expect(chartSettingsEdit(upright, lying)).toEqual({ key: "orientation" });
  const saved = { spec: { ...specOf(lying), summary: "none", summaryUnit: "sample" }, groups: [{ label: "A" }, { label: "B" }], chosenStyles: [] } as unknown as Parameters<typeof settingsOfChart>[0];
  const again = settingsOfChart(saved);
  expect(again.orientation).toBe("horizontal");
  expect(specOf({ ...again, orientation: null })).not.toHaveProperty("orientation");
  expect(storedChartSettings({ kind: again.kind }).orientation).toBeNull();
});

it("renames several groups at once, also two that swap their names", () => {
  const settings = { ...newChartSettings(), groupOrder: ["WT", "KO", "Third"], control: "WT",
    styles: [{ group: "WT", color: "#111111", marker: "o" }, { group: "KO", color: "#222222", marker: "s" }] as CategoryStyle[] };
  const next = withRenamedGroups(settings, { WT: "KO", KO: "WT", Third: "Fourth" });
  expect(next.groupOrder).toEqual(["KO", "WT", "Fourth"]);
  expect(next.control).toBe("KO");
  expect(next.styles.map(({ group, color }) => [group, color])).toEqual([["KO", "#111111"], ["WT", "#222222"]]);
  expect(withRenamedGroups(settings, {})).toBe(settings);
});

it("takes the two readings of a pair from the data, and in the order chosen", () => {
  const data = { mapping: { sample: "s", pair: "u", time: "g" }, groups: ["Day 0", "Day 7"], levels: [], times: ["Day 0", "Day 7"] };
  const settings: ChartSettings = { ...newChartSettings(), kind: "paired" };
  const of = (next: ChartSettings, times?: string[]) => chartChoices(next, { ...data, times }, "en").spec!.pairTimes;
  expect(of(settings, data.times)).toEqual(["Day 0", "Day 7"]);
  const turned = { ...settings, first: "Day 7", second: "Day 0" };
  expect(of(turned, data.times)).toEqual(["Day 7", "Day 0"]);
  // A header that gets another name keeps its place.
  expect(of(withRenamedGroup(turned, "Day 7", "Week 1"), ["Day 0", "Week 1"])).toEqual(["Week 1", "Day 0"]);
  // Data of a project saved before the times were listed keep what was typed.
  expect(of(settings)).toEqual(["before", "after"]);
});

it("draws means with their own error, offers another only where n is known, and tests nothing", () => {
  const asked = (mapping: Record<string, string>, part: Partial<ChartSettings> = {}) => chartChoices(
    { ...newChartSettings(), kind: "xy", ...part }, { mapping: { x: "Dose", error: "error", errorKind: "mean_sem", ...mapping }, groups: ["WT"], levels: [] }, "en");
  const known = asked({ n: "n" });
  expect(known.chosenSummary).toBe("mean_sem");
  expect(known.availableSummaries).toEqual(["mean", "mean_sd", "mean_sem", "mean_ci95"]);
  expect(known.takes("showPoints")).toBe(false);
  expect(asked({}).availableSummaries).toEqual(["mean", "mean_sem"]);
  // Chosen for the table before: it does not hold, and the error of the table does.
  expect(asked({}, { summary: "mean_sd" }).spec?.summary).toBe("mean_sem");
  const test = defaultTest("pearson", { x: "Dose" });
  expect(asked({ n: "n" }, { test }).spec?.test).toBeNull();
});

it("leaves the y title of a single series to the next drawing, and keeps one that was typed", () => {
  const title = (valueTitle: string, groups: string[], kind = "xy", typed = true) => settingsOfChart(saved({ ...v25, kind, valueTitle }, [], groups), typed).valueTitle;
  expect(title("Signal", ["Signal"])).toBeNull();
  expect(title("Voltage", ["Signal"])).toBe("Voltage");
  expect(title("Signal", ["Signal", "Noise"])).toBe("Signal");
  expect(title("Signal", ["Signal"], "bar_points")).toBe("Signal");
  // For the column of a file the server has another name.
  expect(title("Signal", ["Signal"], "xy", false)).toBe("Signal");
});
