import { layerKinds, layers, methods, summaryKeys, type SummaryKey } from "./capabilities";
import { geometryContract } from "./chart-render-contract";
import { sameValue, type EditLabel } from "./edit-history";
import { methodsFor, type TestSpec } from "./research-analysis";
import {
  askedPeakFit, barHeights, cellShows, defaultPeakFit, fitModels, isLine, peakBaselines, peakShapes, type BarHeight, type CategoryStyle, type CellShow, type ConditionTable, type FitBand, type FitModel, type NewChartSpec, type PeakFit, type ScientificChart, type ScientificChartSpec, type SignificanceMarks,
} from "./research-charts";

export type Normalise = { control: string; scale: "fold" | "percent" };
/** The compared value as it is typed ("-", "1."), and whether it was cleared, which leaves the test out. */
export type MuInput = { text: string | null; cleared: boolean };
/** The saved chart the settings go on from: what no control holds stays as it was there. */
export type ChartBase = {
  spec: ScientificChartSpec;
  /** Its groups as drawn, which before 2.7 is also how they were compared. */
  groups: (string | null)[];
};
/** What the controls of a chart hold, whatever its kind uses of them. */
export type ChartSettings = {
  pointRendering: "auto" | "vector" | "raster"; kind: ScientificChartSpec["kind"]; title: string; seed: string;
  /** Null leaves the choice to the server, which knows what the data declare. */
  summary: ScientificChartSpec["summary"] | null; summaryUnit: ScientificChartSpec["summaryUnit"] | null; first: string; second: string;
  bandwidth: string; scale: ScientificChartSpec["densityScale"]; points: boolean | null; test: TestSpec | null; mu: MuInput;
  normalise: Normalise | null; fitModel: FitModel | null; compareEc50: boolean; fitBand: FitBand | null; fitEquation: boolean; fitWeights: boolean;
  /** Null leaves it to the server: joined, but not beside a fitted curve. */
  joinMeans: boolean | null; showFitParameters: boolean | null;
  aucEnabled: boolean; groupOrder: string[]; levelOrder: string[]; conditions: ConditionTable;
  /** What was measured, as the y axis says it; null leaves it to the server. */
  valueTitle: string | null;
  /** The styles chosen by hand; the other labels take theirs from the server. */
  styles: CategoryStyle[];
  /** The brackets on the figure, and the counts under the group names; null leaves them to the server, or as the saved chart has them. */
  marks: Omit<SignificanceMarks, "control"> | null; countLabels: "n" | "none" | null;
  /** Null stands upright. A kind that cannot lie keeps the choice for the next one. */
  orientation: "horizontal" | null;
  /** Null stands above the plot, and draws lines and points as usual. */
  legendPlace: "right" | "none" | null; lineScale: number | null; markerScale: number | null;
  peakFit: PeakFit;
  /** As typed; empty leaves the width to the server. */
  barWidth: string; barHeight: BarHeight; curveStep: string; curvePeaks: boolean;
  /** Null shows means, or how the groups correlate where there are more rows than a map of means has. */
  cells: CellShow | null;
  /** The control as named in the list of groups or beside the test, kept while no test asks for one. */
  control: string | null;
  base: ChartBase | null;
};

export const newChartSettings = (): ChartSettings => ({
  pointRendering: "auto", kind: layerKinds[0]!, title: "", seed: geometryContract.jitter.defaultSeed,
  summary: null, summaryUnit: null, first: "before", second: "after", bandwidth: "", scale: "equal_width",
  points: null, test: null, mu: { text: null, cleared: false }, normalise: null, fitModel: null, compareEc50: false, fitBand: null, fitEquation: false, fitWeights: false, joinMeans: null,
  showFitParameters: null, aucEnabled: false, groupOrder: [], levelOrder: [], conditions: { groups: [], rows: [] },
  valueTitle: null, styles: [], marks: null, countLabels: null, orientation: null, legendPlace: null, lineScale: null, markerScale: null, peakFit: defaultPeakFit, barWidth: "", barHeight: "count", curveStep: "", curvePeaks: false, cells: null, control: null, base: null,
});

/** Settings stored by the desktop session, of this version or another: only what this one knows. */
export function storedChartSettings(stored: Partial<ChartSettings>): ChartSettings {
  const fresh = newChartSettings();
  const known = Object.fromEntries(Object.keys(fresh).map((key) => [key, stored[key as keyof ChartSettings] ?? fresh[key as keyof ChartSettings]])) as ChartSettings;
  // Until 2.6 a new chart began with these two, chosen or not, and had no order of the groups.
  const begun = !stored.groupOrder && known.summary === "none" && known.summaryUnit === "experimental_unit";
  return {
    ...known, ...(begun && { summary: null, summaryUnit: null }), kind: layers[known.kind as string] ? known.kind : fresh.kind,
    test: known.test && methods[known.test.method] ? known.test : null,
    fitModel: known.fitModel && fitModels.includes(known.fitModel) ? known.fitModel : null,
    peakFit: peakShapes.includes(known.peakFit.shape) && peakBaselines.includes(known.peakFit.baseline) ? known.peakFit : defaultPeakFit,
    barHeight: barHeights.includes(known.barHeight) ? known.barHeight : fresh.barHeight,
    cells: known.cells && cellShows.includes(known.cells) ? known.cells : fresh.cells,
  };
}

/** The name of an edit of the settings, from what it changed. */
export function chartSettingsEdit(before: ChartSettings, after: ChartSettings): EditLabel {
  if (before.base !== after.base) return { key: after.base ? "openChart" : "newChart" };
  // Naming the control reaches the test and the normalisation too.
  if (before.control !== after.control) return { key: "control" };
  if (before.test?.method !== after.test?.method) return { key: "test" };
  if (before.test !== after.test || before.mu !== after.mu) return { key: "testOptions" };
  if (!sameValue(before.peakFit, after.peakFit)) {
    if (before.peakFit.shape !== after.peakFit.shape) return { key: "peakShape" };
    if (before.peakFit.baseline !== after.peakFit.baseline) return { key: "peakBaseline" };
    return { key: before.peakFit.low !== after.peakFit.low || before.peakFit.high !== after.peakFit.high ? "peakRange" : "peakPositions" };
  }
  const key = (Object.keys(after) as (keyof ChartSettings)[]).find((name) => JSON.stringify(before[name]) !== JSON.stringify(after[name]));
  return { key: key === "first" || key === "second" ? "pairTimes" : key ?? "kind" };
}

/**
 * The settings a saved chart was made with, to go on from it; its schema lets a field at its default be left out.
 * `typed`: it goes on from a typed table, whose y axis LabViz names.
 */
export function settingsOfChart(chart: Pick<ScientificChart, "spec" | "groups" | "chosenStyles">, typed = false): ChartSettings {
  const spec = chart.spec as ScientificChartSpec;
  // The name LabViz gave: the next drawing gives it again, after the series was renamed too.
  const own = typed && layers[spec.kind].xAxis === "numeric" && chart.groups.length === 1 && spec.valueTitle === chart.groups[0].label;
  const peaks = spec.peakFit ?? spec.offset?.peakFit;
  const order = (given: string | string[] | undefined) => (Array.isArray(given) ? given : []);
  return storedChartSettings({
    kind: spec.kind, title: spec.title, pointRendering: spec.pointRendering, seed: spec.jitterSeed,
    summary: spec.summary ?? "none", summaryUnit: spec.summaryUnit ?? "experimental_unit",
    first: spec.pairTimes?.[0], second: spec.pairTimes?.[1],
    bandwidth: spec.bandwidth ? String(spec.bandwidth) : "", scale: spec.densityScale, points: spec.showPoints,
    test: spec.test ?? null, normalise: spec.normalise ?? null,
    fitModel: spec.fit?.model ?? null, compareEc50: spec.fit?.compareEc50 ?? false, fitBand: spec.fit?.band ?? null, fitEquation: spec.fit?.equation ?? false, fitWeights: spec.fit?.weights === "error", joinMeans: spec.joinMeans ?? (spec.fit ? true : null), aucEnabled: !!spec.auc,
    groupOrder: order(spec.groupOrder), levelOrder: order(spec.levelOrder), conditions: spec.conditions,
    valueTitle: own ? null : spec.valueTitle ?? null, styles: chart.chosenStyles,
    marks: spec.marks && { show: spec.marks.show, label: spec.marks.label }, countLabels: spec.countLabels, orientation: spec.orientation,
    legendPlace: spec.legend, lineScale: spec.lineScale, markerScale: spec.markerScale, peakFit: peaks && { ...peaks, positions: peaks.positions ?? null },
    barWidth: spec.bins?.width ? String(spec.bins.width) : "", barHeight: spec.bins?.height, curveStep: spec.offset?.step == null ? "" : String(spec.offset.step), curvePeaks: !!spec.offset?.peakFit, cells: spec.heat?.show, control: spec.marks?.control,
    base: { spec, groups: chart.groups.map(({ label }) => label) },
  });
}

/** "Use as control": the one action that names it for the marks, the test and the normalisation. */
export const namedControl = ({ test, normalise }: ChartSettings, control: string): Partial<ChartSettings> => ({
  control, ...(test?.comparisons === "dunnett" && { test: { ...test, control } }), ...(normalise && { normalise: { ...normalise, control } }),
});
/** Another kind of chart. A test between groups chosen for a categorical chart would pool every x of a numeric one, so it does not come along. */
export function changedKind(settings: ChartSettings, kind: ChartSettings["kind"]): Partial<ChartSettings> {
  const betweenGroups = !!settings.test && ["one_sample", "two_groups", "groups"].includes(methods[settings.test.method].family);
  const toNumeric = layers[kind].xAxis === "numeric" && layers[settings.kind].xAxis !== "numeric";
  return { kind, ...(betweenGroups && toNumeric && !settings.aucEnabled && { test: null }) };
}
/** A test as changed: with the control named so far once it compares with one. Another named beside it is also that of the list and the marks, not of the normalisation. */
export function changedTest(settings: ChartSettings, test: TestSpec | null, control: string | null): Partial<ChartSettings> {
  if (test?.comparisons !== "dunnett") return { test };
  if (settings.test?.comparisons !== "dunnett") return { test: { ...test, control } };
  return test.control === settings.test.control ? { test } : { test, control: test.control };
}

/** The settings after a group of the data was given another name: all that was chosen for it goes along. */
export function withRenamedGroup(settings: ChartSettings, from: string, to: string): ChartSettings {
  const { test, normalise, conditions, control, base } = settings;
  const one = <T extends string | null>(name: T) => (name === from ? to as T : name);
  // What is still kept for a group of the new name is of one that left the data.
  const all = <T extends string | null>(names: T[]) => (names.includes(from as T) ? names.filter((name) => name !== to).map(one) : names);
  // In a kind that colours the levels, a style is that of a level.
  const styled = !layers[settings.kind].roles.includes("factorB") && settings.styles.some(({ group }) => group === from);
  return {
    ...settings, groupOrder: all(settings.groupOrder), control: one(control), first: one(settings.first), second: one(settings.second),
    styles: styled ? settings.styles.filter(({ group }) => group !== to).map((style) => ({ ...style, group: one(style.group) })) : settings.styles,
    test: test && { ...test, groups: all(test.groups), control: one(test.control) },
    normalise: normalise && { ...normalise, control: normalise.control.trim() === from ? to : normalise.control },
    conditions: { groups: all(conditions.groups), rows: conditions.rows.map((row) => ({ ...row, groups: all(row.groups) })) },
    // The order the saved chart compares its groups in is by name too.
    base: base && { groups: all(base.groups), spec: { ...base.spec,
      ...(base.spec.comparisonOrder && { comparisonOrder: all(base.spec.comparisonOrder) }),
      ...(base.spec.test && { test: { ...base.spec.test, groups: all(base.spec.test.groups) } }) } },
  };
}

/** The settings with several groups renamed at once, also where two of them swap their names. */
export function withRenamedGroups(settings: ChartSettings, names: Record<string, string>): ChartSettings {
  const between = Object.entries(names).map(([from, to], index) => ({ from, to, by: `\u0000${index}` }));
  return between.reduce((now, { to, by }) => withRenamedGroup(now, by, to), between.reduce((now, { from, by }) => withRenamedGroup(now, from, by), settings));
}

/** What the data of a chart offer its settings. */
export type ChartData = {
  mapping?: Record<string, string | null>; groups: string[]; levels: string[];
  /** The times of the readings, where a column names them. */
  times?: string[];
  /** The groups that have values to fit a curve to, once they are known. */
  fitGroupCount?: number;
};

/** What the settings come to for these data, with the spec a chart of them is asked for: null while something is missing. */
export function chartChoices(settings: ChartSettings, { mapping, groups, levels, times = [], fitGroupCount }: ChartData, language: "en" | "zh") {
  const { kind, seed, summary, summaryUnit, bandwidth, points, test, mu, fitModel, aucEnabled, normalise, conditions } = settings;
  const layer = layers[kind];
  /** The values are means, with this error beside them: no points of their own, and nothing to test. */
  const givenError = (mapping?.errorKind ?? null) as SummaryKey | null;
  const takes = (option: string) => layer.options.includes(option) && !(givenError && (option === "showPoints" || option === "auc"));
  const numericX = layer.xAxis === "numeric";
  /** It counts or averages the values and draws none of them. */
  const noPoints = takes("bins") || takes("heat");
  const requiresSummary = !!layer.limits.minimumSummaries;
  const availableSummaries = givenError ? summaryKeys.filter((key) => key === "mean" || key === givenError || (key.startsWith("mean") && !!mapping?.n))
    : numericX ? summaryKeys.filter((key) => key.startsWith("mean")) : summaryKeys;
  // Null is the default of the kind, which is also what a summary the kind does not have becomes.
  const chosenSummary = summary === "none" ? requiresSummary ? "mean" : "none"
    : summary !== null && availableSummaries.includes(summary) ? summary : givenError && takes("summary") ? givenError : layer.defaultSummary === "none" ? "none" : null;
  const badBandwidth = takes("bandwidth") && bandwidth !== "" && !(Number(bandwidth) > 0);
  const badCurveStep = takes("offset") && settings.curveStep !== "" && !(Number(settings.curveStep) >= 0);
  const badBarWidth = takes("bins") && settings.barWidth !== "" && !(Number(settings.barWidth) > 0);
  const badSeed = !numericX && !noPoints && !takes("pairTimes") && !seed;
  // A test chosen for another kind or design is not sent.
  const chosenTest = test && methodsFor(kind, mapping).includes(test.method) ? test : null;
  // Only a chart or test that sets factor B out has an order, of the levels the data hold now.
  const family = chosenTest && methods[chosenTest.method].family;
  const ordersLevels = !!mapping?.factorB && (layer.roles.includes("factorB") || family === "two_factor" || family === "repeated");
  const orderedLevels = settings.levelOrder.filter((level) => levels.includes(level));
  const orderedGroups = settings.groupOrder.filter((group) => groups.includes(group));
  const listsConditions = takes("conditions") && groups.length > 0 && conditions.rows.length > 0;
  const badConditions = listsConditions && conditions.rows.some((row) => !row.label.trim());
  const badNormalise = normalise !== null && !normalise.control.trim();
  // What a new value would weigh is not known, so a weighted line has no band for one.
  const weighted = settings.fitWeights && !!givenError;
  const fitBand = weighted && settings.fitBand === "prediction" ? "mean" : settings.fitBand;
  const fit = takes("fit") && fitModel ? {
    model: fitModel,
    compareEc50: fitModel === "four_parameter_logistic" && fitGroupCount === 2 && !chosenTest && settings.compareEc50,
    ...(isLine(fitModel) && {
      ...(fitBand && { band: fitBand }), ...(settings.fitEquation && { equation: true }), ...(weighted && { weights: "error" as const }),
    }),
  } : undefined;
  const joinsMeans = settings.joinMeans ?? !fit;
  const canEnableAuc = !chosenTest || (chosenTest.unit === "experimental_unit" && methodsFor(kind, mapping, true).includes(chosenTest.method));
  const auc = takes("auc") && aucEnabled && canEnableAuc;
  const emptyXY = numericX && takes("showPoints") && points === false && chosenSummary === "none" && !fit && chosenTest?.method !== "pearson";
  const cells = settings.cells ?? (groups.length > 1 && levels.length > layer.limits.maximumRows! ? "pearson" : "mean");
  const missingRoles = layer.roles.some((key) => !mapping?.[key]);
  const from = settings.base?.spec;
  /** An order nobody set: the table's, or none in a chart that goes on from one without the field. */
  const groupOrder = orderedGroups.length ? orderedGroups : from && !from.groupOrder ? null : "table";
  // The rows of a heat map follow the table, for which no order is asked; the other kinds keep that of a chart from before 2.6.
  const levelOrder = orderedLevels.length ? orderedLevels : takes("heat") ? undefined : from && !from.levelOrder && !from.heat ? null
    : from?.levelOrder === "natural" ? "natural" : mapping?.factorB || from ? "table" : undefined;
  // Ordering the groups of a chart turns no difference around. Another choice of groups decides anew.
  const compared = groupOrder && (!chosenTest?.groups.length || sameValue(chosenTest.groups, from?.test?.groups))
    ? from?.comparisonOrder ?? (from && !from.groupOrder ? settings.base!.groups : undefined) : undefined;
  // As they are drawn: a chart from before 2.7 or 2.6 without an order keeps that of its labels.
  const inOrder = (first: (string | null)[], all: string[]) => [...first.filter((name): name is string => name !== null && all.includes(name)), ...all.filter((name) => !first.includes(name))];
  const listedGroups = inOrder(groupOrder ? orderedGroups : settings.base!.groups, groups);
  const coloursLevels = layer.xAxis === "groupFactorB";
  const listedLevels = inOrder(levelOrder !== null || !coloursLevels ? orderedLevels : from!.categoryStyles?.map(({ group }) => group) ?? [],
    levelOrder === "natural" ? [...levels].sort(new Intl.Collator(undefined, { numeric: true }).compare) : levels);
  // One control for the list, the marks and the test chosen next; what the values are normalised to is a choice of its own.
  // One that left the data is none, as on the server.
  const named = settings.control && (!groups.length || groups.includes(settings.control)) ? settings.control : null;
  // Compared with the first of the groups in the order they are compared in, unless one is named.
  const control = (chosenTest?.comparisons === "dunnett" ? chosenTest.control : named)
    ?? (from?.comparisonOrder ?? (from && !from.groupOrder ? settings.base!.groups : groups))[0] ?? null;
  // What the drawn chart can mark: one comparison, or several of which some are with the control.
  const compares = chosenTest && !auc && (family === "paired_readings" || family === "two_groups" ? "one" : chosenTest.comparisons === "none" ? null
    : chosenTest.comparisons === "dunnett" || chosenTest.comparisons === "levels_first" ? "one" : "several");
  const markable = layer.xAxis === (family === "two_factor" || family === "repeated" ? "groupFactorB" : family === "paired_readings" ? "pairTimes" : "group") ? compares : null;
  const marks = settings.marks ?? (from ? from.marks : { show: "all", label: "p" } as const) ?? null;
  // The two chosen, or the first two there are while the data hold no such times.
  const chosenTimes = [settings.first, settings.second];
  const pairTimes = times.length < 2 || (settings.first !== settings.second && chosenTimes.every((time) => times.includes(time))) ? chosenTimes : times.slice(0, 2);
  const spec: NewChartSpec | null = badBandwidth || badBarWidth || badCurveStep || badSeed || badNormalise || badConditions || emptyXY ? null : {
    schemaVersion: 1, kind, title: settings.title, locale: language,
    jitterSeed: numericX || noPoints ? geometryContract.jitter.defaultSeed : seed,
    jitterWidth: from?.jitterWidth ?? geometryContract.jitter.defaultWidth,
    // Left open, the server hides what would only cover the shape of its groups.
    ...(!takes("showPoints") ? { showPoints: !noPoints } : points !== null && { showPoints: points }),
    ...(!takes("summary") ? { summary: "none" as const } : chosenSummary && { summary: chosenSummary }),
    ...(summaryUnit && { summaryUnit }),
    pairTimes: takes("pairTimes") ? pairTimes : [],
    bandwidth: takes("bandwidth") && bandwidth !== "" ? Number(bandwidth) : null,
    densityScale: settings.scale, pointRendering: settings.pointRendering,
    test: mu.cleared ? null : chosenTest, normalise: normalise ? { ...normalise, control: normalise.control.trim() } : null,
    ...(fit && { fit: { ...(from?.fit?.confidence && { confidence: from.fit.confidence }), ...fit } }),
    ...(takes("joinMeans") && (from || settings.joinMeans !== null) && { joinMeans: joinsMeans }),
    ...(auc && { auc: from?.auc ?? { baseline: "zero" } as const }),
    ...(listsConditions && { conditions: { groups: groups.filter((group) => conditions.groups.includes(group)), rows: conditions.rows.map((row) => ({
      label: row.label.trim(), groups: row.groups.filter((group) => groups.includes(group)),
    })) } }),
    ...(takes("orientation") && settings.orientation && { orientation: settings.orientation }),
    ...(settings.legendPlace && { legend: settings.legendPlace }), ...(settings.lineScale && { lineScale: settings.lineScale }),
    ...(settings.markerScale && { markerScale: settings.markerScale }),
    ...(takes("peakFit") && { peakFit: askedPeakFit(settings.peakFit) }),
    ...(takes("bins") && { bins: { height: settings.barHeight, ...(settings.barWidth && { width: Number(settings.barWidth) }) } }),
    ...(takes("heat") && { heat: { show: cells } }),
    ...(takes("offset") && { offset: {
      ...(settings.curveStep !== "" && { step: Number(settings.curveStep) }),
      // Places that were chosen belong to the one curve of the other chart.
      ...(settings.curvePeaks && { peakFit: askedPeakFit({ ...settings.peakFit, positions: null }) }),
    } }),
    ...(settings.styles.length && { categoryStyles: settings.styles }),
    groupOrder, ...(levelOrder !== undefined && { levelOrder }), ...(compared && { comparisonOrder: compared }),
    ...(settings.valueTitle !== null ? { valueTitle: settings.valueTitle } : from && from.valueTitle == null && { valueTitle: null }),
    ...(from && { palette: from.palette ?? null, errorLabel: from.errorLabel ?? null, jitterMethod: from.jitterMethod ?? null, wording: from.wording ?? null, notes: from.notes ?? null }),
    ...((from || settings.marks || named) && { marks: marks && { ...marks, control: named } }),
    ...((from || settings.countLabels) && { countLabels: settings.countLabels ?? from?.countLabels ?? null }),
  };
  return {
    spec, layer, takes, joinsMeans, numericX, noPoints, requiresSummary, availableSummaries, chosenSummary, chosenTest, ordersLevels, listedLevels, listedGroups, cells,
    coloursLevels, pairTimes, control, markable, marks, fit, auc, canEnableAuc, emptyXY, missingRoles, badBandwidth, badBarWidth, badCurveStep, badSeed,
  };
}
export type ChartChoices = ReturnType<typeof chartChoices>;
