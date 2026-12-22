import { layerKinds, layers, methods } from "./capabilities";
import { geometryContract } from "./chart-render-contract";
import type { EditLabel } from "./edit-history";
import type { TestSpec } from "./research-analysis";
import { fitModels, type ConditionTable, type FitModel, type ScientificChartSpec } from "./research-charts";

export type Normalise = { control: string; scale: "fold" | "percent" };
/** The compared value as it is typed ("-", "1."), and whether it was cleared, which leaves the test out. */
export type MuInput = { text: string | null; cleared: boolean };
/** What the controls above a new chart hold, whatever its kind uses of them. */
export type ChartSettings = {
  pointRendering: "auto" | "vector" | "raster"; kind: ScientificChartSpec["kind"]; title: string; seed: string;
  /** Null leaves the choice to the server, which knows what the data declare. */
  summary: ScientificChartSpec["summary"] | null; summaryUnit: ScientificChartSpec["summaryUnit"] | null; first: string; second: string;
  bandwidth: string; scale: ScientificChartSpec["densityScale"]; points: boolean; test: TestSpec | null; mu: MuInput;
  normalise: Normalise | null; fitModel: FitModel | null; compareEc50: boolean; showFitParameters: boolean | null;
  aucEnabled: boolean; groupOrder: string[]; levelOrder: string[]; conditions: ConditionTable;
};

export const newChartSettings = (): ChartSettings => ({
  pointRendering: "auto", kind: layerKinds[0]!, title: "", seed: geometryContract.jitter.defaultSeed,
  summary: null, summaryUnit: null, first: "before", second: "after", bandwidth: "", scale: "equal_width",
  points: true, test: null, mu: { text: null, cleared: false }, normalise: null, fitModel: null, compareEc50: false,
  showFitParameters: null, aucEnabled: false, groupOrder: [], levelOrder: [], conditions: { groups: [], rows: [] },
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
  };
}

/** The name of an edit of the settings, from what it changed. */
export function chartSettingsEdit(before: ChartSettings, after: ChartSettings): EditLabel {
  if (before.test?.method !== after.test?.method) return { key: "test" };
  if (before.test !== after.test || before.mu !== after.mu) return { key: "testOptions" };
  const key = (Object.keys(after) as (keyof ChartSettings)[]).find((name) => JSON.stringify(before[name]) !== JSON.stringify(after[name]));
  return { key: key === "first" || key === "second" ? "pairTimes" : key ?? "kind" };
}
