import plans from "../../../../../contracts/fixtures/v25-research-plans.json";
import type { DrawnChart } from "@/domain/research-charts";

/** What the API answers to the draft of `input`, for tests: a drawing whose hash says what it is of. */
export function drawnChart(input: string, change: { p?: number; pending?: boolean; hash?: string } = {}): DrawnChart {
  const { spec } = JSON.parse(input) as { spec: { title: string } };
  const plan = Object.values(plans)[0] as unknown as DrawnChart["plan"];
  const hash = change.hash ?? `of:${spec.title}`;
  return {
    superseded: false, sequence: 1, pending: change.pending ?? false, plan: { ...plan, planHash: hash },
    chart: { spec, chosenStyles: [], resultSha256: hash, groups: [], sources: [], observations: 6, excluded: 0, analysis: null, normalisation: null, densityMethods: [], fits: null, auc: null },
    columns: ["Control"], cells: { first: [0, 1, 0] }, excludedCells: [], traced: [], data: { mapping: {}, groups: [], levels: [] },
  } as unknown as DrawnChart;
}
