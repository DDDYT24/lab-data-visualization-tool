import { afterEach, expect, it, vi } from "vitest";
import plans from "../../../../contracts/fixtures/v25-research-plans.json";
import type { ChartDraftInput, NewChartSpec } from "@/domain/research-charts";
import { researchChartApi } from "./research-chart-api";

afterEach(() => vi.unstubAllGlobals());

const input: ChartDraftInput = {
  spec: { schemaVersion: 1, kind: "grouped_strip", title: "" } as NewChartSpec,
  table: {
    tableType: "column", replicates: "experimental_units", unit: "mV", xUnit: "unspecified", rowHeader: "X",
    cells: [["Control"], ["1"]], excluded: [{ row: 1, column: 0, reason: "spilled" }],
    steps: [], analysisUnit: "experimental_unit", batchLabel: "Plate 1",
  },
};
const drawn = {
  sequence: 7, superseded: false, pending: true, plan: Object.values(plans)[0],
  chart: { spec: {}, chosenStyles: [], resultSha256: "a", groups: [], sources: [], observations: 1, excluded: 0, analysis: null, normalisation: null, densityMethods: [] },
  columns: ["Control"], cells: { a: [0, 1, 0] }, excludedCells: [{ cell: [0, 2, 0], text: "7", reason: "spilled" }],
  traced: [{ kind: "summary", marks: ["summary:0"], index: null, groups: ["Control"], at: null, n: [1], cells: [[0, 0, 1, 1]], statistic: "mean", unit: "observation", estimate: 1, lower: null, upper: null }],
  exclusionNotice: { code: "exclusions-unplaced", cells: [[9, 0]] },
  data: { mapping: { group: "group", factorB: null }, groups: ["Control"], levels: [] },
};

it("asks for a chart that is not saved and reads what is still to come", async () => {
  const fetch = vi.fn(async () => Response.json(drawn));
  vi.stubGlobal("fetch", fetch);
  const stop = new AbortController().signal;
  await expect(researchChartApi.draft("p/a", "s", 7, "plan", JSON.stringify(input), stop)).resolves.toMatchObject({
    pending: true, cells: { a: [0, 1, 0] }, excludedCells: [{ cell: [0, 2, 0], text: "7" }], exclusionNotice: { cells: [[9, 0]] },
  });
  expect(fetch).toHaveBeenCalledWith("/api/v1/projects/p%2Fa/research/chart-drafts?session=s&sequence=7&part=plan",
    expect.objectContaining({ method: "POST", body: JSON.stringify(input) }));
});

it("reads a refusal with what the settings can still name", async () => {
  const refused = { sequence: 7, superseded: false, refusal: { code: "table-value", message: "No number", params: { cell: "B3" } }, data: drawn.data };
  vi.stubGlobal("fetch", vi.fn(async () => Response.json(refused)));
  await expect(researchChartApi.draft("p", "s", 7, "plan", JSON.stringify(input))).resolves.toEqual(refused);
});

it("reads an overtaken draft, and ends the drafts of an editor", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ sequence: 6, superseded: true })));
  await expect(researchChartApi.draft("p", "s", 6, "results", JSON.stringify(input))).resolves.toEqual({ sequence: 6, superseded: true });
  const fetch = vi.fn(async () => Response.json({ status: "cancelled" }));
  vi.stubGlobal("fetch", fetch);
  await expect(researchChartApi.cancelDraft("p", "s", 7)).resolves.toEqual({ status: "cancelled" });
  expect(fetch).toHaveBeenCalledWith("/api/v1/projects/p/research/chart-drafts/cancel?session=s&sequence=7",
    expect.objectContaining({ method: "POST" }));
});
