// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, expect, it, vi } from "vitest";

import { buildPlanOption, planText } from "@/components/common/render-plan-option";
import { renderPlanSchema, type RenderPlan } from "@/domain/render-plan";
import { researchTableSchema } from "@/domain/research-preparation";
import { researchApi } from "@/lib/api/research-api";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { ResearchCountChart } from "./research-count-chart";
import { ResearchSurvivalChart } from "./research-survival-chart";
import { clipboardCells, pasteInto, ResearchTableEntry, tableHasValues, type TableDraft } from "./research-table-entry";

vi.mock("@/components/common/render-plan-chart", () => ({
  RenderPlanChart: ({ label }: { label: string }) => <div data-testid="count-chart-preview">{label}</div>,
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root | undefined;
let container: HTMLDivElement;
let value: TableDraft;

const draft = (cells: string[][], extra: Partial<TableDraft> = {}): TableDraft => ({
  tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
  batchLabel: "Pasted table", cells, ...extra,
});
const template = [["Group A", "Group B"], ...Array.from({ length: 5 }, () => ["", ""])];

async function render(next: TableDraft, locale: "en" | "zh" = "en") {
  value = next;
  if (!root) {
    container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  }
  await act(async () => root!.render(
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <ResearchTableEntry value={value} onChange={(changed) => { value = changed; }} />
    </NextIntlClientProvider>,
  ));
}
const button = (name: string) => Array.from(container.querySelectorAll("button")).find((item) => item.textContent === name)!;
const status = () => container.querySelector('[data-testid="research-table-status"]');

/** Paste on a cell of the grid, as the grid marks it: its row's `data-id`, its own `data-field`. */
async function paste(text: string, at?: { row: number; field: string }) {
  const grid = container.querySelector('[data-testid="research-table-grid"]')!;
  let target: Element = grid.querySelector('[role="grid"]')!;
  if (at) {
    const row = document.createElement("div"); row.setAttribute("data-id", String(at.row));
    const cell = document.createElement("div"); cell.setAttribute("data-field", at.field);
    row.append(cell); grid.append(row); target = cell;
  }
  const event = new Event("paste", { bubbles: true, cancelable: true }) as Event & { clipboardData: unknown };
  event.clipboardData = { getData: (kind: string) => kind === "text/plain" ? text : "" };
  await act(async () => { target.dispatchEvent(event); });
  return event;
}

afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  root = undefined; container?.remove();
  vi.restoreAllMocks();
});

it("reads a spreadsheet range from the clipboard, quoted cells included", () => {
  expect(clipboardCells("WT\tKO\r\n1\t\r\n")).toEqual([["WT", "KO"], ["1", ""]]);
  expect(clipboardCells('"a\tb"\t"two\nlines"\t"say ""hi"""\n3\t4\t5')).toEqual([["a\tb", "two\nlines", 'say "hi"'], ["3", "4", "5"]]);
  expect(clipboardCells("7")).toEqual([["7"]]);
  expect(pasteInto([["WT"], ["1"]], [["5"], ["6"]], 1, 1)).toEqual([["WT", ""], ["1", "5"], ["", "6"]]);
});

it("writes a paste from the focused cell, and a block can be undone", async () => {
  const before = [["WT", "KO"], ["1", ""], ["", ""]];
  await render(draft(before));
  const event = await paste("5\r\n6\r\n", { row: 1, field: "c1" });
  expect(event.defaultPrevented).toBe(true);
  expect(value.cells).toEqual([["WT", "KO"], ["1", "5"], ["", "6"]]);

  await render(value);
  expect(status()!.textContent).toContain("2 cells pasted");
  await act(async () => button("Undo").click());
  expect(value.cells).toBe(before);

  // One value goes into its cell like a typed one.
  await render(draft(before));
  await paste("7", { row: 2, field: "c0" });
  expect(value.cells).toEqual([["WT", "KO"], ["1", ""], ["7", ""]]);
  await render(value);
  expect(status()).toBeNull();

  // Text pasted into a cell being edited stays in that cell.
  const input = document.createElement("input");
  container.querySelector('[data-testid="research-table-grid"]')!.append(input);
  const inside = new Event("paste", { bubbles: true, cancelable: true }) as Event & { clipboardData: unknown };
  inside.clipboardData = { getData: () => "3" };
  await act(async () => { input.dispatchEvent(inside); });
  expect(inside.defaultPrevented).toBe(false);
  expect(value.cells).toEqual([["WT", "KO"], ["1", ""], ["7", ""]]);
});

it("replaces an untouched template with a paste, and clearing can be undone", async () => {
  await render(draft(template));
  await paste("Time\tWT\r\n0 h\t1\r\n");
  expect(value.cells).toEqual([["Time", "WT"], ["0 h", "1"]]);
  // Pasted on a placeholder cell below the header, the range is still the whole table.
  await render(draft(template));
  await paste("WT\tKO\r\n1\t2\r\n", { row: 2, field: "c1" });
  expect(value.cells).toEqual([["WT", "KO"], ["1", "2"]]);

  const typed = [["WT"], ["1"]];
  await render(draft(typed));
  await act(async () => button("Clear table").click());
  expect(value.cells).toEqual(template);
  await render(value);
  expect(status()!.textContent).toContain("Table cleared");
  await act(async () => button("Undo").click());
  expect(value.cells).toBe(typed);
});

it.each([["en", "column names"], ["zh", "列名"]] as const)(
  "explains numeric column names on paste in %s", async (locale, label) => {
    await render(draft([["A", "B"]]), locale);
    await paste("-1\t2e1\n4\t8\n");
    await render(value, locale);
    expect(value.cells).toEqual([["-1", "2e1"], ["4", "8"]]);
    expect(status()?.textContent).toContain(label);
    expect(researchTableSchema.parse({ cells: value.cells, table: null, refusal: null, notice: "numericHeader" }))
      .toHaveProperty("notice", "numericHeader");
  },
);

it("lets an untouched grid follow the table type and keeps typed values", async () => {
  await render(draft([["Group A", "Group B"], ["", ""]]));
  await act(async () => button("XY").click());
  expect(value.tableType).toBe("xy");
  expect(value.cells[0]).toEqual(["X", "Group A", "Group B"]);

  await render(draft([["WT", "KO"], ["1", "2"]], { replicates: "repeated_units", tableType: "grouped" }));
  await act(async () => button("Column").click());
  expect(value.cells).toEqual([["WT", "KO"], ["1", "2"]]);
  // The rows of a column table are its units, so one unit across rows is not offered.
  expect(value.replicates).toBe("experimental_units");
});

it("adds rows and columns and names its details for screen readers in Chinese", async () => {
  await render(draft([["WT"], ["1"]]), "zh");
  await act(async () => button("添加列").click());
  expect(value.cells).toEqual([["WT", ""], ["1", ""]]);
  await act(async () => button("添加行").click());
  expect(value.cells).toHaveLength(3);
  const tips = Array.from(container.querySelectorAll("button[aria-label]")).map((item) => item.getAttribute("aria-label"));
  expect(tips).toEqual(expect.arrayContaining(["关于表格类型", "关于重复列"]));
  expect(container.textContent).toContain("分组表");
});

it("knows when a table holds values below its header", () => {
  expect(tableHasValues([["WT", "KO"], ["", " "]])).toBe(false);
  expect(tableHasValues([["WT", "KO"], ["", "2"]])).toBe(true);
});

it("keeps the survival header contract when entering a Chinese table", async () => {
  await render(draft(template), "zh");
  await act(async () => button("生存表").click());
  expect(value.tableType).toBe("survival");
  expect(value.cells[0]).toEqual(["time", "event", "group"]);
  await render(value, "zh");
  expect(button("添加列")).toBeUndefined();
  expect(researchTableSchema.parse({
    cells: value.cells, table: { rows: [[0, 1, "A"], [2, 0, "A"]] }, refusal: null,
  }).table).toEqual({ rows: [[0, 1, "A"], [2, 0, "A"]] });
});

const survivalAxis = {
  scale: "linear", domain: [0, 1], ticks: [{ value: 0, label: "0" }, { value: 1, label: "1" }],
  title: "", niceRule: null, grid: false,
} as const;

function survivalPlan(): RenderPlan {
  return renderPlanSchema.parse({
    schemaVersion: 1, contract: "render-plan-v1", planHash: "a".repeat(64), disclosures: [],
    source: { kind: "survival", resultSha256: "b".repeat(64), algorithmVersion: "1" },
    geometry: { contract: "chart-render-v2", axis: "nice-1-2-5-v1", jitter: null, density: null,
      histogram: null, quantile: null, decimation: null },
    rendering: { pointRendering: "vector", rasterizePoints: false },
    panels: [{
      id: "A", title: "Survival", axes: { x: survivalAxis, y: survivalAxis, y2: null, z: null }, legend: [],
      marks: [
        { id: "curve", kind: "polyline", group: "Drug", color: "#4488aa", axis: "y",
          width: 1, lineStyle: "solid", markerSize: 0, x: [0, 1, 1], y: [1, 1, 0.4], decimation: null },
        { id: "censor", kind: "points", group: "Drug", color: "#4488aa", axis: "y",
          marker: "|", size: 7, opacity: 1, x: [1], y: [0.4], sourceRefs: [], decimation: null },
      ],
      riskTable: { title: "Number at risk", rows: [{ group: "Drug", color: "#4488aa", counts: [10, 6] }] },
    }],
  });
}

it("draws the service step coordinates and censor marker without recalculating", () => {
  const option = buildPlanOption({ plan: survivalPlan(), text: planText(false) });
  expect(option.series).toEqual(expect.arrayContaining([
    expect.objectContaining({ id: "curve", data: [[0, 1], [1, 1], [1, 0.4]] }),
    expect.objectContaining({ id: "censor", type: "scatter", symbol: "rect", data: [[1, 0.4]] }),
  ]));
});

it("shows the supplied risk counts and requests a fresh plan when the band changes", async () => {
  const preview = vi.spyOn(researchApi, "survivalChart").mockResolvedValue({ plan: survivalPlan(), logRank: null });
  const cells = [["time", "event", "group"], ["1", "1", "Drug"]];
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async () => root!.render(
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <ResearchSurvivalChart projectId="project-survival" cells={cells} disabled={false} />
    </NextIntlClientProvider>,
  ));
  const toggle = async (name: string) => {
    const label = [...container.querySelectorAll("label")].find((item) => item.textContent === name)!;
    await act(async () => label.querySelector("input")!.click());
  };
  await act(async () => button("Preview chart").click());
  expect(preview).toHaveBeenLastCalledWith("project-survival", { cells, locale: "en", confidenceBand: true });
  expect([...container.querySelectorAll("tbody td")].map((cell) => cell.textContent)).toEqual(["10", "6"]);
  await toggle("Show risk table in preview");
  expect(container.querySelector("table")).toBeNull();
  expect(preview).toHaveBeenCalledTimes(1);
  await toggle("95% log-log confidence band");
  expect(button("Download SVG")).toBeUndefined();
  await act(async () => button("Preview chart").click());
  expect(preview).toHaveBeenLastCalledWith("project-survival", { cells, locale: "en", confidenceBand: false });
});

it("keeps matching English and Chinese message keys and names the default interval", () => {
  const keys = (object: object): string[] => Object.entries(object).flatMap(([key, value]) =>
    typeof value === "object" && value !== null ? keys(value).map((child) => `${key}.${child}`) : [key]).sort();
  expect(keys(en)).toEqual(keys(zh));
  expect(en.researchTable.survivalMethodNote).toMatch(/log-log.*by default/);
  expect(zh.researchTable.survivalMethodNote).toMatch(/默认.*log-log/);
});

it("uses the existing grid for a count table and hides replicate settings", async () => {
  await render(draft(template));
  await act(async () => button("Counts").click());
  expect(value.tableType).toBe("contingency");
  expect(value.cells[0]).toEqual(["Outcome", "Group A", "Group B"]);
  await render(value);
  expect(container.textContent).not.toContain("Replicate columns");
  await paste("Outcome\tFirst\tSecond\r\nA\t26\t20\r\nB\t7\t28\r\n");
  expect(value.cells).toEqual([["Outcome", "First", "Second"], ["A", "26", "20"], ["B", "7", "28"]]);
});

it("requests each chart style from the server and hides a stale preview", async () => {
  const makeChart = vi.spyOn(researchApi, "countChart").mockResolvedValue({
    plan: { schemaVersion: 1, contract: "render-plan-v1", planHash: "abc", panels: [], disclosures: [],
      source: { kind: "contingency", resultSha256: "def", algorithmVersion: "1" },
      geometry: { contract: "chart-render-v2", axis: "nice-1-2-5-v1", jitter: null, density: null,
        histogram: null, quantile: null, decimation: null },
      rendering: { pointRendering: "vector", rasterizePoints: false } },
    analysis: { statistic: { value: 7.25 }, df: 1, p: 0.007, yatesApplied: true },
  });
  const cells = [["Outcome", "First", "Second"], ["A", "26", "20"], ["B", "7", "28"]];
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  const show = async (grid: string[][]) => act(async () => root!.render(
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <ResearchCountChart projectId="project-counts" cells={grid} disabled={false} />
    </NextIntlClientProvider>,
  ));
  await show(cells);
  await act(async () => button("Preview chart").click());
  expect(makeChart).toHaveBeenLastCalledWith("project-counts", { cells, locale: "en", style: "stacked" });
  expect(container.textContent).toContain("Pearson χ²(1) = 7.25");
  expect(container.textContent).toContain("Yates correction applied.");
  const dpiInput = container.querySelector<HTMLInputElement>('input[type="number"]')!;
  expect(dpiInput.value).toBe("600");
  const setDpi = async (dpi: string) => act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(dpiInput, dpi);
    dpiInput.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await setDpi("1201");
  expect(button("Download TIFF").disabled).toBe(true);
  expect(container.textContent).toContain(en.refusals["tiff-dpi"]);
  await setDpi("1200");
  const load = vi.spyOn(researchApi, "countChartArtifact").mockRejectedValueOnce({ code: "tiff-dpi" });
  await act(async () => button("Download TIFF").click());
  expect(load).toHaveBeenCalledWith("project-counts", { cells, locale: "en", style: "stacked" }, "tiff", 1200);
  expect(container.querySelector('[role="alert"]')?.textContent).toBe(en.refusals["tiff-dpi"]);

  const selector = container.querySelector('[role="combobox"]')!;
  await act(async () => { selector.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })); });
  const percent = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'))
    .find((option) => option.textContent === "100% stacked bars")!;
  await act(async () => percent.click());
  expect(button("Download SVG")).toBeUndefined();
  await act(async () => button("Preview chart").click());
  expect(makeChart).toHaveBeenLastCalledWith("project-counts", { cells, locale: "en", style: "percent_stacked" });
  expect(container.querySelector('[data-testid="count-chart-preview"]')?.textContent).toBe("100% stacked bars");
  await show([...cells, ["C", "3", "0"]]);
  expect(container.querySelector('[data-testid="count-chart-preview"]')).toBeNull();
});
