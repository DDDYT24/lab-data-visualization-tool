// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import plans from "../../../../contracts/fixtures/v25-research-plans.json";
import type { RenderPlan } from "@/domain/render-plan";
import type { ChartTrace, Traced } from "@/domain/research-charts";
import type { EditLabel } from "@/domain/edit-history";
import type { TableDraft } from "@/domain/table-draft";
import { researchChartApi } from "@/lib/api/research-chart-api";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { chartParts } from "./chart/chart-parts";
import { TraceNumbers } from "./chart/trace-numbers";
import { TracedPoints } from "./chart/traced-points";
import { useChartTrace, type ChartTracing } from "./chart/use-chart-trace";
import { movedCells, rangeOf, traceStore, type TraceStore } from "./shared/trace";
import { ResearchTableEntry } from "./table/research-table-entry";
import { tableFigureStore } from "./table/table-foot";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const plan = (plans as unknown as Record<string, RenderPlan>).bar_points!;
const ids = plan.panels[0]!.marks.flatMap((mark) => mark.kind === "points" ? mark.sourceRefs : []);
const [low, high] = plan.panels[0]!.axes.y.domain;
const drawn = chartParts(plan, { groups: plan.panels[0]!.axes.x.ticks.map(({ label }) => label.split("\n")[0]!), levels: [] },
  { width: 500, height: 440, plot: { left: 60, right: 480, top: 40, bottom: 380 }, textWidth: () => 50, pixel: (x, y) => [150 + 200 * x, 380 - 340 * (y - low) / (high - low)] });

const CELLS = [["A", "B"], ["1", "6"], ["2", "7"], ["3", ""], ["4", ""], ["5", ""]];
const mean = (label: string, column: number, last: number): Traced => ({ kind: "summary", marks: [`summary:${column}`], index: null, groups: [label], at: null, n: [last],
  statistic: "mean_sd", unit: "observation", estimate: 3, lower: 1.419, upper: 4.581, cells: [[0, column, 1, last]] });
/** What the server says of the table above: five values of A, two of B, and what is drawn over them. */
function answer(change: Partial<ChartTrace> = {}): ChartTrace {
  return {
    columns: ["A", "B"], excludedCells: [],
    cells: Object.fromEntries(ids.map((id, index) => [id, index < 5 ? [0, index + 1, 0] : [0, index - 4, 1]])),
    traced: [mean("A", 0, 5), mean("B", 1, 2), { kind: "comparison", marks: ["bracket:0"], index: null, groups: ["A", "B"], at: null, n: [5, 2], unit: "observation",
      statistic: null, level: 0.95, estimate: -3.5, lower: -6.1, upper: -0.9, p: 0.016, pText: "p = 0.0160", cells: [[0, 0, 1, 5], [0, 1, 1, 2]] }],
    ...change,
  };
}

let root: Root, container: HTMLDivElement, store: TraceStore, tracing: ChartTracing, now: TableDraft, steps: EditLabel[];
type FigureProps = { data: ChartTrace | null; compared?: ChartTrace | null; current?: boolean; saved?: string | null; sha?: string; part?: "summary" | "test" | "curve" };
function Figure({ data, compared = null, current = true, saved = null, sha = "one", part = "summary", language }: FigureProps & { language: "en" | "zh" }) {
  const found = useChartTrace({ trace: store, projectId: "p", saved, sha, draft: data, compared, current });
  // eslint-disable-next-line react-hooks/globals -- the test clicks through it as the canvas does
  tracing = found;
  return <><TracedPoints drawn={drawn} tracing={found} /><TraceNumbers part={{ kind: part }} tracing={found} language={language} current={current} compared={current && !compared} /></>;
}
function Table({ cells, excluded }: { cells: string[][]; excluded?: TableDraft["excluded"] }) {
  const [value, setValue] = useState<TableDraft>({ excluded, tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified", batchLabel: "", cells });
  const [figure] = useState(tableFigureStore);
  now = value;
  return <ResearchTableEntry value={value} figure={figure} trace={store} onChange={(next, label) => { steps.push(label); setValue(next); }} />;
}
const show = (props: FigureProps, cells = CELLS, locale: "en" | "zh" = "en") => act(async () => root.render(
  <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC"><Table cells={cells} /><Figure {...props} language={locale} /></NextIntlClientProvider>));

beforeEach(() => { steps = []; store = traceStore(); container = document.body.appendChild(document.createElement("div")); root = createRoot(container); });
afterEach(async () => { await act(async () => root.unmount()); container.remove(); vi.restoreAllMocks(); });

const cell = (name: string) => container.querySelector<HTMLElement>(`[data-id="${Number(name.slice(1)) - 1}"] [data-field="c${name.charCodeAt(0) - 65}"]`)!;
const marked = (how = "picked") => ["A", "B"].flatMap((letter) => [1, 2, 3, 4, 5, 6, 7].map((row) => letter + row))
  .filter((name) => cell(name)?.querySelector(`[data-traced=${how}]`));
const ringed = () => Number(container.querySelector<HTMLElement>('[data-testid="traced-points"]')?.dataset.count);
/** The observations whose points have a ring, by where the rings are. */
const rings = () => {
  const d = container.querySelector('[data-traced=picked] path')?.getAttribute("d") ?? "";
  return drawn.points().filter(({ at: [x, y] }) => d.includes(`M${x - 8},${y}a`)).map(({ id }) => id);
};
const mouse = (name: string, type: string, init: MouseEventInit = {}) => act(async () => { cell(name).dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, buttons: 1, ...init })); });
const key = (target: Element, name: string, init: KeyboardEventInit = {}) => act(async () => { target.dispatchEvent(new KeyboardEvent("keydown", { key: name, bubbles: true, cancelable: true, ...init })); });
const slider = () => container.querySelector<HTMLElement>('[role="slider"]')!;
const frames = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 40)); });

describe("from the figure to the table", () => {
  it("marks the cell of the point that is pointed at, and of the one that is clicked", async () => {
    await show({ data: answer() });
    await act(async () => tracing.point(ids[2]!));
    expect(marked("pointed")).toEqual(["A4"]);
    await act(async () => tracing.point(ids[6]!));
    expect(marked("pointed")).toEqual(["B3"]);
    await act(async () => { tracing.pick(ids[6]!); tracing.point(null); });
    expect(marked()).toEqual(["B3"]);
    expect(marked("pointed")).toEqual([]);
    expect(rings()).toEqual([ids[6]]);
    await act(async () => tracing.pick(null));
    expect(marked()).toEqual([]);
  });

  it("answers for a mean and a bracket with its numbers and its cells", async () => {
    await show({ data: answer() });
    const numbers = () => container.querySelector('[data-testid="trace-numbers"]')!.textContent;
    expect(container.querySelector('[data-testid="trace-numbers"] dl')).toBeNull();
    await act(async () => tracing.choose(tracing.entryOf({ mark: "summary:1", index: null })));
    expect(marked()).toEqual(["B2", "B3"]);
    expect(ringed()).toBe(0);
    for (const text of ["Mean ± SD3", "1.419 to 4.581", "n2", "B2:B3"]) expect(numbers()).toContain(text);
    await show({ data: answer(), part: "test" });
    await act(async () => tracing.choose(tracing.entryOf({ mark: "bracket:0", index: null })));
    expect(marked()).toEqual(["A2", "A3", "A4", "A5", "A6", "B2", "B3"]);
    for (const text of ["A − B", "−3.5 (95% CI −6.1 to −0.9)", "p0.0160", "n5 / 2", "A2:A6, B2:B3"]) expect(numbers()).toContain(text);
    await show({ data: answer(), part: "test" }, CELLS, "zh");
    for (const text of ["95% CI −6.1 至 −0.9", "单元格"]) expect(numbers()).toContain(text);
  });

  it("follows the same result when the chart is drawn again, and marks nothing meanwhile", async () => {
    await show({ data: answer() });
    await act(async () => tracing.choose(tracing.entryOf({ mark: "summary:0", index: null })));
    await show({ data: answer(), current: false });
    await act(async () => tracing.point(ids[0]!));
    expect(marked("pointed")).toEqual([]);
    expect(container.querySelector<HTMLElement>('[data-testid="trace-numbers"]')!.style.visibility || getComputedStyle(container.querySelector('[data-testid="trace-numbers"]')!).visibility).toBe("hidden");
    // A value was taken out of A, and B stands before it.
    await show({ data: answer({ traced: [{ ...mean("B", 1, 2), marks: ["summary:0"] }, { ...mean("A", 0, 4), marks: ["summary:1"] }] }) });
    expect(marked()).toEqual(["A2", "A3", "A4", "A5"]);
  });

  it("says what an n counts when that is not the values", async () => {
    const [, , comparison] = answer().traced;
    const numbers = () => container.querySelector('[data-testid="trace-numbers"]')!.textContent;
    await show({ data: answer({ traced: [{ ...comparison!, unit: "experimental_unit", n: [3, 2] } as Traced] }), part: "test" });
    await act(async () => tracing.choose(tracing.entryOf({ mark: "bracket:0", index: null })));
    expect(numbers()).toContain("n (experimental units)3 / 2");
    await show({ data: answer({ traced: [{ ...comparison!, unit: "experimental_unit", n: [3, 2] } as Traced] }), part: "test" }, CELLS, "zh");
    expect(numbers()).toContain("n（实验单位）3 / 2");
  });

  it("shows no cells of an old comparison while the next is computed", async () => {
    await show({ data: answer(), part: "test" });
    await act(async () => tracing.choose(tracing.entryOf({ mark: "bracket:0", index: null })));
    const before = answer(), waits = answer({ traced: before.traced.slice(0, 2) });
    await show({ data: waits, compared: before, part: "test" });
    expect(marked()).toEqual([]);
    // Nor when it is chosen only now, from the list of the comparisons.
    await act(async () => { tracing.choose(null); });
    await act(async () => tracing.choose(tracing.entryOf({ mark: "bracket:0", index: null })));
    expect(marked()).toEqual([]);
    await show({ data: answer({ traced: [...waits.traced, { ...before.traced[2]!, cells: [[0, 0, 1, 4], [0, 1, 1, 2]] }] }), part: "test" });
    expect(marked()).toEqual(["A2", "A3", "A4", "A5", "B2", "B3"]);
    // One that is not made any more leaves no marks.
    await show({ data: waits, part: "test" });
    expect(marked()).toEqual([]);
  });

  it("answers for what compares two curves with the curves, and hides it until it is computed", async () => {
    const between: Traced = { kind: "comparison", marks: ["xy-fit:0", "xy-fit:1"], index: null, groups: ["A", "B"], at: null, n: [5, 2], unit: "observation",
      statistic: "ec50_ratio", level: 0.95, estimate: 2, lower: 1.5, upper: 2.5, p: 0.004, pText: "p = 0.0040", cells: [[0, 0, 1, 5], [0, 1, 1, 2]] };
    const numbers = () => container.querySelector<HTMLElement>('[data-testid="trace-numbers"]')!;
    const data = answer({ traced: [between] });
    await show({ data, part: "curve" });
    await act(async () => tracing.choose(tracing.entries[0]!));
    for (const text of ["EC50 ratio", "2 (95% CI 1.5 to 2.5)", "p0.0040"]) expect(numbers().textContent).toContain(text);
    expect(getComputedStyle(numbers()).visibility).not.toBe("hidden");
    await show({ data: answer({ traced: [] }), compared: data, part: "curve" });
    expect(getComputedStyle(numbers()).visibility).toBe("hidden");
  });

  it("asks once for the cells of a saved chart, and not for those of the draft it was", async () => {
    const asked = vi.spyOn(researchChartApi, "trace").mockResolvedValue(answer());
    await show({ data: answer(), sha: "saved" });
    await show({ data: null, saved: "chart", sha: "saved" });
    await act(async () => tracing.pick(ids[0]!));
    expect(marked()).toEqual(["A2"]);
    expect(asked).not.toHaveBeenCalled();
    await show({ data: null, saved: "other", sha: "other" });
    await act(async () => { tracing.pick(ids[1]!); tracing.point(ids[2]!); tracing.pick(ids[3]!); });
    expect(marked()).toEqual(["A5"]);
    expect(asked).toHaveBeenCalledExactlyOnceWith("p", "other");
  });

  it("goes from point to point by the keys, on to the cell, and lets go", async () => {
    await show({ data: answer() });
    expect(slider().tabIndex).toBe(0);
    expect(slider().getAttribute("aria-label")).toBe("Points of the figure");
    expect(slider().getAttribute("aria-valuemax")).toBe("7");
    await key(slider(), "ArrowRight");
    expect(marked()).toEqual(["A3"]);
    expect(slider().getAttribute("aria-valuetext")).toMatch(/, A3$/);
    await key(slider(), "End");
    expect(marked()).toEqual(["B3"]);
    await key(slider(), "ArrowRight");
    expect(slider().getAttribute("aria-valuenow")).toBe("7");
    await key(slider(), "Enter");
    await frames();
    expect(document.activeElement).toBe(cell("B3"));
    await key(slider(), "Home");
    await key(slider(), "Escape");
    expect(marked()).toEqual([]);
    expect(marked("pointed")).toEqual(["A2"]);
    // No key keeps the focus here.
    const tab = new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true });
    slider().dispatchEvent(tab);
    expect(tab.defaultPrevented).toBe(false);
  });
});

it("marks one point and one cell at every key, also where the figure is reached with a cell marked", async () => {
  await show({ data: answer() });
  await mouse("A4", "mousedown");
  await act(async () => slider().focus());
  for (const [name, cellName] of [["ArrowRight", "A5"], ["ArrowRight", "A6"], ["ArrowLeft", "A5"], ["End", "B3"], ["Home", "A2"]] as const) {
    await key(slider(), name);
    expect([marked(), marked("pointed").filter((one) => one !== cellName)]).toEqual([[cellName], []]);
    expect(rings()).toHaveLength(1);
  }
});

describe("a range of the table and the clipboard", () => {
  const copy = async (name: string) => {
    const pressed = new KeyboardEvent("keydown", { key: "c", ctrlKey: true, bubbles: true, cancelable: true });
    const reached = vi.fn();
    container.querySelector(".MuiDataGrid-root")!.addEventListener("keydown", reached, { once: true });
    const written: Record<string, string> = {};
    const event = Object.assign(new Event("copy", { bubbles: true, cancelable: true }), { clipboardData: { setData: (type: string, text: string) => { written[type] = text; } } });
    await act(async () => { cell(name).dispatchEvent(pressed); cell(name).dispatchEvent(event); });
    return { written, own: event.defaultPrevented, grid: reached.mock.calls.length > 0, stopped: pressed.defaultPrevented };
  };
  const range = async (from: string, to: string) => { await mouse(from, "mousedown"); await act(async () => cell(from).focus()); await mouse(to, "mouseover"); };

  it("copies the values as they were typed, and leaves one cell to the grid", async () => {
    await show({ data: null }, [["A", "B"], ["1.50", "a\tb"], ["", 'say "x"']]);
    await range("A1", "B3");
    expect(await copy("A1")).toEqual({ written: { "text/plain": 'A\tB\n1.50\t"a\tb"\n\t"say ""x"""' }, own: true, grid: false, stopped: false });
    await mouse("A2", "mousedown");
    expect(await copy("A2")).toMatchObject({ written: {}, own: false, grid: true });
  });

  it("leaves a cell that is edited to the browser", async () => {
    await show({ data: null });
    await range("A2", "B3");
    await act(async () => cell("A2").dispatchEvent(new MouseEvent("dblclick", { bubbles: true })));
    const input = cell("A2").querySelector("input")!;
    const event = Object.assign(new Event("copy", { bubbles: true, cancelable: true }), { clipboardData: { setData: vi.fn() } });
    await act(async () => { input.dispatchEvent(event); });
    expect(event.defaultPrevented).toBe(false);
    await key(input, "Delete");
    expect(steps).toEqual([]);
  });

  it("empties the range by Delete in one step, and the exclusions go with their values", async () => {
    await act(async () => root.render(<NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <Table cells={CELLS} excluded={[{ row: 2, column: 0, reason: "x" }, { row: 4, column: 0, reason: "y" }] as never} /></NextIntlClientProvider>));
    await range("A2", "B3");
    await key(cell("A2"), "Delete");
    expect(now.cells).toEqual([["A", "B"], ["", ""], ["", ""], ["3", ""], ["4", ""], ["5", ""]]);
    expect(now.excluded?.map(({ row }) => row)).toEqual([4]);
    expect(steps).toEqual([{ key: "clearRange", on: "A2:B3" }]);
    // Empty cells give no step.
    await key(cell("A2"), "Delete");
    expect(steps).toHaveLength(1);
    expect(en.editHistory.step.clearRange && zh.editHistory.step.clearRange).toBeTruthy();
  });
});

describe("from the table to the figure", () => {
  it("rings the point of a cell, and those of a range dragged or reached with Shift", async () => {
    await show({ data: answer() });
    await mouse("A3", "mousedown");
    expect([marked(), rings()]).toEqual([["A3"], [ids[1]]]);
    await mouse("A4", "mouseover");
    await mouse("B4", "mouseover");
    expect(marked()).toEqual(["A3", "A4", "B3", "B4"]);
    expect(rings()).toEqual([ids[1], ids[2], ids[6]]);
    expect(container.querySelector("[role=status]:not([data-testid])")!.textContent).toBe("3 points marked in the figure");
    await mouse("A6", "mouseover", { buttons: 0 });
    expect(ringed()).toBe(3);
    await mouse("A2", "mousedown");
    await mouse("A6", "mousedown", { shiftKey: true });
    expect(rings()).toEqual(ids.slice(0, 5));
    // The header and an empty cell have no point.
    await mouse("A1", "mousedown");
    expect([marked(), ringed()]).toEqual([["A1"], 0]);
  });

  it("follows the focus and Shift with the arrow keys", async () => {
    await show({ data: answer() });
    await act(async () => cell("A2").focus());
    expect(rings()).toEqual([ids[0]]);
    await key(cell("A2"), "ArrowDown", { shiftKey: true });
    await key(cell("A2"), "ArrowRight", { shiftKey: true });
    expect(marked()).toEqual(["A2", "A3", "B2", "B3"]);
    expect(rings()).toEqual([ids[0], ids[1], ids[5], ids[6]]);
    expect(document.activeElement).toBe(cell("A2"));
    await key(cell("A2"), "ArrowUp", { shiftKey: true });
    expect(marked()).toEqual(["A2", "B2"]);
    await key(cell("A2"), "Escape");
    expect([marked(), ringed()]).toEqual([[], 0]);
  });

  it("has no ring for an excluded value and the right one for its neighbours", async () => {
    const { [ids[1]!]: left, ...cells } = answer().cells;
    expect(left).toEqual([0, 2, 0]);
    await show({ data: answer({ cells }) });
    await mouse("A3", "mousedown");
    expect(ringed()).toBe(0);
    await mouse("A4", "mousedown");
    expect(rings()).toEqual([ids[2]]);
  });

  it("keeps the mark on its value when that is edited or a row is inserted above it", async () => {
    await show({ data: answer() });
    await act(async () => tracing.pick(ids[2]!));
    expect(marked()).toEqual(["A4"]);
    // After an edit the server names every observation anew.
    const renamed = (row: (row: number) => number) => ({ cells: Object.fromEntries(ids.map((id, index) => [ids[(index + 1) % ids.length]!,
      index < 5 ? [0, row(index + 1), 0] : [0, row(index - 4), 1]])) }) as Partial<ChartTrace>;
    await show({ data: answer(renamed((row) => row)) });
    expect(marked()).toEqual(["A4"]);
    expect(rings()).toEqual([ids[3]]);

    await act(async () => container.querySelector<HTMLElement>('[data-id="2"] [data-field="row"] button')!.click());
    await act(async () => Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find((item) => item.textContent === en.researchTable.insertRowAbove)!.click());
    expect(now.cells[4]).toEqual(["3", ""]);
    expect(marked()).toEqual(["A5"]);
    await show({ data: answer(renamed((row) => row + Number(row >= 2))) });
    expect(rings()).toEqual([ids[3]]);
  });

  it("lets go when rows come in a way that does not say where", async () => {
    await show({ data: answer() });
    await mouse("A3", "mousedown");
    await act(async () => Array.from(container.querySelectorAll("button")).find((item) => item.textContent === en.researchTable.addRow)!.click());
    expect(marked()).toEqual([]);
  });
});

it("moves stretches of cells with their rows", () => {
  expect(rangeOf({ row: 4, column: 2 }, { row: 1, column: 1 })).toEqual([[1, 1, 4], [2, 1, 4]]);
  expect(movedCells([[0, 2, 4], [1, 5, 5]], 3, 1)).toEqual([[0, 2, 5], [1, 6, 6]]);
  expect(movedCells([[0, 2, 4], [1, 3, 3], [2, 1, 2]], 3, -1)).toEqual([[0, 2, 3], [2, 1, 2]]);
});
