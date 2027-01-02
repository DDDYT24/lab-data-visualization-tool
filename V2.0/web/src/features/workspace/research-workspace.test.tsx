// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DesktopSession, forgetDesktopProject } from "@/components/layout/desktop-session";
import type { EditLabel } from "@/domain/edit-history";
import { PASTED_TABLE, researchTableSchema, sourceCell, type PreparationPlan, type PrismTable, type ResearchView, type TableOptions } from "@/domain/research-preparation";
import { researchApi } from "@/lib/api/research-api";
import { labvizApi, LabVizApiError } from "@/lib/api/labviz-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { forgetHandoff, handedOver, handOver, markPasted } from "@/lib/handoff";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { WithBar } from "./shared/bar-fixture";
import { drawnChart } from "./chart/drawn-chart-fixture";
import { clipboardCells, countsLeft, newTableDraft, moveMarks, pasteInto, sameAfterPaste, struckCells, tableHasValues, type TableDraft } from "@/domain/table-draft";
import { useWorkspaceStore } from "@/lib/workspace-store";
import { traceStore } from "./shared/trace";
import { tableFigureStore } from "./table/table-foot";
import { ResearchTableEntry } from "./table/research-table-entry";
import { ResearchWorkspace } from "./research-workspace";

vi.mock("@/components/common/render-plan-chart", () => ({
  RenderPlanChart: ({ label }: { label: string }) => <div data-testid="count-chart-preview">{label}</div>,
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root | undefined;
let container: HTMLDivElement;
let value: TableDraft;
let edited: EditLabel | undefined;
let workspaceQueries: QueryClient | undefined;

const draft = (cells: string[][], extra: Partial<Omit<TableDraft, "struck"> & TableOptions> = {}): Omit<TableDraft, "struck"> & TableOptions => ({
  tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
  batchLabel: "Pasted table", cells, ...extra,
});
const template = [["Group A", "Group B"], ...Array.from({ length: 5 }, () => ["", ""])];

const figure = tableFigureStore();
const trace = traceStore();

async function render(next: TableDraft, locale: "en" | "zh" = "en", disabled = false) {
  value = next;
  if (!root) {
    container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  }
  await act(async () => root!.render(
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <ResearchTableEntry value={value} disabled={disabled} figure={figure} trace={trace} onChange={(changed, label) => { value = changed; edited = label; }} />
    </NextIntlClientProvider>,
  ));
  await openSetup();
}
const button = (name: string) => Array.from(document.querySelectorAll("button")).find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name)!;
/** The choices around the table stand in a fold, which is closed once the table has values. */
async function openSetup() {
  const fold = container.querySelector<HTMLElement>('[data-testid="table-setup"]');
  if (fold?.getAttribute("aria-expanded") === "false") await act(async () => fold.click());
}
const details = () => document.querySelector(`[role="dialog"][aria-label="${en.researchTable.details}"], [role="dialog"][aria-label="${zh.researchTable.details}"]`);
async function openDetails() {
  if (!details()) await act(async () => (button("Project details") ?? button("项目详情")).click());
}
async function closeDetails() {
  if (!details()) return;
  await act(async () => (button("Close details") ?? button("关闭详情")).click());
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
    expect(details()).toBeNull();
  });
}
/** Whether something on the screen is not saved, as the bar says it. */
const unsaved = () => container.querySelector('[data-testid="research-status"]')!.textContent !== "Saved state";
const status = () => container.querySelector('[data-testid="research-table-status"]');

const emptyView: ResearchView = {
  schemaVersion: 1, supported: true, revisionId: null, canUndo: false, canRedo: false, data: null,
};

async function renderWorkspace(locale: "en" | "zh" = "en", view = emptyView, charts: object[] = []) {
  workspaceQueries = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  vi.spyOn(labvizApi, "listProjects").mockResolvedValue({ apiVersion: "v1", projects: [] });
  vi.spyOn(researchApi, "get").mockResolvedValue(view);
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts } as never);
  vi.spyOn(researchChartApi, "draft").mockImplementation(async (...[, , , , input]) => drawnChart(input));
  // The screen around the workspace has opened the project, one with a file.
  useWorkspaceStore.setState({ projectId: "empty-project", loadStatus: "ready" });
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async () => root!.render(
    <QueryClientProvider client={workspaceQueries!}>
      <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
        <DesktopSession localRuntime={!!window.labvizDesktop}><WithBar><ResearchWorkspace projectId="empty-project" /></WithBar></DesktopSession>
      </NextIntlClientProvider>
    </QueryClientProvider>,
  ));
  await openSetup();
}

it.each([
  ["en", "Table", "Counts", "Discard preparation draft", "Discard draft", "Keep editing",
    "Unsaved table cells and preparation changes", "Outcome\tFirst\tSecond\nAlive\t2\t3\nDead\t1\t2", "Alive"],
  ["zh", "表格", "生存表", "放弃数据准备草稿", "放弃草稿", "继续编辑",
    "未保存的表格单元格和数据准备修改", "time\tevent\tgroup\n2\t1\tControl\n3\t0\tDrug", "Control"],
] as const)("confirms before discarding edited chart tables in %s", async (locale, grid, type, discard, confirm, cancel, loss, cells, edited) => {
  await renderWorkspace(locale);
  await act(async () => button(grid).click());
  await act(async () => button(type).click());
  await paste(cells);
  expect(container.querySelector('[data-testid="research-table-grid"]')?.textContent).toContain(edited);
  await openDetails();
  await act(async () => button(discard).click());
  const dialog = document.querySelector('[role="dialog"][aria-labelledby="discard-research-title"]');
  expect(dialog).not.toBeNull();
  expect(dialog!.textContent).toContain(loss);
  const dialogButton = (name: string) => Array.from(document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'))
    .find((item) => item.textContent === name)!;
  await act(async () => dialogButton(cancel).click());
  expect(container.querySelector('[data-testid="research-table-grid"]')?.textContent).toContain(edited);
  await act(async () => button(discard).click());
  await act(async () => dialogButton(confirm).click());
  expect(container.querySelector('[data-testid="research-table-grid"]')?.textContent).not.toContain(edited);
  await openDetails();
  expect(button(discard)).toBeUndefined();
});

it.each([
  ["en", "Preparation steps and explicit pairing", "No preparation steps yet."],
  ["zh", "数据准备步骤与显式配对", "尚未添加数据准备步骤。"],
] as const)("describes an empty preparation list without JSON in %s", async (locale, section, empty) => {
  await renderWorkspace(locale);
  await openDetails();
  await act(async () => button(section).click());
  expect(details()!.querySelector("pre")).toBeNull();
  expect(details()!.textContent).not.toContain('"steps":');
  expect(details()!.textContent).toContain(empty);
});

/** A project whose current data were pasted as a table. */
const measured = (): ResearchView => ({
  ...emptyView, revisionId: "saved-revision", measurementsId: "saved-revision", tables: [], data: {
    schemaVersion: 1, revisionId: "saved-revision", supported: true,
    sources: [{ id: "saved-table", name: PASTED_TABLE, sha256: "a".repeat(64), bytes: 25 }],
    columns: ["Control", "Treated"],
    plan: { mapping: { value: "value" }, steps: [], analysisUnit: "experimental_unit", validatePairs: false, pairTimes: [], exclusions: [] },
    observations: [], samples: [], history: [],
    displayedObservations: 0, displayedSamples: 0, previewSampled: true,
    summary: { independentUnits: 2, knownIndependentUnits: 2, samples: 2, observations: 2,
      states: { observed: 2 }, excluded: 0, includedObserved: 2, unknownIdentity: 0,
      analysisUnit: "experimental_unit", withheldReasons: [], mean: 7.75, analysisN: 2, pairDeltas: [], pairDirection: [] },
  },
});

async function chartCanBeSaved() {
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    expect(container.querySelector('[data-testid="research-charts"]')!.closest("[hidden]")).toBeNull();
    expect(button("Save chart")?.disabled).toBe(false);
  });
}

it("shows neither files nor a table until the project has answered", async () => {
  let answer!: (view: ResearchView) => void;
  const waiting = new Promise<ResearchView>((resolve) => { answer = resolve; });
  vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft([["Control", "Treated"], ["7.25", "8.25"]]) });
  await renderWorkspace("en", waiting as never);
  const grid = () => container.querySelector('[data-testid="research-table-grid"]');
  expect(container.textContent).not.toContain("Choose research files");
  expect(grid()).toBeNull();
  await act(async () => { answer(measured()); await waiting; });
  await vi.waitFor(() => expect(grid()?.textContent).toContain("7.25"));
  expect(container.textContent).not.toContain("Choose research files");
});

it("opens a project whose table a later version saved, and goes back and forth past it", async () => {
  const refused = new LabVizApiError("Saved by a later version.", 422, "later-version", {});
  const saved = draft([["Control", "Treated"], ["7.25", "8.25"]]);
  const read = vi.spyOn(researchApi, "savedTable").mockRejectedValue(refused);
  const later = { ...measured(), canUndo: true };
  await renderWorkspace("en", later);
  const grid = () => container.querySelector('[data-testid="research-table-grid"]')?.textContent;
  const told = () => container.querySelector('[data-testid="later-tables"]')?.textContent;
  await vi.waitFor(() => expect(told()).toContain("1 table"));
  expect(grid()).toBeUndefined();
  expect(container.textContent).not.toContain("Reload saved status");
  // The history leads out of it, and back to it.
  read.mockResolvedValue({ table: saved });
  const history = vi.spyOn(researchApi, "history").mockResolvedValue({ ...measured(), revisionId: "earlier", canRedo: true });
  await openDetails();
  await act(async () => button("Undo research change").click());
  expect(grid()).toContain("7.25");
  expect(told()).toBeUndefined();
  read.mockRejectedValue(refused);
  history.mockResolvedValue(later);
  await openDetails();
  await act(async () => button("Redo").click());
  expect(history).toHaveBeenLastCalledWith("empty-project", "redo", "earlier");
  expect(told()).toContain("1 table");
  expect(container.textContent).not.toContain("Reload saved status");
});

it("keeps an applied table and its charts while a count draft is open", async () => {
  const saved = draft([["Control", "Treated"], ["7.25", "8.25"]]);
  const reopen = vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: saved });
  const view = measured();
  view.data!.summary.withheldReasons = ["identity"] as never;
  await renderWorkspace("en", view);
  const grid = () => container.querySelector('[data-testid="research-table-grid"]')?.textContent;
  expect(reopen).toHaveBeenCalledWith("empty-project", "saved-revision");
  expect(grid()).toContain("7.25");
  expect(container.querySelector('[data-testid="data-finding"]')).not.toBeNull();
  await act(async () => button("Counts").click());
  // Counts have no summary that could be kept back.
  expect(container.querySelector('[data-testid="data-finding"]')).toBeNull();
  await paste("Outcome\tFirst\tSecond\nAlive\t2\t3\nDead\t1\t2");
  expect(grid()).toContain("Alive");
  // The place of the figure is the count chart's meanwhile. Its module is loaded on demand.
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    expect(container.querySelector('[data-testid="research-charts"]')).not.toBeNull();
  });
  expect(container.querySelector('[data-testid="research-charts"]')!.closest("[hidden]")).not.toBeNull();
  await openDetails();
  await act(async () => button("Discard preparation draft").click());
  const discard = Array.from(document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'))
    .find((item) => item.textContent === "Discard draft")!;
  await act(async () => discard.click());
  expect(grid()).toContain("7.25");
  expect(grid()).not.toContain("Alive");
  await chartCanBeSaved();
});

it.each([
  { kind: "contingency", type: "Counts", tab: "Counts table", cells: [["Outcome", "First", "Second"], ["Alive", "2", "3"], ["Dead", "1", "2"]] },
  { kind: "survival", type: "Survival", tab: "Survival table", cells: [["time", "event", "group"], ["2", "1", "Control"], ["3", "0", "Drug"]] },
] as const)("saves a $kind table beside the applied data and opens both again", async ({ kind, type, tab, cells: sourceCells }) => {
  const cells = sourceCells.map((row) => [...row]);
  const tables = { "saved-revision": draft([["Control", "Treated"], ["7.25", "8.25"]]),
    "saved-table": { ...draft(cells, { tableType: kind }), struck: [[1, 0]] } } as Record<string, object>;
  const reopen = vi.spyOn(researchApi, "savedTable").mockImplementation(async (_, revision) => ({ table: tables[revision]! }) as never);
  const view = measured();
  const plan = { mapping: { value: "column_1" }, steps: [{ kind: "chart_table", tableType: kind, headers: cells[0], replicates: "experimental_units" }], analysisUnit: "experimental_unit" as const, validatePairs: false, pairTimes: [], exclusions: [] };
  vi.spyOn(researchApi, "table").mockResolvedValue(researchTableSchema.parse({ cells, refusal: null,
    table: kind === "survival" ? { rows: [] } : { groups: [], outcomes: [], counts: [] }, source: { name: PASTED_TABLE, text: "", plan } }));
  vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "grid-preview", expectedRevision: "saved-revision", data: view.data! });
  const apply = vi.spyOn(researchApi, "apply").mockResolvedValue({ ...view, tables: [{ tableType: kind, revisionId: "saved-table" }] });
  await renderWorkspace("en", view);
  const grid = () => container.querySelector('[data-testid="research-table-grid"]')?.textContent;
  expect(button(tab)).toBeUndefined();
  await act(async () => button(type).click());
  await paste(cells.map((row) => row.join("\t")).join("\n"));
  await act(async () => button("Save table").click());
  expect(document.querySelector('[role="dialog"]')).toBeNull();
  expect(apply).toHaveBeenCalledWith("empty-project", "grid-preview", "saved-revision");
  expect(reopen).toHaveBeenLastCalledWith("empty-project", "saved-table");
  expect(button(tab).getAttribute("aria-pressed")).toBe("true");
  expect(button("Save table").disabled).toBe(true);

  // The measurements are still data a chart is made from.
  await act(async () => button("Measurements").click());
  expect(grid()).toContain("7.25");
  await chartCanBeSaved();
  await act(async () => button(tab).click());
  expect(grid()).toContain(cells[1]![kind === "contingency" ? 0 : 2]);

  // A draft is not left without a word.
  const dialogButton = (name: string) => Array.from(document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'))
    .find((item) => item.textContent === name);
  await paste(cells.slice(0, 2).map((row) => row.join("\t")).join("\n") + "\n9\t9\t9");
  await act(async () => button("Measurements").click());
  expect(grid()).toContain("9");
  await act(async () => dialogButton("Discard draft")!.click());
  expect(grid()).toContain("7.25");
});

it("says a finding that keeps the summary back in one line, which leads to the details", async () => {
  const view = measured();
  view.data!.summary.withheldReasons = ["identity"] as never;
  await renderWorkspace("en", view);
  const finding = container.querySelector('[data-testid="data-finding"]')!;
  expect(finding.textContent).toContain("A finding in the data keeps the summary from being computed.");
  expect(details()).toBeNull();
  await act(async () => Array.from(finding.querySelectorAll("button")).find((item) => item.textContent === "Open details")!.click());
  // What had tabs and folds of its own on the page: findings, steps and revisions.
  expect(details()!.querySelector('[data-testid="research-quality"], [aria-label="Research observations"]')).not.toBeNull();
  for (const name of ["Discard preparation draft", "Undo research change", "Preview preparation"])
    expect(Array.from(details()!.querySelectorAll("button"), (item) => item.textContent), name).toEqual(name === "Discard preparation draft" ? expect.not.arrayContaining([name]) : expect.arrayContaining([name]));
  await closeDetails();
});

it("folds what is chosen once into one line when a table is pasted, and opens it again", async () => {
  await render(draft([["", ""], ["", ""]], { replicates: "experimental_units", valueTitle: "Tumour volume", unit: "mm3" } as never));
  const fold = () => container.querySelector<HTMLElement>('[data-testid="table-setup"]')!;
  expect(fold().getAttribute("aria-expanded")).toBe("true");
  await paste("Control\tDrug\n1\t2", { row: 0, field: "c0" });
  await render(value);
  expect(fold().textContent).toContain("Column");
  expect(fold().textContent).toContain("mm3");
});

it("makes the measurements current again where 2.6 saved a table over them", async () => {
  const survival = draft([["time", "event", "group"], ["2", "1", "Drug"]], { tableType: "survival" });
  vi.spyOn(researchApi, "savedTable").mockImplementation(async (_, revision) => ({
    table: revision === "saved-revision" ? draft([["Control", "Treated"], ["7.25", "8.25"]]) : survival }) as never);
  const tables = [{ tableType: "survival" as const, revisionId: "second" }];
  const over = (revisionId: string) => ({ ...measured(), revisionId, tables });
  const history = vi.spyOn(researchApi, "history").mockResolvedValueOnce(over("first")).mockResolvedValueOnce({ ...measured(), tables });
  await renderWorkspace("en", over("second"));
  const grid = () => container.querySelector('[data-testid="research-table-grid"]')?.textContent;
  expect(grid()).toContain("Drug");
  expect(button("Survival table").getAttribute("aria-pressed")).toBe("true");
  await act(async () => button("Measurements").click());
  expect(history.mock.calls).toEqual([["empty-project", "undo", "second"], ["empty-project", "undo", "first"]]);
  expect(grid()).toContain("7.25");
});

it.each([
  { kind: "contingency", type: "Counts", cells: [["Outcome", "First", "Second"], ["Alive", "2", "3"], ["Dead", "1", "2"]] },
  { kind: "survival", type: "Survival", cells: [["time", "event", "group"], ["2", "1", "Control"], ["3", "0", "Drug"]] },
] as const)("saves and reopens the $kind grid", async ({ kind, type, cells: sourceCells }) => {
  const cells = sourceCells.map((row) => [...row]);
  const plan = {
    mapping: { value: "column_1" },
    steps: [{ kind: "chart_table", tableType: kind, headers: cells[0], replicates: "experimental_units" }],
    analysisUnit: "observation" as const, validatePairs: false, pairTimes: [], exclusions: [],
  };
  const saved = draft(cells, { tableType: kind });
  const data: NonNullable<ResearchView["data"]> = {
    schemaVersion: 1, supported: true, revisionId: "saved-chart-table",
    sources: [{ id: "table", name: PASTED_TABLE, sha256: "a".repeat(64), bytes: 44 }],
    columns: ["column_1", "column_2", "column_3"], plan, history: [], samples: [], observations: [],
    displayedObservations: 0, displayedSamples: 0, previewSampled: false,
    summary: { independentUnits: 0, knownIndependentUnits: 0, samples: 0, observations: 0, states: {},
      excluded: 0, includedObserved: 0, unknownIdentity: 0, analysisUnit: "observation",
      withheldReasons: [], mean: null, analysisN: null, pairDeltas: [], pairDirection: [] },
  };
  const view = { ...emptyView, data, revisionId: data.revisionId };
  const tableResponse = researchTableSchema.parse({
    cells, refusal: null,
    table: kind === "contingency" ? { groups: ["First", "Second"], outcomes: ["Alive", "Dead"], counts: [[2, 1], [3, 2]] }
      : { rows: [[2, 1, "Control"], [3, 0, "Drug"]] },
    source: { name: PASTED_TABLE, text: "column_1\tcolumn_2\tcolumn_3\n", plan },
  });
  const table = vi.spyOn(researchApi, "table").mockResolvedValue(tableResponse);
  const stage = vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "grid-preview", expectedRevision: null, data });
  const apply = vi.spyOn(researchApi, "apply").mockResolvedValue(view);
  const reopen = vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: saved });
  await renderWorkspace();
  await act(async () => button("Table").click());
  await act(async () => button(type).click());
  await paste(cells.map((row) => row.join("\t")).join("\n"));
  expect(button("Save table")).toBeDefined();
  await act(async () => button("Save table").click());
  expect(table).toHaveBeenCalledWith("empty-project", expect.objectContaining({ tableType: kind }), cells);
  expect(stage).toHaveBeenCalledWith("empty-project", tableResponse.source?.plan, [expect.any(File)],
    null, expect.any(AbortSignal), "Pasted table");
  expect(apply).toHaveBeenCalledWith("empty-project", "grid-preview", null);
  expect(unsaved()).toBe(false);
  await act(async () => root!.unmount());
  container.remove();
  workspaceQueries?.clear();
  reopen.mockClear();
  await renderWorkspace("en", view);
  expect(reopen).toHaveBeenCalledWith("empty-project", "saved-chart-table");
  await openSetup();
  expect(button(type).getAttribute("aria-pressed")).toBe("true");
  const grid = container.querySelector('[data-testid="research-table-grid"]');
  expect(grid?.textContent).toContain(cells[1]![kind === "contingency" ? 0 : 2]);
  expect(button("Save table").disabled).toBe(true);
});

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
  workspaceQueries?.clear(); workspaceQueries = undefined;
  root = undefined; container?.remove();
  forgetDesktopProject("empty-project");
  vi.restoreAllMocks();
});

it("reads a spreadsheet range from the clipboard, quoted cells included", () => {
  expect(clipboardCells("WT\tKO\r\n1\t\r\n")).toEqual([["WT", "KO"], ["1", ""]]);
  expect(clipboardCells('"a\tb"\t"two\nlines"\t"say ""hi"""\n3\t4\t5')).toEqual([["a\tb", "two\nlines", 'say "hi"'], ["3", "4", "5"]]);
  expect(clipboardCells("7")).toEqual([["7"]]);
  expect(pasteInto([["WT"], ["1"]], [["5"], ["6"]], 1, 1)).toEqual([["WT", ""], ["1", "5"], ["", "6"]]);
});

it("writes a paste from the focused cell", async () => {
  const before = [["WT", "KO"], ["1", ""], ["", ""]];
  await render(draft(before));
  const event = await paste("5\r\n6\r\n", { row: 1, field: "c1" });
  expect(event.defaultPrevented).toBe(true);
  expect(value.cells).toEqual([["WT", "KO"], ["1", "5"], ["", "6"]]);

  await render(value);
  expect(status()!.textContent).toContain("2 cells pasted");
  expect(edited).toEqual({ key: "paste", on: "B2" });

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

it("writes a range that Excel took long to read only into the table it was pasted on", async () => {
  Object.assign(window, { labvizDesktopTransport: { url: "http://127.0.0.1:51234/preferences", token: "test-only" } });
  let tell: (answer: unknown) => void = () => {};
  vi.stubGlobal("fetch", vi.fn(() => new Promise((resolve) => { tell = resolve; })));
  const answer = () => act(async () => { tell({ ok: true, json: async () => ({ numbers: [[0, 0, "5.0123"], [1, 0, "6"]] }) }); });
  try {
    const table = draft([["WT", "KO"], ["1", ""], ["", ""]]);
    await render(table);
    await paste("5.0\r\n6.0\r\n", { row: 1, field: "c1" });
    await act(async () => new Promise((resolve) => setTimeout(resolve, 350)));
    expect(container.querySelector('[role="progressbar"]')).not.toBeNull();
    // Drawn again meanwhile, as by an answer of the server, it is the same table.
    await render({ ...table });
    await answer();
    expect(value.cells).toEqual([["WT", "KO"], ["1", "5.0123"], ["", "6.0"]]);
    await render(value);
    expect(container.querySelector('[role="progressbar"]')).toBeNull();

    // A row less, another table, a save that began: nothing is written, and that is said.
    for (const next of [draft([["WT", "KO"], ["", ""]]), draft([["WT", "KO"], ["7", ""], ["8", ""]]), null]) {
      await render(table);
      await paste("5.0\r\n6.0\r\n", { row: 1, field: "c1" });
      await render(next ?? table, "en", !next);
      value = table;
      await answer();
      expect(value).toBe(table);
      expect(container.textContent).toContain("Nothing was pasted: the table changed");
    }
    // On an untouched table the first row names the columns.
    await render(draft(template));
    await paste("0.1\tKO\r\n4.1\t2\r\n", { row: 2, field: "c1" });
    await act(async () => { tell({ ok: true, json: async () => ({ numbers: [[0, 0, "0.123"], [1, 0, "4.123"], [1, 1, "2"]] }) }); });
    expect(value.cells).toEqual([["0.1", "KO"], ["4.123", "2"]]);
  } finally {
    vi.unstubAllGlobals();
    Object.assign(window, { labvizDesktopTransport: undefined });
  }
});

it("replaces an untouched template with a paste, and clears back to it", async () => {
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

describe("a Prism file", () => {
  const prismTable = (name: string, change: Partial<PrismTable> = {}): PrismTable => ({
    name, tableType: "xy", cells: [["Dose", "Drug", ""], ["1", "5", "90"], ["2", "6", "7"]],
    struck: [[1, 2]], notes: ["rowTitles"], refusal: null, ...change,
  });
  async function open(...tables: PrismTable[]) {
    vi.spyOn(researchApi, "prism").mockResolvedValue({ file: "study.pzfx", tables });
    const input = container.querySelector<HTMLInputElement>('input[accept^=".pzfx"]')!;
    Object.defineProperty(input, "files", { configurable: true, value: [new File(["x"], "study.pzfx")] });
    await act(async () => { input.dispatchEvent(new Event("change", { bubbles: true })); });
  }
  const struck = () => Array.from(container.querySelectorAll(".labviz-struck")).map((cell) => cell.textContent);

  it("opens in the grid, asks what its replicates are and sends what was struck out", async () => {
    const read = vi.spyOn(researchApi, "table").mockRejectedValue({ message: "End of test request" });
    await renderWorkspace("en");
    await open(prismTable("Viability"));
    expect(container.querySelector('[data-testid="research-prism-status"]')?.textContent)
      .toContain("Opened Viability from study.pzfx. 1 value struck out in Prism is excluded. Row titles");
    expect(struck()).toEqual(["90"]);
    await openDetails();
    expect(button("Preview preparation")!.disabled).toBe(true);
    expect(container.textContent).toContain("Choose what the replicates are");

    const select = container.querySelector<HTMLElement>('[role="combobox"][aria-labelledby]')!;
    await act(async () => select.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
    const technical = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((item) => item.textContent?.includes("echnical"))!;
    await act(async () => technical.click());
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read).toHaveBeenCalledWith("empty-project", expect.objectContaining({
      tableType: "xy", replicates: "technical_repeats", struck: [[1, 2]], struckReason: "Excluded in Prism",
      origin: { file: "study.pzfx", table: "Viability" },
    }), prismTable("").cells);
  });

  it("lists several tables and says why one cannot be opened", async () => {
    await renderWorkspace("en");
    await open(prismTable("Means", { tableType: null, cells: [], refusal: { code: "prism-summary", message: "", params: {} } }), prismTable("Raw"));
    const items = () => Array.from(document.querySelectorAll<HTMLElement>('[role="dialog"] [role="button"]'));
    expect(items()[0].getAttribute("aria-disabled")).toBe("true");
    expect(items()[0].textContent).toContain("means with errors");
    expect(items()[1].textContent).toContain("XY · 2 rows × 3 columns");
    await act(async () => items()[1].click());
    expect(struck()).toEqual(["90"]);
  });

  const savedView: ResearchView = {
    ...emptyView, revisionId: "saved-revision", data: {
      schemaVersion: 1, revisionId: "saved-revision", supported: true,
      sources: [{ id: "saved-table", name: PASTED_TABLE, sha256: "a".repeat(64), bytes: 25 }],
      columns: ["Control", "Treated"],
      plan: { mapping: { value: "value" }, steps: [], exclusions: [{ observationId: "by-hand", reason: "Spilled" }],
        analysisUnit: "experimental_unit", validatePairs: false, pairTimes: [] },
      observations: [], samples: [], history: [],
      displayedObservations: 0, displayedSamples: 0, previewSampled: true,
      summary: { independentUnits: 2, knownIndependentUnits: 2, samples: 2, observations: 2,
        states: { observed: 2 }, excluded: 1, includedObserved: 1, unknownIdentity: 0,
        analysisUnit: "experimental_unit", withheldReasons: [], mean: 7.25, analysisN: 1, pairDeltas: [], pairDirection: [] },
    },
  };
  const savedCells = [["Control", "Treated"], ["7.25", "8.25"]];
  const tableRead = (cells: string[][]) => ({
    cells, refusal: null, table: { name: PASTED_TABLE, text: "text", plan: { ...(savedView.data!.plan as PreparationPlan), exclusions: [] } },
  }) as never;

  const spilled = [{ row: 1, column: 1, reason: "Spilled" }];

  it("gives the table before it back on undo, exclusions included", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft(savedCells), excluded: spilled } } as never);
    const read = vi.spyOn(researchApi, "table").mockRejectedValue({ message: "End of test request" });
    await renderWorkspace("en", savedView);
    await open(prismTable("Viability", { tableType: "column", struck: [] }));
    expect(struck()).toEqual([]);
    await act(async () => button("Undo: open Prism file")!.click());
    expect(container.querySelector('[data-testid="research-table-grid"]')?.textContent).toContain("8.25");
    expect(struck()).toEqual(["8.25"]);
    // Back at the applied table, exclusion included, nothing waits to be applied.
    expect(unsaved()).toBe(false);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read.mock.lastCall![1].excluded).toEqual(spilled);
  });

  it("goes forward again from the files it was opened over, and tells what was opened", async () => {
    await renderWorkspace("en");
    await open(prismTable("Viability"));
    await act(async () => button("Undo: open Prism file")!.click());
    expect(container.querySelector('[data-testid="research-table-grid"]')).toBeNull();
    expect(unsaved()).toBe(false);
    // The button that had the focus is gone with the table.
    await act(async () => { document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "y", ctrlKey: true, bubbles: true })); });
    expect(struck()).toEqual(["90"]);
    expect(container.querySelector('[data-testid="research-prism-status"]')).not.toBeNull();
    await act(async () => button("Undo: open Prism file")!.click());
    await act(async () => button("Redo: open Prism file")!.click());
    expect(struck()).toEqual(["90"]);
    await act(async () => button("Clear table")!.click());
    expect(struck()).toEqual([]);
    await act(async () => button("Undo: clear table")!.click());
    expect(struck()).toEqual(["90"]);
  });

  it("keeps the files that were handed over when a step back leads to them", async () => {
    vi.spyOn(researchApi, "inspect").mockResolvedValue({ columns: ["value"], rows: 1 } as never);
    const files = [new File(["value\n1\n"], "study.csv")];
    handOver("empty-project", { files });
    try {
      await renderWorkspace("en");
      await vi.waitFor(() => expect(container.textContent).toContain("study.csv"));
      const unit = () => Array.from(container.querySelectorAll<HTMLElement>('[role="combobox"]')).find((el) => (el.getAttribute("aria-labelledby") ?? "").split(" ").some((id) => document.getElementById(id)?.textContent === "Analysis unit"))!;
      await act(async () => unit().dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
      await act(async () => Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((el) => el.textContent!.startsWith("Independent"))!.click());
      await act(async () => button("Undo: analysis unit")!.click());
      expect(handedOver("empty-project")).toEqual({ files });
      await open(prismTable("Viability"));
      expect(handedOver("empty-project")).toHaveProperty("table");
      await act(async () => button("Undo: open Prism file")!.click());
      expect(handedOver("empty-project")).toEqual({ files });
      // Leaving and coming back opens them again.
      await act(async () => root!.unmount()); container.remove();
      await renderWorkspace("en");
      await vi.waitFor(() => expect(container.textContent).toContain("study.csv"));
      expect(container.querySelector('[data-testid="research-table-grid"]')).toBeNull();
    } finally { forgetHandoff("empty-project"); }
  });

  /** The applied table with its two values listed, as the details show them. */
  const listed = (cells = savedCells): ResearchView => ({ ...savedView, data: { ...savedView.data!, observations: cells[0]!.map((column, at) => ({
    id: `value-${column}`, sampleLabel: null, experimentalUnit: null, group: column, time: null, batch: null, technicalRepeat: null,
    unit: "unspecified", state: "observed", value: Number(cells[1]![at]), limit: null, reportedText: cells[1]![at]!, reportedUnit: "", role: "sample",
    notes: null, recordLink: null, exclusionReason: null, lineage: [{ sourceId: "saved-table", row: 2, column }],
  })) } });
  const dropped = () => document.querySelector('[data-testid="research-exclusions-dropped"]');
  const refused = () => document.querySelector('[data-testid="research-exclude-refused"]');
  const rowAction = async (row: number, action: string) => {
    await act(async () => container.querySelector<HTMLElement>(`[aria-label="Row ${row}: insert or delete"]`)!.click());
    await act(async () => Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find((item) => item.textContent === action)!.click());
  };
  /** Select the value in this line of the details, and exclude it or take that back. */
  async function decide(line: number, action: "Exclude selected observation" | "Remove exclusion") {
    await openDetails();
    const row = details()!.querySelectorAll('[aria-label="Research observations"] tbody tr')[line]!;
    const select = row.querySelector("button")!;
    if (select.getAttribute("aria-pressed") !== "true") await act(async () => select.click());
    const reason = Array.from(details()!.querySelectorAll("label")).find((item) => item.textContent === "Exclusion reason")!;
    const field = document.getElementById(reason.getAttribute("for")!) as HTMLInputElement;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(field, "Spilled");
      field.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => button(action).click());
  }

  it("keeps an exclusion with its cell through edits, rows and undo", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, __, cells) => tableRead(cells));
    vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: savedView.revisionId, data: savedView.data! } as never);
    await renderWorkspace("en", listed());
    const sent = async () => { await openDetails(); await act(async () => button("Preview preparation")!.click()); await closeDetails(); return read.mock.lastCall![1].excluded; };
    await decide(1, "Exclude selected observation");
    await closeDetails();
    expect(struck()).toEqual(["8.25"]);
    expect(await sent()).toEqual(spilled);

    await paste("9.5", { row: 1, field: "c0" });
    expect(await sent()).toEqual(spilled);
    await paste("3", { row: 1, field: "c1" });
    expect(struck()).toEqual(["3"]);
    expect(await sent()).toEqual(spilled);
    await rowAction(2, "Insert row above");
    await paste("1\t2", { row: 1, field: "c0" });
    expect(struck()).toEqual(["3"]);
    expect(await sent()).toEqual([{ ...spilled[0], row: 2 }]);
    await rowAction(3, "Insert row below");
    expect(await sent()).toEqual([{ ...spilled[0], row: 2 }]);
    expect(dropped()).toBeNull();

    await rowAction(3, "Delete row");
    expect(struck()).toEqual([]);
    expect(await sent()).toBeUndefined();
    expect(dropped()).toBeNull();
    // Taken back step by step, the exclusion is with its cell each time.
    await act(async () => button("Undo: delete row 3")!.click());
    expect(struck()).toEqual(["3"]);
    await act(async () => button("Undo: insert row 4")!.click());
    await act(async () => button("Undo: paste at A2")!.click());
    await act(async () => button("Undo: insert row 2")!.click());
    expect(await sent()).toEqual(spilled);
    await act(async () => button("Undo: paste at B2")!.click());
    await act(async () => button("Undo: paste at A2")!.click());
    expect(struck()).toEqual(["8.25"]);
    await act(async () => button("Undo: exclude B2")!.click());
    expect(struck()).toEqual([]);
    expect(unsaved()).toBe(false);
  });

  it("keeps a value struck out in Prism with its cell when it is corrected, and lets a deleted one go", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft(savedCells), struck: [[1, 1]], struckReason: "Excluded in Prism" } } as never);
    // The API tidies the text of a cell.
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, __, cells) => tableRead(cells.map((row) => row.map((cell) => cell.trim()))));
    vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: savedView.revisionId, data: savedView.data! } as never);
    await renderWorkspace("en", listed());
    const sent = async () => { await openDetails(); await act(async () => button("Preview preparation")!.click()); await closeDetails(); return read.mock.lastCall![1].struck; };
    await paste(" 8.52", { row: 1, field: "c1" });
    expect(await sent()).toEqual([[1, 1]]);
    expect(struck()).toEqual(["8.52"]);
    expect(await sent()).toEqual([[1, 1]]);
    await rowAction(2, "Insert row above");
    await paste("8.5", { row: 2, field: "c1" });
    expect(await sent()).toEqual([[2, 1]]);
    await act(async () => button("Undo: paste at B3")!.click());
    expect(struck()).toEqual(["8.52"]);
    // A range that may have moved the values under it says that the mark is gone.
    await paste("1\t2\n3\t4", { row: 1, field: "c0" });
    expect(struck()).toEqual([]);
    expect(container.querySelector('[data-testid="research-table-status"]')?.textContent).toContain("1 exclusion was removed");
  });

  it("takes an exclusion back, one from Prism too, and refuses for values that are not in the grid", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft(savedCells), struck: [[1, 0]], struckReason: "Excluded in Prism", excluded: spilled } } as never);
    const read = vi.spyOn(researchApi, "table").mockRejectedValue({ message: "End of test request" });
    await renderWorkspace("en", listed());
    expect(struck()).toEqual(["7.25", "8.25"]);
    await decide(0, "Remove exclusion");
    await closeDetails();
    expect(struck()).toEqual(["8.25"]);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read.mock.lastCall![1]).toMatchObject({ excluded: spilled });
    expect(read.mock.lastCall![1].struck).toBeUndefined();
    // Given a reason by hand, a struck value is excluded once.
    await act(async () => button("Undo: take back exclusion of A2")!.click());
    await decide(0, "Exclude selected observation");
    await closeDetails();
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read.mock.lastCall![1].struck).toBeUndefined();
    expect(read.mock.lastCall![1].excluded).toEqual([...spilled, { row: 1, column: 0, reason: "Spilled" }]);

    await rowAction(2, "Insert row above");
    const before = struck();
    await decide(0, "Exclude selected observation");
    expect(refused()?.textContent).toBe(en.researchTable.excludeNotInGrid);
    await closeDetails();
    expect(struck()).toEqual(before);
    expect(refused()).toBeNull();
  });

  it("writes a table with thousands or decimal commas as plain numbers, whichever the user means", async () => {
    const cells = [["WT", "KO"], ["1,234%", "1,410%"]];
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(cells) } as never);
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, { decimalSign }, given) => ({
      ...tableRead(decimalSign ? [["WT", "KO"], ["1.234", "1.410"]] : given) as object, ...(decimalSign && { percent: ["unit"] }) }) as never);
    const preview = vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-signs", message: "Signs",
      params: { row: 2, column: "WT", cell: "1,234%", example: "1,234%", point: "1234", comma: "1.234" } });
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await closeDetails();
    expect(container.textContent).toContain("Row 2, WT: “1,234%” holds more than a number.");
    expect(button("1,234% → 1234")).toBeTruthy();
    await act(async () => button("1,234% → 1.234")!.click());
    expect(read.mock.lastCall![1].decimalSign).toBe(",");
    expect(container.textContent).not.toContain("holds more than a number");

    preview.mockRejectedValue({ message: "End of test request" });
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read.mock.lastCall![1]).toMatchObject({ unit: "%" });
    expect(read.mock.lastCall![1].decimalSign).toBeUndefined();
    expect(read.mock.lastCall![2]).toEqual([["WT", "KO"], ["1.234", "1.410"]]);
  });

  it("keeps what is set on the chart while the signs are taken away", async () => {
    const cells = [["WT", "KO"], ["12%", "14%"]];
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(cells) } as never);
    let answer = () => {};
    vi.spyOn(researchApi, "table").mockImplementation((_, { decimalSign }, given) => decimalSign
      ? new Promise((resolve) => { answer = () => resolve(tableRead([["WT", "KO"], ["12", "14"]]) as never); })
      : Promise.resolve(tableRead(given)));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-signs", message: "Signs",
      params: { row: 2, column: "WT", cell: "12%", example: "12%", point: "12", comma: "" } });
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await closeDetails();
    await act(async () => button("12% → 12")!.click());
    await act(async () => button("Horizontal")!.click());
    expect(button("Horizontal")!.getAttribute("aria-pressed")).toBe("true");
    await act(async () => { answer(); });
    expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).not.toContain("12%");
    expect(button("Horizontal")!.getAttribute("aria-pressed")).toBe("true");
  });

  it("empties the words for no value, in the whole table", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft([["WT", "KO"], ["1", "n/a"]]) } as never);
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, { clearWords }, given) => tableRead(clearWords ? [["WT", "KO"], ["1", ""]] : given));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-no-value", message: "Missing", params: { row: 2, column: "KO", cell: "n/a", count: 1 } });
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await closeDetails();
    await act(async () => button("Empty this cell")!.click());
    expect(read.mock.lastCall![1].clearWords).toBe(true);
    expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).not.toContain("n/a");
  });

  it("reads two columns as pairs from the strip of types, in one step", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft([["Before", "After"], ["1", "2"], ["3", "5"]]) } as never);
    const drawn = vi.spyOn(researchChartApi, "draft");
    await renderWorkspace("en", savedView);
    const setup = () => container.querySelector('[data-testid="table-setup"]')!.textContent;
    const tile = () => container.querySelector<HTMLElement>('[data-type="paired"]')!;
    expect(tile().title).toBe("Read each row as one pair");
    expect(tile().getAttribute("aria-disabled")).toBeNull();
    await act(async () => tile().click());
    expect(setup()).toContain("Each row is one pair");
    await vi.waitFor(() => expect(JSON.parse(drawn.mock.lastCall![4])).toMatchObject({ spec: { kind: "paired" }, table: { replicates: "paired_rows", unpairedReason: "No partner" } }));
    await act(async () => container.querySelector<HTMLElement>('[aria-label^="Undo"]')!.click());
    expect(setup()).toContain("Separate experimental units");
  });

  it("shows rows that are declared as pairs as pairs", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft([["Before", "After"], ["1", "2"], ["3", "5"]]) } as never);
    const drawn = vi.spyOn(researchChartApi, "draft");
    await renderWorkspace("en", savedView);
    await openSetup();
    await act(async () => container.querySelector<HTMLElement>('[role="combobox"][aria-labelledby]')!.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
    await act(async () => [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((item) => item.textContent === "Each row is one pair")!.click());
    await vi.waitFor(() => expect(JSON.parse(drawn.mock.lastCall![4])).toMatchObject({ spec: { kind: "paired" }, table: { replicates: "paired_rows" } }));
  });

  it("takes names of rows out of a table that was read as pairs", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft([["Subject", "Value"], ["a", "1"], ["b", "2"]]), replicates: "paired_rows" } } as never);
    vi.spyOn(researchApi, "table").mockImplementation(async (_, __, given) => tableRead(given));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-names-first", message: "Names", params: { column: "Subject", cell: "a" } });
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await closeDetails();
    await act(async () => button("Use it as row names")!.click());
    expect(container.querySelector('[data-testid="table-setup"]')!.textContent).toContain("Separate experimental units");
  });

  it("gives each group of a long table its own column", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft([["len", "supp"], ["1", "VC"], ["2", "OJ"], ["3", "VC"]]), excluded: [{ row: 1, column: 0, reason: "Spilled" }] } } as never);
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, { long }, given) => long ? { ...(tableRead([["VC", "OJ"], ["2", "1"], ["3", ""]]) as object), marks: { excluded: [{ row: 2, column: 0, reason: "Spilled" }], struck: [] } } as never : tableRead(given));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-long", message: "Long", params: { column: "supp", cell: "VC", value1: "len" } });
    const drawn = vi.spyOn(researchChartApi, "draft");
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await closeDetails();
    await act(async () => button("len by supp")!.click());
    // The marks go along, and stay where the API says their cells are now.
    const asked = read.mock.calls.find(([, input]) => input.long)![1];
    expect(asked).toMatchObject({ long: { group: "supp", value: "len" }, excluded: [{ row: 1, column: 0, reason: "Spilled" }] });
    await vi.waitFor(() => expect(JSON.parse(drawn.mock.lastCall![4]).table).toMatchObject({ cells: [["VC", "OJ"], ["2", "1"], ["3", ""]], excluded: [{ row: 2, column: 0, reason: "Spilled" }] }));
    expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).toContain("OJ");
  });

  it("reads a long table with all its columns as records, without the values left out", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft([["id", "supp", "dose", "len"], ["1", "VC", "0.5", "4.2"], ["2", "OJ", "1", "7"], ["3", "VC", "1", "9"], ["", "", "", ""]].map((row) => [...row, ""])), excluded: [{ row: 2, column: 3, reason: "Spilled" }] } } as never);
    vi.spyOn(researchApi, "table").mockImplementation(async (_, __, given) => tableRead(given));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-long", message: "Long", params: { column: "supp", cell: "VC", more: "yes", value1: "len" } });
    const apply = vi.spyOn(researchApi, "apply");
    const inspect = vi.spyOn(researchApi, "inspect").mockResolvedValue({ columns: ["id", "supp", "dose", "len"], sources: [], rows: 3, proposal: { value: "len", group: "supp", x: "dose", kind: "xy" } });
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await closeDetails();
    await act(async () => button("Read each row as one record")!.click());
    await vi.waitFor(() => expect(inspect).toHaveBeenCalledOnce());
    expect(await inspect.mock.calls[0]![1][0]!.text()).toBe("id\tsupp\tdose\tlen\n1\tVC\t0.5\t4.2\n2\tOJ\t1\t\n3\tVC\t1\t9");
    await vi.waitFor(async () => { await act(async () => {}); expect(container.querySelector<HTMLInputElement>('[data-role="value"] input')!.value).toBe("len"); });
    // Nothing is saved in the place of the table before it is asked for.
    expect(apply).not.toHaveBeenCalled();
    await act(async () => button("Table")!.click());
    expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).toContain("supp");
  });

  it("applies another column of a file beside the figure, in one step that can be undone", async () => {
    const data = { ...savedView.data!, columns: ["v", "site", "depth"], plan: { ...(savedView.data!.plan as object), mapping: { value: "v", group: "site", factorB: "depth" } } };
    const view = { ...savedView, data };
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: null } as never);
    const preview = vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: view.revisionId, data } as never);
    const apply = vi.spyOn(researchApi, "apply").mockResolvedValue(view as never);
    await renderWorkspace("en", view as never);
    const waiting = () => container.querySelector('[data-testid="chart-unapplied"]');
    expect(waiting()).toBeNull();
    // The second grouping is among the columns that are asked for first.
    const field = container.querySelector<HTMLElement>('[data-role="factorB"]')!;
    expect(field.closest('[role="region"]')).toBeNull();
    await act(async () => field.querySelector<HTMLElement>('button[aria-label="Clear"]')!.click());
    expect(preview).not.toHaveBeenCalled();
    await vi.waitFor(async () => { await act(async () => {}); expect(waiting()).not.toBeNull(); });
    await act(async () => waiting()!.querySelector("button")!.click());
    expect(preview.mock.lastCall![1]).toMatchObject({ mapping: { value: "v", group: "site", factorB: null } });
    expect(apply).toHaveBeenCalledExactlyOnceWith("empty-project", "t", view.revisionId);
    expect(waiting()).toBeNull();
  });

  it("says nothing of missing files while they are being read", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: null } as never);
    await renderWorkspace("en", emptyView as never);
    await act(async () => button("Files")!.click());
    expect(container.textContent).toContain("No research files yet.");
    vi.spyOn(researchApi, "inspect").mockReturnValue(new Promise(() => {}) as never);
    const input = container.querySelector<HTMLInputElement>('input[aria-label="Research source files"]')!;
    Object.defineProperty(input, "files", { value: [new File(["v,g\n1,a"], "long.csv", { type: "text/csv" })] });
    await act(async () => input.dispatchEvent(new Event("change", { bubbles: true })));
    expect(container.textContent).not.toContain("No research files yet.");
    expect(container.querySelector('[data-testid="chart-missing"]')).toBeNull();
  });

  it("leaves out what a file has no value for, and takes it back", async () => {
    const data = { ...savedView.data!, summary: { ...savedView.data!.summary, states: { observed: 2, missing: 3 } } };
    const view = { ...savedView, data };
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: null } as never);
    const preview = vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: view.revisionId, data } as never);
    const apply = vi.spyOn(researchApi, "apply").mockImplementation(async () => ({ ...view, data: { ...data, plan: { ...(data.plan as object), missingReason: "Missing" } } }) as never);
    await renderWorkspace("en", view as never);
    await openDetails();
    const leaveOut = () => [...document.querySelectorAll("label")].find((item) => item.textContent === "Leave out 3 missing entries")!.querySelector("input")!;
    expect(leaveOut().checked).toBe(false);
    await act(async () => leaveOut().click());
    expect((preview.mock.lastCall![1] as { missingReason?: string }).missingReason).toBe("Missing");
    expect(apply).toHaveBeenCalledTimes(1);
    expect(leaveOut().checked).toBe(true);
    await act(async () => leaveOut().click());
    expect((preview.mock.lastCall![1] as { missingReason?: string }).missingReason).toBeUndefined();
  });

  it("places a table by the dates of its first column, in the order that is asked for", async () => {
    const cells = [["Day", "WT"], ["03/04/2026", "1"], ["04/04/2026", "2"]];
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(cells) } as never);
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, { dateOrder }, given) => tableRead(dateOrder ? [["Day", "WT"], ["2026-04-03", "1"], ["2026-04-04", "2"]] : given));
    const preview = vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-dates-first", message: "Dates", params: { column: "Day", cell: "03/04/2026" } });
    await renderWorkspace("en", savedView);
    const look = async () => { await openDetails(); await act(async () => button("Preview preparation")!.click()); await closeDetails(); };
    await look();
    preview.mockRejectedValue({ code: "date-order", message: "Order", params: { row: 2, column: "Day", cell: "03/04/2026", dmy: "2026-04-03", mdy: "2026-03-04" } });
    await act(async () => button("Use the dates as X")!.click());
    await look();
    expect(read.mock.lastCall![1].tableType).toBe("xy");
    expect(button("Read as 2026-03-04")).toBeTruthy();
    await act(async () => button("Read as 2026-04-03")!.click());
    expect(read.mock.calls.find(([, input]) => input.dateOrder)![1].dateOrder).toBe("dmy");
    await look();
    expect(read.mock.lastCall![2][1]).toEqual(["2026-04-03", "1"]);
  });

  it("offers dates that may be names or groups in all these ways", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft([["Day", "V"], ["2024-01", "1"]]) } as never);
    vi.spyOn(researchApi, "table").mockImplementation(async (_, __, given) => tableRead(given));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-dates-first", message: "Dates", params: { column: "Day", cell: "2024-01", names: "yes", value1: "V", value2: "", value3: "", value4: "" } });
    await renderWorkspace("en", savedView);
    await openDetails(); await act(async () => button("Preview preparation")!.click()); await closeDetails();
    for (const name of ["Use the dates as X", "Use it as row names", "V by Day"]) expect(button(name), name).toBeTruthy();
  });

  it("asks a file for the order of its dates, for one column and while the files are shown", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: null } as never);
    const plan = { ...(savedView.data!.plan as object), mapping: { value: "v", x: "a" } };
    const preview = vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "date-order", message: "Order", params: { row: 2, column: "a", cell: "03/04/2026", dmy: "2026-04-03", mdy: "2026-03-04" } });
    await renderWorkspace("en", { ...savedView, data: { ...savedView.data!, plan } } as never);
    const look = async () => { await openDetails(); await act(async () => button("Preview preparation")!.click()); await closeDetails(); };
    await look();
    await act(async () => button("Read as 2026-04-03")!.click());
    expect((preview.mock.lastCall![1] as { dateOrder?: string }).dateOrder).toBe("dmy");
    await act(async () => button("Table")!.click());
    expect(button("Read as 2026-04-03")).toBeFalsy();
  });

  it("reads names in the first column as the names of the rows", async () => {
    const cells = [["Region", "Sales"], ["North", "4"], ["South", "5"]];
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(cells) } as never);
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, __, given) => tableRead(given));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ code: "table-names-first", message: "Names", params: { column: "Region", cell: "North" } });
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await closeDetails();
    await act(async () => button("Use it as row names")!.click());
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read.mock.lastCall![1].tableType).toBe("grouped");
    expect(read.mock.lastCall![2]).toEqual(cells);
  });

  it("says when the saved exclusions name values that are no cell of the table", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) } as never);
    vi.spyOn(researchApi, "table").mockResolvedValue(tableRead(savedCells));
    vi.spyOn(researchApi, "preview").mockRejectedValue({ message: "End of test request" });
    await renderWorkspace("en", savedView);
    expect(dropped()).toBeNull();
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(dropped()?.textContent).toContain("1 exclusion was removed");
  });

  it("says which exclusions the API could not place, and forgets those", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft(savedCells), excluded: [{ row: 1, column: 0, reason: "Cold" }, ...spilled] } } as never);
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, __, cells) => ({ ...tableRead(cells) as object,
      exclusionNotice: { code: "exclusions-unplaced", cells: [[1, 0]] } }) as never);
    vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: savedView.revisionId, data: savedView.data! } as never);
    await renderWorkspace("en", savedView);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(dropped()?.textContent).toContain("1 exclusion was removed: it is not certain which value it belongs to now.");
    await closeDetails();
    expect(struck()).toEqual(["8.25"]);
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read.mock.lastCall![1].excluded).toEqual(spilled);
  });

  it("opens the details for a desktop draft of 2.6 that was left at the Quality tab", async () => {
    let captured: { entries: Record<string, { value: Record<string, unknown> }> } | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
      if (!String(url).endsWith("/session/checkpoint")) return Response.json(String(url).endsWith("/maintenance/status") ? { operation: null, backups: [] } : {});
      captured = JSON.parse(String(options!.body));
      return Response.json({ checkpointId: "one", saved: true });
    });
    const desktop = (profileId: string, initial: unknown) => Object.assign(window, {
      labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
    try {
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) } as never);
      desktop("quality-first", null);
      await renderWorkspace("en", savedView);
      await act(async () => { await window.labvizDesktopCheckpoint!("one"); });
      Object.assign(captured!.entries["research:empty-project"]!.value, { task: "quality", openedTasks: ["data", "quality"], detailsOpen: false });
      await act(async () => root!.unmount()); container.remove();
      desktop("quality-second", { ...captured!, profileId: "quality-second" });
      await renderWorkspace("en", savedView);
      await vi.waitFor(() => expect(details()).not.toBeNull());
      expect(container.querySelector('[role="tab"][aria-selected="true"]')!.textContent).toBe("Data and chart");
    } finally {
      Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
    }
  });

  it.each([["Outputs", false], ["Data and chart", true]])("opens %s where the last visit ended in Outputs, a tab chosen while loading: %s", async (shown, chosen) => {
    let captured: { entries: Record<string, { value: Record<string, unknown> }> } | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
      if (!String(url).endsWith("/session/checkpoint")) return Response.json(String(url).endsWith("/maintenance/status") ? { operation: null, backups: [] } : {});
      captured = JSON.parse(String(options!.body));
      return Response.json({ checkpointId: "one", saved: true });
    });
    const desktop = (profileId: string, initial: unknown) => Object.assign(window, {
      labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
    const tab = (name: string) => [...container.querySelectorAll<HTMLElement>('[role="tab"]')].find((item) => item.textContent === name)!;
    try {
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) } as never);
      desktop(`tab-first-${chosen}`, null);
      await renderWorkspace("en", savedView);
      await act(async () => tab("Outputs").click());
      await act(async () => { await window.labvizDesktopCheckpoint!("one"); });
      await act(async () => root!.unmount()); container.remove();
      desktop(`tab-second-${chosen}`, { ...captured!, profileId: `tab-second-${chosen}` });
      let answer = (view: ResearchView) => { void view; };
      await renderWorkspace("en", new Promise<ResearchView>((resolve) => { answer = resolve; }) as never);
      if (chosen) await act(async () => tab(shown).click());
      await act(async () => answer(savedView));
      await vi.waitFor(() => expect(container.querySelector('[role="tab"][aria-selected="true"]')!.textContent).toBe(shown));
    } finally {
      Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
    }
  });

  it("counts files that were set aside for the table as unsaved", async () => {
    let captured: { entries: Record<string, { value: { unsaved: boolean; dirty: boolean } }> } | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
      if (String(url).endsWith("/session/files")) return Response.json({ id: "a".repeat(64) });
      if (!String(url).endsWith("/session/checkpoint")) return Response.json({});
      captured = JSON.parse(String(options!.body));
      return Response.json({ checkpointId: "one", saved: true });
    });
    const kept = async () => {
      await act(async () => { await window.labvizDesktopCheckpoint!("one"); });
      const { dirty, unsaved } = captured!.entries["research:empty-project"]!.value;
      return { dirty, unsaved };
    };
    try {
      Object.assign(window, { labvizDesktop: { profileId: "aside" }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial: null, warning: null } } });
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) } as never);
      vi.spyOn(researchApi, "inspect").mockResolvedValue({ columns: ["value"], rows: 1 } as never);
      await renderWorkspace("en", savedView);
      expect(await kept()).toEqual({ dirty: false, unsaved: false });
      await act(async () => button("Files")!.click());
      const source = container.querySelector<HTMLInputElement>('input[accept^=".csv,.tsv"]')!;
      Object.defineProperty(source, "files", { configurable: true, value: [new File(["value\n1\n"], "mine.csv")] });
      await act(async () => { source.dispatchEvent(new Event("change", { bubbles: true })); });
      await act(async () => button("Table")!.click());
      await paste("11", { row: 1, field: "c1" });
      await act(async () => button("Undo: paste at B2")!.click());
      expect(await kept()).toEqual({ dirty: false, unsaved: true });
    } finally {
      Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
    }
  });
  it("keeps its undo steps, the files among them, in a desktop checkpoint", async () => {
    const sorted = (value: unknown): unknown => Array.isArray(value) ? value.map(sorted) : value && typeof value === "object"
      ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : 1)).map(([key, item]) => [key, sorted(item)])) : value;
    const staged = new Map<string, Uint8Array>();
    let captured: Record<string, unknown> | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
      const path = String(url).split("/session/")[1] ?? "";
      if (path === "files") {
        const bytes = new Uint8Array(await new Promise<ArrayBuffer>((done) => { const reader = new FileReader(); reader.onload = () => done(reader.result as ArrayBuffer); reader.readAsArrayBuffer(options!.body as File); }));
        const id = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((n) => n.toString(16).padStart(2, "0")).join("");
        staged.set(id, bytes);
        return Response.json({ id });
      }
      if (path.startsWith("files/")) return new Response(staged.get(path.slice(6)) as BodyInit);
      if (path === "checkpoint") {
        captured = sorted(JSON.parse(String(options!.body))) as Record<string, unknown>;
        return Response.json({ checkpointId: captured.checkpointId, saved: true });
      }
      return Response.json({});
    });
    const desktop = (profileId: string, initial: unknown) => {
      Object.assign(window, { labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
    };
    const grid = () => container.querySelector('[data-testid="research-table-grid"]')!.textContent;
    const errors = () => container.querySelector('[data-testid="desktop-recovery-warning"]')?.textContent;
    try {
      desktop("first", null);
      vi.spyOn(researchApi, "inspect").mockResolvedValue({ columns: ["value"], rows: 1 } as never);
      await renderWorkspace("en");
      const source = container.querySelector<HTMLInputElement>('input[accept^=".csv,.tsv"]')!;
      Object.defineProperty(source, "files", { configurable: true, value: [new File(["value\n1\n"], "study.csv")] });
      await act(async () => { source.dispatchEvent(new Event("change", { bubbles: true })); });
      await open(prismTable("Viability"));
      await paste("11", { row: 1, field: "c1" });
      await act(async () => { await window.labvizDesktopCheckpoint!("one"); });
      expect(captured).not.toBeNull();
      await act(async () => root!.unmount()); container.remove();
      desktop("second", { ...(captured as unknown as Record<string, unknown>), profileId: "second" });
      await renderWorkspace("en");
      // Restoring the grid can take longer than the second waitFor gives.
      await vi.waitFor(() => expect(grid()).toContain("11"));
      expect(errors()).toBeUndefined();
      await act(async () => button("Undo: paste at B2")!.click());
      expect(grid()).not.toContain("11");
      expect(struck()).toEqual(["90"]);
      await act(async () => button("Undo: open Prism file")!.click());
      expect(container.textContent).toContain("study.csv");
      await act(async () => button("Redo: open Prism file")!.click());
      await act(async () => button("Redo: paste at B2")!.click());
      expect(grid()).toContain("11");
    } finally {
      Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
    }
  });

  it.each((["2.5", "2.6"] as const).flatMap((version) => [
    [version, "places the exclusions the saved table has too", savedCells, ["8.25"], null],
    [version, "says which of an edited table it cannot place", [savedCells[0]!, ["9.5", "8.25"]], [], "1 exclusion was removed"],
  ] as const))("reads a desktop draft of %s: %s", async (version, _, cells, out, told) => {
    let captured: { entries: Record<string, { value: Record<string, unknown> }> } | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
      if (!String(url).endsWith("/session/checkpoint")) return Response.json({});
      captured = JSON.parse(String(options!.body));
      return Response.json({ checkpointId: "one", saved: true });
    });
    const desktop = (profileId: string, initial: unknown) => Object.assign(window, {
      labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
    try {
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft(savedCells), excluded: spilled } } as never);
      desktop("earlier-first", null);
      await renderWorkspace("en", savedView);
      await act(async () => { await window.labvizDesktopCheckpoint!("one"); });
      const older = captured!.entries["research:empty-project"]!.value;
      // What 2.7 keeps beside these, neither had; 2.5 had no history and dropped what it could not place.
      delete older.beside; if (version === "2.5") delete older.history;
      Object.assign(older, { tableKey: "", ...(version === "2.6" && { keptExclusions: [] }), dirty: true, table: draft(cells.map((row) => [...row])) });
      await act(async () => root!.unmount()); container.remove();
      desktop("earlier-second", { ...captured!, profileId: "earlier-second" });
      await renderWorkspace("en", savedView);
      await vi.waitFor(() => expect(unsaved()).toBe(true));
      expect(struck()).toEqual(out);
      if (told) expect(dropped()?.textContent).toContain(told); else expect(dropped()).toBeNull();
    } finally {
      Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
    }
  });

  it.each([
    ["ends the draft that a save had in it when the program was killed right after", savedCells, false],
    ["keeps the warning for a draft with other cells than the revision saved since", [savedCells[0]!, ["9.5", "8.25"]], true],
  ] as const)("%s", async (_, cells, warned) => {
    let captured: { entries: Record<string, { base: object; value: Record<string, unknown> }> } | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
      if (!String(url).endsWith("/session/checkpoint")) return Response.json({});
      captured = JSON.parse(String(options!.body));
      return Response.json({ checkpointId: "one", saved: true });
    });
    const desktop = (profileId: string, initial: unknown) => Object.assign(window, {
      labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
    const profile = `killed-${warned}`;
    try {
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) } as never);
      desktop(profile + "-first", null);
      await renderWorkspace("en", savedView);
      await act(async () => { await window.labvizDesktopCheckpoint!("one"); });
      // As it was before the save: of the revision before, and not applied.
      const { entries } = captured!;
      Object.assign(entries["research:empty-project"]!.value, { dirty: true, unsaved: true, table: draft(cells.map((row) => [...row])) });
      for (const entry of Object.values(entries)) if ("research" in entry.base) entry.base.research = "before";
      expect(entries["chart:empty-project"]).toBeDefined();
      await act(async () => root!.unmount()); container.remove();
      desktop(profile + "-second", { ...captured!, profileId: profile + "-second" });
      await renderWorkspace("en", savedView);
      await vi.waitFor(() => expect(container.querySelector('[data-testid="research-table-grid"]')).not.toBeNull());
      expect(!!container.querySelector('[data-testid="desktop-recovery-warning"]')).toBe(warned);
      expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).toContain(savedCells[1]![1]);
    } finally {
      Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
    }
  });

  it("takes grid edits back one by one, and starts again when the applied data change", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
    vi.spyOn(researchApi, "table").mockResolvedValue(tableRead([...savedCells, ["1", "2"]]));
    vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: savedView.revisionId, data: savedView.data! } as never);
    vi.spyOn(researchApi, "history").mockResolvedValue({ ...savedView, revisionId: "earlier" });
    await renderWorkspace("en", { ...savedView, canUndo: true });
    const grid = () => container.querySelector('[data-testid="research-table-grid"]')!.textContent;
    const press = (key: string) => act(async () => {
      container.querySelector('[role="grid"]')!.dispatchEvent(new KeyboardEvent("keydown", { key, ctrlKey: true, bubbles: true, cancelable: true }));
    });
    await act(async () => button("Add row")!.click());
    await paste("9.5\n", { row: 2, field: "c0" });
    expect(grid()).toContain("9.5");
    expect(button("Undo: paste at A3")).toBeDefined();
    await press("z");
    expect(grid()).not.toContain("9.5");
    await act(async () => button("Undo: add row")!.click());
    expect(button("Undo edit")!.disabled).toBe(true);
    await press("y"); await press("y");
    expect(grid()).toContain("9.5");
    // Discarding asks first and then leaves nothing to take back.
    await openDetails();
    await act(async () => button("Discard preparation draft")!.click());
    await act(async () => Array.from(document.querySelectorAll<HTMLButtonElement>('[role="dialog"] button'))
      .find((item) => item.textContent === "Discard draft")!.click());
    expect(button("Undo edit")!.disabled).toBe(true);
    expect(container.textContent).not.toContain(en.editHistory.restarted);
    // A server undo leads to other data, which the steps before do not belong to.
    await act(async () => button("Add row")!.click());
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    await act(async () => Array.from(document.querySelectorAll("button")).find((item) => item.textContent === "Undo research change")!.click());
    await closeDetails();
    expect(button("Undo edit")!.disabled).toBe(true);
    expect(container.textContent).toContain(en.editHistory.restarted);
  });

  describe("one history for the table and the settings of its chart", () => {
    const grid = () => container.querySelector('[data-testid="research-table-grid"]')!.textContent;
    const measurement = () => container.querySelector<HTMLInputElement>('input[maxlength="160"]')!;
    const name = (text: string) => act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(measurement(), text);
      measurement().dispatchEvent(new Event("input", { bubbles: true }));
    });
    const press = (key: string, on: Element = document.body) => act(async () => {
      on.dispatchEvent(new KeyboardEvent("keydown", { key, ctrlKey: true, bubbles: true, cancelable: true }));
    });
    const undoes = () => Array.from(container.querySelectorAll("button")).map((item) => item.getAttribute("aria-label") ?? "").filter((label) => /^Undo[: ]/.test(label));

    it("takes the steps back and forth in the order they were made, whichever side they were on", async () => {
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
      await renderWorkspace("en", savedView);
      await chartCanBeSaved();
      await paste("9.5", { row: 1, field: "c0" });
      await name("Dose");
      await paste("3.5", { row: 1, field: "c1" });
      // One pair of buttons, which names the last step.
      expect(undoes()).toEqual(["Undo: paste at B2"]);
      await press("z");
      expect([grid()!.includes("9.5"), measurement().value, grid()!.includes("8.25")]).toEqual([true, "Dose", true]);
      expect(undoes()).toEqual(["Undo: name of the measurement"]);
      await press("z", container.querySelector('[data-testid="research-charts"]')!);
      expect([grid()!.includes("9.5"), measurement().value]).toEqual([true, ""]);
      await press("z", container.querySelector('[role="grid"]')!);
      expect(grid()).toContain("7.25");
      expect(button("Undo edit")!.disabled).toBe(true);
      for (let step = 0; step < 3; step++) await press("y");
      expect([grid()!.includes("9.5"), measurement().value, grid()!.includes("3.5")]).toEqual([true, "Dose", true]);
      // A field that is typed in keeps the browser's own undo.
      await press("z", measurement());
      expect(measurement().value).toBe("Dose");
    });

    it("shows under each column what the server says of it, and only while it is of this table", async () => {
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
      await renderWorkspace("en", savedView);
      vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => {
        const view = drawnChart(input);
        return { ...view, columns: ["Control", "Treated"], chart: { ...view.chart,
          spec: { ...(view.chart.spec as object), categoryStyles: [{ group: "Treated", color: "#aa3377" }, { group: "Control", color: "#4477aa" }] } as never, columnNumbers: [{ column: "Treated", n: 3, mean: 8.123456 }, { column: "Control", n: 4, mean: -7.5 }] } };
      });
      const foot = () => Array.from(container.querySelectorAll('[data-testid="table-foot"] tr')).map((row) => Array.from(row.children, (cell) => cell.textContent));
      await paste("9.5", { row: 1, field: "c0" });
      await vi.waitFor(async () => {
        await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
        expect(foot()).toEqual([["Mean", "−7.5", "8.123"], ["n", "4", "3"]]);
      });
      // The heads carry the colours the server gave the groups of the figure.
      const colors = () => Array.from(container.querySelectorAll<HTMLElement>('[data-testid="head-color"]'), (item) => getComputedStyle(item).backgroundColor);
      expect(colors()).toEqual(["rgb(68, 119, 170)", "rgb(170, 51, 119)"]);
      // The rows of other tables are not those the chart counts by column.
      await act(async () => button("Grouped").click());
      expect(foot()).toEqual([]);
    });

    it("takes back the analysis unit as one step, not the edit before it, and leaves the rest of the plan", async () => {
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
      await renderWorkspace("en", savedView);
      const unit = () => Array.from(container.querySelectorAll<HTMLElement>('[role="combobox"]')).find((el) => (el.getAttribute("aria-labelledby") ?? "").split(" ").some((id) => document.getElementById(id)?.textContent === "Analysis unit"))!;
      const before = unit().textContent;
      await paste("9.5", { row: 1, field: "c0" });
      await openSetup();
      await act(async () => unit().dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
      const other = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((el) => el.textContent!.startsWith("Sample"))!;
      await act(async () => other.click());
      expect(unit().textContent).not.toBe(before);
      expect(undoes()).toEqual(["Undo: analysis unit"]);
      await press("z");
      expect([unit().textContent, grid()!.includes("9.5")]).toEqual([before, true]);
      await press("z");
      expect(grid()).toContain("7.25");
      expect(unsaved()).toBe(false);
      for (let step = 0; step < 2; step++) await press("y");
      expect([unit().textContent!.startsWith("Sample"), grid()!.includes("9.5")]).toEqual([true, true]);
    });

    it("takes the colour of a group along when its header is renamed, in the same step", async () => {
      const styles = (group: string) => [{ group, color: "#FF0000", marker: "o" }];
      const chart = { id: "c", revisionId: "saved-revision", createdAt: "now", resultSha256: "s", hasPlan: false, observations: 2, excluded: 0, totalRows: 2, offset: 0,
        pairCount: 0, sources: [], rows: [], groups: [], pairs: [], densityMethods: [], analysis: null, chosenStyles: styles("Treated"),
        spec: { kind: "bar_points", title: "", locale: "en", jitterSeed: "s", groupOrder: ["Treated", "Control"] } };
      vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
      vi.spyOn(researchChartApi, "get").mockResolvedValue(chart as never);
      await renderWorkspace("en", savedView, [chart]);
      const asked = () => JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]).spec;
      await paste("KO", { row: 0, field: "c1" });
      await vi.waitFor(() => expect(asked().categoryStyles).toEqual(styles("KO")));
      expect(undoes()).toEqual(["Undo: paste at B1"]);
      await press("z");
      expect(grid()).toContain("Treated");
      expect(button("Undo edit")!.disabled).toBe(true);
      await press("y");
      await vi.waitFor(() => expect(asked().categoryStyles).toEqual(styles("KO")));
      // Emptied first, and named by the next edit.
      await paste(" ", { row: 0, field: "c1" });
      await paste("Mutant", { row: 0, field: "c1" });
      await vi.waitFor(() => expect(asked().categoryStyles).toEqual(styles("Mutant")));
    });

    it("goes back to the state before a save, also when saving tidied the table", async () => {
      const tidied = [["Control", "Treated"], ["9.5", "8.25"]];
      const read = vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
      vi.spyOn(researchApi, "table").mockResolvedValue(tableRead(tidied));
      vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: "saved-revision", data: savedView.data! } as never);
      vi.spyOn(researchApi, "apply").mockResolvedValue({ ...savedView, revisionId: "next" });
      const create = vi.spyOn(researchChartApi, "create").mockRejectedValue(new Error("The chart is not of interest here."));
      await renderWorkspace("en", savedView);
      await paste("5.5", { row: 1, field: "c1" });
      await paste(" 9.5\t8.25\n\t", { row: 1, field: "c0" });
      await name("Dose");
      read.mockResolvedValue({ table: draft(tidied) });
      await chartCanBeSaved();
      await act(async () => button("Save chart").click());
      await vi.waitFor(() => { expect(create).toHaveBeenCalled(); expect(unsaved()).toBe(false); });
      expect(container.textContent).not.toContain(en.editHistory.restarted);
      // The setting first: the table stays the saved one.
      await act(async () => button("Undo: name of the measurement")!.click());
      expect(measurement().value).toBe("");
      expect(unsaved()).toBe(false);
      // Then the table, which is a draft again.
      await act(async () => button("Undo: paste at A2")!.click());
      expect([grid()!.includes("7.25"), grid()!.includes("5.5")]).toEqual([true, true]);
      expect(unsaved()).toBe(true);
      await act(async () => button("Undo: paste at B2")!.click());
      expect(grid()).toContain("8.25");
      for (let step = 0; step < 3; step++) await press("y");
      expect([grid()!.includes("9.5"), measurement().value]).toEqual([true, "Dose"]);
      expect(unsaved()).toBe(false);
    });

    it("reads the two histories of an earlier desktop draft as one", async () => {
      let captured: { entries: Record<string, { value: Record<string, unknown> }> } | null = null;
      vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
        if (!String(url).endsWith("/session/checkpoint")) return Response.json({});
        captured = JSON.parse(String(options!.body));
        return Response.json({ checkpointId: "one", saved: true });
      });
      const desktop = (profileId: string, initial: unknown) => Object.assign(window, {
        labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
      const again = async (profileId: string, initial: unknown) => {
        await act(async () => root!.unmount()); container.remove();
        desktop(profileId, initial);
        await renderWorkspace("en", savedView);
        await vi.waitFor(() => expect(button("Undo: name of the measurement")).toBeDefined());
      };
      try {
        vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft(savedCells) });
        desktop("two-first", null);
        await renderWorkspace("en", savedView);
        await paste("9.5", { row: 1, field: "c0" });
        await name("Dose");
        await vi.waitFor(async () => { await act(async () => { await window.labvizDesktopCheckpoint!("one"); }); expect(captured).not.toBeNull(); });
        // Now one history, with the table.
        const entries = captured!.entries, table = entries["research:empty-project"]!.value, chart = entries["chart:empty-project"]!.value;
        expect(chart).not.toHaveProperty("history");
        const { undo: [cell, setting] } = table.history as { undo: { label: { key: string }; patch: Record<string, unknown> }[] };
        expect([cell!.label.key, setting!.label.key]).toEqual(["paste", "valueTitle"]);
        // As 2.5, 2.6 and the first builds of 2.7 wrote them.
        const { settings, ...patch } = cell!.patch;
        expect(settings).toBeNull();
        table.history = { undo: [{ ...cell, patch }], redo: [] };
        chart.history = { undo: [{ ...setting, patch: setting!.patch.settings }], redo: [] };
        await again("two-second", { ...captured!, profileId: "two-second" });
        expect([grid()!.includes("9.5"), measurement().value]).toEqual([true, "Dose"]);
        await press("z");
        expect([grid()!.includes("9.5"), measurement().value]).toEqual([true, ""]);
        await act(async () => button("Undo: paste at A2")!.click());
        expect(grid()).toContain("7.25");
        await press("y"); await press("y");
        expect([grid()!.includes("9.5"), measurement().value]).toEqual([true, "Dose"]);
      } finally {
        Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
      }
    });
  });

  it("shows the struck values of a saved table and sends them again after an edit", async () => {
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { ...draft(savedCells), struck: [[1, 1]], struckReason: "Excluded in Prism" } });
    const read = vi.spyOn(researchApi, "table").mockRejectedValue({ message: "End of test request" });
    await renderWorkspace("en", savedView);
    expect(struck()).toEqual(["8.25"]);
    await act(async () => button("Add row")!.click());
    await openDetails();
    await act(async () => button("Preview preparation")!.click());
    expect(read.mock.calls[0]![1]).toMatchObject({ struck: [[1, 1]], struckReason: "Excluded in Prism" });
  });

  it("keeps asking what replicates are across table types, and a counts or survival table leaves struck values out", async () => {
    await renderWorkspace("en");
    await open(prismTable("Viability", { tableType: "grouped" }));
    await act(async () => button("Column")!.click());
    await act(async () => button("Grouped")!.click());
    await openDetails();
    expect(button("Preview preparation")!.disabled).toBe(true);
    await act(async () => button("Counts")!.click());
    const leftOut = () => container.querySelector('[data-testid="research-struck-left-out"]')?.textContent;
    expect(leftOut()).toBe("1 count struck out in Prism is not used.");
    // What is said is what is asked for: the chart is computed without that cell.
    const counted = vi.spyOn(researchApi, "countChart").mockRejectedValue({ message: "End of test request" });
    await act(async () => button("Preview chart")!.click());
    expect(counted.mock.lastCall![1]).toMatchObject({ cells: prismTable("").cells, struck: [[1, 2]] });
    await act(async () => button("Survival")!.click());
    expect(leftOut()).toBe("1 subject struck out in Prism is left out.");
    const followed = vi.spyOn(researchApi, "survivalChart").mockRejectedValue({ message: "End of test request" });
    await act(async () => button("Preview chart")!.click());
    expect(followed.mock.lastCall![1]).toMatchObject({ cells: prismTable("").cells, struck: [[1, 2]] });
    await act(async () => button("Counts")!.click());
    // Which value it is can be seen in the grid.
    expect(struck()).toEqual(["90"]);

    // A column table with several columns for a data set does not say what they are either.
    await open(prismTable("Nested", { tableType: "column", cells: [["WT", "", "KO"], ["1", "2", "3"]], struck: [] }));
    await openDetails();
    expect(button("Preview preparation")!.disabled).toBe(true);
    await open(prismTable("Plain", { tableType: "column", cells: [["WT", "KO"], ["1", "3"]], struck: [] }));
    await openDetails();
    expect(button("Preview preparation")!.disabled).toBe(false);
  });

  it("counts a subject once, and offers Fisher's test for what is left of a struck count table", async () => {
    await renderWorkspace("en");
    const survival = [["time", "event", "group"], ["1", "1", "A"], ["2", "0", "B"], ["3", "1", "B"]];
    await open(prismTable("Mice", { tableType: "survival", cells: survival, struck: [[1, 0], [1, 1], [3, 1]], notes: [] }));
    expect(container.querySelector('[data-testid="research-struck-left-out"]')?.textContent).toBe("2 subjects struck out in Prism are left out.");
    const counts = [["", "A", "B", "C"], ["Yes", "1", "2", "3"], ["No", "4", "5", "6"]];
    const method = () => container.textContent!.includes(en.researchTable.countMethod);
    await open(prismTable("Wells", { tableType: "contingency", cells: counts, struck: [], notes: [] }));
    expect(method()).toBe(false);
    await open(prismTable("Wells", { tableType: "contingency", cells: counts, struck: [[1, 2], [2, 2]], notes: [] }));
    expect(method()).toBe(true);
    expect(countsLeft(counts, [[1, 2], [2, 2]])).toEqual([["", "A", "C"], ["Yes", "1", "3"], ["No", "4", "6"]]);
    expect(countsLeft(counts, [[2, 1], [2, 2], [2, 3]])).toEqual(counts.slice(0, 2));
    // One count alone takes nothing with it: the API refuses that table.
    expect(countsLeft(counts, [[1, 2]])).toEqual(counts);
  });

  it("moves marks with their rows", () => {
    const marks = [{ row: 1, column: 0 }, { row: 3, column: 1 }];
    expect(moveMarks(marks, "row", 1, 1)).toEqual([{ row: 2, column: 0 }, { row: 4, column: 1 }]);
    expect(moveMarks(marks, "row", 2, 1)).toEqual([{ row: 1, column: 0 }, { row: 4, column: 1 }]);
    expect(moveMarks(marks, "row", 2, -1)).toEqual([{ row: 1, column: 0 }, { row: 2, column: 1 }]);
    expect(moveMarks(marks, "row", 3, -1)).toEqual([{ row: 1, column: 0 }]);
    expect(moveMarks(undefined, "row", 3, -1)).toBeUndefined();
  });

  it("is sure of a cell under a pasted range only where its row and heading read as before", () => {
    const cells = [["WT", "WT (2)", "KO"], ["1", "2", "3"], ["4", "5", "6"]];
    const same = (block: string[][], row = 0, column = 0) => {
      const check = sameAfterPaste(cells, pasteInto(cells, block, row, column), block, row, column);
      return (at: number, field: number) => check({ row: at, column: field });
    };
    // As copied from Excel, whose replicates have a blank or a repeated heading.
    for (const second of ["", "WT"]) expect(same([["WT", second, "KO"], ["1", "2", "3"], ["4", "5", "7"]])(1, 1)).toBe(true);
    expect(same([["WT", "", "KO"], ["1", "2", "3"], ["4", "5", "7"]])(2, 1)).toBe(false);
    // A row or a column put in there moves the values under the cell.
    expect(same([["WT", "", "KO"], ["9", "9", "9"], ["1", "2", "3"], ["4", "5", "6"]])(1, 1)).toBe(false);
    expect(same([["WT", "KO", ""], ["1", "2", "3"]])(1, 1)).toBe(false);
    // Beside the range nothing moves.
    expect(same([["8"], ["9"]], 1, 0)(1, 1)).toBe(true);
  });

  it("keeps or drops an exclusion under a paste, and says when it drops one", async () => {
    const cells = [["A", "B"], ["1", "2"], ["3", "4"]];
    const excluded = [{ row: 2, column: 1, reason: "Spilled" }];
    const after = async (text: string, at = { row: 0, field: "c0" }) => {
      await render({ ...draft(cells), excluded });
      await paste(text, at);
      await render(value);
      return value.excluded;
    };
    const uncertain = "1 exclusion was removed: it is not certain which value it belongs to now.";
    expect(await after("A\tB\n9\t2\n3\t4\n5\t6\n")).toEqual(excluded);
    expect(status()?.textContent).not.toContain(uncertain);
    expect(await after("A\tB\n1\t2\n8\t8\n3\t4\n")).toBeUndefined();
    expect(status()?.textContent).toContain(uncertain);
    // One value is typed over; none left is a deletion, which needs no notice.
    expect(await after("7", { row: 2, field: "c1" })).toEqual(excluded);
    expect(await after(" ", { row: 2, field: "c1" })).toBeUndefined();
    expect(status()).toBeNull();
    await render({ ...draft(cells), excluded });
    await act(async () => button("Clear table").click());
    expect(value.excluded).toBeUndefined();
  });

  it("offers only a row below the header row", async () => {
    await render(draft([["A"], ["1"]]), "zh");
    await act(async () => container.querySelector<HTMLElement>('[aria-label="第 1 行：插入或删除"]')!.click());
    const items = Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]'));
    expect(items.map((item) => item.textContent)).toEqual(["在下方插入行"]);
    await act(async () => items[0]!.click());
    expect(value.cells).toEqual([["A"], [""], ["1"]]);
    expect(edited).toEqual({ key: "insertRow", on: "2" });
  });

  it("puts a column in and takes one out, with its marks and with the rows said to be data", async () => {
    const column = async (name: string, item: string) => {
      await act(async () => container.querySelector<HTMLElement>(`[aria-label="Column ${name}: insert or delete"]`)!.click());
      await act(async () => Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find((found) => found.textContent === item)!.click());
      await render(value);
    };
    await render({ ...draft([["Sex", "Age", "Kappa"], ["F", "97", "5.7"], ["M", "92", "0.87"]]), dataRows: [["F", "97", "5.7"]],
      struck: [{ row: 1, column: 1, text: "97" }], excluded: [{ row: 2, column: 2, reason: "Spilled" }] });
    await column("B", "Delete column");
    expect(value).toMatchObject({ cells: [["Sex", "Kappa"], ["F", "5.7"], ["M", "0.87"]], dataRows: [["F", "5.7"]], excluded: [{ row: 2, column: 1, reason: "Spilled" }] });
    expect(value.struck).toBeUndefined();
    expect(edited).toEqual({ key: "deleteColumn", on: "B" });
    // By keyboard the focus is on the head itself.
    await act(async () => container.querySelectorAll('[role="columnheader"]')[1]!.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })));
    expect(document.querySelectorAll('[role="menuitem"]')).toHaveLength(3);
    await act(async () => document.querySelector<HTMLElement>('[role="menuitem"]')!.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })));
    await column("A", "Insert column right");
    expect(value).toMatchObject({ cells: [["Sex", "", "Kappa"], ["F", "", "5.7"], ["M", "", "0.87"]], dataRows: [["F", "", "5.7"]], excluded: [{ row: 2, column: 2, reason: "Spilled" }] });
    expect(edited).toEqual({ key: "insertColumn", on: "B" });
  });

  it("forgets the strike of a value that is replaced, and the origin of a table that is changed", () => {
    const value = { ...newTableDraft(((key: string) => key) as never), cells: [["A"], ["1"], ["2"]],
      struck: [{ row: 1, column: 0, text: "1" }, { row: 2, column: 0, text: "3" }, { row: 9, column: 0, text: "1" }] };
    expect(struckCells(value)).toEqual([{ row: 1, column: 0, text: "1" }]);
    expect(sourceCell({ row: 3, column: "A", sheet: "study.pzfx / Raw" }, "Pasted table")).toBe("study.pzfx / Raw: 2, A");
    expect(sourceCell({ row: 3, column: "A", sheet: null }, "Pasted table")).toBe("Pasted table: 3, A");
  });
});

describe("a table nobody has said anything of yet", () => {
  const curve = { tableType: "xy", kind: "xy" } as const;
  const type = () => container.querySelector('[data-testid="table-setup"]')!.textContent;
  const cells = "Time\tWT\n0\t1\n2\t3";

  it("is read as what it seems to be, as one step that undo takes back", async () => {
    const ask = vi.spyOn(researchApi, "proposal").mockResolvedValue(curve);
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste(cells);
    await vi.waitFor(() => expect(type()).toContain("XY"));
    expect(ask).toHaveBeenCalledExactlyOnceWith("empty-project", [["Time", "WT"], ["0", "1"], ["2", "3"]]);
    await act(async () => button("Undo: table type")!.click());
    expect(type()).toContain("Column");
    expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).toContain("Time");
    // What is pasted into a table that is there says nothing new of it.
    await paste("5\t6", { row: 1, field: "c0" });
    expect(ask).toHaveBeenCalledTimes(1);
  });

  it("is read as means with their errors where its headers say so", async () => {
    vi.spyOn(researchApi, "proposal").mockResolvedValue({ ...curve, replicates: "mean_sem" });
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste("Time\tWT\tSEM\n0\t1\t0.1\n2\t3\t0.2");
    await vi.waitFor(() => expect(type()).toContain("XY · Mean, SEM, n"));
  });

  it("is parted into its groups where it holds names and values alone, once", async () => {
    const long = { group: "supp", value: "len" };
    const ask = vi.spyOn(researchApi, "proposal").mockResolvedValue({ tableType: "column", kind: "violin", long });
    const read = vi.spyOn(researchApi, "table").mockImplementation(async (_, input, given) =>
      ({ cells: input.long ? [["VC", "OJ"], ["1", "2"], ["3", "4"]] : given, refusal: null, table: null }) as never);
    const drawn = vi.spyOn(researchChartApi, "draft");
    const grid = () => container.querySelector('[data-testid="research-table-grid"]')!.textContent;
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste("supp\tlen\nVC\t1\nOJ\t2\nVC\t3\nOJ\t4");
    await vi.waitFor(async () => { await act(async () => {}); expect(grid()).not.toContain("supp"); });
    expect(read.mock.calls.find(([, input]) => input.long)![1]).toMatchObject({ long });
    // Undo gives the table as it was pasted and the chart before it, and it is not parted again.
    await vi.waitFor(async () => { await act(async () => {}); expect(drawn.mock.lastCall![4]).toContain('"violin"'); }, 5_000);
    // The header of the values is no longer in the table, so it names the axis.
    expect(JSON.parse(drawn.mock.lastCall![4]).spec.valueTitle).toBe("len");
    await act(async () => container.querySelector<HTMLButtonElement>('button[aria-label^="Undo"]')!.click());
    await act(async () => {});
    expect(grid()).toContain("supp");
    expect(ask).toHaveBeenCalledOnce();
  });

  it("is read with one name over the repeats of a series, as one step that undo takes back", async () => {
    vi.spyOn(researchApi, "proposal").mockResolvedValue({ ...curve, header: ["dose", "rep", "rep"] });
    const grid = () => container.querySelector('[data-testid="research-table-grid"]')!.textContent;
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste("dose\trep1\trep2\n1\t2\t3\n10\t5\t6");
    await vi.waitFor(() => expect(type()).toContain("XY"));
    expect(grid()).not.toContain("rep1");
    await act(async () => button("Undo: table type")!.click());
    expect(type()).toContain("Column");
    expect(grid()).toContain("rep1");
  });

  it("takes units from a row of their own into its names once the user has said so, as one step that undo takes back", async () => {
    const labelled = (header: string[], groups: { label: string; columns: number[] }[], roles: ("unit" | "comment" | "data" | null)[] = ["unit", null, "data"]) =>
      ({ ...curve, header, labels: { roles, groups, clear: true, refusal: null } });
    const ask = vi.spyOn(researchApi, "proposal").mockImplementation(async (_, __, said) => said?.roles?.[1] === "data"
      ? labelled(["Time (h)", "V (mV)", "V (mV)"], [{ label: "V (mV)", columns: [1, 2] }], said.roles)
      : labelled(["Time (h)", "5 (mV)", "10 (mV)"], [{ label: "5 (mV)", columns: [1] }, { label: "10 (mV)", columns: [2] }]));
    const grid = () => container.querySelector('[data-testid="research-table-grid"]')!.textContent;
    const question = () => document.querySelector('[data-testid="table-labels"]');
    const inside = (name: string) => [...question()!.querySelectorAll("button")].find((item) => item.textContent === name)!;
    const drawn = vi.spyOn(researchChartApi, "draft");
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste("Time\tV\tV\nh\tmV\tmV\n\t5\t10\n0\t1\t2\n2\t3\t4");
    await vi.waitFor(() => expect(question()).not.toBeNull());
    // Nothing of the reading is in the table before it is confirmed.
    expect(type()).toContain("Column");
    expect(grid()).toContain("mV");
    expect(question()!.textContent).toContain("5 (mV)");
    // Only the user knows what the row of numbers is.
    expect(question()!.querySelector('[aria-label="Row 3"]')!.textContent).toBe("Choose");
    expect(inside("Read it this way").disabled).toBe(true);
    await act(async () => { question()!.querySelector('[aria-label="Row 3"]')!.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })); });
    await act(async () => [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((item) => item.textContent === "Data")!.click());
    await vi.waitFor(() => expect(question()!.textContent).toContain("V (mV) × 2"));
    expect(inside("Read it this way").disabled).toBe(false);
    await act(async () => inside("Read it this way").click());
    await vi.waitFor(() => expect(type()).toContain("XY"));
    expect(ask.mock.lastCall![2]).toMatchObject({ roles: ["unit", "data", "data"] });
    expect(grid()).toContain("V (mV)");
    // The server is told that this row is data, so that it does not ask again.
    await vi.waitFor(async () => { await act(async () => {}); expect(JSON.parse(drawn.mock.lastCall![4]).table).toMatchObject({ tableType: "xy", dataRows: [["", "5", "10"]],
      cells: [["Time (h)", "V (mV)", "V (mV)"], ["", "5", "10"], ["0", "1", "2"], ["2", "3", "4"]] }); }, 5_000);
    await act(async () => button("Undo: table type")!.click());
    expect(type()).toContain("Column");
    expect(grid()).not.toContain("V (mV)");
  });

  it("names the axis by what stood above all columns, as the user says it", async () => {
    vi.spyOn(researchApi, "proposal").mockImplementation(async (_, __, said) => ({ ...curve, header: ["Time (h)", "5", "10"],
      labels: { roles: said?.roles ?? ["unit", null, "data"], groups: [{ label: "5", columns: [1] }, { label: "10", columns: [2] }], clear: true, measure: "V (mV)", refusal: null } }));
    const question = () => document.querySelector('[data-testid="table-labels"]');
    const axis = () => [...question()!.querySelectorAll("label")].find((item) => item.textContent === "Name of the value axis")!.parentElement!.querySelector("input")!;
    const drawn = vi.spyOn(researchChartApi, "draft");
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste("Time\tV\tV\nh\tmV\tmV\nDose\t5\t10\n0\t1\t2\n2\t3\t4");
    await vi.waitFor(() => expect(question()).not.toBeNull());
    // Why this row is asked about, until it is said.
    expect(question()!.textContent).toContain("“Dose” may be a condition or number of each column");
    await act(async () => { question()!.querySelector('[aria-label="Row 3"]')!.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })); });
    await act(async () => [...document.querySelectorAll<HTMLElement>('[role="option"]')].find((item) => item.textContent === "Comment")!.click());
    await vi.waitFor(() => expect(question()!.textContent).not.toContain("“Dose” may be"));
    expect(axis().value).toBe("V (mV)");
    await act(async () => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(axis(), "Voltage (mV)"); axis().dispatchEvent(new Event("input", { bubbles: true })); });
    await act(async () => [...question()!.querySelectorAll("button")].find((item) => item.textContent === "Read it this way")!.click());
    await vi.waitFor(async () => { await act(async () => {}); expect(drawn.mock.lastCall!.some((said) => JSON.stringify(said)?.includes("Voltage (mV)"))).toBe(true); }, 5_000);
  });

  it("is read as a file and drawn where its rows are records, and stays as a table", async () => {
    vi.spyOn(researchApi, "proposal").mockResolvedValue({ tableType: "column", kind: "violin", records: true });
    const inspect = vi.spyOn(researchApi, "inspect").mockResolvedValue({ columns: ["weight", "Time", "Chick"], sources: [], rows: 2, proposal: { value: "weight", x: "Time", kind: "xy" } });
    vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: null, data: measured().data! });
    const apply = vi.spyOn(researchApi, "apply").mockResolvedValue({ ...measured(), data: { ...measured().data!, plan: { ...(measured().data!.plan as object), mapping: { value: "weight", x: "Time" } } } } as never);
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: null } as never);
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste("weight\tTime\tChick\n42\t0\t1\n51\t2\t1");
    await vi.waitFor(async () => { await act(async () => {}); expect(container.querySelector<HTMLInputElement>('[data-role="value"] input')?.value).toBe("weight"); }, 5_000);
    expect(inspect).toHaveBeenCalledOnce();
    await vi.waitFor(async () => { await act(async () => {}); expect(apply).toHaveBeenCalledOnce(); });
    await act(async () => button("Table").click());
    expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).toContain("Chick");
  });

  it("keeps what was chosen before the answer came", async () => {
    let answer!: (found: typeof curve) => void;
    vi.spyOn(researchApi, "proposal").mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste(cells);
    await openSetup();
    await act(async () => button("Grouped").click());
    await act(async () => answer(curve));
    expect(type()).toContain("Grouped");
  });

  it("stays a plain table when no answer comes, and is not asked about without names", async () => {
    const ask = vi.spyOn(researchApi, "proposal").mockRejectedValue(new Error("offline"));
    await renderWorkspace("en");
    await act(async () => button("Table").click());
    await paste("1\t2\n3\t4");
    expect(ask).not.toHaveBeenCalled();
    await act(async () => button("Undo: paste at A1")!.click());
    await paste(cells);
    expect(ask).toHaveBeenCalledOnce();
    expect(type()).toContain("Column");
    expect(container.querySelector('[role="alert"]')).toBeNull();
  });

  it("is asked about once in a project made from a paste on the home screen", async () => {
    // A server on the same computer answers before the next picture is on the screen.
    const ask = vi.spyOn(researchApi, "proposal").mockResolvedValue({ tableType: "column", kind: "violin" });
    const saved: ResearchView = { ...emptyView, revisionId: "r1", data: {
      schemaVersion: 1, revisionId: "r1", supported: true, sources: [{ id: "t", name: PASTED_TABLE, sha256: "a".repeat(64), bytes: 9 }], columns: ["WT"],
      plan: { mapping: { value: "value" }, steps: [], exclusions: [], analysisUnit: "experimental_unit", validatePairs: false, pairTimes: [] },
      observations: [], samples: [], history: [], displayedObservations: 0, displayedSamples: 0, previewSampled: false,
      summary: { independentUnits: 1, knownIndependentUnits: 1, samples: 1, observations: 1, states: { observed: 1 }, excluded: 0, includedObserved: 1, unknownIdentity: 0,
        analysisUnit: "experimental_unit", withheldReasons: [], mean: 1, analysisN: 1, pairDeltas: [], pairDirection: [] },
    } };
    vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: draft([["WT"], ["1"]]) } as never);
    markPasted("empty-project");
    await renderWorkspace("en", saved);
    await vi.waitFor(() => expect(ask).toHaveBeenCalledExactlyOnceWith("empty-project", [["WT"], ["1"]]));
    await vi.waitFor(async () => { await act(async () => {}); expect(button("Undo: chart type")).toBeDefined(); }, 5_000);
    // Only the chart was chosen: the saved table is as it was.
    expect(unsaved()).toBe(false);
    await act(async () => root!.unmount()); container.remove();
    await renderWorkspace("en", saved);
    expect(ask).toHaveBeenCalledOnce();
  });

  it("shows files at once as what they seem to hold, and leaves chosen columns alone", async () => {
    const inspected = { columns: ["id", "arm", "weight"], sources: [], rows: 2, proposal: { value: "weight", group: "arm", kind: "violin" as const } };
    vi.spyOn(researchApi, "inspect").mockResolvedValue(inspected);
    const preview = vi.spyOn(researchApi, "preview").mockRejectedValue(new LabVizApiError("Not a number.", 422, "invalid-number"));
    handOver("empty-project", { files: [new File(["id,arm,weight\n1,a,x\n"], "study.csv")] });
    try {
      await renderWorkspace("en");
      await vi.waitFor(async () => { await act(async () => {}); expect(preview).toHaveBeenCalledOnce(); }, 5_000);
      expect(preview.mock.lastCall![1].mapping).toMatchObject({ value: "weight", group: "arm" });
      // What the preview refuses leaves the columns as proposed, to be put right there.
      const source = container.querySelector<HTMLInputElement>('input[accept^=".csv,.tsv"]')!;
      Object.defineProperty(source, "files", { configurable: true, value: [new File(["id,arm,weight\n2,b,3\n"], "other.csv")] });
      await act(async () => { source.dispatchEvent(new Event("change", { bubbles: true })); });
      await vi.waitFor(() => expect(container.textContent).toContain("other.csv"));
      expect(preview).toHaveBeenCalledOnce();
    } finally { forgetHandoff("empty-project"); }
  });

  const inspected = { columns: ["id", "arm", "site", "weight"], sources: [], rows: 2, proposal: { value: "weight", group: "arm", kind: "violin" as const } };
  const choose = async () => {
    const source = container.querySelector<HTMLInputElement>('input[accept^=".csv,.tsv"]')!;
    Object.defineProperty(source, "files", { configurable: true, value: [new File(["id,arm,site,weight\n1,a,b,3\n"], "study.csv")] });
    await act(async () => { source.dispatchEvent(new Event("change", { bubbles: true })); });
    await vi.waitFor(async () => { await act(async () => {}); expect(container.textContent).toContain("study.csv"); }, 5_000);
  };

  it("saves the first file, but not over a table that was typed and is not saved", async () => {
    vi.spyOn(researchApi, "proposal").mockResolvedValue({ tableType: "column", kind: "grouped_strip" });
    vi.spyOn(researchApi, "inspect").mockResolvedValue(inspected);
    vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: null, data: measured().data! });
    const apply = vi.spyOn(researchApi, "apply").mockResolvedValue(measured());
    await renderWorkspace("en");
    await act(async () => button("Files")!.click());
    await choose();
    await vi.waitFor(async () => { await act(async () => {}); expect(apply).toHaveBeenCalledOnce(); }, 5_000);

    await act(async () => root!.unmount()); container.remove(); forgetHandoff("empty-project"); forgetDesktopProject("empty-project");
    await renderWorkspace("en");
    await act(async () => button("Table")!.click());
    await paste("WT\tKO\n77.7\t2\n3\t4");
    await openSetup();
    await act(async () => button("Files")!.click());
    await choose();
    const role = (name: string) => container.querySelector<HTMLInputElement>(`[data-role="${name}"] input`)!.value;
    // The columns are filled in, and nothing is saved until it is asked for.
    await vi.waitFor(async () => { await act(async () => {}); expect(role("value")).toBe("weight"); }, 5_000);
    expect(role("group")).toBe("arm");
    expect(apply).toHaveBeenCalledOnce();
    await act(async () => button("Table")!.click());
    expect(container.querySelector('[data-testid="research-table-grid"]')!.textContent).toContain("77.7");
    forgetHandoff("empty-project");
  });
});
