// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { DesktopSession } from "@/components/layout/desktop-session";
import { PASTED_TABLE, type ResearchView, type WorkbookOrigin } from "@/domain/research-preparation";
import { researchApi, type WorkbookComparison } from "@/lib/api/research-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { useWorkspaceStore } from "@/lib/workspace-store";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { drawnChart } from "./chart/drawn-chart-fixture";
import { ResearchWorkspace } from "./research-workspace";
import { WithBar } from "./shared/bar-fixture";

vi.mock("@/components/common/render-plan-chart", () => ({ RenderPlanChart: () => null }));

const shas = { read: "a".repeat(64), saved: "b".repeat(64), again: "c".repeat(64) };
const origin = (sha256 = shas.read): WorkbookOrigin => ({ file: "assay.xlsx", sheet: "Data", headerRow: 1, sha256 });
const cells = [["WT", "KO"], ["1", "2"], ["3", "4"]];
const excluded = [{ row: 2, column: 1, reason: "Spilled" }];
const view: ResearchView = {
  schemaVersion: 1, supported: true, revisionId: "saved", canUndo: false, canRedo: false, tables: [], measurementsId: "saved", data: {
    schemaVersion: 1, revisionId: "saved", supported: true, sources: [{ id: "s", name: PASTED_TABLE, sha256: shas.read, bytes: 9 }], columns: ["WT", "KO"],
    plan: { mapping: { value: "value" }, steps: [], exclusions: [], analysisUnit: "experimental_unit", validatePairs: false, pairTimes: [] },
    observations: [], samples: [], history: [], displayedObservations: 0, displayedSamples: 0, previewSampled: true,
    summary: { independentUnits: 2, knownIndependentUnits: 2, samples: 2, observations: 2, states: { observed: 2 }, excluded: 0, includedObserved: 2, unknownIdentity: 0,
      analysisUnit: "experimental_unit", withheldReasons: [], mean: 2, analysisN: 2, pairDeltas: [], pairDirection: [] },
  },
};
const none = { total: 0, items: [] };
const at = (value: number) => ({ value, lower: null, upper: null });
const head = { method: "welch_t", methodVersion: "1", unit: "experimental_unit" };
const row = { group: null, other: null, level: null };
/** The answer of the API to a save that changed 4 into 40 and sorted nothing. */
function changed(sha256: string, value = "40", more: Partial<WorkbookComparison> = {}): WorkbookComparison {
  return {
    workbook: origin(sha256), marks: {}, first: false, same: false,
    changes: { cells: { total: 1, items: [{ line: 3, column: "KO", before: "4", after: value, excluded: true }] }, added: none, inserted: none, removed: none,
      reordered: null, renamed: [], columnsAdded: [], columnsRemoved: [], columnsMoved: false, matchedBy: null, unclear: none },
    exclusions: { kept: 1, placed: 0, ended: 0, gone: none }, questions: [],
    data: { mapping: { value: "value", group: "group" }, groups: ["WT", "KO"], levels: [] }, result: null,
    next: { cells: [["WT", "KO"], ["1", "2"], ["3", value]], excluded, struck: [], steps: [], groups: {} }, ...more,
  };
}
const result: WorkbookComparison["result"] = { refusal: null, difference: { before: head, after: head, methodChanged: false, versionChanged: false, unitChanged: false, total: 3, rows: [
  { ...row, kind: "n", name: "n", group: "KO", before: at(2), after: at(3), change: 1 },
  { ...row, kind: "estimate", name: "mean_difference", before: at(1), after: at(19), change: 18 },
  { ...row, kind: "p", name: "comparison", before: at(0.5), after: at(0.04), change: null },
] } };

let root: Root | undefined, container: HTMLDivElement, client: QueryClient;
/** What the desktop program says of the file. */
let link: { name: string; state: string; problem: object | null; sha: string | null } | null;
let asked: { route: string; body: unknown }[];
const compare = vi.spyOn(researchApi, "compareWorkbook");
const linkNow = () => link && { id: "l1", projectId: "project", name: link.name, state: link.state, problem: link.problem, taken: null,
  copy: link.sha && { sha256: link.sha, size: 9, savedUtcSeconds: 1 } };

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  link = { name: "assay.xlsx", state: "linked", problem: null, sha: shas.read };
  asked = [];
  Object.defineProperty(window, "labvizDesktopTransport", { configurable: true, writable: true, value: { url: "http://127.0.0.1:51234/preferences", token: "test-only", workbookLinks: { canChoose: true } } });
  vi.stubGlobal("fetch", vi.fn(async (url: URL | string, options?: RequestInit) => {
    const { pathname } = new URL(String(url), "http://127.0.0.1:51234");
    const json = (value: unknown) => new Response(JSON.stringify(value), { headers: { "Content-Type": "application/json" } });
    if (!pathname.startsWith("/workbook-links")) return json({ operation: null, backups: [] });
    expect((options!.headers as Record<string, string>)["X-LabViz-Desktop"]).toBe("test-only");
    asked.push({ route: pathname.replace("/workbook-links", ""), body: options!.body && JSON.parse(String(options!.body)) });
    if (pathname.endsWith("/content")) return new Response("bytes");
    if (pathname.endsWith("/choose") || pathname.endsWith("/locate")) {
      link = { name: "assay.xlsx", state: "changed", problem: null, sha: link?.sha ?? shas.saved };
      return json({ link: linkNow() });
    }
    if (pathname.endsWith("/unlink")) link = null;
    return json({ canChoose: true, problem: null, links: link ? [linkNow()] : [] });
  }));
  compare.mockReset().mockImplementation(async (_, __, { spec }) => changed(link!.sha!, "40", spec && { result, data: null }));
  vi.spyOn(researchApi, "get").mockResolvedValue(view);
  vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
    batchLabel: "Batch", cells, excluded, workbook: origin() } });
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [], later: 0 });
  vi.spyOn(researchChartApi, "draft").mockImplementation(async (...[, , , , input]) => drawnChart(input));
});
afterEach(async () => {
  await act(async () => root?.unmount()); root = undefined; client?.clear();
  document.body.replaceChildren(); vi.unstubAllGlobals(); delete window.labvizDesktopTransport;
});

async function open(locale: "en" | "zh" = "en", localRuntime = false) {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  useWorkspaceStore.setState({ projectId: "project", loadStatus: "ready" });
  container = document.body.appendChild(document.createElement("div")); root = createRoot(container);
  await act(async () => root!.render(<QueryClientProvider client={client}>
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <DesktopSession localRuntime={localRuntime}><WithBar><ResearchWorkspace projectId="project" /></WithBar></DesktopSession>
    </NextIntlClientProvider></QueryClientProvider>));
}
const button = (name: string) => Array.from(document.querySelectorAll<HTMLButtonElement>("button, [role=menuitem], [role=option]"))
  .find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name);
const click = (name: string) => act(async () => button(name)!.click());
const notice = () => container.querySelector('[data-testid="workbook-changes"]');
const grid = () => Array.from(container.querySelectorAll('[data-testid="research-table-grid"] [role="gridcell"]')).map((cell) => cell.textContent);
const until = (check: () => void) => vi.waitFor(async () => { await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); }); check(); });
/** Another save, and the program asked at once instead of after its two seconds. */
async function save(sha: string | null, more: Partial<NonNullable<typeof link>> = {}) {
  link = { ...link!, state: "changed", sha, ...more };
  await act(async () => { await client.refetchQueries({ queryKey: ["workbook-links"] }); });
}

it.each([["en", "assay.xlsx has changed", "1 cell changed", "Row 3, KO: 4 → 40", "1 exclusion stays with its value"],
  ["zh", "assay.xlsx 有改动", "改动了 1 个单元格", "第 3 行，KO：4 → 40", "1 个排除项仍跟随原来的数值"]] as const)(
  "says after a save what changed and what it does to the result, in %s", async (locale, ...told) => {
    await open(locale);
    await until(() => expect(container.querySelector('[data-testid="linked-workbook"]')!.textContent).toContain("assay.xlsx · Data"));
    expect(compare).not.toHaveBeenCalled();
    await save(shas.saved);
    await until(() => expect(notice()?.querySelector("table")).toBeTruthy());
    for (const words of told) expect(notice()!.textContent).toContain(words);
    // n, the estimate and P, before and after, as the API gives them.
    expect([...notice()!.querySelectorAll("tbody tr")].map((line) => [...line.children].slice(1).map((cell) => cell.textContent)))
      .toEqual([["2", "3"], ["1", "19"], ["0.50", "0.040"].map((text) => expect.stringContaining(text.replace(/0$/, "")))]);
    const [first, second] = compare.mock.calls;
    expect(first![2]).toMatchObject({ sheet: "Data", headerRow: 1, answers: [], table: { cells, excluded, workbook: origin() } });
    expect(first![2].spec).toBeUndefined();
    expect(second![2].spec).toMatchObject({ groupOrder: "table" });
    // Nothing in the table has moved yet.
    expect(grid()).not.toContain("40");
  });

it("keeps the labels it was told of, without the data below them, and the names as they were typed", async () => {
  const labelled = [["Control", "Drug"], ["mV", "mV"], ["1", "2"], ["3", "4"], ["5", "6"]];
  vi.mocked(researchApi.savedTable).mockResolvedValue({ table: { tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
    batchLabel: "Batch", cells: labelled, workbook: origin() } });
  vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => ({ ...drawnChart(input), data: null, refusal: { code: "table-labels-open", message: "", params: { files: 0 } } }) as never);
  const column = { tableType: "column" as const, kind: null };
  const typed = ["Drug rep1", "Drug rep2"];
  const proposal = vi.spyOn(researchApi, "proposal").mockImplementation(async (_, cells, said) => cells.length === labelled.length
    ? { ...column, header: said?.names ?? ["Control (mV)", "Drug (mV)"], labels: { roles: ["unit", "data"], groups: [], clear: true, refusal: null } }
    // What the program would make of these names.
    : { ...column, header: ["Drug", "Drug"] });
  await open();
  await until(() => expect(button("Say what they are")).toBeTruthy());
  await click("Say what they are");
  await until(() => expect(document.querySelector('[data-testid="table-labels"] input[aria-label]')).toBeTruthy());
  const names = [...document.querySelectorAll<HTMLInputElement>('[data-testid="table-labels"] input[aria-label]')];
  for (const [at, name] of typed.entries()) await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(names[at], name);
    names[at]!.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await click("Read it this way");
  await until(() => expect(grid()).toContain("Drug rep1"));
  await until(() => expect(proposal.mock.lastCall![1]).toHaveLength(labelled.length - 1));
  await until(() => expect(grid()).toEqual(expect.arrayContaining(typed)));
  await save(shas.saved);
  await until(() => expect(compare).toHaveBeenCalled());
  expect(compare.mock.calls[0]![2]).toMatchObject({ table: { workbook: { labels: { rows: labelled.slice(0, 2), roles: ["unit"], names: typed } } } });
});

it("takes the save over as one step with its exclusions, and undo brings back both the table and the notice", async () => {
  await open();
  await save(shas.saved);
  await until(() => expect(button("Take over")!.disabled).toBe(false));
  await click("Take over");
  expect(grid()).toContain("40");
  expect(notice()).toBeNull();
  await until(() => expect(asked).toContainEqual({ route: "/take", body: { id: "l1", sha256: shas.saved } }));
  // The chart is drawn from the new values with the same exclusion and the workbook they came from.
  await until(() => expect(JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4] as unknown as string)).toMatchObject({
    table: { cells: [["WT", "KO"], ["1", "2"], ["3", "40"]], excluded, workbook: origin(shas.saved) } }));
  await click("Undo: take over workbook");
  expect(grid()).not.toContain("40");
  expect(button("Undo: take over workbook")).toBeUndefined();
  await until(() => expect(notice()).not.toBeNull());
  await click("Redo: take over workbook");
  expect(grid()).toContain("40");
});

it("has what was taken over, and the version it came from, after the program was killed", async () => {
  const profileId = "killed-linked", transport = window.labvizDesktopTransport!, answered = fetch;
  let initial: unknown = null;
  const start = () => {
    Object.assign(window, { labvizDesktop: { profileId }, labvizDesktopTransport: { ...transport, session: { initial: null, warning: null, runningDraft: true } } });
    vi.stubGlobal("fetch", async (url: URL | string, options?: RequestInit) => {
      const route = new URL(String(url), "http://127.0.0.1:51234").pathname;
      if (route === "/session/draft") initial = JSON.parse(String(options!.body));
      return route.startsWith("/session/") ? new Response(JSON.stringify({ initial, warning: null })) : answered(url, options);
    });
    return open("en", true);
  };
  try {
    await start();
    await save(shas.saved);
    await until(() => expect(button("Take over")!.disabled).toBe(false));
    await click("Take over");
    await until(() => expect(JSON.stringify(initial)).toContain(`"workbook":${JSON.stringify(origin(shas.saved))}`));
    const held = structuredClone(initial) as { entries: object };
    await act(async () => root!.unmount()); document.body.replaceChildren();
    // Another profile and back: this page forgets what it held, as a new process does.
    Object.assign(window, { labvizDesktop: { profileId: "other" } }); initial = null;
    await open("en", true); await act(async () => root!.unmount()); document.body.replaceChildren();

    initial = held;
    await start();
    await until(() => expect(grid()).toContain("40"));
    expect(container.querySelector('[data-testid="desktop-recovery-warning"]')).toBeNull();
    // The data hold this version already, so nothing is offered; undo still goes back.
    expect(notice()).toBeNull();
    await click("Undo: take over workbook");
    expect(grid()).not.toContain("40");
    await until(() => expect(notice()).not.toBeNull());
  } finally { delete window.labvizDesktop; }
});

it("carries what the chart has chosen for a group over to its new name", async () => {
  compare.mockImplementation(async (_, __, { spec }) => changed(shas.saved, "4", { ...(spec && { result }), changes: { ...changed("").changes!, cells: none, renamed: [{ before: "WT", after: "Control" }] },
    next: { cells: [["Control", "KO"], ["1", "2"], ["3", "4"]], excluded, struck: [], steps: [], groups: { WT: "Control" } } }));
  await open();
  await save(shas.saved);
  await until(() => expect(button("Take over")!.disabled).toBe(false));
  expect(notice()!.textContent).toContain("Column WT is now called Control");
  await click("Take over");
  expect(grid()).toContain("Control");
});

it("asks where an excluded value is now, and takes nothing over before it is told", async () => {
  const cell = { row: 2, column: 1, line: 3, name: "KO", value: "4" };
  const options = [{ ...cell, row: 1, line: 2 }, { ...cell, row: 3, line: 4 }];
  compare.mockImplementation(async (_, __, { answers, spec }) => changed(shas.saved, "4", answers.length ? spec && { result }
    : { questions: [{ ...cell, reason: "Spilled", options }], exclusions: { kept: 0, placed: 0, ended: 0, gone: none } }));
  await open();
  await save(shas.saved);
  await until(() => expect(notice()?.querySelector('[role="combobox"]')).toBeTruthy());
  expect(button("Take over")!.disabled).toBe(true);
  expect(notice()!.textContent).toContain("Excluded before: row 3, KO, 4");
  await act(async () => { notice()!.querySelector('[role="combobox"]')!.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })); });
  expect(button("No longer excluded")).toBeTruthy();
  await click("Row 4, KO: 4");
  await until(() => expect(button("Take over")!.disabled).toBe(false));
  expect(compare.mock.lastCall![2].answers).toEqual([{ row: 2, column: 1, to: { row: 3, column: 1 } }]);
  // The question stays, so the choice can be changed.
  expect(notice()!.querySelector('[role="combobox"]')!.textContent).toBe("Row 4, KO: 4");
});

it("compares a count table by the test its chart uses, and names that test", async () => {
  const counts = [["Outcome", "A", "B"], ["Yes", "9", "3"], ["No", "3", "9"]];
  vi.spyOn(researchApi, "savedTable").mockResolvedValue({ table: { tableType: "contingency", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
    batchLabel: "Batch", cells: counts, excluded: [], workbook: origin() } });
  const fisher = { method: "fisher_exact", methodVersion: "2", unit: "observation" };
  compare.mockImplementation(async (_, __, { countMethod }) => changed(shas.saved, "10", { data: null, result: { refusal: null, difference: {
    before: fisher, after: fisher, methodChanged: false, versionChanged: false, unitChanged: false, total: 1,
    rows: [{ ...row, kind: "p", name: "p", before: at(0.0391), after: at(countMethod ? 0.0169 : 0.0281), change: null }] } } }));
  await open();
  const test = () => [...container.querySelectorAll('[role="combobox"]')].find((item) => item.textContent === "Pearson chi-square");
  await until(() => expect(test()).toBeTruthy());
  await act(async () => { test()!.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })); });
  await click("Fisher's exact test");
  await save(shas.saved);
  await until(() => expect(notice()?.querySelector("table")).toBeTruthy());
  expect(compare.mock.lastCall![2].countMethod).toBe("fisher_exact");
  expect(notice()!.querySelector("tbody th")!.textContent).toBe("P · Fisher's exact test");
});

it("shows the last of several saves, also when the answer to an earlier one comes later", async () => {
  let late!: (answer: WorkbookComparison) => void;
  compare.mockImplementationOnce(() => new Promise((resolve) => { late = resolve; }));
  await open();
  await save(shas.saved);
  await until(() => expect(compare).toHaveBeenCalledTimes(1));
  compare.mockImplementation(async () => changed(shas.again, "50", { data: null }));
  await save(shas.again);
  await until(() => expect(notice()?.textContent).toContain("4 → 50"));
  await act(async () => late(changed(shas.saved, "40")));
  expect(notice()!.textContent).toContain("4 → 50");
  await until(() => expect(button("Take over")!.disabled).toBe(false));
  await click("Take over");
  expect(grid()).toContain("50");
});

it("stays quiet about a save that changed nothing here, and about one the user has put aside until the next", async () => {
  compare.mockImplementation(async () => changed(shas.saved, "4", { same: true }));
  await open();
  await save(shas.saved);
  await until(() => expect(compare).toHaveBeenCalled());
  expect(notice()).toBeNull();
  compare.mockImplementation(async () => changed(link!.sha!, "40", { data: null }));
  await save(shas.again);
  await until(() => expect(notice()).not.toBeNull());
  await click("Close");
  await until(() => expect(notice()).toBeNull());
  expect(button("Show changes")).toBeTruthy();
  await save("d".repeat(64));
  await until(() => expect(notice()).not.toBeNull());
});

it("keeps the data and says why when the file is locked, gone or not readable, and locates it again", async () => {
  await open();
  await save(shas.read, { state: "unreadable", problem: { code: "workbook-locked", message: { en: "Another program is using the file.", zh: "其他程序正在使用此文件。" } } });
  await until(() => expect(container.textContent).toContain("Another program is using the file."));
  await save(shas.read, { state: "not-found", problem: { code: "workbook-not-found", message: { en: "The file was moved.", zh: "文件已被移动。" } } });
  await until(() => expect(container.textContent).toContain("The file was moved."));
  await click("Locate file");
  await until(() => expect(asked).toContainEqual({ route: "/locate", body: { id: "l1" } }));
  await until(() => expect(container.textContent).not.toContain("The file was moved."));
  compare.mockRejectedValue(Object.assign(new Error("The workbook has no sheet Data."), { code: "workbook-sheet-gone", params: { sheet: "Data" } }));
  await save(shas.saved, { state: "changed", problem: null });
  await until(() => expect(container.querySelector('[data-testid="workbook-problem"]')?.textContent).toContain("Data"));
  expect(button("Choose sheet and row")).toBeTruthy();
  expect(notice()).toBeNull();
  expect(grid()).toContain("4");
});

it("links a workbook: an empty project takes it at once, and it can be unlinked", async () => {
  link = null;
  vi.mocked(researchApi.get).mockResolvedValue({ ...view, revisionId: null, measurementsId: null, data: null });
  vi.spyOn(researchApi, "workbook").mockResolvedValue({ file: "assay.xlsx", sheets: ["Data"], sheet: "Data", text: "WT\tKO", headerRow: 1 });
  compare.mockImplementation(async () => changed(shas.saved, "40", { first: true, changes: null, exclusions: null, data: null }));
  await open();
  await click("Table");
  await until(() => expect(button("Link workbook")).toBeTruthy());
  await click("Link workbook");
  await until(() => expect(grid()).toContain("40"));
  expect(asked).toContainEqual({ route: "/choose", body: { projectId: "project" } });
  expect(notice()).toBeNull();
  expect(button("Undo: take over workbook")).toBeTruthy();
  await click("Options for assay.xlsx");
  await click("Unlink");
  await until(() => expect(button("Options for assay.xlsx")).toBeUndefined());
  // The data stay when the link goes.
  expect(grid()).toContain("40");
});

it("says that cells changed in LabViz will be replaced", async () => {
  vi.mocked(researchApi.savedTable).mockResolvedValue({ table: { tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
    batchLabel: "Batch", cells, workbook: { ...origin(), edited: true } } });
  await open();
  await save(shas.saved);
  await until(() => expect(notice()?.textContent).toContain("Cells changed in LabViz will be replaced."));
});

it("shows and asks nothing where no file can be followed", async () => {
  Object.defineProperty(window, "labvizDesktopTransport", { configurable: true, value: { url: "http://127.0.0.1:51234/preferences", token: "test-only" } });
  await open();
  expect(grid()).toContain("4");
  expect(button("Link workbook")).toBeUndefined();
  expect(container.querySelector('[data-testid="linked-workbook"]')).toBeNull();
  expect(asked).toEqual([]);
});

it("takes a long table over into the files, with its plan, and shows it as a preview", async () => {
  const plan = { ...view.data!.plan as object, workbook: origin() };
  vi.mocked(researchApi.get).mockResolvedValue({ ...view, data: { ...view.data!, plan, sources: [{ id: "s", name: "assay.xlsx [Data].tsv", sha256: shas.read, bytes: 9 }] } } as never);
  const next = { ...plan, exclusions: [{ observationId: "o2", reason: "Spilled" }], workbook: origin(shas.saved) };
  compare.mockImplementation(async () => changed(shas.saved, "40", { data: null, next: { name: "assay.xlsx [Data].tsv", text: "group\tvalue\nWT\t40", plan: next, groups: {} } }));
  vi.spyOn(researchApi, "inspect").mockResolvedValue({ columns: ["group", "value"], sources: [], rows: 1, proposal: null });
  const preview = vi.spyOn(researchApi, "preview").mockResolvedValue({ token: "t", expectedRevision: "saved", data: view.data! });
  await open();
  await save(shas.saved);
  await until(() => expect(button("Take over")!.disabled).toBe(false));
  expect(compare.mock.lastCall![2]).toMatchObject({ revisionId: "saved", plan });
  await click("Take over");
  await until(() => expect(preview).toHaveBeenCalled());
  const [, sent, files, revision] = preview.mock.lastCall!;
  expect([sent, revision]).toEqual([next, "saved"]);
  expect(files.map(({ name }) => name)).toEqual(["assay.xlsx [Data].tsv"]);
  await until(() => expect(container.textContent).toContain("Preview — not applied"));
  expect(button("Undo: take over workbook")).toBeTruthy();
});
