// @vitest-environment jsdom
import React, { act, Fragment } from "react";
import { createRoot, type Root } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DesktopSession } from "@/components/layout/desktop-session";
import { newChartSettings, withRenamedGroup } from "@/domain/chart-settings";
import { scientificChartSpecSchema, type DraftTable, type ScientificChart } from "@/domain/research-charts";
import { analysisSchema } from "@/domain/research-analysis";
import { WithBar } from "@/features/workspace/shared/bar-fixture";
import type { ChartEditor } from "@/features/workspace/shared/chart-editor";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { drawnChart } from "./drawn-chart-fixture";
import { LIVE_VALUES, ResearchChartWorkspace } from "./research-chart-workspace";
import { WithChartEditor } from "./chart-editor-fixture";

vi.mock("@/components/common/render-plan-chart", () => ({
  RenderPlanChart: ({ plan, onSelect }: { plan: { planHash: string }; onSelect: (ids: string[]) => void }) =>
    <button data-testid="drawing" onClick={() => onSelect(["first"])}>{plan.planHash}</button>,
}));

vi.mock("@/components/common/plan-picture", () => ({ planPicture: async () => "data:," }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root;
let container: HTMLDivElement;
let queryClient: QueryClient;

type ChartsProps = Omit<Parameters<typeof ResearchChartWorkspace>[0], "editor">;
/** What records in the history that the chart shares with its table. */
let shared: ChartEditor;
/** The charts with the settings that the workspace holds for them. */
function Charts(props: ChartsProps) {
  return <WithBar><WithChartEditor onEditor={(editor) => { shared = editor; }}>{(editor) => <ResearchChartWorkspace {...props} editor={editor} />}</WithChartEditor></WithBar>;
}

async function render(locale: "en" | "zh" = "en", fitGroupCount = 2, extra: Partial<ChartsProps> = {}, Wrapper?: typeof Fragment | typeof DesktopSession) {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  queryClient = new QueryClient();
  await show(locale, fitGroupCount, extra, Wrapper);
}

/** Draws the workspace again, with what it holds, for other data. */
async function show(locale: "en" | "zh" = "en", fitGroupCount = 2, extra: Partial<ChartsProps> = {}, Wrapper: typeof Fragment | typeof DesktopSession = Fragment) {
  const groups = ["Control", "Drug", "Third"].slice(0, fitGroupCount);
  const props = { projectId: "project", revisionId: "revision", pending: false, mapping: { x: "Dose", experimentalUnit: "Animal" },
    groups, fitGroupCount, ...extra };
  await act(async () => root.render(<QueryClientProvider client={queryClient}>
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <Wrapper><Charts {...props} /></Wrapper>
    </NextIntlClientProvider>
  </QueryClientProvider>));
}

afterEach(async () => {
  await act(async () => root.unmount());
  queryClient.clear();
  container.remove();
  vi.restoreAllMocks();
});

async function select(label: string, option: string) {
  const field = Array.from(container.querySelectorAll('[role="combobox"]'))
    .find((el) => el.getAttribute("aria-labelledby")?.split(" ")
      .some((id) => document.getElementById(id)?.textContent === label));
  expect(field, label).toBeDefined();
  await act(async () => field!.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
  const choice = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((el) => el.textContent === option);
  expect(choice, option).toBeDefined();
  await act(async () => choice!.click());
}

/** Takes a type of chart in the strip below the figure. */
async function takeType(name: string) {
  const tile = Array.from(container.querySelectorAll<HTMLElement>('[data-testid="chart-types"] button')).find((el) => el.textContent === name);
  expect(tile, name).toBeDefined();
  await act(async () => tile!.click());
}

const checkbox = (label: string) => Array.from(container.querySelectorAll("label"))
  .find((el) => el.textContent === label)?.querySelector("input");

const buttonNamed = (name: string) => Array.from(container.querySelectorAll("button")).find((el) => (el.getAttribute("aria-label") ?? el.textContent) === name);

/** The line under the figure, and what it opens to. */
const line = () => container.querySelector('[data-testid="chart-result"]')!;
const openResults = () => act(async () => line().querySelector<HTMLButtonElement>('button[aria-controls]')!.click());

/** Opens the settings of a part of the figure from the list of them, or goes back to the whole figure. */
async function open(part: string | null) {
  const back = Array.from(container.querySelectorAll("button")).find((el) => ["All settings", "全部设置"].includes(el.textContent!));
  if (back) await act(async () => back.click());
  if (!part) return;
  const row = container.querySelector<HTMLElement>(`[data-part="${part}"]`);
  expect(row, part).not.toBeNull();
  await act(async () => row!.click());
}
async function chooseTest(name: string) {
  await open(null);
  const choice = Array.from(container.querySelectorAll<HTMLElement>('[data-testid="chart-test"] label')).find((el) => el.textContent === name);
  if (!choice) {
    await act(async () => buttonNamed("Other tests")!.click());
    return chooseTest(name);
  }
  await act(async () => choice.querySelector("input")!.click());
}
const chosenTest = () => container.querySelector<HTMLInputElement>('[data-testid="chart-test"] input:checked')?.closest("label")?.textContent;
const listed = (label: string) => Array.from(container.querySelectorAll(`ul[aria-label="${label}"] li`), (row) => row.textContent!.replace(/Control$/, ""));
const moveRow = (name: string, key: "ArrowUp" | "ArrowDown") => act(async () => {
  buttonNamed(`Move ${name}`)!.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
});

async function generate() {
  await vi.waitFor(() => expect(buttonNamed("Save chart")?.disabled).toBe(false));
  await act(async () => buttonNamed("Save chart")!.click());
  // It saves once the drawing of the last change is there.
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 10)); });
    expect(buttonNamed("Saving…")).toBeUndefined();
    expect(container.querySelector("[aria-busy=true]")).toBeNull();
  });
}

function emptyHistory() {
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [], later: 0 });
  vi.spyOn(researchChartApi, "draft").mockImplementation(async (...[, , , , input]) => drawnChart(input));
  return vi.spyOn(researchChartApi, "create").mockRejectedValue({ message: "End of test request" });
}

it("omits a one-sample comparison after the reference value is cleared", async () => {
  const create = emptyHistory();
  await render();
  await chooseTest("One-sample t-test");
  const input = container.querySelector<HTMLInputElement>('input[type="number"]')!;
  const replaceValue = async (value: string) => act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await replaceValue("-2.5");
  await generate();
  expect(create.mock.lastCall?.[2]?.test).toMatchObject({ method: "one_sample_t", mu: -2.5 });
  await replaceValue("");
  await generate();
  expect(create.mock.lastCall?.[2]?.test).toBeNull();
  // The test and its field stay, so a new value can be typed after clearing the old one.
  expect(input.isConnected).toBe(true);
  await replaceValue("3");
  await generate();
  expect(create.mock.lastCall?.[2]?.test).toMatchObject({ method: "one_sample_t", mu: 3 });
});

it.each([
  ["en", "Label formatting for Chart title", "subscript"],
  ["zh", "图表标题的标签格式", "下标"],
] as const)("keeps label formatting examples in a tooltip in %s", async (locale, label, description) => {
  emptyHistory();
  await render(locale);
  await open("title");
  const tip = Array.from(container.querySelectorAll("button"))
    .find((item) => item.getAttribute("aria-label") === label);
  expect(tip).toBeDefined();
  expect(container.textContent).not.toContain("H_{2}O");
  expect(document.querySelector('[role="tooltip"]')).toBeNull();
  await act(async () => tip!.dispatchEvent(new MouseEvent("mouseover", { bubbles: true })));
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    expect(document.querySelector('[role="tooltip"]')?.textContent).toContain(description);
  });
  const examples = document.querySelector('[role="tooltip"]')?.textContent;
  for (const example of ["H_{2}O", "mm^{2}", "*E. coli*"]) expect(examples).toContain(example);
});

it("offers the API fit models and saves the selected nonlinear model", async () => {
  const create = emptyHistory();
  await render();
  await takeType("XY");
  await open("curve");
  for (const label of ["4-parameter logistic (4PL)", "One-phase decay", "One-phase growth", "Michaelis–Menten"]) {
    await select("Fit model", label);
  }
  await generate();
  const spec = create.mock.lastCall?.[2];
  expect(spec).toMatchObject({ kind: "xy", fit: { model: "michaelis_menten" } });
  expect(scientificChartSpecSchema.safeParse(spec).success).toBe(true);
});

it("joins the points of an XY chart by one box, and lets its means stand alone", async () => {
  const create = emptyHistory();
  await render();
  await takeType("XY");
  const toggled = async () => { await act(async () => checkbox("Connecting line")!.click()); await generate(); return create.mock.lastCall?.[2]; };
  expect(checkbox("Connecting line")?.checked).toBe(false);
  expect(await toggled()).toMatchObject({ summary: "mean", joinMeans: true });
  expect(await toggled()).toMatchObject({ summary: "none" });
  await act(async () => buttonNamed("SD")!.click());
  expect(checkbox("Connecting line")?.checked).toBe(true);
  expect(await toggled()).toMatchObject({ summary: "mean_sd", joinMeans: false });
});

it("offers a band and the equation for a line, not for the other curves", async () => {
  const create = emptyHistory();
  await render();
  await takeType("XY");
  await open("curve");
  await select("Fit model", "Straight line");
  await select("Band", "Mean");
  await act(async () => checkbox("Equation and R²")!.click());
  await generate();
  const spec = create.mock.lastCall?.[2];
  expect(spec).toMatchObject({ kind: "xy", fit: { model: "linear", band: "mean", equation: true } });
  expect(scientificChartSpecSchema.safeParse(spec).success).toBe(true);
  await select("Fit model", "Michaelis–Menten");
  expect(checkbox("Equation and R²")).toBeUndefined();
  await generate();
  expect(create.mock.lastCall?.[2]?.fit).toEqual({ model: "michaelis_menten", compareEc50: false });
});

it("can compare EC50 for two 4PL groups and leaves other tests out of the request", async () => {
  const create = emptyHistory();
  await render();
  await takeType("XY");
  await open("curve");
  await select("Fit model", "4-parameter logistic (4PL)");
  await chooseTest("Pearson correlation");
  await open("curve");
  expect(checkbox("Compare EC50")?.disabled).toBe(true);
  await chooseTest("None");
  await open("curve");
  await act(async () => checkbox("Compare EC50")!.click());
  await generate();
  expect(create.mock.lastCall?.[2]).toMatchObject({ fit: { model: "four_parameter_logistic", compareEc50: true }, test: null });
  await select("Fit model", "Michaelis–Menten");
  expect(checkbox("Compare EC50")).toBeUndefined();
  await generate();
  expect(create.mock.lastCall?.[2]?.fit).not.toHaveProperty("compareEc50", true);
});

it("orders the levels the data hold, for charts and tests that set factor B out", async () => {
  const create = emptyHistory();
  const mapping = { group: "arm", experimentalUnit: "mouse", factorB: "day" };
  const shown = (levels: string[]) => act(async () => root.render(<QueryClientProvider client={queryClient}>
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <Charts projectId="project" revisionId="revision" pending={false} mapping={mapping} levels={levels} />
    </NextIntlClientProvider>
  </QueryClientProvider>));
  await render("en", 2, { mapping, levels: ["Day 0", "Day 21"] });
  expect(listed("Order of day")).toEqual([]);
  await takeType("Grouped strip");
  await generate();
  expect(create.mock.lastCall?.[2]?.levelOrder).toBe("table");
  await moveRow("Day 21", "ArrowUp");
  await generate();
  expect(create.mock.lastCall?.[2]?.levelOrder).toEqual(["Day 21", "Day 0"]);
  // Other data: the levels ordered before are gone, so the order is that of the table again.
  await shown(["Low", "High"]);
  expect(listed("Order of day")).toEqual(["Low", "High"]);
  await generate();
  expect(create.mock.lastCall?.[2]?.levelOrder).toBe("table");
});

it("leaves the summary to the server until one is chosen, and can go back", async () => {
  const create = emptyHistory();
  await render("en", 2);
  await takeType("Bar with points");
  await generate();
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("summaryUnit");
  await open("summary");
  await select("Summary mark", "Mean ± SEM");
  await select("Summary unit", "Sample");
  await generate();
  expect(create.mock.lastCall?.[2]).toMatchObject({ summary: "mean_sem", summaryUnit: "sample" });
  await select("Summary mark", "Automatic");
  await generate();
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
  // Points on a numeric axis have no default summary.
  await open(null);
  await takeType("XY");
  await generate();
  expect(create.mock.lastCall?.[2]?.summary).toBe("none");
});

/** The project as the desktop opens it again, with this draft of its chart. */
async function withDesktopDraft(value: object, check: () => Promise<void>) {
  // A profile's drafts are read once.
  const profileId = crypto.randomUUID();
  const initial = {
    format: "labviz-desktop-checkpoint-v1", profileId, route: "/", checkpointId: "one",
    entries: { "chart:project": { version: 1, projectId: "project", base: { research: "revision" }, value } },
  };
  vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json({}));
  Object.assign(window, { labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
  try {
    await render("en", 2, {}, DesktopSession);
    await check();
  } finally {
    Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
  }
}

it("draws a new chart from a desktop draft of 2.6 with this version's defaults, also after undo", async () => {
  const create = emptyHistory();
  const older = { ...newChartSettings(), groupOrder: undefined, kind: "bar_points", summary: "none", summaryUnit: "experimental_unit" };
  const undo = [{ label: { key: "title" }, patch: { ...older, title: "" }, size: 1 }];
  const value = { ...older, title: "Mine", history: { undo, redo: [] }, selectedChartId: null, selectedChartOffset: 0 };
  await withDesktopDraft(value, async () => {
    await vi.waitFor(() => expect(buttonNamed("Save chart")?.disabled).toBe(false));
    const sent = async () => { await generate(); return create.mock.lastCall?.[2]; };
    expect(await sent()).toMatchObject({ kind: "bar_points", title: "Mine", groupOrder: "table" });
    expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
    expect(create.mock.lastCall?.[2]).not.toHaveProperty("summaryUnit");
    await act(async () => Array.from(container.querySelectorAll("button")).find((el) => el.getAttribute("aria-label")?.startsWith("Undo"))!.click());
    expect(await sent()).toMatchObject({ kind: "bar_points", title: "", groupOrder: "table" });
    expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
  });
});

it("draws the groups as the table has them until an order is chosen", async () => {
  const create = emptyHistory();
  const groups = ["Vehicle", "Drug 1", "Drug 10"];
  await render("en", 2, { groups });
  await generate();
  expect(create.mock.lastCall?.[2]?.groupOrder).toBe("table");
  expect(listed("Order of groups")).toEqual(groups);
  await moveRow("Drug 10", "ArrowUp");
  expect(listed("Order of groups")).toEqual(["Vehicle", "Drug 10", "Drug 1"]);
  expect(container.querySelector('ul[aria-label="Order of groups"] + [role="status"]')?.textContent).toBe("Drug 10: 2 of 3");
  await moveRow("Drug 10", "ArrowUp"); await moveRow("Drug 10", "ArrowUp");
  await generate();
  expect(create.mock.lastCall?.[2]?.groupOrder).toEqual(["Drug 10", "Vehicle", "Drug 1"]);
});

it("takes no table of conditions while the chart lies, says why, and still lets one go", async () => {
  emptyHistory();
  await render("en", 2);
  const label = "+ / − table under the axis";
  const turn = async (name: string) => { await open(null); await act(async () => buttonNamed(name)!.click()); await open("xAxis"); };
  await turn("Horizontal");
  expect(checkbox(label)!.disabled).toBe(true);
  // The tip says what the server would answer.
  const tip = () => container.querySelector(`button[aria-label="${label}"]`);
  await act(async () => { tip()!.dispatchEvent(new MouseEvent("mouseover", { bubbles: true })); await new Promise((resolve) => setTimeout(resolve, 200)); });
  expect(document.querySelector('[role="tooltip"]')?.textContent).toBe("A + / − table stands under a vertical chart only. Set the chart to vertical, or remove the table.");
  await turn("Vertical");
  expect(tip()).toBeNull();
  await act(async () => checkbox(label)!.click());
  await turn("Horizontal");
  expect([checkbox(label)!.checked, checkbox(label)!.disabled]).toEqual([true, false]);
  await act(async () => checkbox(label)!.click());
  expect([checkbox(label)!.checked, checkbox(label)!.disabled]).toEqual([false, true]);
});

it("fills in a table of conditions for the groups the data hold, and undoes it", async () => {
  const create = emptyHistory();
  await render("en", 2);
  await open("xAxis");
  await act(async () => checkbox("+ / − table under the axis")!.click());
  // A row without a name cannot be drawn.
  expect(buttonNamed("Save chart")!.disabled).toBe(true);
  const input = container.querySelector<HTMLInputElement>('[role="table"] input')!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, " LPS ");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  const cell = () => container.querySelector<HTMLButtonElement>('[aria-label="LPS · Drug"]')!;
  await act(async () => cell().click());
  expect(cell().getAttribute("aria-pressed")).toBe("true");
  await generate();
  const spec = create.mock.lastCall?.[2];
  expect(spec?.conditions).toEqual({ groups: ["Control", "Drug"], rows: [{ label: "LPS", groups: ["Drug"] }] });
  expect(scientificChartSpecSchema.safeParse(spec).success).toBe(true);
  await act(async () => buttonNamed("Undo: conditions under the axis")!.click());
  expect(cell().getAttribute("aria-pressed")).toBe("false");
  // A group that later data bring is not said to be without the condition until somebody says so.
  await show("en", 3);
  const added = () => container.querySelector<HTMLButtonElement>('[aria-label^="LPS · Third"]')!;
  expect(added().textContent).toBe("");
  await generate();
  expect(create.mock.lastCall?.[2].conditions?.groups).toEqual(["Control", "Drug"]);
  await act(async () => added().click());
  await act(async () => added().click());
  await generate();
  expect(create.mock.lastCall?.[2].conditions).toEqual({ groups: ["Control", "Drug", "Third"], rows: [{ label: "LPS", groups: [] }] });
  // An XY chart has no groups under its axis.
  await open(null);
  await takeType("XY");
  await generate();
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("conditions");
});

it("marks the comparisons of the chosen test on the figure as asked", async () => {
  const create = emptyHistory();
  await render("en", 3, { groups: ["Vehicle", "Low", "High"], mapping: { experimentalUnit: "mouse" } });
  const marks = () => Array.from(container.querySelectorAll('[role="group"][aria-label="Marks on the figure"] button'), (el) => [el.textContent, el.getAttribute("aria-pressed")]);
  expect(marks()).toEqual([]);
  await chooseTest("One-way ANOVA");
  expect(marks()).toEqual([]);
  await chooseTest("One-way ANOVA, Dunnett");
  expect(marks()).toEqual([["Shown", "true"], ["None", "false"]]);
  await chooseTest("One-way ANOVA, Tukey-Kramer"); await generate();
  expect(marks()).toEqual([["All", "true"], ["Control only", "false"], ["None", "false"]]);
  // Nobody chose anything, so the server writes its defaults.
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("marks");
  await act(async () => buttonNamed("Stars")!.click());
  await act(async () => buttonNamed("Control only")!.click());
  await generate();
  expect(create.mock.lastCall?.[2]?.marks).toEqual({ show: "control", label: "stars", control: null });
  await act(async () => buttonNamed("Undo: marks on the figure")!.click());
  await generate();
  expect(create.mock.lastCall?.[2]?.marks).toMatchObject({ show: "all", label: "stars" });
});

it("chooses a test of three groups with its comparisons at once, against the control named in the list", async () => {
  const create = emptyHistory();
  const groups = ["Vehicle", "Low", "High"];
  await render("en", 3, { groups, mapping: { experimentalUnit: "mouse" } });
  expect(chosenTest()).toBe("None");
  const offered = () => Array.from(container.querySelectorAll('[data-testid="chart-test"] label'), (el) => el.textContent);
  expect(offered()).toEqual(["None", "One-way ANOVA", "Welch's ANOVA", "Kruskal-Wallis test",
    "One-way ANOVA, Tukey-Kramer", "Welch's ANOVA, Games-Howell", "Kruskal-Wallis test, Dunn", "One-way ANOVA, Dunnett"]);
  await chooseTest("One-way ANOVA, Dunnett"); await generate();
  // The first of the table, as the list says, until another is named.
  expect(create.mock.lastCall?.[2]?.test).toMatchObject({ method: "one_way_anova", comparisons: "dunnett", control: "Vehicle" });
  await act(async () => Array.from(container.querySelectorAll<HTMLElement>('ul[aria-label="Order of groups"] li button')).find((el) => el.textContent === "Low")!.click());
  await act(async () => buttonNamed("Use as control")!.click());
  await generate();
  expect(create.mock.lastCall?.[2]).toMatchObject({ test: { control: "Low" }, groupOrder: "table" });
  // Normalising begins with the same control.
  await open("yAxis");
  await act(async () => checkbox("Normalise to a control")!.click());
  await generate();
  expect(create.mock.lastCall?.[2]?.normalise).toEqual({ control: "Low", scale: "fold" });
  await act(async () => buttonNamed("Undo: normalisation")!.click());
  await act(async () => buttonNamed("Undo: control")!.click());
  await generate();
  expect(create.mock.lastCall?.[2]?.test).toMatchObject({ control: "Vehicle" });
});

it("goes from a part back to where it was opened from", async () => {
  emptyHistory();
  await render();
  const row = container.querySelector<HTMLElement>('[data-part="title"]')!;
  row.focus();
  await act(async () => row.click());
  expect(document.activeElement).toBe(container.querySelector('input[maxlength="160"]'));
  await act(async () => { document.activeElement!.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })); });
  expect(document.activeElement).toBe(container.querySelector('[data-part="title"]'));
  await open("xAxis");
  expect(document.activeElement?.textContent).toBe("Group axis");
  // A part that another kind of chart does not have leads back to all settings.
  await open("summary"); await open(null);
  await show("en", 2, { place: "files", mapping: { value: "Value", experimentalUnit: "Animal" } });
  await takeType("Paired change");
  expect(container.querySelector('[data-part="summary"]')).toBeNull();
});

const press = (target: Element, key: string, shiftKey = false) => act(async () => {
  target.dispatchEvent(new KeyboardEvent("keydown", { key, ctrlKey: true, shiftKey, bubbles: true, cancelable: true }));
});

it("undoes and redoes chart settings by button and keyboard, each step named, and after a save", async () => {
  emptyHistory();
  await render();
  const shown = () => Array.from(container.querySelectorAll('[role="combobox"]'), (el) => el.textContent);
  expect(buttonNamed("Undo edit")!.disabled).toBe(true);
  await chooseTest("Pearson correlation");
  await open("test");
  await select("Confidence", "99%");
  await generate();
  expect(buttonNamed("Undo: test options")!.disabled).toBe(false);
  await act(async () => buttonNamed("Undo: test options")!.click());
  expect(shown()).toContain("95%");
  // The button clicked is disabled or renamed; the keys act on the page as well as on a control.
  await press(document.body, "z");
  // Without a test the options of one are left.
  expect(chosenTest()).toBe("None");
  expect(buttonNamed("Undo edit")!.disabled).toBe(true);
  // The control that is there now: a redo changes which settings are shown.
  const family = () => container.querySelector('[data-testid="chart-types"] [aria-pressed="true"]')!;
  await press(family(), "y");
  await press(family(), "Z", true);
  expect(chosenTest() ?? shown()).toEqual(expect.arrayContaining(["99%"]));
});

it("takes the text typed into one field as one step and leaves the keys to the field", async () => {
  emptyHistory();
  await render();
  await open("title");
  const title = container.querySelector<HTMLInputElement>('input[maxlength="160"]')!;
  const type = (text: string) => act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(title, text);
    title.dispatchEvent(new Event("input", { bubbles: true }));
  });
  title.focus();
  for (const text of ["D", "Do", "Dose"]) await type(text);
  await press(title, "z");
  expect(title.value).toBe("Dose");
  await act(async () => buttonNamed("Undo: title")!.click());
  expect(title.value).toBe("");
  await act(async () => buttonNamed("Redo: title")!.click());
  expect(title.value).toBe("Dose");
  // Come back to, the field starts another step.
  title.focus(); await type("Dose A"); title.blur(); title.focus(); await type("Dose AB"); title.blur();
  await act(async () => buttonNamed("Undo: title")!.click());
  expect(title.value).toBe("Dose A");
});

it("takes each level moved as its own step, and the keys act on them from its handle", async () => {
  emptyHistory();
  await render("en", 2, { mapping: { group: "arm", experimentalUnit: "mouse", factorB: "day" }, levels: ["Day 0", "Day 7", "Day 21"] });
  await takeType("Grouped strip");
  await moveRow("Day 21", "ArrowUp"); await moveRow("Day 0", "ArrowDown");
  expect(listed("Order of day")).toEqual(["Day 21", "Day 0", "Day 7"]);
  const handle = () => buttonNamed("Move Day 21")!;
  await press(handle(), "z");
  expect(listed("Order of day")).toEqual(["Day 0", "Day 21", "Day 7"]);
  await press(handle(), "z");
  expect(listed("Order of day")).toEqual(["Day 0", "Day 7", "Day 21"]);
});

it("keeps the settings and their steps when the table is saved as another revision", async () => {
  emptyHistory();
  await render();
  await chooseTest("Pearson correlation");
  const show = (revisionId: string) => act(async () => root.render(<QueryClientProvider client={queryClient}>
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <Charts projectId="project" revisionId={revisionId} pending={false} mapping={{ x: "Dose", experimentalUnit: "Animal" }} />
    </NextIntlClientProvider>
  </QueryClientProvider>));
  await show("next");
  expect(chosenTest()).toBe("Pearson correlation");
  await act(async () => buttonNamed("Undo: statistical test")!.click());
  expect(chosenTest()).toBe("None");
});

it("withholds EC50 comparison for three 4PL groups", async () => {
  emptyHistory();
  await render("en", 3);
  await takeType("XY");
  await open("curve");
  await select("Fit model", "4-parameter logistic (4PL)");
  expect(checkbox("Compare EC50")).toBeUndefined();
});

it.each([
  ["en", "The EC50s were not compared: unit E1 has fewer than five distinct doses (Drug).", "at least two units per group"],
  ["zh", "未比较 EC50：实验单位 E1 的不同剂量少于五个 (Drug)。", "每组至少两个单位"],
] as const)("shows each curve's EC50 without a p-value when units cannot be compared, in %s", async (locale, reason, needed) => {
  const spec = scientificChartSpecSchema.parse({ kind: "xy", fit: { model: "four_parameter_logistic", compareEc50: true } });
  const header = { id: "saved", revisionId: "revision", createdAt: "now", spec };
  const analysis = analysisSchema.parse({
    method: "ec50_intervals", methodVersion: "ec50-intervals-v1",
    ec50NotCompared: { reason: "incomplete-unit-curve", group: "Drug", experimentalUnit: "E1" },
    parameters: { alternative: "two-sided", confidence: 0.95, mu: 0, comparisons: "none", control: null, adjustment: "holm", groups: ["Control", "Drug"] },
    seed: 0, analysisUnit: "observation", observationCount: 44, independentUnitCount: 6, repeats: null,
    groups: [{ group: "Control", n: 24 }, { group: "Drug", n: 20 }],
    result: { statistic: null, df: null, p: null, exact: null, estimate: null, curveEc50s: [
      { group: "Control", ec50: 0.08, lower: 0.06, upper: 0.1, level: 0.95 },
      { group: "Drug", ec50: 0.6, lower: -4, upper: 5.2, level: 0.95, undetermined: true },
    ] },
  });
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [header], later: 0 });
  vi.spyOn(researchChartApi, "get").mockResolvedValue({ ...header, resultSha256: "sha", hasPlan: false, observations: 44,
    excluded: 0, totalRows: 44, offset: 0, pairCount: 0, sources: [], rows: [], groups: [], chosenStyles: [], pairs: [], densityMethods: [], analysis });
  await render(locale);
  // Why two curves were not compared stands in the first view.
  expect(container.textContent).toContain(reason);
  await openResults();
  const results = container.querySelector('[data-testid="chart-test-results"]')!;
  const notice = container.querySelector('.MuiAlert-root[role="status"]')?.textContent;
  expect(notice).toContain(reason);
  expect(notice).toContain(needed);
  expect(Array.from(results.querySelectorAll("tbody tr"), (row) => Array.from(row.children, (cell) => cell.textContent)))
    .toEqual([["Control", "0.08", "[0.06, 0.1]", "24"], ["Drug", locale === "zh" ? "0.6（未确定）" : "0.6 (not determined)", "[−4, 5.2]", "20"]]);
  expect(Array.from(results.querySelectorAll("th"), (cell) => cell.textContent)).not.toContain("P");
  expect(results.querySelector('[data-testid="methods-sentence"]')?.textContent).toContain(locale === "zh" ? "未比较" : "were not compared");
});

it("requests AUC for XY using the existing spec and drops it when switching chart families", async () => {
  const create = emptyHistory();
  await render();
  await takeType("XY");
  await open("curve");
  expect(checkbox("Area under the curve (AUC) by experimental unit")).toBeDefined();
  await act(async () => checkbox("Area under the curve (AUC) by experimental unit")!.click());
  await generate();
  const spec = create.mock.lastCall?.[2];
  expect(spec).toMatchObject({ kind: "xy", auc: { baseline: "zero" } });
  expect(scientificChartSpecSchema.safeParse(spec).success).toBe(true);
  await open(null);
  await takeType("Raw points");
  await generate();
  expect(create.mock.lastCall?.[2]?.auc).toBeUndefined();
});

it.each([
  ["en", "Show fit parameters", "Area under the curve (AUC)", "Fit parameters", "95% CI"],
  ["zh", "显示拟合参数", "曲线下面积（AUC）", "拟合参数", "95% 置信区间"],
] as const)("renders saved intervals and per-unit AUC in %s", async (locale, showFit, auc, fit, ci) => {
  const spec = scientificChartSpecSchema.parse({ kind: "xy", fit: { model: "four_parameter_logistic", compareEc50: true }, auc: {} });
  const header = { id: "saved", revisionId: "revision", createdAt: "now", spec };
  const pooled = locale === "zh";
  const analysis = analysisSchema.parse({
    method: pooled ? "ec50_extra_sum_of_squares" : "ec50_per_unit_welch",
    methodVersion: pooled ? "ec50-extra-sum-of-squares-v2" : "ec50-per-unit-welch-v1",
    ec50Fallback: pooled ? { reason: "too-few-units" } : undefined,
    parameters: { alternative: "two-sided", confidence: 0.95, mu: 0, comparisons: "none", control: null, adjustment: "holm", groups: [] },
    seed: 0, analysisUnit: pooled ? "observation" : "experimental_unit", observationCount: 24,
    independentUnitCount: pooled ? null : 6, repeats: null,
    groups: [{ group: "Control", n: 3 }, { group: "Drug", n: 3 }],
    result: { statistic: { name: pooled ? "F" : "t", value: 3 }, df: pooled ? [1, 8] : 4, p: 0.04, exact: null,
      estimate: pooled ? { name: "ec50_difference", value: 1.25, lower: null, upper: null, level: 0.95 }
        : { name: "ec50_ratio", value: 2, lower: 1.3, upper: 2.9, level: 0.95 } },
  });
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [header], later: 0 });
  vi.spyOn(researchChartApi, "get").mockResolvedValue({ ...header, resultSha256: "sha", hasPlan: false, observations: 6,
    excluded: 0, totalRows: 6, offset: 0, pairCount: 0, sources: [], rows: [], groups: [], chosenStyles: [], pairs: [], densityMethods: [], analysis });
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => String(url).endsWith("/artifact/json")
    ? Response.json({ chartId: "saved", revisionId: "revision", result: {
      fits: { confidence: 0.95, curves: [
        { group: "Drug", parameters: [{ name: "EC50", estimate: 2, se: 0.1, lower: 1.7, upper: 2.3 }] },
        { group: "Control", parameters: [{ name: "EC50", estimate: 1, se: 0.1, lower: 0.7, upper: 1.3 }], undetermined: ["EC50"] },
      ] },
      auc: { units: [{ group: "Drug", experimentalUnit: "Mouse-1", area: -12.5, baseline: 0, x: pooled ? [20516, 20518.5] : [1, 2] }] },
      ...(pooled && { xKind: "date" }),
    } })
    : Response.json({ code: "unavailable" }, { status: 404 }));
  await render(locale);
  expect(line().textContent).toContain(pooled ? "F(1, 8) = 3，p = 0.040" : "t(4) = 3, p = 0.040");
  await openResults();
  expect(container.querySelector('[data-testid="chart-test-results"] h3')?.textContent)
    .toBe(pooled ? "EC50 比较" : "EC50 comparison");
  expect(container.textContent).toContain(pooled ? "额外平方和 F 检验" : "Welch t-test on per-unit log10 EC50");
  expect(container.textContent).toContain(pooled ? "每组至少需要两个实验单位" : "Geometric mean EC50 ratio 2 (95% CI 1.3 to 2.9)");
  await open("curve");
  expect(checkbox(showFit)).toBeDefined();
  await act(async () => checkbox(showFit)!.click());
  // Showing them is no change of the chart.
  expect(container.querySelector('[data-testid="chart-state"]')?.textContent).toBe(pooled ? "已保存" : "Saved");
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    expect(container.querySelector(`table[aria-label="${fit}"]`)?.textContent).toContain("[1.7, 2.3]");
  });
  expect(container.textContent).toContain(ci);
  // Only the row of the curve whose data do not determine it is marked.
  const marks = Array.from(container.querySelectorAll(`table[aria-label="${fit}"] tbody tr`), (row) => row.querySelector("button")?.getAttribute("aria-label"));
  expect(marks).toEqual([undefined, pooled ? "数据定不出 EC50" : "EC50 is not determined by the data"]);
  await act(async () => checkbox(showFit)!.click());
  expect(container.querySelector(`table[aria-label="${fit}"]`)).toBeNull();
  const button = Array.from(container.querySelectorAll("button")).find((el) => el.textContent === auc);
  expect(button).toBeDefined();
  await act(async () => button!.click());
  expect(container.querySelector(`table[aria-label="${auc}"]`)?.textContent).toContain("Mouse-1");
  expect(container.textContent).toContain("−12.5");
  // Over dates the range is told as dates, and the area in days.
  expect(container.textContent).toContain(pooled ? "[2026-03-04, 2026-03-06 12:00]" : "[1, 2]");
  expect(container.textContent!.includes("AUC（数值 × 天）")).toBe(pooled);
});

it.each([[0.99, "1", true], [0.95, "1", false], [0.99, "2", false]])("offers to save a Dunnett chart again only for the wide intervals of 2.6 (%s, version %s)", async (confidence, methodVersion, asked) => {
  const spec = scientificChartSpecSchema.parse({ kind: "grouped_strip", locale: "en", test: { method: "one_way_anova", unit: "observation", comparisons: "dunnett", control: "Vehicle", confidence } });
  const header = { id: "saved", revisionId: "revision", createdAt: "now", spec };
  const analysis = analysisSchema.parse({
    method: "one_way_anova", methodVersion,
    parameters: { alternative: "two-sided", confidence, mu: 0, comparisons: "dunnett", control: "Vehicle", adjustment: "holm", groups: ["Vehicle", "Drug", "Dye"] },
    seed: 0, analysisUnit: "observation", observationCount: 9, independentUnitCount: null, repeats: null,
    groups: ["Vehicle", "Drug", "Dye"].map((group) => ({ group, n: 3 })),
    result: { statistic: { name: "F", value: 3 }, df: [2, 6], p: 0.04, exact: null, estimate: null },
  });
  const create = emptyHistory();
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [header], later: 0 });
  vi.spyOn(researchChartApi, "get").mockResolvedValue({ ...header, resultSha256: "sha", hasPlan: false, observations: 9,
    excluded: 0, totalRows: 9, offset: 0, pairCount: 0, sources: [], rows: [], groups: [], chosenStyles: [], pairs: [], densityMethods: [], analysis });
  await render();
  expect(container.querySelector('[data-testid="chart-state"]')?.textContent).toBe("Saved");
  await openResults();
  expect(!!container.querySelector('[data-testid="chart-test-inexact"]')).toBe(asked);
  expect(buttonNamed("Save chart")!.disabled).toBe(!asked);
  if (!asked) return;
  await generate();
  expect(create.mock.lastCall?.[2]).toMatchObject({ test: { comparisons: "dunnett", confidence: 0.99 } });
});

it("changes the group of the normalisation and the control of the test each alone, and both by one action", async () => {
  const create = emptyHistory();
  const groups = ["Untreated", "Vehicle", "Drug"];
  await render("en", 2, { groups });
  await chooseTest("One-way ANOVA, Dunnett");
  await open("yAxis");
  await act(async () => checkbox("Normalise to a control")!.click());
  const type = async (label: string, text: string) => {
    const field = Array.from(container.querySelectorAll("label")).find((el) => el.textContent === label)!;
    const input = document.getElementById(field.htmlFor) as HTMLInputElement;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, text);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
  };
  const sent = async () => { await generate(); const spec = create.mock.lastCall![2]; return [spec.normalise!.control, spec.test!.control]; };
  const noted = async () => { await open(null); return Array.from(container.querySelectorAll('ul[aria-label="Order of groups"] li'), (row) => row.textContent).filter((text) => text!.endsWith("Control")); };
  expect(await sent()).toEqual(["Untreated", "Untreated"]);
  await type("Control group", "Vehicle");
  expect(await sent()).toEqual(["Vehicle", "Untreated"]);
  expect(await noted()).toEqual(["UntreatedControl"]);
  await open("test");
  await type("Control", "Drug");
  expect(await sent()).toEqual(["Vehicle", "Drug"]);
  expect(await noted()).toEqual(["DrugControl"]);
  // The control of the test can still be made that of the normalisation too.
  await open(null);
  await act(async () => Array.from(container.querySelectorAll<HTMLElement>('ul[aria-label="Order of groups"] li button')).find((el) => el.textContent!.startsWith("Drug"))!.click());
  await act(async () => buttonNamed("Use as control")!.click());
  expect(await sent()).toEqual(["Drug", "Drug"]);
  expect(buttonNamed("Use as control")).toBeUndefined();
});

describe("the figure on the screen and what is saved", () => {
  const table: DraftTable = { tableType: "column", replicates: "experimental_units", unit: "mV", xUnit: "unspecified", rowHeader: "X",
    cells: [["Control", "Drug"], ["1", "2"]], steps: [], analysisUnit: "experimental_unit", batchLabel: "Plate" };
  const drawing = () => container.querySelector('[data-testid="drawing"]')?.textContent;
  const state = () => container.querySelector('[data-testid="chart-state"]')?.textContent;
  const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 200)); });
  const analysis = (p: number) => analysisSchema.parse({
    method: "welch_t", methodVersion: "welch-t-v1",
    parameters: { alternative: "two-sided", confidence: 0.95, mu: 0, comparisons: "none", control: null, adjustment: "holm", groups: ["Control", "Drug"] },
    seed: 0, analysisUnit: "experimental_unit", observationCount: 6, independentUnitCount: 6, repeats: null,
    groups: [{ group: "Control", n: 3 }, { group: "Drug", n: 3 }],
    result: { statistic: { name: "t", value: 3 }, df: 4, p, exact: null, estimate: null },
  });
  const saved = (id: string, spec: object, revisionId = "revision") => ({ id, revisionId, createdAt: "now", spec, resultSha256: `sha-${id}`, hasPlan: false,
    observations: 6, excluded: 0, totalRows: 6, offset: 0, pairCount: 0, sources: [], rows: [], groups: [], chosenStyles: [], pairs: [], densityMethods: [], analysis: null }) as unknown as ScientificChart;
  const title = async (text: string) => {
    if (!container.querySelector('input[maxlength="160"]')) await open("title");
    const field = container.querySelector<HTMLInputElement>('input[maxlength="160"]')!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(field, text);
      field.dispatchEvent(new Event("input", { bubbles: true }));
    });
  };

  it("saves the table and then the chart of its revision, once for two clicks", async () => {
    const create = emptyHistory();
    create.mockImplementation(async (_, revisionId, spec) => saved("new", spec, revisionId));
    let finish!: (revision: string) => void;
    const saveTable = vi.fn(() => new Promise<string | null>((resolve) => { finish = resolve; }));
    await render("en", 2, { table, saveTable, values: 2 });
    await settle();
    expect(JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]).table).toEqual(table);
    await act(async () => buttonNamed("Save chart")!.click());
    await act(async () => buttonNamed("Saving…")!.click());
    expect(saveTable).toHaveBeenCalledOnce();
    expect(create).not.toHaveBeenCalled();
    await act(async () => finish("next"));
    await show("en", 2, { revisionId: "next" });
    await settle();
    expect(create).toHaveBeenCalledExactlyOnceWith("project", "next", expect.objectContaining({ kind: "grouped_strip" }));
    expect(saveTable).toHaveBeenCalledOnce();
    expect(state()).toBe("Saved");
    expect(buttonNamed("Save chart")!.disabled).toBe(true);
  });

  it("lets an open part be left while the chart is being saved, and changes nothing meanwhile", async () => {
    let finish!: (chart: ScientificChart) => void;
    const create = emptyHistory();
    create.mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    await render(); await open("title"); await settle();
    const field = () => container.querySelector<HTMLInputElement>('input[maxlength="160"]');
    await act(async () => buttonNamed("Save chart")!.click());
    await vi.waitFor(() => expect(create).toHaveBeenCalledOnce());
    expect(field()!.matches(":disabled")).toBe(true);
    await open(null);
    expect(field()).toBeNull();
    await act(async () => finish(saved("new", create.mock.lastCall![2])));
    expect(field()).toBeNull();
    expect(state()).toBe("Saved");
  });

  it("keeps the fitted numbers it has drawn when the chart is saved", async () => {
    const fit = { kind: "scatter_fit", title: "Fit", locale: "en", jitterSeed: "s", fit: { model: "linear" } };
    const fits = { confidence: 0.95, curves: [{ group: "Drug", parameters: [{ name: "slope", estimate: 2, se: 0.1, lower: 1.7, upper: 2.3 }] }] };
    emptyHistory().mockImplementation(async () => ({ ...saved("new", fit), hasPlan: true, resultSha256: "of:" }));
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => {
      const drawn = drawnChart(input);
      return { ...drawn, chart: { ...drawn.chart, spec: fit, fits } } as never;
    });
    const details = vi.spyOn(researchChartApi, "details");
    await render("en", 2); await settle();
    await openResults();
    const table = () => container.querySelector('table[aria-label="Fit parameters"]');
    const before = table();
    expect(before?.textContent).toContain("slope");
    await generate(); await settle();
    expect(state()).toBe("Saved");
    expect(table()).toBe(before);
    expect(details).not.toHaveBeenCalled();
  });

  it("saves nothing while the comparison is refused, also when that is told after the click", async () => {
    const create = emptyHistory();
    const saveTable = vi.fn(async () => "next");
    const refusal = { code: "stats-too-few", message: "Too few values.", params: {} };
    let answer!: (view: object) => void;
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , part, input]) => (part === "plan" ? drawnChart(input, { pending: true })
      : new Promise((resolve) => { answer = resolve as never; })));
    await render("en", 2, { table, saveTable, values: 2 }); await settle();
    await act(async () => buttonNamed("Save chart")!.click());
    expect(buttonNamed("Saving…")).toBeDefined();
    expect(saveTable).not.toHaveBeenCalled();
    await act(async () => answer({ superseded: false, sequence: 1, refusal, data: null })); await settle();
    expect(container.querySelector('[data-testid="chart-refusal"]')?.textContent).toContain("No result: ");
    expect(drawing()).toBe("of:");
    expect(buttonNamed("Save chart")!.disabled).toBe(true);
    expect(saveTable).not.toHaveBeenCalled();
    expect(create).not.toHaveBeenCalled();
  });

  it.each([
    ["a small table while another tab is shown", 2, true], ["a large table that was not redrawn", 20_000, false], ["a large table while another tab is shown", 20_000, true],
  ])("waits for the comparison of %s before it saves", async (_, values, leaves) => {
    const refusal = { code: "stats-too-few", message: "Too few values.", params: {} };
    for (const refused of [true, false]) {
      const create = emptyHistory();
      create.mockImplementation(async (_, revisionId, spec) => saved("new", spec, revisionId));
      const saveTable = vi.fn(async () => "next");
      let answer!: () => void;
      vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , part, input]) => (part === "plan" ? drawnChart(input, { pending: true })
        : new Promise((resolve) => { answer = () => resolve(refused ? { superseded: false, sequence: 1, refusal, data: null } as never : drawnChart(input)); })));
      const cancel = vi.spyOn(researchChartApi, "cancelDraft").mockResolvedValue({ status: "cancelled" } as never);
      await render("en", 2, { table, saveTable, values }); await settle();
      await act(async () => buttonNamed("Save chart")!.click()); await settle();
      if (leaves) { await show("en", 2, { table, saveTable, values, active: false }); await settle(); }
      expect(saveTable).not.toHaveBeenCalled();
      expect(cancel).not.toHaveBeenCalled();
      await act(async () => answer()); await settle();
      expect(saveTable).toHaveBeenCalledTimes(refused ? 0 : 1);
      expect(create).toHaveBeenCalledTimes(refused ? 0 : 1);
      if (leaves) { await show("en", 2, refused ? { table, saveTable, values } : { revisionId: "next" }); await settle(); }
      // A small table is asked about again when it is looked at again.
      if (refused) { await act(async () => answer()); await settle(); }
      expect(buttonNamed("Saving…")).toBeUndefined();
      expect(!!container.querySelector('[data-testid="chart-refusal"]')).toBe(refused);
      if (refused) { await act(async () => root.unmount()); container.remove(); vi.restoreAllMocks(); }
    }
  });

  it("saves no chart when its table could not be saved, and keeps the draft", async () => {
    const create = emptyHistory();
    await render("en", 2, { table, saveTable: async () => null, values: 2 });
    await title("Mine"); await generate();
    expect(create).not.toHaveBeenCalled();
    expect(drawing()).toBe("of:Mine");
    expect(state()).toBe("Not saved");
    expect(buttonNamed("Save chart")!.disabled).toBe(false);
  });

  it("says that only the chart is missing when it fails after its table", async () => {
    emptyHistory();
    await render("en", 2, { table, saveTable: async () => "next", values: 2 });
    await settle(); await generate();
    expect(container.textContent).toContain("The table is saved, the chart is not: End of test request");
    expect(buttonNamed("Save chart")!.disabled).toBe(false);
  });

  it("shows no result of an earlier drawing while the next is computed", async () => {
    emptyHistory();
    const answers: ((change: object) => void)[] = [];
    vi.mocked(researchChartApi.draft).mockImplementation((...[, , , , input]) => new Promise((resolve) => {
      answers.push((change) => { const drawn = drawnChart(input); resolve({ ...drawn, ...change, chart: { ...drawn.chart, ...("chart" in change ? change.chart as object : {}) } }); });
    }));
    await render(); await settle();
    await act(async () => answers[0]!({ chart: { analysis: analysis(0.0123) } }));
    expect(line().textContent).toContain("Welch's t-test");
    expect(line().textContent).toContain("t(4) = 3, p = 0.012");
    expect(line().textContent).toContain("n = 3, 3");
    await openResults();
    const results = () => container.querySelector<HTMLElement>('[data-testid="chart-test-results"]')!;
    expect(results().textContent).toContain("0.012");
    expect(getComputedStyle(results().parentElement!).visibility).toBe("visible");
    await title("Next"); await settle();
    expect(getComputedStyle(results().parentElement!).visibility).toBe("hidden");
    expect(line().textContent).toContain("Computing…");
    expect(line().textContent).not.toContain("p =");
    await act(async () => answers[1]!({ pending: true })); await settle();
    // The new drawing is there; its comparison is not.
    expect(drawing()).toBe("of:Next");
    expect(getComputedStyle(results().parentElement!).visibility).toBe("hidden");
    expect(line().textContent).toContain("Computing…");
    expect(line().textContent).not.toContain("p =");
    await act(async () => answers[2]!({ chart: { analysis: analysis(0.4567) } }));
    expect(line().textContent).toContain("p = 0.4567");
    expect(results().textContent).toContain("0.4567");
    expect(results().textContent).not.toContain("0.012");
    expect(getComputedStyle(results().parentElement!).visibility).toBe("visible");
    expect(container.textContent).not.toContain("Computing…");
  });

  it("keeps the figure and names the cell when the table cannot be read", async () => {
    emptyHistory();
    await render("en", 2, { table, values: 2 }); await settle();
    const refusal = { code: "decimal-comma", message: "Cell B2 has a decimal comma.", params: {} };
    vi.mocked(researchChartApi.draft).mockResolvedValue({ superseded: false, sequence: 2, refusal, data: null } as never);
    await show("en", 2, { table: { ...table, cells: [["Control", "Drug"], ["1", "2,5"]] }, values: 2 }); await settle();
    expect(drawing()).toBe("of:");
    expect(container.querySelector('[data-testid="chart-refusal"]')?.textContent).toContain("Not drawn: ");
    expect(buttonNamed("Save chart")!.disabled).toBe(true);
  });

  it("names the exclusions that found no value in their cell", async () => {
    emptyHistory();
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => (
      { ...drawnChart(input), exclusionNotice: { code: "exclusions-unplaced", cells: [[9, 0], [2, 1]] } }));
    await render("en", 2, { table, values: 2 }); await settle();
    expect(container.querySelector('[data-testid="chart-exclusions-unplaced"]')?.textContent).toContain("A10, B3");
  });

  it("says when quantities of different units are drawn together", async () => {
    emptyHistory();
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => ({ ...drawnChart(input), unlike: ["Temperature (C)", "Nitrate"] }));
    await render("en", 2, { table, values: 2 }); await settle();
    expect(container.querySelector('[data-testid="chart-unlike"]')?.textContent).toContain("Temperature (C), Nitrate");
  });

  it("counts the known samples of a group only where the table names samples", async () => {
    emptyHistory();
    const groups = [["A", 0], ["B", 2]].map(([label, knownSamples]) => ({ label, observations: 3, knownSamples, unknownSamples: 0, independentUnits: null, summary: null, summaryN: null }));
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => {
      const drawn = drawnChart(input);
      return { ...drawn, chart: { ...drawn.chart, groups } } as never;
    });
    await render(); await settle();
    await openResults();
    expect(container.textContent).toContain("A · Independent units: unknown · Observations: 3");
    expect(container.textContent).toContain("B · Independent units: unknown · Known samples: 2 · Observations: 3");
  });

  it("offers to leave out the values of a file that have no group", async () => {
    emptyHistory();
    const groups = [{ label: "bc", observations: 3 }, { label: null, observations: 4 }];
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => {
      const drawn = drawnChart(input);
      return { ...drawn, chart: { ...drawn.chart, groups: groups.map((group) => ({ ...group, knownSamples: 0, unknownSamples: 0, independentUnits: null, summary: null, summaryN: null })) } } as never;
    });
    const onReadTable = vi.fn(), notice = () => container.querySelector('[data-testid="chart-ungrouped"]');
    await render("en", 2, { place: "files", onReadTable }); await settle();
    expect(notice()?.textContent).toContain("4 values have no group");
    await act(async () => notice()!.querySelector("button")!.click());
    expect(onReadTable).toHaveBeenCalledExactlyOnceWith("leftOut");
  });

  it("offers to ask again after a failure, not after a refusal", async () => {
    emptyHistory();
    vi.mocked(researchChartApi.draft).mockRejectedValue(new LabVizApiError("Enter two timepoints.", 422, "of-the-settings"));
    await render(); await settle();
    expect(container.querySelector('[data-testid="chart-refusal"]')?.textContent).toBe("Not drawn: Enter two timepoints.");
    vi.mocked(researchChartApi.draft).mockRejectedValue(new LabVizApiError("Service stopped.", 503));
    await title("Next"); await settle();
    expect(buttonNamed("Retry")).toBeDefined();
  });

  it("asks before it draws more than ten thousand values", async () => {
    emptyHistory();
    await render("en", 2, { values: 10_000 }); await settle();
    expect(buttonNamed("Redraw")).toBeUndefined();
    expect(researchChartApi.draft).toHaveBeenCalledOnce();
    await show("en", 2, { values: 10_001 });
    await title("Large"); await settle();
    expect(researchChartApi.draft).toHaveBeenCalledOnce();
    await act(async () => buttonNamed("Redraw")!.click()); await settle();
    expect(drawing()).toBe("of:Large");
    expect(buttonNamed("Redraw")!.disabled).toBe(true);
  });

  it("draws the first chart of a large table unasked and with its comparison, and no change after it", async () => {
    emptyHistory();
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , part, input]) => ({ ...drawnChart(input), pending: part === "plan" }));
    await render("en", 2, { values: 50_000 }); await settle();
    expect(drawing()).toBeDefined();
    expect(vi.mocked(researchChartApi.draft).mock.calls.map(([, , , part]) => part)).toEqual(["plan", "results"]);
    expect(buttonNamed("Redraw")!.disabled).toBe(true);
    await title("Changed"); await settle();
    expect(researchChartApi.draft).toHaveBeenCalledTimes(2);
    expect(buttonNamed("Redraw")!.disabled).toBe(false);
  });

  /** Answers as the API does: with the groups of the table that was sent, after `ready`. */
  const readsTable = (ready: () => Promise<void> = async () => {}) => vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => {
    await ready();
    return { ...drawnChart(input), data: { mapping: {}, groups: JSON.parse(input).table.cells[0], levels: [] } };
  });
  const chosenFor = (name: string) => ({
    groupOrder: [name, "Control"], marks: { show: "control", label: "p", control: name }, categoryStyles: [{ group: name, color: "#c00000", marker: "o" }],
    conditions: { groups: ["Control", name], rows: [{ label: "LPS", groups: [name] }] },
  });
  const chooseFor = (name: string) => act(async () => shared.change({ kind: "bar_points", control: name, groupOrder: [name, "Control"], marks: { show: "control", label: "p" },
    styles: [{ group: name, color: "#c00000", marker: "o" }], conditions: { groups: ["Control", name], rows: [{ label: "LPS", groups: [name] }] } }, true));
  const renamed: DraftTable = { ...table, cells: [["Control", "KO"], ["1", "2"]] };

  it.each([2, 20_000])("saves what the settings show after a header was renamed, of %d values", async (values) => {
    const create = emptyHistory();
    create.mockImplementation(async (_, revisionId, spec) => saved("new", spec, revisionId));
    let arrive = () => {};
    readsTable();
    await render("en", 2, { table, saveTable: async () => "next", values }); await settle();
    await chooseFor("Drug"); await settle();
    if (values > 2) { await act(async () => buttonNamed("Redraw")!.click()); await settle(); }
    readsTable(() => new Promise((resolve) => { arrive = resolve; }));
    await act(async () => shared.change(withRenamedGroup(shared.settings, "Drug", "KO"), true));
    await show("en", 2, { table: renamed, saveTable: async () => "next", values });
    await act(async () => buttonNamed("Save chart")!.click());
    for (let turn = 0; turn < 3; turn += 1) { await settle(); await act(async () => arrive()); }
    await settle();
    expect(create).toHaveBeenCalledExactlyOnceWith("project", "next", expect.objectContaining(chosenFor("KO")));
  });

  it("redraws a large table with what was chosen for its groups by one click", async () => {
    emptyHistory(); readsTable();
    await render("en", 2, { table, values: 20_000 }); await settle();
    await act(async () => buttonNamed("Redraw")!.click()); await settle();
    await chooseFor("KO");
    await show("en", 2, { table: renamed, values: 20_000 }); await settle();
    await act(async () => buttonNamed("Redraw")!.click()); await settle(); await settle();
    expect(JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4])).toMatchObject({ table: { cells: renamed.cells }, spec: chosenFor("KO") });
    expect(buttonNamed("Redraw")!.disabled).toBe(true);
    // Another change is again drawn only when it is asked for.
    const calls = vi.mocked(researchChartApi.draft).mock.calls.length;
    await title("Next"); await settle();
    expect(researchChartApi.draft).toHaveBeenCalledTimes(calls);
  });

  it.each([503, 429])("leaves a way on when the comparison of more than ten thousand values fails with %d", async (status) => {
    const create = emptyHistory();
    create.mockImplementation(async (_, revisionId, spec) => saved("new", spec, revisionId));
    const saveTable = vi.fn(async () => "next");
    let failing = true;
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , part, input]) => {
      if (part === "plan") return drawnChart(input, { pending: true });
      if (failing) throw new LabVizApiError("Not now.", status);
      return drawnChart(input);
    });
    await render("en", 2, { table, saveTable, values: 20_000 }); await settle();
    await act(async () => buttonNamed("Redraw")!.click()); await settle();
    expect(drawing()).toBe("of:");
    expect(container.querySelector('[data-testid="chart-refusal"]')?.textContent).toContain("No result: ");
    failing = false;
    await act(async () => buttonNamed("Retry")!.click()); await settle();
    expect(container.querySelector('[data-testid="chart-refusal"]')).toBeNull();
    await generate();
    expect(create).toHaveBeenCalledOnce();
  });

  it("says what is drawn and its n where nothing is tested, and which values are left out", async () => {
    emptyHistory();
    let answer: object = {};
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => {
      const drawn = drawnChart(input);
      return { ...drawn, columns: ["Control", "Drug"], excludedCells: [{ cell: [0, 3, 1], text: "0.51", reason: "spilled" }],
        chart: { ...drawn.chart, spec: { ...(drawn.chart.spec as object), kind: "bar_points", summary: "mean_sd" }, observations: 11, ...answer } } as never;
    });
    const drawnWith = async (chart: object, name: string) => { answer = chart; await title(name); await settle(); return line().querySelector('[data-testid="chart-result-text"]')!.textContent; };
    const units = (...n: number[]) => n.map((count) => ({ n: [count, count], readings: [count, count] }));
    await render(); await settle();
    expect(await drawnWith({ counts: units(6, 5) }, "a")).toBe("Mean ± SDn = 6, 5");
    expect(await drawnWith({ counts: [{ n: [3, 4], readings: [6, 8] }] }, "b")).toBe("Mean ± SDn = 3–4 (11 readings)");
    // Readings that share a unit are not independent, so no n is claimed.
    expect(await drawnWith({ counts: [{ n: null, readings: [11, 11] }] }, "c")).toBe("Mean ± SD11 readings");
    expect(await drawnWith({}, "d")).toBe("Mean ± SD11 values");
    expect(await drawnWith({ counts: units(6, 5), excluded: 1 }, "e")).toBe("Mean ± SDn = 6, 51 excluded");
    await act(async () => buttonNamed("1 excluded")!.click());
    expect(document.querySelector('ul[aria-label="Excluded values"]')!.textContent).toBe("Drug, row 4 · 0.51 · spilled");
  });

  it("asks a saved chart for its excluded values when they are looked at", async () => {
    emptyHistory();
    const chart = { ...saved("first", { kind: "grouped_strip", title: "First", locale: "en", summary: "none", jitterSeed: "s" }), excluded: 1 } as ScientificChart;
    vi.mocked(researchChartApi.list).mockResolvedValue({ charts: [chart], later: 0 });
    const get = vi.spyOn(researchChartApi, "get").mockImplementation(async (_, __, offset) => offset === 6
      ? { ...chart, offset, rows: [{ lineage: [{ sourceId: "s", row: 4, column: "Drug" }], reportedText: "0.51", exclusionReason: "spilled" }] } as unknown as ScientificChart : chart);
    await render(); await settle();
    expect(get).toHaveBeenCalledOnce();
    await act(async () => buttonNamed("1 excluded")!.click()); await settle();
    expect(document.querySelector('ul[aria-label="Excluded values"]')!.textContent).toBe("Drug, row 4 · 0.51 · spilled");
  });

  it("does not give up a copy of the figure when another tab is shown", async () => {
    emptyHistory();
    vi.spyOn(researchChartApi, "draftPicture").mockReturnValue(new Promise(() => {}));
    const cancel = vi.spyOn(researchChartApi, "cancelDraft").mockResolvedValue({ status: "cancelled" } as never);
    await render(); await settle();
    await act(async () => buttonNamed("Copy figure")!.click());
    await show("en", 2, { active: false }); await settle();
    expect(buttonNamed("Copy figure")).toBeUndefined();
    expect(cancel).not.toHaveBeenCalled();
    await show(); await settle();
    expect(buttonNamed("Copy figure")!.getAttribute("aria-busy")).toBe("true");
  });

  it("opens its own chart in a project that a later version saved one in, and says what is missing", async () => {
    emptyHistory();
    const own = saved("own", { kind: "bar_points", title: "Own", locale: "en", jitterSeed: "s" });
    vi.mocked(researchChartApi.list).mockResolvedValue({ charts: [own], later: 1 });
    const get = vi.spyOn(researchChartApi, "get").mockResolvedValue(own);
    // The one open last was the later version's.
    await withDesktopDraft({ ...newChartSettings(), kind: "peaks", selectedChartId: "later" }, async () => {
      await settle();
      expect(get.mock.calls.map(([, id]) => id)).toEqual(["own"]);
      expect(container.querySelector('[data-testid="later-charts"]')!.textContent).toBe("Not shown: 1 chart saved by a later version of LabViz. Open it with that version.");
    });
  });

  it.each([[false, "Own", "Saved"], [true, "Theirs, changed", "Restored, not saved"]] as const)(
    "shows its own chart with its own settings where a later version's was open last (changed: %s)", async (unsaved, named, state) => {
      emptyHistory();
      const own = saved("own", { kind: "bar_points", title: "Own", locale: "en", jitterSeed: "s" });
      vi.mocked(researchChartApi.list).mockResolvedValue({ charts: [own], later: 1 });
      vi.spyOn(researchChartApi, "get").mockResolvedValue(own);
      const openedSettings = { ...newChartSettings(), title: "Theirs" };
      const theirs = { ...openedSettings, title: unsaved ? "Theirs, changed" : "Theirs", selectedChartId: "later", openedSettings, unsaved };
      await withDesktopDraft(theirs, async () => {
        await settle();
        expect(container.querySelector('[data-testid="chart-state"]')?.textContent).toBe(state);
        await open("title");
        expect(container.querySelector<HTMLInputElement>('input[maxlength="160"]')!.value).toBe(named);
      });
    });

  it("says that a draft was restored until it is saved", async () => {
    emptyHistory();
    vi.spyOn(researchChartApi, "create").mockImplementation(async (...[, , spec]) => saved("new", spec));
    await withDesktopDraft({ ...newChartSettings(), title: "Mine", selectedChartId: null, unsaved: true }, async () => {
      await settle();
      expect(state()).toBe("Restored, not saved");
      await generate();
      expect(state()).toBe("Saved");
      await title("Another");
      expect(state()).toBe("Not saved");
    });
  });

  it("says that files wait and applies them where the figure is, and nothing while they are read", async () => {
    emptyHistory();
    const onApply = vi.fn(), waiting = () => container.querySelector('[data-testid="chart-unapplied"]');
    const files = { revisionId: null, place: "files", mapping: {}, unapplied: true, onApply } as const;
    await render("en", 2, { ...files, loading: true });
    await settle();
    expect(waiting()).toBeNull();
    expect(container.querySelector('[data-testid="chart-missing"]')).toBeNull();
    await show("en", 2, files);
    await settle();
    expect(container.querySelector('[data-testid="chart-missing"]')).not.toBeNull();
    await act(async () => waiting()!.querySelector("button")!.click());
    expect(onApply).toHaveBeenCalledOnce();
  });

  it("offers to read rows as pairs beside the tests, and says which test is for what", async () => {
    emptyHistory();
    const onPairRows = vi.fn();
    await render("en", 2, { revisionId: null, place: "table", table, mapping: {}, onPairRows });
    await settle();
    await open(null);
    expect(buttonNamed("Which test?")).toBeDefined();
    await act(async () => buttonNamed("Read each row as one pair")!.click());
    expect(onPairRows).toHaveBeenCalledOnce();
    await show("en", 2, { revisionId: null, place: "table", table, mapping: {} });
    expect(buttonNamed("Read each row as one pair")).toBeUndefined();
    await chooseTest("Welch's t-test");
    expect(buttonNamed("Which test?")).toBeUndefined();
  });

  it("keeps the step of an edit made while a saved chart is fetched", async () => {
    emptyHistory();
    const first = saved("first", { kind: "bar_points", title: "First", locale: "en", jitterSeed: "s" });
    vi.mocked(researchChartApi.list).mockResolvedValue({ charts: [first], later: 0 });
    const get = vi.spyOn(researchChartApi, "get").mockResolvedValue(first);
    await render(); await settle();
    let arrive!: (chart: ScientificChart) => void;
    get.mockReturnValueOnce(new Promise((resolve) => { arrive = resolve; }));
    await select("Saved charts", "New chart");
    await select("Saved charts", "First · first");
    // The table can be edited meanwhile, and its steps stand in the same history.
    await act(async () => shared.change({ title: "Meanwhile" }));
    await act(async () => arrive(first)); await settle();
    await act(async () => buttonNamed("Undo: open saved chart")!.click());
    await act(async () => buttonNamed("Undo: title")!.click());
    expect(buttonNamed("Undo: new chart")).toBeDefined();
  });

  it("opens a saved chart as it was saved, with its settings, and draws a new one from any change", async () => {
    emptyHistory();
    const first = saved("first", { kind: "bar_points", title: "First", locale: "en", summary: "mean_sem", summaryUnit: "sample", jitterSeed: "s" });
    const second = saved("second", { kind: "grouped_strip", title: "Second", locale: "en", jitterSeed: "s" });
    vi.mocked(researchChartApi.list).mockResolvedValue({ charts: [first, second], later: 0 });
    vi.spyOn(researchChartApi, "get").mockImplementation(async (_, id) => (id === "first" ? first : second));
    await render(); await settle();
    const shown = () => Array.from(container.querySelectorAll('[role="combobox"]'), (el) => el.textContent);
    const type = () => container.querySelector('[data-testid="chart-types"] [aria-pressed="true"]')?.textContent;
    expect(type()).toBe("Bar with points");
    await open("summary");
    expect(shown()).toEqual(expect.arrayContaining(["Mean ± SEM", "Sample"]));
    await open(null);
    expect(state()).toBe("Saved");
    expect(researchChartApi.draft).not.toHaveBeenCalled();
    await openResults();
    expect(container.querySelector("a[download]")).not.toBeNull();
    await title("Changed"); await settle();
    expect(state()).toBe("Not saved");
    expect(drawing()).toBe("of:Changed");
    expect(container.querySelector("a[download]")).toBeNull();
    // What its version left open, and what no control holds, goes with the change.
    expect(JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]).spec).toMatchObject({ title: "Changed", palette: null, groupOrder: null, jitterMethod: null });
    // Taking the change back leads to the saved chart again, and opening one can be taken back too.
    await act(async () => buttonNamed("Undo: title")!.click()); await settle();
    expect(state()).toBe("Saved");
    await open(null);
    await select("Saved charts", "Second · second"); await settle();
    expect(state()).toBe("Saved");
    expect(type()).toBe("Raw points");
    await act(async () => buttonNamed("Undo: open saved chart")!.click()); await settle();
    expect(type()).toBe("Bar with points");
    expect(state()).toBe("Not saved");
    // A new chart has today's defaults.
    await select("Saved charts", "New chart"); await settle();
    const { spec } = JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]);
    expect(spec).toMatchObject({ kind: "grouped_strip", title: "", groupOrder: "table" });
    expect(spec).not.toHaveProperty("palette");
  });
});

it("says which peak the data do not show and gives it up in one step", async () => {
  emptyHistory();
  const asked = () => JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]).spec.peakFit;
  await render(); await takeType("Peaks"); await generate();
  expect(asked()).toEqual({ shape: "pseudo_voigt", baseline: "curve" });
  vi.mocked(researchChartApi.draft).mockRejectedValue(new LabVizApiError("no", 422, "peaks-indistinct", { x: "20" }));
  const refused = () => container.querySelector('[data-testid="chart-refusal"]');
  await act(async () => shared.change({ peakFit: { shape: "gaussian", baseline: "line", positions: [12, 20] } }, true));
  await vi.waitFor(async () => { await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); }); expect(refused()?.textContent).toContain("a peak of its own at 20"); });
  // The figure on the screen is not the one that a place would be added to.
  expect(buttonNamed("Add a peak on the figure")!.getAttribute("aria-disabled")).toBe("true");
  await act(async () => Array.from(refused()!.querySelectorAll("button")).find((one) => one.textContent === "Remove this peak")!.click());
  await vi.waitFor(() => expect(asked()).toEqual({ shape: "gaussian", baseline: "line", positions: [12] }));
});

it("lets peaks be placed where they cannot be found", async () => {
  emptyHistory();
  const asked = () => JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]).spec.peakFit;
  await render(); await takeType("Peaks"); await generate();
  const add = () => buttonNamed("Add a peak on the figure") as HTMLButtonElement;
  vi.mocked(researchChartApi.draft).mockRejectedValue(new LabVizApiError("no", 422, "peaks-many", { n: 34, limit: 20 }));
  await act(async () => shared.change({ peakFit: { shape: "gaussian", baseline: "line", positions: null } }, true));
  await vi.waitFor(async () => { await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); }); expect(buttonNamed("Place them yourself")).toBeDefined(); });
  // There is no figure of peaks to place one in.
  expect(add().disabled).toBe(true);
  await act(async () => buttonNamed("Place them yourself")!.click());
  await vi.waitFor(() => expect(asked()).toEqual({ shape: "gaussian", baseline: "line", positions: [] }));
  // The place is asked for in that figure; other settings give it up.
  expect(buttonNamed("Click where the peak is")).toBeDefined();
  await act(async () => shared.change({ peakFit: { shape: "lorentzian", baseline: "line", positions: [] } }, true));
  expect(buttonNamed("Click where the peak is")).toBeUndefined();
  await act(async () => shared.change({ peakFit: { shape: "gaussian", baseline: "line", positions: [] } }, true));
  expect(buttonNamed("Click where the peak is")).toBeUndefined();
});

describe("the strip of chart types", () => {
  const strip = () => container.querySelector<HTMLElement>('[data-testid="chart-types"]')!;
  const tile = (key: string) => strip().querySelector<HTMLElement>(`[data-type="${key}"]`)!;
  const preview = () => container.querySelector('[data-testid="chart-type-preview"]')?.textContent ?? null;
  const pause = (time: number) => act(async () => { await new Promise((resolve) => setTimeout(resolve, time)); });
  const pointAt = async (key: string) => { await act(async () => { tile(key).dispatchEvent(new PointerEvent("pointerover", { bubbles: true, pointerType: "mouse" })); }); await pause(120); };
  const leave = async () => { await act(async () => { strip().dispatchEvent(new PointerEvent("pointerout", { bubbles: true, relatedTarget: document.body })); }); await pause(200); };
  const pressOn = (key: string) => act(async () => { document.activeElement!.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true })); });
  const shownKind = () => JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]).spec.kind;
  const small = () => vi.spyOn(researchChartApi, "idleDraft").mockImplementation(async (...[, , , input]) => drawnChart(input, { hash: `small:${JSON.parse(input).spec.kind}` }));
  /** All small drawings are there. */
  const settled = () => vi.waitFor(async () => { await pause(20); expect(strip().querySelectorAll("img").length).toBe(8); });

  it("draws the types that fit from the table, dims the others and says what they lack", async () => {
    emptyHistory(); const idle = small();
    await render(); await settled();
    expect(Array.from(strip().querySelectorAll<HTMLElement>("[data-type]"), (one) => `${one.dataset.type} ${one.dataset.fits}`).slice(0, 8))
      .toEqual(["xy true", "peaks true", "offset_lines true", "grouped_strip true", "violin true", "bar_points true", "box_points true", "frequency true"]);
    // The figure on the screen is not asked for twice.
    expect(idle.mock.calls.map(([, , , input]) => JSON.parse(input).spec.kind)).toEqual(["violin", "bar_points", "box_points", "xy", "peaks", "frequency", "offset_lines"]);
    expect(tile("paired").title).toBe("Needs two columns, each row one pair");
    expect(tile("factor_bar").title).toBe("Needs a grouped table");
    expect(tile("survival").title).toBe("Needs a survival table");
    expect(tile("survival").getAttribute("aria-disabled")).toBe("true");
    expect(tile("violin").title).toBe("");
  });

  it("shows the type pointed at in the place of the figure and changes nothing", async () => {
    emptyHistory(); small();
    await render(); await settled();
    const asked = vi.mocked(researchChartApi.draft).mock.calls.length;
    await pointAt("violin");
    expect(preview()).toBe("small:violin");
    expect(tile("violin").getAttribute("aria-pressed")).toBe("false");
    await pointAt("bar_points");
    expect(preview()).toBe("small:bar_points");
    await leave();
    expect(preview()).toBeNull();
    expect(vi.mocked(researchChartApi.draft).mock.calls).toHaveLength(asked);
    expect(buttonNamed("Undo edit")!.disabled).toBe(true);
    // One that does not fit has nothing to show.
    await pointAt("paired");
    expect(preview()).toBeNull();
  });

  it("takes a type as one step with the settings that fit it, keeps it in view until it is drawn, and undoes it", async () => {
    emptyHistory(); small();
    await render(); await chooseTest("Welch's t-test"); await settled();
    await pointAt("violin");
    let draw!: () => void;
    vi.mocked(researchChartApi.draft).mockImplementationOnce((...[, , , , input]) => new Promise((resolve) => { draw = () => resolve(drawnChart(input)); }));
    await act(async () => tile("violin").click());
    await leave();
    expect(preview()).toBe("small:violin");
    expect(tile("violin").getAttribute("aria-pressed")).toBe("true");
    await act(async () => draw()); await pause(200);
    expect(preview()).toBeNull();
    expect(shownKind()).toBe("violin");
    expect(JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]).spec.test.method).toBe("welch_t");
    await act(async () => buttonNamed("Undo: chart type")!.click());
    expect(tile("grouped_strip").getAttribute("aria-pressed")).toBe("true");
    expect(chosenTest()).toBe("Welch's t-test");
  });

  it("takes a press that slips a little, and none that slides off before it is let go", async () => {
    emptyHistory(); small();
    await render(); await settled();
    const press = async (key: string, slides: number) => {
      tile(key).setPointerCapture = vi.fn();
      await act(async () => {
        tile(key).dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, clientX: 40, clientY: 20 }));
        tile(key).dispatchEvent(new MouseEvent("click", { bubbles: true, detail: 1, clientX: 40 + slides, clientY: 20 }));
      });
    };
    await press("violin", 200);
    expect(tile("violin").getAttribute("aria-pressed")).toBe("false");
    await press("violin", 5);
    expect(tile("violin").getAttribute("aria-pressed")).toBe("true");
    // A screen reader clicks without a press before it.
    await act(async () => tile("bar_points").dispatchEvent(new MouseEvent("click", { bubbles: true, detail: 1, clientX: 400 })));
    expect(tile("bar_points").getAttribute("aria-pressed")).toBe("true");
  });

  it("goes from type to type by the arrow keys, with one stop for Tab", async () => {
    emptyHistory(); small();
    await render(); await settled();
    expect(strip().querySelectorAll('[tabindex="0"]')).toHaveLength(1);
    await act(async () => tile("grouped_strip").focus());
    await pressOn("ArrowRight");
    expect(document.activeElement).toBe(tile("violin"));
    expect(strip().querySelectorAll('[tabindex="0"]')).toHaveLength(1);
    await pressOn("End");
    expect(document.activeElement).toBe(tile("survival"));
    await pressOn("ArrowRight");
    expect(document.activeElement).toBe(tile("survival"));
    await pressOn("Home");
    expect(document.activeElement).toBe(tile("xy"));
  });

  it("tells why the server refuses a type, and still lets it be taken", async () => {
    emptyHistory();
    vi.spyOn(researchChartApi, "idleDraft").mockImplementation(async (...[, , , input]) => JSON.parse(input).spec.kind === "violin"
      ? { superseded: false, sequence: 1, data: null, refusal: { code: "chart-density-small", message: "", params: {} } } as never : drawnChart(input));
    await render();
    await vi.waitFor(async () => { await pause(20); expect(tile("violin").dataset.fits).toBe("false"); });
    expect(tile("violin").title).toBe(en.refusals["chart-density-small"]);
    await act(async () => tile("violin").click());
    await vi.waitFor(() => expect(shownKind()).toBe("violin"));
  });

  it("takes no type a table has no place for, and leaves the figure", async () => {
    emptyHistory(); small();
    await render(); await settled();
    expect(tile("factor_bar").getAttribute("aria-disabled")).toBe("true");
    await act(async () => tile("factor_bar").click()); await pause(200);
    // Without a pointer that rests on it, the click is what tells why.
    expect(document.querySelector('[role="tooltip"]')?.textContent).toBe("Needs a grouped table");
    expect(tile("grouped_strip").getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector('[data-testid="drawing"]')?.textContent).toBe("of:");
    expect(buttonNamed("Undo edit")!.disabled).toBe(true);
  });

  it("takes one that files lack a column for, says which in the place of the figure and leads to its field", async () => {
    emptyHistory(); small();
    const onNameColumn = vi.fn();
    await render("en", 2, { place: "files", mapping: { value: "Value" }, onNameColumn });
    await vi.waitFor(async () => { await pause(20); expect(strip().querySelectorAll("img").length).toBe(5); });
    expect(tile("factor_bar").title).toBe("Needs second grouping (factor B)");
    expect(line()).not.toBeNull();
    await act(async () => tile("factor_bar").click()); await pause(200);
    // Neither the old figure nor a number of it stays.
    expect(container.querySelector('[data-testid="drawing"]')).toBeNull();
    expect(line()).toBeNull();
    const missing = container.querySelector('[data-testid="chart-missing"]')!;
    expect(missing.textContent).toContain("Map second grouping (factor B) in the data");
    await act(async () => buttonNamed("Choose the column")!.click());
    expect(onNameColumn).toHaveBeenCalledExactlyOnceWith("factorB");
    await show("en", 2, { place: "files", mapping: { value: "Value", factorB: "Time" }, onNameColumn }); await pause(400);
    expect(container.querySelector('[data-testid="chart-missing"]')).toBeNull();
    expect(container.querySelector('[data-testid="drawing"]')).not.toBeNull();
  });

  it("fits no type to files without a measurement", async () => {
    emptyHistory(); const idle = small();
    await render("en", 2, { place: "files", mapping: { group: "Group" }, revisionId: null, pending: true, unapplied: true }); await pause(400);
    expect(strip().querySelectorAll("[data-fits=true]")).toHaveLength(0);
    expect(tile("violin").title).toBe("Needs measurement");
    expect(container.querySelector('[data-testid="chart-missing"]')?.textContent).toContain("Map measurement in the data");
    expect(idle).not.toHaveBeenCalled();
  });

  it("puts the refusal of the type taken in the place of the figure of another", async () => {
    emptyHistory(); small();
    vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => JSON.parse(input).spec.kind === "violin"
      ? { superseded: false, sequence: 1, data: null, refusal: { code: "chart-density-small", message: "", params: {} } } as never : drawnChart(input));
    await render(); await settled();
    await act(async () => tile("violin").click());
    // The drawing of the type taken goes in a fade once the refusal is there.
    await vi.waitFor(async () => { await pause(20); expect(container.querySelector('[data-testid="chart-refusal"]')).not.toBeNull(); expect(preview()).toBeNull(); });
    expect(container.querySelector('[data-testid="drawing"]')).toBeNull();
    expect(line()).toBeNull();
    expect(container.querySelector('[data-testid="chart-missing"] [data-testid="chart-refusal"]')?.textContent).toContain(en.refusals["chart-density-small"]);
    await act(async () => buttonNamed("Undo: chart type")!.click()); await pause(400);
    expect(container.querySelector('[data-testid="drawing"]')).not.toBeNull();
  });

  describe("beside a chart of older data", () => {
    const table: DraftTable = { tableType: "column", replicates: "experimental_units", unit: "mV", xUnit: "unspecified", rowHeader: "X",
      cells: [["Control", "Drug"], ["1", "2"]], steps: [], analysisUnit: "experimental_unit", batchLabel: "Plate" };
    const chart = (id: string, revisionId: string) => ({ id, revisionId, createdAt: "now", spec: { kind: "grouped_strip", title: "Old", locale: "en", jitterSeed: "s" }, resultSha256: id, hasPlan: true,
      observations: 6, excluded: 0, totalRows: 6, offset: 0, pairCount: 0, sources: [], rows: [], groups: [], chosenStyles: [], pairs: [], densityMethods: [], analysis: null }) as unknown as ScientificChart;
    /** Such a chart is open. Its data have an x, those of the project have none. */
    const old = async (extra: Partial<ChartsProps> = {}) => {
      emptyHistory();
      vi.mocked(researchChartApi.list).mockResolvedValue({ charts: [chart("old", "before")], later: 0 });
      vi.spyOn(researchChartApi, "get").mockResolvedValue(chart("old", "before"));
      vi.spyOn(researchChartApi, "plan").mockResolvedValue(drawnChart('{"spec":{"title":"Saved"}}').plan);
      const holding = (input: string, hash?: string): ReturnType<typeof drawnChart> => ({ ...drawnChart(input, { hash }), data: JSON.parse(input).chartId
        ? { mapping: { value: "Value", x: "Dose" }, groups: ["A", "B"], levels: [] } : { mapping: { value: "Value" }, groups: ["Control"], levels: [] } });
      vi.mocked(researchChartApi.draft).mockImplementation(async (...[, , , , input]) => holding(input));
      const idle = vi.spyOn(researchChartApi, "idleDraft").mockImplementation(async (...[, , , input]) => holding(input, `small:${JSON.parse(input).spec.kind}`));
      await render("en", 2, { mapping: { value: "Value" }, ...extra }); await settled();
      return idle;
    };
    const asked = () => { const { spec, ...from } = JSON.parse(vi.mocked(researchChartApi.draft).mock.lastCall![4]); return [spec.kind, from]; };

    it("shows, and then draws, every type from the data of that chart", async () => {
      const idle = await old();
      expect(new Set(idle.mock.calls.map(([, , , input]) => JSON.parse(input).chartId))).toEqual(new Set(["old"]));
      expect(tile("xy").dataset.fits).toBe("true");
      expect(tile("factor_bar").getAttribute("aria-disabled")).toBe("true");
      await act(async () => tile("violin").click()); await pause(300);
      expect(asked()).toEqual(["violin", { chartId: "old" }]);
      // It cannot be saved: charts are of the applied data.
      expect(container.querySelector('[data-testid="chart-older-data"]')?.textContent).toContain(en.researchChart.olderData);
      expect(buttonNamed("Save chart")!.disabled).toBe(true);
    });

    it("draws with the current data when that is asked for, and then can be saved", async () => {
      await old();
      await act(async () => tile("violin").click()); await pause(300);
      await act(async () => buttonNamed("Draw with the current data")!.click()); await pause(300);
      expect(asked()).toEqual(["violin", { revisionId: "revision" }]);
      expect(container.querySelector('[data-testid="chart-older-data"]')).toBeNull();
      expect(tile("xy").dataset.fits).toBe("false");
      expect(buttonNamed("Save chart")!.disabled).toBe(false);
    });

    it("draws the table as soon as that is edited", async () => {
      await old();
      await show("en", 2, { mapping: { value: "Value" }, table, values: 2 }); await pause(300);
      expect(asked()).toEqual(["grouped_strip", { table }]);
      expect(container.querySelector('[data-testid="chart-older-data"]')).toBeNull();
    });
  });

  it("shows nothing for a type that slides under a resting pointer until the pointer moves", async () => {
    emptyHistory(); small();
    await render(); await settled();
    const event = (kind: string, key: string, clientX: number) => act(async () => { tile(key).dispatchEvent(new PointerEvent(kind, { bubbles: true, pointerType: "mouse", clientX, clientY: 5 })); });
    await event("pointerover", "xy", 40); await event("pointermove", "xy", 40); await leave();
    await event("pointerover", "violin", 40); await event("pointermove", "violin", 40); await pause(120);
    expect(preview()).toBeNull();
    await event("pointermove", "violin", 42); await pause(120);
    expect(preview()).toBe("small:violin");
  });

  it("shows plain signs, and asks for nothing, above the size that is drawn live", async () => {
    emptyHistory(); const idle = small();
    await render("en", 2, { values: LIVE_VALUES + 1 }); await pause(600);
    expect(idle).not.toHaveBeenCalled();
    expect(strip().querySelectorAll("img")).toHaveLength(0);
    expect(strip().querySelectorAll("[data-sign]")).toHaveLength(14);
    await pointAt("violin");
    expect(preview()).toBeNull();
    await act(async () => tile("violin").click());
    expect(tile("violin").getAttribute("aria-pressed")).toBe("true");
  });
});
