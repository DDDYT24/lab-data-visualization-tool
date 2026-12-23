// @vitest-environment jsdom
import React, { act, Fragment } from "react";
import { createRoot, type Root } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, expect, it, vi } from "vitest";

import { newChartSettings } from "@/domain/chart-settings";
import { scientificChartSpecSchema } from "@/domain/research-charts";
import { analysisSchema } from "@/domain/research-analysis";
import { researchChartApi } from "@/lib/api/research-chart-api";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { DesktopSession } from "./desktop-session";
import { ResearchChartWorkspace } from "./research-chart-workspace";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root;
let container: HTMLDivElement;
let queryClient: QueryClient;

async function render(locale: "en" | "zh" = "en", fitGroupCount = 2, extra: Partial<Parameters<typeof ResearchChartWorkspace>[0]> = {}, Wrapper?: typeof Fragment | typeof DesktopSession) {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  queryClient = new QueryClient();
  await show(locale, fitGroupCount, extra, Wrapper);
}

/** Draws the workspace again, with what it holds, for other data. */
async function show(locale: "en" | "zh" = "en", fitGroupCount = 2, extra: Partial<Parameters<typeof ResearchChartWorkspace>[0]> = {}, Wrapper: typeof Fragment | typeof DesktopSession = Fragment) {
  const groups = ["Control", "Drug", "Third"].slice(0, fitGroupCount);
  const props = { projectId: "project", revisionId: "revision", pending: false, mapping: { x: "Dose", experimentalUnit: "Animal" },
    groups, fitGroupCount, ...extra };
  await act(async () => root.render(<QueryClientProvider client={queryClient}>
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <Wrapper><ResearchChartWorkspace {...props} /></Wrapper>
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

const checkbox = (label: string) => Array.from(container.querySelectorAll("label"))
  .find((el) => el.textContent === label)?.querySelector("input");

async function generate() {
  const button = Array.from(container.querySelectorAll("button")).find((el) => el.textContent === "Generate and save chart");
  expect(button?.disabled).toBe(false);
  await act(async () => button!.click());
}

function emptyHistory() {
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [] });
  return vi.spyOn(researchChartApi, "create").mockRejectedValue({ message: "End of test request" });
}

it("omits a one-sample comparison after the reference value is cleared", async () => {
  const create = emptyHistory();
  await render();
  await select("Statistical test", "One-sample t-test");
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
}, 15_000);

it.each([
  ["en", "Label formatting for Chart title", "subscript"],
  ["zh", "图表标题的标签格式", "下标"],
] as const)("keeps label formatting examples in a tooltip in %s", async (locale, label, description) => {
  emptyHistory();
  await render(locale);
  const tip = Array.from(container.querySelectorAll("button"))
    .find((item) => item.getAttribute("aria-label") === label);
  expect(tip).toBeDefined();
  expect(container.textContent).not.toContain("H_{2}O");
  expect(document.querySelector('[role="tooltip"]')).toBeNull();
  await act(async () => tip!.dispatchEvent(new MouseEvent("mouseover", { bubbles: true })));
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    expect(document.querySelector('[role="tooltip"]')?.textContent).toContain(description);
  }, { timeout: 10_000 });
  const examples = document.querySelector('[role="tooltip"]')?.textContent;
  for (const example of ["H_{2}O", "mm^{2}", "*E. coli*"]) expect(examples).toContain(example);
});

it("offers the API fit models and saves the selected nonlinear model", async () => {
  const create = emptyHistory();
  await render();
  await select("Chart family", "XY");
  for (const label of ["4-parameter logistic (4PL)", "One-phase decay", "One-phase growth", "Michaelis–Menten"]) {
    await select("Fit model", label);
  }
  await generate();
  const spec = create.mock.lastCall?.[2];
  expect(spec).toMatchObject({ kind: "xy", fit: { model: "michaelis_menten" } });
  expect(scientificChartSpecSchema.safeParse(spec).success).toBe(true);
});

it("can compare EC50 for two 4PL groups and leaves other tests out of the request", async () => {
  const create = emptyHistory();
  await render();
  await select("Chart family", "XY");
  await select("Fit model", "4-parameter logistic (4PL)");
  await select("Statistical test", "Pearson correlation");
  expect(checkbox("Compare EC50")?.disabled).toBe(true);
  await select("Statistical test", "None");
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
  const orderField = () => Array.from(container.querySelectorAll("label")).find((el) => el.textContent === "Order of day");
  const shown = (levels: string[]) => act(async () => root.render(<QueryClientProvider client={queryClient}>
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <ResearchChartWorkspace projectId="project" revisionId="revision" pending={false} mapping={mapping} levels={levels} />
    </NextIntlClientProvider>
  </QueryClientProvider>));
  await render("en", 2, { mapping, levels: ["Day 0", "Day 21"] });
  expect(orderField()).toBeUndefined();
  await select("Chart family", "Grouped strip");
  const input = document.getElementById(orderField()!.htmlFor) as HTMLInputElement;
  await act(async () => { input.focus(); input.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })); input.click(); });
  const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((el) => el.textContent === "Day 21")!;
  await act(async () => option.click());
  await generate();
  expect(create.mock.lastCall?.[2]?.levelOrder).toEqual(["Day 21"]);
  // Other data: the level chosen before is gone, so the order is natural again.
  await shown(["Low", "High"]);
  expect(container.textContent).not.toContain("Day 21");
  await generate();
  expect(create.mock.lastCall?.[2]?.levelOrder).toBe("natural");
});

it("leaves the summary to the server until one is chosen, and can go back", async () => {
  const create = emptyHistory();
  await render("en", 2);
  await select("Chart family", "Bar with points");
  await generate();
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("summaryUnit");
  await select("Summary mark", "Mean ± SEM");
  await select("Summary unit", "Sample");
  await generate();
  expect(create.mock.lastCall?.[2]).toMatchObject({ summary: "mean_sem", summaryUnit: "sample" });
  await select("Summary mark", "Automatic");
  await generate();
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
  // Points on a numeric axis have no default summary.
  await select("Chart family", "XY");
  await generate();
  expect(create.mock.lastCall?.[2]?.summary).toBe("none");
});

it("draws a new chart from a desktop draft of 2.6 with this version's defaults, also after undo", async () => {
  const create = emptyHistory();
  const older = { ...newChartSettings(), groupOrder: undefined, kind: "bar_points", summary: "none", summaryUnit: "experimental_unit" };
  const undo = [{ label: { key: "title" }, patch: { ...older, title: "" }, size: 1 }];
  const value = { ...older, title: "Mine", history: { undo, redo: [] }, selectedChartId: null, selectedChartOffset: 0 };
  const initial = {
    format: "labviz-desktop-checkpoint-v1", profileId: "one", route: "/", checkpointId: "one",
    entries: { "chart:project": { version: 1, projectId: "project", base: { research: "revision" }, value } },
  };
  vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json({}));
  Object.assign(window, { labvizDesktop: { profileId: "one" }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
  try {
    await render("en", 2, {}, DesktopSession);
    await vi.waitFor(() => expect(buttonNamed("Generate and save chart")?.disabled).toBe(false), { timeout: 10_000 });
    const sent = async () => { await generate(); return create.mock.lastCall?.[2]; };
    expect(await sent()).toMatchObject({ kind: "bar_points", title: "Mine", groupOrder: "table" });
    expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
    expect(create.mock.lastCall?.[2]).not.toHaveProperty("summaryUnit");
    await act(async () => Array.from(container.querySelectorAll("button")).find((el) => el.textContent?.startsWith("Undo"))!.click());
    expect(await sent()).toMatchObject({ kind: "bar_points", title: "", groupOrder: "table" });
    expect(create.mock.lastCall?.[2]).not.toHaveProperty("summary");
  } finally {
    Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
  }
});

it("draws the groups as the table has them until an order is chosen", async () => {
  const create = emptyHistory();
  const groups = ["Vehicle", "Drug 1", "Drug 10"];
  await render("en", 2, { groups });
  await generate();
  expect(create.mock.lastCall?.[2]?.groupOrder).toBe("table");
  const field = Array.from(container.querySelectorAll("label")).find((el) => el.textContent === "Order of groups")!;
  const input = document.getElementById(field.htmlFor) as HTMLInputElement;
  await act(async () => { input.focus(); input.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })); input.click(); });
  const options = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]'));
  expect(options.map((el) => el.textContent)).toEqual(groups);
  await act(async () => options[2]!.click());
  await generate();
  expect(create.mock.lastCall?.[2]?.groupOrder).toEqual(["Drug 10"]);
});

const buttonNamed = (name: string) => Array.from(container.querySelectorAll("button")).find((el) => el.textContent === name);
it("fills in a table of conditions for the groups the data hold, and undoes it", async () => {
  const create = emptyHistory();
  await render("en", 2);
  await act(async () => checkbox("+ / − table under the axis")!.click());
  // A row without a name cannot be drawn.
  expect(buttonNamed("Generate and save chart")!.disabled).toBe(true);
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
  await select("Chart family", "XY");
  await generate();
  expect(create.mock.lastCall?.[2]).not.toHaveProperty("conditions");
});

const press = (target: Element, key: string, shiftKey = false) => act(async () => {
  target.dispatchEvent(new KeyboardEvent("keydown", { key, ctrlKey: true, shiftKey, bubbles: true, cancelable: true }));
});

it("undoes and redoes chart settings by button and keyboard, each step named, and after a save", async () => {
  emptyHistory();
  await render();
  const shown = () => Array.from(container.querySelectorAll('[role="combobox"]'), (el) => el.textContent);
  expect(buttonNamed("Undo edit")!.disabled).toBe(true);
  await select("Statistical test", "Pearson correlation");
  await select("Confidence", "99%");
  await generate();
  expect(buttonNamed("Undo: test options")!.disabled).toBe(false);
  await act(async () => buttonNamed("Undo: test options")!.click());
  expect(shown()).toContain("95%");
  // The button clicked is disabled or renamed; the keys act on the page as well as on a control.
  await press(document.body, "z");
  expect(shown()).not.toContain("Pearson correlation");
  expect(buttonNamed("Undo edit")!.disabled).toBe(true);
  const family = container.querySelector('[role="combobox"]')!;
  await press(family, "y");
  await press(family, "Z", true);
  expect(shown()).toEqual(expect.arrayContaining(["Pearson correlation", "99%"]));
});

it("takes the text typed into one field as one step and leaves the keys to the field", async () => {
  emptyHistory();
  await render();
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

it("takes each level picked as its own step, and the keys act on them while nothing is typed", async () => {
  emptyHistory();
  await render("en", 2, { mapping: { group: "arm", experimentalUnit: "mouse", factorB: "day" }, levels: ["Day 0", "Day 7", "Day 21"] });
  await select("Chart family", "Grouped strip");
  const label = Array.from(container.querySelectorAll("label")).find((el) => el.textContent === "Order of day")!;
  const input = document.getElementById(label.htmlFor) as HTMLInputElement;
  const picked = () => Array.from(container.querySelectorAll(".MuiAutocomplete-tag, .MuiChip-label"), (el) => el.textContent).filter((text, at, all) => text?.startsWith("Day") && all.indexOf(text) === at);
  for (const level of ["Day 21", "Day 0"]) {
    await act(async () => { input.focus(); input.dispatchEvent(new MouseEvent("mousedown", { bubbles: true })); input.click(); });
    await act(async () => Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((el) => el.textContent === level)!.click());
  }
  expect(picked()).toEqual(["Day 21", "Day 0"]);
  await press(input, "z");
  expect(picked()).toEqual(["Day 21"]);
  await press(input, "z");
  expect(picked()).toEqual([]);
});

it("starts the steps again, and says so, when the research revision changes", async () => {
  emptyHistory();
  await render();
  await select("Statistical test", "Pearson correlation");
  const show = (revisionId: string) => act(async () => root.render(<QueryClientProvider client={queryClient}>
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <ResearchChartWorkspace projectId="project" revisionId={revisionId} pending={false} mapping={{ x: "Dose", experimentalUnit: "Animal" }} />
    </NextIntlClientProvider>
  </QueryClientProvider>));
  await show("next");
  expect(buttonNamed("Undo edit")!.disabled).toBe(true);
  expect(container.textContent).toContain(en.editHistory.restarted);
  expect(Array.from(container.querySelectorAll('[role="combobox"]'), (el) => el.textContent)).toContain("Pearson correlation");
  await select("Statistical test", "Spearman correlation");
  expect(container.textContent).not.toContain(en.editHistory.restarted);
});

it("withholds EC50 comparison for three 4PL groups", async () => {
  emptyHistory();
  await render("en", 3);
  await select("Chart family", "XY");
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
      { group: "Drug", ec50: 0.6, lower: 0.4, upper: 0.8, level: 0.95 },
    ] },
  });
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [header] });
  vi.spyOn(researchChartApi, "get").mockResolvedValue({ ...header, resultSha256: "sha", hasPlan: false, observations: 44,
    excluded: 0, totalRows: 44, offset: 0, pairCount: 0, sources: [], rows: [], groups: [], pairs: [], densityMethods: [], analysis });
  await render(locale);
  const results = container.querySelector('[data-testid="chart-test-results"]')!;
  expect(results.querySelector('[role="status"]')?.textContent).toContain(reason);
  expect(results.querySelector('[role="status"]')?.textContent).toContain(needed);
  expect(Array.from(results.querySelectorAll("tbody tr"), (row) => Array.from(row.children, (cell) => cell.textContent)))
    .toEqual([["Control", "0.08", "[0.06, 0.1]", "24"], ["Drug", "0.6", "[0.4, 0.8]", "20"]]);
  expect(Array.from(results.querySelectorAll("th"), (cell) => cell.textContent)).not.toContain("P");
  expect(results.querySelector('[data-testid="methods-sentence"]')?.textContent).toContain(locale === "zh" ? "未比较" : "were not compared");
});

it("requests AUC for XY using the existing spec and drops it when switching chart families", async () => {
  const create = emptyHistory();
  await render();
  await select("Chart family", "XY");
  expect(checkbox("Area under the curve (AUC) by experimental unit")).toBeDefined();
  await act(async () => checkbox("Area under the curve (AUC) by experimental unit")!.click());
  await generate();
  const spec = create.mock.lastCall?.[2];
  expect(spec).toMatchObject({ kind: "xy", auc: { baseline: "zero" } });
  expect(scientificChartSpecSchema.safeParse(spec).success).toBe(true);
  await select("Chart family", "Grouped raw points");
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
  vi.spyOn(researchChartApi, "list").mockResolvedValue({ charts: [header] });
  vi.spyOn(researchChartApi, "get").mockResolvedValue({ ...header, resultSha256: "sha", hasPlan: false, observations: 6,
    excluded: 0, totalRows: 6, offset: 0, pairCount: 0, sources: [], rows: [], groups: [], pairs: [], densityMethods: [], analysis });
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url) => String(url).endsWith("/artifact/json")
    ? Response.json({ chartId: "saved", revisionId: "revision", result: {
      fits: { confidence: 0.95, curves: [
        { group: "Drug", parameters: [{ name: "EC50", estimate: 2, se: 0.1, lower: 1.7, upper: 2.3 }] },
        { group: "Control", parameters: [{ name: "EC50", estimate: 1, se: 0.1, lower: 0.7, upper: 1.3 }] },
      ] },
      auc: { units: [{ group: "Drug", experimentalUnit: "Mouse-1", area: -12.5, baseline: 0, x: [1, 2] }] },
    } })
    : Response.json({ code: "unavailable" }, { status: 404 }));
  await render(locale);
  expect(container.querySelector('[data-testid="chart-test-results"] h3')?.textContent)
    .toBe(pooled ? "EC50 比较" : "EC50 comparison");
  expect(container.textContent).toContain(pooled ? "额外平方和 F 检验" : "Welch t-test on per-unit log10 EC50");
  expect(container.textContent).toContain(pooled ? "每组至少需要两个实验单位" : "Geometric mean EC50 ratio 2 (95% CI 1.3 to 2.9)");
  expect(checkbox(showFit)).toBeDefined();
  await act(async () => checkbox(showFit)!.click());
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
    expect(container.querySelector(`table[aria-label="${fit}"]`)?.textContent).toContain("[1.7, 2.3]");
  }, { timeout: 10_000 });
  expect(container.textContent).toContain(ci);
  await act(async () => checkbox(showFit)!.click());
  expect(container.querySelector(`table[aria-label="${fit}"]`)).toBeNull();
  const button = Array.from(container.querySelectorAll("button")).find((el) => el.textContent === auc);
  expect(button).toBeDefined();
  await act(async () => button!.click());
  expect(container.querySelector(`table[aria-label="${auc}"]`)?.textContent).toContain("Mouse-1");
  expect(container.textContent).toContain("−12.5");
});
