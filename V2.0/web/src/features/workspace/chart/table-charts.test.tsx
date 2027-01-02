// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, expect, it, vi } from "vitest";

import { buildPlanOption, planText } from "@/components/common/render-plan-option";
import { renderPlanSchema, type RenderPlan } from "@/domain/render-plan";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { researchApi } from "@/lib/api/research-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { ResearchCountChart } from "./research-count-chart";
import { ResearchSurvivalChart } from "./research-survival-chart";

vi.mock("@/components/common/render-plan-chart", () => ({
  RenderPlanChart: ({ label }: { label: string }) => <div data-testid="count-chart-preview">{label}</div>,
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root | undefined;
let container: HTMLDivElement;
let workspaceQueries: QueryClient | undefined;
/** The chart with the choice of its test, which the workspace holds. */
function CountChart(props: Omit<React.ComponentProps<typeof ResearchCountChart>, "fisher" | "onFisher">) {
  const [fisher, setFisher] = React.useState(false);
  return <ResearchCountChart {...props} fisher={fisher} onFisher={setFisher} />;
}
const queries = () => workspaceQueries ??= new QueryClient({ defaultOptions: { queries: { retry: false } } });
const report = { findings: [], warningCount: 0, noteCount: 0, widthMm: 178, heightMm: 122, unavailablePanels: [] };
const button = (name: string) => Array.from(document.querySelectorAll("button")).find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name)!;

afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  workspaceQueries?.clear(); workspaceQueries = undefined;
  root = undefined; container?.remove();
  vi.restoreAllMocks();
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
  const preview = vi.spyOn(researchApi, "survivalChart").mockResolvedValue({
    plan: survivalPlan(), logRank: { statistic: { value: 2.123 }, df: 2, p: 0.34589, pText: "p = 0.3459" },
  });
  const capture = vi.spyOn(researchFigureApi, "captureSurvival").mockResolvedValue({ id: "source-1" });
  const captured = vi.fn();
  const cells = [["time", "event", "group"], ["1", "1", "Drug"]];
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async () => root!.render(
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <QueryClientProvider client={queries()}><ResearchSurvivalChart projectId="project-survival" cells={cells} disabled={false} onCaptured={captured} /></QueryClientProvider>
    </NextIntlClientProvider>,
  ));
  const toggle = async (name: string) => {
    const label = [...container.querySelectorAll("label")].find((item) => item.textContent === name)!;
    await act(async () => label.querySelector("input")!.click());
  };
  // A table that holds something is drawn when it opens.
  expect(preview).toHaveBeenLastCalledWith("project-survival", { cells, locale: "en", confidenceBand: true });
  expect([...container.querySelectorAll("tbody td")].map((cell) => cell.textContent)).toEqual(["10", "6"]);
  // The words of the server, as the figure has them.
  expect(container.textContent).toContain("Log-rank χ²(2) = 2.123, p = 0.3459.");
  await act(async () => button("Use in a figure").click());
  expect(capture).toHaveBeenCalledExactlyOnceWith("project-survival", { cells, locale: "en", confidenceBand: true });
  expect(captured).toHaveBeenCalledOnce();
  expect(button("Added to figures").disabled).toBe(true);
  await toggle("Show risk table in preview");
  expect(container.querySelector("table")).toBeNull();
  expect(preview).toHaveBeenCalledTimes(1);
  await toggle("95% log-log confidence band");
  expect(preview).toHaveBeenLastCalledWith("project-survival", { cells, locale: "en", confidenceBand: false });
  expect(preview).toHaveBeenCalledTimes(2);
  expect(button("Download SVG").disabled).toBe(false);
});

it("draws again when the unit of time was named while a drawing ran", async () => {
  let finish = () => {};
  const chart = { plan: survivalPlan(), logRank: null };
  const preview = vi.spyOn(researchApi, "survivalChart")
    .mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(chart); })).mockResolvedValue(chart);
  const cells = [["time", "event", "group"], ["1", "1", "Drug"]];
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async () => root!.render(
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <QueryClientProvider client={queries()}><ResearchSurvivalChart projectId="p" cells={cells} disabled={false} /></QueryClientProvider>
    </NextIntlClientProvider>,
  ));
  const unit = container.querySelector<HTMLInputElement>('input[maxlength="32"]')!;
  await act(async () => { unit.focus(); unit.value = "days"; unit.blur(); });
  expect(preview).toHaveBeenCalledTimes(1);
  await act(async () => finish());
  expect(preview).toHaveBeenCalledTimes(2);
  expect(preview).toHaveBeenLastCalledWith("p", { cells, locale: "en", confidenceBand: true, timeUnit: "days" });
  expect(button("Download SVG")).toBeDefined();
});

it("keeps the drawing of a table that is saved until the new one is there", async () => {
  let finish = () => {};
  const chart = { plan: survivalPlan(), logRank: null };
  const preview = vi.spyOn(researchApi, "survivalChart").mockResolvedValueOnce(chart)
    .mockImplementationOnce(() => new Promise((resolve) => { finish = () => resolve(chart); }))
    .mockRejectedValue(new LabVizApiError("Not a number", 422, "table-invalid-number", { row: 2, column: "event" }));
  const cells = [["time", "event", "group"], ["1", "1", "Drug"]];
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  const show = (grid: string[][]) => act(async () => root!.render(
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <QueryClientProvider client={queries()}><ResearchSurvivalChart projectId="p" cells={grid} disabled={false} /></QueryClientProvider>
    </NextIntlClientProvider>,
  ));
  const risk = () => container.querySelector("tbody td")?.textContent;
  await show(cells);
  // The saved table is read from the service again: the same cells in another array.
  await show(cells.map((row) => [...row]));
  expect(preview).toHaveBeenCalledTimes(2);
  expect(risk()).toBe("10");
  expect(container.querySelector('[aria-busy="true"]')).not.toBeNull();
  expect(button("Download SVG").disabled).toBe(true);
  await act(async () => finish());
  expect(container.querySelector('[aria-busy="true"]')).toBeNull();
  expect(button("Download SVG").disabled).toBe(false);
  // A drawing of other cells does not stay over a table that cannot be drawn, and is not asked for again.
  await show([cells[0]!, ["1", "", "Drug"]]);
  expect(risk()).toBeUndefined();
  expect(preview).toHaveBeenCalledTimes(3);
});

it("says what is wrong with an unfinished table only when its chart is asked for", async () => {
  const preview = vi.spyOn(researchApi, "survivalChart").mockRejectedValue(new LabVizApiError("Not a number", 422, "table-invalid-number", { row: 2, column: "event" }));
  const cells = [["time", "event", "group"], ["1", "", ""]];
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  const show = (disabled: boolean) => act(async () => root!.render(
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <QueryClientProvider client={queries()}><ResearchSurvivalChart projectId="project" cells={cells} disabled={disabled} /></QueryClientProvider>
    </NextIntlClientProvider>,
  ));
  await show(true);
  expect(preview).not.toHaveBeenCalled();
  await show(false);
  expect(preview).toHaveBeenCalledTimes(1);
  expect(container.querySelector('[role="alert"]')).toBeNull();
  await act(async () => button("Preview chart").click());
  expect(container.querySelector('[role="alert"]')?.textContent).toBe(en.refusals["table-invalid-number"].replace("{row}", "2").replace("{column}", "event"));
});

it("keeps matching English and Chinese message keys and names the default interval", () => {
  const keys = (object: object): string[] => Object.entries(object).flatMap(([key, value]) =>
    typeof value === "object" && value !== null ? keys(value).map((child) => `${key}.${child}`) : [key]).sort();
  expect(keys(en)).toEqual(keys(zh));
  expect(en.researchTable.survivalMethodNote).toMatch(/log-log.*by default/);
  expect(zh.researchTable.survivalMethodNote).toMatch(/默认.*log-log/);
});

it("requests each chart style and direction from the server as soon as it is chosen", async () => {
  const makeChart = vi.spyOn(researchApi, "countChart").mockResolvedValue({
    plan: { schemaVersion: 1, contract: "render-plan-v1", planHash: "abc", panels: [], disclosures: [],
      source: { kind: "contingency", resultSha256: "def", algorithmVersion: "1" },
      geometry: { contract: "chart-render-v2", axis: "nice-1-2-5-v1", jitter: null, density: null,
        histogram: null, quantile: null, decimation: null },
      rendering: { pointRendering: "vector", rasterizePoints: false } },
    analysis: { statistic: { value: 7.25 }, df: 1, p: 0.007, yatesApplied: true },
  });
  const cells = [["Outcome", "First", "Second"], ["A", "26", "20"], ["B", "7", "28"]];
  const inspect = vi.spyOn(researchApi, "tableChartPreflight").mockResolvedValue(report);
  const capture = vi.spyOn(researchFigureApi, "captureCounts").mockResolvedValue({ id: "source-1" });
  const captured = vi.fn();
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  const show = async (grid: string[][]) => act(async () => root!.render(
    <NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <QueryClientProvider client={queries()}><CountChart projectId="project-counts" cells={grid} disabled={false} onCaptured={captured} /></QueryClientProvider>
    </NextIntlClientProvider>,
  ));
  await show(cells);
  await act(async () => button("Preview chart").click());
  expect(makeChart).toHaveBeenLastCalledWith("project-counts", { cells, locale: "en", style: "stacked" });
  expect(container.textContent).toContain("Pearson χ²(1) = 7.25");
  expect(container.textContent).toContain("Yates correction applied.");
  // The report arrives in a later task than the plan.
  await act(async () => { await new Promise((done) => setTimeout(done, 20)); });
  expect(inspect).toHaveBeenCalledWith("project-counts", { cells, locale: "en", style: "stacked" }, expect.any(AbortSignal));
  // It comes after the downloads are there, so it stands below them.
  const text = container.textContent!;
  expect(text.indexOf(en.figurePreflight.clean)).toBeGreaterThan(text.lastIndexOf("PNG"));
  await act(async () => button("Use in a figure").click());
  expect(capture).toHaveBeenCalledExactlyOnceWith("project-counts", { cells, locale: "en", style: "stacked" });
  expect(captured).toHaveBeenCalledOnce();
  expect(button("Added to figures").disabled).toBe(true);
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

  const choose = async (place: number, name: string) => {
    const selector = container.querySelectorAll('[role="combobox"]')[place]!;
    await act(async () => { selector.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })); });
    const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((item) => item.textContent === name)!;
    await act(async () => option.click());
  };
  await choose(0, "100% stacked bars");
  expect(makeChart).toHaveBeenLastCalledWith("project-counts", { cells, locale: "en", style: "percent_stacked" });
  expect(container.querySelector('[data-testid="count-chart-preview"]')?.textContent).toBe("100% stacked bars");
  // The bars are named by what they stand for.
  await choose(1, "A, B");
  expect(makeChart).toHaveBeenLastCalledWith("project-counts", { cells, locale: "en", style: "percent_stacked", bars: "rows" });
  await choose(1, "First, Second");
  expect(makeChart).toHaveBeenLastCalledWith("project-counts", { cells, locale: "en", style: "percent_stacked" });
  const more = [...cells, ["C", "3", "0"]];
  await show(more);
  expect(makeChart).toHaveBeenLastCalledWith("project-counts", { cells: more, locale: "en", style: "percent_stacked" });
});

it.each([
  ["en", "Preview chart", "Median survival", "Not reached", "95% CI"],
  ["zh", "预览图表", "中位生存时间", "未达到", "95% 置信区间"],
] as const)("shows the API's median survival and interval in %s", async (locale, previewLabel, median, notReached, ci) => {
  const cells = [["time", "event", "group"], ["4", "1", "Drug"], ["6", "0", "Control"]];
  vi.spyOn(globalThis, "fetch").mockResolvedValue(Response.json({
    plan: survivalPlan(), logRank: null, analysis: { confidence: 0.95, curves: [
      { group: "Drug", median: { value: 4, lower: 2, upper: null } },
      { group: "Control", median: { value: null, lower: null, upper: null } },
    ] },
  }));
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async () => root!.render(
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <QueryClientProvider client={queries()}><ResearchSurvivalChart projectId="project" cells={cells} disabled={false} /></QueryClientProvider>
    </NextIntlClientProvider>,
  ));
  expect(button(previewLabel).disabled).toBe(false);
  const table = container.querySelector(`table[aria-label="${median}"]`);
  expect(table?.textContent).toContain(ci);
  expect(table?.querySelector("tbody tr:first-child")?.textContent).toContain(`2, ${notReached}`);
  expect(table?.querySelector("tbody tr:last-child")?.textContent).toContain(`Control${notReached}`);
});

it.each([
  ["en", "Preview chart", "Count table test", "Fisher's exact test", "Minimum expected count"],
  ["zh", "预览图表", "计数表检验", "Fisher 精确检验", "最小期望计数"],
] as const)("offers Fisher for 2×2 counts and reports small expected counts in %s", async (locale, previewLabel, testLabel, fisher, notice) => {
  const cells = [["Outcome", "First", "Second", ""], ["A", "1", "2", ""], ["B", "2", "1", ""], ["", "", "", ""]];
  // Its report would show among the notices this test reads.
  vi.spyOn(researchApi, "tableChartPreflight").mockReturnValue(new Promise(() => {}));
  const fetchChart = vi.spyOn(globalThis, "fetch").mockImplementation(async (_, init) => {
    const body = JSON.parse(String(init?.body));
    const analysis = body.method === "fisher_exact"
      ? { method: "fisher_exact", statistic: null, df: null, p: 1, exact: true }
      : { method: "chi_square", statistic: { value: 0 }, df: 1, p: 1, yatesApplied: true, lowExpectedCounts: true, minExpectedCount: 1.5 };
    return Response.json({ plan: survivalPlan(), analysis });
  });
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  const show = async (grid: string[][]) => act(async () => root!.render(
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <QueryClientProvider client={queries()}><CountChart projectId="project" cells={grid} disabled={false} /></QueryClientProvider>
    </NextIntlClientProvider>,
  ));
  await show(cells);
  await act(async () => button(previewLabel).click());
  expect(JSON.parse(String(fetchChart.mock.lastCall?.[1]?.body)).method).toBeUndefined();
  expect(container.querySelector('[role="status"]')?.textContent).toContain(notice);
  expect(container.querySelector('[role="status"]')?.textContent).toContain("1.5");
  const selector = () => Array.from(container.querySelectorAll('[role="combobox"]'))
    .find((el) => el.getAttribute("aria-labelledby")?.split(" ")
      .some((id) => document.getElementById(id)?.textContent === testLabel));
  expect(selector()).toBeDefined();
  await act(async () => selector()!.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
  const option = Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((el) => el.textContent === fisher);
  expect(option).toBeDefined();
  await act(async () => option!.click());
  expect(JSON.parse(String(fetchChart.mock.lastCall?.[1]?.body)).method).toBe("fisher_exact");
  expect(container.textContent).toContain(fisher);
  expect(container.querySelector('[role="status"]')).toBeNull();
  await show([...cells.slice(0, 3), ["C", "3", "4"]]);
  expect(selector()).toBeUndefined();
  await act(async () => button(previewLabel).click());
  expect(JSON.parse(String(fetchChart.mock.lastCall?.[1]?.body)).method).toBeUndefined();
});
