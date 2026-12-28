// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { expect, it, vi } from "vitest";

import { emptyDraft, withChart } from "@/domain/figure-draft";
import type { BoundBracket } from "@/domain/figure-spec";
import type { Analysis } from "@/domain/research-analysis";
import type { ScientificChart } from "@/domain/research-charts";
import { ChartTestResults } from "@/features/workspace/shared/research-chart-results";
import { researchChartApi } from "@/lib/api/research-chart-api";
import en from "@/messages/en.json";
import { ResearchFigurePanelEditor } from "./research-figure-panel-editor";

vi.mock("@/lib/api/research-chart-api", () => ({ researchChartApi: { get: vi.fn() } }));

const note: BoundBracket = {
  kind: "bound_bracket", chartId: "chart", method: "two_way_anova", comparisonMethod: "within_group",
  pair: ["Drug", "Vehicle"], at: "A", labelStyle: "stars",
};
const row = (group: string): ScientificChart["rows"][number] => ({
  id: group, sampleLabel: `Sample ${group}`, experimentalUnit: `Animal ${group}`, group,
  factorB: "Drug", time: null, batch: null, technicalRepeat: null, unit: "mV", state: "observed",
  value: 3, limit: null, reportedText: "3", reportedUnit: "mV", role: "measurement",
  notes: null, recordLink: null, exclusionReason: null, lineage: [{ sourceId: "source", row: 2, column: "v" }],
});
const contrast = (at: string): NonNullable<Analysis["result"]["comparisons"]>["rows"][number] => ({
  groups: ["Drug", "Vehicle"], at, estimate: 1, lower: 0, upper: 2, statistic: 2, p: 0.05, pUnadjusted: 0.03,
});
const analysis: Analysis = {
  method: "two_way_anova", methodVersion: "1", seed: 0, analysisUnit: "experimental_unit",
  parameters: { alternative: "two-sided", confidence: 0.95, mu: 0, comparisons: "within_group", control: null, adjustment: "holm", groups: [] },
  groups: [{ group: "A", level: "Drug", n: 3 }, { group: "B", level: "Drug", n: 4 }],
  independentUnitCount: 7, observationCount: 7, repeats: null,
  result: { statistic: null, p: null, df: null, exact: null, estimate: null,
    comparisons: { method: "within_group", adjustment: "holm", rows: [contrast("A"), contrast("Unavailable"), contrast("B")] } },
  assumptions: { normality: [{ group: "A", level: "Drug", n: 3, shapiroWilk: { statistic: 0.98, p: 0.7 } }], brownForsythe: null },
};

it("keeps report rows plain and uses a button for a selectable single result", async () => {
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    const spec = { pairTimes: [] };
    const single: Analysis = {
      ...analysis, method: "welch_t", groups: [{ group: "A", n: 3 }, { group: "B", n: 4 }],
      result: { statistic: { name: "t", value: 2 }, p: 0.05, df: 3, exact: null, estimate: null },
    };
    for (const report of [single, analysis]) {
      await act(async () => root.render(<ChartTestResults analysis={report} spec={spec}
        names={{}} language="en" normalisation={null} />));
      expect(container.querySelector('[role="grid"]')).toBeNull();
      const rows = [...container.querySelectorAll<HTMLTableRowElement>("tbody tr")];
      expect(rows.length).toBeGreaterThan(0);
      await act(async () => rows.forEach((row) => row.click()));
      expect(container.querySelector("tr[tabindex], tr[aria-selected], tr.Mui-selected, tbody button")).toBeNull();
    }
    const onSelect = vi.fn();
    await act(async () => root.render(<ChartTestResults analysis={single} spec={spec}
      names={{}} language="en" normalisation={null} onSelect={onSelect} />));
    expect(container.querySelector('[role="grid"]')).toBeNull();
    const button = container.querySelector<HTMLButtonElement>("tbody button")!;
    expect(button.tabIndex).toBe(0);
    expect(button.getAttribute("aria-pressed")).toBe("false");
    await act(async () => button.click());
    expect(onSelect).toHaveBeenCalledWith({ pair: ["A", "B"], at: null });
    expect(button.getAttribute("aria-pressed")).toBe("true");
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it("opens bracket details and selects only plotted comparisons with the keyboard", async () => {
  const groups = ["A", "B"].map((label) => ({ label, observations: 1, knownSamples: 1, unknownSamples: 0,
    independentUnits: 1, summary: null, summaryN: null,
    cells: ["Drug", "Vehicle"].map((label) => ({ label, summary: null, summaryN: null })),
  }));
  vi.mocked(researchChartApi.get).mockResolvedValue({ id: "chart", revisionId: "revision", createdAt: "",
    spec: { kind: "factor_strip", pairTimes: [] }, analysis, groups, chosenStyles: [], observations: 2, excluded: 0,
    rows: [row("A"), row("B")], sources: [{ id: "source", name: "measurements.csv", sha256: "digest", bytes: 10 }],
    pairs: [], densityMethods: [], offset: 0, totalRows: 2, pairCount: 0, hasPlan: false, resultSha256: "hash",
  });
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    const panel = { ...emptyDraft().panels[0]!, chartId: "chart", notes: [note] };
    await act(async () => root.render(<ResearchFigurePanelEditor projectId="project" language="en"
      panel={panel} label="A" axes={null} sharedX={false} sharedY={false} legend={false} candidates={[]}
      chartName={(id) => id} chartTitle={(id) => id} disabled={false} onChange={vi.fn()} t={(en) => en} />));
    const button = [...container.querySelectorAll("button")].find((item) => item.textContent === "Drug − Vehicle (A)")!;
    await act(async () => button.click());
    const dialog = document.querySelector('[role="dialog"]')!;
    const lineage = dialog.querySelector('[aria-label="Chart source data"]')!;
    expect(dialog.textContent).toContain("Two-way ANOVA");
    expect(dialog.textContent).toContain("Shapiro-Wilk");
    expect(dialog.textContent).toContain("n: A / Drug 3 · B / Drug 4");
    expect(lineage.textContent).toContain("Animal A");
    expect(lineage.textContent).toContain("measurements.csv: 2, v");
    const grid = dialog.querySelector('[aria-label="Comparisons"][role="grid"]')!;
    const [first, unavailable, last] = [...grid.querySelectorAll<HTMLTableRowElement>("tbody tr")];
    expect(first?.getAttribute("aria-selected")).toBe("true");
    expect(first?.tabIndex).toBe(0);
    expect(unavailable?.hasAttribute("tabindex")).toBe(false);
    expect(unavailable?.hasAttribute("aria-selected")).toBe(false);
    expect(last?.tabIndex).toBe(-1);
    expect(getComputedStyle(first!).cursor).toBe("pointer");
    expect(getComputedStyle(unavailable!).cursor).not.toBe("pointer");
    await act(async () => first!.focus());
    const press = async (target: HTMLTableRowElement, key: string) => {
      await act(async () => target.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true })));
    };
    await press(first!, "ArrowDown");
    expect(document.activeElement).toBe(last);
    expect(first?.tabIndex).toBe(-1);
    expect(last?.tabIndex).toBe(0);
    expect(first?.getAttribute("aria-selected")).toBe("true");
    await press(last!, "ArrowDown");
    expect(document.activeElement).toBe(last);
    await press(last!, " ");
    expect(first?.getAttribute("aria-selected")).toBe("false");
    expect(last?.getAttribute("aria-selected")).toBe("true");
    expect(lineage.textContent).toContain("Animal B");
    expect(lineage.textContent).not.toContain("Animal A");
    await press(last!, "ArrowUp");
    expect(document.activeElement).toBe(first);
    expect(first?.tabIndex).toBe(0);
    expect(last?.tabIndex).toBe(-1);
    await press(first!, "Enter");
    expect(first?.getAttribute("aria-selected")).toBe("true");
    expect(first?.classList.contains("Mui-selected")).toBe(true);
    await act(async () => last!.click());
    expect(last?.tabIndex).toBe(0);
    expect(last?.getAttribute("aria-selected")).toBe("true");
    expect(document.activeElement).toBe(last);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it("rebinds only the replaced chart's bracket references", () => {
  const layerNote = { ...note, chartId: "layer" };
  const panel = { ...emptyDraft().panels[0]!, chartId: "chart", layers: ["layer", "chart"], notes: [note, layerNote] };
  expect(withChart(panel, "replacement", () => true).notes).toEqual([
    { ...note, chartId: "replacement" }, layerNote,
  ]);
});

it.each([
  [undefined, ["X axis", "Y axis"], ["Horizontal line", "Y"], "Height"],
  ["horizontal" as const, ["Y axis", "X axis"], ["Vertical line", "X"], "X"],
])("names the axes and lines of a panel as they are seen (%s)", async (orientation, axes, [line, place], reach) => {
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  try {
    // A line at a value: level in an upright chart, standing in a lying one.
    const panel = { ...emptyDraft().panels[0]!, chartId: "chart", notes: [
      { kind: "hline" as const, value: 3, label: "" }, { kind: "bracket" as const, x: [0, 1] as [number, number], y: 4, label: "" },
    ] };
    await act(async () => root.render(<NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <ResearchFigurePanelEditor projectId="project" language="en" orientation={orientation}
        panel={panel} label="A" axes={null} sharedX={false} sharedY={false} legend={false} candidates={[]}
        chartName={(id) => id} chartTitle={(id) => id} disabled={false} onChange={vi.fn()} t={(en) => en} />
    </NextIntlClientProvider>));
    const nameOf = (field: string) => container.querySelector(`[data-figure-field="${field}"]`)!.textContent;
    expect(nameOf("xAxis")).toContain(axes[0]);
    expect(nameOf("yAxis")).toContain(axes[1]);
    const fields = (note: string) => [...container.querySelectorAll(`section[aria-label="${note}"] label`)]
      .map((label) => label.textContent?.replace(/[^A-Za-z]/g, ""));
    expect(fields(`${line} 1`)).toContain(place);
    expect(fields("Significance bracket 2")).toContain(reach);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it("takes and shows the limits of an axis of dates as dates", async () => {
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const onChange = vi.fn();
  const axis = { label: "Date", quantity: null, unit: null, scale: "linear" as const, domain: [20546, 20555] as [number, number],
    ticks: [], niceRule: null, grid: true };
  try {
    const panel = { ...emptyDraft().panels[0]!, chartId: "chart" };
    await act(async () => root.render(<NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
      <ResearchFigurePanelEditor projectId="project" language="en" orientation={undefined}
        panel={{ ...panel, axes: { ...panel.axes, x: { ...panel.axes.x, domain: [20546, 20555] } } }} label="A" axes={{ x: { ...axis, dates: true }, y: axis } as never}
        sharedX={false} sharedY={false} legend={false} candidates={[]}
        chartName={(id) => id} chartTitle={(id) => id} disabled={false} onChange={onChange} t={(en) => en} />
    </NextIntlClientProvider>));
    const from = container.querySelector<HTMLInputElement>('input[aria-label="X axis from"]')!;
    const type = (text: string) => act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(from, text);
      from.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(from.value).toBe("2026-04-03");
    expect(container.querySelector<HTMLInputElement>('input[aria-label="Y axis from"]')!.placeholder).not.toContain("-");
    await type("2026-04");
    expect(onChange).not.toHaveBeenCalled();
    expect(container.textContent).toContain("Enter a date, such as 2026-03-04");
    await type("2026-04-01");
    expect(onChange.mock.lastCall![0].axes.x.domain).toEqual([20544, 20555]);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});
