import heatGrid from "../../../../contracts/fixtures/v29-heat-grid-plan.json";
import offsetLines from "../../../../contracts/fixtures/v29-offset-lines-plan.json";
import lineFit from "../../../../contracts/fixtures/v29-line-fit-plan.json";
import { describe, expect, it } from "vitest";
import { init, type EChartsOption } from "echarts";

import researchPlans from "../../../../contracts/fixtures/v25-research-plans.json";
import placement from "../../../../contracts/fixtures/v24/plan-placement.json";
import { axisPosition, axisValue } from "@/domain/render-plan";

import type { RenderPlan, RenderPlanMark } from "@/domain/render-plan";

import { apart, besideNames, categoryNames, labelEm, titleLines } from "./category-names";
import { canvasLabels, parseLabel } from "./label-markup";
import { zoomedWindow } from "./render-plan-chart";
import {
  buildPlanOption, buildSurfacePlanOption, PLAN_FOOT, planAxisTooltip, planHeight, planSelection, planText, planTooltip, spread, cutName,
} from "./render-plan-option";

const text = planText(false);
const axis = (ticks: [number, string][], scale: "linear" | "category") => ({
  scale, domain: [-0.5, 4.5] as [number, number], title: scale === "linear" ? "mV" : "",
  niceRule: scale === "linear" ? "nice-1-2-5-v1" as const : null, grid: scale === "linear",
  ticks: ticks.map(([value, label]) => ({ value, label })),
});
const base = { group: "A <b>", color: "#1768ac" };
const marks: RenderPlanMark[] = [
  { ...base, kind: "violin", id: "density:0", opacity: 0.3, position: 0, grid: [1, 2, 3], halfWidths: [0.1, 0.4, 0.1], bandwidth: 0.5, bandwidthRule: "scott-sample-sd", scale: "equal_width", n: 3, sourceRefs: ["o1", "o2", "o3"] },
  { ...base, kind: "segments", id: "pairs:0", width: 1.2, opacity: 0.65, x0: [0], y0: [1], x1: [1], y1: [3], sourceRefs: [["o1", "o2"]] },
  { ...base, kind: "points", id: "points:0", marker: "v", size: 4, opacity: 0.7, axis: "y", x: [0.1, 1.2], y: [1, 3], sourceRefs: ["o1", "o2"], decimation: null },
  { ...base, kind: "summary", id: "summary:0", width: 2.4, x0: -0.25, x1: 0.25, y: 2, statistic: "mean", summaryUnit: "sample", n: 2 },
];
const plan: RenderPlan = {
  schemaVersion: 1, contract: "render-plan-v1", planHash: "0".repeat(64),
  source: { kind: "grouped_strip", resultSha256: "1".repeat(64), algorithmVersion: "scientific-charts-v1" },
  geometry: { contract: "chart-render-v2", axis: "nice-1-2-5-v1", jitter: "sha256-uniform-v1", density: null, histogram: null, quantile: null, decimation: null },
  rendering: { pointRendering: "auto", rasterizePoints: false },
  disclosures: [],
  panels: [{
    id: "A", title: "Chart", marks,
    legend: [{ label: "A <b>", color: "#1768ac", symbol: "line" }],
    axes: {
      x: axis([[0, "A\nobs=2"], [1, "B"]], "category"),
      y: axis([[0, "0"], [2, "2"], [4, "4"]], "linear"),
      y2: null,
      z: null,
    },
  }],
};

it("keeps the drawing and the lines below it at one height", () => {
  const whole = planHeight(0) + PLAN_FOOT;
  for (const lines of [0, 1]) expect(planHeight(lines)).toBe(whole - PLAN_FOOT);
  // Lines of 20 pixels, 6 above them, and a list that scrolls from the seventh on.
  for (const lines of [2, 4, 6]) expect(planHeight(lines) + 6 + 20 * lines).toBe(whole);
  expect(planHeight(9)).toBe(planHeight(6));
});

it("writes the value of a dark cell in white", () => {
  const notes = (buildPlanOption({ plan: heatGrid as unknown as RenderPlan, selected: [], text }).series as { id?: string }[]).find(({ id }) => id?.startsWith("notes-")) as unknown as
    { renderItem: (params: object, api: object) => { children: { style: { fill: string; text: string } }[] } };
  const api = { coord: ([x, y]: number[]) => [x! * 100, y! * 20], value: () => 0 };
  const drawn = heatGrid.panels[0]!.notes.map((note, dataIndex) => ({ note, style: notes.renderItem({ dataIndex, coordSys: { x: 0, y: 0, width: 400, height: 400 } }, api).children[0]!.style }));
  expect(new Set(drawn.map(({ style }) => style.fill)).size).toBe(2);
  for (const { note, style } of drawn) {
    expect(style.text).toBe(note.text);
    expect(style.fill === "#ffffff").toBe("tone" in note);
  }
});

it("formats displayed labels and keeps raw legend keys and unsupported syntax", () => {
  const title = String.raw`*Growth* H_{2} x^{n} \alpha`;
  const panel = { ...plan.panels[0]!, title, legend: [{ ...plan.panels[0]!.legend[0]!, label: title }] };
  const option = buildPlanOption({ plan: { ...plan, panels: [panel] }, text });
  expect(option.title.text).toBe("{italic|Growth} H{sub|2} x{sup|n} α");
  expect(option.legend.data[0]?.name).toBe(title);
  expect(option.legend.formatter(title)).toBe(option.title.text);
  const chart = init(null, undefined, { renderer: "svg", ssr: true, width: 800, height: 400 });
  try {
    chart.setOption(option as EChartsOption);
    const svg = chart.renderToSVGString();
    expect(svg).toContain(">Growth</text>");
    expect(svg).toContain("italic");
    expect(svg).toContain("α");
    expect(svg).not.toContain("*Growth*");
  } finally {
    chart.dispose();
  }
  for (const line of [String.raw`$\x$`, "<script>*x*</script>", String.raw`\input{a}`, "x^{a_{b}}"]) {
    expect(parseLabel(line)).toEqual([{ style: "plain", value: line }]);
  }
  expect(canvasLabels(["{italic|old}"], 12).format("{italic|old}")).toBe("{italic|old}");
});

type Series = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const option = (extra: Partial<Parameters<typeof buildPlanOption>[0]> = {}) => buildPlanOption({ plan, text, ...extra });

it("keeps count stacks intact and leaves their server-supplied labels as the values", () => {
  const countChart = { ...plan, source: { ...plan.source, kind: "contingency" as const } };
  const built = option({ plan: countChart });
  expect(built.legend).toMatchObject({ bottom: 6, selectedMode: false });
  expect(built.tooltip).toMatchObject({ show: false });
});

it("draws the counts of a stack above its bar, within the width of its group", () => {
  const panel = plan.panels[0]!;
  const axis = { ...panel.axes.x, scale: "category" as const, ticks: [{ value: 0, label: "A" }, { value: 1, label: "B" }] };
  const countChart: RenderPlan = { ...plan, source: { ...plan.source, kind: "contingency" }, panels: [{
    ...panel, axes: { ...panel.axes, x: axis },
    marks: [{ kind: "bars", id: "c", group: "g", color: "#000000", x0: [-0.4, 0.6], x1: [0.4, 1.4], y0: [0, 0], y1: [10, 20] } as unknown as RenderPlanMark],
    notes: [{ kind: "text", x: 0, y: 11, text: "4 / 6" }, { kind: "text", x: 1, y: 21, text: "9 / 11" }],
  }] };
  const counts = (option({ plan: countChart }).series as Series[]).find((item) => item.id === `notes-${panel.id}`)!;
  expect(counts.clip).toBe(false);
  const frame = { x: 0, y: 0, width: 200, height: 300 };
  const api = { coord: ([x, y]: number[]) => [50 + x! * 100, 300 - y! * 10] };
  const label = counts.renderItem({ dataIndex: 1, coordSys: frame }, api).children[0].style;
  expect(label).toMatchObject({ text: "9 / 11", x: 150, align: "center", verticalAlign: "bottom" });
  expect(label.y).toBeLessThan(100);
  const narrow = { coord: ([x, y]: number[]) => [50 + x! * 40, 300 - y! * 10] };
  expect(counts.renderItem({ dataIndex: 1, coordSys: frame }, narrow).children[0].style.text).toBe("9 /\n11");
  // A group scrolled out of view by zooming keeps no label beside the plot.
  expect(counts.renderItem({ dataIndex: 1, coordSys: { ...frame, width: 120 } }, api).children).toEqual([]);
});

it("gives a long legend one line below the title instead of a block over the plot", () => {
  const built = option();
  expect(built.legend).toMatchObject({ type: "scroll", top: 38 });
  expect(built.grid[0]).toMatchObject({ top: 74 });
});
const series = (index: number) => option().series[index] as Series;

const classicMarks: RenderPlanMark[] = [
  { ...base, kind: "polyline", id: "line:0", width: 1.5, lineStyle: "dashed", markerSize: 3, axis: "y", x: [0, 1], y: [1, 2], decimation: null },
  { ...base, kind: "polyline", id: "fit:0", width: 1, lineStyle: "dashed", markerSize: 0, axis: "y2", x: [0, 1], y: [5, 6], decimation: null },
  { ...base, kind: "band", id: "band:0", opacity: 0.15, axis: "y", x: [0, 1], lower: [0, 1], upper: [2, 3] },
  { ...base, kind: "errorbar", id: "error:0", width: 1, capSize: 2, opacity: 0.9, axis: "y", x: [1], y: [2], error: [0.5] },
];
const classic: RenderPlan = {
  ...plan,
  panels: [{
    ...plan.panels[0]!, marks: classicMarks,
    legend: [{ label: "fit", color: "#1768ac", symbol: "dashed" }],
    axes: { ...plan.panels[0]!.axes, y2: { ...axis([[5, "5"], [6, "6"]], "linear"), grid: false } },
  }],
};

it("writes conditions under the axis in place of the names, each name level with its cells", () => {
  const panel = plan.panels[0]!;
  const conditions = [{ label: "Drug", cells: ["−", "+"] as ("+" | "−")[] }, { label: "脂多糖抑制剂混合物", cells: ["+", "+"] as ("+" | "−")[] }];
  const option = (changes: object) => buildPlanOption({ plan: { ...plan, panels: [{ ...panel, ...changes }] }, text }) as unknown as {
    grid: { left: number; bottom: number }[]; xAxis: { name: string; nameGap: number; axisLabel: { formatter: (value: number) => string; lineHeight?: number } }[];
    yAxis: { nameGap: number }[];
    series: { id?: string; renderItem: (at: object) => { style: { text: string; x: number; y: number; align: string } } }[];
  };
  const drawn = option({ conditions });
  const heatGrid = { ...panel.axes.x, ticks: [{ value: 0, label: "A, B\nobs=2, units=2" }, { value: 1, label: "C" }] };
  expect(option({ conditions, axes: { ...panel.axes, x: heatGrid } }).xAxis[0]!.axisLabel.formatter(0)).toBe("−\n+\nobs=2,\nunits=2");
  expect([0, 1].map((value) => drawn.xAxis[0]!.axisLabel.formatter(value))).toEqual(["−\n+\nobs=2", "+\n+"]);
  const names = drawn.series.find((series) => series.id === "conditions-A")!;
  const coordSys = { x: 100, y: 20, width: 300, height: 200 };
  expect([0, 1].map((dataIndex) => names.renderItem({ dataIndex, coordSys }).style)).toMatchObject([
    { text: "Drug", x: 92, y: 228, align: "right" }, { text: "脂多糖抑制剂混合物", x: 92, y: 228 + drawn.xAxis[0]!.axisLabel.lineHeight!, align: "right" },
  ]);
  // Room for the longest name, with the value axis's own title still beside its numbers.
  const plain = option({});
  expect(drawn.grid[0]!.left).toBeGreaterThan(9 * 12);
  expect(drawn.yAxis[0]!.nameGap).toBe(plain.yAxis[0]!.nameGap);
  expect(plain.series.some((series) => series.id?.startsWith("conditions"))).toBe(false);
  // A title goes below the conditions and the counts, and the plot leaves room for each of its lines.
  const titled = option({ conditions: [...conditions, ...conditions], axes: { ...panel.axes, x: { ...heatGrid, title: "Dose\nMean ± SD" } } });
  expect(titled.xAxis[0]!.name).toBe("Dose\nMean ± SD");
  expect(titled.xAxis[0]!.nameGap).toBeGreaterThan(6 * titled.xAxis[0]!.axisLabel.lineHeight!);
  expect(titled.grid[0]!.bottom).toBeGreaterThanOrEqual(titled.xAxis[0]!.nameGap + 2 * 12);
  // The reading under the pointer still names the group.
  expect(planTooltip({ ...plan, panels: [{ ...panel, conditions }] }, 2, 0, text)).toBe(planTooltip(plan, 2, 0, text));
});

it("shades the band of each line as the plan gives it", () => {
  const drawn = lineFit as unknown as RenderPlan;
  const built = buildPlanOption({ plan: drawn, text }) as unknown as { series: { id?: string }[] };
  const bands = built.series.filter(({ id }) => id?.includes("xy-band:"));
  expect(bands.length).toBeGreaterThanOrEqual(2);
  expect(JSON.stringify(built.series)).toContain(String((drawn.panels[0]!.marks[0] as { lower: number[] }).lower[0]));
});

describe("classic marks", () => {
  const built = buildPlanOption({ plan: classic, text }) as Series;

  it("draws a polyline with its style and marks hidden when it has none", () => {
    expect(built.series[0]).toMatchObject({
      type: "line", showSymbol: true, symbolSize: 6, data: [[0, 1], [1, 2]], yAxisIndex: 0,
      lineStyle: { color: "#1768ac", width: 1.5, type: "dashed" },
    });
    expect(built.series[1]).toMatchObject({ showSymbol: false, silent: true, yAxisIndex: 1 });
  });

  it("gives each panel a right-hand axis only when it has one", () => {
    expect(built.yAxis).toHaveLength(2);
    expect(built.yAxis[1]).toMatchObject({ position: "right", min: -0.5, max: 4.5 });
    expect(built.yAxis[1].splitLine.show).toBe(false);
    expect(built.dataZoom[1].yAxisIndex).toEqual([0, 1]);
  });

  it("outlines a band between its limits", () => {
    const drawn = built.series[2].renderItem({}, { coord: (point: number[]) => point });
    expect(drawn.shape.points).toEqual([[0, 2], [1, 3], [1, 1], [0, 0]]);
    expect(drawn.style).toMatchObject({ fill: "#1768ac", opacity: 0.15 });
  });

  it("draws an error bar with two caps", () => {
    const drawn = built.series[3].renderItem({ dataIndex: 0 }, { coord: (point: number[]) => point });
    expect(drawn.children[0].shape).toEqual({ x1: 1, y1: 2.5, x2: 1, y2: 1.5 });
    expect(drawn.children[1].shape).toEqual({ x1: -2, y1: 2.5, x2: 4, y2: 2.5 });
  });

  it("gives fits a dashed legend symbol", () => {
    expect(built.legend.data[0].icon).toContain("path://");
  });

  it("selects nothing for points that have no observations", () => {
    const points: RenderPlanMark = { ...base, kind: "points", id: "scatter:0", marker: "o", size: 4, opacity: 0.8, axis: "y", x: [1], y: [2], sourceRefs: [], decimation: null };
    const scatter = { ...plan, panels: [{ ...plan.panels[0]!, marks: [points] }] };
    expect(planSelection(scatter, 0, 0)).toEqual([]);
  });

  it("lists every series at one x in the shared tooltip", () => {
    const tooltip = planAxisTooltip(plan)([{ seriesName: "A <b>", value: [1, 2] }]);
    expect(tooltip).toBe("B<br/>A &#60;b&#62;: 2");
  });
});

describe("render plan adapter", () => {
  it("draws axes exactly as the plan states them", () => {
    const { xAxis: [xAxis], yAxis: [yAxis] } = option() as Series;
    expect([yAxis.min, yAxis.max]).toEqual([-0.5, 4.5]);
    expect(yAxis.axisLabel.customValues).toEqual([0, 2, 4]);
    expect(yAxis.axisTick.customValues).toEqual([0, 2, 4]);
    expect(yAxis.axisLabel.formatter(2)).toBe("2");
    expect(yAxis.name).toBe("mV");
    expect(xAxis.axisLabel.formatter(0)).toBe("A\nobs=2");
    expect(xAxis.splitLine.show).toBe(false);
    expect(yAxis.splitLine.show).toBe(true);
  });

  it("draws a grid only on the axes whose plan asks for one", () => {
    const [panel] = plan.panels;
    const { x, y } = panel!.axes;
    const swapped = { ...plan, panels: [{ ...panel!, axes: { x: { ...x, grid: true }, y: { ...y, grid: false }, y2: null, z: null } }] };
    const { xAxis: [xAxis], yAxis: [yAxis] } = buildPlanOption({ plan: swapped, text }) as Series;
    expect([xAxis.splitLine.show, yAxis.splitLine.show]).toEqual([true, false]);
  });

  it("keeps category ticks but lets a zoomed value axis label its window", () => {
    const { xAxis: [xAxis], yAxis: [yAxis] } = option({ zoomed: true }) as Series;
    expect(xAxis.axisLabel.customValues).toEqual([0, 1]);
    expect(yAxis.axisLabel.customValues).toBeUndefined();
    expect(yAxis.axisLabel.formatter(-1.23456789e-8)).toBe("−1.23457e−8");
  });

  it("tells what a zoomed axis of dates picks as dates", () => {
    const [panel] = plan.panels;
    const x = { ...panel!.axes.y, dates: true as const, ticks: [{ value: 20516, label: "2026-03-04" }], domain: [20510, 20520] as [number, number] };
    const dated = { ...plan, panels: [{ ...panel!, axes: { ...panel!.axes, x } }] };
    const { xAxis: [xAxis] } = buildPlanOption({ plan: dated, text, zoomed: true }) as Series;
    expect(xAxis.axisLabel.formatter(20514.5)).toBe("2026-03-02 12:00");
  });

  it("breaks a log axis beside a dose of 0, as long as it is on screen", () => {
    const [panel] = plan.panels;
    const zero = { at: 0.2, breakAt: 0.45 };
    const x = { ...panel!.axes.y, scale: "log10" as const, niceRule: null, zero, domain: [0.1, 100] as [number, number], ticks: [{ value: 0.2, label: "0" }, { value: 1, label: "1" }, { value: 10, label: "10" }] };
    const points = { kind: "points" as const, id: "p", group: "g", color: "#1768ac", marker: "o" as const, size: 4, opacity: 1, axis: "y" as const, x: [0.2, 1], y: [1, 2], sourceRefs: ["a", "b"], decimation: null };
    const dosed = { ...plan, panels: [{ ...panel!, marks: [points], axes: { ...panel!.axes, x } }] };
    const { xAxis: [xAxis], series: all } = buildPlanOption({ plan: dosed, text }) as Series;
    expect(xAxis.axisLabel.customValues.map(xAxis.axisLabel.formatter)).toEqual(["0", "1", "10"]);
    const strokes = all.find((item: { id: string }) => item.id.startsWith("break-"));
    const frame = { coordSys: { x: 0, y: 0, width: 100, height: 50 } };
    const drawn = strokes.renderItem(frame, { coord: ([place]: number[]) => [50 + 100 * place!, 50] });
    expect(drawn.children.map((line: { shape: { x1: number } }) => line.shape.x1)).toEqual([-3, 0].map((left) => 50 + 100 * Math.log10(0.45) + left));
    expect(strokes.renderItem(frame, { coord: () => [-5, 50] })).toBeNull();
    expect(planAxisTooltip(dosed)([{ seriesName: "g", seriesIndex: 0, value: [Math.log10(0.2), 1] }])).toBe("0<br/>g: 1");
    expect(JSON.stringify((buildPlanOption({ plan, text }) as Series).series)).not.toContain("break-");
  });

  it("draws a violin as the outline of its grid and half widths", () => {
    const violin = series(0);
    expect(violin.type).toBe("custom");
    const drawn = violin.renderItem({}, { coord: (point: number[]) => point });
    expect(drawn.shape.points).toEqual([
      [-0.1, 1], [-0.4, 2], [-0.1, 3], [0.1, 3], [0.4, 2], [0.1, 1],
    ]);
    expect(drawn.style).toMatchObject({ fill: "#1768ac", opacity: 0.3 });
  });

  it("draws one line per segment", () => {
    expect(series(1).type).toBe("lines");
    expect(series(1).data).toEqual([{ coords: [[0, 1], [1, 3]] }]);
    expect(series(1).lineStyle).toEqual({ color: "#1768ac", width: 1.2, opacity: 0.65 });
  });

  it("draws points with the plan's marker, colour and coordinates", () => {
    expect(series(2)).toMatchObject({
      type: "scatter", symbol: "triangle", symbolRotate: 180, symbolSize: 8,
      data: [[0.1, 1], [1.2, 3]],
      itemStyle: { color: "#1768ac", opacity: 0.7 },
    });
  });

  it("draws a summary above the points", () => {
    expect(series(3).data).toEqual([{ coords: [[-0.25, 2], [0.25, 2]] }]);
    expect(series(3).z).toBeGreaterThan(series(2).z);
  });

  it("links a drawn item to its source observations", () => {
    expect(planSelection(plan, 2, 1)).toEqual(["o2"]);
    expect(planSelection(plan, 1, 0)).toEqual(["o1", "o2"]);
    expect(planSelection(plan, 0, 0)).toEqual([]);
    expect(planSelection(plan, 3, 0)).toEqual([]);
    expect(planSelection(plan, 9, 0)).toEqual([]);
  });

  it("marks selected observations on the chart", () => {
    const selection = option({ selected: ["o2", "gone"] }).series[4] as Series;
    expect(selection.id).toBe("selection");
    expect(selection.data).toEqual([[1.2, 3]]);
    expect((option().series[4] as Series).data).toEqual([]);
  });

  it("escapes data in tooltips", () => {
    expect(planTooltip(plan, 2, 1, text)).toBe("A &#60;b&#62;<br/>3");
    expect(planTooltip(plan, 1, 0, text)).toBe("A &#60;b&#62;<br/>1 → 3");
    expect(planTooltip(plan, 3, 0, text)).toBe("A &#60;b&#62;<br/>Mean = 2<br/>n = 2");
    expect(planTooltip(plan, 0, 0, text)).toContain("n = 3<br/>h = 0.5 (scott-sample-sd)");
    expect(planTooltip(plan, 9, 0, text)).toBe("");
  });

  it("draws rects as the plan's intervals, whichever way they grow", () => {
    const rects: RenderPlanMark = { ...base, kind: "rects", id: "bar:0", opacity: 0.5, width: 1, shape: "bars", axis: "y", x0: [0, 2], x1: [1, 3], y0: [0, 0], y1: [4, -2], decimation: null };
    const drawn = buildPlanOption({ plan: { ...plan, panels: [{ ...plan.panels[0]!, marks: [rects] }] }, text }).series[0] as Series;
    const coord = (point: number[]) => [point[0]! * 10, 100 - point[1]! * 10];
    expect(drawn.renderItem({ dataIndex: 0 }, { coord }).shape).toEqual({ x: 0, y: 60, width: 10, height: 40 });
    expect(drawn.renderItem({ dataIndex: 1 }, { coord }).shape).toEqual({ x: 20, y: 100, width: 10, height: 20 });
    expect(drawn.renderItem({ dataIndex: 0 }, { coord }).style).toEqual({ fill: "#1768ac", opacity: 0.5 });
    expect(planTooltip({ ...plan, panels: [{ ...plan.panels[0]!, marks: [rects] }] }, 0, 1, text)).toBe("A &#60;b&#62;<br/>\u22122");
  });

  it("draws a box from the API's five numbers and its outliers", () => {
    const box: RenderPlanMark = { ...base, kind: "box", id: "box:0", color: "#000000", medianColor: "#ff7f0e", width: 1, position: 1, halfWidth: 0.25, low: 1, q1: 2, median: 3, q3: 4, high: 5, outliers: [9] };
    const boxed = { ...plan, panels: [{ ...plan.panels[0]!, marks: [box] }] };
    const drawn = buildPlanOption({ plan: boxed, text }).series[0] as Series;
    const { children } = drawn.renderItem({}, { coord: (point: number[]) => point });
    expect(children[0].shape).toEqual({ x: 0.75, y: 2, width: 0.5, height: 2 });
    expect(children.at(-2)).toMatchObject({ type: "line", shape: { y1: 3, y2: 3 }, style: { stroke: "#ff7f0e" } });
    expect(children.at(-1)).toMatchObject({ type: "circle", shape: { cx: 1, cy: 9 } });
    expect(planTooltip(boxed, 0, 0, text)).toBe("A &#60;b&#62;<br/>1 \u00b7 2 \u00b7 3 \u00b7 4 \u00b7 5");
  });

  it("gives each panel its own grid and axes", () => {
    const panels = [plan.panels[0]!, { ...plan.panels[0]!, id: "B", marks: [marks[2]!] }];
    const built = buildPlanOption({ plan: { ...plan, panels }, text }) as Series;
    expect(built.grid).toHaveLength(2);
    expect(built.xAxis.map((item: Series) => item.gridIndex)).toEqual([0, 1]);
    expect(built.series[4].yAxisIndex).toBe(1);
    expect(built.dataZoom[1].yAxisIndex).toEqual([0, 1]);
  });

  it("hides the legend when the plan has none", () => {
    const bare = { ...plan, panels: [{ ...plan.panels[0]!, legend: [] }] };
    expect(buildPlanOption({ plan: bare, text }).legend.show).toBe(false);
  });
});

describe("mesh marks", () => {
  const labels = axis([[0, "A"], [1, "B"]], "category");
  const cells: RenderPlanMark = {
    kind: "mesh", id: "heatmap:1", group: "Correlation", shape: "cells", x: [0, 1], y: [0, 1],
    values: [[1, -0.5], [null, 1]], colorDomain: [-1, 1], palette: ["#3b4cc0", "#dddddd", "#b40426"],
    colorTitle: "Correlation", decimation: null,
  };
  const heatmap: RenderPlan = {
    ...plan, source: { ...plan.source, kind: "heatmap" },
    panels: [{
      ...plan.panels[0]!, legend: [], marks: [cells],
      axes: { x: { ...labels, domain: [-0.5, 1.5] }, y: { ...labels, domain: [1.5, -0.5] }, y2: null, z: null },
    }],
  };

  it("draws heatmap cells with the plan's colour domain and its first row on top", () => {
    const built = buildPlanOption({ plan: heatmap, text }) as Series;
    expect(built.series[0].data).toEqual([[0, 0, 1], [1, 0, -0.5], [1, 1, 1]]);
    expect(built.visualMap).toEqual([expect.objectContaining({
      seriesIndex: 0, dimension: 2, min: -1, max: 1, inRange: { color: cells.palette }, text: ["1", "−1"],
    })]);
    const fine = structuredClone(heatmap);
    Object.assign(fine.panels[0]!.marks[0]!, { colorDomain: [4.57333, 10.4667] });
    expect((buildPlanOption({ plan: fine, text }) as Series).visualMap[0].text).toEqual(["10.47", "4.57"]);
    expect(built.yAxis[0]).toMatchObject({ min: -0.5, max: 1.5, inverse: true });
    expect(built.xAxis[0]).toMatchObject({ inverse: false, axisLabel: { rotate: 45 } });
    const coord = (point: number[]) => [point[0]! * 10, point[1]! * 10];
    const value = (dimension: number) => [1, 0, -0.5][dimension]!;
    const item = built.series[0].renderItem({}, { coord, value, visual: () => "#dddddd" });
    expect(item).toMatchObject({ shape: { x: 5, y: -5, width: 10, height: 10 }, style: { fill: "#dddddd" } });
    expect(planTooltip(heatmap, 0, 1, text)).toBe("A × B<br/>Correlation<br/>−0.5");
  });

  it("names the rows left of a heat map, and says of a crossed cell only that it has no value", () => {
    const map = heatGrid as unknown as RenderPlan;
    const built = buildPlanOption({ plan: map, text }) as unknown as { yAxis: { inverse: boolean; axisLabel: { formatter: (value: number) => string } }[]; grid: { left: number }[] };
    expect([0, 1, 2].map(built.yAxis[0]!.axisLabel.formatter)).toEqual(["L", "M", "H"]);
    expect(built.yAxis[0]!.inverse).toBe(true);
    expect((built as unknown as { visualMap: { text: string[] }[] }).visualMap[0]!.text[0]).toMatch(/^v\n44\./);
    const long = structuredClone(map);
    long.panels[0]!.axes.y.ticks[0]!.label = "A longer name";
    expect((buildPlanOption({ plan: long, text }) as unknown as typeof built).grid[0]!.left).toBeGreaterThan(built.grid[0]!.left);
    expect(planTooltip(map, 0, 0, text)).toMatch(/^L \u00d7 A<br\/>v<br\/>44\./);
    expect(planTooltip(map, 1, 0, text)).toBe("No value");
  });

  it("names each curve of a stack where it ends, and in a legend once they are zoomed away", () => {
    const plan = offsetLines as unknown as RenderPlan, panel = plan.panels[0]!;
    type Item = { style: { text: string; x: number; y: number; fill: string; fontWeight: string } };
    const built = (changed: RenderPlan, more = {}) => buildPlanOption({ plan: changed, text, width: 700, height: 440, ...more }) as unknown as {
      legend: { show: boolean }; grid: { right: number; left: number }[]; yAxis: { axisLabel: { customValues?: number[] } }[]; series: { id?: string; data: unknown[]; renderItem: (at: object, api: object) => Item }[] };
    const names = (option: ReturnType<typeof built>, of: RenderPlan) => {
      const { domain } = of.panels[0]!.axes.y, coordSys = { x: 60, y: 40, width: 500, height: 340 };
      const series = option.series.find(({ id }) => id === "end-names-A");
      const coord = ([, y]: number[]) => [560, 380 - (y! - domain[0]) / (domain[1] - domain[0]) * 340];
      return series?.data.map((_, dataIndex) => series.renderItem({ dataIndex, coordSys }, { coord }).style);
    };
    const apartNames = built(plan);
    expect(apartNames.legend.show).toBe(false);
    expect(apartNames.grid[0]!.right).toBeGreaterThan(24);
    const drawn = names(apartNames, plan)!;
    expect(drawn.map(({ text, fill }) => [text, fill])).toEqual([...panel.legend].reverse().map(({ label, color }) => [label, color]));
    const place = (y: number) => 380 - (y - panel.axes.y.domain[0]) / (panel.axes.y.domain[1] - panel.axes.y.domain[0]) * 340;
    drawn.forEach(({ x, y }, index) => { expect(x).toBeGreaterThan(560); expect(y).toBeCloseTo(place([51, 26, 1][index]!)); });
    // Lines that end together: their names keep a line apart.
    const together = { ...plan, panels: [{ ...panel, legend: panel.legend.map((entry) => ({ ...entry, y: 26 })) }] };
    const ys = names(built(together), together)!.map(({ y }) => y);
    expect(Math.min(...ys.slice(1).map((y, index) => y - ys[index]!))).toBeGreaterThanOrEqual(12);
    expect((ys[0]! + ys.at(-1)!) / 2).toBeCloseTo(place(26));
    const zoomed = built(plan, { zoomed: true });
    expect(names(zoomed, plan)).toBeUndefined();
    expect(zoomed.legend.show).toBe(true);
    // The heights of lifted curves are no values, zoomed or not.
    expect([apartNames, zoomed].map(({ yAxis }) => yAxis[0]!.axisLabel.customValues)).toEqual([[], []]);
    expect(zoomed.grid[0]!.right).toBe(apartNames.grid[0]!.right);
  });

  it.each([[[0, 50], [0, 50]], [[0, 4], [-3, 7]], [[0, 0, 0, 100], [-10, 0, 10, 100]]])("moves labels as little as keeps them apart, as the export does", (middles, placed) => {
    spread(middles, middles.map(() => 10), -20, 120).forEach((place, index) => expect(place).toBeCloseTo(placed[index]!));
  });

  it("keeps the names of many lines between two heights, and cuts long ones in their middle", () => {
    expect(spread([0, 4, 98], [10, 10, 10], 0, 100)).toEqual([5, 15, 95]);
    expect(spread([0, 5, 10], [10, 10, 10], 0, 20)).toEqual([0, 10, 20]);
    const written = (name: string) => name.match(/.{1,10}/g)!.join("\n");
    expect(cutName("sample 01 at 37 °C, 24 h", written, 3)).toBe(written("sample 01 at 37 °C, 24 h"));
    expect(cutName("sample 01 at 37 °C, 24 h", written, 1)).toBe("sampl…24 h");
  });

  // 101 x 101 with a peak at (1, 1) that the low-cost grid leaves out.
  const side = 101;
  const grid = Array.from({ length: side }, (_, index) => index);
  const surface: RenderPlan = {
    ...plan, source: { ...plan.source, kind: "surface3d" },
    panels: [{
      ...plan.panels[0]!, legend: [],
      marks: [{
        kind: "mesh", id: "surface:1", group: "Z", shape: "surface", x: grid, y: grid,
        values: grid.map((y) => grid.map((x) => (x === 1 && y === 1 ? 999 : x + y))),
        colorDomain: [0, 999], palette: ["#440154", "#fde725"], colorTitle: "", decimation: null,
      }],
      axes: {
        x: axis([[0, "0"], [100, "100"]], "linear"), y: axis([[0, "0"], [100, "100"]], "linear"), y2: null,
        z: { ...axis([[0, "0"], [1000, "1000"]], "linear"), domain: [-50, 1050], title: "Z" },
      },
    }],
  };
  const view = { alpha: 25, beta: 40, distance: 200 };

  it("draws every surface point unless the browser asks for fewer", () => {
    const full = buildSurfacePlanOption({ plan: surface, view }) as Series;
    expect(full.series[0].data).toHaveLength(side * side);
    expect(full.series[0].dataShape).toEqual([side, side]);
    expect(full.zAxis3D).toMatchObject({ min: -50, max: 1050, name: "Z" });
    expect([0, 1000, -50, 1050].map((value) => full.zAxis3D.axisLabel.formatter(value))).toEqual(["0", "1000", "", ""]);
    expect(full.grid3D.viewControl).toMatchObject(view);
  });

  it("keeps a rectangular grid, its edges and the full colour scale on the low-cost limit", () => {
    const reduced = buildSurfacePlanOption({ plan: surface, pointLimit: 800, view }) as Series;
    const [{ data, dataShape }] = reduced.series;
    expect(data.length).toBeLessThanOrEqual(800);
    expect(data.length).toBe(dataShape[0] * dataShape[1]);
    expect(data[0]).toEqual([0, 0, 0]);
    expect(data.at(-1)).toEqual([100, 100, 200]);
    expect(data.some((point: number[]) => point[2] === 999)).toBe(false);
    expect(reduced.visualMap).toMatchObject({ min: 0, max: 999, dimension: 2, inRange: { color: ["#440154", "#fde725"] } });
  });

  it("hides axis names and the colour scale when the viewer turns them off", () => {
    const bare = buildSurfacePlanOption({ plan: surface, showAxes: false, showLegend: false, view }) as Series;
    expect([bare.xAxis3D.name, bare.visualMap.show]).toEqual(["", false]);
  });
});

describe("zoom window", () => {
  it("narrows and widens around its middle and stays inside the data", () => {
    expect(zoomedWindow({ start: 0, end: 100 }, -25)).toEqual({ start: 12.5, end: 87.5 });
    expect(zoomedWindow({ start: 12.5, end: 87.5 }, 25)).toEqual({ start: 0, end: 100 });
    expect(zoomedWindow({ start: 0, end: 10 }, 25)).toEqual({ start: 0, end: 35 });
    expect(zoomedWindow({ start: 49, end: 51 }, -25)).toEqual({ start: 49, end: 51 });
  });
});

describe("log and symlog axes", () => {
  const scaledAxis = (scale: "log10" | "symlog", domain: [number, number], ticks: number[]) => ({
    scale, domain, title: "mV", niceRule: null, grid: true, ticks: ticks.map((value) => ({ value, label: String(value) })),
  });
  const points: RenderPlanMark = { ...base, kind: "points", id: "points:0", marker: "o", size: 4, opacity: 1, axis: "y", x: [1, 2], y: [1, 1000], sourceRefs: ["o1", "o2"], decimation: null };
  const error: RenderPlanMark = { ...base, kind: "errorbar", id: "error:0", width: 1, capSize: 2, opacity: 1, axis: "y", x: [1], y: [100], error: [90] };
  const segments: RenderPlanMark = { ...base, kind: "segments", id: "pairs:0", width: 1, opacity: 1, x0: [1], y0: [10], x1: [2], y1: [100], sourceRefs: [["o1", "o2"]] };
  const logged = (scale: "log10" | "symlog", list: RenderPlanMark[], domain: [number, number] = [0.1, 10000]): RenderPlan => ({
    ...plan,
    panels: [{
      ...plan.panels[0]!, marks: list,
      axes: { x: axis([[1, "1"], [2, "2"]], "linear"), y: scaledAxis(scale, domain, [1, 10, 100, 1000]), y2: null, z: null },
    }],
  });

  it("states a log axis in decades with the plan's labels", () => {
    const { yAxis: [yAxis] } = buildPlanOption({ plan: logged("log10", [points]), text, zoomed: true }) as Series;
    expect(yAxis.type).toBe("value");
    expect([yAxis.min, yAxis.max]).toEqual([-1, 4]);
    expect(yAxis.axisLabel.customValues).toEqual([0, 1, 2, 3]);
    expect(yAxis.axisLabel.formatter(2)).toBe("100");
    expect(yAxis.axisLabel.formatter(0.5)).toBe("3.16228");
  });

  it("places points, segments and both error bar ends by the scale", () => {
    const built = buildPlanOption({ plan: logged("log10", [points, error, segments]), text, selected: ["o2"] });
    const [dots, bar, lines, selection] = built.series as Series[];
    expect(dots.data).toEqual([[1, 0], [2, 3]]);
    expect(lines.data).toEqual([{ coords: [[1, 1], [2, 2]] }]);
    expect(selection.data).toEqual([[2, 3]]);
    const { children } = bar.renderItem({ dataIndex: 0 }, { coord: (point: number[]) => point });
    expect(children[0].shape.y1).toBeCloseTo(Math.log10(190));
    expect(children[0].shape.y2).toBeCloseTo(1);
  });

  it("keeps real values in the tooltip", () => {
    expect(planTooltip(logged("log10", [points]), 0, 1, text)).toContain("1000");
  });

  it("shows real values in the shared tooltip, which is fed the drawn positions", () => {
    const noted = logged("log10", [points]);
    const [dots] = buildPlanOption({ plan: noted, text }).series as Series[];
    const tooltip = planAxisTooltip(noted)([{ seriesName: "A", seriesIndex: 0, value: dots.data[1] }]);
    expect(tooltip).toBe("2<br/>A: 1000");
  });

  it("is linear near zero on a symlog axis and mirrors negatives", () => {
    const mirrored: RenderPlanMark = { ...points, y: [-9, 9] };
    const built = buildPlanOption({ plan: logged("symlog", [mirrored], [-99, 99]), text });
    const [dots] = built.series as Series[];
    expect(dots.data[0][1]).toBeCloseTo(-1);
    expect(dots.data[1][1]).toBeCloseTo(1);
    const { yAxis: [yAxis] } = built as Series;
    expect(yAxis.min).toBeCloseTo(-2);
    expect(yAxis.max).toBeCloseTo(2);
  });

  it("leaves a linear plan's series untouched", () => {
    expect(series(2).data).toEqual([[0.1, 1], [1.2, 3]]);
  });
});

describe("annotations", () => {
  const frame = { x: 100, y: 20, width: 400, height: 300 };
  const identity = { coord: (point: number[]) => point };
  const notes: NonNullable<RenderPlan["panels"][number]["notes"]> = [
    { kind: "text", x: 1, y: 2, text: "peak" },
    { kind: "hline", value: 3, label: "limit" },
    { kind: "vline", value: 2, label: "" },
    { kind: "rect", x: [0, 1], y: [1, 3], label: "window", labelAt: [0, 3] },
    { kind: "bracket", x: [0, 2], y: 4, foot: 3.9, label: "p < 0.01", labelAt: [1, 4] },
  ];
  const noted: RenderPlan = { ...plan, panels: [{ ...plan.panels[0]!, notes }] };
  const built = buildPlanOption({ plan: noted, text }).series as Series[];
  const under = built.find((series) => series.id === "notes-under-A")!;
  const over = built.find((series) => series.id === "notes-A")!;
  const drawn = (index: number) => over.renderItem({ dataIndex: index, coordSys: frame }, identity).children;

  it("draws every text in the given font, annotations included", () => {
    const styled = buildPlanOption({ plan: noted, text, fontFamily: "Arial, sans-serif" });
    expect(styled.textStyle.fontFamily).toBe("Arial, sans-serif");
    const layer = (styled.series as Series[]).find((series) => series.id === "notes-A")!;
    const label = layer.renderItem({ dataIndex: 0, coordSys: frame }, identity).children[0];
    expect(label.style).toMatchObject({ text: "peak", fontFamily: "Arial, sans-serif" });
    // A result longer than a phone's plot wraps inside it.
    expect(label.style).toMatchObject({ overflow: "break" });
    expect(label.style.width).toBeLessThan(frame.width);
    const squared: RenderPlan = { ...plan, panels: [{ ...plan.panels[0]!, notes: [{ kind: "text", x: 1, y: 2, text: "R^{2}" }] }] };
    const raised = (buildPlanOption({ plan: squared, text, fontFamily: "Arial, sans-serif" }).series as Series[]).find((series) => series.id === "notes-A")!
      .renderItem({ dataIndex: 0, coordSys: frame }, identity).children[0];
    expect(raised.style.rich.sup.fontFamily).toBe("Arial, sans-serif");
  });

  it("adds nothing to a plan without notes", () => {
    const ids = (buildPlanOption({ plan, text }).series as Series[]).map((series) => series.id);
    expect(ids.filter((id: string) => id.startsWith("notes"))).toEqual([]);
  });

  it("keeps every mark at its plan index and stays out of the tooltip", () => {
    expect(built.map((series) => series.id)).toEqual([...marks.map((mark) => mark.id), "notes-under-A", "notes-A", "selection"]);
    expect([under.silent, over.silent, under.tooltip.show, over.tooltip.show]).toEqual([true, true, false, false]);
    expect(under.z).toBeLessThan(Math.min(...built.slice(0, marks.length).map((series) => series.z)));
    expect(over.z).toBeGreaterThan(Math.max(...built.slice(0, marks.length).map((series) => series.z)));
  });

  it("draws text centred on its point", () => {
    const [label] = drawn(0);
    expect(label.style).toMatchObject({ text: "peak", x: 1, y: 2, align: "center", verticalAlign: "middle", fontSize: 12 });
  });

  it("runs reference lines across the whole panel", () => {
    const [across, label] = drawn(1);
    expect(across.shape).toEqual({ x1: 100, y1: 3, x2: 500, y2: 3 });
    expect(across.style.lineDash).toBe("dashed");
    expect(label.style).toMatchObject({ text: "limit", x: 496, y: -1, align: "right", verticalAlign: "bottom" });
    const up = drawn(2);
    expect(up).toHaveLength(1);
    expect(up[0].shape).toEqual({ x1: 2, y1: 20, x2: 2, y2: 320 });
  });

  it("shades a range under the marks and labels its top left corner", () => {
    const shade = under.renderItem({ dataIndex: 0 }, identity);
    expect(shade.shape).toEqual({ x: 0, y: 1, width: 1, height: 2 });
    expect(shade.style.opacity).toBe(0.12);
    expect(drawn(3)[0].style).toMatchObject({ text: "window", x: 4, y: 7, align: "left", verticalAlign: "top" });
  });

  it("draws a bracket down to the planned feet with its label above the middle", () => {
    const [line, label] = drawn(4);
    expect(line.shape.points).toEqual([[0, 3.9], [0, 4], [2, 4], [2, 3.9]]);
    expect(label.style).toMatchObject({ text: "p < 0.01", x: 1, y: 0, align: "center", verticalAlign: "bottom" });
  });

  it("places notes by the axis scale", () => {
    const logAxis = {
      scale: "log10" as const, domain: [1, 1000] as [number, number], title: "mV", niceRule: null, grid: true,
      ticks: [1, 10, 100, 1000].map((value) => ({ value, label: String(value) })),
    };
    const logged: RenderPlan = {
      ...plan,
      panels: [{
        ...plan.panels[0]!, marks: [], axes: { ...plan.panels[0]!.axes, y: logAxis },
        notes: [{ kind: "bracket", x: [0, 2], y: 100, foot: 10, label: "", labelAt: [1, 100] }],
      }],
    };
    const [series] = buildPlanOption({ plan: logged, text }).series as Series[];
    expect(series.data).toEqual([[0, 2]]);
    const [line] = series.renderItem({ dataIndex: 0, coordSys: frame }, identity).children;
    expect(line.shape.points).toEqual([[0, 1], [0, 2], [2, 2], [2, 1]]);
  });
});

describe("placement fixture shared with the API tests", () => {
  const fixture = placement as unknown as {
    positions: { scale: "linear" | "log10" | "symlog"; value: number; position: number }[];
    plan: RenderPlan;
    placed: { points: number[][]; bracket: number[][]; bracketLabel: number[]; rectLabel: number[] };
    logHistogram: { plan: RenderPlan; placed: number[][] };
    layered: { plan: RenderPlan; drawOrder: string[] };
  };

  it("draws a layered panel's marks in the order the export draws them, notes above all", () => {
    const { plan: layeredPlan, drawOrder } = fixture.layered;
    const marks = layeredPlan.panels[0]!.marks;
    const series = buildPlanOption({ plan: layeredPlan, text }).series as (Series & { z: number })[];
    const order = marks.map((mark, index) => ({ id: mark.id, z: series[index]!.z, index }))
      .sort((a, b) => a.z - b.z || a.index - b.index).map((item) => item.id);
    expect(order).toEqual(drawOrder);
    const noted = { ...layeredPlan, panels: [{ ...layeredPlan.panels[0]!, notes: [{ kind: "hline" as const, value: 5, label: "" }] }] };
    const withNotes = buildPlanOption({ plan: noted, text }).series as (Series & { z: number })[];
    const top = withNotes.find((item) => item.id === `notes-${layeredPlan.panels[0]!.id}`)!;
    expect(top.z).toBeGreaterThan(Math.max(...withNotes.slice(0, marks.length).map((item) => item.z)));
  });
  const close = (got: number[][], want: number[][]) => got.forEach((point, i) =>
    point.forEach((value, j) => expect(value).toBeCloseTo(want[i]![j]!, 9)));

  it("draws a log-count histogram's bins from the axis floor, as the API places them", () => {
    const { plan: histogram, placed } = fixture.logHistogram;
    const series = buildPlanOption({ plan: histogram, text }).series as Series[];
    const bins = series.find((item) => String(item.id).startsWith("histogram:"))!;
    const drawn = placed.map((_, index) => bins.renderItem(
      { dataIndex: index }, { coord: (point: number[]) => point },
    ).shape as { x: number; y: number; width: number; height: number });
    close(drawn.map((rect) => [rect.x, rect.y, rect.x + rect.width, rect.y + rect.height]), placed);
    expect(drawn.filter((rect) => rect.height === 0).length).toBeGreaterThan(0);
  });

  it("places sample values where the API places them, and back", () => {
    for (const { scale, value, position } of fixture.positions) {
      expect(axisPosition(scale, value)).toBeCloseTo(position, 12);
      expect(axisValue(scale, position)).toBeCloseTo(value, 6 - Math.ceil(Math.log10(Math.abs(value) + 1)));
    }
  });

  it("draws the fixture plan's points and notes at the positions the API states", () => {
    const series = buildPlanOption({ plan: fixture.plan, text }).series as Series[];
    const dots = series.find((item) => item.type === "scatter" && item.id !== "selection")!;
    close(dots.data, fixture.placed.points);
    const notes = series.find((item) => String(item.id).startsWith("notes-") && !String(item.id).startsWith("notes-under"))!;
    const frame = { x: 0, y: 0, width: 1, height: 1 };
    const draw = (index: number) => notes.renderItem({ dataIndex: index, coordSys: frame }, { coord: (point: number[]) => point }).children;
    const [line, label] = draw(4);
    close(line.shape.points, fixture.placed.bracket);
    expect(label.style.x).toBeCloseTo(fixture.placed.bracketLabel[0]!, 9);
    const [window] = draw(3);
    expect(window.style.x - 4).toBeCloseTo(fixture.placed.rectLabel[0]!, 9);
    expect(window.style.y - 4).toBeCloseTo(fixture.placed.rectLabel[1]!, 9);
  });
});

describe("research plan parity", () => {
  it.each(Object.entries(researchPlans))("draws the saved %s plan", (_, value) => {
    const research = value as RenderPlan;
    const panel = research.panels[0]!;
    const built = buildPlanOption({ plan: research, text });
    expect(built.legend.data.map((entry) => entry.name)).toEqual(panel.legend.map((entry) => entry.label));
    for (const [i, mark] of panel.marks.entries()) {
      const drawn = built.series[i] as Series;
      expect(drawn.id).toBe(mark.id);
      if (mark.kind === "rects") {
        const rect = drawn.renderItem({ dataIndex: 0 }, { coord: (p: number[]) => p });
        expect(rect.shape.height).toBeCloseTo(Math.abs(mark.y1[0]! - mark.y0[0]!));
        expect(drawn.z).toBeLessThan(4);
      } else if (mark.kind === "points" || mark.kind === "polyline") {
        expect(drawn.data).toEqual(mark.x.map((x, j) => [x, mark.y[j]]));
      } else if (mark.kind === "summary") {
        expect(planTooltip(research, i, 0, planText(true))).toContain(planText(true)[mark.statistic]);
      } else if (mark.kind === "box") {
        expect(drawn.data).toEqual([[mark.position, mark.median]]);
      } else if (mark.kind === "errorbar") {
        const lines = drawn.renderItem({ dataIndex: 0 }, { coord: (p: number[]) => p }).children;
        expect(lines[0].shape.y1).toBeCloseTo(mark.y[0]! + mark.error[0]!);
        expect(lines[0].shape.y2).toBeCloseTo(mark.y[0]! - mark.error[0]!);
      }
    }
  });
});

it("renders star thresholds in the legend even without a group legend", () => {
  const caption = "ns > 0.05   * ≤ 0.05   ** ≤ 0.01   *** ≤ 0.001   **** ≤ 0.0001";
  const starred: RenderPlan = {
    ...plan, panels: [{ ...plan.panels[0]!, legend: [], legendCaption: caption }],
  };
  const chart = init(null, undefined, { renderer: "svg", ssr: true, width: 800, height: 400 });
  try {
    chart.setOption(buildPlanOption({ plan: starred, text }) as EChartsOption);
    expect(chart.renderToSVGString().replaceAll("&gt;", ">")).toContain(caption);
  } finally {
    chart.dispose();
  }
});

it("stops a line where a new run starts and still names each point", () => {
  const mark: RenderPlanMark = {
    ...base, kind: "polyline", id: "line:0", width: 1.5, lineStyle: "solid", markerSize: 4, axis: "y",
    x: [0, 1, 0, 1, 0, 1], y: [10, 11, 20, 21, 30, 31], breaks: [2, 4], decimation: null,
  };
  const linear = axis([[0, "0"], [1, "1"]], "linear");
  const panel = { ...plan.panels[0]!, marks: [mark], axes: { x: linear, y: axis([[0, "0"], [40, "40"]], "linear"), y2: null, z: null } };
  const broken = { ...plan, panels: [panel] };
  const [series] = buildPlanOption({ plan: broken, text }).series as { data: (number | null)[][] }[];
  expect(series!.data).toEqual([[0, 10], [1, 11], [null, null], [0, 20], [1, 21], [null, null], [0, 30], [1, 31]]);
  expect([0, 1, 3, 4, 6, 7].map((index) => planTooltip(broken, 0, index, text).split("<br/>")[1]))
    .toEqual(["10", "11", "20", "21", "30", "31"]);
  // A captured line on a log axis keeps its breaks as well.
  const log = { ...linear, scale: "log10" as const };
  const placed = buildPlanOption({ plan: { ...broken, panels: [{ ...panel, axes: { ...panel.axes, y: log } }] }, text });
  expect((placed.series as { data: (number | null)[][] }[])[0]!.data[2]).toEqual([null, null]);

  const chart = init(null, undefined, { renderer: "svg", ssr: true, width: 400, height: 300 });
  try {
    chart.setOption(buildPlanOption({ plan: broken, text }) as EChartsOption);
    const line = chart.renderToSVGString().match(/<path d="([^"]*)"[^>]*stroke="#1768ac"[^>]*>/g)!
      .find((path) => path.includes('fill="none"'))!;
    expect(line.match(/M/g)).toHaveLength(3);
  } finally {
    chart.dispose();
  }
});

describe("layout of new drawings", () => {
  const drawn = (labels: string[], width: number, title = "", clear = true) => {
    const panel = plan.panels[0]!;
    const x = { ...axis(labels.map((label, index) => [index, label]), "category"), domain: [-0.5, labels.length - 0.5] as [number, number] };
    const option = buildPlanOption({
      plan: { ...plan, geometry: { ...plan.geometry, layout: clear ? "clear-text-v1" : null }, panels: [{ ...panel, title, marks: [], axes: { ...panel.axes, x } }] },
      text, width,
    });
    const chart = init(null, undefined, { renderer: "svg", ssr: true, width, height: 440 });
    try {
      chart.setOption(option as EChartsOption);
      const svg = chart.renderToSVGString();
      return { option, texts: [...svg.matchAll(/<text[^>]*>([^<]*)<\/text>/g)].map((match) => match[1]!) };
    } finally { chart.dispose(); }
  };

  it.each(placement.names)("writes the names of $labels.length groups at $pitch as the export does", ({ labels, pitch, size, written }) => {
    const names = categoryNames(labels, pitch, size);
    expect(names.labels).toEqual(written.labels);
    expect(names.angle).toBe(written.angle);
    expect(names.size).toBeCloseTo(written.size, 9);
  });

  it.each([390, 760])("draws every name of ten groups %i px wide, with room for it below the axis", (width) => {
    const { option, texts } = drawn(Array.from({ length: 10 }, (_, index) => `Dose ${index}\nn = 8`), width);
    for (let index = 0; index < 10; index += 1) expect(texts.some((line) => line.startsWith(`Dose ${index}`))).toBe(true);
    const { rotate, fontSize = 12, formatter } = option.xAxis[0]!.axisLabel as { rotate: number; fontSize?: number; formatter: (value: number) => string };
    expect(rotate).toBe(width === 390 ? 45 : 0);
    const lines = formatter(0).split("\n");
    const depth = rotate ? labelEm(lines[0]!) * fontSize * Math.sin(Math.PI / 4) : lines.length * fontSize;
    expect(Number(option.grid[0]!.bottom)).toBeGreaterThan(depth + 8);
  });

  it("stands a legend at the side in a room of its own, with long names on several lines", () => {
    const name = "High fat diet with the long name of a drug";
    const legend = ["Control", name].map((label) => ({ label, color: "#1768ac", symbol: "line" as const }));
    const built = (legendAt?: "right") => buildPlanOption({ plan: { ...plan, geometry: { ...plan.geometry, layout: "names-v1" }, panels: [{ ...plan.panels[0]!, legend, ...(legendAt && { legendAt }) }] }, text, width: 700, height: 440 });
    const above = built(), side = built("right");
    const right = (option: typeof side) => Number(option.grid[0]!.right);
    expect(right(above)).toBe(24);
    expect(right(side)).toBeGreaterThan(120);
    expect(right(side)).toBeLessThan(0.3 * 700 + 40);
    expect(side.legend).toMatchObject({ orient: "vertical", left: 700 - right(side) + 10 });
    expect(side.legend.formatter(name).split("\n").length).toBeGreaterThan(1);
    expect(above.legend.formatter(name)).toBe(name);
  });

  it("gives a long title its lines, and moves the legend and the plot below them", () => {
    const { option } = drawn(["A", "B"], 390, "Tumour volume of the animals after three weeks of treatment");
    const rows = option.title.text.split("\n").length;
    expect(rows).toBeGreaterThan(1);
    const legend = option.legend as { top: number };
    expect(legend.top).toBeGreaterThanOrEqual(5 + rows * 15);
    expect(Number(option.grid[0]!.top)).toBeGreaterThan(legend.top + 20);
  });

  it("leaves a plan without the rule as it was", () => {
    const labels = Array.from({ length: 10 }, (_, index) => `Dose ${index}\nn = 8`);
    const { option } = drawn(labels, 390, "Title", false);
    expect(option.xAxis[0]!.axisLabel).toMatchObject({ rotate: 30 });
    expect(option.grid[0]).toMatchObject({ top: 74, bottom: 72 });
    expect((option.xAxis[0]!.axisLabel as { formatter: (value: number) => string }).formatter(0)).toBe(labels[0]);
  });
});

describe("lying charts", () => {
  type Pair = {
    upright: RenderPlan; plan: RenderPlan; marks: Record<string, number[][]>;
    notes: { hline: number; vline: number; rect: number[][]; rectLabel: number[]; text: number[]; bracket: number[][]; bracketLabel: number[] };
  };
  const pairs = placement.lying as unknown as Pair[];
  const named = pairs.map((pair) => [pair.plan.source.kind, pair] as const);
  const turned = (points: number[][]) => points.map(([x, y]) => [y!, x!]);
  type Shape = Record<string, number> & { points?: number[][] };
  type Item = { type: string; shape?: Shape; children?: Item[] };
  const identity = { coord: (point: number[]) => point, value: () => 0, visual: () => "" };
  /** Every point a drawn item goes through. */
  const through = ({ type, shape = {} as Shape, children }: Item): number[][] => {
    if (children) return children.flatMap(through);
    if (shape.points) return shape.points;
    if (type === "rect") return [[shape.x!, shape.y!], [shape.x! + shape.width!, shape.y! + shape.height!], [shape.x!, shape.y! + shape.height!], [shape.x! + shape.width!, shape.y!]];
    if (type === "line") return [[shape.x1!, shape.y1!], [shape.x2!, shape.y2!]];
    return [];
  };
  const drawnThrough = (series: { type: string; data: unknown[]; renderItem?: unknown }): number[][] => {
    if (series.type === "lines") return (series.data as { coords: number[][] }[]).flatMap(({ coords }) => coords);
    if (series.type !== "custom") return series.data as number[][];
    const draw = series.renderItem as (params: { dataIndex: number }, api: typeof identity) => Item;
    return series.data.flatMap((_, dataIndex) => through(draw({ dataIndex }, identity)));
  };

  it.each(named.flatMap(([kind, pair]) => [[kind, "upright", pair] as const, [kind, "lying", pair] as const]))(
    "draws every mark of a %s chart (%s) where the export has it", (_, way, pair) => {
      const lying = way === "lying", shown = lying ? pair.plan : pair.upright;
      const { series } = buildPlanOption({ plan: shown, text });
      shown.panels[0]!.marks.forEach((mark, index) => {
        const got = drawnThrough(series[index] as Parameters<typeof drawnThrough>[0]);
        for (const [x, y] of lying ? pair.marks[mark.id]! : turned(pair.marks[mark.id]!)) {
          expect(Math.min(...got.map(([gx, gy]) => Math.max(Math.abs(gx! - x!), Math.abs(gy! - y!)))), mark.id).toBeLessThan(1e-9);
        }
      });
      // A point that is marked is marked where it is drawn.
      const points = shown.panels[0]!.marks.find((mark) => mark.kind === "points")!;
      if (points.kind !== "points") throw new Error();
      const marked = buildPlanOption({ plan: shown, text, selected: [points.sourceRefs[1]!] }).series.at(-1) as { data: number[][] };
      const at = pair.marks[points.id]![1]!;
      marked.data[0]!.forEach((value, i) => expect(value).toBeCloseTo((lying ? at : turned([at])[0]!)[i]!, 9));
    });

  it.each(named)("has the values of a %s chart below and its groups from the top down", (_, { plan: lying, upright }) => {
    const { xAxis: [below], yAxis: [side], grid: [grid], dataZoom } = buildPlanOption({ plan: lying, text });
    const { x, y } = lying.panels[0]!.axes;
    expect(below!.name).toBe(y.title);
    expect(below!.inverse).toBe(false);
    expect(below!.axisTick.customValues).toHaveLength(y.ticks.length);
    expect(side!.inverse).toBe(true);
    expect([side!.min, side!.max]).toEqual([...x.domain].reverse());
    expect(side!.axisLabel.customValues).toEqual(x.ticks.map(({ value }) => value));
    expect([below!.splitLine.show, side!.splitLine.show]).toEqual([true, false]);
    expect(dataZoom.map(({ id }) => id)).toEqual(["zoom-x", "zoom-y"]);
    expect(Number(grid!.left)).toBeGreaterThan(40);
    // The same words for the same item.
    lying.panels[0]!.marks.forEach((_mark, index) => expect(planTooltip(lying, index, 0, text)).toBe(planTooltip(upright, index, 0, text)));
  });

  it("puts reference lines, a shaded range and a bracket with their labels where the export has them", () => {
    const { plan: lying, notes: want } = pairs[0]!;
    const { series } = buildPlanOption({ plan: lying, text });
    const frame = { x: -100, y: -200, width: 1000, height: 2000 };
    const over = (series as Series[]).find((item) => String(item.id) === "notes-A")!, under = (series as Series[]).find((item) => String(item.id) === "notes-under-A")!;
    const draw = (index: number) => over.renderItem({ dataIndex: index, coordSys: frame }, identity).children as unknown as (Item & { x: number; y: number; rotation: number; style: Record<string, number | string> })[];
    const [limit, limitLabel] = draw(0), [start, startLabel] = draw(1), [windowLabel] = draw(2), [peak] = draw(3), [bracket, label] = draw(4);
    const close = (got: number[], to: number[]) => got.forEach((value, i) => expect(value).toBeCloseTo(to[i]!, 9));
    const { x1, x2, y1, y2 } = limit!.shape as Record<string, number>;
    close([x1!, x2!, y1!, y2!], [want.hline, want.hline, -200, 1800]);
    expect(limitLabel!.style).toMatchObject({ text: "limit", align: "left", verticalAlign: "top" });
    expect(start!.shape).toEqual({ x1: -100, x2: 900, y1: want.vline, y2: want.vline });
    expect(startLabel!.style).toMatchObject({ text: "start", align: "right", verticalAlign: "bottom" });
    // In the corner of the range by the ends of the axes, as the export has it.
    close([Number(windowLabel!.style.x) + 4, Number(windowLabel!.style.y) + 4], want.rectLabel);
    expect(windowLabel!.style).toMatchObject({ align: "right", verticalAlign: "bottom" });
    close([Number(peak!.style.x), Number(peak!.style.y)], want.text);
    bracket!.shape!.points!.forEach((point, index) => close(point, want.bracket[index]!));
    // Right of the bracket, read from the top down along it.
    close([label!.x - 4, label!.y], want.bracketLabel);
    expect(label!.rotation).toBe(-Math.PI / 2);
    const shaded = through((under.renderItem as unknown as (params: { dataIndex: number }, api: typeof identity) => Item)({ dataIndex: 0 }, identity));
    close(shaded[0]!, want.rect[0]!);
    close(shaded[1]!, want.rect[1]!);
  });

  it("writes the label of a lying bracket in smaller letters where the next line is near, and never over it", () => {
    const { plan: lying } = pairs[0]!, panel = lying.panels[0]!;
    const bracket = panel.notes!.find((note) => note.kind === "bracket")!;
    if (bracket.kind !== "bracket") throw new Error();
    const near = { ...bracket, x: [0, 1] as [number, number], y: 20, foot: 19, label: "p < 0.0001", labelAt: [0.5, 20] as [number, number] };
    const linear = { ...panel, axes: { ...panel.axes, y: { ...panel.axes.y, scale: "linear" as const, domain: [0, 100] as [number, number] } } };
    const plan = { ...lying, panels: [{ ...linear, notes: [near, { ...near, x: [0, 2], y: 30, foot: 29, labelAt: [1, 30] }] }] } as RenderPlan;
    const over = (buildPlanOption({ plan, text }).series as Series[]).find((item) => String(item.id) === "notes-A")!;
    // The value axis is as many pixels long as its values say, times `scale`.
    const label = (index: number, scale: number) => over.renderItem({ dataIndex: index, coordSys: { x: 0, y: 0, width: 1, height: 1 } }, { ...identity, coord: ([x, y]: number[]) => [x! * scale, y!] })
      .children.at(-1) as unknown as { x: number; style: { fontSize: number } };
    const whole = label(0, 3), small = label(0, 1.3), last = label(1, 1.3);
    expect(last.style.fontSize).toBe(small.style.fontSize);
    expect(small.style.fontSize).toBeLessThan(whole.style.fontSize);
    expect(small.style.fontSize).toBeGreaterThan(8);
    expect(small.x + small.style.fontSize).toBeLessThan(30 * 1.3);
  });

  it("keeps the label of a short lying bracket off the feet of the next one, and heeds none that is not beyond it", () => {
    const { plan: lying } = pairs[0]!, panel = lying.panels[0]!;
    const linear = { ...panel, axes: { ...panel.axes, y: { ...panel.axes.y, scale: "linear" as const, domain: [0, 100] as [number, number] } } };
    const mark = (group: number, y: number) => ({ kind: "bracket" as const, x: [group - 0.2, group + 0.2] as [number, number], y, foot: y - 2, label: "p < 0.0001", labelAt: [group, y] as [number, number] });
    // 40 px from group to group: a label of about 70 px reaches into the rows beside it.
    const size = (other: ReturnType<typeof mark>) => {
      const plan = { ...lying, panels: [{ ...linear, notes: [mark(0, 20), other] }] } as RenderPlan;
      const over = (buildPlanOption({ plan, text }).series as Series[]).find((item) => String(item.id) === "notes-A")!;
      const label = over.renderItem({ dataIndex: 0, coordSys: { x: 0, y: 0, width: 1, height: 1 } }, { ...identity, coord: ([x, y]: number[]) => [x! * 2, y! * 40] })
        .children.at(-1) as unknown as { x: number; style: { fontSize: number } };
      return { size: label.style.fontSize, end: label.x + label.style.fontSize };
    };
    const whole = size(mark(5, 27)).size, near = size(mark(1, 27));
    expect(near.size).toBeLessThan(whole);
    expect(near.end).toBeLessThan(25 * 2);
    expect(size(mark(1, 21)).size).toBe(whole);
  });

  it("turns the caps of an error bar with it", () => {
    const { plan: lying } = pairs[0]!;
    const index = lying.panels[0]!.marks.findIndex(({ kind }) => kind === "errorbar");
    const [line, ...caps] = (buildPlanOption({ plan: lying, text }).series[index] as Series).renderItem({ dataIndex: 0 }, identity).children;
    expect(line.shape.y1).toBe(line.shape.y2);
    for (const cap of caps) { expect(cap.shape.x1).toBe(cap.shape.x2); expect(cap.shape.y1).toBeLessThan(cap.shape.y2); }
  });

  it.each(placement.besideNames)("writes the names beside $labels.length rows in $room as the export does", ({ labels, room, pitch, size, written }) => {
    const names = besideNames(labels, room, pitch, size);
    expect(names.labels).toEqual(written.labels);
    expect(names.size).toBeCloseTo(written.size, 9);
    for (const label of names.labels) expect(labelEm(label) * names.size).toBeLessThanOrEqual(room + 1e-9);
  });

  it.each(placement.valueTitles)("breaks the name of the values $title in $room as the export does", ({ title, room, lines }) => {
    expect(titleLines(title, room)).toEqual(lines);
  });

  /** A lying chart with this name of its values in a real drawing, and the plot that got. */
  function plotOf(title: string, width: number, zoomed = false) {
    const { plan: lying } = pairs[0]!, panel = lying.panels[0]!;
    const y = { ...panel.axes.y, title, scale: "linear" as const, domain: [0, 1000] as [number, number], ticks: [0, 200, 400, 600, 800, 1000].map((value) => ({ value, label: `${value}` })) };
    const option = buildPlanOption({ plan: { ...lying, panels: [{ ...panel, notes: [], marks: [], axes: { ...panel.axes, y } }] }, text, width, zoomed });
    const chart = init(null, undefined, { renderer: "svg", ssr: true, width, height: 440 });
    try {
      chart.setOption(option as unknown as EChartsOption);
      const [left, right] = [0, 1000].map((value) => chart.convertToPixel({ gridIndex: 0 }, [value, 0])[0]!);
      const { bottom } = option.grid[0] as { bottom: number };
      return { left: left!, right: right!, bottom, name: String(option.xAxis[0]!.name), asked: option.grid[0] as { left: number; right: number }, labels: y.ticks.map(({ value }) => option.xAxis[0]!.axisLabel.formatter(value)).filter(Boolean) };
    } finally { chart.dispose(); }
  }

  it.each([340, 520, 700].flatMap((width) => [
    "Phosphorylated EGFR (fold of vehicle, normalised)", "Phosphorylated EGFR in tumour lysates (fold of the vehicle)",
    "Phosphorylated EGFR in tumour lysates after four weeks, normalised to total protein and loading (fold of vehicle)",
    "磷酸化表皮生长因子受体相对表达量（以总蛋白归一化，倍数）", "Volume\n(mm^{3})",
  ].map((title) => [width, title] as const)))("a lying plot %i px wide keeps its width under the name %s", (width, title) => {
    const short = plotOf("Volume", width), long = plotOf(title, width);
    expect(long.right - long.left).toBeCloseTo(short.right - short.left, 0);
    expect(long.left).toBeCloseTo(long.asked.left, 0);
    expect(width - long.right).toBeCloseTo(long.asked.right, 0);
    expect(long.labels).toEqual(short.labels);
    const lines = long.name.split("\n");
    expect(long.bottom).toBe(short.bottom + (lines.length - 1) * 16);
    for (const line of lines) expect(labelEm(line) * 12).toBeLessThanOrEqual(long.right - long.left);
    // Zoomed in, where the axis labels its window itself, the name stays on its lines.
    expect(plotOf(title, width, true).name).toBe(long.name);
  });

  it.each(placement.valueLabels)("leaves out the values of $labels that have no room, as the export does", ({ labels, places, size, shown }) => {
    expect(apart(labels, places, size)).toEqual(shown);
  });

  it.each([["en", 390], ["en", 760], ["zh", 390], ["zh", 760]] as const)("draws every long name whole at its row (%s, %i px)", (language, width) => {
    const { plan: lying } = pairs[0]!, panel = lying.panels[0]!;
    const names = language === "zh" ? ["低剂量化合物甲联合放射治疗四周", "对照组（溶剂处理，每日一次）", "高剂量"] : ["Compound A with an inhibitor of the pathway", "Vehicle control", "High dose"];
    const x = { ...panel.axes.x, ticks: panel.axes.x.ticks.map((tick, index) => ({ ...tick, label: `${names[index]}\nn = 8` })) };
    const y = { ...panel.axes.y, ticks: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100].map((value) => ({ value, label: `${value}00000` })) };
    const option = buildPlanOption({ plan: { ...lying, panels: [{ ...panel, notes: [], axes: { ...panel.axes, x, y } }] }, text, width });
    const [grid] = option.grid as { left: number; right: number; top: number; bottom: number }[];
    // The names take their share at most, and the plot keeps the larger part.
    expect(grid!.left).toBeLessThan(0.35 * width + 30);
    const chart = init(null, undefined, { renderer: "svg", ssr: true, width, height: 440 });
    try {
      chart.setOption(option as EChartsOption);
      const texts = [...chart.renderToSVGString().matchAll(/<text([^>]*)>([^<]*)<\/text>/g)].map((match) => ({ of: match[1]!, text: match[2]! }));
      const places = names.map((name) => {
        // The name is broken over lines; what they say together is all of it.
        const lines = String(option.yAxis[0]!.axisLabel.formatter(names.indexOf(name))).split("\n");
        expect(lines.slice(0, -1).join(language === "zh" ? "" : " ")).toBe(name);
        const drawn = texts.find((item) => item.text === lines[0])!;
        expect(drawn.of).toContain('text-anchor="end"');
        const [, left, top] = /translate\(([-\d.]+) ([-\d.]+)\)/.exec(drawn.of)!;
        expect(Number(left)).toBeLessThan(grid!.left);
        return Number(top);
      });
      expect([...places].sort((a, b) => a - b)).toEqual(places);
      // Values that have room for their neighbours, and no two on each other.
      const values = texts.filter((item) => /^\d+00000$/.test(item.text)).map((item) => ({ at: Number(/translate\(([-\d.]+) /.exec(item.of)![1]), wide: labelEm(item.text) * 12 }));
      expect(values.length).toBeGreaterThan(1);
      values.slice(1).forEach((item, index) => expect(item.at - values[index]!.at).toBeGreaterThan((item.wide + values[index]!.wide) / 2));
    } finally { chart.dispose(); }
  });
});
