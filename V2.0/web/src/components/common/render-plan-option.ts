import { summaries, summaryKeys, type SummaryKey } from "@/domain/capabilities";
import { chartLineType, geometryContract, gridColor } from "@/domain/chart-render-contract";
import { dateText } from "@/domain/dates";
import {
  axisPosition, axisValue, onScreen, type RenderPlan, type RenderPlanMark, type RenderPlanNote, type RenderPlanPanel,
} from "@/domain/render-plan";

import { apart, besideNames, besideRoom, categoryNames, flatLines, labelEm, titleLines } from "./category-names";
import { canvasLabels, labelText, parseLabel } from "./label-markup";

// The adapter only draws what the plan states: it computes no statistics, axes or geometry.
const TEXT_COLOR = "#20252d";
/** The height a plan is drawn in, in pixels. */
export const PLAN_HEIGHT = 440;
/** The line under a drawing: its zoom buttons, and what it discloses. */
export const PLAN_FOOT = 30;
/** A drawing with that line, for what stands in its place until it is there: what lies below then stays under the pointer. */
export const CHART_HEIGHT = PLAN_HEIGHT + 8 + PLAN_FOOT;
/** The height of the drawing above so many lines: both together stay as high as with one. */
export const planHeight = (lines: number) => PLAN_HEIGHT - Math.max(0, Math.min(6, lines) * 20 + 6 - PLAN_FOOT);
const POINT_PIXELS_PER_SIZE = 2;
const LABEL_PIXELS = 8;
const LONG_AXIS_TICKS = 4;
// A short line, or two dashes, as the export draws them; ECharts has no such legend icons.
const LINE_LEGEND_ICON = "path://M0 0h16v2H0z";
const DASHED_LEGEND_ICON = "path://M0 0h6v2H0zM10 0h6v2h-6z";
const LEGEND_ICONS = { line: LINE_LEGEND_ICON, marker: LINE_LEGEND_ICON, dashed: DASHED_LEGEND_ICON };
const ERRORBAR_CAP_PIXELS = 1.5;
// Annotation sizes are in points, as the export draws them.
const NOTE = geometryContract.annotation;
const LAYER_STEP = geometryContract.layers.step;
/** How far a panel's top layer is lifted; notes and the selection go above it. */
const layerLift = (panel: RenderPlanPanel) => Math.max(0, ...panel.marks.map((mark) => mark.layer ?? 0)) * LAYER_STEP;
const PIXELS_PER_POINT = 4 / 3;
// In font sizes; Verdana's, the widest of the chart fonts.
const WIDEST_DIGIT = 0.64;
const NOTE_GAP = NOTE.labelGap * PIXELS_PER_POINT;

const SYMBOLS = {
  o: { symbol: "circle", symbolRotate: 0 },
  s: { symbol: "rect", symbolRotate: 0 },
  "^": { symbol: "triangle", symbolRotate: 0 },
  D: { symbol: "diamond", symbolRotate: 0 },
  v: { symbol: "triangle", symbolRotate: 180 },
  "|": { symbol: "rect", symbolRotate: 0 },
} as const;

type PlanAxis = RenderPlanPanel["axes"]["x"];
type MeshMark = Extract<RenderPlanMark, { kind: "mesh" }>;
type Coordinate = [number, number];
type RenderApi = {
  coord: (point: number[]) => number[];
  value: (dimension: number) => number | string;
  visual: (key: "color") => string;
};
// Heatmap column names run at this angle, as the export draws them.
const CELL_LABEL_ROTATION = 45;
export type PlanText = Record<SummaryKey, string>;
export const planText = (zh: boolean): PlanText =>
  Object.fromEntries(summaryKeys.map((key) => [key, summaries[key].label[zh ? "zh" : "en"]])) as PlanText;
export type PlanColors = { text: string; grid: string };
const DEFAULT_COLORS: PlanColors = { text: TEXT_COLOR, grid: gridColor };
export const PLAN_ZOOM_IDS = ["zoom-x", "zoom-y"] as const;

const escapeHtml = (value: string) => value.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
// ECharts tooltips receive HTML. Only these fixed elements surround escaped text.
function tooltipLabel(line: string) {
  return line.split("\n").map(part => parseLabel(part).map(({ style, value }) => {
    const escaped = escapeHtml(value);
    if (style === "plain") return escaped;
    const tag = style === "italic" ? "i" : style;
    return `<${tag}>${escaped}</${tag}>`;
  }).join("")).join("<br/>");
}

const shown = (value: number) =>
  Number(value.toPrecision(6)).toString().replace(/-/g, "−");

/** The ends of a range, to a hundredth of it: 10.47, not 10.4667. */
const shownEnds = ([low, high]: readonly [number, number]) => {
  const places = high > low ? Math.min(Math.max(2 - Math.floor(Math.log10(high - low)), 0), 20) : 6;
  return [low, high].map((end) => shown(Number(end.toFixed(places)))) as [string, string];
};

/** Each cell that has a value, as [x, y, value]. */
const meshCells = (mark: MeshMark) =>
  mark.values.flatMap((row, j) =>
    row.flatMap((value, i) => (value === null ? [] : [[mark.x[i]!, mark.y[j]!, value]])));

function tooltipLines(mark: RenderPlanMark, index: number, text: PlanText) {
  switch (mark.kind) {
    case "mesh":
      return [mark.colorTitle || mark.group, shown(meshCells(mark)[index]![2]!)];
    case "points":
      return [mark.group, shown(mark.y[index]!)];
    case "polyline": {
      // The series holds an empty item before each new run (`brokenAt`).
      const empty = (mark.breaks ?? []).filter((start, before) => start + before < index).length;
      return [mark.group, shown(mark.y[index - empty]!)];
    }
    case "band":
    case "errorbar":
      return [mark.group];
    case "segments":
      // Those that cross out a cell join no two readings.
      return !mark.sourceRefs.length ? [mark.group] : [mark.group, `${shown(mark.y0[index]!)} → ${shown(mark.y1[index]!)}`];
    case "violin":
      return [mark.group, `n = ${mark.n}`, `h = ${shown(mark.bandwidth)} (${mark.bandwidthRule})`];
    case "summary":
      return [mark.group, `${text[mark.statistic]} = ${shown(mark.y)}`, `n = ${mark.n}`];
    case "rects":
      return mark.shape === "stairs"
        ? [mark.group, `${shown(mark.x0[index]!)} \u2013 ${shown(mark.x1[index]!)}`, shown(mark.y1[index]!)]
        : [mark.group, shown(mark.y1[index]!)];
    case "box":
      return [mark.group, [mark.low, mark.q1, mark.median, mark.q3, mark.high].map(shown).join(" \u00b7 ")];
  }
}

const scaled = (axis: PlanAxis) => axis.scale === "log10" || axis.scale === "symlog";
/** The y axis a mark is measured on; notes and unknown marks use the primary one. */
const yAxisOf = (panel: RenderPlanPanel, mark?: RenderPlanMark) =>
  mark && "axis" in mark && mark.axis === "y2" && panel.axes.y2 ? panel.axes.y2 : panel.axes.y;
const planMarks = (plan: RenderPlan) => plan.panels.flatMap((panel) => panel.marks);

export function planTooltip(plan: RenderPlan, seriesIndex: number, index: number, text: PlanText) {
  const { panel, mark } = plan.panels.flatMap((panel) => panel.marks.map((mark) => ({ panel, mark })))[seriesIndex] ?? {};
  if (!panel || !mark) return "";
  const lines = tooltipLines(mark, index, text);
  if (mark.kind === "mesh") {
    const [x, y] = meshCells(mark)[index]!, name = (axis: PlanAxis, at: number) => axis.ticks.find(({ value }) => value === at)?.label ?? shown(at);
    lines.unshift(`${name(panel.axes.y, y!)} \u00d7 ${name(panel.axes.x, x!)}`);
  }
  return lines.map(tooltipLabel).join("<br/>");
}

/** The shared tooltip of line and scatter charts: one x and each series' value there. */
export function planAxisTooltip(plan: RenderPlan) {
  const names = new Map(plan.panels.flatMap((panel) => panel.axes.x.ticks).map((tick) => [tick.value, tick.label]));
  const drawn = plan.panels.flatMap((panel) => panel.marks.map((mark) => ({ panel, mark })));
  // Series data holds axis positions; the tooltip shows the values they stand for.
  const real = (item: { seriesIndex?: number; value: [number, number] }) => {
    const { panel, mark } = drawn[item.seriesIndex ?? 0] ?? { panel: plan.panels[0]!, mark: undefined };
    const x = panel.axes.x;
    const y = yAxisOf(panel, mark);
    return [
      scaled(x) ? axisValue(x.scale, item.value[0]) : item.value[0],
      scaled(y) ? axisValue(y.scale, item.value[1]) : item.value[1],
    ] as const;
  };
  return (params: { seriesName: string; seriesIndex?: number; value: [number, number] }[]) => {
    const [first] = params;
    if (!first) return "";
    const x = real(first)[0], { dates, zero } = (drawn[first.seriesIndex ?? 0]?.panel ?? plan.panels[0]!).axes.x;
    return [dates ? dateText(x) : zero && x < zero.breakAt ? "0" : names.get(x) ?? shown(x), ...params.map((item) => `${item.seriesName}: ${shown(real(item)[1])}`)]
      .map(tooltipLabel).join("<br/>");
  };
}

/** The observations one drawn item stands for; violins and summaries have no single row. */
export function planSelection(plan: RenderPlan, seriesIndex: number, index: number): string[] {
  const mark = planMarks(plan)[seriesIndex];
  if (mark?.kind === "points") return mark.sourceRefs.length ? [mark.sourceRefs[index]!] : [];
  if (mark?.kind === "segments") return [...mark.sourceRefs[index]!];
  return [];
}

type Place = (point: number[]) => number[];

const lies = (panel: RenderPlanPanel) => panel.orientation === "horizontal";

// A log or symlog panel is drawn on linear ECharts axes: every coordinate goes through the plan's scale.
// A lying one has its values along the bottom: every coordinate is turned here, once for all marks and notes.
function placement(panel: RenderPlanPanel, mark?: RenderPlanMark): Place | null {
  const { x } = panel.axes;
  const y = yAxisOf(panel, mark);
  if (!scaled(x) && !scaled(y) && !lies(panel)) return null;
  return (point) => [...onScreen(panel, axisPosition(x.scale, point[0]!), axisPosition(y.scale, point[1]!)), ...point.slice(2)];
}

type PlacedSeries = {
  data: unknown[];
  renderItem?: (params: never, api: RenderApi) => unknown;
};
function placed<T extends PlacedSeries>(series: T, at: Place | null): T {
  if (!at) return series;
  const draw = series.renderItem;
  return {
    ...series,
    data: series.data.map((item) => Array.isArray(item)
      ? item[0] === null ? item : at(item as number[])
      : { ...(item as object), coords: (item as { coords: number[][] }).coords.map(at) }),
    ...(draw ? {
      renderItem: (params: never, api: RenderApi) => draw(params, {
        coord: (point) => api.coord(at(point)), value: (dimension) => api.value(dimension), visual: (key) => api.visual(key),
      }),
    } : {}),
  };
}

function selectedCoordinates(plan: RenderPlan, selected: readonly string[]) {
  const wanted = new Set(selected);
  const found: number[][] = [];
  for (const panel of plan.panels) for (const mark of panel.marks) {
    if (mark.kind !== "points") continue;
    const at = placement(panel, mark) ?? ((point: number[]) => point);
    mark.sourceRefs.forEach((id, index) => {
      if (wanted.has(id)) found.push(at([mark.x[index]!, mark.y[index]!]));
    });
  }
  return found;
}

function lineSeries(
  mark: { id: string; group: string; color: string; width: number },
  coords: [Coordinate, Coordinate][],
  opacity: number,
  z: number,
) {
  return {
    id: mark.id, name: mark.group, type: "lines", coordinateSystem: "cartesian2d", z,
    data: coords.map((pair) => ({ coords: pair })),
    lineStyle: { color: mark.color, width: mark.width, opacity },
  };
}

/** An empty item before each new run: the line stops there, and nothing is drawn for it. */
function brokenAt(points: number[][], breaks: number[] = []): (number[] | [null, null])[] {
  const starts = new Set(breaks);
  return points.flatMap((point, index) => (starts.has(index) ? [[null, null], point] : [point]));
}

function rectItem(start: number[], end: number[], fill: string, opacity: number) {
  return {
    type: "rect",
    shape: {
      x: Math.min(start[0]!, end[0]!), y: Math.min(start[1]!, end[1]!),
      width: Math.abs(end[0]! - start[0]!), height: Math.abs(end[1]! - start[1]!),
    },
    style: { fill, opacity },
  };
}

function boxItem(mark: Extract<RenderPlanMark, { kind: "box" }>, api: RenderApi) {
  const left = mark.position - mark.halfWidth;
  const right = mark.position + mark.halfWidth;
  const line = (a: number[], b: number[], stroke = mark.color) => {
    const [x1, y1] = api.coord(a) as [number, number];
    const [x2, y2] = api.coord(b) as [number, number];
    return { type: "line", shape: { x1, y1, x2, y2 }, style: { stroke, lineWidth: mark.width } };
  };
  const box = rectItem(api.coord([left, mark.q3]), api.coord([right, mark.q1]), "transparent", 1);
  return {
    type: "group",
    children: [
      { ...box, style: { ...box.style, stroke: mark.color, lineWidth: mark.width } },
      line([mark.position, mark.q3], [mark.position, mark.high]),
      line([mark.position, mark.q1], [mark.position, mark.low]),
      line([left, mark.high], [right, mark.high]),
      line([left, mark.low], [right, mark.low]),
      line([left, mark.median], [right, mark.median], mark.medianColor),
      ...mark.outliers.map((value) => {
        const [cx, cy] = api.coord([mark.position, value]) as [number, number];
        return { type: "circle", shape: { cx, cy, r: 3 }, style: { fill: "transparent", stroke: mark.color } };
      }),
    ],
  };
}

function errorbarItem(mark: Extract<RenderPlanMark, { kind: "errorbar" }>, index: number, api: RenderApi, lying: boolean) {
  const x = mark.x[index]!;
  const high = api.coord([x, mark.y[index]! + mark.error[index]!]) as [number, number];
  const low = api.coord([x, mark.y[index]! - mark.error[index]!]) as [number, number];
  // The caps cross the line, whichever way it runs.
  const cap = mark.capSize * ERRORBAR_CAP_PIXELS, [dx, dy] = lying ? [0, cap] : [cap, 0];
  const style = { stroke: mark.color, lineWidth: mark.width, opacity: mark.opacity };
  const line = (x1: number, y1: number, x2: number, y2: number) => ({ type: "line", shape: { x1, y1, x2, y2 }, style });
  return {
    type: "group",
    children: [
      line(...high, ...low),
      ...[high, low].map(([left, top]) => line(left - dx, top - dy, left + dx, top + dy)),
    ],
  };
}

function markSeries(mark: RenderPlanMark, lying: boolean) {
  switch (mark.kind) {
    case "mesh":
      // Colour comes from the panel's visual map, which maps the third value onto the palette.
      return {
        id: mark.id, name: mark.colorTitle || mark.group, type: "custom", coordinateSystem: "cartesian2d",
        clip: true, z: 1, data: meshCells(mark), encode: { x: 0, y: 1, tooltip: 2 },
        renderItem: (_params: unknown, api: RenderApi) => {
          const x = Number(api.value(0));
          const y = Number(api.value(1));
          return rectItem(api.coord([x - 0.5, y - 0.5]), api.coord([x + 0.5, y + 0.5]), api.visual("color"), 1);
        },
      };
    case "polyline":
      return {
        id: mark.id, name: mark.group, type: "line", z: 3, animation: false,
        showSymbol: mark.markerSize > 0, symbolSize: mark.markerSize * POINT_PIXELS_PER_SIZE,
        data: brokenAt(mark.x.map((x, index) => [x, mark.y[index]!]), mark.breaks),
        itemStyle: { color: mark.color },
        lineStyle: { color: mark.color, width: mark.width, type: chartLineType(mark.lineStyle) },
        silent: mark.markerSize === 0,
        ...(mark.markerSize === 0 ? { tooltip: { show: false } } : {}),
      };
    case "band": {
      const upper = mark.x.map((x, index) => [x, mark.upper[index]!]);
      const lower = mark.x.map((x, index) => [x, mark.lower[index]!]).reverse();
      const outline = [...upper, ...lower];
      return {
        id: mark.id, name: `${mark.group} band`, type: "custom", coordinateSystem: "cartesian2d", clip: true,
        z: 1, silent: true, tooltip: { show: false }, data: [[mark.x[0]!, mark.lower[0]!]],
        renderItem: (_params: unknown, api: RenderApi) => ({
          type: "polygon",
          shape: { points: outline.map((point) => api.coord(point)) },
          style: { fill: mark.color, opacity: mark.opacity },
        }),
      };
    }
    case "errorbar":
      return {
        id: mark.id, name: `${mark.group} error`, type: "custom", coordinateSystem: "cartesian2d", clip: true,
        z: 3, silent: true, tooltip: { show: false }, data: mark.x.map((x, index) => [x, mark.y[index]!]),
        renderItem: (params: { dataIndex: number }, api: RenderApi) => errorbarItem(mark, params.dataIndex, api, lying),
      };
    case "rects":
      return {
        id: mark.id, name: mark.group, type: "custom", coordinateSystem: "cartesian2d", clip: true, z: 2,
        data: mark.x0.map((x, index) => [x, mark.y1[index]!]),
        itemStyle: { color: mark.color, opacity: mark.opacity },
        renderItem: (params: { dataIndex: number }, api: RenderApi) => rectItem(
          api.coord([mark.x0[params.dataIndex]!, mark.y1[params.dataIndex]!]),
          api.coord([mark.x1[params.dataIndex]!, mark.y0[params.dataIndex]!]),
          mark.color, mark.opacity,
        ),
      };
    case "box":
      return {
        id: mark.id, name: mark.group, type: "custom", coordinateSystem: "cartesian2d", clip: true, z: 2,
        data: [[mark.position, mark.median]],
        itemStyle: { color: mark.color },
        renderItem: (_params: unknown, api: RenderApi) => boxItem(mark, api),
      };
    case "points":
      return {
        id: mark.id, name: mark.group, type: "scatter", z: 4, ...SYMBOLS[mark.marker],
        symbolSize: mark.marker === "|" ? [1.5, mark.size * POINT_PIXELS_PER_SIZE] : mark.size * POINT_PIXELS_PER_SIZE,
        data: mark.x.map((x, index) => [x, mark.y[index]!]),
        itemStyle: { color: mark.color, opacity: mark.opacity },
        emphasis: { scale: 1.6 },
      };
    case "segments":
      return lineSeries(
        mark,
        mark.x0.map((x, index) => [[x, mark.y0[index]!], [mark.x1[index]!, mark.y1[index]!]]),
        mark.opacity,
        2,
      );
    case "summary":
      return lineSeries(mark, [[[mark.x0, mark.y], [mark.x1, mark.y]]], 1, 5);
    case "violin": {
      const left = mark.grid.map((y, index) => [mark.position - mark.halfWidths[index]!, y]);
      const right = mark.grid.map((y, index) => [mark.position + mark.halfWidths[index]!, y]);
      const outline = [...left, ...right.reverse()];
      return {
        id: mark.id, name: mark.group, type: "custom", coordinateSystem: "cartesian2d", clip: true,
        z: 1, data: [[mark.position, mark.grid[0]!]],
        renderItem: (_params: unknown, api: RenderApi) => ({
          type: "polygon",
          shape: { points: outline.map((point) => api.coord(point)) },
          style: { fill: mark.color, opacity: mark.opacity, stroke: mark.color, lineWidth: 1 },
        }),
      };
    }
  }
}

type Frame = { x: number; y: number; width: number; height: number };

/** The first point each note places, so a note is one item of its series. */
function noteAnchor(note: RenderPlanNote, panel: RenderPlanPanel): number[] {
  switch (note.kind) {
    case "text": return [note.x, note.y];
    case "hline": return [panel.axes.x.domain[0], note.value];
    case "vline": return [note.value, panel.axes.y.domain[0]];
    case "rect": return [note.x[0], note.y[0]];
    case "bracket": return [note.x[0], note.y];
  }
}

/** The size of its letters is in pixels. */
type NoteStyle = { color: string; fontFamily?: string; size?: number };
const NOTE_SIZE = NOTE.fontSize * PIXELS_PER_POINT;

function noteLabel(text: string, at: number[], dx: number, dy: number, align: string, verticalAlign: string, { color, fontFamily, size = NOTE_SIZE }: NoteStyle, width?: number) {
  const labels = canvasLabels([text], size, fontFamily);
  return text ? [{
    type: "text",
    style: { text: labels.format(text), ...labels.style, x: at[0]! + dx, y: at[1]! + dy, fill: color, fontSize: size, fontFamily, align, verticalAlign, ...(width ? { width, overflow: "break", lineHeight: size * 1.3 } : {}) },
  }] : [];
}

type Bracket = Extract<RenderPlanNote, { kind: "bracket" }>;
/** The label of a bracket: above it, or right of a lying one and read from the top down along it, all in smaller letters where one is near the line or a foot of the next. */
function bracketLabel(note: Bracket, notes: RenderPlanNote[], api: RenderApi, lying: boolean, look: NoteStyle) {
  const [x, y] = api.coord(note.labelAt) as [number, number];
  if (!lying) return noteLabel(note.label, [x, y], 0, -NOTE_GAP, "center", "bottom", look);
  const lines = notes.filter((other): other is Bracket => other.kind === "bracket");
  const room = Math.min(...lines.flatMap((one) => {
    const [line, middle] = api.coord(one.labelAt) as [number, number], half = labelEm(one.label) * NOTE_SIZE / 2;
    // The plan stacks brackets whose labels would meet further apart than their feet are long.
    return lines.filter((other) => other.foot > one.y).flatMap((other) => {
      const [first, last] = other.x.map((end) => api.coord([end, other.y])[1]!) as [number, number];
      if (first > middle + half || last < middle - half) return [];
      const inside = first >= middle - half || last <= middle + half;
      return [api.coord([other.x[0], inside ? other.foot : other.y])[0]! - line];
    });
  }));
  const gap = Math.min(NOTE_GAP, 0.15 * room), size = Math.max(0.6 * NOTE_SIZE, Math.min(NOTE_SIZE, room - gap - 1.5));
  return noteLabel(note.label, [0, 0], 0, 0, "center", "bottom", { ...look, size }).map((label) => ({ ...label, x: x + gap, y, rotation: -Math.PI / 2 }));
}

/** A reference line through the whole plot, from side to side or from top to bottom. */
function ruleItem(text: string, flat: boolean, [x, y]: number[], frame: Frame, look: NoteStyle) {
  const style = { stroke: look.color, lineWidth: NOTE.lineWidth, fill: "none", lineDash: chartLineType(NOTE.ruleStyle as Parameters<typeof chartLineType>[0]) };
  const right = frame.x + frame.width;
  return { type: "group", children: flat ? [
    { type: "line", shape: { x1: frame.x, y1: y, x2: right, y2: y }, style },
    ...noteLabel(text, [right, y!], -NOTE_GAP, -NOTE_GAP, "right", "bottom", look),
  ] : [
    { type: "line", shape: { x1: x, y1: frame.y, x2: x, y2: frame.y + frame.height }, style },
    ...noteLabel(text, [x!, frame.y], NOTE_GAP, NOTE_GAP, "left", "top", look),
  ] };
}

/** A note's lines and label, each placed where the plan says. */
function noteItem(note: RenderPlanNote, anchor: number[], api: RenderApi, frame: Frame, look: NoteStyle, panel: RenderPlanPanel) {
  const lying = lies(panel);
  const stroke = { stroke: look.color, lineWidth: NOTE.lineWidth, fill: "none" };
  const at = api.coord(anchor);
  switch (note.kind) {
    case "text":
      if (note.tone === "light") look = { ...look, color: "#ffffff" };
      return { type: "group", children: note.align === "left"
        ? noteLabel(note.text, at, 0, 0, "left", "middle", look)
        : noteLabel(note.text, at, 0, 0, "center", "middle", look, frame.width - 2 * NOTE_GAP) };
    case "hline": return ruleItem(note.label, !lying, at, frame, look);
    case "vline": return ruleItem(note.label, lying, at, frame, look);
    case "rect":
      return { type: "group", children: lying
        ? noteLabel(note.label, api.coord(note.labelAt), -NOTE_GAP, -NOTE_GAP, "right", "bottom", look)
        : noteLabel(note.label, api.coord(note.labelAt), NOTE_GAP, NOTE_GAP, "left", "top", look) };
    case "bracket":
      return { type: "group", children: [
        {
          type: "polyline", style: stroke,
          shape: { points: [[note.x[0], note.foot], [note.x[0], note.y], [note.x[1], note.y], [note.x[1], note.foot]].map((point) => api.coord(point)) },
        },
        ...bracketLabel(note, panel.notes ?? [], api, lying, look),
      ] };
  }
}

/** The counts over a bar, on further lines where its group is narrower than they are, as exports draw them. */
function countItem(text: string, group: number, top: number, api: RenderApi, frame: Frame, look: NoteStyle) {
  const at = api.coord([group, top]);
  // These rise above the plot, so the series is not clipped; zooming still hides what is out of view.
  const visible = at[0]! >= frame.x && at[0]! <= frame.x + frame.width && at[1]! >= frame.y && at[1]! <= frame.y + frame.height;
  const width = Math.abs(api.coord([group + 1, top])[0]! - at[0]!) * 0.88;
  // Broken here, after a slash: the canvas would also break inside a number wider than its group.
  const room = width / (NOTE.fontSize * PIXELS_PER_POINT * WIDEST_DIGIT);
  const lines = text.split(" / ").reduce<string[]>((rows, count) => {
    const line = `${rows.at(-1)} / ${count}`;
    return rows.length && line.length <= room ? [...rows.slice(0, -1), line] : [...rows.slice(0, -1), ...(rows.length ? [`${rows.at(-1)} /`] : []), count];
  }, []);
  return { type: "group", children: visible ? noteLabel(lines.join("\n"), at, 0, -NOTE_GAP, "center", "bottom", look) : [] };
}

/** A panel's annotations: shaded ranges under the marks, everything else over them. */
function noteSeries(panel: RenderPlanPanel, look: NoteStyle, countChart: boolean, zoomed: boolean) {
  const notes = panel.notes ?? [];
  // A count chart's own notes come first, one for each group.
  const counts = countChart ? panel.axes.x.ticks.length : 0;
  const tops = panel.marks.at(-1);
  const rects = notes.filter((note): note is Extract<RenderPlanNote, { kind: "rect" }> => note.kind === "rect");
  const base = { type: "custom", coordinateSystem: "cartesian2d", clip: true, silent: true, tooltip: { show: false } };
  return [
    ...(rects.length ? [{
      ...base, id: `notes-under-${panel.id}`, z: 0, data: rects.map((note) => [note.x[0], note.y[0]]),
      renderItem: (params: { dataIndex: number }, api: RenderApi) => {
        const note = rects[params.dataIndex]!;
        return rectItem(api.coord([note.x[0], note.y[0]]), api.coord([note.x[1], note.y[1]]), look.color, NOTE.rectOpacity);
      },
    }] : []),
    ...(notes.length ? [{
      // In the full view every note is inside the axes, and only the label of the highest bracket stands out above them.
      ...base, clip: !counts && zoomed, id: `notes-${panel.id}`, z: 7 + layerLift(panel), data: notes.map((note) => noteAnchor(note, panel)),
      renderItem: (params: { dataIndex: number; coordSys: Frame }, api: RenderApi) => {
        const note = notes[params.dataIndex]!;
        if (params.dataIndex < counts && note.kind === "text" && tops && "y1" in tops) {
          return countItem(note.text, note.x, (tops.y1 as number[])[params.dataIndex]!, api, params.coordSys, look);
        }
        return noteItem(note, noteAnchor(note, panel), api, params.coordSys, look, panel);
      },
    }] : []),
  ];
}

/** The letters of names at the ends of many lines. */
const SMALLEST_NAME = 9;
/** The middles of labels, from low to high, moved as little as keeps one from the next and all between two heights; the export has the same rule. */
export function spread(middles: number[], heights: number[], low: number, high: number): number[] {
  const under = heights.reduce<number[]>((sums, height, index) => [...sums, index ? sums[index - 1]! + (heights[index - 1]! + height) / 2 : 0], []);
  const pools: { place: number; count: number }[] = [];
  middles.forEach((middle, index) => {
    let pool = { place: middle - under[index]!, count: 1 };
    while (pools.length && pools.at(-1)!.place > pool.place) {
      const other = pools.pop()!, count = pool.count + other.count;
      pool = { place: (pool.place * pool.count + other.place * other.count) / count, count };
    }
    pools.push(pool);
  });
  let first = low + (heights[0] ?? 0) / 2, last = high - (under.at(-1) ?? 0) - (heights.at(-1) ?? 0) / 2;
  if (first > last) first = last = (first + last) / 2;
  return pools.flatMap(({ place, count }) => Array<number>(count).fill(Math.min(Math.max(place, first), last))).map((place, index) => place + under[index]!);
}

/** A name on at most so many lines, without its middle where it is longer: names of samples differ at either end. */
export function cutName(name: string, written: (name: string) => string, lines: number): string {
  const on = (text: string) => text.split("\n").length, letters = [...name];
  if (on(written(name)) <= lines) return written(name);
  for (let kept = letters.length - 1; kept > 1; kept -= 1) {
    const end = Math.floor(kept / 2), short = written(`${letters.slice(0, kept - end).join("").trimEnd()}…${letters.slice(-end).join("").trimStart()}`);
    if (on(short) <= lines) return short;
  }
  return written(name);
}

type LegendEntry = RenderPlanPanel["legend"][number];
const atItsEnd = (entry: LegendEntry): entry is LegendEntry & { y: number } => entry.y !== undefined;

/** The names of lines right of the plot, each at the height where its line ends. Names higher together than the plot get smaller letters and then fewer lines, as in the export. */
function endNames(panel: RenderPlanPanel, written: (name: string, size?: number) => string, fontFamily?: string) {
  const entries = panel.legend.filter(atItsEnd).sort((a, b) => b.y - a.y);
  const { lineEm } = geometryContract.layout.names;
  const fitted = (room: number) => {
    let size = AXIS_FONT, lines = Infinity, labels: string[] = [], heights: number[] = [];
    const write = () => {
      labels = entries.map((entry) => cutName(entry.label, (name) => written(name, size), lines));
      heights = labels.map((label) => label.split("\n").length * size * lineEm);
      return labels.join("\n").split("\n").length * size * lineEm <= room;
    };
    if (!write()) {
      size = SMALLEST_NAME;
      if (!write()) for (lines = Math.max(...labels.map((label) => label.split("\n").length)) - 1; lines > 0 && !write(); lines -= 1);
    }
    return { size, labels, heights, rich: canvasLabels(labels, size, fontFamily) };
  };
  let last = { room: -1, ...fitted(Infinity) };
  return entries.length ? [{
    id: `end-names-${panel.id}`, type: "custom", coordinateSystem: "cartesian2d", clip: false, silent: true, tooltip: { show: false }, z: 7 + layerLift(panel),
    data: entries.map((entry) => [panel.axes.x.domain[1], entry.y]),
    renderItem: ({ dataIndex, coordSys }: { dataIndex: number; coordSys: Frame }, api: RenderApi) => {
      if (last.room !== coordSys.height) last = { room: coordSys.height, ...fitted(coordSys.height) };
      const { size, labels, heights, rich } = last;
      return {
        type: "text",
        style: {
          text: rich.format(labels[dataIndex]!), ...rich.style, x: coordSys.x + coordSys.width + NOTE_GAP,
          y: spread(entries.map((entry) => api.coord([panel.axes.x.domain[1], entry.y])[1]!), heights, coordSys.y, coordSys.y + coordSys.height)[dataIndex]!,
          fill: entries[dataIndex]!.color, fontSize: size, fontWeight: "bold", fontFamily, lineHeight: size * lineEm, align: "left", verticalAlign: "middle",
        },
      };
    },
  }] : [];
}

function axisOption(
  axis: PlanAxis, zoomed: boolean, nameGap: number, gridIndex: number, colors: PlanColors, rotate?: number, lineHeight?: number, size = AXIS_FONT,
) {
  const at = (value: number) => axisPosition(axis.scale, value);
  const ticks = canvasLabels(axis.ticks.map(tick => tick.label), size);
  const title = canvasLabels([axis.title], 12);
  const names = new Map(axis.ticks.map((tick) => [at(tick.value), ticks.format(tick.label)]));
  // Plan ticks hold for the full view. A zoomed linear axis has to label what is on screen, but for one without
  // ticks: its heights are no values.
  const customValues = zoomed && axis.scale === "linear" && axis.ticks.length
    ? undefined : axis.ticks.map((tick) => at(tick.value));
  const [start, end] = axis.domain.map(at) as [number, number];
  return {
    type: "value", gridIndex, min: Math.min(start, end), max: Math.max(start, end), inverse: start > end,
    name: title.format(axis.title),
    nameLocation: "middle", nameGap, nameTextStyle: { color: colors.text, ...title.style },
    axisLine: { onZero: false, show: true, lineStyle: { color: colors.text } },
    axisTick: { show: true, customValues },
    axisLabel: {
      color: colors.text, ...ticks.style, ...(lineHeight && { lineHeight }), customValues, showMinLabel: true, showMaxLabel: true,
      ...(size !== AXIS_FONT && { fontSize: size }),
      rotate: rotate ?? (axis.scale === "category" && axis.ticks.length > LONG_AXIS_TICKS ? 30 : 0),
      formatter: (value: number) => names.get(value) ?? (axis.dates ? dateText(value) : shown(axisValue(axis.scale, value))),
    },
    splitLine: { show: axis.grid, lineStyle: { color: colors.grid } },
  };
}

const AXIS_FONT = 12;
const CONDITION_LINE = 16;
/**
 * The axis with each category's conditions under its tick, and then the counts of its label.
 * The counts take a line each: the canvas leaves out a whole label that touches the one before.
 */
function conditionAxis({ axes: { x }, conditions }: RenderPlanPanel): PlanAxis {
  return conditions ? { ...x, ticks: x.ticks.map(({ value, label }, index) => ({
    value, label: [...conditions.map((row) => row.cells[index]), ...label.split("\n").slice(1).flatMap((counts) => counts.split(/(?<=,) /))].join("\n"),
  })) } : x;
}

/** The conditions' names, left of the axis and level with their cells. */
function conditionNames(panel: RenderPlanPanel, { color, fontFamily }: NoteStyle) {
  const rows = panel.conditions ?? [];
  const labels = canvasLabels(rows.map((row) => row.label), 12, fontFamily);
  return rows.length ? [{
    id: `conditions-${panel.id}`, type: "custom", coordinateSystem: "cartesian2d", clip: false, silent: true, tooltip: { show: false },
    data: rows.map(() => [panel.axes.x.domain[0], panel.axes.y.domain[0]]),
    renderItem: ({ dataIndex, coordSys }: { dataIndex: number; coordSys: Frame }) => ({
      type: "text",
      style: {
        text: labels.format(rows[dataIndex]!.label), ...labels.style, x: coordSys.x - 8, y: coordSys.y + coordSys.height + 8 + dataIndex * CONDITION_LINE,
        fill: color, fontSize: 12, fontFamily, lineHeight: CONDITION_LINE, align: "right", verticalAlign: "top",
      },
    }),
  }] : [];
}

/** The two strokes of the break between a dose of 0 and the log axis, as the export draws them. */
function axisBreak({ id, axes: { x, y } }: RenderPlanPanel, color: string) {
  const { zero } = x;
  return zero ? [{
    id: `break-${id}`, type: "custom", coordinateSystem: "cartesian2d", clip: false, silent: true, tooltip: { show: false }, z: 10,
    data: [[zero.breakAt, y.domain[0]]],
    renderItem: ({ coordSys }: { coordSys: Frame }, api: RenderApi) => {
      const [at] = api.coord([zero.breakAt, y.domain[0]]) as [number, number];
      const foot = coordSys.y + coordSys.height;
      // Zoomed past it, the break is not on screen.
      return at < coordSys.x || at > coordSys.x + coordSys.width ? null : { type: "group", children: [-3, 0].map((left) => (
        { type: "line", shape: { x1: at + left, y1: foot + 5, x2: at + left + 3, y2: foot - 5 }, style: { stroke: color, lineWidth: 1 } })) };
    },
  }] : [];
}

const cellMesh = (panel: RenderPlanPanel) =>
  panel.marks.find((mark): mark is MeshMark => mark.kind === "mesh" && mark.shape === "cells");

const X_TITLE_GAP = 48;
const conditionLines = (panel: RenderPlanPanel) =>
  panel.conditions ? conditionAxis(panel).ticks[0]!.label.split("\n").length : 0;
/** From the x axis to its title: below the names of the ticks, or below all their conditions. */
const xTitleGap = (panel: RenderPlanPanel) => Math.max(X_TITLE_GAP, conditionLines(panel) * CONDITION_LINE + 16);
const yAxisRoom = (panel: RenderPlanPanel) => Math.max(0, ...panel.axes.y.ticks.map((tick) => tick.label.length)) * LABEL_PIXELS + 36;

function panelGrid(panel: RenderPlanPanel, index: number, count: number) {
  // Chinese characters are as wide as the 12 px text is high.
  const names = (panel.conditions ?? []).map((row) => labelText(row.label))
    .map((name) => 16 + name.length * 7 + (name.match(/[\u2e80-\uffff]/g) ?? []).length * 5);
  const { title } = panel.axes.x;
  const below = Math.max(72, conditionLines(panel) * CONDITION_LINE + 24);
  // Room for the colour scale beside a heatmap.
  if (count === 1) return {
    left: Math.max(yAxisRoom(panel), ...names), right: cellMesh(panel) ? 96 : 24, top: 74,
    bottom: title ? Math.max(below, xTitleGap(panel) + title.split("\n").length * CONDITION_LINE + 8) : below,
  };
  const rows = Math.ceil(count / 2);
  return {
    left: `${5 + (index % 2) * 49}%`, top: `${16 + Math.floor(index / 2) * (76 / rows)}%`,
    width: "42%", height: `${62 / rows}%`, containLabel: true,
  };
}

const TITLE_LINE = 20;
type Grid = { left: number; right: number; top: number; bottom: number };
type ClearLayout = {
  title: string; lower: number; grid: Grid; x: PlanAxis; rotate: number;
  /** The size of the names, and what follows from it; absent where the names keep theirs. */
  size?: number; lineHeight?: number; nameGap?: number;
  /** The value axis of a lying plot. */
  y?: PlanAxis;
  /** The names of the rows left of a heat map. */
  rows?: { axis: PlanAxis; size: number };
};
// From the edge to the names left of a lying plot, from them to the plot, and from the plot to the title of its values.
const SIDE_EDGE = 8, SIDE_GAP = 10, VALUE_TITLE_GAP = 30;

/**
 * A lying plot: the names at its left take what they need of their share, and the values below as many labels as fit.
 * The name of the values is broken into lines within the plot: wider, the canvas would make the plot narrower for it.
 */
function lyingLayout({ axes: { x, y } }: RenderPlanPanel, { right, top }: Grid, width: number, height: number) {
  const beside = (title: string) => {
    const bottom = title ? VALUE_TITLE_GAP + title.split("\n").length * CONDITION_LINE + 8 : 36;
    const pitch = (height - top - bottom) / Math.abs(x.domain[1] - x.domain[0]);
    const names = besideNames(x.ticks.map((tick) => tick.label), besideRoom(width), pitch, AXIS_FONT);
    const nameGap = Math.max(...names.labels.map(labelEm)) * names.size + SIDE_GAP + 8;
    return { bottom, names, nameGap, left: Math.ceil(nameGap + (x.title ? CONDITION_LINE : 0) + SIDE_EDGE - 8) };
  };
  const title = titleLines(y.title, (width - beside(y.title).left - right) / AXIS_FONT).join("\n");
  const { bottom, names, nameGap, left } = beside(title);
  const [start, end] = y.domain.map((value) => axisPosition(y.scale, value)) as [number, number];
  const places = y.ticks.map(({ value }) => (axisPosition(y.scale, value) - start) / (end - start) * (width - left - right));
  const written = apart(y.ticks.map((tick) => tick.label), places, AXIS_FONT);
  return {
    size: names.size, lineHeight: names.size * geometryContract.layout.names.lineEm, nameGap,
    x: { ...x, ticks: x.ticks.map(({ value }, index) => ({ value, label: names.labels[index]! })) },
    // The ticks stay; a label without room is left empty.
    y: { ...y, title, ticks: y.ticks.map((tick, index) => written.includes(index) ? tick : { ...tick, label: "" }) },
    grid: { left, right, top, bottom },
  };
}

/** The names left of the rows of an upright plot, in a size that keeps one from the next. */
function rowNames({ axes: { y } }: RenderPlanPanel, tall: number, width: number) {
  const { labels, size } = besideNames(y.ticks.map((tick) => tick.label), besideRoom(width), tall / Math.abs(y.domain[1] - y.domain[0]), AXIS_FONT);
  return { size, axis: { ...y, ticks: y.ticks.map(({ value }, index) => ({ value, label: labels[index]! })) },
    left: Math.ceil(Math.max(...labels.map(labelEm)) * size + SIDE_GAP + SIDE_EDGE) };
}

/**
 * A new drawing in a window of a given width (`geometry.layout` of its plan). The title takes the lines it needs,
 * and the group names are written by the rule the export follows, with the room they have here.
 */
function clearLayout(panel: RenderPlanPanel, grid: Grid, width: number, height: number): ClearLayout {
  const { x } = panel.axes;
  const title = panel.title.split("\n").flatMap((line) => flatLines(line, (width - 24) / 15) ?? [line]);
  const lower = (title.length - 1) * TITLE_LINE;
  if (lies(panel)) return { title: title.join("\n"), lower, rotate: 0, ...lyingLayout(panel, { ...grid, top: grid.top + lower }, width, height) };
  if (x.scale !== "category" || panel.conditions) return { title: title.join("\n"), lower, x: conditionAxis(panel), rotate: 0, grid: { ...grid, top: grid.top + lower } };
  const besides = panel.axes.y.scale === "category" ? rowNames(panel, height - grid.top - lower - grid.bottom, width) : null;
  if (besides) grid = { ...grid, left: besides.left };
  const pitch = (width - grid.left - grid.right) / Math.abs(x.domain[1] - x.domain[0]);
  const names = categoryNames(x.ticks.map((tick) => tick.label), pitch, AXIS_FONT);
  const line = names.size * geometryContract.layout.names.lineEm;
  const slant = names.angle * Math.PI / 180;
  const depth = names.angle
    ? Math.max(...names.labels.map(labelEm)) * names.size * Math.sin(slant) + line * Math.cos(slant)
    : Math.max(...names.labels.map((label) => label.split("\n").length)) * line;
  const nameGap = Math.max(X_TITLE_GAP, depth + 20);
  return {
    title: title.join("\n"), lower, ...(besides && { rows: besides }), rotate: names.angle, size: names.size, lineHeight: line, nameGap,
    x: { ...x, ticks: x.ticks.map(({ value }, index) => ({ value, label: names.labels[index]! })) },
    grid: { ...grid, top: grid.top + lower, bottom: Math.max(grid.bottom, x.title ? nameGap + x.title.split("\n").length * CONDITION_LINE + 8 : depth + 20) },
  };
}

const strided = (length: number, stride: number) =>
  Array.from({ length }, (_, index) => index).filter((index) => index % stride === 0 || index === length - 1);

export type SurfaceView = { alpha: number; beta: number; distance: number };

/**
 * A 3D surface plan. Camera, axis and legend toggles and the low-cost point limit are browser
 * state: the limit keeps every n-th grid line, and the plan's colour domain still spans every value.
 */
export function buildSurfacePlanOption({
  colors = DEFAULT_COLORS, plan, pointLimit, showAxes = true, showLegend = true, view,
}: {
  colors?: PlanColors & { axis?: string }; plan: RenderPlan; pointLimit?: number; showAxes?: boolean;
  showLegend?: boolean; view: SurfaceView;
}) {
  const panel = plan.panels[0]!;
  const mark = panel.marks.find((item): item is MeshMark => item.kind === "mesh")!;
  const limit = Math.max(4, pointLimit ?? mark.x.length * mark.y.length);
  let stride = 1;
  while (strided(mark.x.length, stride).length * strided(mark.y.length, stride).length > limit) stride += 1;
  const columns = strided(mark.x.length, stride);
  const rows = strided(mark.y.length, stride);
  const axisColor = colors.axis ?? colors.text;
  const axis3D = (axis: PlanAxis) => {
    // 3D axes take no tick list. They tick at round values as the plan does, and also at the
    // domain ends, which are not ticks and stay unlabelled.
    const ticks = canvasLabels(axis.ticks.map(tick => tick.label), 12);
    const title = canvasLabels([axis.title], 12);
    const span = Math.abs(axis.domain[1] - axis.domain[0]);
    const near = (a: number, b: number) => Math.abs(a - b) <= span * 1e-9;
    const label = (value: number) => ticks.format(axis.ticks.find((tick) => near(tick.value, value))?.label
      ?? (axis.domain.some((end) => near(end, value)) ? "" : shown(value)));
    return {
      type: "value", min: axis.domain[0], max: axis.domain[1], name: showAxes ? title.format(axis.title) : "",
      axisLine: { show: showAxes }, nameTextStyle: { color: colors.text, ...title.style },
      axisLabel: { show: showAxes, color: axisColor, formatter: label, ...ticks.style },
      splitLine: { show: axis.grid, lineStyle: { color: colors.grid } },
    };
  };
  const [low, high] = mark.colorDomain;
  return {
    grid3D: {
      top: 45, height: "70%", boxDepth: 80, boxHeight: 80, boxWidth: 120,
      axisLabel: { show: showAxes, color: axisColor }, axisPointer: { show: showAxes },
      axisLine: { show: showAxes, lineStyle: { color: axisColor } },
      splitLine: { show: panel.axes.x.grid, lineStyle: { color: colors.grid } },
      viewControl: {
        alpha: view.alpha, autoRotate: false, beta: view.beta, distance: view.distance, panSensitivity: 1,
        projection: "perspective", rotateSensitivity: 1, zoomSensitivity: 1,
      },
    },
    visualMap: {
      show: showLegend, dimension: 2, calculable: false, orient: "horizontal", left: "center", bottom: 0,
      inRange: { color: mark.palette }, min: low, max: high, text: [shown(high), shown(low)],
      textStyle: { color: colors.text },
    },
    xAxis3D: axis3D(panel.axes.x),
    yAxis3D: axis3D(panel.axes.y),
    zAxis3D: axis3D(panel.axes.z!),
    series: [{
      type: "surface", shading: "color", dataShape: [rows.length, columns.length],
      data: rows.flatMap((j) => columns.map((i) => [mark.x[i]!, mark.y[j]!, mark.values[j]![i] ?? null])),
    }],
  };
}

/** The symbol before a name of the legend with its gap, and the space around the legend. */
const LEGEND = { symbol: 30, padding: 5, share: 0.3 };
/** A legend right of the plot takes at most its share of the width, as in the export, and breaks longer names into lines. */
function sideLegend(panel: RenderPlanPanel, width: number) {
  const lines = (name: string, size = AXIS_FONT) => titleLines(name, (LEGEND.share * width - LEGEND.symbol) / size).join("\n");
  const names = [...panel.legend.map(({ label }) => label), ...(panel.legendCaption ? [panel.legendCaption] : [])];
  return { lines, width: Math.ceil(Math.max(...names.map((name) => labelEm(lines(name)))) * AXIS_FONT + LEGEND.symbol + 2 * LEGEND.padding + SIDE_GAP + SIDE_EDGE) };
}

export function buildPlanOption({ colors = DEFAULT_COLORS, fontFamily, plan, selected = [], text, width = 800, height = PLAN_HEIGHT, zoomed = false }: {
  colors?: PlanColors; fontFamily?: string; plan: RenderPlan; selected?: readonly string[]; text: PlanText;
  /** Of the window the chart is drawn in, in pixels. */
  width?: number; height?: number; zoomed?: boolean;
}) {
  const { panels } = plan;
  const countChart = plan.source.kind === "contingency";
  const survivalChart = plan.source.kind === "survival";
  const panel = panels[0]!;
  const side = panel.legendAt === "right" && panels.length === 1 ? sideLegend(panel, width) : null;
  // Zoomed in, the ends of the lines are out of sight: then the names stand as a legend in the same room.
  const ends = side && !zoomed && panel.legend.some(atItsEnd);
  const room = side ? { ...panelGrid(panel, 0, 1), right: side.width } : panelGrid(panel, 0, 1);
  const clear = plan.geometry.layout && panels.length === 1 ? clearLayout(panel, room as Grid, width, height) : null;
  const grid = clear ? [clear.grid] : panels.map((item, index) => panelGrid(item, index, panels.length));
  const axisIndexes = (count: number) => Array.from({ length: count }, (_, index) => index);
  const seriesIn = panels.flatMap((item, index) => item.marks.map((mark) => ({ mark, index })));
  const captions = [...new Set(panels.flatMap((item) => item.legendCaption ? [item.legendCaption] : []))];
  const title = canvasLabels([panel.title], 15);
  const legends = canvasLabels([...captions, ...panels.flatMap(item => item.legend.map(entry => entry.label))], 12);
  // Each panel's y axes, in the order yAxis lists them below.
  const yAxisStart = panels.map((_, index) => panels.slice(0, index).reduce((sum, item) => sum + (item.axes.y2 ? 2 : 1), 0));
  const yAxisIndex = (mark: RenderPlanMark, index: number) =>
    yAxisStart[index]! + ("axis" in mark && mark.axis === "y2" ? 1 : 0);
  const xAxis = panels.map((item, index) => ({
    ...(clear?.size
      ? axisOption(clear.x, zoomed, clear.nameGap!, index, colors, clear.rotate, clear.lineHeight, clear.size)
      : axisOption(conditionAxis(item), zoomed, xTitleGap(item), index, colors, cellMesh(item) ? CELL_LABEL_ROTATION : item.conditions ? 0 : undefined,
        item.conditions ? CONDITION_LINE : undefined)),
    // Group names already label the bars. Keep the space below them for the legend, as in exports.
    ...(countChart ? { name: "" } : {}),
  }));
  // Zoomed in, a linear axis labels its window itself.
  const values = clear?.y && (zoomed && clear.y.scale === "linear" ? { ...panel.axes.y, title: clear.y.title } : clear.y);
  const lying = values ? axisOption(values, zoomed, VALUE_TITLE_GAP, 0, colors) : null;
  const yAxis = panels.flatMap((item, index) => {
    const primary = clear?.rows ? axisOption(clear.rows.axis, zoomed, 0, index, colors, 0, clear.rows.size * geometryContract.layout.names.lineEm, clear.rows.size) : axisOption(item.axes.y, zoomed, panels.length === 1 ? yAxisRoom(item) - 20 : 44, index, colors);
    return item.axes.y2
      ? [primary, { ...axisOption(item.axes.y2, zoomed, 44, index, colors), position: "right" }]
      : [primary];
  });
  return {
    animation: false,
    backgroundColor: "#ffffff",
    textStyle: { color: colors.text, fontFamily },
    title: { text: title.format(clear?.title ?? panel.title), left: "center", textStyle: { color: colors.text, fontSize: 15, ...title.style } },
    legend: {
      // Above the plot, as in the export, so that it lies over no mark.
      show: !ends && (captions.length > 0 || panels.some((item) => item.legend.length > 0)),
      ...(countChart ? { bottom: 6, left: "center", selectedMode: false as const } : { type: "scroll", top: 38 + (clear?.lower ?? 0), right: 16 }),
      ...(survivalChart ? { type: "scroll", top: 38 + (clear?.lower ?? 0), left: 12, right: 12, selectedMode: false as const } : {}),
      ...(side && clear ? { type: "scroll", orient: "vertical", align: "left", left: width - side.width + SIDE_GAP, right: "auto", top: clear.grid.top - LEGEND.padding, bottom: clear.grid.bottom } : {}),
      formatter: (name: string) => legends.format(side ? side.lines(name) : name), textStyle: { color: colors.text, ...legends.style },
      data: [...panels.flatMap((item) => item.legend).map((entry) => ({ name: entry.label, icon: LEGEND_ICONS[entry.symbol], ...(entry.symbol === "marker" && { itemStyle: { opacity: 1 } }) })),
        ...captions.map((name) => ({ name, icon: "none" }))],
    },
    grid,
    tooltip: {
      ...(countChart ? { show: false } : {}),
      trigger: "item", confine: true,
      formatter: (params: { seriesIndex: number; dataIndex: number }) =>
        planTooltip(plan, params.seriesIndex, params.dataIndex, text),
    },
    // A lying plot has the values of the plan's y below and the groups of its x at the side.
    xAxis: lying ? [lying] : xAxis,
    yAxis: lying ? xAxis : yAxis,
    dataZoom: PLAN_ZOOM_IDS.map((id, axis) => ({
      id, type: "inside", filterMode: "none",
      [axis ? "yAxisIndex" : "xAxisIndex"]: axisIndexes(axis ? yAxisStart.at(-1)! + (panels.at(-1)!.axes.y2 ? 2 : 1) : panels.length),
      // A plain wheel keeps scrolling the page.
      zoomOnMouseWheel: "ctrl", moveOnMouseWheel: false,
    })),
    visualMap: seriesIn.flatMap(({ mark }, seriesIndex) => mark.kind === "mesh" ? [{
      type: "continuous", seriesIndex, dimension: 2, calculable: false, orient: "vertical", right: 8, top: "middle",
      min: mark.colorDomain[0], max: mark.colorDomain[1], inRange: { color: mark.palette },
      // The name of the colours stands above them, as wide as the room beside the plot.
      text: [[...(clear ? titleLines(mark.colorTitle, 84 / AXIS_FONT) : []), shownEnds(mark.colorDomain)[1]].join("\n"), shownEnds(mark.colorDomain)[0]], textStyle: { color: colors.text },
    }] : []),
    series: [
      ...seriesIn.map(({ mark, index }) => {
        const series = placed(markSeries(mark, lies(panels[index]!)) as PlacedSeries, placement(panels[index]!, mark)) as PlacedSeries & { z?: number };
        // A mark of layer n sits n layer steps above every mark of lower layers, as in the export.
        return { ...series, ...(mark.layer ? { z: (series.z ?? 0) + mark.layer * LAYER_STEP } : {}), xAxisIndex: index, yAxisIndex: yAxisIndex(mark, index) };
      }),
      // After every mark, so a mark's series index is still its place in the plan.
      ...captions.map((name) => ({ name, type: "line", data: [], silent: true })),
      ...panels.flatMap((item, index) => [
        ...noteSeries(item, { color: colors.text, fontFamily }, countChart, zoomed), ...conditionNames(item, { color: colors.text, fontFamily }), ...axisBreak(item, colors.text),
        ...(ends ? endNames(item, side.lines, fontFamily) : []),
      ].map((series) => ({
        ...placed(series as PlacedSeries, placement(item)), xAxisIndex: index, yAxisIndex: yAxisStart[index]!,
      }))),
      {
        id: "selection", type: "scatter", silent: true, symbol: "circle", symbolSize: 16, z: 6 + Math.max(...panels.map(layerLift)),
        data: selectedCoordinates(plan, selected),
        itemStyle: { color: "transparent", borderColor: colors.text, borderWidth: 2 },
      },
    ],
  };
}
