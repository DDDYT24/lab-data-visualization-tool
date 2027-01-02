import { z } from "zod";
import generatedPlan from "../../../contracts/render-plan-v1.schema.json";
import geometry from "../../../contracts/chart-render-v2.json";
import type { LayerKind, SummaryKey } from "./capabilities";

export type AxisScale = "linear" | "category" | "log10" | "symlog";
const SYMLOG_THRESHOLD = geometry.axis.symlogThreshold;
/** Where a value sits along an axis, in the units the axis is linear in; the API uses the same rule. */
export function axisPosition(scale: AxisScale, value: number): number {
  if (scale === "log10") return Math.log10(value);
  if (scale === "symlog") return Math.sign(value) * Math.log10(1 + Math.abs(value) / SYMLOG_THRESHOLD);
  return value;
}
export function axisValue(scale: AxisScale, position: number): number {
  if (scale === "log10") return 10 ** position;
  if (scale === "symlog") return Math.sign(position) * (10 ** Math.abs(position) - 1) * SYMLOG_THRESHOLD;
  return position;
}

type Tick = { value: number; label: string };
type Axis = {
  scale: AxisScale; domain: [number, number]; ticks: Tick[]; title: string;
  niceRule: "nice-1-2-5-v1" | null; grid: boolean;
  /** Its values are dates (`dateText`); absent on every other axis. */
  dates?: true;
  /** It counts, so its ticks are whole numbers; absent on every other axis. */
  whole?: true;
  /** On a log axis: where the marks of a dose of 0 stand, and the break beside them. */
  zero?: { at: number; breakAt: number };
};
// `layer` is set only on marks of a panel's second and later layers (S4e).
type MarkBase = { id: string; group: string; color: string; layer?: number };
type YAxisName = "y" | "y2";
type Decimation = { rule: string; input: number; drawn: number } | null;
export type RenderPlanMark =
  | (MarkBase & { kind: "points"; marker: "o" | "s" | "^" | "D" | "v" | "|"; size: number; opacity: number; axis: YAxisName; x: number[]; y: number[]; sourceRefs: string[]; decimation: Decimation })
  | (MarkBase & { kind: "polyline"; width: number; lineStyle: "solid" | "dashed" | "dotted" | "dashdot"; markerSize: number; axis: YAxisName; x: number[]; y: number[]; breaks?: number[]; decimation: Decimation })
  | (MarkBase & { kind: "band"; opacity: number; axis: YAxisName; x: number[]; lower: number[]; upper: number[] })
  | (MarkBase & { kind: "errorbar"; width: number; capSize: number; opacity: number; axis: YAxisName; x: number[]; y: number[]; error: number[] })
  | (MarkBase & { kind: "segments"; width: number; opacity: number; x0: number[]; y0: number[]; x1: number[]; y1: number[]; sourceRefs: [string, string][] })
  | (MarkBase & { kind: "violin"; opacity: number; position: number; grid: number[]; halfWidths: number[]; bandwidth: number; bandwidthRule: string; scale: "equal_width" | "common_density"; n: number; sourceRefs: string[] })
  | (MarkBase & { kind: "summary"; width: number; x0: number; x1: number; y: number; statistic: SummaryKey; summaryUnit: "observation" | "sample" | "experimental_unit"; n: number | null })
  | (MarkBase & { kind: "rects"; opacity: number; width: number; shape: "stairs" | "bars"; axis: YAxisName; x0: number[]; x1: number[]; y0: number[]; y1: number[]; decimation: Decimation })
  | (MarkBase & { kind: "box"; medianColor: string; width: number; position: number; halfWidth: number; low: number; q1: number; median: number; q3: number; high: number; outliers: number[] })
  | { kind: "mesh"; id: string; group: string; layer?: number; shape: "cells" | "surface"; x: number[]; y: number[]; values: (number | null)[][]; colorDomain: [number, number]; palette: string[]; colorTitle: string; decimation: Decimation };
export type RenderPlanNote =
  | { kind: "text"; x: number; y: number; text: string; at?: "data" | null; align?: "left" | null; tone?: "light" | null }
  | { kind: "hline" | "vline"; value: number; label: string }
  | { kind: "rect"; x: [number, number]; y: [number, number]; label: string; labelAt: [number, number] }
  | { kind: "bracket"; x: [number, number]; y: number; foot: number; label: string; labelAt: [number, number] };
export type RenderPlanPanel = {
  // A y domain that runs from high to low is drawn reversed, as heatmaps are.
  id: string; title: string; axes: { x: Axis; y: Axis; y2: Axis | null; z: Axis | null }; marks: RenderPlanMark[];
  /** With `y` a name stands right of the plot at that height, where its line ends, in its colour. */
  legend: { label: string; color: string; symbol: "line" | "marker" | "dashed"; y?: number }[];
  legendCaption?: string | null;
  // Absent on a panel without annotations.
  notes?: RenderPlanNote[];
  parameterTables?: { title: string; columns: [string, string, string, string]; rows: [string, string, string, string][] }[] | null;
  /** Drawn under the category axis in place of the names, a cell under each tick. */
  conditions?: { label: string; cells: ("+" | "−")[] }[] | null;
  riskTable?: { title: string; rows: { group: string; color: string; counts: number[] }[] } | null;
  /** The panel lies: what is stated in x runs down its side, what is stated in y along its bottom. */
  orientation?: "horizontal" | null;
  /** The legend stands right of the plot; absent above it. */
  legendAt?: "right" | null;
};
/** What a panel states in x and y as the screen has it: from left to right, then from bottom to top. */
export const onScreen = <T,>({ orientation }: Pick<RenderPlanPanel, "orientation">, x: T, y: T): [T, T] =>
  orientation === "horizontal" ? [y, x] : [x, y];
// The Python RenderPlan model owns this contract; the frontend only draws what it states.
export type RenderPlan = {
  schemaVersion: 1; contract: "render-plan-v1"; planHash: string;
  source: { kind: LayerKind | "histogram" | "box" | "bar" | "line" | "scatter" | "heatmap" | "surface3d" | "contingency" | "survival"; resultSha256: string; algorithmVersion: string };
  geometry: { contract: "chart-render-v2"; axis: string; jitter: string | null; density: string | null; histogram: string | null; quantile: string | null; decimation: string | null; layout?: string | null };
  rendering: { pointRendering: "auto" | "vector" | "raster"; rasterizePoints: boolean };
  panels: RenderPlanPanel[]; disclosures: string[];
};

export const renderPlanSchema = z.fromJSONSchema(
  generatedPlan as Parameters<typeof z.fromJSONSchema>[0],
) as unknown as z.ZodType<RenderPlan>;
