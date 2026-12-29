import { layers, type LayerKind } from "@/domain/capabilities";
import { axisPosition, type RenderPlan, type RenderPlanMark } from "@/domain/render-plan";

/** A part of a chart that has settings of its own. A level is one of factor B, where those carry the colours; a peak is named by its number. */
export type ChartPart = { kind: "title" | "yAxis" | "xAxis" | "summary" | "curve" | "test" } | { kind: "group" | "level" | "peak"; name: string };
export const partKey = (part: ChartPart) => ("name" in part ? `${part.kind}:${part.name}` : part.kind);
export const samePart = (a: ChartPart | null, b: ChartPart | null) => a === b || (!!a && !!b && partKey(a) === partKey(b));

/** A mark of the plan, `index` the place in it where it holds several; `bracket:n` is the plan's bracket n. */
export type Drawn = { mark: string; index: number | null };
type Box = { left: number; top: number; width: number; height: number; of?: Drawn };
export type DrawnPart = { part: ChartPart; boxes: Box[] };
/** Where the preview put the plan's only panel, in CSS pixels. */
export type Placed = {
  width: number; height: number;
  /** The plot, as the grid of the chart's option states it. */
  plot: { left: number; right: number; top: number; bottom: number };
  /** The pixel of a place on the plan's x and y axes, in the units they are linear in. */
  pixel: (x: number, y: number) => [number, number];
  textWidth: (text: string, size: number) => number;
};
type Named = { groups: (string | null)[]; levels: string[] };

/** Where the preview draws the title: 15 px from the top, with 5 px of padding round it. */
const TITLE = { size: 15, top: 13, height: 28 };
/** The width kept free to click where a chart has no title yet. */
const NO_TITLE = 180;
/** The names under a category axis, on one line or slanted (`LONG_AXIS_TICKS` of the preview). */
const NAMES = 30, SLANTED_NAMES = 46;
/** What a bracket's label takes beyond its line. */
const BRACKET_LABEL = 16;
/** Pixels around a part that still count as it. */
const NEAR = 8;

const isSummary = (mark: RenderPlanMark) => mark.kind === "summary" || mark.kind === "errorbar" || /^(interval|xy-mean):/.test(mark.id);
const isCurve = (mark: RenderPlanMark): mark is Extract<RenderPlanMark, { kind: "polyline" }> => mark.kind === "polyline" && /^xy-(fit|regression)/.test(mark.id);
const isPeak = (mark: RenderPlanMark): mark is Extract<RenderPlanMark, { kind: "band" }> => mark.kind === "band" && mark.id.startsWith("peak:");
const around = (points: [number, number][], by = NEAR): Box => {
  const xs = points.map(([x]) => x), ys = points.map(([, y]) => y);
  const left = xs.reduce((a, b) => Math.min(a, b)) - by, top = ys.reduce((a, b) => Math.min(a, b)) - by;
  return { left, top, width: xs.reduce((a, b) => Math.max(a, b)) + by - left, height: ys.reduce((a, b) => Math.max(a, b)) + by - top };
};
/** Squared, in pixels: how far the pointer is from a mark. */
const apart = ([ax, ay]: [number, number], [bx, by]: [number, number]) => (ax - bx) ** 2 + (ay - by) ** 2;
const holds = (box: Box, x: number, y: number) => x >= box.left && x <= box.left + box.width && y >= box.top && y <= box.top + box.height;

/** What the plan draws, as parts, and which of them is at a pixel. It reads the plan and computes no geometry of the chart. */
export function chartParts(plan: RenderPlan, { groups, levels }: Named, { width, height, plot, pixel, textWidth }: Placed) {
  const panel = plan.panels[0]!;
  const { x: xAxis, y: yAxis } = panel.axes;
  const { xAxis: xKind, tests } = layers[plan.source.kind as LayerKind];
  const at = (x: number, y: number) => pixel(axisPosition(xAxis.scale, x), axisPosition(yAxis.scale, y));
  const plotBox: Box = { left: plot.left, top: plot.top, width: plot.right - plot.left, height: plot.bottom - plot.top };
  /** What a zoom leaves of a box in the plot. */
  const seen = (box: Box): Box[] => {
    const left = Math.max(box.left, plot.left), top = Math.max(box.top, plot.top);
    const right = Math.min(box.left + box.width, plot.right), bottom = Math.min(box.top + box.height, plot.bottom);
    return right > left && bottom > top ? [{ ...box, left, top, width: right - left, height: bottom - top }] : [];
  };
  const drawnAs = (mark: string, index: number | null, box: Box): Box => ({ ...box, of: { mark, index } });
  const byLevel = xKind === "groupFactorB", columns = xKind === "group" || byLevel;
  /** The group or level whose name and colour a mark has. */
  const named = (mark: RenderPlanMark): ChartPart | null => !tests ? null : byLevel
    ? levels.includes(mark.group) ? { kind: "level", name: mark.group } : null
    : groups.includes(mark.group) ? { kind: "group", name: mark.group } : null;
  /** The names stand left of a lying plot, one beside each row, and the values below. */
  const lying = panel.orientation === "horizontal";
  const namesEnd = plot.bottom + (panel.conditions ? 0 : xAxis.ticks.length > 4 ? SLANTED_NAMES : NAMES);

  const outside: DrawnPart[] = [];
  const titleWidth = panel.title ? textWidth(panel.title, TITLE.size) + 24 : NO_TITLE;
  outside.push({ part: { kind: "title" }, boxes: [{ left: Math.max(0, (width - titleWidth) / 2), top: TITLE.top, width: Math.min(width, titleWidth), height: TITLE.height }] });
  const below = { top: plot.bottom + 2, height: height - plot.bottom - 4 };
  /** The values lie along the bottom of a lying chart, and of one that counts them. */
  const valuesBelow = lying || xKind === "value";
  /** The colours of a heat map tell its values, and their scale stands at its right. */
  const cells = panel.marks.some((mark) => mark.kind === "mesh");
  outside.push({ part: { kind: "yAxis" }, boxes: [cells ? { left: plot.right + 6, top: plot.top, width: width - plot.right - 10, height: plotBox.height } : valuesBelow ? { ...below, left: plot.left - NEAR, width: plotBox.width + 2 * NEAR }
    : { left: 4, top: plot.top - NEAR, width: plot.left - 6, height: plotBox.height + 2 * NEAR }] });
  if (lying) outside.push({ part: { kind: "xAxis" }, boxes: [{ ...below, left: 4, width: plot.left - NEAR - 6 }] });
  else if (xKind !== "numeric" && xKind !== "value") {
    const top = columns ? namesEnd : plot.bottom + 2, left = panel.conditions ? 4 : plot.left;
    outside.push({ part: { kind: "xAxis" }, boxes: [{ left, top, width: plot.right - left, height: height - top - 2 }] });
  }

  const column: DrawnPart[] = columns ? xAxis.ticks.flatMap(({ value }, index) => {
    const name = groups[index];
    if (name == null) return [];
    if (lying) {
      const [, top] = at(value - 0.5, 0), [, bottom] = at(value + 0.5, 0);
      return [{ part: { kind: "group" as const, name }, boxes: seen({ left: plot.left, top, width: plotBox.width, height: bottom - top })
        .map((box) => ({ ...box, left: 4, width: plot.right - 4 })) }];
    }
    const [left] = at(value - 0.5, 0), [right] = at(value + 0.5, 0);
    return [{ part: { kind: "group" as const, name }, boxes: seen({ left, top: plot.top, width: right - left, height: plotBox.height })
      .map((box) => ({ ...box, height: namesEnd - plot.top })) }];
  }) : [];

  const points = panel.marks.flatMap((mark) => {
    return mark.kind === "points" ? [{ part: named(mark), at: mark.x.map((x, index) => at(x, mark.y[index]!)), x: mark.x, y: mark.y, ids: mark.sourceRefs }] : [];
  });
  const coloured: DrawnPart[] = xKind === "group" ? [] : points.flatMap(({ part, at: places, x }) => {
    if (!part) return [];
    // One box for each place on a category axis: a level is drawn in every group.
    const clusters = new Map<number, [number, number][]>();
    places.forEach((place, index) => { const key = xKind === "numeric" ? 0 : Math.round(x[index]!); clusters.set(key, [...(clusters.get(key) ?? []), place]); });
    return [{ part, boxes: [...clusters.values()].flatMap((cluster) => seen(around(cluster))) }];
  });

  const summaries = panel.marks.filter(isSummary).flatMap((mark): Box[] => {
    const alone = mark.id.startsWith("interval:");
    if (mark.kind === "summary") return seen(drawnAs(mark.id, null, around([at(mark.x0, mark.y), at(mark.x1, mark.y)], 4)));
    if (mark.kind === "errorbar") return mark.x.flatMap((x, i) => seen(drawnAs(mark.id, alone ? null : i, around([at(x, mark.y[i]! - mark.error[i]!), at(x, mark.y[i]! + mark.error[i]!)], NEAR - 2))));
    if (mark.kind === "polyline") return alone ? seen(drawnAs(mark.id, null, around([at(mark.x[0]!, mark.y[0]!), at(mark.x[1]!, mark.y[1]!)], NEAR - 2)))
      : mark.x.flatMap((x, i) => seen(drawnAs(mark.id, i, around([at(x, mark.y[i]!)], NEAR - 2))));
    return [];
  });
  const curves = panel.marks.filter(isCurve).map((mark) => ({ mark: mark.id, line: mark.x.map((x, i) => at(x, mark.y[i]!)) }));
  /** Curves above each other stand for their groups, which have no column and no points. */
  const own = panel.marks.flatMap((mark) => mark.kind === "polyline" && /^offset:\d/.test(mark.id) && groups.includes(mark.group)
    ? [{ part: { kind: "group" as const, name: mark.group }, line: mark.x.map((x, i) => at(x, mark.y[i]!)) }] : []);
  const brackets = (panel.notes ?? []).filter(({ kind }) => kind === "bracket");
  const notes = (panel.notes ?? []).flatMap((note): Box[] => {
    if (note.kind === "bracket") {
      const line = around([at(note.x[0], note.y), at(note.x[1], note.foot)], 0);
      return seen(drawnAs(`bracket:${brackets.indexOf(note)}`, null, lying ? { ...line, width: line.width + BRACKET_LABEL }
        : { ...line, top: line.top - BRACKET_LABEL, height: line.height + BRACKET_LABEL }));
    }
    if (note.kind !== "text" || !tests) return [];
    const [x, y] = at(note.x, note.y), half = Math.min(plotBox.width, textWidth(note.text, 12) + 16) / 2;
    // The only text a chart writes on itself is that of its correlation.
    return seen(drawnAs("xy-regression", null, { left: x - half, top: y - 14, width: 2 * half, height: 28 }));
  });
  // A peak is outlined where it is at least half as high as it gets: its tails can reach over the whole axis.
  const peaks = panel.marks.filter(isPeak).map((mark) => {
    const heights = mark.upper.map((upper, i) => upper - mark.lower[i]!), half = Math.max(...heights) / 2;
    const middle = heights.flatMap((height, i) => height >= half ? [at(mark.x[i]!, mark.upper[i]!), at(mark.x[i]!, mark.lower[i]!)] : []);
    return { part: { kind: "peak" as const, name: String(Number(mark.id.slice(5)) + 1) }, box: around(middle, 2), edge: mark.x.map((x, i) => [at(x, mark.upper[i]!), at(x, mark.lower[i]!)] as const) };
  });
  /** Of the peaks that lie over each other at a pixel, the one that is highest there. */
  function peakAt(x: number, y: number): ChartPart | null {
    let best: ChartPart | null = null, most = 0;
    for (const { part, edge } of peaks) {
      const i = edge.findIndex(([[right]]) => right >= x), [upper, lower] = edge[i] ?? [];
      if (upper && i > 0 && y >= upper[1] && y <= lower![1] && lower![1] - upper[1] > most) { most = lower![1] - upper[1]; best = part; }
    }
    return best;
  }
  const inside: DrawnPart[] = [
    ...peaks.map(({ part, box }) => ({ part, boxes: seen(box) })),
    ...(summaries.length ? [{ part: { kind: "summary" as const }, boxes: summaries }] : []),
    ...(notes.length ? [{ part: { kind: "test" as const }, boxes: notes }] : []),
    ...own.map(({ part, line }) => ({ part, boxes: seen(around(line)) })),
    ...(curves.length ? [{ part: { kind: "curve" as const }, boxes: curves.flatMap(({ mark, line }) => seen(drawnAs(mark, null, around(line)))) }] : []),
  ];

  function nearest(x: number, y: number): { part: ChartPart | null; id: string | undefined } | null {
    let best: { part: ChartPart | null; id: string | undefined } | null = null, least = NEAR * NEAR;
    for (const { part, at: places, ids } of points) for (const [index, place] of places.entries()) {
      const distance = apart(place, [x, y]);
      if (distance <= least) { least = distance; best = { part, id: ids[index] }; }
    }
    return best;
  }
  const onLine = <Line extends { line: [number, number][] }>(lines: Line[], x: number, y: number) => lines.find(({ line }) => line.some(([x1, y1], i) => {
    const [x2, y2] = line[i + 1] ?? [x1, y1];
    const length = apart([x1, y1], [x2, y2]);
    const along = length ? Math.min(1, Math.max(0, ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / length)) : 0;
    return apart([x1 + along * (x2 - x1), y1 + along * (y2 - y1)], [x, y]) <= NEAR * NEAR;
  }));
  const within = (parts: DrawnPart[], x: number, y: number) => parts.find(({ boxes }) => boxes.some((box) => holds(box, x, y)))?.part ?? null;
  return {
    parts: [...outside, ...column, ...coloured, ...inside].filter(({ boxes }) => boxes.length),
    /** Null in the plot beside every part; undefined where nothing of the chart is, as at the legend. */
    at(x: number, y: number): ChartPart | null | undefined {
      if (!holds(plotBox, x, y)) return within([...outside, ...column], x, y) ?? undefined;
      return nearest(x, y)?.part ?? peakAt(x, y) ?? within(inside.filter(({ part }) => part.kind !== "curve" && part.kind !== "peak" && part.kind !== "group"), x, y)
        ?? onLine(own, x, y)?.part ?? (onLine(curves, x, y) ? { kind: "curve" } : within(column, x, y));
    },
    /** The observation whose point is at a pixel. */
    pointAt: (x: number, y: number) => holds(plotBox, x, y) ? nearest(x, y)?.id ?? null : null,
    /** Which of its marks a part is pointed at in: of two that overlap, the one whose middle is nearer. */
    markAt(part: ChartPart, x: number, y: number): Drawn | null {
      if (part.kind === "curve") { const curve = onLine(curves, x, y); return curve ? { mark: curve.mark, index: null } : null; }
      const middle = (box: Box) => apart([box.left + box.width / 2, box.top + box.height / 2], [x, y]);
      const boxes = inside.find((item) => samePart(item.part, part))?.boxes.filter((box) => holds(box, x, y)) ?? [];
      return boxes.sort((a, b) => middle(a) - middle(b))[0]?.of ?? null;
    },
    /** Every point that a zoom leaves in the plot, in the order drawn. */
    points: () => points.flatMap(({ at: places, ids, y, part }) => ids.flatMap((id, index) => holds(plotBox, ...places[index]!) ? [{ id, at: places[index]!, value: y[index]!, part }] : [])),
    plot: plotBox,
  };
}
export type ChartParts = ReturnType<typeof chartParts>;
