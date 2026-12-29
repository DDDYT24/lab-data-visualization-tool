import { describe, expect, it } from "vitest";

import placement from "../../../../../contracts/fixtures/v24/plan-placement.json";
import plans from "../../../../../contracts/fixtures/v25-research-plans.json";
import heatGrid from "../../../../../contracts/fixtures/v29-heat-grid-plan.json";
import offsetLines from "../../../../../contracts/fixtures/v29-offset-lines-plan.json";
import lineFit from "../../../../../contracts/fixtures/v29-line-fit-plan.json";
import counted from "../../../../../contracts/fixtures/v29-frequency-plan.json";
import spectrum from "../../../../../contracts/fixtures/v28-peaks-plan.json";
import { axisPosition, onScreen, type RenderPlan } from "@/domain/render-plan";
import { chartParts, partKey, type Placed } from "./chart-parts";

const all = plans as unknown as Record<string, RenderPlan>;
/** A drawing of 500 × 440 pixels with its plot between (60, 40) and (480, 380). */
function placed(plan: RenderPlan): Placed {
  const plot = { left: 60, right: 480, top: 40, bottom: 380 };
  const { x, y } = plan.panels[0]!.axes;
  const along = (value: number, [from, to]: readonly number[], start: number, end: number) => start + (value - from!) / (to! - from!) * (end - start);
  return { width: 500, height: 440, plot, textWidth: (text, size) => text.length * size / 2,
    pixel: (px, py) => [along(px, x.domain, plot.left, plot.right), along(py, y.domain, plot.bottom, plot.top)] };
}
const ofKind = (kind: string) => Object.values(all).find((plan) => plan.source.kind === kind)!;
const groupsOf = (plan: RenderPlan) => plan.panels[0]!.axes.x.ticks.map(({ label }) => label.split("\n")[0]!);

describe("the parts of a drawn chart", () => {
  it("finds a peak by its area and never as a group or a test", () => {
    const plan = spectrum as unknown as RenderPlan, at = placed(plan);
    const { parts, at: under } = chartParts(plan, { groups: [], levels: [] }, at);
    const keys = parts.map(({ part }) => partKey(part));
    const drawn = plan.panels[0]!.marks.filter(({ id }) => id?.startsWith("peak:"));
    expect(keys.filter((key) => key.startsWith("peak:"))).toEqual(drawn.map((_, index) => `peak:${index + 1}`));
    expect(keys.some((key) => /^(group|test)/.test(key))).toBe(false);
    drawn.forEach((mark, index) => {
      if (mark.kind !== "band") throw new Error();
      const top = mark.upper.reduce((best, value, i) => value - mark.lower[i]! > mark.upper[best]! - mark.lower[best]! ? i : best, 0);
      expect(under(...at.pixel(mark.x[top]!, (mark.lower[top]! + mark.upper[top]!) / 2))).toEqual({ kind: "peak", name: String(index + 1) });
    });
  });

  it("finds a line through its band, which is no part of its own", () => {
    const plan = lineFit as unknown as RenderPlan, at = placed(plan);
    const { parts, at: under } = chartParts(plan, { groups: ["A", "B"], levels: [] }, at);
    expect(parts.map(({ part }) => partKey(part))).toEqual(expect.arrayContaining(["group:A", "group:B", "curve"]));
    const line = plan.panels[0]!.marks.find(({ id }) => id === "xy-fit:0");
    if (line?.kind !== "polyline") throw new Error();
    expect(under(...at.pixel(line.x[3]!, line.y[3]!))).toEqual({ kind: "curve" });
  });

  it("finds the measurement of a histogram below it, where the values lie", () => {
    const plan = counted as unknown as RenderPlan, at = placed(plan);
    const { parts, at: under } = chartParts(plan, { groups: ["setosa", "versicolor", "virginica"], levels: [] }, at);
    expect(parts.map(({ part }) => partKey(part))).toEqual(["title", "yAxis"]);
    expect(under(250, 430)).toEqual({ kind: "yAxis" });
    expect(under(20, 200)).toBeUndefined();
  });

  it("finds the values of a heat map at the scale of its colours, and its groups by their columns", () => {
    const plan = heatGrid as unknown as RenderPlan, at = placed(plan);
    const { parts, at: under } = chartParts(plan, { groups: ["A", "B"], levels: [] }, at);
    expect(parts.map(({ part }) => partKey(part))).toEqual(expect.arrayContaining(["title", "yAxis", "group:A", "group:B"]));
    expect(under(at.plot.right + 10, 200)).toEqual({ kind: "yAxis" });
    expect(under(20, 200)).toBeUndefined();
    expect(under(at.plot.left + 10, 200)).toEqual({ kind: "group", name: "A" });
  });

  it("finds a group by its curve where curves stand above each other", () => {
    const plan = offsetLines as unknown as RenderPlan, at = placed(plan), curve = plan.panels[0]!.marks.find(({ id }) => id === "offset:1")! as { x: number[]; y: number[] };
    const { parts, at: under, markAt } = chartParts(plan, { groups: ["0 h", "1 h", "4 h"], levels: [] }, at);
    expect(parts.map(({ part }) => partKey(part))).toEqual(expect.arrayContaining(["title", "yAxis", "group:0 h", "group:1 h", "group:4 h"]));
    const [x, y] = at.pixel(curve.x[4]!, curve.y[4]!);
    expect(under(x, y)).toEqual({ kind: "group", name: "1 h" });
    // Between the lines, and at the number of the bar of scale, is nothing to set.
    expect(under(...at.pixel(0, 14) as [number, number])).toBeNull();
    expect(markAt({ kind: "group", name: "1 h" }, x, y)).toBeNull();
    const [note] = plan.panels[0]!.notes as { x: number; y: number }[];
    expect(under(...at.pixel(note!.x, note!.y) as [number, number])).toBeNull();
  });

  it("finds a group by its points, its column and its name, and the summary mark before the column", () => {
    const plan = ofKind("bar_points"), groups = groupsOf(plan), at = placed(plan);
    const { parts, at: under } = chartParts(plan, { groups, levels: [] }, at);
    const keys = parts.map(({ part }) => partKey(part));
    expect(keys).toEqual(expect.arrayContaining(["title", "yAxis", "xAxis", ...groups.map((name) => `group:${name}`)]));
    expect(new Set(keys).size).toBe(keys.length);
    const points = plan.panels[0]!.marks.find((mark) => mark.kind === "points")!;
    if (points.kind !== "points") throw new Error();
    const [x, y] = at.pixel(points.x[0]!, points.y[0]!);
    expect(under(x, y)).toEqual({ kind: "group", name: points.group });
    const [middle] = at.pixel(plan.panels[0]!.axes.x.ticks[0]!.value, 0);
    expect(under(middle, 390)).toEqual({ kind: "group", name: groups[0] });
    expect(under(250, 27)).toEqual({ kind: "title" });
    expect(under(20, 200)).toEqual({ kind: "yAxis" });
    expect(under(250, 430)).toEqual({ kind: "xAxis" });
    expect(under(495, 10)).toBeUndefined();
  });

  it("covers no part beyond the plot when the view is zoomed in", () => {
    const plan = ofKind("bar_points"), whole = placed(plan);
    const zoomed = { ...whole, pixel: (x: number, y: number): [number, number] => { const [px, py] = whole.pixel(x, y); return [px * 3 - 300, py * 3 - 400]; } };
    const { parts } = chartParts(plan, { groups: groupsOf(plan), levels: [] }, zoomed);
    for (const { part, boxes } of parts) if (part.kind === "group" || part.kind === "summary") for (const box of boxes) {
      expect(box.left).toBeGreaterThanOrEqual(60);
      expect(box.left + box.width).toBeLessThanOrEqual(480);
    }
  });

  it("opens the test by a bracket and its label, and keeps a place for a title that is not there", () => {
    const old = ofKind("bar_points"), [panel] = old.panels;
    const [low, high] = panel!.axes.y.domain as [number, number], ticks = panel!.axes.x.ticks, y = low + 0.9 * (high - low);
    const x: [number, number] = [ticks[0]!.value, ticks[1]!.value];
    const plan = { ...old, panels: [{ ...panel!, title: "", notes: [{ kind: "bracket" as const, x, y, foot: low + 0.88 * (high - low), label: "p = 0.01", labelAt: [(x[0] + x[1]) / 2, y] as [number, number] }] }] };
    const at = placed(plan), { at: under } = chartParts(plan, { groups: groupsOf(plan), levels: [] }, at);
    const [middle, line] = at.pixel((x[0] + x[1]) / 2, y);
    expect(under(middle, line)).toEqual({ kind: "test" });
    expect(under(middle, line - 8)).toEqual({ kind: "test" });
    expect(under(250, 27)).toEqual({ kind: "title" });
    expect(under(330, 27)).toEqual({ kind: "title" });
  });

  it("gives the colours of a two-factor chart to its levels and the columns to its groups", () => {
    const plan = ofKind("factor_strip"), points = plan.panels[0]!.marks.filter((mark) => mark.kind === "points");
    const levels = [...new Set(points.map((mark) => mark.group))], at = placed(plan);
    const { parts, at: under } = chartParts(plan, { groups: groupsOf(plan), levels }, at);
    expect(parts.filter(({ part }) => part.kind === "level").map(({ part }) => "name" in part && part.name)).toEqual(expect.arrayContaining(levels));
    const [first] = points;
    if (first?.kind !== "points") throw new Error();
    expect(under(...at.pixel(first.x[0]!, first.y[0]!))).toMatchObject({ kind: "level", name: first.group });
  });

  it("names the point, the mean, the curve and the bracket that a pointer is at", () => {
    const plan = ofKind("bar_points"), at = placed(plan), panel = plan.panels[0]!;
    const parts = chartParts(plan, { groups: groupsOf(plan), levels: [] }, at);
    for (const mark of panel.marks) {
      if (mark.kind === "points") mark.x.forEach((x, index) => expect(parts.pointAt(...at.pixel(x, mark.y[index]!))).toBe(mark.sourceRefs[index]));
      if (mark.kind === "summary") expect(parts.markAt({ kind: "summary" }, ...at.pixel(mark.x0, mark.y))).toEqual({ mark: mark.id, index: null });
    }
    expect(parts.points().map(({ id }) => id)).toEqual(panel.marks.flatMap((mark) => mark.kind === "points" ? mark.sourceRefs : []));
    expect(parts.pointAt(495, 10)).toBeNull();

    const means = all["xy-mean-error"]!, over = placed(means), several = chartParts(means, { groups: groupsOf(means), levels: [] }, over);
    const line = means.panels[0]!.marks.find(({ id }) => id === "xy-mean:1")!;
    if (line.kind !== "polyline") throw new Error();
    line.x.forEach((x, index) => expect(several.markAt({ kind: "summary" }, ...over.pixel(x, line.y[index]!))).toMatchObject({ index }));

    const fit = all["xy-regression"]!, on = placed(fit), curve = fit.panels[0]!.marks[0]!;
    if (curve.kind !== "polyline") throw new Error();
    expect(chartParts(fit, { groups: [], levels: [] }, on).markAt({ kind: "curve" }, ...on.pixel(curve.x[1]!, curve.y[1]!))).toEqual({ mark: "xy-regression", index: null });

    const { y } = panel.axes, high = y.domain[1], foot = high - (high - y.domain[0]) / 20;
    const marked = { ...plan, panels: [{ ...panel, notes: [{ kind: "text" as const, x: 0, y: y.domain[0], text: "a" }, { kind: "bracket" as const, x: [0, 1] as [number, number], y: high, foot, label: "p = 0.01", labelAt: [0.5, high] as [number, number] }] }] };
    expect(chartParts(marked, { groups: [], levels: [] }, at).markAt({ kind: "test" }, ...at.pixel(0.5, foot))).toEqual({ mark: "bracket:0", index: null });
  });
});

describe("the parts of a lying chart", () => {
  const pairs = (placement.lying as unknown as { plan: RenderPlan }[]).map(({ plan }) => [plan.source.kind, plan] as const);
  /** As `placed`, with the names left of the plot and the values below it. */
  function lying(plan: RenderPlan): Placed {
    const plot = { left: 160, right: 480, top: 40, bottom: 380 }, panel = plan.panels[0]!, [across, up] = onScreen(panel, panel.axes.x, panel.axes.y);
    const along = (value: number, axis: typeof across, start: number, end: number) => {
      const [from, to] = axis.domain.map((edge) => axisPosition(axis.scale, edge)) as [number, number];
      return start + (value - from) / (to - from) * (end - start);
    };
    return { width: 500, height: 440, plot, textWidth: (text, size) => text.length * size / 2,
      pixel: (px, py) => { const [a, b] = onScreen(panel, px, py); return [along(a, across, plot.left, plot.right), along(b, up, plot.bottom, plot.top)]; } };
  }

  it.each(pairs)("finds rows, names, axes, points, means and brackets of a %s chart", (kind, plan) => {
    const panel = plan.panels[0]!, groups = groupsOf(plan), at = lying(plan), value = (y: number) => axisPosition(panel.axes.y.scale, y);
    const levels = kind.startsWith("factor") ? panel.legend.map(({ label }) => label) : [];
    const parts = chartParts(plan, { groups, levels }, at);
    const keys = parts.parts.map(({ part }) => partKey(part));
    expect(keys).toEqual(expect.arrayContaining(["title", "yAxis", "xAxis", "summary", "test", ...groups.map((name) => `group:${name}`), ...levels.map((name) => `level:${name}`)]));
    groups.forEach((name, index) => {
      const [, row] = at.pixel(index, value(50));
      // By its name at the left and by an empty place of its row.
      expect(parts.at(40, row)).toEqual({ kind: "group", name });
      expect(parts.at(478, row)).toEqual({ kind: "group", name });
    });
    const [first, second] = groups.map((_, index) => at.pixel(index, value(50))[1]);
    expect(first).toBeLessThan(second!);
    expect(parts.at(300, 420)).toEqual({ kind: "yAxis" });
    expect(parts.at(40, 420)).toEqual({ kind: "xAxis" });
    for (const mark of panel.marks) {
      if (mark.kind === "points") {
        mark.x.forEach((x, index) => expect(parts.pointAt(...at.pixel(x, value(mark.y[index]!)))).toBe(mark.sourceRefs[index]));
        expect(parts.at(...at.pixel(mark.x[0]!, value(mark.y[0]!)))).toMatchObject({ name: mark.group });
      }
      if (mark.kind === "summary") expect(parts.markAt({ kind: "summary" }, ...at.pixel(mark.x0, value(mark.y)))).toEqual({ mark: mark.id, index: null });
    }
    const bracket = panel.notes!.find((note) => note.kind === "bracket")!;
    if (bracket.kind !== "bracket") throw new Error();
    const [line, middle] = at.pixel((bracket.x[0] + bracket.x[1]) / 2, value(bracket.y));
    // On its line and on its label, right of it; not left of its feet.
    for (const x of [line, line + 8]) {
      expect(parts.at(x, middle)).toEqual({ kind: "test" });
      expect(parts.markAt({ kind: "test" }, x, middle)).toEqual({ mark: "bracket:0", index: null });
    }
    const [foot] = at.pixel(0, value(bracket.foot));
    expect(parts.markAt({ kind: "test" }, foot - 6, middle)).toBeNull();
  });

  it("keeps the rows in the plot when the view is zoomed in", () => {
    const [, plan] = pairs[0]!, whole = lying(plan);
    const { parts } = chartParts(plan, { groups: groupsOf(plan), levels: [] }, { ...whole, pixel: (x, y) => { const [px, py] = whole.pixel(x, y); return [px * 3 - 600, py * 3 - 420]; } });
    const rows = parts.filter(({ part }) => part.kind === "group").flatMap(({ boxes }) => boxes);
    expect(rows.length).toBeGreaterThan(0);
    for (const box of rows) { expect(box.top).toBeGreaterThanOrEqual(40); expect(box.top + box.height).toBeLessThanOrEqual(380); }
  });
});
