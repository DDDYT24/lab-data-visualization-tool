import { describe, expect, it } from "vitest";

import plans from "../../../../../contracts/fixtures/v25-research-plans.json";
import type { RenderPlan } from "@/domain/render-plan";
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
