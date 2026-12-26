import { expect, it } from "vitest";

import plans from "../../../../contracts/fixtures/v25-research-plans.json";
import spectrum from "../../../../contracts/fixtures/v28-peaks-plan.json";
import type { RenderPlan } from "@/domain/render-plan";
import { pictureOption } from "./plan-picture";
import { buildPlanOption, planText } from "./render-plan-option";

it.each(Object.entries({ ...plans, spectrum }))("draws every mark of %s where the figure has it, and no words", (_, item) => {
  const plan = item as unknown as RenderPlan;
  const small = pictureOption(plan), figure = buildPlanOption({ plan, text: planText(false) });
  const marks = plan.panels.flatMap((panel) => panel.marks).length;
  type Series = { id?: string; type: string; data: unknown };
  const drawn = small.series as unknown as Series[];
  expect(drawn.slice(0, marks).map(({ id, type, data }) => ({ id, type, data })))
    .toEqual((figure.series as unknown as Series[]).slice(0, marks).map(({ id, type, data }) => ({ id, type, data })));
  expect(drawn.some(({ id }) => /^(notes|conditions|selection)/.test(id ?? ""))).toBe(false);
  small.yAxis.forEach((axis, index) => {
    expect([axis.min, axis.max]).toEqual([figure.yAxis[index]!.min, figure.yAxis[index]!.max]);
    expect(axis).toMatchObject({ name: "", axisLabel: { show: false } });
  });
  expect(small.title).toEqual({ show: false });
});
