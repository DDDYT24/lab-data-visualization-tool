import { expect, it } from "vitest";

import { newChartSettings } from "@/domain/chart-settings";
import { tablePlan } from "@/domain/research-preparation";
import { stepBetween, stepReaches, takeStep, type WorkState } from "./research-steps";

const plan = { ...tablePlan, steps: [{ kind: "filter", field: "value" }] } as unknown as typeof tablePlan;
const state = (over: Partial<WorkState["around"]> = {}): WorkState => ({
  settings: newChartSettings(), table: { cells: [["A"], ["1"]] } as WorkState["table"],
  around: { entry: "table", parked: null, files: [], plan, ...over },
});

it("takes back an analysis unit without the preparation steps added since", () => {
  const before = state(), chosen = { ...before, around: { ...before.around, plan: { ...plan, analysisUnit: "sample" as const } } };
  const back = stepBetween(chosen, before)!;
  expect(back).toEqual({ cells: null, around: null, settings: null, unit: { entry: "table", is: "experimental_unit" } });
  const later = { ...chosen, around: { ...chosen.around, plan: { ...chosen.around.plan, steps: [] } } };
  expect(takeStep(later, back).around.plan).toEqual({ ...plan, analysisUnit: "experimental_unit", steps: [] });
  // The files have a plan of their own.
  expect([stepReaches(back, "table"), stepReaches(back, "files")]).toEqual([true, false]);
});

it("keeps all that surrounds the table where more than the unit changes", () => {
  const before = state(), opened = state({ plan: { ...tablePlan, analysisUnit: "sample" } });
  expect(stepBetween(before, opened)).toMatchObject({ around: opened.around });
  expect(stepBetween(before, opened)).not.toHaveProperty("unit");
});
