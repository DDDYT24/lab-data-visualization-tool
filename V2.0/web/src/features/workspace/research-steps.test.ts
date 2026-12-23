import { expect, it } from "vitest";

import { newChartSettings } from "@/domain/chart-settings";
import { edit } from "@/domain/edit-history";
import { tablePlan } from "@/domain/research-preparation";
import { renamedSince, stepBetween, stepReaches, takeStep, type WorkState } from "./research-steps";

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

/** The renames found by edits of a header row, each a column and its new text, or a title of the chart. */
function renames(header: string[], edits: ([number, string] | string)[]) {
  const body = header.map((_, at) => String(at));
  let work: WorkState = { ...state(), table: { tableType: "column", cells: [header, body] } as unknown as WorkState["table"] };
  const undo: Parameters<typeof renamedSince>[1] = [];
  return edits.map((change) => {
    let next: WorkState, found: ReturnType<typeof renamedSince> = null;
    if (typeof change === "string") next = { ...work, settings: { ...work.settings, title: change } };
    else {
      const table = { ...work.table, cells: [work.table.cells[0]!.with(change[0], change[1]), body] };
      found = renamedSince(work, undo, table);
      next = { ...work, table: found?.table ?? table, settings: found ? { ...work.settings, control: found.to } : work.settings };
    }
    undo.push(edit({ key: "cell" }, stepBetween(next, work)!));
    work = next;
    return found && `${found.from} > ${found.to}`;
  });
}

it.each<[string, string[], ([number, string] | string)[], (string | null)[]]>([
  ["a header emptied and then typed", ["A", "C", "B"], [[0, ""], [0, "KO"]], [null, "A > KO"]],
  ["one between others", ["A", "C", "B"], [[1, ""], [1, "KO"]], [null, "C > KO"]],
  ["one that held another group's name for a while", ["A", "C", "B"], [[1, "A"], [1, "KO"]], [null, "C > KO"]],
  ["a name over each column of its group", ["A", "A", "A", "B"], [[0, "KO"], [1, "KO"], [2, "KO"]], [null, null, "A > KO"]],
])("finds %s", (_, header, edits, found) => { expect(renames(header, edits)).toEqual(found); });

it.each<[string, string[], ([number, string] | string)[]]>([
  ["a group that was put into another", ["A", "C", "B"], [[1, ""], [1, "A"]]],
  ["two names that were swapped", ["A", "C", "B"], [[0, "B"], [2, "A"]]],
  ["two headers emptied and typed", ["A", "C", "B"], [[0, ""], [1, ""], [0, "X"], [1, "Y"]]],
  // What was chosen then was chosen for the two groups there were.
  ["a name over each column where something was chosen between", ["A", "A", "B"], [[0, "KO"], "Title", [1, "KO"]]],
])("sees no rename in %s", (_, header, edits) => { expect(renames(header, edits).every((found) => found === null)).toBe(true); });
