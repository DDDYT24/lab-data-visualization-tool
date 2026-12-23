import { describe, expect, it } from "vitest";

import { chartSettingsEdit, newChartSettings } from "./chart-settings";
import { edit, emptyStack, joinEdits, MAX_EDITS, MAX_HISTORY, pushEdit, sameValue, stackSize, takeEdit, type EditStack } from "./edit-history";
import { draftFromSpec, emptyDraft, figureEdit, movePanel, sameDraft, specFromDraft, storedDraft, withCount, type FigureDraft } from "./figure-draft";
import { patchTable, rebaseSteps, tablePatch, type TablePatch } from "./table-patch";
import en from "@/messages/en.json";

const steps = (count: number, patch = "x") => Array.from({ length: count })
  .reduce<EditStack<string>>((stack) => pushEdit(stack, edit({ key: "cell" }, patch)), emptyStack());

describe("an undo stack", () => {
  it("drops its oldest steps at the count and the size it may hold, never the newest", () => {
    expect(steps(MAX_EDITS + 5).undo).toHaveLength(MAX_EDITS);
    const third = "x".repeat(MAX_HISTORY / 3);
    expect(steps(5, third).undo).toHaveLength(2);
    expect(stackSize(steps(5, third))).toBeLessThanOrEqual(MAX_HISTORY);
    const huge = pushEdit(steps(3), edit({ key: "paste" }, "x".repeat(MAX_HISTORY + 1)));
    expect(huge.undo.map((step) => step.label.key)).toEqual(["paste"]);
  });
  it("forgets what was undone once there is a new edit", () => {
    expect(pushEdit({ undo: [], redo: [edit({ key: "cell" }, "y")] }, edit({ key: "unit" }, "z")).redo).toEqual([]);
  });
  it("stays within its size when the way back is larger than the step, farthest steps first", () => {
    const back = edit({ key: "paste" }, "x".repeat(MAX_HISTORY - 10));
    expect(takeEdit(steps(8), "undo", back)).toEqual({ undo: steps(2).undo, redo: [back] });
    expect(takeEdit(steps(8), "undo", edit({ key: "paste" }, "x".repeat(MAX_HISTORY + 1)))).toMatchObject({ undo: [], redo: [{}] });
    expect(takeEdit({ undo: [], redo: steps(2).undo }, "redo", null)).toEqual({ undo: [], redo: steps(1).undo });
  });
});

describe("two drafts", () => {
  /** What the desktop host gives back: keys sorted, and null for a field left out. */
  const restored = (value: unknown): unknown => Array.isArray(value) ? value.map(restored)
    : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : 1)).map(([key, item]) => [key, restored(item)]))
      : value ?? null;
  it("are the same after a checkpoint", () => {
    const draft = draftFromSpec(specFromDraft({ ...emptyDraft(), title: "T", panels: emptyDraft().panels.map((item) => ({ ...item, chartId: "a".repeat(32) })) }));
    expect(sameDraft(storedDraft(restored(draft)), draft)).toBe(true);
    expect(sameDraft(storedDraft(restored(draft)), { ...draft, title: "U" })).toBe(false);
  });
  it("differ by any value, its place in a list and its type", () => {
    expect(sameValue({ a: [1, 2] }, { a: [2, 1] })).toBe(false);
    expect(sameValue({ a: [] }, { a: {} })).toBe(false);
    expect(sameValue([1], [1, 2])).toBe(false);
    expect(sameValue({ a: 0 }, {})).toBe(false);
  });
});

describe("a table patch", () => {
  const row = (size: number) => Array.from({ length: size }, (_, at) => String(at));
  it.each([
    ["a cell", [["A"], ["1"]], [["A"], ["2"]]],
    ["rows added", [["A"], ["1"]], [["A", ""], ["1", "5"], ["", "6"]]],
    ["rows gone", [["A"], ["1"], ["2"]], [["B"]]],
  ])("leads from one table to the other and back: %s", (_, before, after) => {
    const from = { cells: before, unit: "mg" as string | undefined }, to = { cells: after, unit: undefined };
    expect(patchTable(from, tablePatch(from, to)!)).toEqual(to);
    expect(patchTable(to, tablePatch(to, from)!)).toEqual(from);
  });
  it("stores the changed row only, and nothing for an equal table", () => {
    const cells = Array.from({ length: 1000 }, () => row(4));
    const changed = cells.map((line, at) => (at === 7 ? ["9", ...line.slice(1)] : line));
    expect(tablePatch({ cells: changed }, { cells })!.rows).toEqual([[7, cells[7]]]);
    expect(tablePatch({ cells }, { cells: cells.map((line) => [...line]) })).toBeNull();
  });
});

describe("the name of an edit", () => {
  const draft = withCount(emptyDraft(), 2);
  const panel = (part: Partial<FigureDraft["panels"][number]>, at = 1): FigureDraft =>
    ({ ...draft, panels: draft.panels.map((item, index) => (index === at ? { ...item, ...part } : item)) });
  const note = { kind: "hline", value: 1, label: "", style: "dashed" } as unknown as FigureDraft["panels"][number]["notes"][number];
  it.each([
    [{ ...draft, title: "T" }, { key: "title" }],
    [{ ...draft, palette: "grayscale" as const }, { key: "palette" }],
    [{ ...draft, canvas: { ...draft.canvas, width: 90 } }, { key: "canvas" }],
    [withCount(draft, 3), { key: "count" }],
    [panel({ chartId: "c" }), { key: "panelChart", on: "B" }],
    [panel({ title: "T" }), { key: "panelTitle", on: "B" }],
    [panel({ axes: { ...draft.panels[1]!.axes, x: { scale: "log10", domain: null, ticks: null } } }), { key: "panelAxes", on: "B" }],
    [panel({ notes: [note] }, 0), { key: "addNote", on: "A" }],
    [panel({ layers: ["a", "b"] }), { key: "addLayer", on: "B" }],
  ])("of a figure says what changed (%#)", (after, label) => {
    expect(figureEdit(draft, after)).toEqual(label);
  });
  it("tells an annotation moved from one removed, and layers reordered from removed", () => {
    const one = panel({ notes: [note], chartId: "a", layers: ["a", "b"] });
    const then = (part: Partial<FigureDraft["panels"][number]>) =>
      figureEdit(one, { ...one, panels: one.panels.map((item, at) => (at === 1 ? { ...item, ...part } : item)) }).key;
    expect(then({ notes: [] })).toBe("removeNote");
    expect(then({ notes: [{ ...note, label: "x" } as typeof note] })).toBe("note");
    expect(then({ layers: ["b", "a"] })).toBe("moveLayer");
    expect(then({ layers: [] })).toBe("removeLayer");
  });
  it("has a text for every field a figure or a chart can change", () => {
    const named = Object.keys(en.editHistory.step);
    const settings = newChartSettings();
    const keys = [
      ...Object.keys(draft).map((key) => figureEdit(draft, { ...draft, [key]: key === "panels" ? movePanel(panel({ title: "T" }), 0, 1).panels : "other" }).key),
      ...Object.keys(settings).map((key) => chartSettingsEdit(settings, { ...settings, [key]: key === "test" ? { method: "welch_t" } : "other" }).key),
    ];
    expect(keys.filter((key) => !named.includes(key))).toEqual([]);
  });
});

describe("the history of a table and its settings", () => {
  const step = (key: string, size: number) => ({ label: { key }, patch: key, size });
  it("puts the steps of two histories one after the other, within the limit of one", () => {
    expect(joinEdits({ undo: [step("a", 1)], redo: [step("b", 1)] }, { undo: [step("c", 1)], redo: [step("d", 1)] }))
      .toEqual({ undo: [step("a", 1), step("c", 1)], redo: [step("b", 1), step("d", 1)] });
    const half = MAX_HISTORY / 2;
    expect(joinEdits({ undo: [step("a", half), step("b", half)], redo: [] }, { undo: [step("c", half)], redo: [] }).undo.map(({ patch }) => patch)).toEqual(["b", "c"]);
  });
  it("leads from a tidied table to the same places as before", () => {
    type Patch = { cells: TablePatch | null; settings?: string };
    const before = { cells: [["A"], ["1"]] }, edited = { cells: [["A"], ["2 "], [""]] }, further = { cells: [["A"], ["3"]] }, saved = { cells: [["A"], ["2"]] };
    const of = (from: typeof before, to: typeof before) => edit<Patch>({ key: "paste" }, { cells: tablePatch(from, to) });
    const setting = edit<Patch>({ key: "title" }, { cells: null, settings: "T" });
    const older = of(before, { cells: [["Z"]] });
    const { undo, redo } = rebaseSteps({ undo: [older, of(edited, before), setting], redo: [of(edited, further)] }, edited, saved);
    expect(undo[0]).toBe(older); expect(undo[2]).toBe(setting);
    expect(patchTable(saved, undo[1]!.patch.cells!)).toEqual(before);
    expect(patchTable(saved, redo[0]!.patch.cells!)).toEqual(further);
    // A step that only did what saving does is gone.
    expect(rebaseSteps({ undo: [of(edited, saved)], redo: [] }, edited, saved).undo).toEqual([]);
  });
});
