// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import type { FigureSpec } from "@/domain/figure-spec";
import { figureDraftSchema, type FigurePart } from "@/domain/research-figure-board";
import { WithBar } from "@/features/workspace/shared/bar-fixture";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { LabVizApiError } from "@/lib/api/labviz-api";
import en from "@/messages/en.json";
import { ResearchFigureWorkspace } from "./research-figure-workspace";

vi.mock("./research-figure-inspector", () => ({ ResearchFigureInspector: () => null }));

const chartId = "a".repeat(32);
const part = (kind: FigurePart["kind"], panel: string | null = "A", index: number | null = null, reach: FigurePart["reach"] = null): FigurePart => ({ kind, panel, index, box: [0.1, 0.1, 0.5, 0.01], reach });
const parts = [part("title", null), part("panel"), part("panelTitle"), part("panelLabel"), part("xAxis"), part("yAxis"), part("legend"), part("note", "A", 0), part("note", "A", 1)];
const board = { id: "board", createdAt: "2026-12-28T09:00:00+00:00", composed: true, panels: [], artifactState: "ready" as const, spec: {
  schemaVersion: 2, title: "Saved", fontSize: 10, gridVisible: true, axisMode: "independent", pointRendering: "auto", fontFamily: "DejaVu Sans", categoryCounts: true, provenanceOnFigure: false,
  canvas: { sizePreset: "double_column", width: null, height: null, unit: "mm" }, palette: { categorical: "blue_teal", sequential: "viridis", diverging: "RdBu_r" },
  layout: { kind: "grid", rows: 1, cols: 1, mosaic: null, gutter: 0.1, labelStyle: "upper" },
  panels: [{ id: "p1", label: "A", title: "Panel", axes: { x: { scale: "linear", domain: null, ticks: null }, y: { scale: "linear", domain: null, ticks: null } },
    layers: [{ kind: "chart", chartId, style: { zIndex: 0 } }], annotations: [
      { kind: "text", x: 1, y: 1, text: "Here" },
      { kind: "bound_bracket", chartId, method: "welch_t", comparisonMethod: null, pair: ["WT", "KO"], at: null, labelStyle: "p" },
    ] }],
} };
let root: Root, container: HTMLDivElement;
const pending: { sequence: number; spec: { title: string }; signal: AbortSignal; done: (value: unknown) => void; fail: (cause: unknown) => void }[] = [];

beforeEach(async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", vi.fn((query: string) => ({ matches: query.includes("min-width"), addEventListener: vi.fn(), removeEventListener: vi.fn() })));
  pending.length = 0;
  vi.spyOn(researchFigureApi, "list").mockResolvedValue({ boards: [board, { ...board, id: "other" }] } as never);
  vi.spyOn(researchFigureApi, "get").mockResolvedValue(board as never);
  vi.spyOn(researchFigureApi, "sources").mockResolvedValue({ later: 0, charts: [{ id: chartId, revisionId: "r", createdAt: "2026-12-28T09:00:00+00:00", legacy: false, spec: { kind: "xy", title: "" } }] });
  vi.spyOn(researchChartApi, "plan").mockRejectedValue(new Error("no plan"));
  vi.spyOn(researchFigureApi, "draft").mockImplementation((_, __, sequence, spec, signal) => new Promise((done, fail) => {
    pending.push({ sequence, spec: JSON.parse(spec), signal: signal!, done: done as never, fail });
  }));
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  await act(async () => root.render(<QueryClientProvider client={new QueryClient()}><NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
    <WithBar><ResearchFigureWorkspace projectId="project" currentRevision="r" refreshKey={0} /></WithBar></NextIntlClientProvider></QueryClientProvider>));
});
afterEach(async () => { await act(async () => root.unmount()); container.remove(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const button = (name: string | RegExp) => Array.from(document.querySelectorAll<HTMLElement>("button"))
  .find((item) => { const own = item.getAttribute("aria-label") ?? item.textContent!; return typeof name === "string" ? own === name : name.test(own); });
const image = () => container.querySelector<HTMLImageElement>('[data-testid="figure-canvas"] img')?.src.split(",")[1];
const drawn = (name: string, sequence = 1) => ({ sequence, superseded: false, image: name, width: 1400, height: 900, elements: parts });
const rest = () => act(async () => { await new Promise((done) => setTimeout(done, 230)); });
async function entitle(text: string) {
  const title = container.querySelector<HTMLInputElement>('[data-figure-field="title"] input')!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(title, text);
    title.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

it("draws a saved figure only when asked, and then each draft once it rests", async () => {
  await rest();
  expect(pending).toHaveLength(0);
  await act(async () => button("Edit on the figure")!.click());
  await rest();
  expect(pending.map((item) => item.spec.title)).toEqual(["Saved"]);
  await act(async () => pending[0]!.done(drawn("AAAA")));
  expect(image()).toBe("AAAA");
  for (const text of ["N", "Ne", "New"]) await entitle(text);
  await rest();
  expect(pending.map((item) => item.spec.title)).toEqual(["Saved", "New"]);
});

it("shows the newest draft whatever order the answers come in, and keeps the last image when one fails", async () => {
  await entitle("One"); await rest();
  await entitle("Two"); await rest();
  expect(pending.map((item) => item.signal.aborted)).toEqual([true, false]);
  expect(pending[1]!.sequence).toBeGreaterThan(pending[0]!.sequence);
  await act(async () => pending[1]!.done(drawn("BBBB", 2)));
  await act(async () => pending[0]!.done(drawn("AAAA", 1)));
  expect(image()).toBe("BBBB");
  await entitle("Three"); await rest();
  await act(async () => pending[2]!.fail(new LabVizApiError("Too many labels.", 422, "")));
  expect(image()).toBe("BBBB");
  const alert = container.querySelector('[data-testid="figure-canvas"] [role="alert"]')!;
  expect(alert.textContent).toContain(`${en.figureCanvas.failedKept} Too many labels.`);
  // Taking the edit back draws the draft before it again.
  await act(async () => alert.querySelector("button")!.click());
  expect(container.querySelector('[data-testid="figure-canvas"] [role="alert"]')).toBeNull();
  // The image shows that draft already.
  await rest();
  expect(pending).toHaveLength(3);
  expect(container.querySelector('[data-testid="figure-canvas"] [role="progressbar"]')).toBeNull();
});

it("asks again when the service could not be reached", async () => {
  await entitle("One"); await rest();
  await act(async () => pending[0]!.fail(new LabVizApiError("The service could not be reached.", 0, "")));
  const alert = container.querySelector('[data-testid="figure-canvas"] [role="alert"]')!;
  expect(alert.textContent).toBe(`The service could not be reached.${en.figureCanvas.retry}`);
  await act(async () => alert.querySelector("button")!.click());
  await rest();
  await act(async () => pending[1]!.done(drawn("AAAA", 2)));
  expect(image()).toBe("AAAA");
});

it("drops the image of one layout when another is opened", async () => {
  await act(async () => button("Edit on the figure")!.click());
  await rest();
  await act(async () => pending[0]!.done(drawn("AAAA")));
  vi.mocked(researchFigureApi.get).mockResolvedValue({ ...board, id: "other", spec: { ...board.spec, title: "Other" } } as never);
  const layouts = Array.from(container.querySelectorAll<HTMLElement>('[role="combobox"]')).find((item) => document.getElementById(item.getAttribute("aria-labelledby")!.split(" ")[0]!)?.textContent === "Saved layouts")!;
  await act(async () => layouts.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
  await act(async () => document.querySelector<HTMLElement>('[role="option"][data-value="other"]')!.click());
  expect(image()).toBeUndefined();
  await rest();
  await act(async () => pending[1]!.done(drawn("BBBB", 2)));
  expect([pending[1]!.spec.title, image()]).toEqual(["Other", "BBBB"]);
  await act(async () => button(/^Undo: open saved layout/)!.click());
  expect(image()).toBeUndefined();
});

it("leaves the focus to whoever goes on by hand", async () => {
  await act(async () => button("Edit on the figure")!.click());
  await rest();
  // A part whose field never comes: the search for it ends at the panel after a second.
  await act(async () => pending[0]!.done({ ...drawn("AAAA"), elements: [part("note", "A", 5)] }));
  await act(async () => Array.from(container.querySelectorAll<HTMLElement>('[data-testid="figure-canvas"] button')).find((item) => item.getAttribute("aria-label") === "Annotation 6 of panel A")!.click());
  await act(async () => { window.dispatchEvent(new Event("pointerdown")); });
  const title = container.querySelector<HTMLInputElement>('[data-figure-field="title"] input')!;
  title.focus();
  await act(async () => { await new Promise((done) => setTimeout(done, 1500)); });
  expect(document.activeElement).toBe(title);
});

it.each([
  ["Figure title", "Figure title"],
  ["Title of panel A", "Panel A title (figure only)"],
  ["Label of panel A", "Panel labels"],
  ["X axis of panel A", "X axis scale"],
  ["Y axis of panel A", "Y axis scale"],
  ["Annotation 1 of panel A", "Text"],
  ["Annotation 2 of panel A", "WT − KO"],
  ["Panel A", "Selected panel A"],
  ["Legend of panel A", "Legend position"],
])("opens the field that sets: %s", async (name, field) => {
  await act(async () => button("Edit on the figure")!.click());
  await rest();
  await act(async () => pending[0]!.done(drawn("AAAA")));
  const target = Array.from(container.querySelectorAll<HTMLElement>('[data-testid="figure-canvas"] button')).find((item) => item.getAttribute("aria-label") === name)!;
  await act(async () => target.click());
  await vi.waitFor(() => {
    const focused = document.activeElement as HTMLElement;
    const label = focused.role === "combobox" ? document.getElementById(focused.getAttribute("aria-labelledby")!.split(" ")[0]!)?.textContent
      : focused.closest(".MuiFormControl-root")?.querySelector("label")?.textContent ?? focused.textContent;
    expect(label).toBe(field);
  });
  expect(target.getAttribute("aria-pressed")).toBe("true");
});

const canvasButton = (name: string) => Array.from(container.querySelectorAll<HTMLElement>('[data-testid="figure-canvas"] button')).find((item) => item.getAttribute("aria-label") === name)!;
/** Where the middle of a part is, in percent of the figure. */
const place = (target: HTMLElement) => [target.style.left, target.style.top].map((side) => Number(parseFloat(side).toFixed(3)));
const pointer = (target: HTMLElement, type: string, x: number, y: number, pointerId = 1) => act(async () => {
  target.dispatchEvent(Object.assign(new MouseEvent(type, { bubbles: true, cancelable: true, clientX: x, clientY: y, button: 0 }), { pointerId }));
});
const key = (target: HTMLElement, name: string, held: KeyboardEventInit = {}) => act(async () => {
  target.dispatchEvent(new KeyboardEvent("keydown", { key: name, ...held, bubbles: true, cancelable: true }));
});
const reach: FigurePart["reach"] = [-0.1, 0.4, -0.1, 0.5];
const movableParts = [part("legend", "A", null, reach), part("note", "A", 0, reach), part("title", null), part("columnEdge", null, 0, [-0.2, 0.2, 0, 0])];
const moves: { part: FigurePart; by: number[]; spec: FigureSpec; done: (value: unknown) => void; fail: (cause: unknown) => void }[] = [];
/** A drawn figure of 1000 by 500 pixels whose parts can be moved. */
async function editing() {
  moves.length = 0;
  vi.spyOn(researchFigureApi, "move").mockImplementation((_, __, ___, spec, moved, by) => new Promise((done, fail) => {
    moves.push({ part: moved, by, spec: JSON.parse(spec), done: done as never, fail });
  }));
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({ width: 1000, height: 500 } as DOMRect);
  await act(async () => button("Edit on the figure")!.click());
  await rest();
  await act(async () => pending[0]!.done({ ...drawn("AAAA"), elements: movableParts }));
}
const answer = (name: string, change: object) => ({ ...drawn(name, 2), elements: movableParts, change });

it("drags a part, draws it where it was dropped, and takes the drop back as one step", async () => {
  await editing();
  const legend = canvasButton("Legend of panel A");
  await pointer(legend, "pointerdown", 100, 100);
  await pointer(legend, "pointermove", 102, 101);
  expect(container.querySelector('[data-testid="moved-part"]')).toBeNull();
  await pointer(legend, "pointermove", 200, 150);
  expect(place(legend)).toEqual([45, 20.5]);
  // It stops where the service said it would.
  await pointer(legend, "pointermove", 900, 1000);
  expect(place(legend)).toEqual([75, 60.5]);
  await pointer(legend, "pointermove", 200, 150);
  await pointer(legend, "pointerup", 200, 150);
  await act(async () => legend.click());
  expect(legend.getAttribute("aria-pressed")).toBe("false");
  expect(moves.map(({ part: { kind, panel }, by }) => [kind, panel, by])).toEqual([["legend", "A", [0.1, 0.1]]]);
  expect(place(legend)[0]).toBe(45);
  // Nothing else moves meanwhile.
  await pointer(canvasButton("Annotation 1 of panel A"), "pointerdown", 0, 0);
  await pointer(canvasButton("Annotation 1 of panel A"), "pointermove", 50, 50);
  await pointer(canvasButton("Annotation 1 of panel A"), "pointerup", 50, 50);
  expect(moves).toHaveLength(1);
  await act(async () => moves[0]!.done(answer("BBBB", { legendAt: [0.25, 0.75] })));
  expect([image(), ...place(legend)]).toEqual(["BBBB", 35, 10.5]);
  // The answer was the image of the new draft, which is not drawn a second time.
  await rest();
  expect(pending).toHaveLength(1);
  await act(async () => button("Undo: legend of panel A")!.click());
  await rest();
  expect(pending).toHaveLength(2);
  expect((pending[1]!.spec as unknown as FigureSpec).panels[0]!.legendAt).toBeUndefined();
  await act(async () => button("Redo: legend of panel A")!.click());
  expect(button("Undo: legend of panel A")).toBeDefined();
});

it("moves a part by the arrow keys as one drop, and gives it back on Escape", async () => {
  await editing();
  const note = canvasButton("Annotation 1 of panel A");
  await act(async () => note.focus());
  for (let i = 0; i < 3; i++) await key(note, "ArrowRight");
  await key(note, "ArrowDown", { shiftKey: true });
  expect(moves).toHaveLength(0);
  await act(async () => { await new Promise((done) => setTimeout(done, 480)); });
  expect(moves).toHaveLength(1);
  expect(moves[0]!.by[0]).toBeCloseTo(0.003); expect(moves[0]!.by[1]).toBeCloseTo(0.02);
  await act(async () => moves[0]!.done(answer("BBBB", { annotation: { kind: "text", x: 1.1, y: 0.9, text: "Here" } })));
  await key(note, "ArrowLeft");
  await key(note, "Escape");
  await act(async () => { await new Promise((done) => setTimeout(done, 480)); });
  expect(moves).toHaveLength(1);
  expect(button("Undo: annotation of panel A")).toBeDefined();
});

it("leaves the figure as it was when a drop is refused, overtaken or goes nowhere", async () => {
  await editing();
  const edge = canvasButton("Edge between columns 1 and 2");
  const drag = async (x: number) => { await pointer(edge, "pointerdown", 0, 0); await pointer(edge, "pointermove", x, 0); await pointer(edge, "pointerup", x, 0); };
  await drag(50);
  await act(async () => moves[0]!.fail(new LabVizApiError("This part is no longer on the figure.", 422, "")));
  expect(container.querySelector('[data-testid="figure-canvas"] [role="alert"]')!.textContent).toContain("This part is no longer on the figure.");
  expect([image(), place(edge)[0]]).toEqual(["AAAA", 35]);
  await drag(50);
  await act(async () => moves[1]!.done({ sequence: 3, superseded: true }));
  expect([image(), place(edge)[0]]).toEqual(["AAAA", 35]);
  // Its panel was edited while the drop was on its way.
  await drag(50);
  await act(async () => button("Clear panel A")!.click());
  await act(async () => moves[2]!.done(answer("CCCC", { columnRatios: [1.1, 0.9] })));
  expect(button("Undo: panel sizes")).toBeDefined();
  expect(container.querySelector('[data-testid="figure-canvas"] [role="alert"]')).toBeNull();
});

const dragLegend = async () => {
  const legend = canvasButton("Legend of panel A");
  await pointer(legend, "pointerdown", 100, 100); await pointer(legend, "pointermove", 200, 150); await pointer(legend, "pointerup", 200, 150);
  return legend;
};
const settle = () => act(async () => { await new Promise((done) => setTimeout(done, 480)); });

it("keeps a drop whose image comes after something else was typed, or after Save was pressed", async () => {
  const save = vi.spyOn(researchFigureApi, "save").mockResolvedValue(board as never);
  await editing();
  await dragLegend();
  await entitle("New");
  await rest();
  // Asking for the new draft now would end the move on the server.
  expect(pending).toHaveLength(1);
  await act(async () => button("Save new layout revision")!.click());
  expect(save).not.toHaveBeenCalled();
  await act(async () => moves[0]!.done(answer("BBBB", { legendAt: [0.25, 0.75] })));
  expect(save).toHaveBeenCalledOnce();
  const saved = save.mock.calls[0]![1] as FigureSpec;
  expect([saved.title, saved.panels[0]!.legendAt]).toEqual(["New", [0.25, 0.75]]);
});

it("takes back a drop that is still on its way, and draws nothing for it", async () => {
  await editing();
  await entitle("New"); await rest();
  await act(async () => pending[1]!.done({ ...drawn("BBBB"), elements: movableParts }));
  const legend = await dragLegend();
  await key(legend, "z", { ctrlKey: true });
  await act(async () => moves[0]!.done(answer("CCCC", { legendAt: [0.25, 0.75] })));
  await rest();
  expect([image(), place(legend)[0], pending.length]).toEqual(["BBBB", 35, 2]);
  expect(button("Undo: title")).toBeDefined();
  // The next one is kept, and undone and redone by the keyboard.
  await dragLegend();
  await act(async () => moves[1]!.done(answer("DDDD", { legendAt: [0.25, 0.75] })));
  expect(button("Undo: legend of panel A")).toBeDefined();
  await key(legend, "z", { ctrlKey: true });
  expect(button("Redo: legend of panel A")).toBeDefined();
  await key(legend, "y", { ctrlKey: true });
  expect(button("Undo: legend of panel A")).toBeDefined();
});

it("drops what the arrow keys moved before anything else is pressed, and undo before that leaves it", async () => {
  await editing();
  const note = canvasButton("Annotation 1 of panel A"), legend = canvasButton("Legend of panel A");
  await act(async () => note.focus());
  await key(note, "ArrowRight");
  await key(note, "z", { ctrlKey: true });
  await settle();
  expect([moves.length, place(note)[0]]).toEqual([0, 35]);
  await key(note, "ArrowRight");
  await pointer(legend, "pointerdown", 0, 0);
  expect(moves.map((move) => move.part.kind)).toEqual(["note"]);
  await act(async () => note.blur());
  await settle();
  expect(moves).toHaveLength(1);
});

it("follows the finger that took the part, until it is lifted or taken away", async () => {
  await editing();
  const legend = canvasButton("Legend of panel A");
  await pointer(legend, "pointerdown", 100, 100);
  await pointer(legend, "pointermove", 400, 100, 2);
  expect(place(legend)[0]).toBe(35);
  await pointer(legend, "pointermove", 200, 100);
  await pointer(legend, "pointerup", 400, 100, 2);
  expect([moves.length, place(legend)[0]]).toEqual([0, 45]);
  await pointer(legend, "lostpointercapture", 200, 100);
  expect([moves.length, place(legend)[0]]).toEqual([0, 35]);
  // Nothing is held any more.
  await pointer(legend, "pointermove", 300, 100);
  expect(place(legend)[0]).toBe(35);
});

it("reads what the service answers, and nothing else", () => {
  expect(figureDraftSchema.parse(drawn("AAAA"))).toMatchObject({ width: 1400 });
  expect(figureDraftSchema.parse({ sequence: 3, superseded: true })).toEqual({ sequence: 3, superseded: true });
  expect(figureDraftSchema.safeParse({ ...drawn("AAAA"), elements: [{ ...parts[0], box: [0, 0, 1] }] }).success).toBe(false);
});
