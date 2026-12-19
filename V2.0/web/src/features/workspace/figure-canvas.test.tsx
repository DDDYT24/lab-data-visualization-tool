// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { figureDraftSchema, type FigurePart } from "@/domain/research-figure-board";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { LabVizApiError } from "@/lib/api/labviz-api";
import en from "@/messages/en.json";
import { ResearchFigureWorkspace } from "./research-figure-workspace";

vi.mock("./research-figure-inspector", () => ({ ResearchFigureInspector: () => null }));

const chartId = "a".repeat(32);
const part = (kind: FigurePart["kind"], panel: string | null = "A", note: number | null = null): FigurePart => ({ kind, panel, note, box: [0.1, 0.1, 0.5, 0.01] });
const parts = [part("title", null), part("panel"), part("panelTitle"), part("panelLabel"), part("xAxis"), part("yAxis"), part("legend"), part("note", "A", 0), part("note", "A", 1)];
const board = { id: "board", createdAt: "", composed: true, panels: [], artifactState: "ready" as const, spec: {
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
  vi.spyOn(researchFigureApi, "sources").mockResolvedValue({ charts: [{ id: chartId, revisionId: "r", createdAt: "", legacy: false, spec: { kind: "xy", title: "" } }] });
  vi.spyOn(researchChartApi, "plan").mockRejectedValue(new Error("no plan"));
  vi.spyOn(researchFigureApi, "draft").mockImplementation((_, __, sequence, spec, signal) => new Promise((done, fail) => {
    pending.push({ sequence, spec: JSON.parse(spec), signal: signal!, done: done as never, fail });
  }));
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  await act(async () => root.render(<QueryClientProvider client={new QueryClient()}><NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
    <ResearchFigureWorkspace projectId="project" currentRevision="r" refreshKey={0} /></NextIntlClientProvider></QueryClientProvider>));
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
  ["Legend of panel A", "Selected panel A"],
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

it("reads what the service answers, and nothing else", () => {
  expect(figureDraftSchema.parse(drawn("AAAA"))).toMatchObject({ width: 1400 });
  expect(figureDraftSchema.parse({ sequence: 3, superseded: true })).toEqual({ sequence: 3, superseded: true });
  expect(figureDraftSchema.safeParse({ ...drawn("AAAA"), elements: [{ ...parts[0], box: [0, 0, 1] }] }).success).toBe(false);
});
