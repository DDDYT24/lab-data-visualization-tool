// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { researchChartApi } from "@/lib/api/research-chart-api";
import { drawnChart } from "./drawn-chart-fixture";
import { useChartDraft } from "./use-chart-draft";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
type Asked = { sequence: number; part: string; title: string; signal: AbortSignal; answer: (value: unknown) => Promise<void>; fail: (error: unknown) => Promise<void> };
let root: Root;
let asked: Asked[];
let draft: ReturnType<typeof useChartDraft>;
const onData = vi.fn();
const cancel = vi.fn(async (...args: unknown[]) => { void args; return { status: "cancelled" as const }; });
const input = (title: string) => JSON.stringify({ spec: { title }, revisionId: "r" });

function Editor({ value, live = true }: { value: string | null; live?: boolean }) {
  const state = useChartDraft("p", value, live, onData);
  React.useEffect(() => { draft = state; });
  return null;
}
const show = (title: string | null, live = true) => act(async () => root.render(<Editor value={title === null ? null : input(title)} live={live} />));
const wait = (time: number) => act(async () => { await vi.advanceTimersByTimeAsync(time); });
const title = () => (draft.view?.chart.spec as { title: string } | undefined)?.title;

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
  asked = []; onData.mockClear(); cancel.mockClear();
  root = createRoot(document.createElement("div"));
  vi.spyOn(researchChartApi, "cancelDraft").mockImplementation(cancel);
  vi.spyOn(researchChartApi, "draft").mockImplementation((_project, _session, sequence, part, body, signal) => new Promise((resolve, reject) => {
    asked.push({ sequence, part, title: JSON.parse(body).spec.title, signal: signal!,
      answer: (value) => act(async () => resolve(value as never)), fail: (error) => act(async () => reject(error)) });
  }));
});
afterEach(async () => { await act(async () => root.unmount()); vi.useRealTimers(); vi.restoreAllMocks(); });

it("draws one change at once and changes that follow each other when they rest", async () => {
  await show("a"); await wait(0);
  expect(asked.map((item) => item.title)).toEqual(["a"]);
  await wait(500);
  for (const text of ["b", "bc", "bcd"]) { await show(text); await wait(50); }
  expect(asked.map((item) => item.title)).toEqual(["a", "b"]);
  await wait(150);
  expect(asked.map((item) => item.title)).toEqual(["a", "b", "bcd"]);
  expect(asked.map((item) => item.sequence)).toEqual([1, 2, 3]);
});

it("takes the newest answer only, however late an older one comes", async () => {
  await show("old"); await wait(500);
  await show("new"); await wait(0);
  expect(asked[0]!.signal.aborted).toBe(true);
  await asked[1]!.answer(drawnChart(input("new")));
  await asked[0]!.answer(drawnChart(input("old")));
  expect(title()).toBe("new");
  expect(draft).toMatchObject({ current: true, drawing: false, pending: false, error: null });
});

it("keeps the last drawing while the next is drawn", async () => {
  await show("a"); await wait(0); await asked[0]!.answer(drawnChart(input("a")));
  await wait(500); await show("b"); await wait(0);
  expect(title()).toBe("a");
  expect(draft).toMatchObject({ current: false, drawing: true });
});

it("shows the drawing first and asks for the comparison with the same number", async () => {
  await show("a"); await wait(0);
  await asked[0]!.answer(drawnChart(input("a"), { pending: true, hash: "drawing" }));
  expect(draft).toMatchObject({ current: true, pending: true, drawing: false, compared: null });
  expect(asked[1]).toMatchObject({ part: "results", sequence: 1 });
  await asked[1]!.answer(drawnChart(input("a"), { hash: "compared" }));
  expect(draft.pending).toBe(false);
  expect(draft.compared?.plan.planHash).toBe("compared");
});

it("keeps the last drawing on a refusal, and tells what the settings can name", async () => {
  await show("a"); await wait(0); await asked[0]!.answer(drawnChart(input("a")));
  await wait(500); await show("b"); await wait(0);
  const refusal = { code: "table-value", message: "Not a number", params: { cell: "B3" } };
  const data = { mapping: { group: "group" }, groups: ["WT"], levels: [] };
  await asked[1]!.answer({ superseded: false, sequence: 2, refusal, data });
  expect(title()).toBe("a");
  expect(draft).toMatchObject({ error: refusal, current: false, drawing: false });
  expect(onData).toHaveBeenLastCalledWith(data);
  // The refusal was of that input, not of the next one.
  await wait(500); await show("c");
  expect(draft.error).toBeNull();
});

it("tries a failed request again when asked to", async () => {
  await show("a"); await wait(0); await asked[0]!.fail(new Error("offline"));
  expect(draft.error).toEqual(new Error("offline"));
  await act(async () => draft.redraw()); await wait(500);
  await asked[1]!.answer(drawnChart(input("a")));
  expect(draft).toMatchObject({ error: null, current: true });
});

it("draws a large table only when asked to", async () => {
  await show("a", false); await wait(1000);
  expect(asked).toEqual([]);
  await act(async () => draft.redraw()); await wait(500);
  expect(asked.map((item) => item.title)).toEqual(["a"]);
  await asked[0]!.answer(drawnChart(input("a")));
  await show("b", false); await wait(1000);
  expect(asked).toHaveLength(1);
  expect(draft).toMatchObject({ current: false, drawing: false });
});

it("ends a draft that is on its way on the server when the editor is left or closed", async () => {
  await show("a"); await wait(0); await show(null);
  expect(cancel).toHaveBeenCalledExactlyOnceWith("p", expect.any(String), 1);
  await wait(500); await show("b"); await wait(0);
  await act(async () => { window.dispatchEvent(new Event("pagehide")); });
  expect(cancel).toHaveBeenLastCalledWith("p", expect.any(String), 2);
  await wait(500); await show("c"); await wait(0);
  await act(async () => root.unmount());
  expect(cancel).toHaveBeenLastCalledWith("p", expect.any(String), 3);
  root = createRoot(document.createElement("div"));
});

it("neither ends nor repeats a draft that was answered", async () => {
  await show("a"); await wait(0); await asked[0]!.answer(drawnChart(input("a")));
  await show(null); await wait(500); await show("a"); await wait(500);
  expect(cancel).not.toHaveBeenCalled();
  expect(asked).toHaveLength(1);
  expect(draft.current).toBe(true);
});

it("does not wait for a comparison that nobody asks for any more", async () => {
  await show("a"); await wait(0);
  await asked[0]!.answer(drawnChart(input("a"), { pending: true }));
  await show("a", false);
  expect(draft).toMatchObject({ current: false, pending: false, drawing: false });
  await act(async () => draft.redraw()); await wait(200);
  expect(asked.at(-1)).toMatchObject({ part: "plan", title: "a" });
});

it("does not take an older drawing for that of its input once other data were read", async () => {
  const data = { mapping: {}, groups: ["WT"], levels: [] };
  await show("a"); await wait(0); await asked[0]!.answer(drawnChart(input("a")));
  await wait(500); await show("b"); await wait(0);
  await asked[1]!.answer({ superseded: false, sequence: 2, refusal: { code: "table-value", message: "Not a number", params: {} }, data });
  await wait(500); await show("a");
  expect(title()).toBe("a");
  expect(draft).toMatchObject({ current: false, drawing: true });
  await wait(200); await asked[2]!.answer(drawnChart(input("a")));
  expect(draft.current).toBe(true);
});
