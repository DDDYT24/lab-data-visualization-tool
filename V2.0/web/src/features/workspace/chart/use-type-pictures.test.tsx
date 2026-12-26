// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import type { LayerKind } from "@/domain/capabilities";
import type { RenderPlan } from "@/domain/render-plan";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { drawnChart } from "./drawn-chart-fixture";
import { useTypePictures, type TypeAnswers } from "./use-type-pictures";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
type Asked = { sequence: number; title: string; signal: AbortSignal; answer: (value: unknown) => Promise<void>; fail: () => Promise<void> };
type Props = Omit<Parameters<typeof useTypePictures>[0], "projectId">;
let root: Root;
let asked: Asked[];
let answers: TypeAnswers;
const cancel = vi.fn(async (...args: unknown[]) => { void args; return { status: "cancelled" as const }; });
const input = (title: string) => JSON.stringify({ spec: { title }, revisionId: "r" });
const KINDS: LayerKind[] = ["grouped_strip", "violin", "bar_points"];
/** What each of three types is asked for, for one state of table and settings. */
const all = (state: string) => Object.fromEntries(KINDS.map((kind) => [kind, input(`${kind} ${state}`)]));

function Strip(props: Props) {
  const found = useTypePictures({ projectId: "p", ...props });
  React.useEffect(() => { answers = found; });
  return null;
}
const show = (props: Partial<Props> = {}) => act(async () => root.render(<Strip wanted={all("one")} order={KINDS} idle drawn={null} {...props} />));
const wait = (time: number) => act(async () => { await vi.advanceTimersByTimeAsync(time); });
const reply = (at: number) => asked[at]!.answer(drawnChart(input(asked[at]!.title)));
const titles = () => asked.map(({ title }) => title);

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  asked = []; answers = {}; cancel.mockClear();
  root = createRoot(document.createElement("div"));
  vi.spyOn(researchChartApi, "cancelDraft").mockImplementation(cancel);
  vi.spyOn(researchChartApi, "idleDraft").mockImplementation((_project, _session, sequence, body, signal) => new Promise((resolve, reject) => {
    asked.push({ sequence, title: JSON.parse(body).spec.title, signal,
      answer: (value) => act(async () => resolve(value as never)), fail: () => act(async () => reject(new Error("gone"))) });
  }));
});
afterEach(async () => { await act(async () => root.unmount()); vi.useRealTimers(); vi.restoreAllMocks(); });

it("asks for one at a time, in order, after a rest, and keeps them while nothing changes", async () => {
  await show(); await wait(200);
  expect(asked).toHaveLength(0);
  await wait(100);
  expect(titles()).toEqual(["grouped_strip one"]);
  await wait(5000);
  expect(asked).toHaveLength(1);
  await reply(0); await wait(0);
  expect(titles()).toEqual(["grouped_strip one", "violin one"]);
  await reply(1); await wait(0); await reply(2); await wait(0);
  expect(answers.bar_points?.plan?.planHash).toBe("of:bar_points one");
  await show(); await show({ idle: false }); await show(); await wait(5000);
  expect(asked).toHaveLength(3);
});

it("asks nothing while the user waits for something, and gives up the one on its way", async () => {
  await show({ idle: false }); await wait(5000);
  expect(asked).toHaveLength(0);
  await show(); await wait(300);
  await show({ idle: false });
  expect(asked[0]!.signal.aborted).toBe(true);
  expect(cancel).toHaveBeenCalledWith("p", expect.any(String), 1);
  await reply(0); await wait(5000);
  expect(answers).toEqual({});
  expect(asked).toHaveLength(1);
  await show(); await wait(300);
  expect(titles()).toEqual(["grouped_strip one", "grouped_strip one"]);
  expect(asked[1]!.sequence).toBe(2);
});

it("drops an answer to a table that has changed and draws the new one", async () => {
  await show(); await wait(300);
  await show({ wanted: all("two") });
  expect(asked[0]!.signal.aborted).toBe(true);
  await reply(0);
  expect(answers).toEqual({});
  await wait(200);
  expect(asked).toHaveLength(1);
  await wait(100);
  expect(titles().at(-1)).toBe("grouped_strip two");
  await reply(1);
  expect(answers.grouped_strip).toMatchObject({ of: input("grouped_strip two") });
});

it("asks for the one pointed at first, and not for the figure that is drawn already", async () => {
  const plan = { planHash: "figure" } as RenderPlan;
  await show({ order: ["bar_points", ...KINDS], drawn: { kind: "grouped_strip", plan } }); await wait(300);
  await reply(0); await wait(0); await reply(1); await wait(5000);
  expect(titles()).toEqual(["bar_points one", "violin one"]);
  expect(answers.grouped_strip?.plan).toBe(plan);
});

it("comes back later when the server had other work, and never after a refusal", async () => {
  await show(); await wait(300);
  await asked[0]!.answer({ superseded: true, sequence: 1 }); await wait(900);
  expect(asked).toHaveLength(1);
  await wait(200);
  expect(titles()).toEqual(["grouped_strip one", "grouped_strip one"]);
  await asked[1]!.answer({ superseded: false, sequence: 2, data: null, refusal: { code: "chart-density-small", message: "", params: {} } }); await wait(0);
  await asked[2]!.fail(); await wait(0); await reply(3); await wait(5000);
  expect(titles().slice(2)).toEqual(["violin one", "bar_points one"]);
  expect(answers.grouped_strip).toMatchObject({ plan: null, refusal: { code: "chart-density-small" } });
  expect(answers.violin).toEqual({ of: input("violin one"), plan: null, failed: true });
});

it("asks again for one that failed after a while, for as long as it fails and is looked at", async () => {
  await show(); await wait(300);
  await asked[0]!.fail(); await wait(0);
  // The types after it do not wait for it.
  await reply(1); await wait(0); await reply(2); await wait(9000);
  expect(asked).toHaveLength(3);
  await wait(1500); await wait(300);
  expect(titles().slice(3)).toEqual(["grouped_strip one"]);
  await asked[3]!.fail(); await wait(9000);
  expect(asked).toHaveLength(4);
  await show({ idle: false }); await wait(20_000);
  expect(asked).toHaveLength(4);
  await show(); await wait(10_500); await wait(300);
  expect(asked).toHaveLength(5);
  await reply(4); await wait(30_000);
  expect(answers.grouped_strip?.plan).not.toBeNull();
  expect(asked).toHaveLength(5);
});

it("does not ask again for settings no chart can have", async () => {
  vi.mocked(researchChartApi.idleDraft).mockRejectedValue(new LabVizApiError("invalid", 422));
  await show({ order: ["violin"] }); await wait(60_000);
  expect(researchChartApi.idleDraft).toHaveBeenCalledTimes(1);
});

it("ends the one on its way when the screen is left", async () => {
  await show(); await wait(300);
  await act(async () => root.render(null));
  expect(asked[0]!.signal.aborted).toBe(true);
  expect(cancel).toHaveBeenCalledTimes(1);
});
