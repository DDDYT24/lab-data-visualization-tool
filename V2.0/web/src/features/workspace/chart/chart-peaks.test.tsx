// @vitest-environment jsdom
import type { EChartsType } from "echarts";
import { NextIntlClientProvider } from "next-intl";
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";

import fixture from "../../../../../contracts/fixtures/v28-peaks-plan.json";
import { newChartSettings, type ChartSettings } from "@/domain/chart-settings";
import type { RenderPlan } from "@/domain/render-plan";
import { defaultPeakFit, type FittedPeak, type PeakFit } from "@/domain/research-charts";
import en from "@/messages/en.json";
import { ChartPeaks, drawnPeaks, PeakNumbers, PeakPlacer, withoutPeak, withPeak, type DrawnPeak } from "./chart-peaks";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const plan = fixture as unknown as RenderPlan;
const estimate = (value: number, text = `${value} ± 0.10`) => ({ estimate: value, se: 0.1, text });
const fitted = [12, 26].map((at): FittedPeak => ({ position: at, centre: estimate(at + 0.25), width: estimate(3), height: estimate(80), area: estimate(250), mixture: estimate(0.4), share: 0.5 }));
const peaks = drawnPeaks(fitted, plan)!;

let root: Root | undefined, container: HTMLDivElement;
async function show(node: ReactNode) {
  if (!root) { container = document.createElement("div"); document.body.append(container); root = createRoot(container); }
  await act(async () => root!.render(<NextIntlClientProvider locale="en" messages={en} timeZone="UTC">{node}</NextIntlClientProvider>));
}
afterEach(async () => { await act(async () => root?.unmount()); root = undefined; container?.remove(); });
const button = (name: string) => Array.from(container.querySelectorAll("button")).find((one) => (one.getAttribute("aria-label") ?? one.textContent) === name);
const press = (name: string) => act(async () => button(name)!.click());

it("gives a peak its number and the colour it is drawn in", () => {
  expect(peaks.map(({ name }) => name)).toEqual(["1", "2"]);
  expect(new Set(peaks.map(({ color }) => color)).size).toBe(2);
  expect(peaks.every(({ color }) => /^#[0-9a-f]{6}$/i.test(color!))).toBe(true);
});

it("adds a peak to those that were found, and takes out the one nearest to a place", () => {
  const found = defaultPeakFit;
  expect(withPeak(found, peaks, 20.1).positions).toEqual([12, 26, 20.1]);
  expect(withoutPeak(found, peaks, 25).positions).toEqual([12]);
  expect(withoutPeak({ ...found, positions: [12, 20, 26] }, peaks, 19).positions).toEqual([12, 26]);
  expect(found.positions).toBeNull();
});

describe("the list of peaks", () => {
  const change = vi.fn(), onPeek = vi.fn(), onHover = vi.fn(), onPart = vi.fn(), onPlacing = vi.fn();
  const list = (peakFit: PeakFit = defaultPeakFit, drawn: DrawnPeak[] = peaks, more = {}) => {
    [change, onPeek, onHover, onPart, onPlacing].forEach((one) => one.mockClear());
    const settings: ChartSettings = { ...newChartSettings(), peakFit };
    const props = { editor: { settings, change }, peaks: drawn, onPeek, onPlacing, hovered: null, onHover, onPart, ...more } as unknown as Parameters<typeof ChartPeaks>[0];
    return show(<ChartPeaks {...props} />);
  };
  const rows = () => Array.from(container.querySelectorAll("li"), (row) => row.textContent);

  it("names each peak with its centre and opens it", async () => {
    await list();
    expect(rows()).toEqual(["Peak 112.25", "Peak 226.25"]);
    await act(async () => container.querySelector<HTMLElement>('[data-part="peak:2"]')!.click());
    expect(onPart).toHaveBeenCalledWith({ kind: "peak", name: "2" });
  });

  it("takes a peak out at once, before the next fit is there", async () => {
    await list();
    await press("Remove peak 1");
    expect(change).toHaveBeenCalledWith({ peakFit: { ...defaultPeakFit, positions: [26] } }, true);
    await list({ ...defaultPeakFit, positions: [26] });
    expect(rows()).toEqual(["Peak 226.25"]);
    // The button that had the focus is gone.
    expect(document.activeElement).toBe(button(en.chartSettings.peak.add));
  });

  it("goes back to finding the peaks only when they were chosen", async () => {
    await list();
    expect(button("Find automatically")).toBeUndefined();
    await list({ ...defaultPeakFit, positions: [12] });
    await press("Find automatically");
    expect(change).toHaveBeenCalledWith({ peakFit: defaultPeakFit }, true);
  });

  it("says that there is none, and still lets one be added", async () => {
    await list(defaultPeakFit, []);
    expect(container.textContent).toContain(en.chartSettings.peak.none);
    await press(en.chartSettings.peak.add);
    expect(onPlacing).toHaveBeenCalledWith(true);
  });

  it("says when the data gave a straight line where a curve was asked for", async () => {
    const said = () => container.querySelector('[role="status"]')?.textContent;
    await list({ ...defaultPeakFit, baseline: "curve" }, peaks, { straight: true });
    expect(said()).toBe(en.chartSettings.peak.straight);
    await list({ ...defaultPeakFit, baseline: "curve" });
    expect(said()).toBeUndefined();
    await list({ ...defaultPeakFit, baseline: "line" }, peaks, { straight: true });
    expect(said()).toBeUndefined();
  });

  it("takes a range when its field is left, and never one that ends before it begins", async () => {
    const field = (index: number) => container.querySelectorAll("input")[index]!;
    const write = (index: number, text: string) => act(async () => {
      field(index).focus();
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(field(index), text);
      field(index).dispatchEvent(new Event("input", { bubbles: true }));
    });
    const leave = (index: number) => act(async () => field(index).blur());
    await list();
    await write(0, "10");
    expect(change).not.toHaveBeenCalled();
    await leave(0);
    expect(change).toHaveBeenCalledExactlyOnceWith({ peakFit: { ...defaultPeakFit, low: 10 } }, true);
    await list({ ...defaultPeakFit, low: 10, high: 30 });
    for (const wrong of ["5", "10", "x"]) {
      await write(1, wrong); await leave(1);
      expect(container.textContent).toContain(en.chartSettings.peak.badRange);
    }
    expect(change).not.toHaveBeenCalled();
    await write(1, ""); await leave(1);
    expect(change).toHaveBeenCalledExactlyOnceWith({ peakFit: { ...defaultPeakFit, low: 10 } }, true);
  });

  it("shows an option that is pointed at and takes the one that is pressed", async () => {
    await list();
    await act(async () => button("Gaussian")!.dispatchEvent(new PointerEvent("pointerover", { bubbles: true, pointerType: "mouse" })));
    expect(onPeek).toHaveBeenLastCalledWith({ ...defaultPeakFit, shape: "gaussian" });
    expect(change).not.toHaveBeenCalled();
    await press("Gaussian");
    expect(change).toHaveBeenCalledWith({ peakFit: { ...defaultPeakFit, shape: "gaussian" } }, true);
  });
});

it("gives the mixture of a peak only for the shape that has one", async () => {
  const numbers = (shape: PeakFit["shape"]) => show(<PeakNumbers {...{ editor: { settings: newChartSettings(), change: vi.fn() }, peaks, drawn: { peakFit: { shape, baseline: "line" } } } as unknown as Parameters<typeof PeakNumbers>[0]} name="2" />);
  await numbers("pseudo_voigt");
  expect(Array.from(container.querySelectorAll("td"), (cell) => cell.textContent)).toEqual(["26.25 ± 0.10", "3 ± 0.10", "80 ± 0.10", "250 ± 0.10", "50.0 %", "0.4 ± 0.10"]);
  await numbers("gaussian");
  expect(container.querySelectorAll("td")).toHaveLength(5);
});

describe("placing a peak", () => {
  // 400 pixels of plot from 0 to 40, 60 from the left; the curve ends where the plan says.
  const chart = { isDisposed: () => false, getOption: () => ({ grid: [{ left: 60, right: 40, top: 20, bottom: 30 }] }), getWidth: () => 500, getHeight: () => 300,
    convertFromPixel: (_: unknown, [x]: [number, number]) => [(x - 60) / 10, 0], on: vi.fn(), off: vi.fn() } as unknown as EChartsType;
  const onPlace = vi.fn(), onCancel = vi.fn();
  const slider = () => container.querySelector<HTMLElement>('[role="slider"]')!;
  const key = (name: string, shiftKey = false) => act(async () => { slider().dispatchEvent(new KeyboardEvent("keydown", { key: name, shiftKey, bubbles: true, cancelable: true })); });
  const start = async () => { onPlace.mockClear(); onCancel.mockClear(); await show(<PeakPlacer chart={chart} plan={plan} onPlace={onPlace} onCancel={onCancel} />); };

  it("has the focus at once and is moved and taken by the keyboard", async () => {
    await start();
    expect(document.activeElement).toBe(slider());
    expect(slider().getAttribute("aria-valuetext")).toBe("20.0");
    await key("ArrowRight"); await key("ArrowRight", true);
    expect(slider().getAttribute("aria-valuetext")).toBe("22.9");
    await key("Enter");
    expect(onPlace).toHaveBeenCalledWith(22.9);
    await key("Escape");
    expect(onCancel).toHaveBeenCalledOnce();
  });

  it("stays, takes nothing and leaves the focus alone while another setting is drawn", async () => {
    await start();
    const title = document.createElement("input"); document.body.append(title); title.focus();
    const drawn = (ready: boolean) => show(<PeakPlacer chart={chart} plan={plan} ready={ready} onPlace={onPlace} onCancel={onCancel} />);
    await drawn(false);
    await key("Enter");
    expect(onPlace).not.toHaveBeenCalled();
    await drawn(true);
    expect(document.activeElement).toBe(title);
    await key("Enter");
    expect(onPlace).toHaveBeenCalledOnce();
    title.remove();
  });

  it("takes the place of a click, as exact as a pixel and never beyond the data", async () => {
    await start();
    const click = (clientX: number) => act(async () => { slider().dispatchEvent(new MouseEvent("click", { bubbles: true, clientX })); });
    await click(123);
    expect(onPlace).toHaveBeenLastCalledWith(12.3);
    const ends = plan.panels[0]!.marks.find(({ id }) => id === "fit:total") as unknown as { x: number[] };
    await click(-500);
    expect(onPlace).toHaveBeenLastCalledWith(ends.x[0]);
    await click(5000);
    expect(onPlace).toHaveBeenLastCalledWith(ends.x.at(-1));
  });
});
