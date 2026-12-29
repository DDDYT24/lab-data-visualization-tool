// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import messages from "@/messages/en.json";
import { ChartTypeStrip } from "./chart-type-strip";
import type { ChartTypeKey } from "./chart-types";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const TILE = 104;
let host: HTMLDivElement, root: Root;

beforeEach(() => {
  // Tiles side by side in a strip that shows three of them; the strip itself stands 400 px from the left of its page.
  vi.spyOn(HTMLElement.prototype, "offsetLeft", "get").mockImplementation(function (this: HTMLElement) {
    return this.tagName === "BUTTON" ? TILE * Array.from(this.parentElement!.children).indexOf(this) : 400;
  });
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(96);
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(3 * TILE);
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
});
afterEach(async () => { await act(async () => root.unmount()); host.remove(); vi.restoreAllMocks(); });

const show = (order: ChartTypeKey[], chosen: ChartTypeKey) => act(async () => root.render(
  <NextIntlClientProvider locale="en" messages={messages} timeZone="UTC">
    <ChartTypeStrip types={order.map((key) => ({ key, lacks: null }))} chosen={chosen} />
  </NextIntlClientProvider>));
const strip = () => host.querySelector<HTMLElement>('[data-testid="chart-types"]')!;

it("keeps the chosen type in view when it is chosen elsewhere and when the order changes", async () => {
  await show(["grouped_strip", "violin", "bar_points", "box_points", "xy"], "grouped_strip");
  expect(strip().scrollLeft).toBe(0);
  await show(["grouped_strip", "violin", "bar_points", "box_points", "xy"], "xy");
  expect(strip().scrollLeft).toBe(4 * TILE - 8);
  // The table is read: the type that suits it goes first, chosen as before.
  await show(["xy", "grouped_strip", "violin", "bar_points", "box_points"], "xy");
  expect(strip().scrollLeft).toBeLessThanOrEqual(0);
});
