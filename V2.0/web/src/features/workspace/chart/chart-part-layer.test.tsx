// @vitest-environment jsdom
import type { EChartsType } from "echarts";
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it } from "vitest";

import type { RenderPlan } from "@/domain/render-plan";
import en from "@/messages/en.json";

import { ChartPartLayer } from "./chart-part-layer";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

it("waits for the next drawing when its own has been taken down", async () => {
  // ECharts gives no canvas once a chart is disposed.
  const disposed = { isDisposed: () => true, getZr: () => null, on: () => undefined, off: () => undefined } as unknown as EChartsType;
  const container = document.createElement("div"); const root = createRoot(container);
  await act(async () => root.render(<NextIntlClientProvider locale="en" messages={en} timeZone="UTC">
    <ChartPartLayer chart={disposed} plan={{ panels: [] } as unknown as RenderPlan} groups={[]} levels={[]} part={null} hovered={null}
      onHover={() => undefined} onPart={() => undefined} tracing={{ chosen: null, point: () => undefined, pick: () => undefined } as never} />
  </NextIntlClientProvider>));
  expect(container.querySelector('[role="group"]')?.childElementCount).toBe(0);
  await act(async () => root.unmount());
});
