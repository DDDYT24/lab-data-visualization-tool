import type { RenderPlan } from "@/domain/render-plan";

import { buildPlanOption, planText } from "./render-plan-option";

/** What the picture is drawn at. It is shown smaller, so that lines and points become finer. */
const WIDTH = 220, HEIGHT = 132, EDGE = 8;
/** What says something in words, which nobody could read. */
const WORDS = /^(?:notes|conditions)-|^selection$/;

type Drawn = ReturnType<typeof buildPlanOption>;

/** The marks and axes of a plan, as the figure draws them, without its words. */
export function pictureOption(plan: RenderPlan) {
  const { series, xAxis, yAxis, grid, visualMap, ...drawn } = buildPlanOption({ plan, text: planText(false), width: WIDTH });
  const bare = <T extends object>(axis: T) => ({ ...axis, name: "", axisTick: { show: false }, axisLabel: { show: false }, splitLine: { show: false } });
  return {
    ...drawn, title: { show: false }, legend: { show: false }, tooltip: { show: false }, dataZoom: [],
    // Several panels keep the places the figure gives them.
    grid: grid.length === 1 ? [{ left: EDGE, right: EDGE, top: EDGE, bottom: EDGE }] : grid,
    xAxis: xAxis.map(bare), yAxis: yAxis.map(bare), visualMap: visualMap.map((map) => ({ ...map, show: false })),
    // Drawn in one go: a picture is taken right after.
    series: (series as { id?: string }[]).filter(({ id }) => !WORDS.test(id ?? "")).map((item) => ({ ...item, silent: true, progressive: 0 })),
  } as unknown as Drawn;
}

/** A still, small picture of a plan, as the address of an image. */
export async function planPicture(plan: RenderPlan): Promise<string> {
  const { init } = await import("echarts");
  const chart = init(document.createElement("div"), null, { renderer: "canvas", width: WIDTH, height: HEIGHT, devicePixelRatio: 2 });
  try {
    chart.setOption(pictureOption(plan) as never);
    return chart.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: "#ffffff" });
  } finally {
    chart.dispose();
  }
}
