"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Box, ButtonBase } from "@mui/material";
import { keyframes } from "@emotion/react";
import type { EChartsType } from "echarts";
import { useTranslations } from "next-intl";

import { labelText } from "@/components/common/label-markup";
import { axisPosition, onScreen, type RenderPlan, type RenderPlanPanel } from "@/domain/render-plan";
import { spring, still } from "@/components/common/styles";
import { paperAccent } from "@/theme/theme";
import { chartParts, partKey, samePart, type ChartPart, type ChartParts, type Drawn, type DrawnPart, type Placed } from "./chart-parts";
import { TracedPoints } from "./traced-points";
import type { ChartTracing } from "./use-chart-trace";

const appear = keyframes({ from: { opacity: 0, transform: "scale(.97)" } });

let ruler: CanvasRenderingContext2D | null = null;
function textWidth(text: string, size: number) {
  ruler ??= document.createElement("canvas").getContext("2d");
  if (!ruler) return text.length * size;
  ruler.font = `${size}px sans-serif`;
  return Math.max(...labelText(text).split("\n").map((line) => ruler!.measureText(line).width));
}

/** Where the preview has drawn the plan now, zoom included. */
function placedNow(chart: EChartsType, plan: RenderPlan): Placed {
  const [panel] = plan.panels as [RenderPlanPanel];
  const [x, y] = onScreen(panel, panel.axes.x, panel.axes.y);
  const ends = (axis: typeof x) => axis.domain.map((value) => axisPosition(axis.scale, value)) as [number, number];
  const [x0, x1] = ends(x), [y0, y1] = ends(y);
  const from = chart.convertToPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [x0, y0]), to = chart.convertToPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [x1, y1]);
  const width = chart.getWidth(), height = chart.getHeight();
  const [grid] = chart.getOption().grid as { left: number; right: number; top: number; bottom: number }[];
  return {
    width, height, textWidth,
    plot: { left: grid!.left, top: grid!.top, right: width - grid!.right, bottom: height - grid!.bottom },
    pixel: (...place) => {
      const [px, py] = onScreen(panel, ...place);
      return [from[0]! + (px - x0) / (x1 - x0) * (to[0]! - from[0]!), from[1]! + (py - y0) / (y1 - y0) * (to[1]! - from[1]!)];
    },
  };
}

const union = ({ boxes }: DrawnPart) => {
  const left = Math.min(...boxes.map((box) => box.left)), top = Math.min(...boxes.map((box) => box.top));
  return { left, top, width: Math.max(...boxes.map((box) => box.left + box.width)) - left, height: Math.max(...boxes.map((box) => box.top + box.height)) - top };
};

/**
 * The parts of the drawn figure, over it: the pointer finds them through the canvas, whose own
 * hovering stays; for the keyboard and a screen reader each is a button. The part that is pointed
 * at, focused or open is outlined. Of a part with several marks, the one that was chosen stands out.
 */
export function ChartPartLayer({ chart, plan, groups, levels, part, hovered, onHover, onPart, tracing }: {
  chart: EChartsType; plan: RenderPlan; groups: (string | null)[]; levels: string[];
  part: ChartPart | null; hovered: ChartPart | null;
  onHover: (part: ChartPart | null) => void; onPart: (part: ChartPart | null, mark?: Drawn | null) => void;
  tracing: ChartTracing;
}) {
  const t = useTranslations("chartSettings");
  const [drawn, setDrawn] = useState<ChartParts | null>(null);
  const [focused, setFocused] = useState<ChartPart | null>(null);
  const now = useRef({ drawn, hovered, onHover, onPart, tracing });
  useEffect(() => { now.current = { drawn, hovered, onHover, onPart, tracing }; });

  useEffect(() => {
    let last = "";
    // The canvas also finishes after each hovered point, when nothing has moved.
    const measure = () => {
      if (chart.isDisposed()) return;
      const placed = placedNow(chart, plan);
      const key = JSON.stringify([placed.width, placed.height, placed.plot, placed.pixel(0, 0), placed.pixel(1, 1)]);
      if (key !== last) { last = key; setDrawn(chartParts(plan, { groups, levels }, placed)); }
    };
    measure();
    chart.on("finished", measure);
    return () => { if (!chart.isDisposed()) chart.off("finished", measure); };
  }, [chart, plan, groups, levels]);

  useEffect(() => {
    // Hidden before this runs, the drawing has been taken down; shown again, it gives another chart.
    if (chart.isDisposed()) return;
    const canvas = chart.getZr();
    const under = ({ offsetX, offsetY }: { offsetX: number; offsetY: number }) => now.current.drawn?.at(offsetX, offsetY);
    const move = (event: { offsetX: number; offsetY: number }) => {
      const found = under(event) ?? null;
      if (found) canvas.setCursorStyle("pointer");
      if (!samePart(found, now.current.hovered)) now.current.onHover(found);
      now.current.tracing.point(now.current.drawn?.pointAt(event.offsetX, event.offsetY) ?? null);
    };
    const leave = () => { now.current.onHover(null); now.current.tracing.point(null); };
    const click = (event: { offsetX: number; offsetY: number }) => {
      const found = under(event), { drawn: shown, tracing: traces } = now.current;
      if (found === undefined) return;
      now.current.onPart(found, found && shown!.markAt(found, event.offsetX, event.offsetY));
      traces.pick(shown!.pointAt(event.offsetX, event.offsetY));
    };
    canvas.on("mousemove", move); canvas.on("globalout", leave); canvas.on("click", click);
    return () => { if (chart.isDisposed()) return; canvas.off("mousemove", move); canvas.off("globalout", leave); canvas.off("click", click); };
  }, [chart]);

  const of = tracing.chosen;
  /** Whether a box is of another mark than the chosen one. */
  const beside = (box: DrawnPart["boxes"][number]) => !!of && !!box.of && !(of.marks.includes(box.of.mark) && of.index === box.of.index);
  const outlined = useMemo(() => (drawn?.parts ?? []).filter((item) => [part, hovered, focused].some((one) => samePart(one, item.part))), [drawn, part, hovered, focused]);
  return <Box role="group" aria-label={t("parts")} sx={{ position: "absolute", inset: 0, overflow: "hidden", pointerEvents: "none" }}>
    {outlined.map((item) => item.boxes.map((box, index) => <Box key={`${partKey(item.part)}:${index}`} aria-hidden style={box}
      sx={{ position: "absolute", borderRadius: 1, border: "1.5px solid", borderColor: paperAccent, opacity: (samePart(item.part, part) && !beside(box)) || samePart(item.part, focused) ? 0.9 : samePart(item.part, part) ? 0.2 : 0.4,
        // Light enough to read the marks through it.
        backgroundColor: "rgba(21, 101, 192, 0.04)", transition: "opacity 150ms", animation: `${appear} 200ms ${spring}`, ...still,
        // A title that is not there yet is asked for in its place.
        ...(item.part.kind === "title" && !plan.panels[0]!.title && { opacity: 0.9, display: "grid", placeItems: "center", fontSize: 13, color: paperAccent, "&::after": { content: JSON.stringify(t("addTitle")) } }) }} />))}
    {drawn?.parts.map((item) => <ButtonBase key={partKey(item.part)} disableRipple style={union(item)} aria-pressed={samePart(item.part, part)}
      aria-label={"name" in item.part ? t(`partNamed.${item.part.kind}`, { name: labelText(item.part.name) }) : t(`part.${item.part.kind}`)}
      onClick={() => onPart(item.part)}
      onFocus={(event) => { if (event.target.matches(":focus-visible")) setFocused(item.part); }} onBlur={() => setFocused(null)}
      sx={{ position: "absolute" }} />)}
    {drawn && <TracedPoints drawn={drawn} tracing={tracing} />}
  </Box>;
}
