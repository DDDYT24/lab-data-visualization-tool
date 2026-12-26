"use client";

import { useEffect, useId, useMemo, useState, type KeyboardEvent } from "react";
import { keyframes } from "@emotion/react";
import { Box, ButtonBase } from "@mui/material";
import { useTranslations } from "next-intl";
import { useStore } from "zustand";

import { labelText } from "@/components/common/label-markup";
import { still, unseen } from "@/components/common/styles";
import { formatNumber } from "@/domain/methods-sentence";
import { cellName } from "@/domain/table-draft";
import { paperAccent } from "@/theme/theme";
import type { ChartParts } from "./chart-parts";
import type { ChartTracing } from "./use-chart-trace";

const appear = keyframes({ from: { opacity: 0 } });
const RING = 8;
const ring = ([x, y]: [number, number], r: number) => `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
const STEPS: Record<string, number> = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1, PageDown: 10, PageUp: -10, Home: -Infinity, End: Infinity };

/**
 * A ring round each point whose cell is chosen in the table, and round the one that is clicked or
 * pointed at. For the keyboard the points are one stop: the arrow keys go from point to point,
 * Enter goes on to the cell in the table, Escape lets go.
 */
export function TracedPoints({ drawn, tracing }: { drawn: ChartParts; tracing: ChartTracing }) {
  const t = useTranslations("chartTrace");
  const { store, idsIn, knows, cell, pick, point } = tracing;
  // Of a mean or a bracket the figure outlines the mark itself: rings round all its points would hide them.
  const picked = useStore(store, (state) => state.picked?.by === "result" ? null : state.picked);
  const pointed = useStore(store, (state) => state.pointed);
  const points = useMemo(() => knows ? drawn.points() : [], [drawn, knows]);
  const keys = useId();
  const [at, setAt] = useState(0);
  const [focused, setFocused] = useState(false);
  const wanted = new Set(idsIn(picked?.cells)), near = new Set(idsIn(pointed));
  const chosen = points.filter(({ id }) => wanted.has(id));
  const hovered = points.filter(({ id }) => near.has(id) && !wanted.has(id));
  // The keys go on from what is marked already, so that never a second point is.
  const here = points.findIndex(({ id }) => wanted.has(id));
  const index = Math.min(here >= 0 ? here : at, points.length - 1);
  // Pointing ends with what was pointed at.
  useEffect(() => () => store.setState({ pointed: null }), [store]);
  if (!points.length) return null;

  function onKeyDown(event: KeyboardEvent) {
    const step = STEPS[event.key];
    if (step !== undefined) {
      const next = Math.min(points.length - 1, Math.max(0, index + step));
      setAt(next); pick(points[next]!.id); point(points[next]!.id);
    } else if (event.key === "Enter" || event.key === " ") pick(points[index]!.id, true);
    else if (event.key === "Escape") { setAt(index); pick(null); point(points[index]!.id); }
    else return;
    event.preventDefault();
  }
  const { id, part, value } = points[index]!;
  const place = cell(id);
  return <>
    <Box component="svg" aria-hidden data-testid="traced-points" data-count={chosen.length} sx={{ position: "absolute", inset: 0, width: 1, height: 1, fill: "none", "& path": { animation: `${appear} 140ms ease-out` }, ...still, "@media (prefers-reduced-motion: reduce)": { "& path": { animation: "none" } } }}>
      {[["picked", chosen, 2.25] as const, ["pointed", hovered, 1.25] as const].map(([how, found, width]) => {
        if (!found.length) return null;
        const d = found.map((item) => ring(item.at, RING)).join("");
        // White under the ring keeps it apart from marks of its own colour.
        return <g key={how} data-traced={how}><path d={d} stroke="#fff" strokeWidth={width + 2} /><path d={d} stroke={paperAccent} strokeWidth={width} /></g>;
      })}
    </Box>
    <Box role="status" sx={unseen}>{picked?.by === "table" ? t("marked", { count: chosen.length }) : ""}</Box>
    <ButtonBase component="div" disableRipple role="slider" data-testid="figure-points" aria-label={t("points")} aria-describedby={keys}
      aria-valuemin={1} aria-valuemax={points.length} aria-valuenow={index + 1}
      aria-valuetext={[part && "name" in part ? labelText(part.name) : null, formatNumber(value), place && cellName(place[1], place[2])].filter(Boolean).join(", ")}
      onKeyDown={onKeyDown}
      onFocus={(event) => { if (event.target.matches(":focus-visible")) { setFocused(true); point(id); } }} onBlur={() => { setFocused(false); point(null); }}
      style={{ left: drawn.plot.left, top: drawn.plot.top, width: drawn.plot.width, height: drawn.plot.height }}
      sx={{ position: "absolute", borderRadius: 1, outline: focused ? `1.5px solid ${paperAccent}` : 0, outlineOffset: 2 }} />
    <Box id={keys} hidden>{t("pointKeys")}</Box>
  </>;
}
