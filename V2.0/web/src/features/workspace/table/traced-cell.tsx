"use client";

import { keyframes } from "@emotion/react";
import { alpha, Box } from "@mui/material";
import { useStore } from "zustand";

import { holds, type TraceStore } from "@/features/workspace/shared/trace";

const appear = keyframes({ from: { opacity: 0 } });

/** The mark of a cell whose value is chosen or pointed at in the figure, or that is chosen here: an outline round the whole range. */
export function TracedCell({ trace, row, column }: { trace: TraceStore; row: number; column: number }) {
  // As one text, so that a cell is drawn again only when its own mark changes.
  const mark = useStore(trace, ({ picked, pointed }) => {
    for (const [how, cells] of [["picked", picked?.cells], ["pointed", pointed]] as const) if (holds(cells, row, column))
      return [how, ...[[-1, 0], [0, 1], [1, 0], [0, -1]].map(([down, right]) => holds(cells, row + down!, column + right!) ? 0 : 1)].join(" ");
    return null;
  });
  if (!mark) return null;
  const [how, ...edges] = mark.split(" ");
  const width = how === "picked" ? 2 : 1;
  return <Box component="span" aria-hidden data-testid="traced-cell" data-traced={how}
    sx={(theme) => ({ position: "absolute", inset: 0, pointerEvents: "none", borderStyle: "solid", borderColor: "primary.main", bgcolor: alpha(theme.palette.primary.main, how === "picked" ? 0.1 : 0.05),
      animation: `${appear} 140ms ease-out`, "@media (prefers-reduced-motion: reduce)": { animation: "none" } })}
    style={{ borderWidth: edges.map((edge) => `${Number(edge) * width}px`).join(" ") }} />;
}
