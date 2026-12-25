import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useStore } from "zustand";

import type { ChartTrace, Traced } from "@/domain/research-charts";
import { traceStore, type GridCells, type TraceStore } from "@/features/workspace/shared/trace";
import { researchChartApi } from "@/lib/api/research-chart-api";
import type { Drawn } from "./chart-parts";

type Source = {
  /** The project's store; without one the figure has nothing beside it to mark. */
  trace?: TraceStore;
  projectId: string;
  /** The saved chart on the screen, whose cells are asked for once; null while a draft is. */
  saved: string | null;
  /** The hash of what is on the screen. A saved chart with that of the draft before it has its cells. */
  sha: string | undefined;
  draft: ChartTrace | null;
  /** The last draft with its comparison, while the one on the screen waits for its own. */
  compared: ChartTrace | null;
  /** What is on the screen is drawn from the table beside it, as that is now. */
  current: boolean;
};

/** What an entry is about: the same after the chart is drawn again, though its marks have other places. */
export const tracedKey = ({ kind, groups, at }: Traced) => JSON.stringify([kind, groups, at]);
const inGrid = (entry: Traced): GridCells => entry.cells.map(([, column, first, last]) => [column, first, last]);

/**
 * Leads from a point or a result of the figure to its cells in the table, and back. The server
 * names the cells; nothing is asked for when something is marked, except once for a saved chart.
 */
export function useChartTrace({ trace, projectId, saved, sha, draft, compared, current }: Source) {
  const [alone] = useState(traceStore);
  const store = trace ?? alone;
  const [fetched, setFetched] = useState<{ sha: string | undefined; found: ChartTrace } | null>(null);
  const [key, setKey] = useState<string | null>(null);
  const last = useRef<typeof fetched>(null);
  useEffect(() => { if (draft) last.current = { sha, found: draft }; }, [draft, sha]);
  useEffect(() => {
    if (!saved || draft) return;
    let mounted = true;
    const known = last.current?.sha === sha ? last.current!.found : null;
    // Without them the chart is shown as before: only what it was made from cannot be marked.
    (known ? Promise.resolve(known) : researchChartApi.trace(projectId, saved)).then((found) => { if (mounted) setFetched({ sha, found }); }, () => {});
    return () => { mounted = false; };
  }, [projectId, saved, sha, draft]);

  const data = draft ?? (saved && fetched?.sha === sha ? fetched!.found : null);
  const marked = current && !!trace ? data : null;
  /** The observations whose values stand in a cell, by "row:column". */
  const byCell = useMemo(() => {
    const found = new Map<string, string>();
    for (const [id, [, row, column]] of Object.entries(marked?.cells ?? {})) found.set(`${row}:${column}`, id);
    return found;
  }, [marked]);

  const entries = useMemo(() => [...(data?.traced ?? []), ...(compared?.traced ?? []).filter(({ kind }) => kind === "comparison")], [data, compared]);
  const chosen = entries.find((entry) => tracedKey(entry) === key) ?? null;
  /** The cells of an entry; none of a comparison that is still computed, whose cells were those of the table before. */
  const cellsOf = useCallback((entry: Traced) => marked?.traced.includes(entry) ? inGrid(entry) : [], [marked]);
  // A chart that is drawn again may have more or fewer cells behind the same result, or no such result.
  useEffect(() => {
    if (marked && store.getState().picked?.by === "result") store.setState({ picked: chosen && { by: "result", cells: cellsOf(chosen) } });
  }, [chosen, marked, cellsOf, store]);

  const cellOf = (id: string): GridCells | null => {
    const cell = marked?.cells[id];
    return cell ? [[cell[2], cell[1], cell[1]]] : null;
  };
  const picked = useStore(store, (state) => state.picked?.by === "point" ? state.picked : null);
  const { pick, point, choose } = {
    /** A point that was clicked; null beside every point. */
    pick(id: string | null, focus = false) {
      const cells = id === null ? null : cellOf(id);
      if (cells) store.setState({ picked: { by: "point", cells, reveal: true, focus } });
      else if (id === null && store.getState().picked?.by !== "result") store.setState({ picked: null });
    },
    /** The point that is pointed at. */
    point(id: string | null) {
      const cells = id === null ? null : cellOf(id), before = store.getState().pointed;
      if (cells?.[0]!.join() !== before?.[0]!.join()) store.setState({ pointed: cells });
    },
    choose(entry: Traced | null) {
      setKey(entry && tracedKey(entry));
      if (entry && marked) store.setState({ picked: { by: "result", cells: cellsOf(entry), reveal: true } });
      else if (store.getState().picked?.by === "result") store.setState({ picked: null });
    },
  };
  const idsIn = (cells: GridCells | null | undefined) => (cells ?? []).flatMap(([column, first, lastRow]) => {
    const found: string[] = [];
    for (let row = first; row <= lastRow; row += 1) { const id = byCell.get(`${row}:${column}`); if (id) found.push(id); }
    return found;
  });
  return {
    store, pick, point, choose, idsIn, chosen, entries,
    /** Whether the cells of the points are known. */
    knows: marked !== null,
    /** The point that was clicked, also after the chart was drawn again. */
    selected: picked && marked ? idsIn(picked.cells) : [],
    cell: (id: string) => marked?.cells[id],
    entryOf: (mark: Drawn) => entries.find(({ marks, index }) => marks.includes(mark.mark) && index === mark.index) ?? null,
  };
}
export type ChartTracing = ReturnType<typeof useChartTrace>;
