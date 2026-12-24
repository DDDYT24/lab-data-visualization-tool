import { createStore, type StoreApi } from "zustand";

/** Stretches of cells of the grid: column, first and last row. Row 0 is the header. */
export type GridCells = readonly (readonly [column: number, first: number, last: number])[];
type Trace = {
  /** What was chosen: a point, a result of the figure, or cells of the table. */
  picked: { by: "point" | "result" | "table"; cells: GridCells; reveal?: boolean; focus?: boolean } | null;
  /** The cells of what the pointer is at in the figure. */
  pointed: GridCells | null;
};
/** What table and figure light up together, kept beside the screen's state: only what is marked has to follow. */
export type TraceStore = StoreApi<Trace>;
export const traceStore = (): TraceStore => createStore<Trace>(() => ({ picked: null, pointed: null }));

export const holds = (cells: GridCells | null | undefined, row: number, column: number) =>
  !!cells?.some(([at, first, last]) => at === column && row >= first && row <= last);

/** The cells between two corners. */
export function rangeOf(a: { row: number; column: number }, b: { row: number; column: number }): GridCells {
  const left = Math.min(a.column, b.column), top = Math.min(a.row, b.row), bottom = Math.max(a.row, b.row);
  return Array.from({ length: Math.abs(a.column - b.column) + 1 }, (_, index) => [left + index, top, bottom] as const);
}

/** The same cells after a row was inserted above `at`, or the row `at` was taken out. */
export const movedCells = (cells: GridCells, at: number, by: 1 | -1): GridCells => cells.flatMap(([column, first, last]) => {
  const moved = [column, by === 1 ? first + Number(first >= at) : first - Number(first > at), last + (last >= at ? by : 0)] as const;
  return moved[2] < moved[1] ? [] : [moved];
});
