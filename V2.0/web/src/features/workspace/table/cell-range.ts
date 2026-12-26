import { useEffect, useRef, type FocusEvent, type KeyboardEvent, type MouseEvent, type RefObject } from "react";
import type { GridApi } from "@mui/x-data-grid";

import { rangeOf, type GridCells, type TraceStore } from "@/features/workspace/shared/trace";

type Cell = { row: number; column: number };
const ARROWS: Record<string, [row: number, column: number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };

/** The cell of the grid an event is in; null in its frame, its row numbers and the field of a cell being edited. */
function cellOf(target: EventTarget): Cell | null {
  const element = target as HTMLElement;
  const cell = element.closest<HTMLElement>("[role=gridcell][data-field^=c]");
  const row = cell?.closest<HTMLElement>("[data-id]")?.dataset.id;
  return !cell || row === undefined || element.closest("input, textarea") ? null : { row: Number(row), column: Number(cell.dataset.field!.slice(1)) };
}
const same = (a: Cell | undefined, b: Cell) => a?.row === b.row && a.column === b.column;

/**
 * Cells chosen as in a spreadsheet, which the free data grid has not: the focused cell, and from
 * it a range by dragging, by a click with Shift or by Shift with the arrow keys. The focus stays
 * on the cell the range began at. The figure marks their points.
 */
export function useCellRange({ trace, api, rows, columns, page }: {
  trace: TraceStore; api: RefObject<GridApi | null>; rows: number; columns: number;
  /** The first and the last row on the page. */
  page: [number, number];
}) {
  /** What is chosen here when it is more than one cell, which is all the grid knows of. */
  const chosenRange = (): GridCells | null => {
    const { picked } = trace.getState();
    return picked?.by === "table" && (picked.cells.length > 1 || picked.cells.some(([, first, last]) => last > first)) ? picked.cells : null;
  };
  const range = useRef<{ from: Cell; to: Cell } | null>(null);
  const dragging = useRef(false);
  const extended = useRef(false);
  function choose(from: Cell, to: Cell) {
    range.current = { from, to };
    trace.setState({ picked: { by: "table", cells: rangeOf(from, to) } });
  }
  return {
    chosenRange,
    onMouseDownCapture(event: MouseEvent<HTMLElement>) {
      const cell = event.button === 0 ? cellOf(event.target) : null;
      if (!cell) return;
      const from = range.current?.from;
      event.currentTarget.style.userSelect = "";
      dragging.current = true;
      extended.current = event.shiftKey && !!from;
      if (!extended.current) return choose(cell, cell);
      // The grid would move its focus to the clicked cell.
      event.preventDefault(); event.stopPropagation();
      choose(from!, cell);
    },
    onClickCapture(event: MouseEvent<HTMLElement>) {
      if (extended.current && event.shiftKey && cellOf(event.target)) event.stopPropagation();
    },
    onMouseOver(event: MouseEvent<HTMLElement>) {
      if (!(event.buttons & 1)) dragging.current = false;
      const cell = dragging.current ? cellOf(event.target) : null, now = range.current;
      if (!cell || !now || same(now.to, cell)) return;
      // The text under the pointer is not what is being chosen.
      event.currentTarget.style.userSelect = "none";
      window.getSelection()?.removeAllRanges();
      choose(now.from, cell);
    },
    onFocus(event: FocusEvent<HTMLElement>) {
      const cell = cellOf(event.target), now = range.current;
      if (!cell || (same(now?.from, cell) && trace.getState().picked?.by === "table")) return;
      choose(cell, cell);
    },
    /** Whether the key was for the range. */
    onCellKey(event: KeyboardEvent): boolean {
      const cell = cellOf(event.target);
      if (!cell) return false;
      if (event.key === "Escape") { trace.setState({ picked: null }); return true; }
      const step = event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey ? ARROWS[event.key] : undefined;
      if (!step) return false;
      event.preventDefault();
      const now = same(range.current?.from, cell) ? range.current! : { from: cell, to: cell };
      const to = { row: Math.min(page[1], rows - 1, Math.max(page[0], now.to.row + step[0])), column: Math.min(columns - 1, Math.max(0, now.to.column + step[1])) };
      choose(now.from, to);
      api.current?.scrollToIndexes({ rowIndex: to.row, colIndex: to.column + 1 });
      return true;
    },
  };
}

/** Brings the first cell of what is chosen in the figure into view, and on request the focus to it. */
export function useRevealed({ trace, api, pageSize, setPage }: {
  trace: TraceStore; api: RefObject<GridApi | null>; pageSize: number; setPage: (page: number) => void;
}) {
  useEffect(() => {
    let frame = 0;
    const stop = trace.subscribe(({ picked }, before) => {
      const [first] = picked?.reveal && picked !== before.picked ? picked.cells : [];
      if (!first) return;
      const [column, row] = first;
      setPage(Math.floor(row / pageSize));
      cancelAnimationFrame(frame);
      // After the page is there.
      frame = requestAnimationFrame(() => {
        const scroller = api.current?.rootElementRef?.current?.querySelector<HTMLElement>(".MuiDataGrid-virtualScroller");
        const smooth = scroller && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
        if (smooth) scroller.style.scrollBehavior = "smooth";
        api.current?.scrollToIndexes({ rowIndex: row, colIndex: column + 1 });
        if (smooth) scroller.style.scrollBehavior = "";
        if (picked!.focus) api.current?.setCellFocus(row, `c${column}`);
      });
    });
    return () => { stop(); cancelAnimationFrame(frame); };
  }, [trace, api, pageSize, setPage]);
}
