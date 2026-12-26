"use client";

import { createContext, useContext, useRef } from "react";
import { Box } from "@mui/material";
import { GridFooter, gridVisibleColumnDefinitionsSelector, useGridApiContext, useGridEvent, useGridSelector } from "@mui/x-data-grid";
import { useTranslations } from "next-intl";
import { createStore, useStore, type StoreApi } from "zustand";

import { formatNumber } from "@/domain/methods-sentence";
import type { ScientificChart } from "@/domain/research-charts";

/**
 * What the figure says of the table: the numbers under its columns, by the index of the column, and
 * the colours the server gave its groups, by their names. Null when it is not drawn from this table.
 */
type TableFigure = { numbers: Map<number, NonNullable<ScientificChart["columnNumbers"]>[number]>; colors: Map<string, string>; current: boolean } | null;
/** Kept beside the screen's state: the figure tells it after each drawing, and only head and foot have to follow. */
export type TableFigureStore = StoreApi<TableFigure>;
export const tableFigureStore = (): TableFigureStore => createStore<TableFigure>(() => null);

/** What the head and the foot of a grid say; `paged` when the grid has more than one page. */
export const TableFigureContext = createContext<{ store: TableFigureStore; units: boolean; paged: boolean } | null>(null);

/** A name in the first row of the table, with the colour its group has in the figure. */
export function HeadName({ name }: { name: string }) {
  const color = useStore(useContext(TableFigureContext)!.store, (found) => found?.colors.get(name.trim()));
  return <>
    {color && <Box component="span" aria-hidden data-testid="head-color" sx={{ display: "inline-block", width: 10, height: 10, mr: 0.75, borderRadius: "3px", bgcolor: color, transition: "background-color 180ms", "@media (prefers-reduced-motion: reduce)": { transition: "none" } }} />}
    {name}
  </>;
}
export const FOOT_ROW = 28;

/** The mean and the n of each column, as the server counted them, in line with the columns: a fixed table is as wide as those. */
export function TableFoot() {
  const { store, units, paged } = useContext(TableFigureContext)!;
  const t = useTranslations("researchTable");
  const api = useGridApiContext();
  const columns = useGridSelector(api, gridVisibleColumnDefinitionsSelector);
  const found = useStore(store);
  const scroller = useRef<HTMLDivElement>(null);
  useGridEvent(api, "scrollPositionChange", ({ left }) => { if (scroller.current) scroller.current.scrollLeft = left; });
  const cell = { p: 0, px: "10px", height: FOOT_ROW, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", textAlign: "left", fontWeight: 400 } as const;
  return <>
    <Box ref={scroller} sx={{ overflow: "hidden", borderTop: 1, borderColor: "divider", typography: "body2", color: "text.secondary", fontVariantNumeric: "tabular-nums" }}>
      <Box component="table" aria-label={t("columnNumbers")} data-testid="table-foot" sx={{ tableLayout: "fixed", borderCollapse: "collapse", width: 0,
        opacity: found?.current === false ? 0.4 : 1, transition: "opacity 180ms ease", transitionDelay: found?.current === false ? "200ms" : "0ms", "@media (prefers-reduced-motion: reduce)": { transition: "none" } }}>
        <colgroup>{columns.map(({ field, computedWidth }) => <col key={field} style={{ width: computedWidth }} />)}</colgroup>
        <tbody>{(["mean", "n"] as const).map((row) => <tr key={row}>{columns.map(({ field }, at) => {
          // The first column numbers the rows.
          const number = found?.numbers.get(at - 1);
          return at === 0 ? <Box component="th" scope="row" key={field} sx={cell}>{row === "mean" ? t("footMean") : units ? "n" : t("footValues")}</Box>
            : <Box component="td" key={field} sx={cell}>{number ? row === "mean" ? formatNumber(number.mean) : number.n : ""}</Box>;
        })}</tr>)}</tbody>
      </Box>
    </Box>
    {paged && <GridFooter />}
  </>;
}
