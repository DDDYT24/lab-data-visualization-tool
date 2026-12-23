"use client";

import { createContext, useContext, useRef } from "react";
import { Box } from "@mui/material";
import { GridFooter, gridVisibleColumnDefinitionsSelector, useGridApiContext, useGridEvent, useGridSelector } from "@mui/x-data-grid";
import { useTranslations } from "next-intl";
import { createStore, useStore, type StoreApi } from "zustand";

import { formatNumber } from "@/domain/methods-sentence";
import type { ScientificChart } from "@/domain/research-charts";

/** The numbers under the columns of the table, by the index of the column; null when the figure has none of this table. */
export type ColumnNumbers = { numbers: Map<number, NonNullable<ScientificChart["columnNumbers"]>[number]>; current: boolean } | null;
/** Kept beside the screen's state: the figure tells them after each drawing, and only the foot has to follow. */
export type ColumnNumbersStore = StoreApi<ColumnNumbers>;
export const columnNumbersStore = (): ColumnNumbersStore => createStore<ColumnNumbers>(() => null);

/** What the foot of a grid says; `paged` when the grid has more than one page. */
export const TableFootContext = createContext<{ store: ColumnNumbersStore; units: boolean; paged: boolean } | null>(null);
export const FOOT_ROW = 28;

/** The mean and the n of each column, as the server counted them, in line with the columns: a fixed table is as wide as those. */
export function TableFoot() {
  const { store, units, paged } = useContext(TableFootContext)!;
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
