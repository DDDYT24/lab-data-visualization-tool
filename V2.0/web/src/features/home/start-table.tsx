"use client";

import { Box, InputBase } from "@mui/material";
import { alpha } from "@mui/material/styles";
import { useTranslations } from "next-intl";
import { type KeyboardEvent, useRef, useState } from "react";

const ROWS = 14;
const COLUMNS = 4;
export const emptyStart = () => Array.from({ length: ROWS }, () => Array.from({ length: COLUMNS }, () => ""));

/** The rows and columns in use, from the first cell. */
export function usedCells(cells: string[][]): string[][] {
  const height = cells.findLastIndex((row) => row.some((cell) => cell.trim())) + 1;
  const width = Math.max(0, ...cells.map((row) => row.findLastIndex((cell) => cell.trim()) + 1));
  return cells.slice(0, height).map((row) => row.slice(0, width));
}

/** The empty table of the home screen: names in the first row, values below. */
export function StartTable({ cells, onChange, disabled }: {
  cells: string[][]; onChange: (cells: string[][]) => void; disabled: boolean;
}) {
  const t = useTranslations("frontDoor");
  const grid = useRef<HTMLDivElement>(null);
  const [at, setAt] = useState<[number, number]>([0, 0]);
  const typed = cells.some((row) => row.some(Boolean));

  function go(row: number, column: number) {
    if (row < 0 || column < 0 || row >= ROWS || column >= COLUMNS) return false;
    const cell = grid.current?.querySelector<HTMLInputElement>(`[data-cell="${row}-${column}"]`);
    // A phone does not show every row and column.
    if (!cell?.offsetParent) return false;
    cell.focus();
    return true;
  }

  function onKeyDown(event: KeyboardEvent<HTMLInputElement>, row: number, column: number) {
    if (event.nativeEvent.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
    const { selectionStart, selectionEnd, value } = event.currentTarget;
    const caret = selectionStart === selectionEnd ? selectionStart : -1;
    const moved = event.key === "Enter" ? go(row + (event.shiftKey ? -1 : 1), column)
      : event.key === "ArrowDown" ? go(row + 1, column)
      : event.key === "ArrowUp" ? go(row - 1, column)
      : event.key === "ArrowLeft" && caret === 0 ? go(row, column - 1)
      : event.key === "ArrowRight" && caret === value.length ? go(row, column + 1)
      // An untouched table is one stop for the Tab key, a table being filled goes on to the next cell.
      : event.key === "Tab" && typed ? go(row, column + (event.shiftKey ? -1 : 1))
      : false;
    if (moved) event.preventDefault();
  }

  return <Box ref={grid} role="grid" aria-label={t("grid")} aria-rowcount={ROWS} aria-colcount={COLUMNS} inert={disabled}>
    {cells.map((line, row) => <Box key={row} role="row" sx={{
      display: "grid", gridTemplateColumns: { xs: "32px repeat(3, minmax(0, 1fr))", sm: "44px repeat(4, minmax(0, 1fr))" },
      borderBottom: 1, borderColor: "divider", bgcolor: row ? undefined : "action.hover",
      // A phone shows enough rows to say what it is; the workspace has the rest.
      ...(row > 8 && { display: { xs: "none", sm: "grid" } }),
    }}>
      <Box aria-hidden="true" sx={{ display: "grid", placeItems: "center", fontSize: 12, color: "text.secondary", bgcolor: "action.hover", fontVariantNumeric: "tabular-nums" }}>{row || ""}</Box>
      {line.map((cell, column) => <Box key={column} role={row ? "gridcell" : "columnheader"} sx={{ borderLeft: 1, borderColor: "divider", minWidth: 0, ...(column > 2 && { display: { xs: "none", sm: "block" } }) }}>
        <InputBase
          fullWidth
          value={cell}
          placeholder={row || column ? undefined : t("placeholder")}
          onFocus={() => setAt([row, column])}
          onChange={(event) => onChange(cells.map((old, r) => r === row ? old.map((text, c) => c === column ? event.target.value : text) : old))}
          inputProps={{
            "aria-label": row ? t("cell", { row, column: column + 1 }) : t("name", { column: column + 1 }),
            "data-cell": `${row}-${column}`,
            tabIndex: at[0] === row && at[1] === column ? 0 : -1,
            onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => onKeyDown(event, row, column),
          }}
          sx={(theme) => ({
            height: 36, fontSize: 14, fontWeight: row ? 400 : 600,
            "& input": { height: "100%", boxSizing: "border-box", px: { xs: 0.75, sm: 1.25 }, py: 0, textOverflow: "ellipsis", "&::placeholder": { opacity: 1, color: "text.secondary", fontWeight: 400 } },
            "&:hover": { bgcolor: "action.hover" },
            // The cell a paste lands in is marked before anything is focused.
            ...(!row && !column && !typed && { boxShadow: `inset 0 0 0 2px ${alpha(theme.palette.primary.main, 0.55)}` }),
            "&.Mui-focused": { boxShadow: `inset 0 0 0 2px ${theme.palette.primary.main}`, bgcolor: "background.paper" },
          })} />
      </Box>)}
    </Box>)}
  </Box>;
}
