"use client";

import { Alert, Box, Button, ButtonBase, Menu, MenuItem, Stack, TextField, ToggleButton, ToggleButtonGroup } from "@mui/material";
import { DataGrid, type GridColDef, type GridValidRowModel } from "@mui/x-data-grid";
import { useTranslations } from "next-intl";
import { useMemo, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";

import { InfoTip } from "@/components/common/info-tip";
import type { EditLabel } from "@/domain/edit-history";
import { tableReplicates, tableTypes, type ExcludedCell, type PrismOrigin, type TableOptions, type TableType } from "@/domain/research-preparation";
import { FOOT_ROW, TableFoot, TableFootContext, type ColumnNumbersStore } from "./table-foot";
import { useRefusalText } from "./use-refusal-text";

export type TableDraft = Omit<TableOptions, "replicates"> & {
  cells: string[][]; batchLabel: string;
  /** Empty for a table opened from Prism, which does not say, until the user chooses. */
  replicates: TableOptions["replicates"] | "";
  /** Cells struck out in Prism, with the text they hold now. A draft of 2.6 kept the text of the file: an edited one was no longer struck out. */
  struck?: { row: number; column: number; text: string }[];
  struckReason?: string;
  /** Values left out by hand; they stay with their cell, whatever it holds. */
  excluded?: ExcludedCell[];
  origin?: PrismOrigin;
};
type Translate = ReturnType<typeof useTranslations<"researchTable">>;

const PAGE = 100;
const withFoot = { footer: TableFoot };
/** Rows the API reads below the header (its `LIMITS["aggregateRows"]`). */
export const MAX_ROWS = 100_000;
export const letter = (index: number): string =>
  (index >= 26 ? letter(Math.floor(index / 26) - 1) : "") + String.fromCharCode(65 + (index % 26));

/** A header row naming the parts of the type, and empty rows to type into. */
export function templateTable(tableType: TableType, t: Translate): string[][] {
  const rowColumn = { column: [], grouped: [t("templateFactorB")], xy: [t("templateX")], contingency: [t("templateOutcome")], survival: [] }[tableType];
  const header = tableType === "survival" ? ["time", "event", "group"] : [...rowColumn, t("templateGroupA"), t("templateGroupB")];
  return [header, ...Array.from({ length: 5 }, () => header.map(() => ""))];
}

export function newTableDraft(t: Translate): TableDraft & TableOptions {
  return {
    tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
    batchLabel: t("defaultBatch"), cells: templateTable("column", t),
  };
}

/** True when the table holds a value below its header row. */
export const tableHasValues = (cells: string[][]) => cells.slice(1).some((row) => row.some((cell) => cell.trim()));

/**
 * The cells of a range copied from a spreadsheet: tab-separated rows, a cell quoted when it
 * holds a tab, a line break or a quote (Excel, LibreOffice and Google Sheets copy it so).
 */
export function clipboardCells(text: string): string[][] {
  const rows: string[][] = [[]];
  let cell = "";
  let quoted = false;
  for (let at = 0; at < text.length; at += 1) {
    const char = text[at];
    if (quoted) {
      if (char === '"' && text[at + 1] === '"') { cell += '"'; at += 1; }
      else if (char === '"') quoted = false;
      else cell += char;
    } else if (char === '"' && cell === "") quoted = true;
    else if (char === "\t") { rows.at(-1)!.push(cell); cell = ""; }
    else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[at + 1] === "\n") at += 1;
      rows.at(-1)!.push(cell); cell = ""; rows.push([]);
    } else cell += char;
  }
  rows.at(-1)!.push(cell);
  // A copied range ends with a line break.
  if (rows.length > 1 && rows.at(-1)!.join("") === "") rows.pop();
  return rows;
}

/** The cells with `block` written from (row, column), the grid grown to hold it. */
export function pasteInto(cells: string[][], block: string[][], row: number, column: number): string[][] {
  const width = Math.max(0, ...cells.map((line) => line.length), ...block.map((line) => column + line.length));
  return Array.from({ length: Math.max(cells.length, row + block.length) }, (_, at) =>
    Array.from({ length: width }, (_, field) => block[at - row]?.[field - column] ?? cells[at]?.[field] ?? ""));
}

type Cell = { row: number; column: number };
/** A table without marks has no list, so one whose last mark is gone is as it was before the first. */
export const orNone = <T,>(marks: T[] | undefined) => (marks?.length ? marks : undefined);

/** The marks after a row is put in at `at` (`by` 1) or the row there is taken out (`by` -1), with its marks. */
export const moveRows = <T extends Cell>(marks: T[] | undefined, at: number, by: 1 | -1): T[] | undefined =>
  orNone(marks?.filter(({ row }) => by === 1 || row !== at).map((mark) => (mark.row >= at ? { ...mark, row: mark.row + by } : mark)));

/** What a column is called: a header left blank, or that repeats the one to its left, continues that one, as the API names it. */
function heading([header]: string[][], column: number): string {
  let first = column;
  while (first > 0 && (!header[first]?.trim() || header[first].trim() === header[first - 1]?.trim())) first -= 1;
  const name = header[first]?.trim() ?? "";
  return first === column ? name : `${name} (${column - first + 1})`;
}

/**
 * Whether a cell is certainly the same one after a range was pasted at (row, column). A range
 * copied from a spreadsheet can have rows or columns the table had not, and does not say so:
 * where it covers the cell, only a row and a heading that read as before are the same.
 */
export function sameAfterPaste(before: string[][], after: string[][], block: string[][], row: number, column: number) {
  return (cell: Cell) => block[cell.row - row]?.[cell.column - column] === undefined
    || (heading(before, cell.column) === heading(after, cell.column)
      && after[cell.row].every((text, at) => text === (before[cell.row]?.[at] ?? "")));
}

export const strikes = (cells: string[][], struck: number[][]) =>
  struck.map(([row, column]) => ({ row, column, text: cells[row][column] }));

/** The cells that are struck out: those with the text of their mark. */
export const struckCells = ({ cells, struck }: TableDraft) =>
  // A desktop checkpoint gives back null for a field left out.
  (struck ?? []).filter(({ row, column, text }) => cells[row]?.[column] === text);

/**
 * The cells without the groups and outcomes that have no count left once the struck ones are
 * gone, which the API leaves out as well.
 */
export function countsLeft(cells: string[][], struck: number[][] | undefined): string[][] {
  if (!struck) return cells;
  const out = new Set(struck.map(([row, column]) => `${row}:${column}`));
  const holds = (row: number, column: number) => Boolean(row && column && cells[row][column]?.trim() && !out.has(`${row}:${column}`));
  const columns = cells[0].map((_, column) => column).filter((column) => !column || cells.some((_, row) => holds(row, column)));
  return cells.filter((line, row) => !row || line.some((_, column) => holds(row, column))).map((line) => columns.map((column) => line[column]));
}

/** Whether a pasted table seems to have no row of names. */
export const numericFirstRow = (cells: string[][]) => cells[0].every(
  (cell) => /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(cell.trim()));

type Status = { kind: "pasted" | "cleared"; after: string[][]; count: number; numericHeader?: boolean; dropped?: number } | { kind: "row-limit"; after: string[][] };

/** The key that makes the grid open a cell's editor for a paste (MUI X's `isPasteShortcut`). */
const pasteShortcut = (event: KeyboardEvent) =>
  (event.ctrlKey || event.metaKey) && String.fromCharCode(event.keyCode) === "V" && !event.shiftKey && !event.altKey;

/**
 * Typing goes to the grid's own cell editor. The grid has no clipboard paste (a commercial
 * feature of MUI X Data Grid), so a paste is written here from the focused cell, as a
 * spreadsheet does; a paste on an untouched template replaces it from A1. The API reads the
 * cells at preview.
 */
export function ResearchTableEntry({ value, onChange, disabled = false, pasted, measurement, numbers }: {
  /** Cells pasted on the home screen: told as if they had been pasted here. */
  pasted?: string[][];
  /** The field that names what was measured, which is the chart's. */
  measurement?: ReactNode;
  /** What the figure says of the columns, for the foot of the table; without it there is none. */
  numbers?: ColumnNumbersStore;
  value: TableDraft; onChange: (next: TableDraft, label: EditLabel) => void; disabled?: boolean;
}) {
  const t = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const [page, setPage] = useState({ page: 0, pageSize: PAGE });
  const [status, setStatus] = useState<Status | null>(() => pasted
    ? { kind: "pasted", after: pasted, count: pasted.flat().length, numericHeader: numericFirstRow(pasted) } : null);
  const [rowMenu, setRowMenu] = useState<{ row: number; anchor: HTMLElement } | null>(null);
  const { cells } = value;
  const measurementTable = value.tableType !== "contingency" && value.tableType !== "survival";
  const width = Math.max(1, ...cells.map((row) => row.length));
  const paged = cells.length > PAGE;
  const units = value.replicates === "experimental_units";
  const foot = useMemo(() => numbers ? { store: numbers, units, paged } : null, [numbers, units, paged]);
  const rows: GridValidRowModel[] = cells.map((row, index) => ({
    id: index, ...Object.fromEntries(Array.from({ length: width }, (_, column) => [`c${column}`, row[column] ?? ""])),
  }));
  const columns: GridColDef[] = [
    { field: "row", headerName: t("rowNumber"), width: 56, sortable: false, valueGetter: (_value, row) => String(row.id + 1),
      renderCell: ({ id, tabIndex, value: shownRow }) => {
        const open = (event: MouseEvent<HTMLElement>) => { event.preventDefault(); setRowMenu({ row: Number(id), anchor: event.currentTarget }); };
        return <ButtonBase tabIndex={tabIndex} disabled={disabled} aria-haspopup="menu" aria-label={t("rowMenu", { row: shownRow })} onClick={open} onContextMenu={open}
          sx={{ width: "100%", height: "100%", verticalAlign: "top", borderRadius: 0.5, transition: "background-color 130ms", "&:hover, &:focus-visible": { bgcolor: "action.hover" } }}>{shownRow}</ButtonBase>;
      } },
    ...Array.from({ length: width }, (_, column): GridColDef => ({
      field: `c${column}`, headerName: letter(column), editable: !disabled, sortable: false, flex: 1, minWidth: 88,
    })),
  ];
  function set(next: Partial<TableDraft>, label: EditLabel) {
    const changed = { ...value, ...next };
    if (changed.cells !== cells) {
      // Changed cells are no longer those of the Prism table.
      changed.origin = undefined;
      // A struck value that is corrected in its cell stays struck out, as one excluded by hand does.
      const marked = new Set(struckCells(value));
      changed.struck = changed.struck && orNone(changed.struck.flatMap((mark) => {
        const text = changed.cells[mark.row]?.[mark.column] ?? "";
        return text === mark.text ? [mark] : marked.has(mark) && text.trim() ? [{ ...mark, text }] : [];
      }));
      // A value that is deleted takes its exclusion with it.
      const left = changed.excluded?.filter(({ row, column }) => changed.cells[row]?.[column]?.trim());
      if (left?.length !== changed.excluded?.length) changed.excluded = orNone(left);
    }
    onChange(changed, label);
  }
  // Exclusions are of measurements, so a counts or survival table shows none.
  const struck = new Set([...struckCells(value), ...((measurementTable && value.excluded) || [])].map(({ row, column }) => `${row}:c${column}`));
  function changeRow(at: number, by: 1 | -1) {
    setRowMenu(null);
    set({ cells: by === 1 ? cells.toSpliced(at, 0, Array<string>(width).fill("")) : cells.toSpliced(at, 1),
      struck: moveRows(value.struck, at, by), excluded: moveRows(value.excluded, at, by) },
    { key: by === 1 ? "insertRow" : "deleteRow", on: String(at + 1) });
  }
  const resize = (rowsWanted: number, columnsWanted: number) =>
    Array.from({ length: rowsWanted }, (_, row) => Array.from({ length: columnsWanted }, (_, column) => cells[row]?.[column] ?? ""));
  // Shown until the cells change again.
  const shown = status?.after === cells ? status : null;

  function paste(text: string, target: HTMLElement) {
    const block = clipboardCells(text);
    const rowId = target.closest("[data-id]")?.getAttribute("data-id");
    const field = target.closest("[data-field]")?.getAttribute("data-field") ?? "";
    const row = rowId ? Number(rowId) : 0;
    const column = field.startsWith("c") ? Number(field.slice(1)) : 0;
    // A range pasted on the placeholders is the user's table, header row included.
    const untouched = JSON.stringify(cells) === JSON.stringify(templateTable(value.tableType, t));
    const next = untouched ? pasteInto([], block, 0, 0) : pasteInto(cells, block, row, column);
    if (next.length > MAX_ROWS + 1) { setStatus({ kind: "row-limit", after: cells }); return; }
    const count = block.flat().length;
    // One value is written like a typed one.
    const numericHeader = (untouched || row === 0) && numericFirstRow(next);
    // Written like a typed one, it stays in its cell; a range may have moved the cells under it.
    const same = count > 1 ? sameAfterPaste(cells, next, block, row, column) : () => true;
    const excluded = value.excluded?.filter(same), struckLeft = value.struck?.filter(same);
    const dropped = (value.excluded?.length ?? 0) - (excluded?.length ?? 0) + struckCells(value).filter((cell) => !same(cell)).length;
    if (count > 1 || untouched || numericHeader) setStatus({ kind: "pasted", after: next, count, numericHeader, dropped });
    set({ cells: next, ...(dropped && { excluded: orNone(excluded), struck: orNone(struckLeft) }) }, { key: "paste", on: untouched ? "A1" : `${letter(column)}${row + 1}` });
  }

  return (
    <Stack spacing={2}>
      <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
        <ToggleButtonGroup exclusive size="small" value={value.tableType} disabled={disabled} aria-label={t("tableType")}
          onChange={(_, next: TableType | null) => {
            if (!next) return;
            const replicates = next === "column" && value.replicates === "repeated_units" ? "experimental_units" : value.replicates;
            // An untouched grid follows the type; one with values keeps them.
            set({ tableType: next, replicates, cells: tableHasValues(cells) ? cells : templateTable(next, t) }, { key: "tableType" });
          }}>
          {tableTypes.map((type) => <ToggleButton key={type} value={type} sx={{ minHeight: 44, px: 0.75, fontSize: "0.8125rem" }}>{t(`type.${type}`)}</ToggleButton>)}
        </ToggleButtonGroup>
        <InfoTip label={t("typeTipLabel")}>
          <Box component="span" sx={{ display: "block", whiteSpace: "pre-line" }}>{t("typeTip")}</Box>
        </InfoTip>
      </Stack>
      {measurementTable && <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
        <TextField select size="small" fullWidth label={t("replicates")} value={value.replicates} disabled={disabled}
          required={!value.replicates} error={!value.replicates} helperText={value.replicates ? undefined : t("replicatesChoose")}
          onChange={(event) => set({ replicates: event.target.value as TableDraft["replicates"] }, { key: "replicates" })}>
          {tableReplicates.filter((item) => value.tableType !== "column" || item !== "repeated_units")
            .map((item) => <MenuItem key={item} value={item}>{t(`replicate.${item}`)}</MenuItem>)}
        </TextField>
        <InfoTip label={t("replicatesTipLabel")}>
          <Box component="span" sx={{ display: "block", whiteSpace: "pre-line" }}>{t("replicatesTip")}</Box>
        </InfoTip>
      </Stack>}
      {measurementTable && <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,140px),1fr))", gap: 2 }}>
        {measurement}
        <TextField size="small" label={t("unit")} value={value.unit === "unspecified" ? "" : value.unit} disabled={disabled}
          slotProps={{ htmlInput: { maxLength: 64 } }}
          onChange={(event) => set({ unit: event.target.value.trim() ? event.target.value : "unspecified" }, { key: "unit" })} />
      </Box>}
      <Box data-testid="research-table-grid"
        onPaste={(event) => {
          // A cell being edited takes the text itself.
          const target = event.target as HTMLElement;
          if (target.closest("input, textarea") || disabled) return;
          const text = event.clipboardData.getData("text/plain");
          if (!text) return;
          event.preventDefault();
          paste(text, target);
        }}
        sx={{ height: Math.min(42 + 36 * Math.min(cells.length, PAGE) + (paged ? 52 : 0) + (foot ? 2 * FOOT_ROW + 1 : 0), 460), width: "100%",
          "& .labviz-table-header": { fontWeight: 600, bgcolor: "action.hover" },
          "& .labviz-struck": { textDecoration: "line-through", color: "text.secondary" } }}>
        <TableFootContext value={foot}><DataGrid
          aria-label={t("grid")}
          rows={rows}
          columns={columns}
          rowHeight={36}
          columnHeaderHeight={40}
          disableColumnMenu
          disableRowSelectionOnClick
          hideFooter={!paged && !foot}
          slots={foot ? withFoot : undefined}
          paginationModel={page}
          onPaginationModelChange={setPage}
          pageSizeOptions={[PAGE]}
          getCellClassName={(params) => struck.has(`${params.id}:${params.field}`) ? "labviz-struck" : ""}
          getRowClassName={(params) => params.id === 0 ? "labviz-table-header" : ""}
          // Left to the grid, Ctrl+V opens the cell's editor and the whole range lands in that cell.
          onCellKeyDown={(params, event) => { if (params.cellMode === "view" && pasteShortcut(event)) event.defaultMuiPrevented = true; }}
          processRowUpdate={(row: GridValidRowModel) => {
            const next = cells.map((line, index) => index === row.id
              ? Array.from({ length: width }, (_, column) => String(row[`c${column}`] ?? ""))
              : line);
            const column = Array.from({ length: width }, (_, at) => at).find((at) => (cells[row.id as number]?.[at] ?? "") !== next[row.id as number]![at]);
            // Leaving a cell's editor without a change is no edit.
            if (column !== undefined) set({ cells: next }, { key: "cell", on: `${letter(column)}${Number(row.id) + 1}` });
            return row;
          }}
        /></TableFootContext>
      </Box>
      {shown && (shown.kind === "row-limit"
        ? <Alert severity="error">{refusalText({ code: "row-limit", params: {}, message: "" })}</Alert>
        : <Alert severity={shown.dropped ? "warning" : "info"} role="status" data-testid="research-table-status">
          {shown.kind === "pasted" ? t("pasted", { count: shown.count }) : t("cleared")}
          {shown.numericHeader && ` ${t("numericHeader")}`}
          {!!shown.dropped && ` ${t("exclusionsDropped", { count: shown.dropped })}`}
        </Alert>)}
      {/* Said after a paste already; a header typed or opened again has nothing else that says it. */}
      {!shown && measurementTable && tableHasValues(cells) && numericFirstRow(cells) && <Alert severity="info" role="status">{t("numericHeader")}</Alert>}
      <Menu open={rowMenu !== null} anchorEl={rowMenu?.anchor} onClose={() => setRowMenu(null)}>
        {rowMenu && [
          // The header row stays the first.
          rowMenu.row > 0 && <MenuItem key="above" onClick={() => changeRow(rowMenu.row, 1)}>{t("insertRowAbove")}</MenuItem>,
          <MenuItem key="below" onClick={() => changeRow(rowMenu.row + 1, 1)}>{t("insertRowBelow")}</MenuItem>,
          rowMenu.row > 0 && <MenuItem key="delete" onClick={() => changeRow(rowMenu.row, -1)}>{t("deleteRow")}</MenuItem>,
        ]}
      </Menu>
      <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", alignItems: "center" }}>
        <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length + 1, width) }, { key: "addRow" })}>{t("addRow")}</Button>
        {value.tableType !== "survival" && <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length, width + 1) }, { key: "addColumn" })}>{t("addColumn")}</Button>}
        <Button disabled={disabled} onClick={() => {
          const next = templateTable(value.tableType, t);
          setStatus({ kind: "cleared", after: next, count: 0 });
          set({ cells: next, struck: undefined, excluded: undefined }, { key: "clear" });
        }}>{t("clear")}</Button>
      </Stack>
      {measurementTable && <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,140px),1fr))", gap: 2 }}>
        {value.tableType === "xy" && <TextField size="small" label={t("xUnit")} value={value.xUnit === "unspecified" ? "" : value.xUnit} disabled={disabled}
          slotProps={{ htmlInput: { maxLength: 64 } }}
          onChange={(event) => set({ xUnit: event.target.value.trim() ? event.target.value : "unspecified" }, { key: "xUnit" })} />}
        <TextField size="small" label={t("batchLabel")} value={value.batchLabel} disabled={disabled}
          slotProps={{ htmlInput: { maxLength: 128 } }}
          onChange={(event) => set({ batchLabel: event.target.value }, { key: "batchLabel" })} />
      </Box>}
    </Stack>
  );
}
