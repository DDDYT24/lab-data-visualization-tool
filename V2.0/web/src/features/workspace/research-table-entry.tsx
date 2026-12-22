"use client";

import { Alert, Box, Button, MenuItem, Stack, TextField, ToggleButton, ToggleButtonGroup } from "@mui/material";
import { DataGrid, type GridColDef, type GridValidRowModel } from "@mui/x-data-grid";
import { useTranslations } from "next-intl";
import { useState, type KeyboardEvent } from "react";

import { InfoTip } from "@/components/common/info-tip";
import type { EditLabel } from "@/domain/edit-history";
import { tableReplicates, tableTypes, type PrismOrigin, type TableOptions, type TableType } from "@/domain/research-preparation";
import { EditHistoryButtons, type EditHistory } from "./use-edit-history";
import { useRefusalText } from "./use-refusal-text";

export type TableDraft = Omit<TableOptions, "replicates"> & {
  cells: string[][]; batchLabel: string;
  /** Empty for a table opened from Prism, which does not say, until the user chooses. */
  replicates: TableOptions["replicates"] | "";
  /** Cells struck out in Prism; one whose text has changed is no longer struck out. */
  struck?: { row: number; column: number; text: string }[];
  struckReason?: string;
  origin?: PrismOrigin;
};
type Translate = ReturnType<typeof useTranslations<"researchTable">>;

const PAGE = 100;
/** Rows the API reads below the header (its `LIMITS["aggregateRows"]`). */
export const MAX_ROWS = 100_000;
const letter = (index: number): string =>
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

export const strikes = (cells: string[][], struck: number[][]) =>
  struck.map(([row, column]) => ({ row, column, text: cells[row][column] }));

/** The struck cells that still hold the value struck out in Prism. */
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

type Status = { kind: "pasted" | "cleared"; after: string[][]; count: number; numericHeader?: boolean } | { kind: "row-limit"; after: string[][] };

/** The key that makes the grid open a cell's editor for a paste (MUI X's `isPasteShortcut`). */
const pasteShortcut = (event: KeyboardEvent) =>
  (event.ctrlKey || event.metaKey) && String.fromCharCode(event.keyCode) === "V" && !event.shiftKey && !event.altKey;

/**
 * Typing goes to the grid's own cell editor. The grid has no clipboard paste (a commercial
 * feature of MUI X Data Grid), so a paste is written here from the focused cell, as a
 * spreadsheet does; a paste on an untouched template replaces it from A1. The API reads the
 * cells at preview.
 */
export function ResearchTableEntry({ value, onChange, history, disabled = false, pasted }: {
  /** Cells pasted on the home screen: told as if they had been pasted here. */
  pasted?: string[][];
  value: TableDraft; onChange: (next: TableDraft, label: EditLabel) => void; history: EditHistory; disabled?: boolean;
}) {
  const t = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const [page, setPage] = useState({ page: 0, pageSize: PAGE });
  const [status, setStatus] = useState<Status | null>(() => pasted
    ? { kind: "pasted", after: pasted, count: pasted.flat().length, numericHeader: numericFirstRow(pasted) } : null);
  const { cells } = value;
  const measurementTable = value.tableType !== "contingency" && value.tableType !== "survival";
  const width = Math.max(1, ...cells.map((row) => row.length));
  const rows: GridValidRowModel[] = cells.map((row, index) => ({
    id: index, ...Object.fromEntries(Array.from({ length: width }, (_, column) => [`c${column}`, row[column] ?? ""])),
  }));
  const columns: GridColDef[] = [
    { field: "row", headerName: t("rowNumber"), width: 56, sortable: false, valueGetter: (_value, row) => String(row.id + 1) },
    ...Array.from({ length: width }, (_, column): GridColDef => ({
      field: `c${column}`, headerName: letter(column), editable: !disabled, sortable: false, flex: 1, minWidth: 112,
    })),
  ];
  // Changed cells are no longer those of the Prism table.
  const set = (next: Partial<TableDraft>, label: EditLabel) =>
    onChange({ ...value, ...(next.cells && next.cells !== cells ? { origin: undefined } : {}), ...next }, label);
  const struck = new Set(struckCells(value).map(({ row, column }) => `${row}:c${column}`));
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
    if (count > 1 || untouched || numericHeader) setStatus({ kind: "pasted", after: next, count, numericHeader });
    set({ cells: next }, { key: "paste", on: untouched ? "A1" : `${letter(column)}${row + 1}` });
  }

  return (
    <Stack spacing={2} onKeyDown={history.onKeyDown}>
      <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap", alignItems: "center" }}>
        <ToggleButtonGroup exclusive size="small" value={value.tableType} disabled={disabled} aria-label={t("tableType")}
          sx={(theme) => ({
            [theme.breakpoints.down("sm")]: {
              flexWrap: "wrap", gap: 0.5,
              "& .MuiToggleButtonGroup-grouped": {
                m: 0, border: "1px solid", borderColor: "divider", borderRadius: 1,
              },
            },
          })}
          onChange={(_, next: TableType | null) => {
            if (!next) return;
            const replicates = next === "column" && value.replicates === "repeated_units" ? "experimental_units" : value.replicates;
            // An untouched grid follows the type; one with values keeps them.
            set({ tableType: next, replicates, cells: tableHasValues(cells) ? cells : templateTable(next, t) }, { key: "tableType" });
          }}>
          {tableTypes.map((type) => <ToggleButton key={type} value={type} sx={{ minHeight: 44, px: 2 }}>{t(`type.${type}`)}</ToggleButton>)}
        </ToggleButtonGroup>
        <InfoTip label={t("typeTipLabel")}>
          <Box component="span" sx={{ display: "block", whiteSpace: "pre-line" }}>{t("typeTip")}</Box>
        </InfoTip>
        {measurementTable && <>
        <TextField select size="small" label={t("replicates")} value={value.replicates} disabled={disabled} sx={{ minWidth: 260 }}
          required={!value.replicates} error={!value.replicates} helperText={value.replicates ? undefined : t("replicatesChoose")}
          onChange={(event) => set({ replicates: event.target.value as TableDraft["replicates"] }, { key: "replicates" })}>
          {tableReplicates.filter((item) => value.tableType !== "column" || item !== "repeated_units")
            .map((item) => <MenuItem key={item} value={item}>{t(`replicate.${item}`)}</MenuItem>)}
        </TextField>
        <InfoTip label={t("replicatesTipLabel")}>
          <Box component="span" sx={{ display: "block", whiteSpace: "pre-line" }}>{t("replicatesTip")}</Box>
        </InfoTip>
        </>}
      </Stack>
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
        sx={{ height: Math.min(42 + 36 * Math.min(cells.length, PAGE) + (cells.length > PAGE ? 52 : 0), 460), width: "100%",
          "& .labviz-table-header": { fontWeight: 600, bgcolor: "action.hover" },
          "& .labviz-struck": { textDecoration: "line-through", color: "text.secondary" } }}>
        <DataGrid
          aria-label={t("grid")}
          rows={rows}
          columns={columns}
          rowHeight={36}
          columnHeaderHeight={40}
          disableColumnMenu
          disableRowSelectionOnClick
          hideFooter={cells.length <= PAGE}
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
        />
      </Box>
      {shown && (shown.kind === "row-limit"
        ? <Alert severity="error">{refusalText({ code: "row-limit", params: {}, message: "" })}</Alert>
        : <Alert severity="info" role="status" data-testid="research-table-status">
          {shown.kind === "pasted" ? t("pasted", { count: shown.count }) : t("cleared")}
          {shown.numericHeader && ` ${t("numericHeader")}`}
        </Alert>)}
      <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap" }}>
        <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length + 1, width) }, { key: "addRow" })}>{t("addRow")}</Button>
        {value.tableType !== "survival" && <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length, width + 1) }, { key: "addColumn" })}>{t("addColumn")}</Button>}
        <Button disabled={disabled} onClick={() => {
          const next = templateTable(value.tableType, t);
          setStatus({ kind: "cleared", after: next, count: 0 });
          set({ cells: next, struck: undefined }, { key: "clear" });
        }}>{t("clear")}</Button>
        <EditHistoryButtons history={history} disabled={disabled} />
      </Stack>
      {measurementTable && <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", md: "1fr 1fr 1fr" }, gap: 2 }}>
        <TextField size="small" label={t("unit")} value={value.unit === "unspecified" ? "" : value.unit} disabled={disabled}
          slotProps={{ htmlInput: { maxLength: 64 } }}
          onChange={(event) => set({ unit: event.target.value.trim() ? event.target.value : "unspecified" }, { key: "unit" })} />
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
