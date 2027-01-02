"use client";

import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";
import { Alert, Box, Button, ButtonBase, Collapse, Menu, MenuItem, Stack, TextField, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import { DataGrid, useGridApiRef, type GridColDef, type GridValidRowModel } from "@mui/x-data-grid";
import { useTranslations } from "next-intl";
import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";

import { InfoTip } from "@/components/common/info-tip";
import { focusRing, moves, still, unseen } from "@/components/common/styles";
import type { EditLabel } from "@/domain/edit-history";
import { fitsReplicates, tableReplicates, tableTypes, type TableType } from "@/domain/research-preparation";
import { clipboardText, emptyAmong, letter, MAX_ROWS, moveMarks, numericFirstRow, orNone, pasteInto, sameAfterPaste, struckCells, tableHasValues, templateTable, type TableDraft } from "@/domain/table-draft";
import { holds, movedCells, type TraceStore } from "@/features/workspace/shared/trace";
import { pastedCells } from "@/lib/pasted-cells";
import { useRefusalText } from "@/lib/use-refusal-text";
import { useCellRange, useRevealed } from "./cell-range";
import { FOOT_ROW, HeadName, TableFigureContext, TableFoot, type TableFigureStore } from "./table-foot";
import { TracedCell } from "./traced-cell";

const PAGE = 100;
const withFoot = { footer: TableFoot };

type Status = { kind: "pasted" | "cleared"; after: string[][]; count: number; numericHeader?: boolean; dropped?: number } | { kind: "row-limit"; after: string[][] } | { kind: "changed"; after: string[][] };

/** The key that makes the grid open a cell's editor for a paste (MUI X's `isPasteShortcut`). */
const pasteShortcut = (event: KeyboardEvent) =>
  (event.ctrlKey || event.metaKey) && String.fromCharCode(event.keyCode) === "V" && !event.shiftKey && !event.altKey;

/** The key at which the grid writes its one focused cell to the clipboard. */
const copyShortcut = (event: KeyboardEvent) => (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "c" && !event.shiftKey && !event.altKey;
const inEditor = (target: EventTarget) => (target as HTMLElement).closest("input, textarea") !== null;

/**
 * Typing goes to the grid's own cell editor. The grid has no clipboard paste (a commercial
 * feature of MUI X Data Grid), so a paste is written here from the focused cell, as a
 * spreadsheet does; a paste on an untouched template replaces it from A1. The API reads the
 * cells at preview.
 */
export function ResearchTableEntry({ value, onChange, onPasted, disabled = false, pasted, measurement, measured, source, more, folded, figure, trace, foot = false }: {
  /** Told the cells of a table that was pasted in the place of the empty one. */
  onPasted?: (cells: string[][]) => void;
  /** Cells pasted on the home screen: told as if they had been pasted here. */
  pasted?: string[][];
  /** The field that names what was measured, which is the chart's, and what it holds. */
  measurement?: ReactNode; measured?: string;
  /** What stands before and after the choices of the table in their fold. */
  source?: ReactNode; more?: ReactNode;
  /** What stays at hand beside the fold while it is closed. */
  folded?: ReactNode;
  /** What the figure says of the groups and columns; `foot` shows their numbers below the table. */
  figure: TableFigureStore; foot?: boolean;
  /** What is marked here and in the figure. */
  trace: TraceStore;
  value: TableDraft; onChange: (next: TableDraft, label: EditLabel) => void; disabled?: boolean;
}) {
  const t = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const [page, setPage] = useState({ page: 0, pageSize: PAGE });
  const [status, setStatus] = useState<Status | null>(() => pasted
    ? { kind: "pasted", after: pasted, count: pasted.flat().length, numericHeader: numericFirstRow(pasted) } : null);
  // Null until the user opens or closes it: it is open while the table is empty.
  const [setupChosen, setSetupChosen] = useState<boolean | null>(null);
  const setupId = useId();
  const [menu, setMenu] = useState<{ line: "row" | "column"; at: number; anchor: HTMLElement } | null>(null);
  const [reading, setReading] = useState(false);
  const { cells } = value;
  const measurementTable = value.tableType !== "contingency" && value.tableType !== "survival";
  const width = Math.max(1, ...cells.map((row) => row.length));
  const paged = cells.length > PAGE;
  const units = value.replicates === "experimental_units";
  const api = useGridApiRef();
  useRevealed({ trace, api, pageSize: PAGE, setPage: useCallback((next: number) => setPage((old) => old.page === next ? old : { ...old, page: next }), []) });
  const { onCellKey, chosenRange, ...ranging } = useCellRange({ trace, api, rows: cells.length, columns: width, page: [page.page * PAGE, (page.page + 1) * PAGE - 1] });
  // Rows that come or go in another way than the menu of a row leave no telling which cell is which.
  const counted = useRef(cells.length);
  useEffect(() => {
    if (counted.current !== cells.length) trace.setState({ picked: null, pointed: null });
    counted.current = cells.length;
  }, [cells.length, trace]);
  const setupOpen = !value.replicates || (setupChosen ?? !tableHasValues(cells));
  const told = useMemo(() => ({ store: figure, units, paged }), [figure, units, paged]);
  const rows: GridValidRowModel[] = cells.map((row, index) => ({
    id: index, ...Object.fromEntries(Array.from({ length: width }, (_, column) => [`c${column}`, row[column] ?? ""])),
  }));
  const columns: GridColDef[] = [
    { field: "row", headerName: t("rowNumber"), width: 56, sortable: false, valueGetter: (_value, row) => String(row.id + 1),
      renderCell: ({ id, tabIndex, value: shownRow }) => {
        const open = (event: MouseEvent<HTMLElement>) => { event.preventDefault(); setMenu({ line: "row", at: Number(id), anchor: event.currentTarget }); };
        return <ButtonBase tabIndex={tabIndex} disabled={disabled} aria-haspopup="menu" aria-label={t("rowMenu", { row: shownRow })} onClick={open} onContextMenu={open}
          sx={{ width: "100%", height: "100%", verticalAlign: "top", borderRadius: 0.5, transition: "background-color 130ms", "&:hover, &:focus-visible": { bgcolor: "action.hover" } }}>{shownRow}</ButtonBase>;
      } },
    ...Array.from({ length: width }, (_, column): GridColDef => ({
      field: `c${column}`, headerName: letter(column), editable: !disabled, sortable: false, flex: 1, minWidth: 88,
      // The columns of survival times are given.
      ...(value.tableType !== "survival" && { renderHeader: () => {
        const open = (event: MouseEvent<HTMLElement>) => { event.preventDefault(); setMenu({ line: "column", at: column, anchor: event.currentTarget }); };
        return <ButtonBase tabIndex={-1} disabled={disabled} aria-haspopup="menu" aria-label={t("columnMenu", { column: letter(column) })} onClick={open} onContextMenu={open}
          sx={{ px: 1, mx: -1, minWidth: 40, height: 30, borderRadius: 0.5, fontWeight: "inherit", fontSize: "inherit", transition: "background-color 130ms", "&:hover, &:focus-visible": { bgcolor: "action.hover" } }}>{letter(column)}</ButtonBase>;
      } }),
      renderCell: ({ id, value: shownCell }) => <>{id === 0 ? <HeadName name={String(shownCell)} /> : shownCell}<TracedCell trace={trace} row={Number(id)} column={column} /></>,
    })),
  ];
  function set(next: Partial<TableDraft>, label: EditLabel) {
    const changed = { ...value, ...next };
    if (changed.cells !== cells) {
      // Changed cells are no longer those of the Prism table.
      changed.origin = undefined;
      if (changed.workbook) changed.workbook = { ...changed.workbook, edited: true };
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
    setMenu(null);
    const { picked } = trace.getState();
    if (picked) trace.setState({ picked: { by: picked.by, cells: movedCells(picked.cells, at, by) } });
    counted.current += by;
    set({ cells: by === 1 ? cells.toSpliced(at, 0, Array<string>(width).fill("")) : cells.toSpliced(at, 1),
      struck: moveMarks(value.struck, "row", at, by), excluded: moveMarks(value.excluded, "row", at, by) },
    { key: by === 1 ? "insertRow" : "deleteRow", on: String(at + 1) });
  }
  function changeColumn(at: number, by: 1 | -1) {
    setMenu(null);
    trace.setState({ picked: null, pointed: null });
    const changed = (row: string[]) => by === 1 ? row.toSpliced(at, 0, "") : row.toSpliced(at, 1);
    set({ cells: resize(cells.length, width).map(changed), struck: moveMarks(value.struck, "column", at, by), excluded: moveMarks(value.excluded, "column", at, by),
      // A row that the user has said is data stays said.
      dataRows: value.dataRows?.map((row) => at < row.length ? changed(row) : row) },
    { key: by === 1 ? "insertColumn" : "deleteColumn", on: letter(at) });
  }
  const resize = (rowsWanted: number, columnsWanted: number) =>
    Array.from({ length: rowsWanted }, (_, row) => Array.from({ length: columnsWanted }, (_, column) => cells[row]?.[column] ?? ""));
  // Shown until the cells change again.
  const shown = status?.after === cells ? status : null;
  const gaps = measurementTable && shown?.kind === "pasted" ? emptyAmong(cells, value.tableType) : 0;

  // A range pasted on the placeholders is the user's table, header row included.
  const isUntouched = () => JSON.stringify(cells) === JSON.stringify(templateTable(value.tableType, t));
  function write(block: string[][], row: number, column: number, on: string[][]) {
    // Rows may have come, gone or been saved since: where the range belongs is no longer known.
    if (disabled || cells !== on) { setStatus({ kind: "changed", after: cells }); return; }
    const untouched = isUntouched();
    const next = untouched ? pasteInto([], block, 0, 0) : pasteInto(cells, block, row, column);
    if (next.length > MAX_ROWS + 1) { setStatus({ kind: "row-limit", after: cells }); return; }
    const count = block.flat().length;
    // One value is written like a typed one.
    const numericHeader = (untouched || row === 0) && numericFirstRow(next);
    // Written like a typed one, it stays in its cell; a range may have moved the cells under it.
    const same = count > 1 ? sameAfterPaste(cells, next, block, row, column) : () => true;
    const excluded = value.excluded?.filter(same), struckLeft = value.struck?.filter(same);
    const dropped = (value.excluded?.length ?? 0) - (excluded?.length ?? 0) + struckCells(value).filter((cell) => !same(cell)).length;
    // The table is there: from now on the room is for it.
    if (count > 1 && untouched) setSetupChosen(false);
    if (count > 1 || untouched || numericHeader) setStatus({ kind: "pasted", after: next, count, numericHeader, dropped });
    // What was said of rows holds under the names they stood under.
    set({ cells: next, ...((untouched || row === 0) && { dataRows: undefined }), ...(dropped && { excluded: orNone(excluded), struck: orNone(struckLeft) }) }, { key: "paste", on: untouched ? "A1" : `${letter(column)}${row + 1}` });
    if (count > 1 && untouched) onPasted?.(next);
  }
  const latest = useRef(write);
  useEffect(() => { latest.current = write; });
  async function paste(text: string, target: HTMLElement) {
    const rowId = target.closest("[data-id]")?.getAttribute("data-id");
    const field = target.closest("[data-field]")?.getAttribute("data-field") ?? "";
    const row = rowId ? Number(rowId) : 0;
    // A large range takes Excel a few seconds.
    const slow = setTimeout(() => setReading(true), 300);
    const block = await pastedCells(text, row === 0 || isUntouched());
    clearTimeout(slow);
    setReading(false);
    latest.current(block, row, field.startsWith("c") ? Number(field.slice(1)) : 0, cells);
  }

  /** Empties a chosen range in one step; whether the key was for it. */
  function clearRange(event: KeyboardEvent): boolean {
    const chosen = event.key === "Delete" && !disabled && chosenRange();
    if (!chosen) return false;
    event.preventDefault();
    const next = cells.map((line, row) => line.map((cell, column) => holds(chosen, row, column) ? "" : cell));
    if (next.some((line, row) => line.some((cell, column) => cell !== cells[row]![column]))) {
      const [column, first] = chosen[0]!, [lastColumn, , last] = chosen.at(-1)!;
      setSetupChosen(setupOpen);
      set({ cells: next }, { key: "clearRange", on: `${letter(column)}${first + 1}:${letter(lastColumn)}${last + 1}` });
    }
    return true;
  }

  return (
    <Stack spacing={1} sx={{ minHeight: 0, "@media (min-width:900px)": { flex: "1 1 auto" } }}>
      <Box sx={{ flex: "none" }}>
        <Stack direction="row" sx={{ alignItems: "center", gap: 0.5 }}>
        <ButtonBase disableRipple data-testid="table-setup" aria-expanded={setupOpen} aria-controls={setupId} disabled={!value.replicates} onClick={() => setSetupChosen(!setupOpen)}
          sx={{ flex: 1, minWidth: 0, minHeight: 36, px: 1, gap: 1, justifyContent: "space-between", borderRadius: "8px", transition: "background-color 150ms", "&:hover": { bgcolor: "action.hover" }, "&:focus-visible": focusRing }}>
          <Typography component="span" variant="body2" noWrap sx={{ minWidth: 0 }}>
            <Box component="span" sx={unseen}>{t("setup")}: </Box><Box component="span" sx={{ fontWeight: 600 }}>{t(`type.${value.tableType}`)}</Box>
            {measurementTable && [value.replicates && t(`replicate.${value.replicates}`), [measured, value.unit !== "unspecified" && `(${value.unit})`].filter(Boolean).join(" ")].filter(Boolean).map((part) => ` · ${part}`)}
          </Typography>
          <ExpandMoreRoundedIcon fontSize="small" sx={{ flex: "none", color: "text.secondary", transform: setupOpen ? "rotate(180deg)" : "none", transition: moves, ...still, "@media (prefers-reduced-motion: reduce)": { transition: "none" } }} />
        </ButtonBase>
        {!setupOpen && folded}
        </Stack>
        <Collapse id={setupId} in={setupOpen} timeout={220} unmountOnExit role="group" aria-label={t("setup")} sx={{ "@media (prefers-reduced-motion: reduce)": { transition: "none !important" } }}>
          <Stack spacing={1.5} sx={{ pt: 1, pb: 0.5 }}>
            {source}
            <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
              <ToggleButtonGroup exclusive size="small" value={value.tableType} disabled={disabled} aria-label={t("tableType")}
                onChange={(_, next: TableType | null) => {
                  if (!next) return;
                  const replicates = fitsReplicates(next, value.replicates) ? value.replicates : "experimental_units";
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
                {tableReplicates.filter((item) => fitsReplicates(value.tableType, item))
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
            {measurementTable && <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,140px),1fr))", gap: 2 }}>
              {value.tableType === "xy" && <TextField size="small" label={t("xUnit")} value={value.xUnit === "unspecified" ? "" : value.xUnit} disabled={disabled}
                slotProps={{ htmlInput: { maxLength: 64 } }}
                onChange={(event) => set({ xUnit: event.target.value.trim() ? event.target.value : "unspecified" }, { key: "xUnit" })} />}
              <TextField size="small" label={t("batchLabel")} value={value.batchLabel} disabled={disabled}
                slotProps={{ htmlInput: { maxLength: 128 } }}
                onChange={(event) => set({ batchLabel: event.target.value }, { key: "batchLabel" })} />
            </Box>}
            {more}
          </Stack>
        </Collapse>
      </Box>
      <Box data-testid="research-table-grid" {...ranging}
        // The grid copies its focused cell at the key; a range is copied by the event that follows.
        onKeyDownCapture={(event) => {
          // The focus is on the whole head of a column: its button opens from there.
          const head = event.target as HTMLElement;
          if ((event.key === "Enter" || event.key === " ") && head.role === "columnheader") { event.preventDefault(); head.querySelector("button")?.click(); }
          if (copyShortcut(event) && !inEditor(event.target) && chosenRange()) event.stopPropagation(); }}
        onCopy={(event) => {
          const chosen = inEditor(event.target) ? null : chosenRange();
          if (!chosen) return;
          const [, first, last] = chosen[0]!;
          event.preventDefault();
          event.clipboardData.setData("text/plain", clipboardText(cells.slice(first, last + 1).map((line) => chosen.map(([column]) => line[column] ?? ""))));
        }}
        onPaste={(event) => {
          // A cell being edited takes the text itself.
          const target = event.target as HTMLElement;
          if (inEditor(target) || disabled) return;
          const text = event.clipboardData.getData("text/plain");
          if (!text) return;
          event.preventDefault();
          void paste(text, target);
        }}
        sx={{ display: "flex", flexDirection: "column", height: Math.min(42 + 36 * Math.min(cells.length, PAGE) + (paged ? 52 : 0) + (foot ? 2 * FOOT_ROW + 1 : 0), 460), width: "100%",
          "& .MuiDataGrid-root": { border: 0 }, "& .MuiDataGrid-cell": { position: "relative" }, "& .labviz-table-header": { fontWeight: 600, bgcolor: "action.hover" },
          "& .labviz-struck": { textDecoration: "line-through", color: "text.secondary" },
          // Beside the figure it takes the room its column has.
          "@media (min-width:900px)": { flex: "1 1 0", minHeight: 220, height: "auto" } }}>
        <TableFigureContext value={told}><DataGrid
          apiRef={api}
          aria-label={t("grid")}
          rows={rows}
          columns={columns}
          rowHeight={36}
          columnHeaderHeight={40}
          loading={reading}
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
          onCellKeyDown={(params, event) => { if (params.cellMode === "view" && (pasteShortcut(event) || clearRange(event) || onCellKey(event))) event.defaultMuiPrevented = true; }}
          // A double click chooses the old value, so that what is typed replaces it; Enter and F2 go on in it.
          onCellEditStart={({ id, field, reason }) => {
            if (reason === "cellDoubleClick") requestAnimationFrame(() => api.current?.getCellElement(id, field)?.querySelector("input")?.select());
          }}
          processRowUpdate={(row: GridValidRowModel) => {
            const next = cells.map((line, index) => index === row.id
              ? Array.from({ length: width }, (_, column) => String(row[`c${column}`] ?? ""))
              : line);
            const column = Array.from({ length: width }, (_, at) => at).find((at) => (cells[row.id as number]?.[at] ?? "") !== next[row.id as number]![at]);
            // Leaving a cell's editor without a change is no edit.
            if (column !== undefined) {
              // The first value typed does not close the fold above, which would move the grid.
              setSetupChosen(setupOpen);
              set({ cells: next }, { key: "cell", on: `${letter(column)}${Number(row.id) + 1}` });
            }
            return row;
          }}
        /></TableFigureContext>
      </Box>
      {shown && (shown.kind === "row-limit"
        ? <Alert severity="error">{refusalText({ code: "row-limit", params: {}, message: "" })}</Alert>
        : shown.kind === "changed" ? <Alert severity="warning">{t("pasteChanged")}</Alert>
        : <Alert severity={shown.dropped ? "warning" : "info"} role="status" data-testid="research-table-status">
          {shown.kind === "pasted" ? t("pasted", { count: shown.count }) : t("cleared")}
          {shown.kind === "pasted" && gaps > 0 && ` ${t("pastedGaps", { count: gaps })}`}
          {shown.numericHeader && ` ${t("numericHeader")}`}
          {!!shown.dropped && ` ${t("exclusionsDropped", { count: shown.dropped })}`}
        </Alert>)}
      {/* Said after a paste already; a header typed or opened again has nothing else that says it. */}
      {!shown && measurementTable && tableHasValues(cells) && numericFirstRow(cells) && <Alert severity="info" role="status">{t("numericHeader")}</Alert>}
      <Menu open={menu !== null} anchorEl={menu?.anchor} onClose={() => setMenu(null)}>
        {menu?.line === "row" && [
          // The header row stays the first.
          menu.at > 0 && <MenuItem key="above" onClick={() => changeRow(menu.at, 1)}>{t("insertRowAbove")}</MenuItem>,
          <MenuItem key="below" onClick={() => changeRow(menu.at + 1, 1)}>{t("insertRowBelow")}</MenuItem>,
          menu.at > 0 && <MenuItem key="delete" onClick={() => changeRow(menu.at, -1)}>{t("deleteRow")}</MenuItem>,
        ]}
        {menu?.line === "column" && [
          <MenuItem key="left" onClick={() => changeColumn(menu.at, 1)}>{t("insertColumnLeft")}</MenuItem>,
          <MenuItem key="right" onClick={() => changeColumn(menu.at + 1, 1)}>{t("insertColumnRight")}</MenuItem>,
          width > 1 && <MenuItem key="delete" onClick={() => changeColumn(menu.at, -1)}>{t("deleteColumn")}</MenuItem>,
        ]}
      </Menu>
      <Stack direction="row" useFlexGap sx={{ flex: "none", flexWrap: "wrap", alignItems: "center", "& .MuiButton-root": { px: 1.25, minHeight: 36 } }}>
        <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length + 1, width) }, { key: "addRow" })}>{t("addRow")}</Button>
        {value.tableType !== "survival" && <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length, width + 1) }, { key: "addColumn" })}>{t("addColumn")}</Button>}
        <Button disabled={disabled} onClick={() => {
          const next = templateTable(value.tableType, t);
          setStatus({ kind: "cleared", after: next, count: 0 });
          set({ cells: next, struck: undefined, excluded: undefined }, { key: "clear" });
        }}>{t("clear")}</Button>
      </Stack>
    </Stack>
  );
}
