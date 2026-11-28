"use client";

import { Box, Button, MenuItem, Stack, TextField, ToggleButton, ToggleButtonGroup } from "@mui/material";
import { DataGrid, type GridColDef, type GridValidRowModel } from "@mui/x-data-grid";
import { useTranslations } from "next-intl";
import { useState } from "react";

import { InfoTip } from "@/components/common/info-tip";
import { tableReplicates, tableTypes, type TableOptions, type TableType } from "@/domain/research-preparation";

export type TableDraft = TableOptions & { cells: string[][]; batchLabel: string };
type Translate = ReturnType<typeof useTranslations<"researchTable">>;

const PAGE = 100;
const letter = (index: number): string =>
  (index >= 26 ? letter(Math.floor(index / 26) - 1) : "") + String.fromCharCode(65 + (index % 26));

/** A header row naming the parts of the type, and empty rows to type into. */
export function templateTable(tableType: TableType, t: Translate): string[][] {
  const rowColumn = { column: [], grouped: [t("templateFactorB")], xy: [t("templateX")] }[tableType] as string[];
  const header = [...rowColumn, t("templateGroupA"), t("templateGroupB")];
  return [header, ...Array.from({ length: 5 }, () => header.map(() => ""))];
}

export function newTableDraft(t: Translate): TableDraft {
  return {
    tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
    batchLabel: t("defaultBatch"), cells: templateTable("column", t),
  };
}

/** True when the table holds a value below its header row. */
export const tableHasValues = (cells: string[][]) => cells.slice(1).some((row) => row.some((cell) => cell.trim()));

/**
 * Typing goes to the grid's own cell editor. A paste (the grid has none: it is a commercial
 * feature) is handed to `onPaste` as text, which the API reads, as it reads every file.
 */
export function ResearchTableEntry({ value, onChange, onPaste, disabled = false }: {
  value: TableDraft; onChange: (next: TableDraft) => void; onPaste: (text: string) => void; disabled?: boolean;
}) {
  const t = useTranslations("researchTable");
  const [page, setPage] = useState({ page: 0, pageSize: PAGE });
  const { cells } = value;
  const width = Math.max(1, ...cells.map((row) => row.length));
  const rows: GridValidRowModel[] = cells.map((row, index) => ({
    id: index, ...Object.fromEntries(Array.from({ length: width }, (_, column) => [`c${column}`, row[column] ?? ""])),
  }));
  const columns: GridColDef[] = [
    { field: "row", headerName: "", width: 56, sortable: false, valueGetter: (_value, row) => String(row.id + 1) },
    ...Array.from({ length: width }, (_, column): GridColDef => ({
      field: `c${column}`, headerName: letter(column), editable: !disabled, sortable: false, flex: 1, minWidth: 112,
    })),
  ];
  const set = (next: Partial<TableDraft>) => onChange({ ...value, ...next });
  const resize = (rowsWanted: number, columnsWanted: number) =>
    Array.from({ length: rowsWanted }, (_, row) => Array.from({ length: columnsWanted }, (_, column) => cells[row]?.[column] ?? ""));

  return (
    <Stack spacing={2}>
      <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap", alignItems: "center" }}>
        <ToggleButtonGroup exclusive size="small" value={value.tableType} disabled={disabled} aria-label={t("tableType")}
          onChange={(_, next: TableType | null) => {
            if (!next) return;
            const replicates = next === "column" && value.replicates === "repeated_units" ? "experimental_units" : value.replicates;
            // An untouched grid follows the type; one with values keeps them.
            set({ tableType: next, replicates, cells: tableHasValues(cells) ? cells : templateTable(next, t) });
          }}>
          {tableTypes.map((type) => <ToggleButton key={type} value={type} sx={{ minHeight: 44, px: 2 }}>{t(`type.${type}`)}</ToggleButton>)}
        </ToggleButtonGroup>
        <InfoTip label={t("typeTipLabel")}>
          <Box component="span" sx={{ display: "block", whiteSpace: "pre-line" }}>{t("typeTip")}</Box>
        </InfoTip>
        <TextField select size="small" label={t("replicates")} value={value.replicates} disabled={disabled} sx={{ minWidth: 260 }}
          onChange={(event) => set({ replicates: event.target.value as TableDraft["replicates"] })}>
          {tableReplicates.filter((item) => value.tableType !== "column" || item !== "repeated_units")
            .map((item) => <MenuItem key={item} value={item}>{t(`replicate.${item}`)}</MenuItem>)}
        </TextField>
        <InfoTip label={t("replicatesTipLabel")}>
          <Box component="span" sx={{ display: "block", whiteSpace: "pre-line" }}>{t("replicatesTip")}</Box>
        </InfoTip>
      </Stack>
      <Box data-testid="research-table-grid"
        onPaste={(event) => {
          // A cell being edited takes the text itself.
          if ((event.target as HTMLElement).closest("input, textarea") || disabled) return;
          const text = event.clipboardData.getData("text/plain");
          if (!text) return;
          event.preventDefault();
          onPaste(text);
        }}
        sx={{ height: Math.min(42 + 36 * Math.min(cells.length, PAGE) + (cells.length > PAGE ? 52 : 0), 460), width: "100%",
          "& .labviz-table-header": { fontWeight: 600, bgcolor: "action.hover" } }}>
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
          getRowClassName={(params) => params.id === 0 ? "labviz-table-header" : ""}
          processRowUpdate={(row: GridValidRowModel) => {
            const next = cells.map((line, index) => index === row.id
              ? Array.from({ length: width }, (_, column) => String(row[`c${column}`] ?? ""))
              : line);
            set({ cells: next });
            return row;
          }}
        />
      </Box>
      <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap" }}>
        <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length + 1, width) })}>{t("addRow")}</Button>
        <Button disabled={disabled} onClick={() => set({ cells: resize(cells.length, width + 1) })}>{t("addColumn")}</Button>
        <Button disabled={disabled} onClick={() => set({ cells: templateTable(value.tableType, t) })}>{t("clear")}</Button>
      </Stack>
      <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", md: "1fr 1fr 1fr" }, gap: 2 }}>
        <TextField size="small" label={t("unit")} value={value.unit === "unspecified" ? "" : value.unit} disabled={disabled}
          onChange={(event) => set({ unit: event.target.value.trim() ? event.target.value : "unspecified" })} />
        {value.tableType === "xy" && <TextField size="small" label={t("xUnit")} value={value.xUnit === "unspecified" ? "" : value.xUnit} disabled={disabled}
          onChange={(event) => set({ xUnit: event.target.value.trim() ? event.target.value : "unspecified" })} />}
        <TextField size="small" label={t("batchLabel")} value={value.batchLabel} disabled={disabled}
          onChange={(event) => set({ batchLabel: event.target.value })} />
      </Box>
    </Stack>
  );
}
