"use client";

import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, List, ListItemButton, ListItemText, Typography } from "@mui/material";
import { useTranslations } from "next-intl";
import { useRef, useState } from "react";

import type { Workbook } from "@/domain/research-preparation";
import { researchApi } from "@/lib/api/research-api";

const isWorkbook = (file: File) => /\.(xlsx|xlsm|xls)$/i.test(file.name);
export const RESEARCH_FILES = ".csv,.tsv,.txt,.xlsx,.xlsm,.xls";

/** What was read of a workbook, beside the table made of it. */
type Reading = { source: File; book: Omit<Workbook, "text"> };
type Question = { file: string; sheets: string[] } | { file: string; rows: NonNullable<Workbook["top"]> };

/** Turns Excel workbooks among chosen files into the sheet to read, asking what the file does not say. */
export function useWorkbooks(projectId: string) {
  const t = useTranslations("researchTable");
  const [question, setQuestion] = useState<Question | null>(null);
  const [open, setOpen] = useState(false);
  const answer = useRef<(index: number | null) => void>(() => undefined);
  // By the name of the table made of it.
  const [readings, setReadings] = useState<Record<string, Reading>>({});

  function close(index: number | null) { setOpen(false); answer.current(index); }
  const ask = (next: Question) => new Promise<number | null>((resolve) => { answer.current = resolve; setQuestion(next); setOpen(true); });

  /** Read a workbook, asking for what it does not say; null when that was not answered. `again` asks for all of it. */
  async function read(source: File, known?: Reading["book"], again: "row" | "all" | false = false): Promise<Workbook | null> {
    let book = known ? { ...known, text: "" } : await researchApi.workbook(projectId, source);
    if (book.sheet === null || (again === "all" && book.sheets.length > 1)) {
      const sheet = await ask({ file: book.file, sheets: book.sheets });
      if (sheet === null) return null;
      book = await researchApi.workbook(projectId, source, book.sheets[sheet]);
    }
    if (again || book.headerRow === null) {
      const rows = book.top ?? [];
      const row = await ask({ file: `${book.file} [${book.sheet}]`, rows });
      if (row === null) return null;
      book = await researchApi.workbook(projectId, source, book.sheet!, rows[row].row);
    }
    return book;
  }
  /** Where the table of a linked workbook is; a text file has one place. */
  async function placeIn(file: File, again: boolean): Promise<{ sheet: string | null; headerRow: number } | null> {
    if (!isWorkbook(file)) return { sheet: null, headerRow: 1 };
    const book = await read(file, undefined, again && "all");
    return book && { sheet: book.sheet, headerRow: book.headerRow ?? 1 };
  }

  /** The files to read, or null when a question was not answered. `otherRow` asks for the row of the column names again. */
  async function asTables(files: File[], otherRow = false): Promise<File[] | null> {
    const tables: File[] = [];
    const found: Record<string, Reading> = {};
    for (const file of files) {
      const known = otherRow ? readings[file.name] : undefined;
      if (!known && !isWorkbook(file)) { tables.push(file); continue; }
      const source = known?.source ?? file;
      const book = await read(source, known?.book, known && "row");
      if (!book) return null;
      const { text, ...rest } = book;
      const table = new File([text], `${source.name} [${book.sheet}].tsv`, { type: "text/tab-separated-values" });
      found[table.name] = { source, book: rest };
      tables.push(table);
    }
    setReadings((old) => ({ ...old, ...found }));
    return tables;
  }

  const readFrom = (files: File[]) => files.filter((file) => file.name in readings);
  /** What Excel shows of a sheet and its table does not. */
  const marksOf = ({ merged, hidden }: Pick<Workbook, "merged" | "hidden">) => [
    ...(merged?.count ? [t("workbookMerged", {
      count: merged.count, cells: merged.ranges.join(", ") + (merged.count > merged.ranges.length ? ", …" : ""),
    })] : []),
    ...(hidden?.count ? [t("workbookHidden", {
      count: hidden.count, rows: hidden.runs.map(([first, last]) => first === last ? first : `${first}–${last}`).join(", ") + (hidden.more ? ", …" : ""),
    })] : []),
  ];
  function notices(files: File[]) {
    const lines = readFrom(files).flatMap(({ name }) => {
      const said = marksOf(readings[name].book);
      return files.length > 1 ? said.map((line) => `${name.replace(/\.tsv$/, "")}: ${line}`) : said;
    });
    return lines.length > 0 && <Alert severity="warning" role="status" data-testid="workbook-notices" sx={{ overflowWrap: "anywhere" }}>
      {lines.map((line) => <Box key={line}>{line}</Box>)}
    </Alert>;
  }

  const rows = question && "rows" in question ? question.rows : null;
  const width = Math.max(1, ...(rows ?? []).map(({ cells }) => cells.length));
  const picker = <Dialog open={open} onClose={() => close(null)} fullWidth maxWidth={rows ? "sm" : "xs"} aria-labelledby="workbook-question-title">
    <DialogTitle id="workbook-question-title" sx={{ overflowWrap: "anywhere" }}>{rows ? t("workbookRow") : question?.file}</DialogTitle>
    <DialogContent dividers sx={{ p: 0 }}>
      {rows && <Typography variant="body2" color="text.secondary" sx={{ px: 3, py: 1.5, overflowWrap: "anywhere", position: "sticky", left: 0 }}>{question!.file}</Typography>}
      {question && "sheets" in question && <List disablePadding aria-label={t("workbookSheets")}>
        {question.sheets.map((sheet, index) => <ListItemButton key={sheet} divider onClick={() => close(index)}>
          <ListItemText primary={sheet} slotProps={{ primary: { sx: { overflowWrap: "anywhere" } } }} />
        </ListItemButton>)}
      </List>}
      {/* Laid out as in Excel, so the row can be recognised. */}
      {rows && <List disablePadding aria-label={t("workbookRow")} sx={{ minWidth: 72 + 96 * width }}>
        {rows.map(({ row, cells }, index) => <ListItemButton key={row} divider onClick={() => close(index)}
          aria-label={t("workbookRowOption", { row, names: cells.filter(Boolean).join(", ") })}
          sx={{ display: "grid", gridTemplateColumns: `32px repeat(${width}, minmax(80px, 1fr))`, columnGap: 2, minHeight: 44 }}>
          <Typography variant="body2" color="text.secondary" sx={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{row}</Typography>
          {cells.map((cell, column) => <Typography key={column} variant="body2" noWrap
            // The last cell of a row, such as a title, runs on over the empty ones, as in Excel.
            sx={{ gridColumn: column === cells.length - 1 ? `${column + 2} / -1` : undefined }}>{cell}</Typography>)}
        </ListItemButton>)}
      </List>}
    </DialogContent>
    <DialogActions><Button onClick={() => close(null)}>{t("cancel")}</Button></DialogActions>
  </Dialog>;
  return { asTables, placeIn, picker, notices, marksOf, readFrom };
}
