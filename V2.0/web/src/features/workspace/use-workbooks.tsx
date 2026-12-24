"use client";

import { Button, Dialog, DialogActions, DialogContent, DialogTitle, List, ListItemButton, ListItemText } from "@mui/material";
import { useTranslations } from "next-intl";
import { useRef, useState } from "react";

import { researchApi } from "@/lib/api/research-api";

const isWorkbook = (file: File) => /\.(xlsx|xlsm|xls)$/i.test(file.name);
export const RESEARCH_FILES = ".csv,.tsv,.xlsx,.xlsm,.xls";

/** Turns Excel workbooks among chosen files into the sheet to read, asking where there are several. */
export function useWorkbooks(projectId: string) {
  const t = useTranslations("researchTable");
  const [choice, setChoice] = useState<{ file: string; sheets: string[] } | null>(null);
  const [open, setOpen] = useState(false);
  const answer = useRef<(sheet: string | null) => void>(() => undefined);

  function close(sheet: string | null) { setOpen(false); answer.current(sheet); }

  /** The files to read, or null when the user chose no sheet. */
  async function asTables(files: File[]): Promise<File[] | null> {
    const tables: File[] = [];
    for (const file of files) {
      if (!isWorkbook(file)) { tables.push(file); continue; }
      let book = await researchApi.workbook(projectId, file);
      if (book.sheet === null) {
        const sheet = await new Promise<string | null>((resolve) => {
          answer.current = resolve; setChoice(book); setOpen(true);
        });
        if (sheet === null) return null;
        book = await researchApi.workbook(projectId, file, sheet);
      }
      tables.push(new File([book.text], `${file.name} [${book.sheet}].tsv`, { type: "text/tab-separated-values" }));
    }
    return tables;
  }

  const picker = <Dialog open={open} onClose={() => close(null)} fullWidth maxWidth="xs" aria-labelledby="workbook-sheets-title">
    <DialogTitle id="workbook-sheets-title" sx={{ overflowWrap: "anywhere" }}>{choice?.file}</DialogTitle>
    <DialogContent dividers sx={{ p: 0 }}>
      <List disablePadding aria-label={t("workbookSheets")}>
        {choice?.sheets.map((sheet) => <ListItemButton key={sheet} divider onClick={() => close(sheet)}>
          <ListItemText primary={sheet} slotProps={{ primary: { sx: { overflowWrap: "anywhere" } } }} />
        </ListItemButton>)}
      </List>
    </DialogContent>
    <DialogActions><Button onClick={() => close(null)}>{t("cancel")}</Button></DialogActions>
  </Dialog>;
  return { asTables, picker };
}
