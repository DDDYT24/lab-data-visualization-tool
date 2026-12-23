"use client";

import { Button, Dialog, DialogActions, DialogContent, DialogTitle, List, ListItemButton, ListItemText } from "@mui/material";
import { useTranslations } from "next-intl";
import { useEffect, useRef, useState } from "react";

import type { PrismFile, PrismTable } from "@/domain/research-preparation";
import { useRefusalText } from "@/lib/use-refusal-text";

/** Opens one data table of a Prism file; a file with one readable table needs no choice. */
export function ResearchPrismImport({ read, onOpen, disabled, offered }: {
  /** A file chosen on the home screen, opened as soon as it is here. */
  offered?: File;
  /** Reads the file, or resolves to null when that failed (the caller shows why). */
  read: (file: File) => Promise<PrismFile | null>;
  onOpen: (file: string, table: PrismTable) => void;
  disabled: boolean;
}) {
  const t = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const input = useRef<HTMLInputElement>(null);
  const [choice, setChoice] = useState<PrismFile | null>(null);
  const [open, setOpen] = useState(false);

  async function choose(file: File) {
    const found = await read(file);
    if (!found) return;
    if (found.tables.length === 1 && !found.tables[0].refusal) onOpen(found.file, found.tables[0]);
    else { setChoice(found); setOpen(true); }
  }
  const opened = useRef<File>(undefined);
  useEffect(() => {
    if (!offered || disabled || opened.current === offered) return;
    opened.current = offered;
    void choose(offered);
  });
  return <>
    <Button variant="outlined" disabled={disabled} sx={{ minHeight: 44 }} onClick={() => input.current?.click()}>{t("prismOpen")}</Button>
    <input ref={input} hidden type="file" accept=".pzfx,.prism,.pzf" aria-label={t("prismOpen")} disabled={disabled}
      onChange={(event) => {
        const file = event.target.files?.[0];
        event.target.value = "";
        if (file) void choose(file);
      }} />
    <Dialog open={open} onClose={() => setOpen(false)} fullWidth maxWidth="sm" aria-labelledby="prism-tables-title">
      <DialogTitle id="prism-tables-title" sx={{ overflowWrap: "anywhere" }}>{choice?.file}</DialogTitle>
      <DialogContent dividers sx={{ p: 0 }}>
        <List disablePadding aria-label={t("prismTables")}>
          {choice?.tables.map((table, index) => <ListItemButton key={index} divider disabled={table.refusal !== null}
            // The reason a table is not read has to stay legible.
            sx={{ "&.Mui-disabled": { opacity: 1, color: "text.secondary" } }}
            onClick={() => { setOpen(false); onOpen(choice.file, table); }}>
            <ListItemText primary={table.name} slotProps={{ primary: { sx: { overflowWrap: "anywhere" } } }}
              secondary={table.refusal ? refusalText(table.refusal) : t("prismShape", {
                type: t(`type.${table.tableType!}`), rows: table.cells.length - 1, columns: table.cells[0].length,
              })} />
          </ListItemButton>)}
        </List>
      </DialogContent>
      <DialogActions><Button onClick={() => setOpen(false)}>{t("cancel")}</Button></DialogActions>
    </Dialog>
  </>;
}
