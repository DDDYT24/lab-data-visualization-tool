"use client";

import { useState } from "react";
import { useTranslations } from "next-intl";
import { Alert, Button, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Typography } from "@mui/material";

import { researchReuseApi as api, type SavedOutput } from "@/lib/api/research-reuse-api";
import { useRefusalText } from "@/lib/use-refusal-text";

/** Saves a figure with its complete data tables, after saying that they are included. */
export function ReproductionBundle({ projectId, board, disabled, onSaved }: {
  projectId: string; board: string; disabled: boolean; onSaved: (output: SavedOutput) => void;
}) {
  const t = useTranslations("reproductionBundle");
  const refusalText = useRefusalText();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [saved, setSaved] = useState<{ board: string; left: string[] } | null>(null);

  async function save() {
    setBusy(true); setError(null); setSaved(null);
    try {
      const { notReproducible, ...output } = await api.saveBundle(projectId, board);
      onSaved(output); setSaved({ board, left: notReproducible }); setOpen(false);
    } catch (cause) { setError(cause); } finally { setBusy(false); }
  }

  return <>
    <Button variant="outlined" sx={{ alignSelf: "flex-start" }} disabled={disabled || !board} onClick={() => { setError(null); setOpen(true); }}>{t("save")}</Button>
    {/* Says what was saved for the chosen figure, not for one chosen before. */}
    <Typography role="status" hidden={saved?.board !== board}>{saved?.board === board && t("saved")}</Typography>
    {saved?.board === board && saved.left.length > 0 && <Alert severity="info">{t("classic", { panels: saved.left.join(", ") })}</Alert>}
    <Dialog open={open} onClose={() => { if (!busy) setOpen(false); }} aria-labelledby="reproduction-title" aria-describedby="reproduction-data">
      <DialogTitle id="reproduction-title">{t("title")}</DialogTitle>
      <DialogContent>
        <DialogContentText id="reproduction-data">{t("data")}</DialogContentText>
        {!!error && <Alert severity="error" sx={{ mt: 2 }}>{refusalText(error)}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button disabled={busy} onClick={() => setOpen(false)}>{t("cancel")}</Button>
        <Button variant="contained" loading={busy} onClick={() => void save()}>{t("confirm")}</Button>
      </DialogActions>
    </Dialog>
  </>;
}
