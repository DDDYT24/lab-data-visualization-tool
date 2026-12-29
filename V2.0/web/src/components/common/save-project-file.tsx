"use client";

import { Alert, Box, Button, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle, Snackbar } from "@mui/material";
import { useTranslations } from "next-intl";
import { useState } from "react";

import type { ProjectFileLeftOut } from "@/domain/api-contract";
import { labvizApi } from "@/lib/api/labviz-api";
import { PROJECT_FILE } from "@/lib/file-policy";
import { saveBlob } from "@/lib/save-blob";
import { useRefusalText } from "@/lib/use-refusal-text";

type Project = { id: string; title: string; unsaved: boolean };
type Saving = Project & { leftOut: ProjectFileLeftOut | null; writing: boolean };

/** Saves a project as one file. It asks only when something of the project would not be in it. */
export function useSaveProjectFile() {
  const t = useTranslations("projectFile");
  const refusalText = useRefusalText();
  const [saving, setSaving] = useState<Saving | null>(null);
  // The dialog keeps its words while it closes.
  const [asked, setAsked] = useState<Saving | null>(null);
  const [error, setError] = useState<unknown>(null);

  async function write(project: Project) {
    setSaving({ ...project, leftOut: null, writing: true });
    try {
      saveBlob(await labvizApi.projectFile(project.id), `${project.title}${PROJECT_FILE}`);
    } catch (cause) {
      setError(cause);
    }
    setSaving(null);
  }

  async function save(project: Project) {
    if (saving) return;
    setError(null);
    setSaving({ ...project, leftOut: null, writing: true });
    try {
      const leftOut = await labvizApi.projectFileLeftOut(project.id);
      if (!project.unsaved && !leftOut.quickPlot && !leftOut.panels && !leftOut.outputs && !leftOut.templates && !leftOut.workbook) return await write(project);
      const question = { ...project, leftOut, writing: false };
      setAsked(question);
      setSaving(question);
    } catch (cause) {
      setError(cause);
      setSaving(null);
    }
  }

  const leftOut = asked?.leftOut;
  const dialog = <>
    <Dialog open={!!saving && !saving.writing} onClose={() => setSaving(null)} aria-labelledby="save-file-title" maxWidth="xs" fullWidth>
      <DialogTitle id="save-file-title">{t("leftOut")}</DialogTitle>
      <DialogContent>
        <Box component="ul" sx={{ m: 0, pl: 2.5, display: "grid", gap: 0.75 }}>
          {asked?.unsaved && <li>{t("unsaved")}</li>}
          {leftOut?.quickPlot && <li>{t("quickPlot")}</li>}
          {!!leftOut?.panels && <li>{t("panels", { panels: leftOut.panels, figures: leftOut.figures })}</li>}
          {leftOut?.workbook && <li>{t("workbook", { file: leftOut.workbook })}</li>}
          {!!leftOut?.templates && <li>{t("templates", { count: leftOut.templates })}</li>}
          {!!leftOut?.outputs && <li>{t("outputs", { count: leftOut.outputs })}</li>}
        </Box>
      </DialogContent>
      <DialogActions>
        <Button onClick={() => setSaving(null)}>{t("cancel")}</Button>
        <Button variant="contained" autoFocus onClick={() => saving && void write(saving)}>{t("save")}</Button>
      </DialogActions>
    </Dialog>
    <Snackbar open={!!saving?.writing} message={<Box sx={{ display: "flex", alignItems: "center", gap: 1.5 }}><CircularProgress color="inherit" size={16} />{t("saving")}</Box>} />
    <Snackbar open={error !== null} onClose={(_, reason) => { if (reason !== "clickaway") setError(null); }}>
      <Alert severity="error" variant="filled" onClose={() => setError(null)}>{error === null ? "" : refusalText(error)}</Alert>
    </Snackbar>
  </>;
  return { save: (project: Project) => void save(project), dialog };
}
