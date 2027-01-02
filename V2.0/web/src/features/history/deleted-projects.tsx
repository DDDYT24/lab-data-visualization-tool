"use client";

import DeleteOutlineRoundedIcon from "@mui/icons-material/DeleteOutlineRounded";
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Stack, Typography } from "@mui/material";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslations } from "next-intl";
import { useState } from "react";

import { forgetDesktopProject, takeBackDesktopProject } from "@/components/layout/desktop-session";
import type { ProjectSummary } from "@/domain/api-contract";
import { labvizApi } from "@/lib/api/labviz-api";
import { forgetHandoff, takeBackHandoff } from "@/lib/handoff";
import { useRefusalText } from "@/lib/use-refusal-text";

const SECTION = "deleted-projects";

/** Takes a deleted project back, and brings both lists up to date. */
export function useRestoreProject() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (projectId: string) => labvizApi.restoreProject(projectId),
    onSuccess: (_result, projectId) => { takeBackDesktopProject(projectId); takeBackHandoff(projectId); },
    onSettled: () => Promise.all([
      client.invalidateQueries({ queryKey: ["projects"] }), client.invalidateQueries({ queryKey: ["deleted-projects"] }),
    ]),
  });
}

const useDeletedProjects = () => useQuery({
  queryKey: ["deleted-projects"], queryFn: ({ signal }) => labvizApi.listDeletedProjects(signal), refetchOnMount: "always",
});

/** Leads from the top of the list to the deleted projects below it. */
export function DeletedProjectsLink() {
  const t = useTranslations("history");
  const count = useDeletedProjects().data?.projects.length;
  return count ? <Button size="small" color="inherit" startIcon={<DeleteOutlineRoundedIcon />} onClick={() => {
    const section = document.getElementById(SECTION)!;
    section.focus({ preventScroll: true });
    section.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }}>{t("deletedCount", { count })}</Button> : null;
}

/** The projects that can still be restored; nothing where there is none. */
export function DeletedProjects() {
  const t = useTranslations("history");
  const refusalText = useRefusalText();
  const client = useQueryClient();
  const { data, dataUpdatedAt, error, refetch } = useDeletedProjects();
  const restore = useRestoreProject();
  const [removing, setRemoving] = useState<ProjectSummary | null>(null);
  const remove = useMutation({
    mutationFn: (projectId: string) => labvizApi.purgeProject(projectId),
    onSuccess: (_result, projectId) => {
      forgetDesktopProject(projectId);
      forgetHandoff(projectId);
      setRemoving(null);
      return client.invalidateQueries({ queryKey: ["deleted-projects"] });
    },
  });
  if (error) return <Alert severity="warning" action={<Button color="inherit" size="small" onClick={() => void refetch()}>{t("retry")}</Button>}>{t("deletedUnavailable")}</Alert>;
  if (!data?.projects.length) return null;
  const daysLeft = (project: ProjectSummary) => Math.max(1, Math.ceil((new Date(project.purgeAfter!).getTime() - dataUpdatedAt) / 86_400_000));
  return <Box component="section" id={SECTION} tabIndex={-1} aria-labelledby="deleted-title" data-testid="deleted-projects" sx={{ outline: "none", scrollMarginTop: 80 }}>
    <Typography component="h2" id="deleted-title" sx={{ fontSize: 18, fontWeight: 700, mb: 1 }}>{t("deletedProjects")}</Typography>
    {restore.isError && <Alert severity="error" sx={{ mb: 1 }}>{refusalText(restore.error)}</Alert>}
    <Box component="ul" sx={{ listStyle: "none", m: 0, p: 0, border: 1, borderColor: "divider", borderRadius: "12px", bgcolor: "background.paper", overflow: "hidden" }}>
      {data.projects.map((project) => <Stack key={project.id} component="li" direction="row" useFlexGap sx={{ alignItems: "center", flexWrap: "wrap", gap: 1, px: 2, py: 1, "& + &": { borderTop: 1, borderColor: "divider" } }}>
        <Typography sx={{ flex: "1 1 180px", minWidth: 0, overflowWrap: "anywhere", fontWeight: 600 }} variant="body2">{project.title}</Typography>
        <Typography color="text.secondary" sx={{ fontVariantNumeric: "tabular-nums" }} variant="body2">{t("deletedDaysLeft", { days: daysLeft(project) })}</Typography>
        <Stack direction="row" spacing={1} sx={{ ml: "auto" }}>
        <Button size="small" loading={restore.isPending && restore.variables === project.id} disabled={restore.isPending} onClick={() => restore.mutate(project.id)}
          aria-label={t("restoreNamed", { title: project.title })}>{t("restore")}</Button>
        <Button size="small" color="error" disabled={restore.isPending} onClick={() => { remove.reset(); setRemoving(project); }}
          aria-label={t("deleteNowNamed", { title: project.title })}>{t("deleteNow")}</Button>
        </Stack>
      </Stack>)}
    </Box>
    <Dialog open={!!removing} onClose={() => { if (!remove.isPending) setRemoving(null); }} aria-labelledby="delete-now-title">
      <DialogTitle id="delete-now-title">{t("deleteNowTitle")}</DialogTitle>
      <DialogContent>
        <DialogContentText>{t("deleteNowBody", { title: removing?.title ?? "" })}</DialogContentText>
        {remove.isError && <Alert severity="error" sx={{ mt: 2 }}>{refusalText(remove.error)}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button disabled={remove.isPending} onClick={() => setRemoving(null)}>{t("cancel")}</Button>
        <Button color="error" variant="contained" loading={remove.isPending} onClick={() => removing && remove.mutate(removing.id)}>{t("deleteNow")}</Button>
      </DialogActions>
    </Dialog>
  </Box>;
}
