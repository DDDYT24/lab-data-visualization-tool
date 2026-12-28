"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useLocale } from "next-intl";
import { Alert, Box, Button, ButtonBase, CircularProgress, Dialog, DialogActions, DialogContent, DialogTitle, Skeleton, TextField, Typography } from "@mui/material";
import SsidChartRoundedIcon from "@mui/icons-material/SsidChartRounded";
import { focusRing, moves, still } from "@/components/common/styles";
import type { FigureSources } from "@/domain/research-figure-board";
import { labvizApi } from "@/lib/api/labviz-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { LaterWork } from "@/features/workspace/shared/later-work";
import { useRefusalText } from "@/lib/use-refusal-text";

type Chart = FigureSources["charts"][number];

/** Chooses a saved chart of another project: the project by its name, then the chart by its picture. */
export function OtherProjectChart({ projectId, nameOf, onBrought, onClose }: {
  projectId: string; nameOf: (chart: Chart) => string; onBrought: (chartId: string) => Promise<void>; onClose: () => void;
}) {
  const zh = useLocale().startsWith("zh");
  const t = (en: string, cn: string) => zh ? cn : en;
  const refusalText = useRefusalText();
  const [search, setSearch] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const [bringing, setBringing] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const projects = useQuery({ queryKey: ["projects"], queryFn: ({ signal }) => labvizApi.listProjects(signal), refetchOnMount: "always" });
  const words = search.trim().toLocaleLowerCase();
  const others = (projects.data?.projects ?? []).filter(({ id }) => id !== projectId)
    .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  const found = others.filter(({ title }) => title.toLocaleLowerCase().includes(words));
  // The search never leaves charts on show whose project it hides.
  const project = found.find(({ id }) => id === picked) ?? found[0];
  const charts = useQuery({
    queryKey: ["figure-sources", project?.id], queryFn: () => researchFigureApi.sources(project!.id), enabled: !!project, refetchOnMount: "always",
  });
  async function bring(chart: Chart) {
    setBringing(chart.id); setError(null);
    try { await onBrought((await researchFigureApi.bring(projectId, project!.id, chart.id)).id); }
    catch (cause) { setError(cause); setBringing(null); }
  }
  const failed = error ?? projects.error ?? charts.error;
  return <Dialog open fullWidth maxWidth="md" onClose={() => { if (!bringing) onClose(); }} aria-labelledby="other-project-title">
    <DialogTitle id="other-project-title">{t("Chart from another project", "使用其他项目的图")}</DialogTitle>
    <DialogContent sx={{ display: "grid", gridTemplateColumns: { xs: "minmax(0, 1fr)", sm: "232px minmax(0, 1fr)" }, gap: 2, height: { sm: 480 }, overflow: { sm: "hidden" } }}>
      {!!failed && <Alert severity="error" sx={{ gridColumn: "1 / -1" }}>{refusalText(failed)}</Alert>}
      {projects.data && !others.length
        ? <Typography color="text.secondary">{t("There is no other project yet.", "还没有其他项目。")}</Typography>
        : <>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 1, minHeight: 0 }}>
            <TextField size="small" autoFocus label={t("Find a project", "查找项目")} value={search} disabled={!!bringing} onChange={(event) => setSearch(event.target.value)} sx={{ mt: 1 }} />
            <Box component="ul" aria-label={t("Projects", "项目")} aria-busy={projects.isPending} sx={{ listStyle: "none", m: 0, p: 0, overflowY: "auto", minHeight: 0, maxHeight: { xs: 180, sm: "none" } }}>
              {found.map((item) => <li key={item.id}>
                <ButtonBase disabled={!!bringing} aria-pressed={item.id === project?.id} onClick={() => { setPicked(item.id); setError(null); }} sx={{
                  width: "100%", justifyContent: "flex-start", textAlign: "left", px: 1.25, py: 1, borderRadius: "8px", fontSize: 14, overflowWrap: "anywhere", transition: moves,
                  "&:hover": { bgcolor: "action.hover" }, "&[aria-pressed=true]": { bgcolor: "action.selected", fontWeight: 600 }, "&.Mui-focusVisible": { ...focusRing, outlineOffset: -2 }, ...still,
                }}>{item.title}</ButtonBase>
              </li>)}
            </Box>
          </Box>
          <Box data-testid="other-project-charts" aria-busy={charts.isPending} sx={{ overflowY: "auto", minHeight: 0, p: 1, display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(180px, 1fr))", gap: 1.5, alignContent: "start" }}>
            {!!project && charts.isPending && [0, 1, 2].map((at) => <Skeleton key={at} variant="rounded" height={168} />)}
            {charts.data?.charts.map((chart) => <ButtonBase key={chart.id} disabled={!!bringing} aria-label={nameOf(chart)} onClick={() => void bring(chart)} sx={{
              display: "block", textAlign: "left", p: 1, borderRadius: "12px", border: 1, borderColor: "divider", transition: moves, position: "relative",
              "&:hover": { bgcolor: "action.hover", transform: "scale(1.02)" }, "&:active": { transform: "scale(.99)" }, "&.Mui-focusVisible": focusRing,
              ...(bringing && bringing !== chart.id && { opacity: 0.45 }), ...still,
            }}>
              {/* A captured chart has no picture of its own until a figure draws it. */}
              {chart.legacy
                ? <Box aria-hidden="true" sx={{ aspectRatio: "1.4", borderRadius: "8px", bgcolor: "action.hover", display: "grid", placeItems: "center", color: "text.secondary" }}><SsidChartRoundedIcon /></Box>
                : <Box component="img" src={researchChartApi.artifact(project!.id, chart.id, "png", false, true, 480)} alt="" loading="lazy" decoding="async"
                  sx={{ display: "block", width: "100%", aspectRatio: "1.4", objectFit: "cover", objectPosition: "top", bgcolor: "white", borderRadius: "8px" }} />}
              <Typography component="span" sx={{ display: "block", mt: 0.75, fontSize: 13, fontWeight: 600, overflowWrap: "anywhere" }}>{nameOf(chart)}</Typography>
              {bringing === chart.id && <CircularProgress size={24} aria-label={t("Adding the chart", "正在加入图")} sx={{ position: "absolute", top: "calc(50% - 24px)", left: "calc(50% - 12px)" }} />}
            </ButtonBase>)}
            {!!charts.data?.later && <Box sx={{ gridColumn: "1 / -1" }}><LaterWork of="charts" count={charts.data.later} /></Box>}
            {(charts.data && !charts.data.later && !charts.data.charts.length || projects.data && !found.length) && <Typography color="text.secondary" sx={{ gridColumn: "1 / -1" }}>
              {found.length ? t("This project has no saved chart.", "这个项目没有已保存的图。") : t("No project has this name.", "没有这个名称的项目。")}</Typography>}
          </Box>
        </>}
    </DialogContent>
    <DialogActions><Button disabled={!!bringing} onClick={onClose}>{t("Cancel", "取消")}</Button></DialogActions>
  </Dialog>;
}
