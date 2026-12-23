"use client";

import CloseRoundedIcon from "@mui/icons-material/CloseRounded";
import { Alert, Box, Button, Drawer, IconButton, Stack, Typography } from "@mui/material";
import { useTranslations } from "next-intl";

import type { ChartOrigin } from "@/domain/research-charts";
import { useRefusalText } from "@/lib/use-refusal-text";

import { PreviewPreparation, ResearchPreparationSteps } from "./research-preparation-steps";
import { ResearchProjectList } from "./research-project-list";
import { ResearchQuality } from "./research-quality";
import { ResearchRevisions } from "./research-revisions";
import { useWording } from "./research-words";
import type { ResearchDetails } from "./use-research-details";
import type { ResearchProject } from "./use-research-project";

/** Everything about the data that is looked up rather than worked on: how they were prepared, what was found in them, and what is saved. */
export function ResearchDetailsDrawer({ project, details, open, chart, onClose, onDiscard }: {
  project: ResearchProject; details: ResearchDetails; open: boolean; chart: ChartOrigin | null; onClose: () => void; onDiscard: () => void;
}) {
  const text = useWording();
  const tt = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const { error, preview, busy, view, chartTableEntry, previewRunning, cancelPreview, applyPreview, reload } = project;
  return <Drawer anchor="right" open={open} onClose={onClose} transitionDuration={{ enter: 260, exit: 200 }}
    slotProps={{ paper: { role: "dialog", "aria-label": tt("details"), "aria-modal": true, sx: { width: "min(1080px, 100vw)", maxWidth: "100vw" } } }}>
    <Stack direction="row" sx={{ position: "sticky", top: 0, zIndex: 3, alignItems: "center", gap: 1, px: 2, py: 1, bgcolor: "background.paper", borderBottom: 1, borderColor: "divider" }}>
      <Typography component="h2" variant="h6" sx={{ flex: 1 }}>{tt("details")}</Typography>
      <IconButton aria-label={tt("closeDetails")} onClick={onClose}><CloseRoundedIcon /></IconButton>
    </Stack>
    <Stack spacing={2} sx={{ p: 2 }}>
      {/* The page behind says it too, but is covered while this is open. */}
      {!!error && <Alert severity="error" action={<Button color="inherit" size="small" onClick={() => void reload()}>{text("Reload saved status", "刷新已保存状态")}</Button>}>{refusalText(error)}</Alert>}
      {preview && <Alert severity="info" data-testid="preview-waiting" sx={{ "& .MuiAlert-action": { alignItems: "center", pt: 0 } }} action={<>
        <Button color="inherit" disabled={busy} onClick={onClose}>{text("Review field mapping", "返回检查字段映射")}</Button>
        <Button variant="contained" disabled={busy} onClick={() => void applyPreview()}>{text("Apply preview and save revision", "应用预览并保存版本")}</Button>
      </>}>{text("Preview — not applied", "预览：尚未应用")}</Alert>}
      <Box sx={{ display: "grid", gap: 2.5, alignItems: "start", gridTemplateColumns: "minmax(0,1fr)", "@media (min-width:1000px)": { gridTemplateColumns: "minmax(0,1fr) 300px" } }}>
        <ResearchQuality project={project} details={details} />
        <Stack spacing={2.5} sx={{ minWidth: 0 }}>
          {!chartTableEntry && <Stack spacing={1}>
            <ResearchPreparationSteps project={project} details={details} />
            {previewRunning ? <Button onClick={cancelPreview}>{text("Cancel preparation preview", "取消数据准备预览")}</Button>
              : <PreviewPreparation project={project} variant="outlined" />}
          </Stack>}
          {view && <ResearchRevisions project={project} chart={chart} onDiscard={onDiscard} />}
          <ResearchProjectList projectId={project.projectId} />
        </Stack>
      </Box>
    </Stack>
  </Drawer>;
}
