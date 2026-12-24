"use client";

import { Chip, Stack } from "@mui/material";
import { useLocale } from "next-intl";
import { figureGenerationLabels, figureLayoutLabels, type FigureWorkspaceState } from "./figure-workspace-state";

export function FigureStatus({ state }: { state: FigureWorkspaceState }) {
  const language = useLocale().startsWith("zh") ? 1 : 0;
  return <Stack direction="row" useFlexGap spacing={1} role="status" aria-label={language ? "组合图保存与生成" : "Figure persistence and generation"}
    sx={{ alignItems: "center", minWidth: 0 }} data-testid="figure-status">
    <Chip size="small" variant="outlined" color={state.layout === "saveFailed" ? "error" : state.layout === "draft" ? "warning" : "primary"} label={figureLayoutLabels[state.layout][language]} />
    <Chip size="small" variant="outlined" color={state.generation === "ready" ? "success" : state.generation === "failed" ? "error" : "default"} label={figureGenerationLabels[state.generation][language]} />
  </Stack>;
}
