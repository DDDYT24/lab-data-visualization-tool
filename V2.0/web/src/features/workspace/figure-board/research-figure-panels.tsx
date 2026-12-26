"use client";

import { useEffect, useState } from "react";
import { Alert, Box, Skeleton } from "@mui/material";
import { useLocale } from "next-intl";

import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { CHART_HEIGHT } from "@/components/common/render-plan-option";
import { RiskTable } from "@/components/common/risk-table";
import { densePointThreshold } from "@/domain/chart-render-contract";
import type { FigureFont } from "@/domain/figure-spec";
import type { RenderPlan } from "@/domain/render-plan";
import type { FigureInteraction } from "@/domain/research-figure-board";
import { researchFigureApi } from "@/lib/api/research-figure-api";

/** Panels a browser can draw: they have a plan and hold no more points than a single chart. */
export function interactivePanels(panels: FigureInteraction["panels"]) {
  return (panels ?? []).filter((panel) => panel.planHash && (panel.observations ?? 0) <= densePointThreshold);
}

// Browsers on Windows have no DejaVu Sans; Verdana is the closest in shape and width.
const FONT_STACKS: Record<FigureFont, string> = {
  "DejaVu Sans": "\"DejaVu Sans\", Verdana, sans-serif",
  Arial: "Arial, sans-serif",
  "Times New Roman": "\"Times New Roman\", serif",
};

export function ResearchFigurePanels({ boardId, font, labels, onSelect, projectId, selected }: {
  boardId: string; font: FigureFont; labels: string[]; onSelect: (ids: string[]) => void; projectId: string; selected: string[];
}) {
  const zh = useLocale().startsWith("zh");
  const key = `${boardId}:${labels.join("")}`;
  const [loaded, setLoaded] = useState<{ key: string; plans: (RenderPlan | null)[] } | null>(null);
  useEffect(() => {
    let mounted = true;
    void Promise.all(labels.map((label) => researchFigureApi.panelPlan(projectId, boardId, label).catch(() => null)))
      .then((plans) => { if (mounted) setLoaded({ key: `${boardId}:${labels.join("")}`, plans }); });
    return () => { mounted = false; };
  // The joined key stands for the labels array, which is rebuilt on every render.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [boardId, projectId, key]);
  if (loaded?.key !== key) return <Skeleton height={CHART_HEIGHT} variant="rounded" />;
  return <Box sx={{ display: "grid", gap: 2, gridTemplateColumns: { xs: "minmax(0, 1fr)", lg: "repeat(2, minmax(0, 1fr))" } }}>
    {loaded.plans.map((plan, index) => plan ? <Box key={plan.planHash} sx={{ minWidth: 0 }}>
      <RenderPlanChart fontFamily={FONT_STACKS[font]} label={plan.panels[0]!.title} onSelect={onSelect} plan={plan} selected={selected} />
      <RiskTable plan={plan} />
    </Box> : <Alert key={labels[index]} severity="warning" role="status">
        {zh ? `面板 ${labels[index]}：交互视图暂不可用，导出不受影响。` : `Panel ${labels[index]}: interactive view unavailable; exports are unaffected.`}
      </Alert>)}
  </Box>;
}
