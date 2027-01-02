"use client";

import { LabelMarkup, labelText } from "./label-markup";

import ZoomInRoundedIcon from "@mui/icons-material/ZoomInRounded";
import ZoomOutMapRoundedIcon from "@mui/icons-material/ZoomOutMapRounded";
import ZoomOutRoundedIcon from "@mui/icons-material/ZoomOutRounded";
import { Box, IconButton, Skeleton, Stack, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography } from "@mui/material";
import type { EChartsType } from "echarts";
import dynamic from "next/dynamic";
import { useLocale, useTranslations } from "next-intl";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import type { RenderPlan } from "@/domain/render-plan";

import { buildPlanOption, PLAN_FOOT, PLAN_HEIGHT as HEIGHT, PLAN_ZOOM_IDS, planHeight, planSelection, planText } from "./render-plan-option";

const ZOOM_STEP = 25;
const RENDERER = { renderer: "canvas" } as const;
const FULL_VIEW = { start: 0, end: 100 };
/** All that a plan says. The zoom is not among it and stays when another plan is drawn. */
const OF_THE_PLAN = ["title", "legend", "grid", "xAxis", "yAxis", "visualMap", "series"];
const ReactECharts = dynamic(() => import("echarts-for-react"), {
  ssr: false,
  loading: () => <Skeleton height={HEIGHT} variant="rounded" />,
});

type ZoomWindow = { start: number; end: number };

export function zoomedWindow(view: ZoomWindow, step: number): ZoomWindow {
  const half = Math.min(50, Math.max(1, (view.end - view.start) / 2 + step / 2));
  const middle = Math.min(100 - half, Math.max(half, (view.start + view.end) / 2));
  return { start: middle - half, end: middle + half };
}

export function RenderPlanChart({ fontFamily, label, onSelect, plan, selected, showParameterTables = true, over }: {
  label: string; onSelect: (observationIds: string[]) => void; plan: RenderPlan; selected: readonly string[];
  showParameterTables?: boolean;
  /** A CSS font list; the chart's own default without it. */
  fontFamily?: string;
  /** What lies on the drawing, given the chart that drew it. */
  over?: (chart: EChartsType) => ReactNode;
}) {
  const t = useTranslations("common");
  const zh = useLocale().startsWith("zh");
  const instance = useRef<EChartsType | null>(null);
  const shown = useRef({ plan, onSelect });
  const [ready, setReady] = useState<EChartsType | null>(null);
  const [view, setView] = useState<ZoomWindow>(FULL_VIEW);
  // Names, title and margins follow the width. Known before the first drawing, then after every resize.
  const [width, setWidth] = useState<number>();
  const measured = useCallback((box: HTMLElement | null) => { if (box?.clientWidth) setWidth(box.clientWidth); }, []);
  useEffect(() => { shown.current = { plan, onSelect }; }, [plan, onSelect]);
  const zoomed = view.start > 0 || view.end < 100;
  const height = planHeight(plan.disclosures.length);
  const option = useMemo(() => {
    const drawn = buildPlanOption({ fontFamily, plan, selected, zoomed, height, text: planText(zh), ...(width && { width }) });
    // Named for its plan, a mark of another plan replaces it whole instead of being merged with it.
    return { ...drawn, series: drawn.series.map((series) => "id" in series ? { ...series, id: `${plan.planHash}:${series.id}` } : series) };
  }, [fontFamily, height, plan, selected, width, zh, zoomed]);
  const events = useMemo(() => ({
    click: (params: { seriesIndex: number; dataIndex: number }) => {
      const ids = planSelection(shown.current.plan, params.seriesIndex, params.dataIndex);
      if (ids.length) shown.current.onSelect(ids);
    },
    finished: () => setWidth((known) => instance.current?.getWidth() || known),
    datazoom: () => {
      const zooms = (instance.current?.getOption().dataZoom ?? []) as Partial<ZoomWindow>[];
      const zoom = zooms.find((item) => (item.start ?? 0) > 0 || (item.end ?? 100) < 100);
      setView({ start: zoom?.start ?? 0, end: zoom?.end ?? 100 });
    },
  }), []);
  const apply = (next: ZoomWindow) => instance.current?.dispatchAction({
    type: "dataZoom", batch: PLAN_ZOOM_IDS.map((dataZoomId) => ({ dataZoomId, ...next })),
  });
  const onChartReady = (chart: EChartsType) => { instance.current = chart; setReady(chart); };
  return <Stack spacing={1}>
    <Box sx={{ position: "relative" }}>
      <Box
        aria-label={labelText(label)}
        data-plan-hash={plan.planHash}
        data-testid="render-plan-chart"
        ref={measured}
        role="img"
        sx={{ bgcolor: "white", minHeight: height, touchAction: "pan-y", width: "100%" }}
      >
        <ReactECharts
          notMerge={false}
          replaceMerge={OF_THE_PLAN}
          onChartReady={onChartReady}
          onEvents={events}
          option={option}
          opts={RENDERER}
          style={{ height, width: "100%" }}
        />
      </Box>
      {ready && over?.(ready)}
    </Box>
    {/* What the drawing discloses. The drawing gives up the room of further lines, so that the result below stays where it is. */}
    <Stack direction="row" sx={{ gap: 0.5, alignItems: "flex-start", minHeight: PLAN_FOOT }}>
      <Stack sx={{ flex: 1, minWidth: 0, pt: 0.75 }}>
        {plan.disclosures.map((text) => <Typography key={text} variant="caption"><LabelMarkup label={text} /></Typography>)}
      </Stack>
      <IconButton size="small" aria-label={t("zoomIn")} title={t("zoomIn")} onClick={() => apply(zoomedWindow(view, -ZOOM_STEP))}><ZoomInRoundedIcon fontSize="small" /></IconButton>
      <IconButton size="small" aria-label={t("zoomOut")} title={t("zoomOut")} disabled={!zoomed} onClick={() => apply(zoomedWindow(view, ZOOM_STEP))}><ZoomOutRoundedIcon fontSize="small" /></IconButton>
      <IconButton size="small" aria-label={t("resetView")} title={t("resetView")} disabled={!zoomed} onClick={() => apply(FULL_VIEW)}><ZoomOutMapRoundedIcon fontSize="small" /></IconButton>
    </Stack>
    {showParameterTables && plan.panels.flatMap((panel) => (panel.parameterTables ?? []).map((table, index) => (
      <TableContainer key={`${panel.id}:${index}`}>
        <Table aria-label={labelText(table.title)} size="small" sx={{ minWidth: 440, fontVariantNumeric: "tabular-nums" }}>
          <TableHead><TableRow>{table.columns.map((column, i) => (
            <TableCell key={column} scope="col" align={i < 2 ? "left" : "right"}><LabelMarkup label={column} /></TableCell>
          ))}</TableRow></TableHead>
          <TableBody>{table.rows.map(([group, parameter, estimate, interval], i) => (
            <TableRow key={`${group}:${parameter}:${i}`}>
              <TableCell><LabelMarkup label={group} /></TableCell>
              <TableCell component="th" scope="row"><LabelMarkup label={parameter} /></TableCell>
              <TableCell align="right" sx={{ whiteSpace: "nowrap" }}><LabelMarkup label={estimate} /></TableCell>
              <TableCell align="right" sx={{ whiteSpace: "nowrap" }}><LabelMarkup label={interval} /></TableCell>
            </TableRow>
          ))}</TableBody>
        </Table>
      </TableContainer>
    )))}
  </Stack>;
}
