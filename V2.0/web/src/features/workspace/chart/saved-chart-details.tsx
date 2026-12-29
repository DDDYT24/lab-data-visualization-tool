"use client";

import { useLocale } from "next-intl";
import { Button, Stack, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography } from "@mui/material";

import type { ScientificChart, ScientificChartSpec } from "@/domain/research-charts";
import { DesktopPdfPreview } from "@/features/workspace/shared/desktop-pdf-preview";
import { ChartSourceTable } from "@/features/workspace/shared/research-chart-results";
import { TiffDownload } from "@/features/workspace/shared/tiff-download";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { ChartPreflight } from "./chart-preflight";

function useWords() {
  const zh = useLocale().startsWith("zh");
  return (en: string, cn: string) => zh ? cn : en;
}

/** The files of a saved chart, and under them their checks: what comes later moves no button. */
export function SavedChartExports({ projectId, chart: { id }, active }: { projectId: string; chart: ScientificChart; active: boolean }) {
  const t = useWords();
  return <Stack spacing={1.5}>
    <Stack direction="row" sx={{ flexWrap: "wrap", gap: 1 }}>
      {(["png", "svg", "pdf", "json"] as const).map((format) => <Button component="a" key={format}
        href={researchChartApi.artifact(projectId, id, format, true)} download>
        {t("Download", "下载")} {format.toUpperCase()}</Button>)}
      <DesktopPdfPreview href={researchChartApi.artifact(projectId, id, "pdf", false)} />
      <TiffDownload key={id} filename={`research-${id}.tiff`} load={(dpi) => researchChartApi.tiff(projectId, id, dpi)} />
    </Stack>
    {active && <ChartPreflight queryKey={[projectId, id]} load={(signal) => researchChartApi.preflight(projectId, id, signal)} />}
  </Stack>;
}

/** What a saved chart was made of: its pairs, and its source rows page by page. */
export function SavedChartSource({ chart, active, busy, selected, onPage }: {
  chart: ScientificChart; active: boolean; busy: boolean; selected: string[]; onPage: (offset: number) => Promise<void>;
}) {
  const t = useWords();
  const spec = chart.spec as ScientificChartSpec;
  return <>
    {!!chart.pairCount && <TableContainer tabIndex={0}><Table size="small" aria-label={t("Paired changes", "配对变化表")}>
      <TableHead><TableRow>{[t("Sample", "样本"), spec.pairTimes[0], spec.pairTimes[1],
        t("Second minus first", "第二次减第一次")].map((label, i) => <TableCell key={i}>{label}</TableCell>)}</TableRow></TableHead>
      <TableBody>{active && chart.pairs.map((pair) => <TableRow key={pair.sampleId}>
        <TableCell>{pair.sampleLabel}</TableCell><TableCell>{pair.first}</TableCell>
        <TableCell>{pair.second}</TableCell><TableCell>{pair.delta}</TableCell>
      </TableRow>)}</TableBody>
    </Table></TableContainer>}
    <Typography component="h3" variant="h6">{t("Chart source data", "图表来源数据")}</Typography>
    <ChartSourceTable rows={active ? chart.rows : []} sources={chart.sources} selected={selected} t={t} />
    <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap", alignItems: "center" }}>
      <Button disabled={busy || chart.offset === 0} onClick={() => void onPage(Math.max(0, chart.offset - 100))}>{t("Previous chart rows", "上一页图表数据")}</Button>
      <Typography>{chart.offset + 1}–{Math.min(chart.offset + 100, chart.totalRows)} / {chart.totalRows}</Typography>
      <Button disabled={busy || chart.offset + 100 >= chart.totalRows} onClick={() => void onPage(chart.offset + 100)}>{t("Next chart rows", "下一页图表数据")}</Button>
    </Stack>
  </>;
}
