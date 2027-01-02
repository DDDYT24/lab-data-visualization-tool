"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslations } from "next-intl";
import type { z } from "zod";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Button, Stack,
  Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography,
} from "@mui/material";

import { InfoTip } from "@/components/common/info-tip";
import { summaries } from "@/domain/capabilities";
import { dateText } from "@/domain/dates";
import { formatLevel, formatNumber, type Language } from "@/domain/methods-sentence";
import type { chartDetailsSchema, DrawnChart, ScientificChart, ScientificChartSpec } from "@/domain/research-charts";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { useRefusalText } from "@/lib/use-refusal-text";

type FitsAndAreas = z.infer<typeof chartDetailsSchema>["result"];

/** The fitted parameters and the areas: of a saved chart they are fetched, a drawing has them (`given`). */
export function ChartXYResults({ projectId, chartId, given, showFit, showAuc, language }: {
  projectId: string; chartId: string; given?: FitsAndAreas; showFit: boolean; showAuc: boolean; language: Language;
}) {
  const t = useTranslations("researchChart");
  const refusalText = useRefusalText();
  const [expanded, setExpanded] = useState(false);
  const [offset, setOffset] = useState(0);
  const aucOpen = showAuc && expanded;
  const details = useQuery({
    queryKey: ["chart-details", projectId, chartId],
    queryFn: ({ signal }) => researchChartApi.details(projectId, chartId, signal),
    enabled: !given && (showFit || aucOpen), staleTime: Infinity, retry: false,
  });
  const found = given ?? details.data?.result;
  const { fits, auc } = found ?? {};
  const pageSize = 100;
  const progress = details.isError
    ? <Alert severity="error" action={<Button size="small" onClick={() => void details.refetch()}>{t("retry")}</Button>}>
      {refusalText(details.error)}
    </Alert>
    : <Typography variant="body2" role="status">{t("loading")}</Typography>;
  return <Stack spacing={1.5}>
    {(showFit || aucOpen) && !found && progress}
    {showFit && fits && <TableContainer tabIndex={0}>
      <Table size="small" aria-label={t("fitParameters")} sx={{ fontVariantNumeric: "tabular-nums" }}>
        <TableHead><TableRow>
          <TableCell scope="col">{t("group")}</TableCell>
          <TableCell scope="col">{t("parameter")}</TableCell>
          <TableCell scope="col" align="right">{t("estimateSe")}</TableCell>
          <TableCell scope="col" align="right">{t("interval", { level: fits.confidence })}</TableCell>
        </TableRow></TableHead>
        <TableBody>{fits.curves.flatMap(({ group, parameters, undetermined }) => parameters.map((parameter) => (
          <TableRow key={JSON.stringify([group, parameter.name])}>
            <TableCell>{formatLevel(group, language)}</TableCell>
            <TableCell component="th" scope="row">
              {parameter.name}
              {undetermined?.includes(parameter.name)
                && <InfoTip label={t("undetermined", { name: parameter.name })}>{t("undeterminedTip")}</InfoTip>}
            </TableCell>
            <TableCell align="right" sx={{ whiteSpace: "nowrap" }}>{formatNumber(parameter.estimate)} ± {formatNumber(parameter.se)}</TableCell>
            <TableCell align="right" sx={{ whiteSpace: "nowrap" }}>[{formatNumber(parameter.lower)}, {formatNumber(parameter.upper)}]</TableCell>
          </TableRow>
        )))}</TableBody>
      </Table>
    </TableContainer>}
    {showFit && found && !fits && <Typography role="status">{t("detailsUnavailable")}</Typography>}
    {showAuc && <Accordion expanded={expanded} onChange={(_, next) => setExpanded(next)}>
      <AccordionSummary expandIcon={<ExpandMoreIcon />}>{t("auc")}</AccordionSummary>
      {aucOpen && <AccordionDetails>
        {found && !auc && <Typography role="status">{t("detailsUnavailable")}</Typography>}
        {found && auc && <Stack spacing={1}>
          {!!auc.missingInternalTimes?.length && <Alert severity="warning" role="status">
            {t("aucGaps", { count: auc.missingInternalTimes.length })}
          </Alert>}
          <TableContainer tabIndex={0}>
            <Table size="small" aria-label={t("auc")} sx={{ fontVariantNumeric: "tabular-nums" }}>
              <TableHead><TableRow>
                <TableCell scope="col">{t("group")}</TableCell>
                <TableCell scope="col">{t("experimentalUnit")}</TableCell>
                <TableCell scope="col" align="right">{t("xRange")}</TableCell>
                <TableCell scope="col" align="right">{t("baseline")}</TableCell>
                <TableCell scope="col" align="right">{found.xKind ? t("aucDays") : "AUC"}</TableCell>
              </TableRow></TableHead>
              <TableBody>{auc.units.slice(offset, offset + pageSize).map(({ group, experimentalUnit, area, baseline, x }) => (
                <TableRow key={JSON.stringify([group, experimentalUnit])}>
                  <TableCell>{formatLevel(group, language)}</TableCell>
                  <TableCell component="th" scope="row">{experimentalUnit}</TableCell>
                  <TableCell align="right" sx={{ whiteSpace: "nowrap" }}>[{x.map((place) => found.xKind ? dateText(place) : formatNumber(place)).join(", ")}]</TableCell>
                  <TableCell align="right">{formatNumber(baseline)}</TableCell>
                  <TableCell align="right">{formatNumber(area)}</TableCell>
                </TableRow>
              ))}</TableBody>
            </Table>
          </TableContainer>
          {auc.units.length > pageSize && <Stack direction="row" spacing={1} useFlexGap sx={{ alignItems: "center", flexWrap: "wrap" }}>
            <Button disabled={!offset} onClick={() => setOffset(offset - pageSize)}>{t("previous")}</Button>
            <Typography variant="body2">{offset + 1}–{Math.min(offset + pageSize, auc.units.length)} / {auc.units.length}</Typography>
            <Button disabled={offset + pageSize >= auc.units.length} onClick={() => setOffset(offset + pageSize)}>{t("next")}</Button>
          </Stack>}
        </Stack>}
      </AccordionDetails>}
    </Accordion>}
  </Stack>;
}

/** What was normalised, counted and summarised, group by group. */
export function ChartNumbers({ chart, spec, language }: { chart: ScientificChart | DrawnChart["chart"]; spec: ScientificChartSpec; language: Language }) {
  const t = (en: string, zh: string) => (language === "zh" ? zh : en);
  const summaryName = spec.summary !== "none" ? summaries[spec.summary]?.label[language] ?? spec.summary : "";
  return <>
    {chart.normalisation && <Typography variant="body2">
      {chart.normalisation.scale === "fold"
        ? t(`Normalised to ${chart.normalisation.control} (fold change)`, `归一化至 ${chart.normalisation.control}（倍数）`)
        : t(`Normalised to ${chart.normalisation.control} (percent of control)`, `归一化至 ${chart.normalisation.control}（对照百分比）`)} ·{" "}
      {chart.normalisation.by === "batch" ? t(`per batch (${chart.normalisation.divisors.length})`, `按批次（${chart.normalisation.divisors.length} 个）`) : t("over the chart", "全图")}
    </Typography>}
    {chart.groups.map((g, i) => <Typography variant="body2" key={i}>
      {g.label ?? t("Undeclared group", "未声明分组")} · {t("Independent units", "独立单位")}: {g.independentUnits ?? t("unknown", "未知")} ·{" "}
      {/* Without sample numbers in the table a 0 would read as data that were left out. */}
      {g.knownSamples > 0 && <>{t("Known samples", "已知样本")}: {g.knownSamples} · </>}{t("Observations", "观测")}: {g.observations}
      {(g.cells ?? [g]).map((cell) => {
        const interval = cell.interval?.map((end) => Number(end.toPrecision(8))).join(", ");
        const label = g.cells ? `${cell.label} · ` : "";
        return cell.summary !== null && <span key={cell.label ?? ""}>
          {` · ${label}${summaryName}=${Number(cell.summary.toPrecision(8))}${interval ? ` [${interval}]` : ""}${cell.summaryN === null ? "" : `, n=${cell.summaryN}`}`}
        </span>;
      })}
    </Typography>)}
    {chart.offsetCurves?.peakFit && <TableContainer tabIndex={0}>
      <Table size="small" aria-label={t("Peaks", "峰")} sx={{ fontVariantNumeric: "tabular-nums" }}>
        <TableHead><TableRow>
          <TableCell scope="col">{t("Curve", "曲线")}</TableCell>
          {[t("Centre ± SE", "中心 ± 标准误"), t("FWHM ± SE", "半高全宽 ± 标准误"), t("Area ± SE", "面积 ± 标准误")].map((name) => <TableCell key={name} scope="col" align="right">{name}</TableCell>)}
        </TableRow></TableHead>
        <TableBody>{chart.offsetCurves.peakFit.flatMap(({ group, fit, without }) => {
          const name = <TableCell component="th" scope="row">{group ?? t("Undeclared group", "未声明分组")}</TableCell>;
          if (without) return <TableRow key={JSON.stringify([group])}>{name}<TableCell colSpan={3} sx={{ color: "text.secondary" }}>{without[language]}</TableCell></TableRow>;
          return (fit?.components ?? []).map((peak) => <TableRow key={JSON.stringify([group, peak.position])}>
            {name}
            {(["centre", "width", "area"] as const).map((key) => <TableCell key={key} align="right" sx={{ whiteSpace: "nowrap" }}>{peak[key].text}</TableCell>)}
          </TableRow>);
        })}</TableBody>
      </Table>
    </TableContainer>}
    {chart.densityMethods.map((d, i) => <Typography variant="body2" key={i}>
      {d.group ?? t("Undeclared", "未声明")} · Gaussian KDE · h={Number(d.bandwidth.toPrecision(8))} ({d.bandwidthRule}) ·
      {d.scale} · {t("Support", "范围")}=[{d.support.map((v) => Number(v.toPrecision(6))).join(", ")}] ·
      {d.gridSize} {t("grid points; no boundary correction", "网格点；无边界校正")}
    </Typography>)}
  </>;
}
