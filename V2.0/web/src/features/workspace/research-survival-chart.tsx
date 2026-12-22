"use client";

import { ChartPreflight } from "./chart-preflight";
import { TiffDownload } from "./tiff-download";

import { LabelMarkup } from "@/components/common/label-markup";

import { Alert, Box, Button, FormControlLabel, Stack, Switch, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";
import { useState } from "react";

import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { InfoTip } from "@/components/common/info-tip";
import { formatNumber, formatP } from "@/domain/methods-sentence";
import { researchApi, type SurvivalChart, type SurvivalChartInput } from "@/lib/api/research-api";
import { tableHasValues } from "./research-table-entry";
import { useRefusalText } from "./use-refusal-text";

const formats = ["png", "svg", "pdf"] as const;
const noSelection: string[] = [];
const ignoreSelection = () => {};

export function ResearchSurvivalChart({ projectId, cells, struck, disabled }: {
  projectId: string; cells: string[][]; struck?: number[][]; disabled: boolean;
}) {
  const t = useTranslations("researchTable");
  const locale = useLocale().startsWith("zh") ? "zh" : "en";
  const refusalText = useRefusalText();
  const [confidenceBand, setConfidenceBand] = useState(true);
  const [showRisk, setShowRisk] = useState(true);
  const [pending, setPending] = useState<"preview" | "export" | null>(null);
  const [preview, setPreview] = useState<{ input: SurvivalChartInput; chart: SurvivalChart }>();
  const [problem, setProblem] = useState<{ input: SurvivalChartInput; error: unknown }>();
  const current = (input: SurvivalChartInput) =>
    input.cells === cells && input.struck === struck && input.confidenceBand === confidenceBand && input.locale === locale;
  const shown = preview && current(preview.input) ? preview : undefined;
  const locked = disabled || pending !== null;

  async function createPreview() {
    const input: SurvivalChartInput = { cells, confidenceBand, locale, ...(struck && { struck }) };
    setPending("preview");
    setProblem(undefined);
    setPreview(undefined);
    try {
      setPreview({ input, chart: await researchApi.survivalChart(projectId, input) });
    } catch (error) {
      setProblem({ input, error });
    } finally {
      setPending(null);
    }
  }

  async function download(input: SurvivalChartInput, format: (typeof formats)[number]) {
    setPending("export");
    setProblem(undefined);
    try {
      const blob = await researchApi.survivalChartArtifact(projectId, input, format);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `survival-chart.${format}`;
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      setProblem({ input, error });
    } finally {
      setPending(null);
    }
  }

  const panel = shown?.chart.plan.panels[0];
  const risk = panel?.riskTable;
  const test = shown?.chart.logRank;
  const survival = shown?.chart.analysis;
  const medianValue = (value: number | null) => value === null ? t("survivalNotReached") : formatNumber(value);
  return <Stack spacing={2}>
    <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap", alignItems: "center" }}>
      <FormControlLabel label={t("survivalConfidenceBand")} disabled={locked}
        control={<Switch checked={confidenceBand} onChange={(_, checked) => setConfidenceBand(checked)} />} />
      <InfoTip label={t("survivalMethod")}>{t("survivalMethodNote")}</InfoTip>
      <FormControlLabel label={t("survivalRiskPreview")} disabled={disabled}
        control={<Switch checked={showRisk} onChange={(_, checked) => setShowRisk(checked)} />} />
      <Button variant="contained" disabled={locked || !tableHasValues(cells)}
        onClick={() => void createPreview()}>{t(pending === "preview" ? "countComputing" : "countPreview")}</Button>
    </Stack>
    {problem && current(problem.input) && <Alert severity="error">{refusalText(problem.error)}</Alert>}
    {shown && <>
      <RenderPlanChart key={shown.chart.plan.planHash} label={t("survivalMethod")} onSelect={ignoreSelection}
        plan={shown.chart.plan} selected={noSelection} />
      {showRisk && panel && risk && <Box sx={{ overflowX: "auto", maxWidth: "100%" }}>
        <Table size="small" sx={{ "& td": { fontVariantNumeric: "tabular-nums" } }}>
          <caption style={{ captionSide: "top" }}><LabelMarkup label={risk.title} /></caption>
          <TableHead><TableRow>
            <TableCell scope="col">{t("survivalGroup")}</TableCell>
            {panel.axes.x.ticks.map((tick) => <TableCell key={tick.value} scope="col" align="right"><LabelMarkup label={tick.label} /></TableCell>)}
          </TableRow></TableHead>
          <TableBody>{risk.rows.map((row) => <TableRow key={row.group}>
            <TableCell component="th" scope="row" sx={{ color: row.color, whiteSpace: "nowrap" }}><LabelMarkup label={row.group} /></TableCell>
            {row.counts.map((count, index) => <TableCell key={panel.axes.x.ticks[index]?.value} align="right">{count}</TableCell>)}
          </TableRow>)}</TableBody>
        </Table>
      </Box>}
      {test && <Typography variant="body2">{t("survivalTest", {
        df: test.df, statistic: formatNumber(test.statistic.value), p: formatP(test.p),
      })}</Typography>}
      {shown.chart.logRankRefusal && <Alert severity="info">{refusalText(shown.chart.logRankRefusal)}</Alert>}
      {survival && <TableContainer>
        <Table size="small" aria-label={t("survivalMedian")} sx={{ fontVariantNumeric: "tabular-nums" }}>
          <TableHead><TableRow>
            <TableCell scope="col">{t("survivalGroup")}</TableCell>
            <TableCell scope="col" align="right">{t("survivalMedian")}</TableCell>
            <TableCell scope="col" align="right">{t("survivalMedianInterval", { level: survival.confidence })}</TableCell>
          </TableRow></TableHead>
          <TableBody>{survival.curves.map(({ group, median }) => <TableRow key={group}>
            <TableCell component="th" scope="row"><LabelMarkup label={group} /></TableCell>
            <TableCell align="right">{medianValue(median.value)}</TableCell>
            <TableCell align="right">{median.lower === null && median.upper === null
              ? "—" : `[${medianValue(median.lower)}, ${medianValue(median.upper)}]`}</TableCell>
          </TableRow>)}</TableBody>
        </Table>
      </TableContainer>}
      <ChartPreflight queryKey={[projectId, shown.chart.plan.planHash]}
        load={(signal) => researchApi.tableChartPreflight(projectId, { ...shown.input, tableType: "survival" }, signal)} />
      <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap" }}>
        <TiffDownload disabled={locked} filename="survival-chart.tiff" load={dpi => researchApi.survivalChartArtifact(projectId, shown.input, "tiff", dpi)} />
        {formats.map((format) => <Button key={format} disabled={locked} onClick={() => void download(shown.input, format)}>
          {t("countDownload", { format: format.toUpperCase() })}</Button>)}
      </Stack>
    </>}
  </Stack>;
}
