"use client";

import { ChartPreflight } from "./chart-preflight";

import { LabelMarkup } from "@/components/common/label-markup";

import { Alert, Button, FormControlLabel, Stack, Switch, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, TextField, Typography } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";
import { useRef, useState } from "react";

import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { InfoTip } from "@/components/common/info-tip";
import { RiskTable } from "@/components/common/risk-table";
import { formatNumber } from "@/domain/methods-sentence";
import { researchApi, type SurvivalChart, type SurvivalChartInput } from "@/lib/api/research-api";
import { isRefusal } from "@/lib/api/labviz-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { tableHasValues } from "@/domain/table-draft";
import { TiffDownload } from "@/features/workspace/shared/tiff-download";
import { useFirstDrawing } from "./use-first-drawing";
import { useRefusalText } from "@/lib/use-refusal-text";

const formats = ["png", "svg", "pdf"] as const;
const noSelection: string[] = [];
const ignoreSelection = () => {};

export function ResearchSurvivalChart({ projectId, cells, struck, disabled, onCaptured }: {
  projectId: string; cells: string[][]; struck?: number[][]; disabled: boolean; onCaptured?: () => void;
}) {
  const t = useTranslations("researchTable");
  const locale = useLocale().startsWith("zh") ? "zh" : "en";
  const refusalText = useRefusalText();
  const [confidenceBand, setConfidenceBand] = useState(true);
  const [showRisk, setShowRisk] = useState(true);
  const [timeUnit, setTimeUnit] = useState("");
  const named = useRef("");
  const [pending, setPending] = useState<"preview" | "export" | "capture" | null>(null);
  const [captured, setCaptured] = useState<string>();
  const [preview, setPreview] = useState<{ input: SurvivalChartInput; chart: SurvivalChart }>();
  const [problem, setProblem] = useState<{ input: SurvivalChartInput; error: unknown }>();
  const current = (input: SurvivalChartInput) =>
    input.cells === cells && input.struck === struck && input.confidenceBand === confidenceBand && input.locale === locale
    && (input.timeUnit ?? "") === timeUnit;
  const shown = preview && current(preview.input) ? preview : undefined;
  const locked = disabled || pending !== null;

  /** A unit that was named meanwhile is on no picture yet. */
  function settle(input: SurvivalChartInput) {
    setPending(null);
    if (named.current !== (input.timeUnit ?? "")) void createPreview(true, named.current);
  }

  async function createPreview(asked = true, unit = timeUnit) {
    const input: SurvivalChartInput = { cells, confidenceBand, locale, ...(unit && { timeUnit: unit }), ...(struck && { struck }) };
    setPending("preview");
    setProblem(undefined);
    setPreview(undefined);
    try {
      setPreview({ input, chart: await researchApi.survivalChart(projectId, input) });
    } catch (error) {
      // A table that is not finished is told so when its chart is asked for.
      if (asked || !isRefusal(error)) setProblem({ input, error });
    } finally {
      settle(input);
    }
  }

  useFirstDrawing(!locked, tableHasValues(cells), () => void createPreview(false));

  function nameUnit(typed: string) {
    const unit = typed.trim();
    if (unit === timeUnit) return;
    setTimeUnit(unit);
    named.current = unit;
    if (!locked && tableHasValues(cells)) void createPreview(true, unit);
  }

  async function capture(input: SurvivalChartInput, planHash: string) {
    setPending("capture");
    setProblem(undefined);
    try {
      await researchFigureApi.captureSurvival(projectId, input);
      setCaptured(planHash);
      onCaptured?.();
    } catch (error) {
      setProblem({ input, error });
    } finally {
      settle(input);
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
      settle(input);
    }
  }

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
      <TextField size="small" label={t("survivalTimeUnit")} defaultValue="" disabled={disabled} sx={{ width: 130 }}
        slotProps={{ htmlInput: { maxLength: 32 } }} onBlur={(event) => nameUnit(event.target.value)}
        onKeyDown={(event) => { if (event.key === "Enter") nameUnit((event.target as HTMLInputElement).value); }} />
      <Button variant="contained" disabled={locked || !tableHasValues(cells)}
        onClick={() => void createPreview()}>{t(pending === "preview" ? "countComputing" : "countPreview")}</Button>
    </Stack>
    {problem && current(problem.input) && <Alert severity="error">{refusalText(problem.error)}</Alert>}
    {shown && <>
      <RenderPlanChart key={shown.chart.plan.planHash} label={t("survivalMethod")} onSelect={ignoreSelection}
        plan={shown.chart.plan} selected={noSelection} />
      {showRisk && <RiskTable plan={shown.chart.plan} />}
      {test && <Typography variant="body2">{t("survivalTest", {
        df: test.df, statistic: formatNumber(test.statistic.value), p: test.pText,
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
        <Button variant="outlined" disabled={locked || captured === shown.chart.plan.planHash}
          onClick={() => void capture(shown.input, shown.chart.plan.planHash)}>
          {t(captured === shown.chart.plan.planHash ? "countInFigures" : "countUseInFigure")}</Button>
        <TiffDownload disabled={locked} filename="survival-chart.tiff" load={dpi => researchApi.survivalChartArtifact(projectId, shown.input, "tiff", dpi)} />
        {formats.map((format) => <Button key={format} disabled={locked} onClick={() => void download(shown.input, format)}>
          {t("countDownload", { format: format.toUpperCase() })}</Button>)}
      </Stack>
    </>}
  </Stack>;
}
