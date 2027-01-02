"use client";

import { ChartPreflight } from "./chart-preflight";

import { Alert, Button, MenuItem, Stack, TextField, Typography } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";
import { useState } from "react";

import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { formatNumber, formatP } from "@/domain/methods-sentence";
import { countChartStyles, researchApi, type CountChart, type CountChartInput, type CountChartStyle } from "@/lib/api/research-api";
import { isRefusal } from "@/lib/api/labviz-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { twoByTwo } from "@/domain/table-draft";
import { TiffDownload } from "@/features/workspace/shared/tiff-download";
import { useDrawing } from "./use-drawing";
import { useRefusalText } from "@/lib/use-refusal-text";

const formats = ["png", "svg", "pdf"] as const;
const noSelection: string[] = [];
const ignoreSelection = () => {};

export function ResearchCountChart({ projectId, cells, struck, disabled, fisher, onFisher, onCaptured }: {
  projectId: string; cells: string[][]; struck?: number[][]; disabled: boolean;
  /** Fisher's exact test chosen; the linked workbook's notice computes the same test. */
  fisher: boolean; onFisher: (fisher: boolean) => void; onCaptured?: () => void;
}) {
  const t = useTranslations("researchTable");
  const locale = useLocale().startsWith("zh") ? "zh" : "en";
  const refusalText = useRefusalText();
  const [style, setStyle] = useState<CountChartStyle>("stacked");
  const [bars, setBars] = useState<"rows">();
  const [tried, setTried] = useState<CountChartInput>();
  const [pending, setPending] = useState<"preview" | "export" | "capture" | null>(null);
  const [captured, setCaptured] = useState<string>();
  const [preview, setPreview] = useState<{ input: CountChartInput; chart: CountChart }>();
  const [problem, setProblem] = useState<{ input: CountChartInput; error: unknown }>();
  // Like the API's count grid, ignore spare rows and columns after the last populated cell.
  const offered = twoByTwo(cells, struck);
  const method = offered && fisher ? "fisher_exact" : undefined;
  const current = (input: CountChartInput) =>
    input.cells === cells && input.struck === struck && input.style === style && input.bars === bars && input.locale === locale && input.method === method;
  const shown = preview && current(preview.input) ? preview : undefined;
  /** What stands on the screen: the drawing before, until the new one is there. */
  const drawn = shown ?? (problem ? undefined : preview);
  const analysis = drawn?.chart.analysis;
  const locked = disabled || pending !== null;
  const filled = cells.slice(1).some((row) => row.slice(1).some((cell) => cell.trim()));

  async function createPreview(asked = true) {
    const input: CountChartInput = { cells, style, locale, ...(bars && { bars }), ...(method && { method }), ...(struck && { struck }) };
    setPending("preview");
    setProblem(undefined);
    setTried(input);
    try {
      setPreview({ input, chart: await researchApi.countChart(projectId, input) });
    } catch (error) {
      setPreview(undefined);
      // A table that is not finished is told so when its chart is asked for.
      if (asked || !isRefusal(error)) setProblem({ input, error });
    } finally {
      setPending(null);
    }
  }

  useDrawing(!locked && filled && !(tried && current(tried)), () => void createPreview(false));
  const names = { columns: cells[0]?.slice(1) ?? [], rows: cells.slice(1).map((row) => row[0] ?? "") };

  async function capture(input: CountChartInput, planHash: string) {
    setPending("capture");
    setProblem(undefined);
    try {
      await researchFigureApi.captureCounts(projectId, input);
      setCaptured(planHash);
      onCaptured?.();
    } catch (error) {
      setProblem({ input, error });
    } finally {
      setPending(null);
    }
  }

  async function download(input: CountChartInput, format: (typeof formats)[number]) {
    setPending("export");
    setProblem(undefined);
    try {
      const file = await researchApi.countChartArtifact(projectId, input, format);
      const url = URL.createObjectURL(file);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `count-chart.${format}`;
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      setProblem({ input, error });
    } finally {
      setPending(null);
    }
  }

  return <Stack spacing={2}>
    <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap", alignItems: "center" }}>
      <TextField select size="small" label={t("countStyle")} value={style} disabled={locked}
        onChange={(event) => setStyle(event.target.value as CountChartStyle)}>
        {countChartStyles.map((value) => <MenuItem key={value} value={value}>{t(`countStyles.${value}`)}</MenuItem>)}
      </TextField>
      <TextField select size="small" label={t("countBars")} value={bars ?? "columns"} disabled={locked} sx={{ maxWidth: 240 }}
        onChange={(event) => setBars(event.target.value === "rows" ? "rows" : undefined)}>
        {(["columns", "rows"] as const).map((value) => <MenuItem key={value} value={value}>
          {names[value].map((name) => name.trim()).filter(Boolean).join(locale === "zh" ? "、" : ", ") || t(`countBarsOf.${value}`)}</MenuItem>)}
      </TextField>
      {offered && <TextField select size="small" label={t("countMethod")} value={method ?? "chi_square"} disabled={locked}
        onChange={(event) => onFisher(event.target.value === "fisher_exact")}>
        <MenuItem value="chi_square">{t("countChiSquare")}</MenuItem>
        <MenuItem value="fisher_exact">{t("countFisher")}</MenuItem>
      </TextField>}
      <Button variant="contained" disabled={locked || !filled}
        onClick={() => void createPreview()}>{t(pending === "preview" ? "countComputing" : "countPreview")}</Button>
    </Stack>
    {problem && current(problem.input) && <Alert severity="error">{refusalText(problem.error)}</Alert>}
    {drawn && <Stack spacing={2} aria-busy={!shown} sx={{ opacity: shown ? 1 : 0.5, transition: "opacity 140ms ease", "@media (prefers-reduced-motion: reduce)": { transition: "none" } }}>
      <RenderPlanChart label={t(`countStyles.${drawn.input.style}`)} onSelect={ignoreSelection}
        plan={drawn.chart.plan} selected={noSelection} />
      {analysis?.method === "fisher_exact" && <Typography variant="body2">{t("countFisherResult", { p: formatP(analysis.p) })}</Typography>}
      {analysis && analysis.method !== "fisher_exact" && <>
        <Typography variant="body2">{t("countTest", {
          df: analysis.df, statistic: formatNumber(analysis.statistic.value), p: formatP(analysis.p),
        })}{analysis.yatesApplied ? ` ${t("countYates")}` : ""}</Typography>
        {analysis.lowExpectedCounts && <Alert severity="warning" role="status">{analysis.minExpectedCount === undefined
          ? t("countLowExpected") : t("countLowExpectedMinimum", { minimum: formatNumber(analysis.minExpectedCount) })}</Alert>}
      </>}
      <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap" }}>
        <Button variant="outlined" disabled={locked || !shown || captured === drawn.chart.plan.planHash}
          onClick={() => void capture(drawn.input, drawn.chart.plan.planHash)}>
          {t(captured === drawn.chart.plan.planHash ? "countInFigures" : "countUseInFigure")}</Button>
        <TiffDownload disabled={locked || !shown} filename="count-chart.tiff" load={dpi => researchApi.countChartArtifact(projectId, drawn.input, "tiff", dpi)} />
        {formats.map((format) => <Button key={format} disabled={locked || !shown} onClick={() => void download(drawn.input, format)}>
          {t("countDownload", { format: format.toUpperCase() })}</Button>)}
      </Stack>
      {/* Its answer comes later: above the downloads it would push them away. */}
      <ChartPreflight queryKey={[projectId, drawn.chart.plan.planHash]}
        load={(signal) => researchApi.tableChartPreflight(projectId, drawn.input, signal)} />
    </Stack>}
  </Stack>;
}
