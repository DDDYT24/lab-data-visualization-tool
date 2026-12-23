"use client";

import { useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslations } from "next-intl";
import type { z } from "zod";
import ContentCopyRoundedIcon from "@mui/icons-material/ContentCopyRounded";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, ButtonBase, IconButton, Paper, Stack,
  Table, TableBody, TableCell, TableContainer, TableHead, TableRow,
  Tooltip, Typography,
} from "@mui/material";

import { InfoTip } from "@/components/common/info-tip";
import { copyText } from "@/features/help/copy-text";
import { methods, summaries } from "@/domain/capabilities";
import {
  adjustmentName, analysisMethodLabel, comparisonName, estimateName, formatDf, formatInterval, formatLevel, formatNumber, formatP, formatPValue, methodsSentence, notComparedText,
  termName,
  type FactorNames, type Language,
} from "@/domain/methods-sentence";
import type { Analysis, Level, Normalisation } from "@/domain/research-analysis";
import type { chartDetailsSchema, DrawnChart, ScientificChart, ScientificChartSpec } from "@/domain/research-charts";
import { shownUnit, sourceCell } from "@/domain/research-preparation";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { useRefusalText } from "./use-refusal-text";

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
        <TableBody>{fits.curves.flatMap(({ group, parameters }) => parameters.map((parameter) => (
          <TableRow key={JSON.stringify([group, parameter.name])}>
            <TableCell>{formatLevel(group, language)}</TableCell>
            <TableCell component="th" scope="row">{parameter.name}</TableCell>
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
        {auc && <Stack spacing={1}>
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
                <TableCell scope="col" align="right">AUC</TableCell>
              </TableRow></TableHead>
              <TableBody>{auc.units.slice(offset, offset + pageSize).map(({ group, experimentalUnit, area, baseline, x }) => (
                <TableRow key={JSON.stringify([group, experimentalUnit])}>
                  <TableCell>{formatLevel(group, language)}</TableCell>
                  <TableCell component="th" scope="row">{experimentalUnit}</TableCell>
                  <TableCell align="right" sx={{ whiteSpace: "nowrap" }}>[{formatNumber(x[0])}, {formatNumber(x[1])}]</TableCell>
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
      {g.label ?? t("Undeclared group", "未声明分组")} · {t("Independent units", "独立单位")}: {g.independentUnits ?? t("unknown", "未知")} ·
      {t("Known samples", "已知样本")}: {g.knownSamples} · {t("Observations", "观测")}: {g.observations}
      {(g.cells ?? [g]).map((cell) => {
        const interval = cell.interval?.map((end) => Number(end.toPrecision(8))).join(", ");
        const label = g.cells ? `${cell.label} · ` : "";
        return cell.summary !== null && <span key={cell.label ?? ""}>
          {` · ${label}${summaryName}=${Number(cell.summary.toPrecision(8))}${interval ? ` [${interval}]` : ""}, n=${cell.summaryN}`}
        </span>;
      })}
    </Typography>)}
    {chart.densityMethods.map((d, i) => <Typography variant="body2" key={i}>
      {d.group ?? t("Undeclared", "未声明")} · Gaussian KDE · h={Number(d.bandwidth.toPrecision(8))} ({d.bandwidthRule}) ·
      {d.scale} · {t("Support", "范围")}=[{d.support.map((v) => Number(v.toPrecision(6))).join(", ")}] ·
      {d.gridSize} {t("grid points; no boundary correction", "网格点；无边界校正")}
    </Typography>)}
  </>;
}

export function ChartSourceTable({ rows, sources, selected = [], t }: {
  rows: ScientificChart["rows"]; sources: ScientificChart["sources"]; selected?: string[]; t: (en: string, zh: string) => string;
}) {
  return (<TableContainer tabIndex={0}><Table size="small" sx={{ minWidth: 760 }} aria-label={t("Chart source data", "图表来源数据")}>
          <TableHead><TableRow>{[t("Sample / unit", "样本／独立单位"), t("Group / time", "分组／时间"),
            t("Value / reported", "值／原始报告"), t("State / exclusion", "状态／排除"), t("Source cells", "来源单元格")]
            .map((label) => <TableCell key={label}>{label}</TableCell>)}</TableRow></TableHead>
          <TableBody>{rows.map((row) => <TableRow key={row.id} selected={selected.includes(row.id)}>
            <TableCell>{row.sampleLabel ?? "?"} / {row.experimentalUnit ?? "?"}</TableCell>
            <TableCell>{row.group ?? "?"} / {row.time ?? "—"}</TableCell>
            <TableCell>{row.value ?? "—"} {shownUnit(row.unit)}<br />{row.reportedText} {shownUnit(row.reportedUnit)}</TableCell>
            <TableCell>{row.state} / {row.exclusionReason ?? "—"}</TableCell>
            <TableCell>{row.lineage.map((cell, i) => <Box key={i}>
              {sourceCell(cell, sources.find((source) => source.id === cell.sourceId)?.name ?? "")}
            </Box>)}</TableCell>
          </TableRow>)}</TableBody>
        </Table></TableContainer>);
}

/** A compared level, bracketed when it holds a space ("Control − (Diet + drug)"), as emmeans does. */
function compared(level: Level, language: Language) {
  const text = formatLevel(level, language);
  return /\s/.test(text) ? `(${text})` : text;
}

/** What a row of comparisons compares: "Control − Drug", after the level it was made at. */
export function contrastName({ groups, at }: { groups: [Level, Level]; at?: Level }, language: Language) {
  const contrast = `${compared(groups[0], language)} − ${compared(groups[1], language)}`;
  return at === undefined ? contrast : `${formatLevel(at, language)}: ${contrast}`;
}

const estimateText = (value: number, lower: number | null, upper: number | null, level: number, language: Language) =>
  [formatNumber(value), formatInterval(lower, upper, level, language)].filter(Boolean).join(" ");

/** The stored test of a saved chart: its numbers, its comparisons, the checks and the sentence. */
export type Comparison = { pair: [Level, Level]; at: Level };

export function singleComparison(analysis: Analysis, pairTimes: string[]): Comparison | null {
  if (analysis.result.p === null) return null;
  const family = methods[analysis.method]?.family;
  const groups = analysis.groups.map((entry) => entry.group);
  const pair = family === "paired_readings" ? pairTimes : family === "two_groups" ? groups : [];
  return pair.length === 2 ? { pair: [pair[0]!, pair[1]!], at: family === "paired_readings" ? groups[0] ?? null : null } : null;
}

function sameComparison(a: Comparison | null, b: Comparison | null) {
  return !!a && !!b && a.at === b.at && a.pair[0] === b.pair[0] && a.pair[1] === b.pair[1];
}

/** What a reader has to know before trusting the numbers of a test. */
export function TestNotices({ analysis, language }: { analysis: Analysis; language: Language }) {
  const t = (en: string, zh: string) => (language === "zh" ? zh : en);
  const { missing } = analysis.result;
  return <>
    {analysis.repeats && <Alert severity="warning" role="status">{t(
      `The test counts ${analysis.repeats.observations} values from ${analysis.repeats.units} experimental units toward n.`,
      `检验将来自 ${analysis.repeats.units} 个实验单位的 ${analysis.repeats.observations} 个值计入 n。`)}</Alert>}
    {analysis.method === "mixed_model" && analysis.parameters.method === "repeated_anova" && <Alert severity="info" role="status" data-testid="chart-test-mixed">{t(
      "Some units have no reading at some levels, so a mixed model was fitted.", "部分单位在某些水平没有读数，因此改用混合模型。")}</Alert>}
    {missing?.dropOut && <Alert severity="warning" role="status" data-testid="chart-test-drop-out">{t(
      `${missing.leftEarly} units have no readings after some level. The mixed model is valid only if they left for reasons unrelated to their values.`,
      `${missing.leftEarly} 个单位从某个水平起不再有读数。只有退出原因与其数值无关时，混合模型的结果才成立。`)}</Alert>}
    {analysis.ec50NotCompared && <Alert severity="info" role="status">{notComparedText(analysis.ec50NotCompared, language)}</Alert>}
  </>;
}

const focusOutline = { outline: "2px solid", outlineOffset: -2, outlineColor: "primary.main" };

export function ChartTestResults({ analysis, normalisation, spec, names, language, canSelect, onSelect, selection, noticesShown = false }: {
  /** The notices stand elsewhere on the screen. */
  noticesShown?: boolean;
  analysis: Analysis; normalisation: Normalisation | null | undefined; names: FactorNames; language: Language;
  canSelect?: (comparison: Comparison) => boolean; onSelect?: (comparison: Comparison) => void; selection?: Comparison | null;
  spec: { pairTimes: string[]; normalise?: { control: string; scale: "fold" | "percent" } | null };
}) {
  const t = (en: string, zh: string) => (language === "zh" ? zh : en);
  const ec50 = analysis.method.startsWith("ec50_");
  const [copied, setCopied] = useState<"done" | "failed" | null>(null);
  const sentenceRef = useRef<HTMLElement>(null);
  const [picked, setPicked] = useState<Comparison | null>(null);
  const [focused, setFocused] = useState<Comparison | null>(null);
  const current = selection === undefined ? picked : selection;
  const result = analysis.result;
  const comparisons = result.comparisons;
  const selectable = (comparison: Comparison | null) =>
    comparison && (!canSelect || canSelect(comparison)) ? comparison : null;
  const primaryComparison = onSelect ? selectable(singleComparison(analysis, spec.pairTimes)) : null;
  const choices = onSelect ? comparisons?.rows.map((row) => selectable({ pair: row.groups, at: row.at ?? null })) ?? [] : [];
  const firstChoice = choices.findIndex((choice) => choice !== null);
  const grid = choices.length > 1 && firstChoice >= 0;
  const focusedIndex = choices.findIndex((choice) => sameComparison(choice, focused));
  const selectedIndex = choices.findIndex((choice) => sameComparison(choice, current));
  const tabStop = focusedIndex >= 0 ? focusedIndex : selectedIndex >= 0 ? selectedIndex : firstChoice;

  function choose(comparison: Comparison) {
    if (selection === undefined) setPicked(comparison);
    onSelect?.(comparison);
  }

  function comparisonButton(comparison: Comparison | null, label: ReactNode) {
    return comparison ? <ButtonBase type="button" aria-pressed={sameComparison(current, comparison)}
      onClick={() => choose(comparison)}
      sx={{ font: "inherit", textAlign: "left", "&.Mui-focusVisible": focusOutline }}>
      {label}
    </ButtonBase> : label;
  }

  function gridRowProps(comparison: Comparison, index: number) {
    const selected = sameComparison(current, comparison);
    return { tabIndex: index === tabStop ? 0 : -1, selected, "aria-selected": selected,
      onFocus: () => setFocused(comparison),
      onClick: (event: MouseEvent<HTMLTableRowElement>) => {
        event.currentTarget.focus();
        choose(comparison);
      },
      sx: { cursor: "pointer", "&:focus-visible": focusOutline },
      onKeyDown: (event: KeyboardEvent<HTMLTableRowElement>) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          choose(comparison);
        }
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          const rows = Array.from(event.currentTarget.parentElement?.querySelectorAll<HTMLTableRowElement>("tr[tabindex]") ?? []);
          const next = rows.indexOf(event.currentTarget) + (event.key === "ArrowDown" ? 1 : -1);
          rows[next]?.focus();
        }
      } };
  }
  const label = analysisMethodLabel(analysis, language);
  const sentence = methodsSentence(analysis, spec, names, language, normalisation?.by === "batch");
  const cellName = (group: Analysis["groups"][number]) => group.level === undefined
    ? formatLevel(group.group, language) : `${formatLevel(group.group, language)} / ${formatLevel(group.level, language)}`;
  // Data without groups (an association) need only the count.
  const sizes = analysis.groups.length === 1 && analysis.groups[0]!.group === null ? String(analysis.groups[0]!.n)
    : analysis.groups.map((group) => `${cellName(group)} ${group.n}`).join(" · ");
  const estimate = result.estimate;
  // A design of several effects has no single estimate; its n per cell goes under the table.
  const single = result.statistic !== null && result.p !== null;
  const checks = analysis.assumptions;
  // Tukey-Kramer and Games-Howell rows carry no statistic.
  const statistics = !!comparisons?.rows.some((row) => row.statistic !== null);
  // The shared copy (desktop host, then the clipboard, then the document); where all refuse, the
  // sentence is selected so Ctrl+C copies it.
  const copy = () => {
    void copyText(sentence).then((done) => {
      if (!done && sentenceRef.current) window.getSelection()?.selectAllChildren(sentenceRef.current);
      setCopied(done ? "done" : "failed");
    });
  };
  return <Stack spacing={1.5} data-testid="chart-test-results">
    <Typography component="h3" variant="h6">{ec50 ? t("EC50 comparison", "EC50 比较") : t("Statistics", "统计检验")}</Typography>
    {!noticesShown && <TestNotices analysis={analysis} language={language} />}
    {result.curveEc50s ? <TableContainer tabIndex={0}>
      <Table size="small" aria-label={t("EC50 of each curve", "各曲线的 EC50")} sx={{ "& td": { whiteSpace: "nowrap" } }}>
        <TableHead><TableRow>
          {[t("Group", "分组"), "EC50", `${formatNumber(result.curveEc50s[0]!.level * 100)}% ${t("CI", "置信区间")}`, "n"].map((name) => <TableCell key={name}>{name}</TableCell>)}
        </TableRow></TableHead>
        <TableBody>{result.curveEc50s.map((curve, index) => <TableRow key={index}>
          <TableCell>{formatLevel(curve.group, language)}</TableCell>
          <TableCell>{formatNumber(curve.ec50)}</TableCell>
          <TableCell>[{formatNumber(curve.lower)}, {formatNumber(curve.upper)}]</TableCell>
          <TableCell>{analysis.groups[index]!.n}</TableCell>
        </TableRow>)}</TableBody>
      </Table>
    </TableContainer> : <TableContainer tabIndex={0}>
      <Table size="small" aria-label={t("Test results", "检验结果")} sx={{ minWidth: single ? 600 : 420, "& td:nth-of-type(-n+4)": { whiteSpace: "nowrap" } }}>
        <TableHead><TableRow>
          {[single ? t("Test", "检验") : t("Effect", "效应"), t("Statistic", "统计量"), "df", "P",
            ...(single ? [t("Estimate", "效应量"), "n"] : [])].map((name) => <TableCell key={name}>{name}</TableCell>)}
        </TableRow></TableHead>
        <TableBody>
          {single && result.statistic && result.p !== null && <TableRow selected={sameComparison(current, primaryComparison)}>
            <TableCell>{comparisonButton(primaryComparison, label)}</TableCell>
            <TableCell>{result.statistic.name} = {formatNumber(result.statistic.value)}</TableCell>
            <TableCell>{formatDf(result.df)}</TableCell>
            <TableCell>{formatPValue(result.p)}{result.exact !== null && ` (${result.exact ? t("exact", "精确") : t("approximate", "近似")})`}</TableCell>
            <TableCell>{estimate ? `${estimateName(estimate.name, language)} ${estimateText(estimate.value, estimate.lower, estimate.upper, estimate.level, language)}` : "—"}</TableCell>
            <TableCell>{sizes}</TableCell>
          </TableRow>}
          {result.effects?.map((effect) => <TableRow key={effect.term}>
            <TableCell>{termName(effect.term, analysis, names, language)}</TableCell>
            <TableCell>F = {formatNumber(effect.statistic.value)}</TableCell>
            <TableCell>{formatDf(effect.df)}{effect.epsilon !== null && effect.epsilon !== undefined && ` (ε = ${formatNumber(effect.epsilon)})`}</TableCell>
            <TableCell>{formatPValue(effect.p)}</TableCell>
          </TableRow>)}
        </TableBody>
      </Table>
    </TableContainer>}
    {!single && !result.curveEc50s && <Typography variant="body2" color="text.secondary">n: {sizes}</Typography>}
    {comparisons && <>
      <Typography variant="body2" sx={{ fontWeight: 600 }}>
        {comparisonName(comparisons.method, language)}
        {comparisons.adjustment && ` · ${adjustmentName(comparisons.adjustment, language)}`}
        {comparisons.intervalAdjustment && comparisons.intervalAdjustment !== comparisons.adjustment &&
          ` · ${t("intervals: ", "区间：")}${adjustmentName(comparisons.intervalAdjustment, language)}`}
      </Typography>
      <TableContainer tabIndex={0}>
        <Table size="small" role={grid ? "grid" : undefined} aria-label={t("Comparisons", "多重比较")} sx={{ minWidth: 640, "& td:not(:nth-of-type(2))": { whiteSpace: "nowrap" } }}>
          <TableHead><TableRow>
            {[t("Comparison", "比较"), t("Difference", "差值"), ...(statistics ? [t("Statistic", "统计量")] : []), t("P (adjusted)", "P（校正后）"),
              ...(comparisons.rows.some((row) => row.pUnadjusted !== null) ? [t("P (unadjusted)", "P（未校正）")] : [])]
              .map((name) => <TableCell key={name}>{name}</TableCell>)}
          </TableRow></TableHead>
          <TableBody>{comparisons.rows.map((row, index) => {
            const choice = choices[index] ?? null;
            const label = contrastName(row, language);
            return <TableRow key={index} {...(grid && choice
              ? gridRowProps(choice, index) : { selected: sameComparison(current, choice) })}>
              <TableCell>{grid ? label : comparisonButton(choice, label)}</TableCell>
              <TableCell>{row.estimate === null ? "—" : estimateText(row.estimate, row.lower, row.upper, analysis.parameters.confidence, language)}</TableCell>
              {statistics && <TableCell>{row.statistic === null ? "—" : formatNumber(row.statistic)}{row.df !== undefined && ` (df ${formatNumber(row.df)})`}</TableCell>}
              <TableCell>{formatPValue(row.p)}</TableCell>
              {row.pUnadjusted !== null && <TableCell>{formatPValue(row.pUnadjusted)}</TableCell>}
            </TableRow>;
          })}</TableBody>
        </Table>
      </TableContainer>
    </>}
    {checks && <Stack direction="row" spacing={0.5} sx={{ alignItems: "flex-start" }}>
      <Box>
        {checks.normality.map((entry, index) => <Typography key={index} variant="body2" color="text.secondary">
          Shapiro-Wilk · {cellName(entry)} (n = {entry.n}): {entry.shapiroWilk
            ? `W = ${formatNumber(entry.shapiroWilk.statistic)}, P ${formatP(entry.shapiroWilk.p)}`
            : t("not computed", "未计算")}
        </Typography>)}
        {checks.brownForsythe && <Typography variant="body2" color="text.secondary">
          Brown-Forsythe: F({formatDf(checks.brownForsythe.df)}) = {formatNumber(checks.brownForsythe.statistic)}, P {formatP(checks.brownForsythe.p)}
        </Typography>}
      </Box>
      <InfoTip label={t("About the assumption checks", "关于前提检验")}>{t(
        "Shown for reference; they never choose the test. Shapiro-Wilk needs 3 to 5000 values that vary.",
        "仅供参考，不用于选择检验方法。Shapiro-Wilk 需要 3 至 5000 个有变化的数值。")}</InfoTip>
    </Stack>}
    <Paper variant="outlined" sx={{ p: 1.5 }}>
      <Stack direction="row" spacing={1} sx={{ alignItems: "flex-start" }}>
        <Typography ref={sentenceRef} variant="body2" sx={{ flex: 1 }} data-testid="methods-sentence">{sentence}</Typography>
        <Tooltip title={copied === "done" ? t("Copied", "已复制") : copied === "failed" ? t("Selected: press Ctrl+C to copy", "已选中，按 Ctrl+C 复制") : t("Copy methods sentence", "复制方法说明")}>
          <IconButton size="small" aria-label={t("Copy methods sentence", "复制方法说明")} onClick={copy}>
            <ContentCopyRoundedIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Stack>
      {copied && <Typography role="status" variant="caption" color={copied === "done" ? "success.main" : "error.main"}>
        {copied === "done" ? t("Copied", "已复制") : t("Selected: press Ctrl+C to copy", "已选中，按 Ctrl+C 复制")}
      </Typography>}
    </Paper>
  </Stack>;
}
