"use client";

import { TiffDownload } from "./tiff-download";

import { useEffect, useRef, useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Autocomplete, Box, Button, Checkbox, FormControlLabel,
  MenuItem, Paper, Skeleton, Stack, Table, TableBody, TableCell, TableContainer, TableHead, TableRow,
  TextField, Typography,
} from "@mui/material";
import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { layerKinds, layers, methods, summaries, summaryKeys } from "@/domain/capabilities";
import { chartSettingsEdit, newChartSettings, storedChartSettings, type ChartSettings, type Normalise } from "@/domain/chart-settings";
import { methodsFor } from "@/domain/research-analysis";
import { type ChartHistory, type ScientificChart, type ScientificChartSpec } from "@/domain/research-charts";
import { shownUnit, sourceCell } from "@/domain/research-preparation";
import { densePointThreshold, geometryContract } from "@/domain/chart-render-contract";
import type { RenderPlan } from "@/domain/render-plan";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { useDesktopDraft, desktopDraftValue } from "./desktop-session";
import { DesktopPdfPreview } from "./desktop-pdf-preview";
import { ChartConditions } from "./chart-conditions";
import { ChartPreflight } from "./chart-preflight";
import { ChartSourceTable, ChartTestResults, ChartXYResults } from "./research-chart-results";
import { ChartTestSettings, ChartXYSettings, ResearchLabelField } from "./research-chart-test";
import { EditHistoryButtons, useEditHistory } from "./use-edit-history";
import { sameValue } from "@/domain/edit-history";
import { useRefusalText } from "./use-refusal-text";

/** Interactive when the chart has a plan a browser can hold; otherwise the frozen PNG. */
function ChartPreview({ alt, chart, onSelect, projectId, selected, spec, showFit, language }: {
  alt: string; chart: ScientificChart; onSelect: (ids: string[]) => void; projectId: string; selected: string[];
  spec: ScientificChartSpec; showFit: boolean; language: "en" | "zh";
}) {
  const interactive = chart.hasPlan && chart.observations <= densePointThreshold;
  const [loaded, setLoaded] = useState<{ chartId: string; plan: RenderPlan | null } | null>(null);
  useEffect(() => {
    if (!interactive) return;
    let mounted = true;
    researchChartApi.plan(projectId, chart.id).then(
      (plan) => { if (mounted) setLoaded({ chartId: chart.id, plan }); },
      () => { if (mounted) setLoaded({ chartId: chart.id, plan: null }); },
    );
    return () => { mounted = false; };
  }, [chart.id, interactive, projectId]);
  const current = loaded?.chartId === chart.id ? loaded : null;
  if (interactive && !current) return <Skeleton height={440} variant="rounded" />;
  const plan = interactive ? current?.plan : null;
  const fitInPlan = showFit && spec.locale === language && !!plan?.panels.some((panel) => panel.parameterTables?.length);
  return <Stack spacing={1}>
    {plan ? <RenderPlanChart key={plan.planHash} label={alt} onSelect={onSelect} plan={plan}
      selected={selected} showParameterTables={!spec.fit || fitInPlan} />
      : <>
        {interactive && <Alert severity="warning" role="status">{language === "zh"
          ? "交互视图暂不可用，显示已保存的图片。" : "Interactive view unavailable; showing the saved image."}</Alert>}
        <Box component="img" src={researchChartApi.artifact(projectId, chart.id, "png", false, true)}
          alt={alt} sx={{ width: "100%", height: "auto", bgcolor: "white" }} />
      </>}
    {(spec.fit || spec.auc) && <ChartXYResults key={chart.id} projectId={projectId} chartId={chart.id}
      showFit={!!spec.fit && showFit && !fitInPlan} showAuc={!!spec.auc} language={language} />}
  </Stack>;
}

export function ResearchChartWorkspace({ projectId, revisionId, active = true, pending, onSaved, refreshKey = 0, mapping, groups = [], levels = [], fitGroupCount }: {
  mapping?: Record<string, string | null>; groups?: string[]; levels?: string[]; fitGroupCount?: number;
  active?: boolean; projectId: string; revisionId: string | null; pending: boolean; onSaved?: () => void; refreshKey?: number;
}) {
  const zh = useLocale().startsWith("zh");
  const t = (en: string, cn: string) => zh ? cn : en;
  const xyText = useTranslations("researchChart");
  const language = zh ? "zh" : "en";
  const [settings, setSettings] = useState<ChartSettings>(newChartSettings);
  const { pointRendering, kind, title, seed, summary, summaryUnit, first, second, bandwidth, scale, points, test, mu,
    fitModel, compareEc50, showFitParameters, aucEnabled, normalise, groupOrder, levelOrder, conditions } = settings;
  const [history, setHistory] = useState<ChartHistory>({ charts: [] });
  const [chart, setChart] = useState<ScientificChart | null>(null);
  const [selection, setSelection] = useState<{ chartId: string; ids: string[] } | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const refusalText = useRefusalText();
  const [recoveredDraft] = useState(() => desktopDraftValue(`chart:${projectId}`) as { selectedChartId?: string | null; selectedChartOffset?: number } | undefined);
  const recoveredSelection = recoveredDraft?.selectedChartId;
  const initialOffset = useRef(recoveredDraft?.selectedChartOffset ?? 0);
  useEffect(() => { if (chart) initialOffset.current = chart.offset; }, [chart]);
  const initialSelection = useRef(recoveredSelection);
  const edits = useEditHistory({
    // A step from a desktop draft can hold the settings of an older version.
    value: settings, restore: setSettings, active: active && !busy, apply: (_, to: ChartSettings) => storedChartSettings(to),
    diff: (from: ChartSettings, to) => (sameValue(from, to) ? null : to),
  });
  // The steps name groups, levels and tests of the revision they were made on.
  const [editedRevision, setEditedRevision] = useState(revisionId);
  if (editedRevision !== revisionId) { setEditedRevision(revisionId); edits.restart(true); }
  function change(part: Partial<ChartSettings>, picked = false) {
    const next = { ...settings, ...part };
    edits.record(next, chartSettingsEdit(settings, next), picked); setSettings(next);
  }
  useDesktopDraft(`chart:${projectId}`, projectId, { research: revisionId }, {
    ...settings, history: edits.stack,
    selectedChartId: chart?.id ?? recoveredSelection ?? null, selectedChartOffset: chart?.offset ?? recoveredDraft?.selectedChartOffset ?? 0,
  }, draft => {
    setSettings(storedChartSettings(draft));
    // Drafts stored before V2.6 have no undo steps.
    if (draft.history) edits.load(draft.history);
  }, !active || !busy, active && busy);
  useEffect(() => {
    if (!active) return;
    let mounted = true;
    researchChartApi.list(projectId).then(async (list) => {
      if (!mounted) return;
      const selected = initialSelection.current ?? list.charts[0]?.id;
      const saved = selected ? await researchChartApi.get(projectId, selected, initialOffset.current) : null;
      if (mounted) { initialSelection.current = saved?.id; setHistory(list); setChart(saved); }
    }).catch((cause: unknown) => {
      if (mounted) setError(cause);
    }).finally(() => { if (mounted) setBusy(false); });
    return () => { mounted = false; };
  }, [projectId, refreshKey, active]);
  async function run(action: () => Promise<void>) {
    setBusy(true); setError(null);
    try { await action(); } catch (cause) { setError(cause); }
    finally { setBusy(false); }
  }
  const layer = layers[kind];
  const numericX = layer.xAxis === "numeric";
  const requiresSummary = !!layer.limits.minimumSummaries;
  const availableSummaries = numericX ? summaryKeys.filter((key) => key.startsWith("mean")) : summaryKeys;
  // Null is the default of the kind, which is also what a summary the kind does not have becomes.
  const chosenSummary = summary === "none" ? requiresSummary ? "mean" : "none"
    : summary !== null && availableSummaries.includes(summary) ? summary : layer.defaultSummary === "none" ? "none" : null;
  const takes = (option: string) => layer.options.includes(option);
  // A chart saved by a later version can be of a kind this one does not know.
  const nameOf = (spec: ScientificChartSpec) => spec.title || layers[spec.kind as string]?.title[language] || spec.kind;
  const badBandwidth = takes("bandwidth") && bandwidth !== "" && !(Number(bandwidth) > 0);
  const badSeed = !numericX && !takes("pairTimes") && !seed;
  // A test chosen for another kind or design is not sent.
  const chosenTest = test && methodsFor(kind, mapping).includes(test.method) ? test : null;
  // Only a chart or test that sets factor B out has an order, of the levels the data hold now.
  const family = chosenTest && methods[chosenTest.method].family;
  const ordersLevels = !!mapping?.factorB && (layer.roles.includes("factorB") || family === "two_factor" || family === "repeated");
  const order = levelOrder.filter((level) => levels.includes(level));
  const orderedGroups = groupOrder.filter((group) => groups.includes(group));
  const listsConditions = takes("conditions") && groups.length > 0 && conditions.rows.length > 0;
  const badConditions = listsConditions && conditions.rows.some((row) => !row.label.trim());
  const badNormalise = normalise !== null && !normalise.control.trim();
  const savedSpec = chart?.spec as ScientificChartSpec | undefined;
  const showFit = showFitParameters ?? (savedSpec?.fit && chart ? chart.hasPlan && chart.observations <= densePointThreshold : true);
  const savedLayer = savedSpec ? layers[savedSpec.kind] : undefined;
  const groupCount = fitGroupCount ?? (chart?.revisionId === revisionId && savedLayer?.xAxis === "numeric"
    ? chart.groups.length : undefined);
  const fit = numericX && fitModel ? {
    model: fitModel,
    compareEc50: fitModel === "four_parameter_logistic" && groupCount === 2 && !chosenTest && compareEc50,
  } : undefined;
  const canEnableAuc = !chosenTest || (chosenTest.unit === "experimental_unit" && methodsFor(kind, mapping, true).includes(chosenTest.method));
  const auc = numericX && aucEnabled && canEnableAuc;
  const emptyXY = numericX && !points && chosenSummary === "none" && !fit && chosenTest?.method !== "pearson";
  const summaryName = savedSpec && savedSpec.summary !== "none"
    ? summaries[savedSpec.summary]?.label[language] ?? savedSpec.summary : t("None", "无");
  const selected = selection && selection.chartId === chart?.id ? selection.ids : [];
  const selectedRow = chart?.rows.find((row) => row.id === selected[0]);
  function selectObservations(ids: string[]) {
    if (!chart) return;
    setSelection({ chartId: chart.id, ids });
    if (chart.rows.some((row) => row.id === ids[0])) return;
    const chartId = chart.id;
    researchChartApi.getWithObservation(projectId, chartId, ids[0]!).then((next) => {
      setChart((current) => (current?.id === chartId ? next : current));
    }, (cause: unknown) => {
      setError(cause);
    });
  }
  const missingRoles = layer.roles.some((key) => !mapping?.[key]);
  function downloadExample(example: ScientificChartSpec["kind"]) {
    const twoFactors = layers[example].roles.includes("factorB");
    const xyExample = layers[example].xAxis === "numeric";
    const rows = ["sample,group,repeat,value,unit,time,pair" + (twoFactors ? ",factorB" : xyExample ? ",x" : "")];
    for (let s = 1; s <= (twoFactors ? 12 : 6); s++) {
      if (layers[example].options.includes("pairTimes")) {
        rows.push(`s${s},A,1,${s},mV,before,p${s}`, `s${s},A,1,${s + 2},mV,after,p${s}`);
      } else if (twoFactors) {
        rows.push(`s${s},${s <= 6 ? "A" : "B"},1,${s},mV,baseline,,${s % 2 ? "2" : "10"}`);
      } else if (xyExample) {
        rows.push(`s${s},A,1,${s + s % 2},mV,baseline,,${Math.ceil(s / 2)}`);
      } else {
        for (let r = 1; r <= 3; r++) rows.push(`s${s},A,${r},${s + r - 2},mV,baseline,`);
      }
    }
    const url = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" }));
    const anchor = document.createElement("a"); anchor.href = url; anchor.download = `labviz-${example}-example.csv`;
    anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <Paper variant="outlined" sx={{ p: 2 }} data-testid="research-charts">
    <Stack spacing={2}>
      <Typography variant="h5" component="h2">{t("Scientific charts", "科学图表")}</Typography>
      <Typography variant="body2">{t(
        "Charts use an applied research revision. Each saved chart freezes its data, method and PNG/SVG/PDF exports.",
        "图表使用已应用的研究版本。每次保存都会固定数据、方法和 PNG／SVG／PDF 导出。")}</Typography>
      {(pending || !revisionId) && <Alert severity="info">{t(
        "Apply your research preparation before creating a chart. Existing charts keep their original revision.",
        "请先应用研究数据准备，再创建图表。历史图表仍绑定原版本。")}</Alert>}
      {!!error && <Alert severity="error">{t("Chart unavailable: ", "图表暂不可用：")}{refusalText(error)}</Alert>}
      <Box component="fieldset" disabled={busy} sx={{ border: 0, p: 0, m: 0, minWidth: 0 }} onKeyDown={edits.onKeyDown}>
        <Stack spacing={2}>
          <EditHistoryButtons history={edits} disabled={busy} />
          <TextField select label={t("Chart family", "图表类型")} value={kind}
            onChange={(event) => change({ kind: event.target.value as ScientificChartSpec["kind"] })}>
            {layerKinds.map((key) => <MenuItem key={key} value={key}>{layers[key].title[language]}</MenuItem>)}
          </TextField>
          {takes("pairTimes") && <Alert severity={missingRoles ? "warning" : "info"}>
            {t("Paired charts require mapped sample, pair and time fields. Review Data before generating. Summary and density settings are retained for other chart families; they do not apply to paired charts.", "配对图需要映射样本、配对键和时间字段，请先在数据任务中检查。汇总与密度设置会保留供其他图表类型使用，不应用于配对图。")}
            <br />{layer.roles.map((key) => `${key}: ${mapping?.[key] || t("unmapped", "未映射")}`).join(" · ")}
          </Alert>}
          {missingRoles && layer.roles.includes("factorB") && <Alert severity="warning">
            {t("Map factor B in Data before generating the chart.", "请先在数据中映射因素 B，再生成图表。")}
          </Alert>}
          {missingRoles && numericX && <Alert severity="warning">
            {t("Map numeric X in Data before generating the chart.", "请先在数据中映射数值型 X，再生成图表。")}
          </Alert>}
          <ResearchLabelField label={t("Chart title", "图表标题")} value={title}
            onChange={(event) => change({ title: event.target.value })} />
          {takes("pairTimes") ? <Stack direction={{ xs: "column", sm: "row" }} spacing={1}>
            <TextField label={t("First time label", "第一个时间点")} value={first} onChange={(e) => change({ first: e.target.value })} />
            <TextField label={t("Second time label", "第二个时间点")} value={second} onChange={(e) => change({ second: e.target.value })} />
          </Stack> : <>
            {!numericX && <TextField label={t("Jitter seed", "抖动种子")} value={seed} error={badSeed}
              onChange={(e) => change({ seed: e.target.value })} slotProps={{ htmlInput: { maxLength: 128 } }} />}
            <TextField select label={t("Summary mark", "汇总标记")} value={chosenSummary ?? "default"}
              onChange={(e) => change({ summary: e.target.value === "default" ? null : e.target.value as ScientificChartSpec["summary"] })}>
              {layer.defaultSummary !== "none" && <MenuItem value="default">{t("Automatic", "自动")}</MenuItem>}
              {!requiresSummary && <MenuItem value="none">{t("None", "无")}</MenuItem>}{availableSummaries.map((key) =>
                <MenuItem key={key} value={key}>{summaries[key].label[language]}</MenuItem>)}
            </TextField>
            {chosenSummary !== "none" && <TextField select label={t("Summary unit", "汇总单位")} value={summaryUnit ?? "default"}
              onChange={(e) => change({ summaryUnit: e.target.value === "default" ? null : e.target.value as ScientificChartSpec["summaryUnit"] })}>
              <MenuItem value="default">{t("Automatic", "自动")}</MenuItem>
              <MenuItem value="experimental_unit">{t("Independent experimental unit", "独立实验单位")}</MenuItem>
              <MenuItem value="sample">{t("Sample", "样本")}</MenuItem><MenuItem value="observation">{t("Observation", "观测")}</MenuItem>
            </TextField>}
          </>}
          {numericX && <FormControlLabel
            control={<Checkbox checked={points} onChange={(e) => change({ points: e.target.checked })} />}
            label={t("Show observed points", "显示原始观测点")} />}
          {groups.length > 1 && <Autocomplete multiple filterSelectedOptions options={groups} value={orderedGroups}
            onChange={(_, next) => change({ groupOrder: next }, true)}
            renderInput={(params) => <TextField {...params} label={t("Order of groups", "分组顺序")}
              placeholder={orderedGroups.length ? undefined : t("As in the table", "与表格一致")}
              slotProps={{ ...params.slotProps, inputLabel: { ...params.slotProps?.inputLabel, shrink: true } }} />} />}
          {ordersLevels && <Autocomplete multiple filterSelectedOptions options={levels} value={order}
            getOptionLabel={(level) => level} onChange={(_, next) => change({ levelOrder: next }, true)}
            renderInput={(params) => <TextField {...params} label={t(`Order of ${mapping!.factorB}`, `${mapping!.factorB} 的顺序`)}
              placeholder={order.length ? undefined : t("Natural", "自然顺序")}
              slotProps={{ ...params.slotProps, inputLabel: { ...params.slotProps?.inputLabel, shrink: true } }} />} />}
          {takes("bandwidth") && <>
            <TextField label={t("Bandwidth (blank = Scott)", "带宽（留空使用 Scott）")} type="number" value={bandwidth} error={badBandwidth}
              helperText={badBandwidth ? t("Greater than zero", "必须大于零") : undefined}
              onChange={(e) => change({ bandwidth: e.target.value })} slotProps={{ htmlInput: { min: 0, step: "any" } }} />
            <TextField select label={t("Density scale", "密度缩放")} value={scale}
              onChange={(e) => change({ scale: e.target.value as ScientificChartSpec["densityScale"] })}>
              <MenuItem value="equal_width">{t("Equal maximum width", "等最大宽度")}</MenuItem>
              <MenuItem value="common_density">{t("Common density scale", "统一密度比例")}</MenuItem>
            </TextField>
            <FormControlLabel control={<Checkbox checked={points} onChange={(e) => change({ points: e.target.checked })} />}
              label={t("Show observed points", "显示原始观测点")} />
            <Alert severity="info">{t(
              `Density describes observations, including technical repeats. It does not increase independent n. At least ${layer.limits.observationsPerGroup} non-constant readings per group are required.`,
              `密度描述观测值（包括技术重复），不增加独立样本数。每组至少需要 ${layer.limits.observationsPerGroup} 个非恒定读数。`)}</Alert>
          </>}
          {takes("conditions") && groups.length > 0 && <ChartConditions table={conditions} groups={groups} language={language}
            onChange={(next, picked) => change({ conditions: next }, picked)} />}
          <FormControlLabel control={<Checkbox checked={normalise !== null}
            onChange={(e) => change({ normalise: e.target.checked ? { control: "", scale: "fold" } : null })} />}
            label={t("Normalise to a control", "按对照归一化")} />
          {normalise && <Stack direction={{ xs: "column", sm: "row" }} spacing={1}>
            <Autocomplete freeSolo options={groups} value={normalise.control} sx={{ flex: 1 }}
              onInputChange={(_, control) => change({ normalise: { ...normalise, control } })}
              renderInput={(params) => <TextField {...params} label={t("Control group", "对照组")} />} />
            <TextField select label={t("Scale", "表示方式")} value={normalise.scale} sx={{ minWidth: 180 }}
              onChange={(e) => change({ normalise: { ...normalise, scale: e.target.value as Normalise["scale"] } })}>
              <MenuItem value="fold">{t("Fold change", "倍数")}</MenuItem>
              <MenuItem value="percent">{t("Percent of control", "对照百分比")}</MenuItem>
            </TextField>
          </Stack>}
          {numericX && <ChartXYSettings model={fitModel}
            onModel={(model) => change({ fitModel: model, compareEc50: false })}
            groupCount={groupCount} testSelected={chosenTest !== null} compareEc50={fit?.compareEc50 ?? false}
            onCompareEc50={(next) => change({ compareEc50: next })} auc={auc} canEnableAuc={canEnableAuc} onAuc={(next) => change({ aucEnabled: next })} />}
          {(fit || savedSpec?.fit) && <FormControlLabel label={xyText("showFitParameters")}
            control={<Checkbox checked={showFit} onChange={(_, checked) => change({ showFitParameters: checked })} />} />}
          <ChartTestSettings kind={kind} mapping={mapping} groups={groups} language={language} value={chosenTest} mu={mu}
            onChange={(next, typed) => change({ test: next, mu: typed })}
            auc={auc} disabled={fit?.compareEc50} />
          <TextField select label={t("Point layer export", "点层导出")} value={pointRendering}
            onChange={(e) => change({ pointRendering: e.target.value as typeof pointRendering })}
            helperText={t("Auto embeds all points at 300 dpi above 20,000 observations per panel. Text, axes and density stay vector; embedded points are not individually editable. Source data is complete.", "自动模式在每面板超过 20,000 个观测时以 300 dpi 嵌入全部点。文字、坐标轴、密度保留矢量；嵌入点无法逐个编辑，源数据完整保留。")}>
            <MenuItem value="auto">{t("Auto (large data hybrid)", "自动（大数据混合导出）")}</MenuItem>
            <MenuItem value="vector">{t("Force vector (slower for large data)", "强制全矢量（大数据较慢）")}</MenuItem>
            <MenuItem value="raster">{t("300 dpi point layer", "300 dpi 点层")}</MenuItem>
          </TextField>
          {emptyXY && <Alert severity="info">{xyText("emptyXY")}</Alert>}
          <Button variant="contained" disabled={busy || pending || !revisionId || missingRoles || badBandwidth || badSeed || badNormalise || badConditions || emptyXY}
            onClick={() => void run(async () => {
              const created = await researchChartApi.create(projectId, revisionId!, {
                schemaVersion: 1, kind, title, locale: zh ? "zh" : "en",
                jitterSeed: numericX ? geometryContract.jitter.defaultSeed : seed,
                jitterWidth: geometryContract.jitter.defaultWidth,
                showPoints: takes("showPoints") ? points : true,
                ...(!takes("summary") ? { summary: "none" as const } : chosenSummary && { summary: chosenSummary }),
                ...(summaryUnit && { summaryUnit }),
                pairTimes: takes("pairTimes") ? [first, second] : [],
                bandwidth: takes("bandwidth") && bandwidth !== "" ? Number(bandwidth) : null,
                densityScale: scale, pointRendering,
                test: mu.cleared ? null : chosenTest, normalise: normalise ? { ...normalise, control: normalise.control.trim() } : null,
                ...(fit && { fit }), ...(auc && { auc: { baseline: "zero" } as const }),
                ...(listsConditions && { conditions: { groups: groups.filter((group) => conditions.groups.includes(group)), rows: conditions.rows.map((row) => ({
                  label: row.label.trim(), groups: row.groups.filter((group) => groups.includes(group)),
                })) } }),
                groupOrder: orderedGroups.length ? orderedGroups : "table",
                ...(mapping?.factorB && { levelOrder: order.length ? order : "natural" as const }),
              });
              initialSelection.current = created.id; setChart(created); onSaved?.(); setHistory(await researchChartApi.list(projectId));
            })}>{busy ? t("Working…", "处理中…") : t("Generate and save chart", "生成并保存图表")}</Button>
        </Stack>
      </Box>
      <Accordion>
        <AccordionSummary>{t("Examples and mapping guide", "示例与字段映射说明")}</AccordionSummary>
        <AccordionDetails>
          <Typography variant="body2">{t(
            "Download a synthetic example, choose it in Sources, map value → value, sample and independent unit → sample, group → group, repeat → repeat, unit → unit, time → time, pair → pair, and factor B → factorB for two-factor charts, then preview and apply. Raw/violin: 6 units, 18 readings, unit mean 3.5. Paired: 6 pairs, every after − before = 2.",
            "下载合成示例，在来源中选择文件；测量值映射 value，样本和独立单位均映射 sample，分组 group，技术重复 repeat，单位 unit，时间 time，配对键 pair，双因素图的因素 B 映射 factorB，随后预览并应用。原始点／小提琴：6 个独立单位、18 次读数，单位均值 3.5。配对：6 对，after − before 均为 2。")}</Typography>
          {layerKinds.map((key) => <Button key={key}
            onClick={() => downloadExample(key)}>{layers[key].title[language]} CSV</Button>)}
        </AccordionDetails>
      </Accordion>
      <TextField select label={t("Saved charts", "已保存图表")} value={chart?.id ?? ""}
        disabled={busy || !history.charts.length}
        onChange={(e) => void run(async () => {
          const selected = await researchChartApi.get(projectId, e.target.value);
          initialSelection.current = selected.id; setChart(selected);
        })}>
        {!history.charts.length && <MenuItem value="">{t("No saved charts", "暂无图表")}</MenuItem>}
        {history.charts.map((item) => {
          const spec = item.spec as ScientificChartSpec;
          return <MenuItem key={item.id} value={item.id}>{nameOf(spec)} · {item.id.slice(0, 8)}</MenuItem>;
        })}
      </TextField>
      {chart && savedSpec && <>
        <Typography role="status">{t("Frozen chart: preview and downloads use the saved method and revision. Controls above configure a new chart.", "冻结图表：预览与下载使用已保存的方法和版本，上方控件用于配置新图表。")}</Typography>
        {chart.revisionId !== revisionId && <Alert severity="info">{t(
          "Historical chart: its data differ from the current research revision.",
          "历史图表：其数据版本与当前研究版本不同。")}</Alert>}
        <Typography variant="body2" data-testid="chart-counts">
          {t("Observations", "观测")}: {chart.observations} · {t("Excluded", "已排除")}: {chart.excluded} ·
          {t("Research revision", "研究版本")}: {chart.revisionId.slice(0, 8)}
        </Typography>
        {active && <ChartPreview alt={nameOf(savedSpec)} chart={chart} onSelect={selectObservations} spec={savedSpec}
          showFit={showFit} language={language} projectId={projectId} selected={selected} />}
        {selectedRow && <Typography role="status" variant="body2" data-testid="chart-selection">
          {selectedRow.sampleLabel ?? "?"} · {selectedRow.group ?? t("Undeclared group", "未声明分组")} · {selectedRow.value ?? "—"} {shownUnit(selectedRow.unit)} ·{" "}
          {selectedRow.lineage.map((cell) => sourceCell(cell, chart.sources.find((source) => source.id === cell.sourceId)?.name ?? "")).join("; ")}
        </Typography>}
        {active && <ChartPreflight queryKey={[projectId, chart.id]} load={(signal) => researchChartApi.preflight(projectId, chart.id, signal)} />}
        <Stack direction="row" sx={{ flexWrap: "wrap", gap: 1 }}>
          <TiffDownload key={chart.id} filename={`research-${chart.id}.tiff`} load={dpi => researchChartApi.tiff(projectId, chart.id, dpi)} />
          <DesktopPdfPreview href={researchChartApi.artifact(projectId, chart.id, "pdf", false)} />
          {(["png", "svg", "pdf", "json"] as const).map((format) => <Button component="a" key={format}
            href={researchChartApi.artifact(projectId, chart.id, format, true)} download>
            {t("Download", "下载")} {format.toUpperCase()}</Button>)}
        </Stack>
        <Typography variant="caption">{t(
          "JSON includes source identities, raw reported values, exclusions, all coordinates and density inputs/results. Image exports contain chart labels and counts.",
          "JSON 包含来源身份、原始报告值、排除记录、全部坐标及密度输入／结果。图片导出包含图中标签和数量。")}</Typography>
        <Typography variant="body2">{t("Frozen method", "已保存方法")}: {summaryName} / {savedSpec.summaryUnit} ·
          {t("Seed", "种子")}: {savedSpec.jitterSeed} · SHA256 {chart.resultSha256.slice(0, 12)}</Typography>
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
        {!!chart.pairCount && <TableContainer><Table size="small" aria-label={t("Paired changes", "配对变化表")}>
          <TableHead><TableRow>{[t("Sample", "样本"), savedSpec.pairTimes[0], savedSpec.pairTimes[1],
            t("Second minus first", "第二次减第一次")].map((label, i) => <TableCell key={i}>{label}</TableCell>)}</TableRow></TableHead>
          <TableBody>{active && chart.pairs.map((pair) => <TableRow key={pair.sampleId}>
            <TableCell>{pair.sampleLabel}</TableCell><TableCell>{pair.first}</TableCell>
            <TableCell>{pair.second}</TableCell><TableCell>{pair.delta}</TableCell>
          </TableRow>)}</TableBody>
        </Table></TableContainer>}
        {chart.analysis && <ChartTestResults analysis={chart.analysis} normalisation={chart.normalisation} spec={savedSpec} language={language}
          names={chart.revisionId === revisionId ? { group: mapping?.group, factorB: mapping?.factorB, x: mapping?.x } : {}} />}
        <Typography component="h3" variant="h6">{t("Chart source data", "图表来源数据")}</Typography>
        <ChartSourceTable rows={active ? chart.rows : []} sources={chart.sources} selected={selected} t={t} />
        <Stack direction="row" spacing={1}>
          <Button disabled={busy || chart.offset === 0} onClick={() => void run(async () =>
            setChart(await researchChartApi.get(projectId, chart.id, Math.max(0, chart.offset - 100))))}>{t("Previous chart rows", "上一页图表数据")}</Button>
          <Typography>{chart.offset + 1}–{Math.min(chart.offset + 100, chart.totalRows)} / {chart.totalRows}</Typography>
          <Button disabled={busy || chart.offset + 100 >= chart.totalRows} onClick={() => void run(async () =>
            setChart(await researchChartApi.get(projectId, chart.id, chart.offset + 100)))}>{t("Next chart rows", "下一页图表数据")}</Button>
        </Stack>
      </>}
    </Stack>
  </Paper>;
}
