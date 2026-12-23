"use client";

import { useTranslations } from "next-intl";
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Autocomplete, Button, Checkbox, FormControlLabel, MenuItem, Stack, TextField, Typography,
} from "@mui/material";

import { InfoTip } from "@/components/common/info-tip";
import { layerKinds, layers, summaries } from "@/domain/capabilities";
import type { ChartChoices, ChartData, Normalise } from "@/domain/chart-settings";
import type { ScientificChartSpec } from "@/domain/research-charts";
import { ChartConditions } from "./chart-conditions";
import { ChartTestSettings, ChartXYSettings, ResearchLabelField } from "./research-chart-test";
import type { ChartEditor } from "./use-chart-settings";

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

/** Every setting of the chart on the screen. */
export function ResearchChartSettings({ editor, choices, data, showFit, language }: {
  editor: ChartEditor; choices: ChartChoices; data: ChartData; showFit: boolean; language: "en" | "zh";
}) {
  const t = (en: string, zh: string) => (language === "zh" ? zh : en);
  const xyText = useTranslations("researchChart");
  const { mapping, groups, levels, fitGroupCount: groupCount } = data;
  const { change } = editor;
  const { pointRendering, kind, title, seed, summaryUnit, first, second, bandwidth, scale, points, mu, fitModel, normalise, conditions } = editor.settings;
  const { layer, takes, numericX, requiresSummary, availableSummaries, chosenSummary, chosenTest, ordersLevels, orderedLevels, orderedGroups,
    fit, auc, canEnableAuc, emptyXY, missingRoles, badBandwidth, badSeed } = choices;
  return <Stack spacing={2} useFlexGap>
    <TextField size="small" select label={t("Chart family", "图表类型")} value={kind}
      onChange={(event) => change({ kind: event.target.value as ScientificChartSpec["kind"] })}>
      {layerKinds.map((key) => <MenuItem key={key} value={key}>{layers[key].title[language]}</MenuItem>)}
    </TextField>
    {takes("pairTimes") && <Alert severity={missingRoles ? "warning" : "info"}>
      {t("Paired charts require mapped sample, pair and time fields. Summary and density settings are retained for other chart families; they do not apply to paired charts.", "配对图需要映射样本、配对键和时间字段。汇总与密度设置会保留供其他图表类型使用，不应用于配对图。")}
      <br />{layer.roles.map((key) => `${key}: ${mapping?.[key] || t("unmapped", "未映射")}`).join(" · ")}
    </Alert>}
    {missingRoles && layer.roles.includes("factorB") && <Alert severity="warning">
      {t("Map factor B in the data to draw this chart.", "请先在数据中映射因素 B，再绘制此图。")}
    </Alert>}
    {missingRoles && numericX && <Alert severity="warning">
      {t("Map numeric X in the data to draw this chart.", "请先在数据中映射数值型 X，再绘制此图。")}
    </Alert>}
    <ChartTestSettings kind={kind} mapping={mapping} groups={groups} language={language} value={chosenTest} mu={mu}
      onChange={(next, typed) => change({ test: next, mu: typed })}
      auc={auc} disabled={fit?.compareEc50} />
    <ResearchLabelField size="small" label={t("Chart title", "图表标题")} value={title}
      onChange={(event) => change({ title: event.target.value })} />
    {takes("pairTimes") ? <Stack spacing={2}>
      <TextField size="small" label={t("First time label", "第一个时间点")} value={first} onChange={(e) => change({ first: e.target.value })} />
      <TextField size="small" label={t("Second time label", "第二个时间点")} value={second} onChange={(e) => change({ second: e.target.value })} />
    </Stack> : <>
      {!numericX && <TextField size="small" label={t("Jitter seed", "抖动种子")} value={seed} error={badSeed}
        onChange={(e) => change({ seed: e.target.value })} slotProps={{ htmlInput: { maxLength: 128 } }} />}
      <TextField size="small" select label={t("Summary mark", "汇总标记")} value={chosenSummary ?? "default"}
        onChange={(e) => change({ summary: e.target.value === "default" ? null : e.target.value as ScientificChartSpec["summary"] })}>
        {layer.defaultSummary !== "none" && <MenuItem value="default">{t("Automatic", "自动")}</MenuItem>}
        {!requiresSummary && <MenuItem value="none">{t("None", "无")}</MenuItem>}{availableSummaries.map((key) =>
          <MenuItem key={key} value={key}>{summaries[key].label[language]}</MenuItem>)}
      </TextField>
      {chosenSummary !== "none" && <TextField size="small" select label={t("Summary unit", "汇总单位")} value={summaryUnit ?? "default"}
        onChange={(e) => change({ summaryUnit: e.target.value === "default" ? null : e.target.value as ScientificChartSpec["summaryUnit"] })}>
        <MenuItem value="default">{t("Automatic", "自动")}</MenuItem>
        <MenuItem value="experimental_unit">{t("Independent experimental unit", "独立实验单位")}</MenuItem>
        <MenuItem value="sample">{t("Sample", "样本")}</MenuItem><MenuItem value="observation">{t("Observation", "观测")}</MenuItem>
      </TextField>}
    </>}
    {numericX && <FormControlLabel
      control={<Checkbox checked={points} onChange={(e) => change({ points: e.target.checked })} />}
      label={t("Show observed points", "显示原始观测点")} />}
    {groups.length > 1 && <Autocomplete size="small" multiple filterSelectedOptions options={groups} value={orderedGroups}
      onChange={(_, next) => change({ groupOrder: next }, true)}
      renderInput={(params) => <TextField {...params} label={t("Order of groups", "分组顺序")}
        placeholder={orderedGroups.length ? undefined : t("As in the table", "与表格一致")}
        slotProps={{ ...params.slotProps, inputLabel: { ...params.slotProps?.inputLabel, shrink: true } }} />} />}
    {ordersLevels && <Autocomplete size="small" multiple filterSelectedOptions options={levels} value={orderedLevels}
      getOptionLabel={(level) => level} onChange={(_, next) => change({ levelOrder: next }, true)}
      renderInput={(params) => <TextField {...params} label={t(`Order of ${mapping!.factorB}`, `${mapping!.factorB} 的顺序`)}
        placeholder={orderedLevels.length ? undefined : t("Natural", "自然顺序")}
        slotProps={{ ...params.slotProps, inputLabel: { ...params.slotProps?.inputLabel, shrink: true } }} />} />}
    {takes("bandwidth") && <>
      <TextField size="small" label={t("Bandwidth (blank = Scott)", "带宽（留空使用 Scott）")} type="number" value={bandwidth} error={badBandwidth}
        helperText={badBandwidth ? t("Greater than zero", "必须大于零") : undefined}
        onChange={(e) => change({ bandwidth: e.target.value })} slotProps={{ htmlInput: { min: 0, step: "any" } }} />
      <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
        <TextField size="small" select fullWidth label={t("Density scale", "密度缩放")} value={scale}
          onChange={(e) => change({ scale: e.target.value as ScientificChartSpec["densityScale"] })}>
          <MenuItem value="equal_width">{t("Equal maximum width", "等最大宽度")}</MenuItem>
          <MenuItem value="common_density">{t("Common density scale", "统一密度比例")}</MenuItem>
        </TextField>
        <InfoTip label={t("About the density", "关于密度")}>{t(
        `Density describes observations, including technical repeats. It does not increase independent n. At least ${layer.limits.observationsPerGroup} non-constant readings per group are required.`,
        `密度描述观测值（包括技术重复），不增加独立样本数。每组至少需要 ${layer.limits.observationsPerGroup} 个非恒定读数。`)}</InfoTip>
      </Stack>
      <FormControlLabel control={<Checkbox checked={points} onChange={(e) => change({ points: e.target.checked })} />}
        label={t("Show observed points", "显示原始观测点")} />
    </>}
    {takes("conditions") && groups.length > 0 && <ChartConditions table={conditions} groups={groups} language={language}
      onChange={(next, picked) => change({ conditions: next }, picked)} />}
    <FormControlLabel control={<Checkbox checked={normalise !== null}
      onChange={(e) => change({ normalise: e.target.checked ? { control: "", scale: "fold" } : null })} />}
      label={t("Normalise to a control", "按对照归一化")} />
    {normalise && <Stack spacing={2}>
      <Autocomplete size="small" freeSolo options={groups} value={normalise.control} fullWidth
        onInputChange={(_, control) => change({ normalise: { ...normalise, control } })}
        renderInput={(params) => <TextField {...params} label={t("Control group", "对照组")} />} />
      <TextField size="small" select label={t("Scale", "表示方式")} value={normalise.scale}
        onChange={(e) => change({ normalise: { ...normalise, scale: e.target.value as Normalise["scale"] } })}>
        <MenuItem value="fold">{t("Fold change", "倍数")}</MenuItem>
        <MenuItem value="percent">{t("Percent of control", "对照百分比")}</MenuItem>
      </TextField>
    </Stack>}
    {numericX && <ChartXYSettings model={fitModel}
      onModel={(model) => change({ fitModel: model, compareEc50: false })}
      groupCount={groupCount} testSelected={chosenTest !== null} compareEc50={fit?.compareEc50 ?? false}
      onCompareEc50={(next) => change({ compareEc50: next })} auc={auc} canEnableAuc={canEnableAuc} onAuc={(next) => change({ aucEnabled: next })} />}
    {fit && <FormControlLabel label={xyText("showFitParameters")}
      control={<Checkbox checked={showFit} onChange={(_, checked) => change({ showFitParameters: checked })} />} />}
    <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
      <TextField size="small" select fullWidth label={t("Point layer export", "点层导出")} value={pointRendering}
        onChange={(e) => change({ pointRendering: e.target.value as typeof pointRendering })}>
        <MenuItem value="auto">{t("Auto (large data hybrid)", "自动（大数据混合导出）")}</MenuItem>
        <MenuItem value="vector">{t("Force vector (slower for large data)", "强制全矢量（大数据较慢）")}</MenuItem>
        <MenuItem value="raster">{t("300 dpi point layer", "300 dpi 点层")}</MenuItem>
      </TextField>
      <InfoTip label={t("About the point layer", "关于点层导出")}>{t("Auto embeds all points at 300 dpi above 20,000 observations per panel. Text, axes and density stay vector; embedded points are not individually editable. Source data is complete.", "自动模式在每面板超过 20,000 个观测时以 300 dpi 嵌入全部点。文字、坐标轴、密度保留矢量；嵌入点无法逐个编辑，源数据完整保留。")}</InfoTip>
    </Stack>
    {emptyXY && <Alert severity="info">{xyText("emptyXY")}</Alert>}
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
  </Stack>;
}
