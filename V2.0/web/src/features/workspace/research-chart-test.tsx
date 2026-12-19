"use client";

import { useState } from "react";
import { Autocomplete, Checkbox, FormControlLabel, InputAdornment, ListSubheader, MenuItem, Stack, TextField, type TextFieldProps } from "@mui/material";
import { useTranslations } from "next-intl";

import { InfoTip } from "@/components/common/info-tip";
import { methods, type Comparisons, type LayerKind, type MethodFamily, type MethodKey } from "@/domain/capabilities";
import { defaultTest, methodsFor, type TestSpec } from "@/domain/research-analysis";
import { adjustmentName, comparisonName, type Language } from "@/domain/methods-sentence";
import { fitModels, type FitModel } from "@/domain/research-charts";

const familyNames: Record<MethodFamily, Record<Language, string>> = {
  one_sample: { en: "One sample", zh: "单样本" },
  two_groups: { en: "Two groups", zh: "两组" },
  paired_readings: { en: "Paired readings", zh: "配对读数" },
  groups: { en: "Three or more groups", zh: "三组及以上" },
  two_factor: { en: "Two factors", zh: "双因素" },
  repeated: { en: "Repeated measures", zh: "重复测量" },
  association: { en: "Association", zh: "相关" },
  contingency: { en: "Contingency", zh: "列联检验" },
  survival: { en: "Survival", zh: "生存分析" },
};
const adjusted: Comparisons[] = ["dunn", "within_group", "per_time", "levels_first", "levels_all"];
const sided: MethodFamily[] = ["one_sample", "two_groups", "paired_readings", "association"];

function GroupField({ label, groups, value, onChange }: {
  label: string; groups: string[]; value: string | null; onChange: (value: string | null) => void;
}) {
  return <Autocomplete freeSolo options={groups} value={value ?? ""} sx={{ minWidth: 180, flex: 1 }}
    onInputChange={(_, next) => onChange(next.trim() ? next : null)}
    renderInput={(params) => <TextField {...params} label={label} />} />;
}

/** The test a new chart carries: only the methods its kind and the mapped design allow. */
export function ChartTestSettings({ kind, mapping, groups, language, value, onChange, onMuCleared, auc = false, disabled = false }: {
  kind: LayerKind; mapping: Record<string, string | null> | undefined; groups: string[];
  language: Language; value: TestSpec | null; onChange: (value: TestSpec | null) => void;
  onMuCleared: (cleared: boolean) => void;
  auc?: boolean; disabled?: boolean;
}) {
  const t = (en: string, zh: string) => (language === "zh" ? zh : en);
  const [muText, setMuText] = useState<string | null>(null);
  const available = methodsFor(kind, mapping, auc);
  const method = value ? methods[value.method] : undefined;
  const family = method?.family;
  const update = (change: Partial<TestSpec>) => value && onChange({ ...value, ...change });
  const items = available.flatMap((key, index) => {
    const own = methods[key].family;
    const heading = index === 0 || methods[available[index - 1]!].family !== own
      ? [<ListSubheader key={`family-${own}`}>{familyNames[own][language]}</ListSubheader>] : [];
    return [...heading, <MenuItem key={key} value={key}>{methods[key].label[language]}</MenuItem>];
  });
  const groupsOf = (index: number) => value?.groups[index] ?? null;
  const setGroup = (index: number, group: string | null, size: number) => {
    const next = Array.from({ length: size }, (_, i) => (i === index ? group : groupsOf(i)));
    update({ groups: next.every((item) => item === null) ? [] : next });
  };
  return <Stack spacing={2} data-testid="chart-test">
    <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
      <TextField select fullWidth disabled={disabled} label={t("Statistical test", "统计检验")} value={value?.method ?? "none"}
        onChange={(event) => {
          setMuText(null); onMuCleared(false);
          const next = event.target.value === "none" ? null : defaultTest(event.target.value as MethodKey, mapping);
          onChange(next && auc ? { ...next, unit: "experimental_unit" } : next);
        }}>
        <MenuItem value="none">{t("None", "无")}</MenuItem>
        {items}
      </TextField>
      {method && <InfoTip label={t("What this test assumes", "此检验的前提")}>
        {method.assumes[language]}{method.note ? `${language === "zh" ? "" : " "}${method.note[language]}` : ""}
      </InfoTip>}
    </Stack>
    {value && family && <Stack direction={{ xs: "column", sm: "row" }} spacing={1} useFlexGap sx={{ flexWrap: "wrap", rowGap: 2 }}>
      {(family === "one_sample" || family === "paired_readings" || family === "association") &&
        <GroupField label={t("Group", "分组")} groups={groups} value={groupsOf(0)} onChange={(group) => setGroup(0, group, 1)} />}
      {family === "two_groups" && <>
        <GroupField label={t("First group", "第一组")} groups={groups} value={groupsOf(0)} onChange={(group) => setGroup(0, group, 2)} />
        <GroupField label={t("Second group", "第二组")} groups={groups} value={groupsOf(1)} onChange={(group) => setGroup(1, group, 2)} />
      </>}
      {family === "one_sample" && <TextField label={t("Compared with", "比较值")} type="number" value={muText ?? String(value.mu)} sx={{ minWidth: 140 }}
        error={muText !== null && !Number.isFinite(Number(muText))}
        onChange={(event) => {
          // A cleared value leaves the test out of the request while the field stays to type a new one.
          onMuCleared(event.target.value === "" && !event.target.validity.badInput);
          // The text is kept while it is typed ("-", "1."); the value follows when it reads as a number.
          setMuText(event.target.value);
          if (event.target.value.trim() !== "" && Number.isFinite(Number(event.target.value))) update({ mu: Number(event.target.value) });
        }} slotProps={{ htmlInput: { step: "any" } }} />}
      {method.followUps.length > 1 && <TextField select label={t("Comparisons", "多重比较")} value={value.comparisons} sx={{ minWidth: 200 }}
        onChange={(event) => update({ comparisons: event.target.value as Comparisons })}>
        {method.followUps.map((key) => <MenuItem key={key} value={key}>{key === "none" ? t("None", "无") : comparisonName(key, language)}</MenuItem>)}
      </TextField>}
      {value.comparisons === "dunnett" && <GroupField label={t("Control", "对照组")} groups={groups} value={value.control}
        onChange={(control) => update({ control })} />}
      {adjusted.includes(value.comparisons) && <TextField select label={t("Adjustment", "校正方法")} value={value.adjustment} sx={{ minWidth: 180 }}
        onChange={(event) => update({ adjustment: event.target.value as TestSpec["adjustment"] })}>
        {(["holm", "sidak", "bonferroni", "bh"] as const).map((key) => <MenuItem key={key} value={key}>{adjustmentName(key, language)}</MenuItem>)}
      </TextField>}
      {sided.includes(family) && <TextField select label={t("Sides", "检验方向")} value={value.alternative} sx={{ minWidth: 150 }}
        onChange={(event) => update({ alternative: event.target.value as TestSpec["alternative"] })}>
        <MenuItem value="two-sided">{t("Two-sided", "双侧")}</MenuItem>
        <MenuItem value="greater">{t("Greater", "大于")}</MenuItem>
        <MenuItem value="less">{t("Less", "小于")}</MenuItem>
      </TextField>}
      <TextField select label={t("Confidence", "置信水平")} value={value.confidence} sx={{ minWidth: 120 }}
        onChange={(event) => update({ confidence: Number(event.target.value) })}>
        {([[0.9, "90%"], [0.95, "95%"], [0.99, "99%"]] as const).map(([level, text]) => <MenuItem key={level} value={level}>{text}</MenuItem>)}
      </TextField>
      {!auc && family !== "paired_readings" && <TextField select label={t("n counts", "n 的单位")} value={value.unit} sx={{ minWidth: 200 }}
        onChange={(event) => update({ unit: event.target.value as TestSpec["unit"] })}>
        <MenuItem value="experimental_unit">{t("Independent units", "独立实验单位")}</MenuItem>
        {/* A sample holds one level of factor B, so it cannot be followed over factor B. */}
        {!(family === "repeated" && mapping?.factorB) && <MenuItem value="sample">{t("Samples", "样本")}</MenuItem>}
        {family !== "repeated" && <MenuItem value="observation">{t("Observations", "观测值")}</MenuItem>}
      </TextField>}
    </Stack>}
  </Stack>;
}

export function ResearchLabelField({ label, ...field }: Pick<TextFieldProps, "size" | "value" | "onChange" | "disabled" | "error"> & {
  label: string;
}) {
  const t = useTranslations("researchLabels");
  return <TextField {...field} label={label} slotProps={{
    htmlInput: { maxLength: 160 },
    input: { endAdornment: <InputAdornment position="end">
      <InfoTip label={t("formattingHelp", { field: label })}>
        {t("formattingExamples", { subscript: "H_{2}O", superscript: "mm^{2}", italics: "*E. coli*" })}
      </InfoTip>
    </InputAdornment> },
  }} />;
}

export function ChartXYSettings({ model, onModel, groupCount, testSelected, compareEc50, onCompareEc50, auc, canEnableAuc, onAuc }: {
  model: FitModel | null; onModel: (model: FitModel | null) => void;
  groupCount: number | undefined; testSelected: boolean;
  compareEc50: boolean; onCompareEc50: (value: boolean) => void;
  auc: boolean; canEnableAuc: boolean; onAuc: (value: boolean) => void;
}) {
  const t = useTranslations("researchChart");
  return <Stack spacing={1}>
    <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
      <TextField select fullWidth label={t("fitModel")} value={model ?? "none"}
        onChange={(event) => onModel(event.target.value === "none" ? null : event.target.value as FitModel)}>
        <MenuItem value="none">{t("none")}</MenuItem>
        {fitModels.map((key) => <MenuItem key={key} value={key}>{t(`models.${key}`)}</MenuItem>)}
      </TextField>
      {model && <InfoTip label={t("fitModel")}>
        {model === "four_parameter_logistic" && groupCount === undefined ? t("checkGroups") : t("fitPerGroup")}
      </InfoTip>}
    </Stack>
    {model === "four_parameter_logistic" && groupCount === 2 && <Stack direction="row" sx={{ alignItems: "center" }}>
      <FormControlLabel label={t("compareEc50")} disabled={testSelected}
        control={<Checkbox checked={compareEc50} onChange={(_, checked) => onCompareEc50(checked)} />} />
      {testSelected && <InfoTip label={t("compareEc50")}>{t("ec50TestConflict")}</InfoTip>}
    </Stack>}
    <Stack direction="row" sx={{ alignItems: "center" }}>
      <FormControlLabel label={t("aucByUnit")} disabled={!canEnableAuc}
        control={<Checkbox checked={auc} onChange={(_, checked) => onAuc(checked)} />} />
      {!canEnableAuc && <InfoTip label={t("auc")}>{t("aucTestConflict")}</InfoTip>}
    </Stack>
  </Stack>;
}
