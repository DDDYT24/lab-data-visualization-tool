"use client";

import {
  Autocomplete, Box, Checkbox, FormControlLabel, MenuItem, Radio, RadioGroup, Stack, TextField, Typography,
} from "@mui/material";
import { useTranslations } from "next-intl";

import { InfoTip } from "@/components/common/info-tip";
import { methods, type Comparisons, type LayerKind, type MethodFamily } from "@/domain/capabilities";
import { defaultTest, testsOffered, type TestChoice, type TestSection, type TestSpec } from "@/domain/research-analysis";
import type { MuInput } from "@/domain/chart-settings";
import { adjustmentName, comparisonName, type Language } from "@/domain/methods-sentence";
import { fitModels, isLine, type FitBand, type FitModel } from "@/domain/research-charts";
import { Fold } from "./fold";

const adjusted: Comparisons[] = ["dunn", "within_group", "per_time", "levels_first", "levels_all"];
const sided: MethodFamily[] = ["one_sample", "two_groups", "paired_readings", "association"];

export function GroupField({ label, groups, value, onChange }: {
  label: string; groups: string[]; value: string | null; onChange: (value: string | null) => void;
}) {
  return <Autocomplete size="small" freeSolo options={groups} value={value ?? ""}
    onInputChange={(_, next) => onChange(next.trim() ? next : null)}
    renderInput={(params) => <TextField {...params} label={label} />} />;
}

export type ChartTestProps = {
  kind: LayerKind; mapping: Record<string, string | null> | undefined; groups: string[]; language: Language; auc: boolean;
  value: TestSpec | null; mu: MuInput; onChange: (value: TestSpec | null, mu: MuInput, picked: boolean) => void;
};

/** What the chosen test assumes; before, which one is for what, or why none can be chosen. */
export function ChartTestTip({ value, language, disabled }: Pick<ChartTestProps, "value" | "language"> & { disabled: boolean }) {
  const t = useTranslations("chartSettings");
  if (!value) return <InfoTip label={t(disabled ? "part.test" : "whichTest")}><Box component="span" sx={{ display: "block", whiteSpace: "pre-line" }}>{t(disabled ? "compareEc50First" : "whichTestTip")}</Box></InfoTip>;
  const { assumes, note } = methods[value.method];
  return <InfoTip label={t("assumes")}>{assumes[language]}{note ? `${language === "zh" ? "" : " "}${note[language]}` : ""}</InfoTip>;
}

const choiceKey = ({ method, comparisons }: TestChoice) => `${method}:${comparisons}`;

/** The tests the data allow, each with the comparisons after it, chosen by one action. None is chosen beforehand. */
export function ChartTestChoice({ kind, mapping, groups, language, auc, value, onChange, disabled }: ChartTestProps & { disabled: boolean }) {
  const t = useTranslations("chartSettings");
  const { fitting, others } = testsOffered(kind, mapping, groups.length, auc);
  const nameOf = ({ method, comparisons }: TestChoice) => comparisons === "none" ? methods[method].label[language]
    : t("testAndFollowUp", { test: methods[method].label[language], followUp: comparisonName(comparisons, language) });
  const all = [...fitting, ...others].flatMap(({ choices }) => choices);
  // A follow-up that is no choice of its own stands with its test.
  const chosen = value && (all.find((item) => item.method === value.method && item.comparisons === value.comparisons) ?? all.find((item) => item.method === value.method));
  function choose(key: string) {
    const next = all.find((item) => choiceKey(item) === key);
    if (!next) { onChange(null, { text: null, cleared: false }, true); return; }
    // Another comparison after the same test keeps what was set for it.
    const test = value?.method === next.method ? value : { ...defaultTest(next.method, mapping), ...(auc && { unit: "experimental_unit" as const }) };
    onChange({ ...test, comparisons: next.comparisons, control: null }, { text: null, cleared: false }, true);
  }
  const row = (key: string, label: string) => <FormControlLabel key={key} value={key} disabled={disabled} label={label} control={<Radio size="small" sx={{ p: 0.5, mr: 0.5 }} />}
    sx={{ display: "flex", m: 0, px: 0.25, minHeight: 30, "@media (pointer: coarse)": { minHeight: 40 }, borderRadius: 1, transition: "background-color 150ms",
      "&:hover": { bgcolor: disabled ? undefined : "action.hover" }, "& .MuiFormControlLabel-label": { typography: "body2" } }} />;
  const sectionsOf = (sections: TestSection[], named: boolean) => sections.map(({ of, choices }) => <Box key={of} role="group" aria-label={t(`section.${of}`)}>
    {named && <Typography variant="body2" color="text.secondary" sx={{ pt: 0.75, pl: 0.75 }}>{t(`section.${of}`)}</Typography>}
    {choices.map((choice) => row(choiceKey(choice), nameOf(chosen === choice && value ? value : choice)))}
  </Box>);
  return <RadioGroup aria-label={t("part.test")} value={chosen ? choiceKey(chosen) : "none"} onChange={(_, key) => choose(key)}>
    {row("none", t("none"))}
    {sectionsOf(fitting, fitting.length > 1)}
    {others.length > 0 && <Fold label={t("otherTests")} open={others.some(({ choices }) => choices.includes(chosen!))}>{sectionsOf(others, true)}</Fold>}
  </RadioGroup>;
}

/** What a test has to be told before it can be computed: the groups, or the value to compare with. */
export function ChartTestNeeds({ groups, value, mu, onChange }: ChartTestProps) {
  const t = useTranslations("chartSettings");
  if (!value) return null;
  const { family } = methods[value.method];
  const groupsOf = (index: number) => value.groups[index] ?? null;
  const field = (index: number, size: number, label: string) => <GroupField label={label} groups={groups} value={groupsOf(index)} onChange={(group) => {
    const next = Array.from({ length: size }, (_, i) => (i === index ? group : groupsOf(i)));
    onChange({ ...value, groups: next.every((item) => item === null) ? [] : next }, mu, false);
  }} />;
  // Data of one group, or of exactly two for a test of two, leave nothing to name.
  const single = ["one_sample", "paired_readings", "association"].includes(family) && (groups.length > 1 || value.groups.length > 0);
  const pair = family === "two_groups" && (groups.length !== 2 || value.groups.length > 0);
  if (!single && !pair && family !== "one_sample") return null;
  return <Stack spacing={2}>
    {single && field(0, 1, t("group"))}
    {pair && <>{field(0, 2, t("firstGroup"))}{field(1, 2, t("secondGroup"))}</>}
    {family === "one_sample" && <TextField size="small" label={t("comparedWith")} type="number" value={mu.text ?? String(value.mu)}
      error={mu.text !== null && !Number.isFinite(Number(mu.text))}
      onChange={(event) => {
        const text = event.target.value;
        // The text is kept while it is typed; the value follows when it reads as a number.
        onChange(text.trim() !== "" && Number.isFinite(Number(text)) ? { ...value, mu: Number(text) } : value,
          { text, cleared: text === "" && !event.target.validity.badInput }, false);
      }} slotProps={{ htmlInput: { step: "any" } }} />}
  </Stack>;
}

/** The options of the chosen test. */
export function ChartTestOptions(props: ChartTestProps) {
  const { mapping, groups, language, auc, value, mu, onChange } = props;
  const t = useTranslations("chartSettings");
  if (!value) return null;
  const { family, followUps } = methods[value.method];
  const update = (change: Partial<TestSpec>, picked = false) => onChange({ ...value, ...change }, mu, picked);
  return <Stack spacing={2}>
    <ChartTestNeeds {...props} />
    {followUps.length > 1 && <TextField size="small" select label={t("comparisons")} value={value.comparisons}
      onChange={(event) => update({ comparisons: event.target.value as Comparisons }, true)}>
      {followUps.map((key) => <MenuItem key={key} value={key}>{key === "none" ? t("none") : comparisonName(key, language)}</MenuItem>)}
    </TextField>}
    {value.comparisons === "dunnett" && <GroupField label={t("control")} groups={groups} value={value.control}
      onChange={(control) => update({ control })} />}
    {adjusted.includes(value.comparisons) && <TextField size="small" select label={t("adjustment")} value={value.adjustment}
      onChange={(event) => update({ adjustment: event.target.value as TestSpec["adjustment"] }, true)}>
      {(["holm", "sidak", "bonferroni", "bh"] as const).map((key) => <MenuItem key={key} value={key}>{adjustmentName(key, language)}</MenuItem>)}
    </TextField>}
    {sided.includes(family) && <TextField size="small" select label={t("sides")} value={value.alternative}
      onChange={(event) => update({ alternative: event.target.value as TestSpec["alternative"] }, true)}>
      <MenuItem value="two-sided">{t("twoSided")}</MenuItem>
      <MenuItem value="greater">{t("greater")}</MenuItem>
      <MenuItem value="less">{t("less")}</MenuItem>
    </TextField>}
    <TextField size="small" select label={t("confidence")} value={value.confidence}
      onChange={(event) => update({ confidence: Number(event.target.value) }, true)}>
      {([[0.9, "90%"], [0.95, "95%"], [0.99, "99%"]] as const).map(([level, text]) => <MenuItem key={level} value={level}>{text}</MenuItem>)}
    </TextField>
    {!auc && family !== "paired_readings" && <TextField size="small" select label={t("nCounts")} value={value.unit}
      onChange={(event) => update({ unit: event.target.value as TestSpec["unit"] }, true)}>
      <MenuItem value="experimental_unit">{t("units")}</MenuItem>
      {/* A sample holds one level of factor B, so it cannot be followed over factor B. */}
      {!(family === "repeated" && mapping?.factorB) && <MenuItem value="sample">{t("samples")}</MenuItem>}
      {family !== "repeated" && <MenuItem value="observation">{t("observations")}</MenuItem>}
    </TextField>}
  </Stack>;
}

export function ChartXYSettings({ model, onModel, groupCount, testSelected, compareEc50, onCompareEc50, auc, canEnableAuc, onAuc, band, onBand, equation, onEquation, hasErrors, weights, onWeights }: {
  model: FitModel | null; onModel: (model: FitModel | null) => void;
  groupCount: number | undefined; testSelected: boolean;
  compareEc50: boolean; onCompareEc50: (value: boolean) => void;
  auc: boolean; canEnableAuc: boolean; onAuc: (value: boolean) => void;
  band: FitBand | null; onBand: (value: FitBand | null) => void; equation: boolean; onEquation: (value: boolean) => void;
  hasErrors: boolean; weights: boolean; onWeights: (value: boolean) => void;
}) {
  const t = useTranslations("researchChart");
  return <Stack spacing={1}>
    <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
      <TextField size="small" select fullWidth label={t("fitModel")} value={model ?? "none"}
        onChange={(event) => onModel(event.target.value === "none" ? null : event.target.value as FitModel)}>
        <MenuItem value="none">{t("none")}</MenuItem>
        {fitModels.map((key) => <MenuItem key={key} value={key}>{t(`models.${key}`)}</MenuItem>)}
      </TextField>
      {model && <InfoTip label={t("fitModel")}>
        {model === "four_parameter_logistic" && groupCount === undefined ? t("checkGroups") : t("fitPerGroup")}
      </InfoTip>}
    </Stack>
    {isLine(model) && <Stack spacing={1} sx={{ pt: 1 }}>
      <TextField size="small" select label={t("band")} value={band ?? "none"}
        onChange={(event) => onBand(event.target.value === "none" ? null : event.target.value as FitBand)}>
        {(["none", "mean", "prediction"] as const).map((key) =>
          <MenuItem key={key} value={key} disabled={key === "prediction" && hasErrors && weights}>{t(`bands.${key}`)}</MenuItem>)}
      </TextField>
      <Stack direction="row">
        <FormControlLabel label={t("equation")} control={<Checkbox checked={equation} onChange={(_, checked) => onEquation(checked)} />} />
      </Stack>
      {hasErrors && <Stack direction="row">
        <FormControlLabel label={t("weights")} control={<Checkbox checked={weights} onChange={(_, checked) => onWeights(checked)} />} />
      </Stack>}
    </Stack>}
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
