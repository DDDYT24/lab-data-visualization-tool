"use client";

import { Autocomplete, Box, Button, Checkbox, FormControlLabel, MenuItem, Stack, TextField, Typography } from "@mui/material";
import { useTranslations } from "next-intl";

import { summaries } from "@/domain/capabilities";
import { changedTest, namedControl, type ChartChoices, type ChartData, type Normalise } from "@/domain/chart-settings";
import type { CategoryStyle, MarksShown, ScientificChartSpec } from "@/domain/research-charts";
import { focusRing, moves, still } from "@/components/common/styles";
import type { ChartEditor } from "@/features/workspace/shared/chart-editor";
import { ResearchLabelField } from "@/features/workspace/shared/research-label-field";
import { ChartConditions } from "./chart-conditions";
import type { ChartPart } from "./chart-parts";
import { PeakNumbers, type PeakProps } from "./chart-peaks";
import { ChartTestOptions, ChartXYSettings, type ChartTestProps } from "./research-chart-test";

export type ChartSettingsProps = {
  editor: ChartEditor; choices: ChartChoices; data: ChartData; showFit: boolean; language: "en" | "zh";
  /** The spec of the figure on the screen: what the server chose where the settings leave it to it. */
  drawn: ScientificChartSpec | undefined;
  /** The most of the comparisons that the last computed figure had room to mark. */
  marksFit: MarksShown;
  /** How wide the bins of the histogram on the screen are. */
  barWidth?: number;
  /** How much higher each curve on the screen is than the one below it. */
  curveStep?: number;
  /** The rows of a heat map as it is drawn. */
  rows?: string[];
  /** Whether the figure on the screen names its colours in a legend. */
  legend: boolean;
} & PeakProps;

export const testProps = ({ editor: { settings, change }, choices, data, language }: ChartSettingsProps): ChartTestProps => ({
  kind: settings.kind, mapping: data.mapping, groups: data.groups, language, auc: choices.auc, value: choices.chosenTest, mu: settings.mu,
  onChange: (test, mu, picked) => change({ ...changedTest(settings, test, choices.control), mu }, picked),
});

/** The settings of one part of the figure. */
export function ChartPartSettings({ part, ...props }: ChartSettingsProps & { part: ChartPart }) {
  const { editor: { settings, change }, choices, data, showFit, language, drawn } = props;
  const t = useTranslations("chartSettings");
  const xyText = useTranslations("researchChart");
  const refused = useTranslations("refusals");
  const { groups, times = [] } = data;
  const { takes, numericX, fit, auc } = choices;
  const { normalise } = settings;
  switch (part.kind) {
    case "peak": return <PeakNumbers {...props} name={part.name} />;
    case "title": return <ResearchLabelField size="small" label={t("chartTitle")} value={settings.title}
      onChange={(event) => change({ title: event.target.value })} />;
    case "yAxis": return <Stack spacing={2}>
      <ResearchLabelField size="small" label={t("measurement")} value={settings.valueTitle ?? ""}
        onChange={(event) => change({ valueTitle: event.target.value || null })} />
      <FormControlLabel label={t("normalise")} control={<Checkbox checked={normalise !== null}
        onChange={(_, checked) => change({ normalise: checked ? { control: choices.control ?? "", scale: "fold" } : null }, true)} />} />
      {normalise && <>
        <Autocomplete size="small" freeSolo options={groups} value={normalise.control} fullWidth
          onInputChange={(_, control) => change({ normalise: { ...normalise, control } })}
          renderInput={(params) => <TextField {...params} label={t("controlGroup")} />} />
        <TextField size="small" select label={t("scale")} value={normalise.scale}
          onChange={(event) => change({ normalise: { ...normalise, scale: event.target.value as Normalise["scale"] } }, true)}>
          <MenuItem value="fold">{t("fold")}</MenuItem>
          <MenuItem value="percent">{t("percent")}</MenuItem>
        </TextField>
      </>}
    </Stack>;
    case "xAxis": return takes("pairTimes") ? <Stack spacing={2}>
      {(["firstTime", "secondTime"] as const).map((name, at) => <TextField key={name} size="small" label={t(name)} select={times.length > 1} value={choices.pairTimes[at]}
        onChange={(event) => {
          const next = [...choices.pairTimes], other = 1 - at;
          // The time of the other reading is given back in exchange.
          if (times.length > 1 && next[other] === event.target.value) next[other] = next[at];
          next[at] = event.target.value;
          change({ first: next[0], second: next[1] }, times.length > 1);
        }}>{times.map((time) => <MenuItem key={time} value={time}>{time}</MenuItem>)}</TextField>)}
    </Stack> : <Stack spacing={2} useFlexGap>
      <FormControlLabel label={t("countLabels")} control={<Checkbox checked={(settings.countLabels ?? settings.base?.spec.countLabels) !== "none"}
        // A chart of an earlier version goes back to its own words.
        onChange={(_, shown) => change({ countLabels: !shown ? "none" : settings.base && !settings.base.spec.countLabels ? null : "n" }, true)} />} />
      <ChartConditions table={settings.conditions} groups={groups} language={language} closed={settings.orientation ? refused("chart-orientation-conditions") : null}
        onChange={(conditions, picked) => change({ conditions }, picked)} />
    </Stack>;
    case "summary": return <Stack spacing={2}>
      <TextField size="small" select label={t("summary")} value={choices.chosenSummary ?? "default"}
        onChange={(event) => change({ summary: event.target.value === "default" ? null : event.target.value as ScientificChartSpec["summary"] }, true)}>
        {choices.layer.defaultSummary !== "none" && <MenuItem value="default">{t("automatic")}</MenuItem>}
        {!choices.requiresSummary && <MenuItem value="none">{t("none")}</MenuItem>}
        {choices.availableSummaries.map((key) => <MenuItem key={key} value={key}>{summaries[key].label[language]}</MenuItem>)}
      </TextField>
      {choices.chosenSummary !== "none" && <SummaryUnit {...props.editor} />}
    </Stack>;
    case "curve": return numericX && <Stack spacing={1}>
      <ChartXYSettings model={settings.fitModel} onModel={(fitModel) => change({ fitModel, compareEc50: false }, true)}
        groupCount={data.fitGroupCount} testSelected={choices.chosenTest !== null} compareEc50={fit?.compareEc50 ?? false}
        onCompareEc50={(compareEc50) => change({ compareEc50 }, true)} auc={auc} canEnableAuc={choices.canEnableAuc} onAuc={(aucEnabled) => change({ aucEnabled }, true)}
        band={fit?.band ?? null} onBand={(fitBand) => change({ fitBand }, true)} equation={settings.fitEquation} onEquation={(fitEquation) => change({ fitEquation }, true)}
        hasErrors={!!data.mapping?.errorKind} weights={settings.fitWeights}
        onWeights={(fitWeights) => change({ fitWeights }, true)} />
      {fit && <Stack direction="row"><FormControlLabel label={xyText("showFitParameters")}
        control={<Checkbox checked={showFit} onChange={(_, checked) => change({ showFitParameters: checked }, true)} />} /></Stack>}
    </Stack>;
    case "test": return <ChartTestOptions {...testProps(props)} />;
    case "group":
    case "level": return <Stack spacing={2} sx={{ alignItems: "flex-start" }}>
      {(part.kind === "level" || !choices.coloursLevels) && !choices.takes("heat") && <Colour name={part.name} drawn={drawn?.categoryStyles} chosen={settings.styles}
        onChange={(styles, picked) => change({ styles }, picked)} />}
      {/* Where the values are normalised to another group, naming it once more joins the two. */}
      {part.kind === "group" && groups.length > 1 && (choices.layer.tests || normalise) && (part.name === choices.control && (!normalise || normalise.control.trim() === part.name) ? <Typography variant="body2" color="text.secondary">{t("control")}</Typography>
        : <Button size="small" variant="outlined" onClick={() => change(namedControl(settings, part.name), true)}>{t("useAsControl")}</Button>)}
    </Stack>;
  }
}

/** What each value of a summary stands for: the readings of one unit are averaged first. */
export function SummaryUnit({ settings, change }: ChartSettingsProps["editor"]) {
  const t = useTranslations("chartSettings");
  return <TextField size="small" select label={t("summaryUnit")} value={settings.summaryUnit ?? "default"}
    onChange={(event) => change({ summaryUnit: event.target.value === "default" ? null : event.target.value as ScientificChartSpec["summaryUnit"] }, true)}>
    <MenuItem value="default">{t("automatic")}</MenuItem>
    <MenuItem value="experimental_unit">{t("unitExperimental")}</MenuItem>
    <MenuItem value="sample">{t("unitSample")}</MenuItem>
    <MenuItem value="observation">{t("unitObservation")}</MenuItem>
  </TextField>;
}

/** The colour of a group or level, until one is chosen the server's. */
function Colour({ name, drawn, chosen, onChange }: {
  name: string; drawn: CategoryStyle[] | undefined; chosen: CategoryStyle[]; onChange: (styles: CategoryStyle[], picked: boolean) => void;
}) {
  const t = useTranslations("chartSettings");
  const own = chosen.find(({ group }) => group === name), shown = own ?? drawn?.find(({ group }) => group === name);
  if (!shown) return null;
  const others = chosen.filter((style) => style !== own);
  return <Stack direction="row" spacing={1.5} sx={{ alignItems: "center" }}>
    <Box component="input" type="color" aria-label={t("colour")} value={shown.color.toLowerCase()}
      onChange={(event: React.ChangeEvent<HTMLInputElement>) => onChange([...others, { ...shown, color: event.target.value }], false)}
      sx={{ width: 44, height: 32, p: 0, border: 1, borderColor: "divider", borderRadius: 1, bgcolor: "transparent", cursor: "pointer", transition: moves,
        "&::-webkit-color-swatch-wrapper": { p: "3px" }, "&::-webkit-color-swatch": { border: 0, borderRadius: "4px" }, "&:hover": { transform: "scale(1.06)" }, "&:focus-visible": focusRing, ...still }} />
    <Typography variant="body2" sx={{ fontVariantNumeric: "tabular-nums" }}>{shown.color.toUpperCase()}</Typography>
    {own && <Button size="small" onClick={() => onChange(others, true)}>{t("automatic")}</Button>}
  </Stack>;
}
