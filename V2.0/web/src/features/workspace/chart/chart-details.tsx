"use client";

import { Button, MenuItem, Stack, TextField, Typography } from "@mui/material";
import { useTranslations } from "next-intl";

import { InfoTip } from "@/components/common/info-tip";
import { layerKinds, layers } from "@/domain/capabilities";
import type { ChartChoices } from "@/domain/chart-settings";
import type { ScientificChartSpec } from "@/domain/research-charts";
import type { ChartEditor } from "@/features/workspace/shared/chart-editor";
import { Fold } from "./fold";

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
  if (layers[example].options.includes("peakFit")) {
    rows.length = 1;
    // Two peaks on a sloping line, with a ripple in the place of noise.
    for (let s = 1; s <= 200; s++) {
      const x = 1000 + 4 * s, peak = (at: number, half: number) => 1 / (1 + (x - at) / half * ((x - at) / half));
      rows.push(`s${s},A,1,${(20 + s / 20 + 80 * peak(1350, 45) + 100 * peak(1585, 30) + Math.sin(s * 7)).toFixed(2)},mV,baseline,,${x}`);
    }
  }
  const url = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a"); anchor.href = url; anchor.download = `labviz-${example}-example.csv`;
  anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Thinner and thicker lines, smaller and larger points than usual. */
const LINES = { thin: 0.6, thick: 1.6 }, POINTS = { small: 0.7, large: 1.5 };

/** The settings that are rarely touched. */
export function ChartDetails({ editor: { settings, change }, choices: { layer, takes, numericX, noPoints, badBandwidth, badSeed }, language, legend }: {
  editor: ChartEditor; choices: ChartChoices; language: "en" | "zh"; legend: boolean;
}) {
  const t = useTranslations("chartSettings");
  const { seed, bandwidth, scale, pointRendering } = settings;
  // The names of curves above each other stand where their lines end.
  const places = takes("offset") ? ["right", "none"] as const : ["above", "right", "none"] as const;
  return <Fold label={t("details")} open={badSeed || badBandwidth}>
    <Stack spacing={2} sx={{ pt: 1.5 }}>
      {(legend || settings.legendPlace) && <TextField size="small" select label={t("legend.title")} value={settings.legendPlace ?? places[0]}
        onChange={(event) => change({ legendPlace: event.target.value === places[0] ? null : event.target.value as "right" | "none" }, true)}>
        {places.map((key) => <MenuItem key={key} value={key}>{t(`legend.${key}`)}</MenuItem>)}
      </TextField>}
      {!takes("heat") && <Scale label={t("lines.title")} names={{ thin: t("lines.thin"), usual: t("lines.usual"), thick: t("lines.thick") }} scales={LINES}
        value={settings.lineScale} onChange={(lineScale) => change({ lineScale }, true)} />}
      {!noPoints && <Scale label={t("points.title")} names={{ small: t("points.small"), usual: t("points.usual"), large: t("points.large") }} scales={POINTS}
        value={settings.markerScale} onChange={(markerScale) => change({ markerScale }, true)} />}
      {!numericX && !noPoints && !takes("pairTimes") && <TextField size="small" label={t("seed")} value={seed} error={badSeed}
        onChange={(event) => change({ seed: event.target.value })} slotProps={{ htmlInput: { maxLength: 128 } }} />}
      {takes("bandwidth") && <>
        <TextField size="small" label={t("bandwidth")} type="number" value={bandwidth} error={badBandwidth}
          helperText={badBandwidth ? t("positive") : undefined}
          onChange={(event) => change({ bandwidth: event.target.value })} slotProps={{ htmlInput: { min: 0, step: "any" } }} />
        <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
          <TextField size="small" select fullWidth label={t("density")} value={scale}
            onChange={(event) => change({ scale: event.target.value as ScientificChartSpec["densityScale"] }, true)}>
            <MenuItem value="equal_width">{t("equalWidth")}</MenuItem>
            <MenuItem value="common_density">{t("commonDensity")}</MenuItem>
          </TextField>
          <InfoTip label={t("aboutDensity")}>{t("densityTip", { count: layer.limits.observationsPerGroup! })}</InfoTip>
        </Stack>
      </>}
      {!noPoints && <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
        <TextField size="small" select fullWidth label={t("pointLayer")} value={pointRendering}
          onChange={(event) => change({ pointRendering: event.target.value as typeof pointRendering }, true)}>
          <MenuItem value="auto">{t("pointAuto")}</MenuItem>
          <MenuItem value="vector">{t("pointVector")}</MenuItem>
          <MenuItem value="raster">{t("pointRaster")}</MenuItem>
        </TextField>
        <InfoTip label={t("aboutPointLayer")}>{t("pointLayerTip")}</InfoTip>
      </Stack>}
      <Fold label={t("examples")}>
        <Typography variant="body2" sx={{ py: 1 }}>{t("examplesText")}</Typography>
        {layerKinds.map((key) => <Button key={key} size="small" onClick={() => downloadExample(key)}>{layers[key].short[language]} CSV</Button>)}
      </Fold>
    </Stack>
  </Fold>;
}

/** A size by name; one that was set by another way keeps its number. */
function Scale({ label, names, scales, value, onChange }: {
  label: string; names: Record<string, string>; scales: Record<string, number>; value: number | null; onChange: (scale: number | null) => void;
}) {
  const own = value !== null && !Object.values(scales).includes(value);
  return <TextField size="small" select label={label} value={value ?? "usual"} onChange={(event) => onChange(event.target.value === "usual" ? null : Number(event.target.value))}>
    {Object.entries(names).map(([key, name]) => <MenuItem key={key} value={scales[key] ?? "usual"}>{name}</MenuItem>)}
    {own && <MenuItem value={value}>{Math.round(value * 100)} %</MenuItem>}
  </TextField>;
}
