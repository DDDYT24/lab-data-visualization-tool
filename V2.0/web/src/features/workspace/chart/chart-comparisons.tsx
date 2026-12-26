"use client";

import { useTranslations } from "next-intl";
import { Box, Stack, Typography } from "@mui/material";

import { estimateName, formatInterval, formatNumber, pWords, type Language } from "@/domain/methods-sentence";
import type { Analysis } from "@/domain/research-analysis";
import { contrastName } from "@/features/workspace/shared/research-chart-results";

type Row = { name: string; difference: string; estimate: number | null; lower: number | null; upper: number | null; p: number; pText?: string };

/** What there is to compare in an analysis: its comparisons, or the one difference it estimated. */
function rowsOf({ result, parameters }: Analysis, language: Language, difference: string) {
  const { comparisons, estimate, p, pText } = result;
  if (comparisons) return { level: parameters.confidence, none: 0, rows: comparisons.rows.map((row): Row => ({ ...row, name: contrastName(row, language), difference })) };
  if (!estimate || p === null) return { level: 0, none: 0, rows: [] };
  // Where the interval holds this value, the data agree with no effect.
  const none = estimate.name === "ec50_ratio" ? 1 : ["mean", "pseudomedian"].includes(estimate.name) ? parameters.mu : 0;
  return { level: estimate.level, none, rows: [{ ...estimate, name: estimateName(estimate.name, language), estimate: estimate.value, difference: "", p, pText }] as Row[] };
}

export const hasComparisons = (analysis: Analysis) => rowsOf(analysis, "en", "").rows.length > 0;

/** Each comparison with its p, its estimate and its interval, all on one scale. */
export function ChartComparisons({ analysis, language }: { analysis: Analysis; language: Language }) {
  const t = useTranslations("researchChart");
  const { rows, level, none } = rowsOf(analysis, language, t("difference"));
  const ends = [none, ...rows.flatMap(({ estimate, lower, upper }) => [estimate, lower, upper])].filter((end): end is number => end !== null);
  const low = Math.min(...ends), width = Math.max(...ends) - low;
  // Places on the screen only: every number is the server's. An open interval runs to the edge.
  const at = (value: number | null, edge: number) => `${value === null || !width ? edge : ((value - low) / width) * 100}%`;
  return <Stack component="ul" spacing={1.5} aria-label={t("comparisons")} sx={{ m: 0, p: 0, listStyle: "none", fontVariantNumeric: "tabular-nums" }}>
    {rows.map(({ name, difference, estimate, lower, upper, p, pText }, index) => <Box component="li" key={index}>
      <Stack direction="row" sx={{ gap: 1, justifyContent: "space-between", alignItems: "baseline" }}>
        <Typography component="span" variant="body2" sx={{ minWidth: 0, overflowWrap: "anywhere" }}>{name}</Typography>
        <Typography component="span" variant="body2" sx={{ flex: "none" }}>{pWords({ p, pText })}</Typography>
      </Stack>
      {estimate !== null && <>
        {(lower !== null || upper !== null) && <Box aria-hidden sx={{ position: "relative", height: 12, mx: 0.5 }}>
          <Box sx={{ position: "absolute", left: at(none, 0), top: 0, bottom: 0, borderLeft: 1, borderColor: "divider" }} />
          <Box sx={{ position: "absolute", left: at(lower, 0), right: `calc(100% - ${at(upper, 100)})`, top: 5, height: "1.5px", bgcolor: "text.primary" }} />
          <Box sx={{ position: "absolute", left: at(estimate, 0), top: 6, width: 7, height: 7, borderRadius: "50%", bgcolor: "text.primary", transform: "translate(-50%, -50%)" }} />
        </Box>}
        <Typography variant="body2" color="text.secondary" sx={{ fontSize: "0.8125rem" }}>{[difference, formatNumber(estimate), formatInterval(lower, upper, level, language)].filter(Boolean).join(" ")}</Typography>
      </>}
    </Box>)}
  </Stack>;
}
