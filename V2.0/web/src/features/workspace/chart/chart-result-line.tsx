"use client";

import { useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslations } from "next-intl";
import { Box, Button, ButtonBase, Popover, Stack, Typography } from "@mui/material";
import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";

import { layers, summaries } from "@/domain/capabilities";
import { analysisMethodLabel, comparisonName, methodLabel, resultTexts, type FactorNames, type Language } from "@/domain/methods-sentence";
import type { Analysis } from "@/domain/research-analysis";
import type { DrawnChart, ScientificChart, ScientificChartSpec } from "@/domain/research-charts";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { focusRing, moves, still } from "@/components/common/styles";
import { useRefusalText } from "@/lib/use-refusal-text";

/** More groups than this are told by the least and the most of them. */
const LISTED = 12;
/** What takes less time than this to compute is not announced to the eye. */
const PATIENCE = "150ms";
/** Its place is kept while there is nothing to tell. */
export const RESULT_LINE_HEIGHT = 40;

type Left = { row: number; column: string; source?: string; text: string; reason: string };

/** The excluded values of a drawing, or of a saved chart, whose rows end with them. */
function ExcludedValues({ projectId, drawn, chart }: { projectId: string; drawn: DrawnChart | null; chart: ScientificChart | null }) {
  const t = useTranslations("researchChart");
  const refusalText = useRefusalText();
  const saved = useQuery({
    queryKey: ["chart-excluded", projectId, chart?.id], enabled: !drawn && !!chart, staleTime: Infinity, retry: false,
    queryFn: () => researchChartApi.get(projectId, chart!.id, chart!.observations),
  });
  const sources = (drawn?.chart ?? chart)!.sources;
  const nameOf = (index: number) => sources.length > 1 ? sources[index]?.name : undefined;
  const left: Left[] | undefined = drawn ? drawn.excludedCells.map(({ cell: [source, row, column], ...rest }) => ({ ...rest, row: row + 1, column: drawn.columns[column] ?? "", source: nameOf(source) }))
    : saved.data?.rows.map(({ lineage: [cell], reportedText, exclusionReason }) => ({ row: cell!.row, column: cell!.column, text: reportedText, reason: exclusionReason ?? "",
      source: nameOf(sources.findIndex(({ id }) => id === cell!.sourceId)) }));
  if (!left) return <Typography variant="body2" role="status" color={saved.isError ? "error" : undefined}>{saved.isError ? refusalText(saved.error) : t("loading")}</Typography>;
  const more = (drawn?.chart ?? chart)!.excluded - left.length;
  return <Stack component="ul" spacing={0.75} aria-label={t("excludedValues")} sx={{ m: 0, p: 0, listStyle: "none" }}>
    {left.map(({ row, column, source, text, reason }, index) => <Typography component="li" variant="body2" key={index} sx={{ overflowWrap: "anywhere" }}>
      {source && `${source}: `}{t("pointCell", { column, row })}{" · "}
      <Box component="span" sx={{ textDecoration: "line-through", color: "text.secondary" }}>{text}</Box>{reason && ` · ${reason}`}
    </Typography>)}
    {more > 0 && <Typography component="li" variant="body2" color="text.secondary">{t("excludedMore", { count: more })}</Typography>}
  </Stack>;
}

/** "8, 8, 8", a group of several places as "5–6". */
function perGroup(ranges: (readonly [number, number])[], language: Language) {
  const shown = ranges.length > LISTED ? [[Math.min(...ranges.map(([low]) => low)), Math.max(...ranges.map(([, high]) => high))] as const] : ranges;
  return shown.map(([low, high]) => low === high ? String(low) : `${low}–${high}`).join(language === "zh" ? "、" : ", ");
}

/**
 * The result under the figure: the test with its statistic, p and n, or what is drawn and its n.
 * While the next is computed (`computing`) no p of the one before is shown. The button opens the
 * whole of it.
 */
export function ChartResultLine({ projectId, chart, drawn, spec, analysis, failed, names, language, current, computing, open, onOpen, panel, label }: {
  projectId: string; language: Language; names: FactorNames; spec: ScientificChartSpec;
  /** The saved chart on the screen, or the drawing of one that is not saved. */
  chart: ScientificChart | null; drawn: DrawnChart | null;
  /** The comparison of what is on the screen; null while it is computed, without one, and where it was refused (`failed`). */
  analysis: Analysis | null; failed: boolean;
  /** The figure is of the table and the settings as they are now. */
  current: boolean; computing: boolean;
  open: boolean; onOpen: (open: boolean) => void; panel: string; label: string;
}) {
  const t = useTranslations("researchChart");
  const testText = useTranslations("chartSettings");
  const [listing, setListing] = useState(false);
  const count = useRef<HTMLButtonElement>(null);
  const shown = (drawn?.chart ?? chart)!;
  const { counts, observations, excluded } = shown;
  // Means whose table does not say of how many values they are have neither.
  const readings = counts?.flatMap((count) => count.readings ? [count.readings] : []) ?? [];
  const independent = counts?.flatMap(({ n }) => n ? [n] : []) ?? [];
  const n = analysis ? `n = ${perGroup(analysis.groups.map((group) => [group.n, group.n]), language)}`
    : counts?.length && readings.length < counts.length ? "" : !counts?.length ? t("values", { count: observations })
      : independent.length < counts.length ? t("readings", { count: perGroup(readings, language) })
        : `n = ${perGroup(independent, language)}${sameValues(counts) ? "" : ` (${t("readings", { count: observations })})`}`;
  const compares = !!spec.test || !!spec.fit?.compareEc50;
  const asked = !analysis && !failed ? spec.test : null;
  const method = analysis ? analysisMethodLabel(analysis, language) : asked && methodLabel(asked.method, language);
  const followUp = analysis ? analysis.result.comparisons?.method : asked && asked.comparisons !== "none" ? asked.comparisons : null;
  const name = method ? followUp ? testText("testAndFollowUp", { test: method, followUp: comparisonName(followUp, language) }) : method
    : spec.summary !== "none" ? summaries[spec.summary]?.label[language] ?? spec.summary : layers[spec.kind as string]?.short[language] ?? spec.kind;
  // An old p must not stand beside a new table. What holds no p only steps back, as the figure does.
  const hidden = !current && compares;
  const back = { opacity: current ? 1 : 0.4, transition: "opacity 180ms ease, color 150ms", transitionDelay: current ? "0ms" : "200ms, 0ms", ...still };
  return <Stack direction="row" data-testid="chart-result" sx={{ alignItems: "baseline", gap: 1, minHeight: RESULT_LINE_HEIGHT }}>
    <Stack direction="row" useFlexGap role="status" aria-busy={computing} sx={{ flex: 1, minWidth: 0, flexWrap: "wrap", alignItems: "baseline", columnGap: 1.25, rowGap: 0.25, py: 1, fontVariantNumeric: "tabular-nums" }}>
      <Stack direction="row" useFlexGap data-testid="chart-result-text" sx={{ minWidth: 0, flexWrap: "wrap", alignItems: "baseline", columnGap: 1.25, rowGap: 0.25 }}>
        <Typography component="span" variant="body2" sx={{ fontWeight: 600, ...back }}>{name}</Typography>
        {/* It stands where the statistic will, so that a narrow line keeps its height. */}
        {computing && <Typography component="span" variant="body2" color="text.secondary" data-testid="chart-computing"
          sx={{ "@keyframes labviz-await": { from: { opacity: 0 } }, animation: `labviz-await 200ms ease ${PATIENCE} backwards`, ...still }}>{t("computing")}</Typography>}
        {analysis && !hidden && resultTexts(analysis, names, language).map(({ term, text }) => <Typography component="span" variant="body2" key={term ?? ""}>{term && `${term}: `}{text}</Typography>)}
        {!hidden && <Typography component="span" variant="body2" color="text.secondary" sx={back}>{n}</Typography>}
        {!hidden && excluded > 0 && <ButtonBase ref={count} disableRipple aria-haspopup="dialog" aria-expanded={listing} onClick={() => setListing(true)}
          sx={{ typography: "body2", color: "text.secondary", borderRadius: 0.5, textDecoration: "underline", textUnderlineOffset: 3, textDecorationStyle: "dotted", ...back,
            "&:hover": { color: "text.primary" }, "&:focus-visible": focusRing }}>{t("excluded", { count: excluded })}</ButtonBase>}
      </Stack>
    </Stack>
    <Button size="small" aria-expanded={open} aria-controls={panel} onClick={() => onOpen(!open)} sx={{ flex: "none" }}
      endIcon={<ExpandMoreRoundedIcon sx={{ transform: open ? "rotate(180deg)" : "none", transition: moves, "@media (prefers-reduced-motion: reduce)": { transition: "none" } }} />}>{label}</Button>
    <Popover open={listing && excluded > 0} anchorEl={() => count.current} onClose={() => setListing(false)} anchorOrigin={{ vertical: "bottom", horizontal: "left" }}
      slotProps={{ paper: { role: "dialog", "aria-label": t("excludedValues"), tabIndex: -1, sx: { p: 2, maxWidth: 380, maxHeight: 320 } } }}>
      <ExcludedValues projectId={projectId} drawn={drawn} chart={chart} />
    </Popover>
  </Stack>;
}

/** Whether every reading of a chart is a unit of its own. */
const sameValues = (counts: NonNullable<ScientificChart["counts"]>) => counts.every(({ n, readings }) => n?.[0] === readings?.[0] && n?.[1] === readings?.[1]);
