"use client";

import { Box, MenuItem, TextField } from "@mui/material";
import { useTranslations } from "next-intl";

import { labelText } from "@/components/common/label-markup";
import { summaries, type SummaryKey } from "@/domain/capabilities";
import { estimateName, formatInterval, formatLevel, formatNumber, type Language } from "@/domain/methods-sentence";
import type { Traced } from "@/domain/research-charts";
import { cellName } from "@/domain/table-draft";
import { contrastName } from "@/features/workspace/shared/research-chart-results";
import type { ChartPart } from "./chart-parts";
import { tracedKey, type ChartTracing } from "./use-chart-trace";

/** The part of the figure an entry is opened with; the line of a correlation is a curve, and what compares two curves stands with them. */
const partOf = ({ kind, marks }: Traced): ChartPart["kind"][] => kind === "summary" ? ["summary"] : kind === "curve" ? ["curve"] : marks[0]?.startsWith("xy-") ? ["curve", "test"] : ["test"];
/** What an n counts, where that is not the values themselves. */
const unitOf = (entry: Traced) => "unit" in entry && entry.unit !== "observation" ? entry.unit : null;

function nameOf({ kind, groups, at }: Traced, language: Language) {
  if (kind === "comparison" && groups.length === 2) return contrastName({ groups: [groups[0]!, groups[1]!], at: at ?? undefined }, language);
  return [formatLevel(groups[0], language), ...(at === null ? [] : [formatLevel(at, language)])].join(" · ");
}

/** What a mean, a curve or a comparison of the open part says, and the cells it was computed from. */
export function TraceNumbers({ part, tracing, language, current, compared }: {
  part: ChartPart; tracing: ChartTracing; language: Language;
  /** No number of another table or other settings is shown; its place is kept. */
  current: boolean;
  /** The same for what a test says, which can come after the drawing. */
  compared: boolean;
}) {
  const t = useTranslations("chartTrace");
  const xyText = useTranslations("researchChart");
  const entries = tracing.entries.filter((entry) => partOf(entry).includes(part.kind));
  if (!entries.length) return null;
  const chosen = entries.find((entry) => entry === tracing.chosen);
  const unit = chosen && unitOf(chosen);
  const range = (lower: number | null, upper: number | null) => lower === null || upper === null ? [] : [[t("interval"), t("range", { lower: formatNumber(lower), upper: formatNumber(upper) })]];
  const numbers = (entry: Traced): string[][] => {
    switch (entry.kind) {
      case "summary": return [[summaries[entry.statistic as SummaryKey]?.label[language] ?? entry.statistic, formatNumber(entry.estimate)], ...range(entry.lower, entry.upper)];
      case "curve": return entry.parameters.map(({ name, estimate, lower, upper }) => [name, [formatNumber(estimate), formatInterval(lower, upper, entry.level, language)].filter(Boolean).join(" ")]);
      case "comparison": return [
        ...(entry.estimate === null ? [] : [[entry.statistic ? estimateName(entry.statistic, language) : xyText("difference"),
          [formatNumber(entry.estimate), formatInterval(entry.lower, entry.upper, entry.level ?? 0, language)].filter(Boolean).join(" ")]]),
        ...(entry.pText ? [["p", entry.pText.replace(/^p (= )?/, "")]] : []),
      ];
    }
  };
  const cells = (entry: Traced) => entry.cells.map(([, column, first, last]) => first === last ? cellName(first, column) : `${cellName(first, column)}:${cellName(last, column)}`);
  return <Box data-testid="trace-numbers" sx={{ visibility: (chosen?.kind === "comparison" ? compared : current) ? "visible" : "hidden" }}>
    <TextField select fullWidth size="small" label={t("result")} value={chosen ? tracedKey(chosen) : ""}
      onChange={(event) => tracing.choose(entries.find((entry) => tracedKey(entry) === event.target.value) ?? null)}>
      {entries.map((entry) => <MenuItem key={tracedKey(entry)} value={tracedKey(entry)}>{labelText(nameOf(entry, language))}</MenuItem>)}
    </TextField>
    {chosen && <Box component="dl" sx={{ m: 0, mt: 1.5, display: "grid", gridTemplateColumns: "auto minmax(0,1fr)", columnGap: 2, rowGap: 0.5, typography: "body2", fontVariantNumeric: "tabular-nums", "& dt": { color: "text.secondary" }, "& dd": { m: 0, textAlign: "right", overflowWrap: "anywhere" } }}>
      {[...numbers(chosen), [unit ? t("nOf", { unit: t(`unit.${unit as "sample"}`) }) : "n", chosen.n.map((n) => n ?? "?").join(" / ")], ...(tracing.knows ? [[t("cells"), cells(chosen).slice(0, 12).join(", ") + (chosen.cells.length > 12 ? " …" : "")]] : [])]
        .map(([name, value]) => <Box key={name} sx={{ display: "contents" }}><dt>{name}</dt><dd>{value}</dd></Box>)}
    </Box>}
  </Box>;
}
