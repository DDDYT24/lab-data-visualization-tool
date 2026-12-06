"use client";

import { Box, Stack, Typography } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";

import type { PreflightReport } from "@/lib/api/research-figure-api";

type Finding = PreflightReport["findings"][number];
type Measurement = Finding["measured"][string];

function formatMeasurement(
  value: Measurement, number: Intl.NumberFormat, label: (key: string) => string, unknown: string,
): string {
  if (value === null) return unknown;
  if (typeof value === "number") return number.format(value);
  if (Array.isArray(value)) return `[${value.map((item) => formatMeasurement(item, number, label, unknown)).join(", ")}]`;
  if (typeof value === "object") {
    return Object.entries(value).map(([key, item]) =>
      `${label(key)} ${formatMeasurement(item, number, label, unknown)}`,
    ).join(" · ");
  }
  return String(value);
}

export function FigurePreflightPanel({ report }: { report: PreflightReport }) {
  const locale = useLocale();
  const t = useTranslations("figurePreflight");
  const zh = locale.startsWith("zh");
  const number = new Intl.NumberFormat(locale, { maximumSignificantDigits: 6 });
  const label = (key: string) => t.has(`measurements.${key}`) ? t(`measurements.${key}`) : key;
  const unavailable = report.unavailablePanels.length
    ? t("unavailable", { panels: report.unavailablePanels.join(", ") })
    : null;
  if (!report.findings.length) {
    return <Typography component="p" variant="body2" role="status">{unavailable ?? t("clean")}</Typography>;
  }

  const groups = new Map<string | null, Finding[]>();
  for (const item of report.findings) {
    const group = groups.get(item.panel);
    if (group) group.push(item);
    else groups.set(item.panel, [item]);
  }

  return <Stack component="section" aria-label={t("title")} spacing={1} sx={{ minWidth: 0, overflowWrap: "anywhere" }}>
    <Typography variant="body2" role="status" sx={{ fontWeight: 600 }}>
      {t("warnings", { count: report.warningCount })} · {t("notes", { count: report.noteCount })}
    </Typography>
    {Array.from(groups, ([panel, findings]) => <Box key={panel ?? ""}>
      <Typography component="h4" variant="subtitle2">{panel === null ? t("figure") : t("panel", { panel })}</Typography>
      <Stack component="ul" spacing={0.5} sx={{ my: 0, pl: 2.5 }}>
        {findings.map((item, index) => <Box component="li" key={`${item.code}-${index}`}>
          <Typography variant="body2">
            <Box component="strong" sx={{ mr: 0.75 }}>{t(item.severity)}</Box>
            {zh ? item.zh : item.en}
          </Typography>
          {!!Object.keys(item.measured).length && <Typography variant="body2" color="text.secondary" sx={{ fontVariantNumeric: "tabular-nums" }}>
            {formatMeasurement(item.measured, number, label, t("unknown"))}
          </Typography>}
        </Box>)}
      </Stack>
    </Box>)}
    {unavailable && <Typography variant="body2">{unavailable}</Typography>}
  </Stack>;
}
