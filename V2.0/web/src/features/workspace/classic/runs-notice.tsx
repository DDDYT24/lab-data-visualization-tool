import { Alert } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";

import type { ChartAnalysis } from "@/domain/api-contract";

/** How the server told the runs of a line chart apart, or that it could not. */
export function RunsNotice({ series, xLabel }: { series: ChartAnalysis["series"]; xLabel: string }) {
  const t = useTranslations("chart.runs");
  const locale = useLocale();
  const runs = series.flatMap((item) => item.runs ?? []);
  if (runs.some((item) => item.source === "unknown")) {
    return <Alert severity="warning">{t("unknown", { x: xLabel })}</Alert>;
  }
  const split = runs.filter((item) => item.count > 1);
  if (!split.length) return null;
  const fields = [...new Set(split.flatMap((item) => item.fields))];
  const names = new Intl.ListFormat(locale, { type: "conjunction" }).format(fields);
  return (
    <Alert severity="info">
      {fields.length ? t("columns", { fields: names }) : t("order", { x: xLabel })}
    </Alert>
  );
}
