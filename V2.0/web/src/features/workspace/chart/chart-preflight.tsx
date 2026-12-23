"use client";

import { Typography } from "@mui/material";
import { useQuery } from "@tanstack/react-query";
import { useLocale } from "next-intl";

import type { PreflightReport } from "@/domain/preflight-report";
import { FigurePreflightPanel } from "@/features/workspace/shared/figure-preflight-panel";

/** The export checks of one chart. `queryKey` names the chart, so its report is read once. */
export function ChartPreflight({ load, queryKey }: {
  load: (signal: AbortSignal) => Promise<PreflightReport>; queryKey: readonly string[];
}) {
  const zh = useLocale().startsWith("zh");
  const preflight = useQuery({
    queryKey: ["chart-preflight", ...queryKey], queryFn: ({ signal }) => load(signal), staleTime: Infinity, retry: false,
  });
  if (preflight.isSuccess) return <FigurePreflightPanel report={preflight.data} />;
  if (preflight.isError) return <Typography variant="body2" role="status">
    {zh ? "暂时无法获取预检结果。" : "Preflight results are unavailable."}
  </Typography>;
  return null;
}
