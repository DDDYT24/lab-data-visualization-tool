"use client";

import BugReportOutlinedIcon from "@mui/icons-material/BugReportOutlined";
import ContentCopyRoundedIcon from "@mui/icons-material/ContentCopyRounded";
import OpenInNewRoundedIcon from "@mui/icons-material/OpenInNewRounded";
import SaveAltRoundedIcon from "@mui/icons-material/SaveAltRounded";
import { Alert, Box, Button, Paper, Stack, Typography } from "@mui/material";
import { useQuery } from "@tanstack/react-query";
import { useLocale, useMessages, useTranslations } from "next-intl";
import { useState } from "react";
import { z } from "zod";

import { InfoTip } from "@/components/common/info-tip";
import { focusRing } from "@/components/common/styles";
import { labvizApi } from "@/lib/api/labviz-api";
import { APP_VERSION } from "@/lib/app-version";
import { copyText } from "@/lib/copy-text";
import { pageProblems, problemSchema, type Problem } from "@/lib/problem-log";
import { REPOSITORY, useUpdates } from "@/lib/updates";
import { loadUserPreferences } from "@/lib/user-preferences";

import { problemReport } from "./problem-report-text";

/** The program chooses the form; nothing of the report is in the address. */
const FORM = `${REPOSITORY}/issues/new?template=1-problem.yml`;

/** What the desktop runtime refused. An older one has no such list, and none is needed to report. */
async function runtimeProblems(): Promise<Problem[]> {
  const desktop = window.labvizDesktopTransport;
  if (!desktop) return [];
  try {
    const response = await fetch(new URL("/problems", desktop.url), { headers: { "X-LabViz-Desktop": desktop.token }, signal: AbortSignal.timeout(5000) });
    return z.object({ problems: z.array(problemSchema) }).parse(await response.json()).problems;
  } catch { return []; }
}

async function collect() {
  const [service, runtime] = await Promise.all([labvizApi.getDiagnostics().catch(() => null), runtimeProblems()]);
  return {
    now: new Date(), desktop: !!window.labvizDesktopTransport, service, problems: [...runtime, ...pageProblems()],
    scale: window.devicePixelRatio, preferences: loadUserPreferences(),
  };
}

export function ProblemReport() {
  const t = useTranslations("help");
  const words = useTranslations("help.report");
  const locale = useLocale();
  const messages = useMessages() as Record<"refusals" | "serviceErrors", Record<string, string>>;
  const updates = useUpdates();
  const [copied, setCopied] = useState<boolean | null>(null);
  // Made anew on every visit: the error to report has often just happened.
  const { data } = useQuery({ queryKey: ["problem-report"], queryFn: collect, staleTime: 0, gcTime: 0 });
  const text = data && (!updates.available || updates.status) && problemReport(
    { ...data, version: APP_VERSION, locale, automaticUpdates: updates.status?.automatic ?? null },
    new Set([...Object.keys(messages.refusals), ...Object.keys(messages.serviceErrors)]),
    (key) => words(key as Parameters<typeof words>[0]),
  );

  function save(report: string) {
    const url = URL.createObjectURL(new Blob([report], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "LabViz-problem-report.txt";
    link.click();
    // The save dialog of the desktop program reads it only once a place is chosen.
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
  }

  return <Paper component="section" id="report" aria-labelledby="report-title" sx={{ border: 1, borderColor: "divider", p: { xs: 2, md: 3 }, scrollMarginTop: 16 }}>
    <Stack spacing={2}>
      <Stack direction="row" spacing={1} sx={{ alignItems: "center" }}>
        <BugReportOutlinedIcon color="secondary" />
        <Typography component="h2" id="report-title" sx={{ fontWeight: 750 }}>{t("reportTitle")}</Typography>
        <InfoTip label={t("reportAbout")}>{t("reportDetail")}</InfoTip>
      </Stack>
      {text ? <Box component="pre" role="region" aria-label={t("reportText")} tabIndex={0} sx={{
        bgcolor: "action.hover", borderRadius: "8px", fontFamily: 'ui-monospace, Consolas, "Microsoft YaHei UI", monospace', fontSize: 12.5, lineHeight: 1.6,
        m: 0, p: 2, whiteSpace: "pre-wrap", overflowWrap: "anywhere", "&:focus-visible": focusRing,
      }}>{text}</Box> : <Typography color="text.secondary" role="status">{t("reportPreparing")}</Typography>}
      <Stack direction="row" sx={{ flexWrap: "wrap", gap: 1 }}>
        <Button disabled={!text} variant="outlined" startIcon={<ContentCopyRoundedIcon />} onClick={async () => setCopied(await copyText(text as string))}>{t("reportCopy")}</Button>
        <Button disabled={!text} variant="outlined" startIcon={<SaveAltRoundedIcon />} onClick={() => save(text as string)}>{t("reportSave")}</Button>
        <Button variant="contained" startIcon={<OpenInNewRoundedIcon />} href={FORM} target="_blank" rel="noopener noreferrer">{t("reportOpen")}</Button>
      </Stack>
      <Box aria-live="polite">{copied !== null && <Alert severity={copied ? "success" : "warning"}>{t(copied ? "reportCopied" : "reportCopyFailed")}</Alert>}</Box>
    </Stack>
  </Paper>;
}
