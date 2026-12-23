"use client";

import { Alert, Box, Button, CircularProgress, Link, Stack, Typography } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";

import { InfoTip } from "@/components/common/info-tip";
import { APP_VERSION } from "@/lib/app-version";
import { REPOSITORY, UpdateError, useUpdates } from "@/lib/updates";

/** Which version runs, and whether there is a newer one. It never downloads: a link opens the page of the release. */
export function VersionLine() {
  const t = useTranslations("about");
  const locale = useLocale();
  const { available, status, check } = useUpdates();
  const checking = check.isPending || !!status?.checking;
  const result = checking ? null : status?.result;
  const problem = check.error instanceof UpdateError
    ? check.error.words?.[locale === "zh" ? "zh" : "en"] ?? t("updateFailed")
    : result?.outcome === "failed" ? result.problem.message[locale === "zh" ? "zh" : "en"] : null;
  const version = <Typography sx={{ fontVariantNumeric: "tabular-nums" }}>{t("version", { version: APP_VERSION })}</Typography>;

  if (!available) return <Stack direction="row" sx={{ alignItems: "center", flexWrap: "wrap", columnGap: 2 }}>
    {version}
    <Link href={`${REPOSITORY}/releases`} target="_blank" rel="noopener noreferrer">{t("allVersions")}</Link>
  </Stack>;

  return <Stack spacing={1.5}>
    <Stack direction="row" sx={{ alignItems: "center", flexWrap: "wrap", columnGap: 2, rowGap: 1 }}>
      {version}
      <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
        <Button variant="outlined" size="small" disabled={checking} onClick={() => check.mutate()}
          startIcon={checking ? <CircularProgress color="inherit" size={14} /> : undefined}>{t(checking ? "checking" : "checkForUpdates")}</Button>
        <InfoTip label={t("updateAbout")}>{t("updateDetail")}</InfoTip>
      </Stack>
    </Stack>
    <Box aria-live="polite">
      {checking ? null : problem ? <Alert severity="warning">{problem}</Alert>
        : result?.outcome === "current" ? <Alert severity="success">{t("upToDate")}</Alert>
        : result?.outcome === "newer" ? <Alert severity="info" action={
          <Button color="inherit" size="small" sx={{ whiteSpace: "nowrap" }} href={result.url} target="_blank" rel="noopener noreferrer">{t("openRelease")}</Button>
        }>{t("newer", { version: result.version, date: new Intl.DateTimeFormat(locale, { dateStyle: "long", timeZone: "UTC" }).format(new Date(result.published)) })}</Alert>
        : null}
    </Box>
  </Stack>;
}
