"use client";

import { Alert } from "@mui/material";
import { useTranslations } from "next-intl";
import { useState } from "react";

import type { ProcessingJob } from "@/domain/api-contract";

const CLOSED = "labviz:closed-file-differences:v1";
/** So many closed notices are remembered. */
const MOST = 200;

function closedNotices(): string[] {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(CLOSED) ?? "[]");
    return Array.isArray(value) ? value.filter((item) => typeof item === "string") : [];
  } catch {
    return [];
  }
}

/** What of a project is not as in the file it was opened from, until somebody closes it. */
export function FileDifferences({ job }: { job: ProcessingJob }) {
  const t = useTranslations("workspace");
  const [closed, setClosed] = useState(() => closedNotices().includes(job.id));
  const told = job.errorParams ?? {};
  if (closed || job.stage !== "ready" || job.errorCode !== "project-file-differs") return null;
  function close() {
    setClosed(true);
    try {
      window.localStorage.setItem(CLOSED, JSON.stringify([...closedNotices(), job.id].slice(-MOST)));
    } catch {
      // A full or blocked storage: it is told again the next time.
    }
  }
  return <Alert severity="warning" sx={{ my: 1 }} onClose={close}>
    {!!told.changed && <div>{t("fileChanged", told)}</div>}
    {!!told.missing && <div>{t("fileMissing", told)}</div>}
  </Alert>;
}
