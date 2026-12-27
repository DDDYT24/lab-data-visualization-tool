"use client";

import { Alert } from "@mui/material";
import { useTranslations } from "next-intl";

/** Says what is missing from a list because only a later version can open it. */
export function LaterWork({ of, count }: { of: "charts" | "figures" | "templates" | "tables"; count: number }) {
  const t = useTranslations("laterWork");
  return count > 0 ? <Alert severity="info" data-testid={`later-${of}`}>{t(of, { count })}</Alert> : null;
}
