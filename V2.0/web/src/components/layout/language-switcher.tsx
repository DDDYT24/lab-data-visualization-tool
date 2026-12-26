"use client";

import { FormControl, MenuItem, Select } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";
import { useRouter } from "next/navigation";
import { useTransition } from "react";

export const languages = [{ locale: "en", name: "English" }, { locale: "zh", name: "中文" }] as const;

export function useChangeLanguage() {
  const locale = useLocale();
  const router = useRouter();
  const [changing, startTransition] = useTransition();
  const change = (next: string) => startTransition(async () => {
    await fetch("/api/locale", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ locale: next }) });
    router.refresh();
  });
  return { locale, changing, change };
}

export function LanguageSwitcher() {
  const t = useTranslations("app");
  const { locale, changing, change } = useChangeLanguage();
  return <FormControl size="small">
    <Select aria-label={t("language")} disabled={changing} onChange={(event) => change(event.target.value)} value={locale}
      sx={{ borderRadius: "8px", fontSize: 14, "& .MuiSelect-select": { py: 0.75 } }}>
      {languages.map((item) => <MenuItem key={item.locale} value={item.locale}>{item.name}</MenuItem>)}
    </Select>
  </FormControl>;
}
