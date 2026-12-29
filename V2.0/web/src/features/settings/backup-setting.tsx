"use client";

import { Button, Dialog, DialogActions, DialogContent, Divider } from "@mui/material";
import { useTranslations } from "next-intl";
import dynamic from "next/dynamic";
import { useState, useSyncExternalStore } from "react";

import { SettingsRow } from "./settings-row";

const DesktopDataTools = dynamic(() => import("@/features/workspace/table/desktop-data-tools").then((module) => module.DesktopDataTools), { ssr: false });
const never = () => () => {};

/** A backup on demand, and the way back from one: the data tools of a project, where they are looked for. */
export function BackupSetting() {
  const t = useTranslations("settings");
  const desktop = useSyncExternalStore(never, () => !!window.labvizDesktopTransport, () => false);
  const [open, setOpen] = useState(false);
  if (!desktop) return null;
  return <>
    <Divider />
    <SettingsRow title={t("backupTitle")} control={<Button variant="outlined" onClick={() => setOpen(true)}>{t("backupOpen")}</Button>} />
    <Dialog fullWidth maxWidth="sm" open={open} onClose={() => setOpen(false)} aria-label={t("backupTitle")}>
      <DialogContent><DesktopDataTools /></DialogContent>
      <DialogActions><Button onClick={() => setOpen(false)}>{t("backupClose")}</Button></DialogActions>
    </Dialog>
  </>;
}
