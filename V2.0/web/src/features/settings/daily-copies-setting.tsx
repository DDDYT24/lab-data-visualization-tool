"use client";

import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Divider, FormControlLabel, Radio, RadioGroup, Stack, Typography } from "@mui/material";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useLocale, useTranslations } from "next-intl";
import { useState, useSyncExternalStore } from "react";

import { chooseDailyFolder, goBackTo, readDaily, readOperation } from "@/lib/desktop-space";

import { SettingsRow } from "./settings-row";

const KEY = ["desktop-daily"];
const never = () => () => {};

/** The copies made once a day: the last one, their folder, and the way back. Only in the desktop program. */
export function DailyCopiesSetting() {
  const t = useTranslations("settings");
  const locale = useLocale();
  const client = useQueryClient();
  const desktop = useSyncExternalStore(never, () => !!window.labvizDesktopTransport, () => false);
  const { data: daily } = useQuery({ queryKey: KEY, queryFn: readDaily, enabled: desktop, retry: false, refetchInterval: 15_000 });
  const [open, setOpen] = useState(false);
  const [chosen, setChosen] = useState("");
  const choose = useMutation({
    mutationFn: chooseDailyFolder,
    onSuccess: (next) => { client.setQueryData(KEY, next); void client.invalidateQueries({ queryKey: ["desktop-space"] }); },
  });
  const back = useMutation({ mutationFn: goBackTo });
  // The program closes this page when it is ready to go back; it stays only if that is refused.
  const { data: operation } = useQuery({
    queryKey: ["desktop-operation", back.data?.requestId], queryFn: readOperation, enabled: !!back.data, retry: false,
    refetchInterval: ({ state }) => state.data && state.data.state !== "waiting" ? false : 1500,
  });
  if (!daily) return null;
  const date = (seconds: number) => new Intl.DateTimeFormat(locale, { dateStyle: "medium", timeStyle: "short" }).format(seconds * 1000);
  const failed = back.isError || operation?.state === "failed";
  const waiting = back.isPending || (back.isSuccess && !failed);
  const ask = () => { back.reset(); setChosen(daily.copies[0].id); setOpen(true); };
  return <Box data-testid="daily-copies-setting">
    <Divider />
    <SettingsRow title={t("dailyTitle")} info={t("dailyDetail")} control={
      <Stack direction="row" spacing={2} sx={{ alignItems: "center", justifyContent: { sm: "flex-end" } }}>
        <Typography sx={{ fontVariantNumeric: "tabular-nums" }} variant="body2">{daily.copies.length ? t("dailyLast", { date: date(daily.copies[0].checkedUtcSeconds) }) : t("dailyNone")}</Typography>
        {!!daily.copies.length && <Button onClick={ask} variant="outlined">{t("dailyBack")}</Button>}
      </Stack>
    } />
    {daily.problem && <Alert severity={daily.problem === "database-damaged" ? "error" : "warning"} sx={{ mb: 1.5 }}>{t(daily.problem === "database-damaged" && !daily.copies.length ? "dailyDamagedAlone" : `dailyProblems.${daily.problem}`)}</Alert>}
    {choose.isError && <Alert severity="error" sx={{ mb: 1.5 }}>{t("dailyFolderFailed")}</Alert>}
    {(daily.canChoose || daily.folder) && <Stack direction="row" spacing={1} sx={{ alignItems: "center", pb: 1.5 }}>
      <Typography sx={{ flex: "none" }} variant="body2">{t("dailyFolder")}</Typography>
      <Typography color="text.secondary" noWrap sx={{ flex: 1, minWidth: 0, px: 1 }} title={daily.folder ?? undefined} variant="body2">{daily.folder ?? t("dailyFolderOwn")}</Typography>
      {daily.folder && <Button color="inherit" disabled={choose.isPending} onClick={() => choose.mutate(true)} size="small" sx={{ flex: "none" }}>{t("dailyFolderReset")}</Button>}
      {daily.canChoose && <Button color="inherit" loading={choose.isPending} onClick={() => choose.mutate(false)} size="small" sx={{ flex: "none", mr: "-5px !important" }}>{t("dailyFolderChange")}</Button>}
    </Stack>}
    <Dialog fullWidth maxWidth="xs" onClose={() => !waiting && setOpen(false)} open={open}>
      <DialogTitle>{t("dailyBackTitle")}</DialogTitle>
      <DialogContent>
        <DialogContentText>{t("dailyBackBody")}</DialogContentText>
        <RadioGroup aria-label={t("dailyBackTitle")} onChange={(_, value) => setChosen(value)} sx={{ mt: 1.5 }} value={chosen}>
          {daily.copies.map(copy => <FormControlLabel control={<Radio size="small" />} disabled={waiting} key={copy.id} label={date(copy.createdUtcSeconds) + (copy.complete ? "" : ` · ${t("dailyIncomplete")}`)} slotProps={{ typography: { sx: { fontVariantNumeric: "tabular-nums" }, variant: "body2" } }} value={copy.id} />)}
        </RadioGroup>
        {waiting && <Alert severity="info" sx={{ mt: 2 }}>{t("dailyBackWaiting")}</Alert>}
        {failed && <Alert severity={operation?.code === "copy-incomplete" ? "warning" : "error"} sx={{ mt: 2 }}>{t(operation?.code === "storage-full" ? "dailyBackFull" : operation?.code === "copy-incomplete" ? "dailyBackIncomplete" : "dailyBackFailed")}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button disabled={waiting} onClick={() => setOpen(false)}>{t("dailyBackCancel")}</Button>
        <Button loading={waiting} onClick={() => back.mutate(chosen)} variant="contained">{t("dailyBackConfirm")}</Button>
      </DialogActions>
    </Dialog>
  </Box>;
}
