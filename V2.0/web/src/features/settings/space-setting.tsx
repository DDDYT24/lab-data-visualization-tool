"use client";

import { Alert, Box, Button, Collapse, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Divider, Stack, Typography } from "@mui/material";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useLocale, useTranslations } from "next-intl";
import { useState, useSyncExternalStore } from "react";

import { deleteCopy, type DesktopSpace, readSpace, type SavedCopy } from "@/lib/desktop-space";
import { formatBytes } from "@/lib/format-bytes";

import { SettingsRow } from "./settings-row";

const KEY = ["desktop-space"];
const never = () => () => {};

/** What LabViz takes on the disk, and the copies of the work that can go. Only in the desktop program. */
export function SpaceSetting() {
  const t = useTranslations("settings");
  const locale = useLocale();
  const client = useQueryClient();
  const desktop = useSyncExternalStore(never, () => !!window.labvizDesktopTransport, () => false);
  const { data: space } = useQuery({ queryKey: KEY, queryFn: readSpace, enabled: desktop, retry: false });
  // Kept while the dialog closes, so that its words do not change on the way out.
  const [chosen, setChosen] = useState<SavedCopy | null>(null);
  const [open, setOpen] = useState(false);
  // What is left after a deletion; it takes effect when the deleted row has closed.
  const [next, setNext] = useState<DesktopSpace | null>(null);
  const settle = () => { client.setQueryData(KEY, next); setNext(null); };
  const remove = useMutation({
    mutationFn: deleteCopy,
    onSuccess: (next) => { setNext(next); setOpen(false); },
  });
  if (!space) return null;
  const date = (copy: SavedCopy) => new Intl.DateTimeFormat(locale, { dateStyle: "medium", timeStyle: "short" }).format(copy.createdUtcSeconds * 1000);
  const ask = (copy: SavedCopy) => { remove.reset(); setChosen(copy); setOpen(true); };
  return <Box data-testid="space-setting">
    <Divider />
    <SettingsRow title={t("spaceTitle")} info={t("spaceDetail")} control={
      <Typography sx={{ fontWeight: 700, fontVariantNumeric: "tabular-nums", textAlign: { sm: "right" } }}>{formatBytes((next ?? space).totalBytes)}</Typography>
    } />
    <Box component="ul" sx={{ listStyle: "none", m: 0, p: 0, pb: space.copies.length ? 1.5 : 0 }}>
      {space.copies.map(copy => <Collapse component="li" in={!next || next.copies.some(({ id }) => id === copy.id)} key={copy.id} onExited={settle}>
        <Stack direction="row" spacing={2} sx={{ alignItems: "center", borderRadius: 1, ml: -1.5, pl: 1.5, py: 0.25, "&:hover, &:focus-within": { bgcolor: "action.hover" } }}>
          <Stack direction={{ xs: "column", sm: "row" }} sx={{ flex: 1, minWidth: 0, justifyContent: "space-between" }}>
            <Typography variant="body2">{t(`copyReasons.${copy.reason}`)}</Typography>
            <Typography color="text.secondary" sx={{ fontVariantNumeric: "tabular-nums" }} variant="body2">{date(copy)}</Typography>
          </Stack>
          <Typography sx={{ fontVariantNumeric: "tabular-nums", flex: "none", minWidth: 76, textAlign: "right" }} variant="body2">{formatBytes(copy.bytes)}</Typography>
          <Button aria-label={t("copyDeleteNamed", { name: t(`copyReasons.${copy.reason}`), date: date(copy) })} color="inherit" onClick={() => ask(copy)} size="small" sx={{ flex: "none", minWidth: 0, mr: -0.75 }}>{t("copyDelete")}</Button>
        </Stack>
      </Collapse>)}
    </Box>
    <Dialog maxWidth="xs" onClose={() => !remove.isPending && setOpen(false)} open={open}>
      {chosen && <>
        <DialogTitle>{t("copyDeleteTitle", { date: date(chosen) })}</DialogTitle>
        <DialogContent>
          <DialogContentText>{t("copyDeleteBody", { size: formatBytes(chosen.bytes) })}</DialogContentText>
          {(chosen.reason === "upgrade" || chosen.reason === "set-aside") && <DialogContentText sx={{ mt: 1.5, color: "text.primary" }}>{t(chosen.reason === "upgrade" ? "copyDeleteUpgrade" : "copyDeleteSetAside")}</DialogContentText>}
          {remove.isError && <Alert severity="error" sx={{ mt: 2 }}>{t("copyDeleteFailed")}</Alert>}
        </DialogContent>
        <DialogActions>
          <Button disabled={remove.isPending} onClick={() => setOpen(false)}>{t("copyDeleteCancel")}</Button>
          <Button color="error" loading={remove.isPending} onClick={() => remove.mutate(chosen.id)} variant="contained">{t("copyDelete")}</Button>
        </DialogActions>
      </>}
    </Dialog>
  </Box>;
}
