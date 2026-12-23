"use client";

import { Alert, Button, TextField } from "@mui/material";
import { useTranslations } from "next-intl";
import { useState } from "react";
import { useRefusalText } from "@/lib/use-refusal-text";

export const defaultTiffDpi = "600";
export const validTiffDpi = (value: string) =>
  /^[0-9]{3,4}$/.test(value) && Number(value) >= 300 && Number(value) <= 1200;

export function TiffDpiField({ value, onChange, disabled }: {
  value: string; onChange: (value: string) => void; disabled?: boolean;
}) {
  const t = useTranslations();
  const invalid = !validTiffDpi(value);
  return <TextField size="small" type="number" label={t("export.tiffDpi")} value={value}
    disabled={disabled} error={invalid} helperText={invalid ? t("refusals.tiff-dpi") : undefined}
    slotProps={{ htmlInput: { min: 300, max: 1200, step: 1 } }}
    onChange={event => onChange(event.target.value)} />;
}

export function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function TiffDownload({ load, filename, disabled }: {
  load: (dpi: number) => Promise<Blob>; filename: string; disabled?: boolean;
}) {
  const [dpi, setDpi] = useState(defaultTiffDpi);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<unknown>();
  const refusal = useRefusalText();
  const t = useTranslations("export");
  const download = async () => {
    setPending(true);
    setError(undefined);
    try { saveBlob(await load(Number(dpi)), filename); }
    catch (cause) { setError(cause); }
    finally { setPending(false); }
  };
  return <>
    <TiffDpiField value={dpi} onChange={value => { setDpi(value); setError(undefined); }} disabled={pending || disabled} />
    <Button disabled={disabled || !validTiffDpi(dpi)} loading={pending} onClick={download}>
      {t("download", { format: "TIFF" })}
    </Button>
    {!!error && <Alert severity="error">{refusal(error)}</Alert>}
  </>;
}
