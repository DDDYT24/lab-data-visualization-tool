"use client";

import { Button, Stack, Tooltip } from "@mui/material";
import { useTranslations } from "next-intl";

import type { DecimalSign } from "@/domain/research-preparation";

/** For cells like "12%" or "1,234": one press writes the whole table as the plain numbers they mean. Null for any other refusal. */
export function signsOffer(refusal: unknown, onRead: (sign: DecimalSign) => void, disabled = false) {
  const { code, params } = (refusal ?? {}) as { code?: string; params?: Record<string, string | number> };
  if (code !== "table-signs" || !params || !(params.point || params.comma)) return null;
  return <SignsOffer example={String(params.example)} point={String(params.point)} comma={String(params.comma)} onRead={onRead} disabled={disabled} />;
}

function SignsOffer({ example, point, comma, onRead, disabled }: { example: string; point: string; comma: string; onRead: (sign: DecimalSign) => void; disabled: boolean }) {
  const t = useTranslations("researchTable");
  return <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 0.5 }}>
    {([[".", point], [",", comma]] as const).filter(([, number]) => number).map(([sign, number]) =>
      <Tooltip key={sign} describeChild title={t("signsHint")}>
        <Button color="inherit" variant="outlined" size="small" disabled={disabled} onClick={() => onRead(sign)} sx={{ whiteSpace: "nowrap", textTransform: "none" }}>
          {t("signsRead", { cell: example, number })}</Button>
      </Tooltip>)}
  </Stack>;
}
