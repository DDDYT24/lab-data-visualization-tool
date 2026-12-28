"use client";

import { Button, Stack, Tooltip } from "@mui/material";
import { useTranslations } from "next-intl";

import type { DecimalSign } from "@/domain/research-preparation";

/** How a refused table can be read after all: its numbers without their signs, or its first column as the names of the rows. */
export type TableReading = DecimalSign | "grouped";

/** The buttons that read a refused table as what it seems to mean. Null for any other refusal. */
export function tableOffer(refusal: unknown, onRead: (reading: TableReading) => void, disabled = false) {
  const { code, params } = (refusal ?? {}) as { code?: string; params?: Record<string, string | number> };
  if (code === "table-names-first") return <TableOffer onRead={onRead} disabled={disabled} />;
  if (code !== "table-signs" || !params || !(params.point || params.comma)) return null;
  return <TableOffer signs={{ cell: String(params.example), ".": String(params.point), ",": String(params.comma) }} onRead={onRead} disabled={disabled} />;
}

function TableOffer({ signs, onRead, disabled }: { signs?: Record<"cell" | DecimalSign, string>; onRead: (reading: TableReading) => void; disabled: boolean }) {
  const t = useTranslations("researchTable");
  const offers: [TableReading, string][] = signs
    ? ([".", ","] as const).filter((sign) => signs[sign]).map((sign) => [sign, t("signsRead", { cell: signs.cell, number: signs[sign] })])
    : [["grouped", t("namesInRows")]];
  return <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 0.5 }}>
    {offers.map(([reading, label]) =>
      <Tooltip key={reading} describeChild title={t(signs ? "signsHint" : "namesHint")}>
        <Button color="inherit" variant="outlined" size="small" disabled={disabled} onClick={() => onRead(reading)} sx={{ whiteSpace: "nowrap", textTransform: "none" }}>
          {label}</Button>
      </Tooltip>)}
  </Stack>;
}
