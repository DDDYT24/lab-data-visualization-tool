"use client";

import { Button, Stack, Tooltip } from "@mui/material";
import { useTranslations } from "next-intl";

import type { DecimalSign, LongColumns } from "@/domain/research-preparation";

/**
 * How refused data can be read after all: numbers without their signs, the first column as the names
 * of the rows, words for "no value" as empty cells, a long table as one column per group, or without the observations that have no value.
 */
export type TableReading = DecimalSign | "grouped" | "cleared" | "leftOut" | LongColumns;

type Refused = { code: string; params: Record<string, string | number> };
/** For a code, its readings, each with the text of its button and what the text needs, and the hint they share. */
const offers: Record<string, { hint: string; readings: (params: Refused["params"]) => [TableReading, string, Refused["params"]?][] }> = {
  "table-signs": { hint: "signsHint", readings: ({ example, point, comma }) => ([[".", point], [",", comma]] as const)
    .filter(([, number]) => number).map(([sign, number]) => [sign, "signsRead", { cell: example, number }]) },
  "table-names-first": { hint: "namesHint", readings: () => [["grouped", "namesInRows"]] },
  "table-long": { hint: "longHint", readings: ({ column, value1, value2, value3, value4 }) => [value1, value2, value3, value4]
    .filter(Boolean).map((value) => [{ group: `${column}`, value: `${value}` }, "longRead", { group: `${column}`, value: `${value}` }]) },
  "table-no-value": { hint: "wordsHint", readings: ({ count }) => [["cleared", "wordsClear", { count }]] },
  "missing-values": { hint: "missingHint", readings: ({ count }) => [["leftOut", "missingLeaveOut", { count }]] },
};

/** The buttons that read refused data as what they seem to mean. Null for any other refusal. */
export function tableOffer(refusal: unknown, onRead: (reading: TableReading) => void, disabled = false) {
  const { code = "", params } = (refusal ?? {}) as Partial<Refused>;
  return params && offers[code]?.readings(params).length ? <TableOffer code={code} params={params} onRead={onRead} disabled={disabled} /> : null;
}

function TableOffer({ code, params, onRead, disabled }: Refused & { onRead: (reading: TableReading) => void; disabled: boolean }) {
  const t = useTranslations("researchTable");
  const { hint, readings } = offers[code]!;
  return <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 0.5 }}>
    {readings(params).map(([reading, label, values], index) =>
      <Tooltip key={index} describeChild title={t(hint)}>
        <Button color="inherit" variant="outlined" size="small" disabled={disabled} onClick={() => onRead(reading)} sx={{ whiteSpace: "nowrap", textTransform: "none" }}>
          {t(label, values)}</Button>
      </Tooltip>)}
  </Stack>;
}
