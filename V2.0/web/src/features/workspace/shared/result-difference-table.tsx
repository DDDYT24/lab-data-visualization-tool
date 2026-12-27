"use client";

import { Alert, Box, Button, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, Typography } from "@mui/material";
import { useState } from "react";
import { useLocale, useTranslations } from "next-intl";

import { summaries, type SummaryKey } from "@/domain/capabilities";
import { estimateName, formatLevel, formatNumber, formatPValue, methodLabel } from "@/domain/methods-sentence";
import type { ResultDifference } from "@/lib/api/research-reuse-api";

type Row = ResultDifference["rows"][number];
const firstRows = 200;
type Side = NonNullable<Row["before"]>;

/** The first things to know: n, estimates and P, those that changed before the others. */
function headline(rows: Row[]): Row[] {
  const estimates = rows.some(({ kind }) => kind === "estimate") ? "estimate" : "summary";
  return ["n", estimates, "p"].flatMap((kind) => rows.filter((row) => row.kind === kind)
    .sort((a, b) => Number(isSame(a)) - Number(isSame(b))).slice(0, 2));
}
const isSame = ({ before, after }: Row) => !!before && !!after && before.value === after.value;

/** What new data changed in a chart's result. The API gives every number, the change included. */
export function ResultDifferenceTable({ name: heading, difference, compared, brief = false }: {
  name: string; difference: ResultDifference; /** The template holds the old results. */ compared: boolean;
  /** Only the first things to know, for a narrow place. */
  brief?: boolean;
}) {
  const t = useTranslations("researchTemplates");
  const language = useLocale().startsWith("zh") ? "zh" : "en";
  const [all, setAll] = useState(false);
  const { before, after } = difference;
  const rows = brief ? headline(difference.rows) : difference.rows;
  const changes = compared && !brief;
  const pad = brief ? 0.75 : { xs: 0.75, sm: 2 };
  const method = (side: ResultDifference["before"]) => side.method ? methodLabel(side.method, language) : t("noTest");
  const unit = (side: ResultDifference["before"]) => t(side.unit === "experimental_unit" || side.unit === "sample" ? side.unit : "observation");

  function quantity(row: Row) {
    const name = row.name === "comparison" ? null
      : row.name === "n" ? "n"
      : row.kind === "summary" ? summaries[row.name as SummaryKey]?.label[language] ?? row.name
      : row.kind === "estimate" ? estimateName(row.name, language)
      : row.kind === "p" ? "P"
      : row.kind === "fit" && (row.name === "centre" || row.name === "width" || row.name === "area") ? t(`peak.${row.name}`)
      : row.name;
    // An effect's F and P carry the effect's name; a single test's carry their own.
    const effect = row.kind !== "statistic" && row.kind !== "p" ? null
      : row.name === "group" || row.name === "factorB" || row.name === "repeated" || row.name === "interaction" ? t(row.name) : null;
    const statistic = row.kind === "statistic" && effect ? "F" : name;
    const pair = row.other !== null ? `${formatLevel(row.group, language)} − ${formatLevel(row.other, language)}`
      : row.group === null && row.name === "comparison" ? formatLevel(null, language) : row.group;
    const level = row.level === null ? null : row.kind === "fit" ? t("peak.at", { place: formatLevel(row.level, language) }) : formatLevel(row.level, language);
    const of = [effect, pair, level].filter((part) => part !== null);
    const head = row.name === "comparison" ? (row.kind === "p" ? t("adjustedP") : t("difference")) : statistic;
    // A test's own P says which test it is; a changed test has its alert instead.
    const test = row.kind === "p" && row.name === "p" && !difference.methodChanged && after.method ? [method(after)] : [];
    return [head, ...of, ...test].join(" · ");
  }

  function shown(row: Row, side: Side | null) {
    if (!side) return "—";
    const value = row.kind === "p" ? formatPValue(side.value) : formatNumber(side.value);
    if (side.lower === null && side.upper === null) return value;
    return <>{value} <Box component="span" sx={{ display: brief ? "block" : { xs: "block", sm: "inline" }, whiteSpace: "normal", color: "text.secondary", fontSize: brief ? 12 : { xs: 12, sm: "inherit" } }}>
      {t("interval", { lower: side.lower === null ? "−∞" : formatNumber(side.lower), upper: side.upper === null ? "∞" : formatNumber(side.upper) })}
    </Box></>;
  }

  const change = (value: number | null) => value === null ? "—" : `${value > 0 ? "+" : ""}${formatNumber(value)}`;
  return <>
    {difference.methodChanged && <Alert severity="warning">{t("methodChanged", { before: method(before), after: method(after) })}</Alert>}
    {difference.versionChanged && <Alert severity="warning">{t("versionChanged", { method: method(after) })}</Alert>}
    {difference.unitChanged && <Alert severity="warning">{t("unitChanged", { before: unit(before), after: unit(after) })}</Alert>}
    <TableContainer tabIndex={0} role="region" aria-label={t("changes", { panel: heading })} sx={{ maxHeight: 360 }}>
      <Table size="small" stickyHeader sx={{
        fontVariantNumeric: "tabular-nums", "& th, & td": { px: pad },
        // Names may break anywhere, a number never: its columns are as wide as their numbers.
        "& th": { overflowWrap: "anywhere" }, "& td": { whiteSpace: "nowrap" },
      }}>
        <TableHead><TableRow>
          <TableCell sx={{ width: brief ? "40%" : "34%" }}>{t("quantity")}</TableCell>{compared && <TableCell align="right">{t("before")}</TableCell>}
          <TableCell align="right">{t("after")}</TableCell>{changes && <TableCell align="right" sx={{ width: "18%" }}>{t("change")}</TableCell>}
        </TableRow></TableHead>
        <TableBody>{(all ? rows : rows.slice(0, firstRows)).map((row, index) => <TableRow key={index} hover>
          <TableCell component="th" scope="row">{quantity(row)}</TableCell>
          {compared && <TableCell align="right">{shown(row, row.before)}</TableCell>}
          <TableCell align="right">{shown(row, row.after)}</TableCell>
          {changes && <TableCell align="right">{change(row.change)}</TableCell>}
        </TableRow>)}</TableBody>
      </Table>
    </TableContainer>
    {!all && rows.length > firstRows && <Box><Button onClick={() => setAll(true)}>{t("showAll", { count: rows.length })}</Button></Box>}
    {!brief && difference.total > rows.length && <Typography variant="body2" color="text.secondary">{t("truncated", { shown: rows.length, total: difference.total })}</Typography>}
  </>;
}
