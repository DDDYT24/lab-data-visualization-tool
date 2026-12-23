import { Box, Table, TableBody, TableCell, TableHead, TableRow } from "@mui/material";
import { useTranslations } from "next-intl";

import type { RenderPlan } from "@/domain/render-plan";
import { LabelMarkup } from "./label-markup";

/** The numbers at risk of a survival plan, one column for each tick of its time axis. */
export function RiskTable({ plan }: { plan: RenderPlan }) {
  const t = useTranslations("researchTable");
  const { axes: { x: { ticks } }, riskTable } = plan.panels[0]!;
  if (!riskTable) return null;
  return <Box sx={{ overflowX: "auto", maxWidth: "100%" }}>
    <Table size="small" sx={{ "& td": { fontVariantNumeric: "tabular-nums" } }}>
      <caption style={{ captionSide: "top" }}><LabelMarkup label={riskTable.title} /></caption>
      <TableHead><TableRow>
        <TableCell scope="col">{t("survivalGroup")}</TableCell>
        {ticks.map((tick) => <TableCell key={tick.value} scope="col" align="right"><LabelMarkup label={tick.label} /></TableCell>)}
      </TableRow></TableHead>
      <TableBody>{riskTable.rows.map((row) => <TableRow key={row.group}>
        <TableCell component="th" scope="row" sx={{ whiteSpace: "nowrap" }}>
          {/* The colour of the curve beside the name: as text it is too pale to read on a light or a dark page. */}
          <Box component="span" aria-hidden sx={{ display: "inline-block", width: 14, height: 3, mr: 1, verticalAlign: "middle", bgcolor: row.color }} />
          <LabelMarkup label={row.group} />
        </TableCell>
        {row.counts.map((count, index) => <TableCell key={ticks[index]?.value} align="right">{count}</TableCell>)}
      </TableRow>)}</TableBody>
    </Table>
  </Box>;
}
