"use client";

import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, MenuItem, TextField } from "@mui/material";
import { useTranslations } from "next-intl";
import { useEffect, useRef, useState } from "react";

import { labelRoles, type LabelledTable, type LabelQuestion, type LabelRole, VALUE_TITLE_LENGTH } from "@/domain/research-preparation";
import { letter } from "@/domain/table-draft";
import { useRefusalText } from "@/lib/use-refusal-text";

import type { ResearchProject } from "./use-research-project";

/** Asks what the rows below the names are. Nothing is drawn of the table before it is answered. */
export function TableLabels({ project, active }: { project: ResearchProject; active: boolean }) {
  const { labelQuestion } = project;
  // The last question stays in the window while that closes.
  const [last, setLast] = useState(labelQuestion);
  if (labelQuestion && labelQuestion !== last) setLast(labelQuestion);
  const t = useTranslations("tableLabels");
  return <Dialog open={active && !!labelQuestion} onClose={project.leaveLabels} maxWidth="lg" aria-labelledby="table-labels-title" data-testid="table-labels">
    <DialogTitle id="table-labels-title">{t("title")}</DialogTitle>
    {last && <Question key={last.cells.length + JSON.stringify(last.found.header)} question={last} project={project} />}
  </Dialog>;
}

/** Columns side by side under one group, for the line above their names. */
function brackets(groups: LabelledTable["labels"]["groups"], width: number) {
  const of = Array.from({ length: width }, (_, column) => groups.find(({ columns }) => columns.includes(column)));
  const spans: { group?: (typeof groups)[number]; from: number; span: number }[] = [];
  of.forEach((group, column) => {
    const before = spans.at(-1);
    if (before && group && before.group === group) before.span += 1; else spans.push({ group, from: column, span: 1 });
  });
  return spans;
}

function Question({ question: { cells, found: first }, project }: { question: LabelQuestion; project: ResearchProject }) {
  const t = useTranslations("tableLabels");
  const refusalText = useRefusalText();
  const [found, setFound] = useState(first);
  const [roles, setRoles] = useState(first.labels.roles);
  /** The names as the user writes them; null while they are the server's. */
  const [names, setNames] = useState<string[] | null>(null);
  /** Whether the labels tell the repeats; it stays said while the user names the columns. */
  const [clear, setClear] = useState(first.labels.clear);
  /** What the axis of values is called, once the user writes it. */
  const [measure, setMeasure] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [taking, setTaking] = useState(false);
  const asked = useRef(0), later = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => { asked.current += 1; clearTimeout(later.current); }, []);

  /** How the table is read with these roles and names; null when another question came after, or there is no answer. */
  async function ask(nextRoles: (LabelRole | null)[], nextNames: string[] | null) {
    clearTimeout(later.current);
    const turn = asked.current += 1;
    try {
      const next = await project.askLabels(cells, nextRoles, nextNames);
      if (turn !== asked.current) return null;
      setFound(next); setError(null);
      if (!nextNames) setClear(next.labels.clear);
      return next;
    } catch (cause) {
      if (turn === asked.current) setError(cause);
      return null;
    }
  }
  function choose(row: number, role: LabelRole) {
    const next = roles.map((old, at) => at === row ? role : old);
    // Other labels make other names.
    setRoles(next); setNames(null); void ask(next, null);
  }
  function rename(column: number, name: string) {
    const next = (names ?? found.header).map((old, at) => at === column ? name : old);
    setNames(next); asked.current += 1; clearTimeout(later.current);
    later.current = setTimeout(() => void ask(roles, next), 300);
  }
  /** Every row's role, once the user has said those that only they know. */
  const said = roles.filter((role) => role !== null);
  const open = said.length < roles.length;
  async function confirm() {
    if (open) return;
    setTaking(true);
    const last = await ask(roles, names);
    if (last) project.takeLabels(cells, { ...last, labels: { ...last.labels, measure: measure ?? last.labels.measure } }, said); else setTaking(false);
  }
  const shown = names ?? found.header;
  const cell = { px: 1, py: 0.5, textAlign: "left", fontWeight: 400, whiteSpace: "nowrap", maxWidth: 220, overflow: "hidden", textOverflow: "ellipsis", fontVariantNumeric: "tabular-nums" } as const;
  const side = { ...cell, position: "sticky", left: 0, zIndex: 1, bgcolor: "background.paper", minWidth: 116 } as const;
  return <>
    <DialogContent dividers sx={{ display: "grid", gap: 1.5, alignContent: "start" }}>
      <Box sx={{ overflowX: "auto" }}>
        <Box component="table" sx={{ borderCollapse: "collapse", fontSize: 14 }}>
          <thead>
            <tr>
              <Box component="td" sx={side} />
              {brackets(found.labels.groups, shown.length).map(({ group, from, span }) => <Box key={from} component="th" scope="colgroup" colSpan={span} sx={{ ...cell, px: 0.5, pb: 0 }}>
                {group && <Box sx={{ borderBottom: 2, borderColor: "primary.main", px: 0.5, overflow: "hidden", textOverflow: "ellipsis" }}>{group.label}{group.columns.length > 1 && ` × ${group.columns.length}`}</Box>}
              </Box>)}
            </tr>
            <tr>
              <Box component="th" scope="row" sx={side}>{t("names")}</Box>
              {shown.map((name, column) => <Box key={column} component="td" sx={{ ...cell, px: 0.5 }}>
                <TextField size="small" value={name} disabled={taking} onChange={(event) => rename(column, event.target.value)} sx={{ minWidth: 132, width: 1 }}
                  slotProps={{ htmlInput: { "aria-label": t("name", { column: letter(column) }), maxLength: 255 } }} />
              </Box>)}
            </tr>
          </thead>
          <tbody>
            {roles.map((role, row) => <tr key={row}>
              <Box component="th" scope="row" sx={side}>
                <TextField select size="small" fullWidth value={role ?? ""} autoFocus={role === null && roles.indexOf(null) === row} disabled={taking} onChange={(event) => choose(row, event.target.value as LabelRole)}
                  slotProps={{ select: { displayEmpty: true, SelectDisplayProps: { "aria-label": t("row", { row: row + 2 }) },
                    ...(role === null && { renderValue: () => <Box component="span" sx={{ color: "warning.main", fontWeight: 600 }}>{t("choose")}</Box> }) } }}>
                  {labelRoles.map((item) => <MenuItem key={item} value={item}>{t(item)}</MenuItem>)}
                </TextField>
              </Box>
              {shown.map((_, column) => <Box key={column} component="td" title={cells[row + 1]?.[column]} sx={{ ...cell, px: 1.75, color: role === "data" ? "text.primary" : "text.secondary" }}>
                {cells[row + 1]?.[column]}</Box>)}
            </tr>)}
          </tbody>
        </Box>
      </Box>
      {(measure !== null || found.labels.measure) && <TextField size="small" label={t("measurement")} value={measure ?? found.labels.measure} disabled={taking} onChange={(event) => setMeasure(event.target.value)}
        sx={{ maxWidth: 320 }} slotProps={{ htmlInput: { maxLength: VALUE_TITLE_LENGTH } }} />}
      {roles.map((role, row) => role === null && <Alert key={row} severity="info">{cells[row + 1]?.[0]?.trim() ? t("whyNamed", { name: cells[row + 1]![0]!.trim() }) : t("whyBlank", { row: row + 2 })}</Alert>)}
      {!clear && !open && <Alert severity="warning">{t("unclear")}</Alert>}
      {!!found.labels.refusal && <Alert severity="error">{refusalText(found.labels.refusal)}</Alert>}
      {!!error && <Alert severity="error">{refusalText(error)}</Alert>}
    </DialogContent>
    <DialogActions>
      <Button disabled={taking} onClick={project.leaveLabels}>{t("later")}</Button>
      <Button variant="contained" disabled={taking || open} onClick={() => void confirm()}>{t("confirm")}</Button>
    </DialogActions>
  </>;
}
