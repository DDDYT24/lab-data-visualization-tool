"use client";

import LinkRoundedIcon from "@mui/icons-material/LinkRounded";
import MoreHorizRoundedIcon from "@mui/icons-material/MoreHorizRounded";
import {
  Alert, Box, Button, CircularProgress, Collapse, Dialog, DialogActions, DialogContent, DialogTitle, IconButton, Menu, MenuItem, Stack, TextField, Tooltip, Typography,
} from "@mui/material";
import { useLocale, useTranslations } from "next-intl";
import { useState, type ReactNode } from "react";

import { ResultDifferenceTable } from "@/features/workspace/shared/result-difference-table";
import type { WorkbookComparison } from "@/lib/api/research-api";
import { useRefusalText } from "@/lib/use-refusal-text";
import { WorkbookLinkError } from "@/lib/workbook-links";

import { questionKey, type LinkedWorkbook } from "./use-linked-workbook";

type Line = { text: string; items: string[]; more: boolean };
/** Of a long list a narrow place shows the first few. */
const FEW = 3;

/** What changed, in words: each kind of change is one line, with its cells or rows below. */
function useChangeLines() {
  const t = useTranslations("linkedWorkbook");
  const list = <T,>(text: string, { total, items }: { total: number; items: T[] }, word: (item: T) => string): Line[] =>
    total ? [{ text, items: items.map(word), more: total > items.length }] : [];
  const plain = (text: string): Line => ({ text, items: [], more: false });
  const row = ({ line, cells, more }: { line: number; cells: string[]; more: boolean }) => t("row", { line, cells: cells.join(" · ") + (more ? " · …" : "") });
  const names = (all: string[]) => all.map((name) => name || t("blank")).join(", ");
  return ({ changes, exclusions }: WorkbookComparison): Line[] => changes ? [
    ...changes.renamed.map(({ before, after }) => plain(t("renamed", { before: before || t("blank"), after: after || t("blank") }))),
    ...(changes.columnsAdded.length ? [plain(t("columnsAdded", { count: changes.columnsAdded.length, names: names(changes.columnsAdded) }))] : []),
    ...(changes.columnsRemoved.length ? [plain(t("columnsRemoved", { count: changes.columnsRemoved.length, names: names(changes.columnsRemoved) }))] : []),
    ...(changes.columnsMoved ? [plain(t("columnsMoved"))] : []),
    ...(changes.reordered ? [plain(changes.reordered.by === null ? t("reordered")
      : t("sorted", { column: changes.reordered.by || t("blank"), order: changes.reordered.descending ? "descending" : "ascending" }))] : []),
    ...list(t("cells", { count: changes.cells.total }), changes.cells, ({ line, column, before, after }) =>
      t("cell", { line, column: column || t("blank"), before: before || t("blank"), after: after || t("blank") })),
    ...list(t("added", { count: changes.added.total }), changes.added, row),
    ...list(t("inserted", { count: changes.inserted.total }), changes.inserted, row),
    ...list(t("removed", { count: changes.removed.total }), changes.removed, row),
    ...list(t("unclear", { count: changes.unclear.total }), changes.unclear, (line) => t("line", { line })),
    ...(exclusions?.kept ? [plain(t("kept", { count: exclusions.kept }))] : []),
    ...(exclusions?.placed ? [plain(t("placed", { count: exclusions.placed }))] : []),
    ...(exclusions?.ended ? [plain(t("ended", { count: exclusions.ended }))] : []),
    ...(exclusions ? list(t("gone", { count: exclusions.gone.total }), exclusions.gone, ({ line, name, value, reason }) =>
      t(reason ? "excluded" : "place", { line, column: name, value: value || t("blank"), reason })) : []),
  ] : [];
}

function Lines({ lines, few }: { lines: Line[]; few?: boolean }) {
  return <Box component="ul" sx={{ m: 0, p: 0, listStyle: "none", display: "grid", gap: 0.5, overflowWrap: "anywhere" }}>
    {lines.map(({ text, items, more }, index) => <Box component="li" key={index}>
      <Typography variant="body2">{text}</Typography>
      {items.length > 0 && <Box component="ul" sx={{ m: 0, pl: 1.5, listStyle: "none", color: "text.secondary", fontSize: 12.5, fontVariantNumeric: "tabular-nums" }}>
        {(few ? items.slice(0, FEW) : items).map((item, at) => <li key={at}>{item}</li>)}
        {(more || (few && items.length > FEW)) && <li>…</li>}
      </Box>}
    </Box>)}
  </Box>;
}

/** Links a workbook to the project; nothing at all where no file can be followed. */
export function LinkWorkbookButton({ workbook, disabled, compact = false }: {
  workbook: LinkedWorkbook; disabled: boolean;
  /** Only its icon, beside the folded table settings. */
  compact?: boolean;
}) {
  const t = useTranslations("linkedWorkbook");
  if (!workbook.available || workbook.link) return null;
  if (compact) return <Tooltip title={t("link")}><span><IconButton aria-label={t("link")} disabled={disabled || workbook.choosing}
    onClick={workbook.choose} sx={{ width: 36, height: 36, flex: "none" }}><LinkRoundedIcon fontSize="small" /></IconButton></span></Tooltip>;
  return <Button variant="outlined" startIcon={<LinkRoundedIcon />} disabled={disabled || workbook.choosing} sx={{ minHeight: 44 }} onClick={workbook.choose}>{t("link")}</Button>;
}

/** The workbook the table follows, and what its last save would change. */
export function LinkedWorkbookNotice({ workbook, disabled }: { workbook: LinkedWorkbook; disabled: boolean }) {
  const t = useTranslations("linkedWorkbook");
  const tt = useTranslations("researchTable");
  const zh = useLocale().startsWith("zh");
  const refusalText = useRefusalText();
  const words = useChangeLines();
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  const [detailed, setDetailed] = useState(false);
  const { available, link, sheet, answer, questions, replies, refusal, failure } = workbook;
  if (!available) return null;

  const told = (cause: unknown) => cause instanceof WorkbookLinkError ? cause.words?.[zh ? "zh" : "en"] ?? t("noAnswer") : refusalText(cause);
  const file = link?.name ?? "";
  const lines = answer ? words(answer) : [];
  const shown = workbook.news && !workbook.closed;
  const difference = answer?.result?.difference;
  const fromMenu = (action: () => void) => () => { setMenu(null); action(); };
  const away = link?.state === "not-found";
  const alert = (severity: "warning" | "error", text: ReactNode, action?: ReactNode) =>
    <Alert severity={severity} action={action} data-testid="workbook-problem" sx={{ flexWrap: "wrap", overflowWrap: "anywhere", "& .MuiAlert-message": { flex: "1 1 180px" }, "& .MuiAlert-action": { alignItems: "center", pt: 0, whiteSpace: "nowrap" } }}>{text}</Alert>;

  return <Stack spacing={1} sx={{ flex: "none", minWidth: 0 }} data-testid="linked-workbook">
    {workbook.picker}
    {link && <Stack direction="row" sx={{ alignItems: "center", gap: 1, minWidth: 0, pl: 0.5 }}>
      <LinkRoundedIcon fontSize="small" sx={{ color: "text.secondary", flex: "none" }} />
      <Typography variant="body2" noWrap title={file} sx={{ minWidth: 0, flex: 1 }}>
        {file}{sheet !== null && <Box component="span" sx={{ color: "text.secondary" }}> · {sheet}</Box>}
      </Typography>
      {(workbook.reading || workbook.choosing || link.state === "checking") && <CircularProgress size={16} aria-label={t("reading", { file })} />}
      {workbook.closed && <Button size="small" onClick={workbook.show}>{t("show")}</Button>}
      {workbook.idle && !workbook.reading && <Button size="small" disabled={disabled} onClick={() => workbook.open()}>{t("compare")}</Button>}
      <Tooltip title={t("options", { file })}><IconButton aria-label={t("options", { file })} aria-haspopup="menu" onClick={(event) => setMenu(event.currentTarget)} sx={{ width: 36, height: 36, flex: "none" }}>
        <MoreHorizRoundedIcon fontSize="small" />
      </IconButton></Tooltip>
      <Menu open={!!menu} anchorEl={menu} onClose={() => setMenu(null)}>
        <MenuItem disabled={disabled || workbook.reading || !link.copy} onClick={fromMenu(() => workbook.open(true))}>{t("sheetAndRow")}</MenuItem>
        <MenuItem disabled={workbook.choosing} onClick={fromMenu(workbook.locate)}>{t("locate")}</MenuItem>
        <MenuItem onClick={fromMenu(workbook.unlink)}>{t("unlink")}</MenuItem>
      </Menu>
    </Stack>}
    {!!failure && alert("error", told(failure))}
    {workbook.problem && alert("warning", workbook.problem.message[zh ? "zh" : "en"])}
    {link?.problem && alert("warning", link.problem.message[zh ? "zh" : "en"],
      away && <Button color="inherit" size="small" disabled={workbook.choosing} onClick={workbook.locate}>{t("locate")}</Button>)}
    {!!refusal && alert("error", t("unread", { file, reason: told(refusal) }),
      <Button color="inherit" size="small" disabled={disabled} onClick={() => workbook.open(true)}>{t("sheetAndRow")}</Button>)}
    <Collapse in={shown && !refusal} timeout={200} unmountOnExit>
      {answer && <Alert severity="info" icon={false} role="status" data-testid="workbook-changes" onClose={workbook.close} closeText={t("close")}
        sx={{ position: "relative", "& .MuiAlert-message": { flex: 1, minWidth: 0 }, "& .MuiAlert-action": { position: "absolute", top: 4, right: 8, p: 0, m: 0 } }}>
        <Stack spacing={1.25}>
          <Typography variant="subtitle2" component="h3" sx={{ overflowWrap: "anywhere", pr: 4 }}>{t(answer.first ? "ready" : workbook.origin ? "changed" : "differs", { file })}</Typography>
          <Lines lines={lines} few />
          {questions.map((question) => {
            const key = questionKey(question);
            const at = replies[key];
            return <TextField key={key} select size="small" fullWidth
              label={t("question", { line: question.line, column: question.name, value: question.value })}
              slotProps={{ inputLabel: { shrink: true }, select: { displayEmpty: true } }}
              value={at === undefined ? "" : at === null ? "none" : questionKey(at)}
              onChange={({ target: { value } }) => workbook.reply(question, value === "none" ? null : question.options.find((option) => questionKey(option) === value) ?? null)}>
              <MenuItem value="" disabled>{t("choose")}</MenuItem>
              {question.options.map((option) => <MenuItem key={questionKey(option)} value={questionKey(option)}>
                {t("place", { line: option.line, column: option.name, value: option.value || t("blank") })}</MenuItem>)}
              <MenuItem value="none">{t("include")}</MenuItem>
            </TextField>;
          })}
          {difference && <ResultDifferenceTable name={file} difference={difference} compared brief />}
          {answer.result?.refusal && <Typography variant="body2">{t("noResult", { reason: refusalText(answer.result.refusal) })}</Typography>}
          {workbook.marks.map((mark) => <Typography key={mark} variant="body2" sx={{ overflowWrap: "anywhere" }}>{mark}</Typography>)}
          {workbook.origin?.edited && <Typography variant="body2">{t("edited")}</Typography>}
          <Stack direction="row" sx={{ gap: 1, alignItems: "center" }}>
            <Button variant="contained" disabled={disabled || !workbook.ready} onClick={workbook.take}>{t("take")}</Button>
            {(difference || lines.some(({ items }) => items.length > FEW)) && <Button onClick={() => setDetailed(true)}>{t("details")}</Button>}
            {workbook.counting && <CircularProgress size={16} aria-label={t("reading", { file })} />}
          </Stack>
        </Stack>
      </Alert>}
    </Collapse>
    <Dialog open={detailed && shown} onClose={() => setDetailed(false)} fullWidth maxWidth="sm" aria-labelledby="workbook-changes-title">
      <DialogTitle id="workbook-changes-title" sx={{ overflowWrap: "anywhere" }}>{t(workbook.origin ? "changed" : "differs", { file })}</DialogTitle>
      <DialogContent dividers><Stack spacing={2}>
        <Lines lines={lines} />
        {difference && <ResultDifferenceTable name={file} difference={difference} compared />}
      </Stack></DialogContent>
      <DialogActions><Button onClick={() => setDetailed(false)}>{tt("cancel")}</Button>
        <Button variant="contained" disabled={disabled || !workbook.ready} onClick={() => { setDetailed(false); workbook.take(); }}>{t("take")}</Button></DialogActions>
    </Dialog>
  </Stack>;
}
