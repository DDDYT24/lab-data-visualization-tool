"use client";

import { useEffect, useState } from "react";
import { useTranslations } from "next-intl";
import { Alert, Box, Button, Collapse, MenuItem, Paper, Stack, TextField, Typography } from "@mui/material";

import { InfoTip } from "@/components/common/info-tip";
import { RESEARCH_FILES, useWorkbooks } from "@/components/common/use-workbooks";
import { useDesktopDraft } from "@/components/layout/desktop-session";
import { researchReuseApi as api, type ReplacementPreview, type TemplateRecord } from "@/lib/api/research-reuse-api";
import { useRefusalText } from "@/lib/use-refusal-text";
import { LaterWork } from "@/features/workspace/shared/later-work";
import { ResultDifferenceTable } from "@/features/workspace/shared/result-difference-table";

/** The new file for one of the template's tables, and what it calls the old columns. */
type NewTable = { file: File; columns: string[]; fields: Record<string, string> };
type Source = TemplateRecord["sources"][number];

const columnOf = (table: NewTable, field: string) => table.fields[field] ?? (table.columns.includes(field) ? field : "");

export function ResearchTemplates({ projectId, board, revision, pending, onApplied }: {
  projectId: string; board: string; revision: string | null; pending: boolean; onApplied: () => Promise<void>;
}) {
  const t = useTranslations("researchTemplates");
  const tt = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const workbooks = useWorkbooks(projectId);
  const [templates, setTemplates] = useState<TemplateRecord[]>([]);
  const [later, setLater] = useState(0);
  const [template, setTemplate] = useState("");
  const [name, setName] = useState("");
  const [tables, setTables] = useState<(NewTable | null)[]>([]);
  const [check, setCheck] = useState<ReplacementPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [message, setMessage] = useState<"saved" | "applied" | null>(null);
  // Under `reuse`, which the desktop of 2.5 knows too: one name it does not know refuses every draft.
  useDesktopDraft(`reuse:templates:${projectId}`, projectId, { research: revision }, { template, name, tables, unsaved: !!name.trim() || tables.some(Boolean) }, (draft) => {
    setTemplate(draft.template); setName(draft.name); setTables(draft.tables); setCheck(null);
  }, !busy, busy);
  useEffect(() => {
    let active = true;
    api.templates(projectId).then((list) => { if (active) { setTemplates(list.templates); setLater(list.later); } })
      .catch((cause: unknown) => { if (active) setError(cause); });
    return () => { active = false; };
  }, [projectId]);

  /** Draws the template from the chosen files. */
  const compare = (labelsAreData = false) => run(async () => {
    setCheck(null);
    setCheck(await api.preview(projectId, template, chosen.map((table) => table.file), sources.map((source, index) => {
      const file = selected?.oneFile ? 0 : index;
      return { file, fields: Object.fromEntries(source.columns.map((field) => [field, columnOf(chosen[file]!, field)]).filter(([, column]) => column)) };
    }), revision, labelsAreData));
  });
  async function run(action: () => Promise<void>) {
    setBusy(true); setError(null); setMessage(null);
    try { await action(); } catch (cause) { setError(cause); } finally { setBusy(false); }
  }
  function select(id: string) {
    setTemplate(id); setTables([]); setCheck(null); setMessage(null);
  }
  function add(saved: TemplateRecord) {
    setTemplates((items) => [saved, ...items]); select(saved.id);
  }
  function setTable(index: number, table: NewTable) {
    setTables((current) => Array.from({ length: inputs.length }, (_, i) => i === index ? table : current[i] ?? null));
    setCheck(null);
  }
  const selected = templates.find((item) => item.id === template);
  const sources = selected?.sources ?? [];
  // What the user fills: each table, or all of them at once from one file.
  const inputs = selected?.oneFile ? [{ columns: [...new Set(sources.flatMap((source) => source.columns))],
    panels: sources.flatMap((source) => source.panels) }] : sources;
  const chosen = inputs.map((_, index) => tables[index] ?? null).filter((table) => table !== null);
  const blocked = busy || pending;
  // Charts layered in one panel are told apart by their titles.
  const heading = (panel: ReplacementPreview["panels"][number]) =>
    check!.panels.filter((other) => other.panel === panel.panel).length > 1 && panel.title
      ? t("panelChart", { panel: panel.panel, title: panel.title }) : t("panel", { panel: panel.panel });

  return <Stack spacing={2} data-testid="template-workspace" aria-busy={busy}>
    <Stack direction="row" sx={{ alignItems: "center" }}>
      <Typography component="h3" variant="h6">{t("title")}</Typography>
      <InfoTip label={t("about")}>{t("aboutText")}</InfoTip>
    </Stack>
    <Stack direction={{ xs: "column", sm: "row" }} spacing={1.5}>
      <TextField fullWidth label={t("name")} value={name} disabled={busy} slotProps={{ htmlInput: { maxLength: 100 } }}
        onChange={(event) => setName(event.target.value)} />
      <Button variant="outlined" sx={{ flexShrink: 0 }} disabled={busy || !board || !name.trim()} onClick={() => void run(async () => {
        add(await api.create(projectId, board, name.trim())); setMessage("saved");
      })}>{t("save")}</Button>
    </Stack>
    <Stack direction={{ xs: "column", sm: "row" }} spacing={1.5}>
      <TextField select fullWidth label={t("template")} value={selected ? template : ""} disabled={busy} onChange={(event) => select(event.target.value)}>
        <MenuItem value="">{t("chooseTemplate")}</MenuItem>
        {templates.map((item) => <MenuItem key={item.id} value={item.id}>{item.name} · {item.id.slice(0, 8)}</MenuItem>)}
      </TextField>
      <Button component="label" sx={{ flexShrink: 0 }} disabled={busy}>{t("import")}<input hidden type="file" accept=".json" data-testid="template-import" disabled={busy} onChange={(event) => {
        const upload = event.target.files?.[0]; event.target.value = ""; if (!upload) return;
        void run(async () => add(await api.import(projectId, upload)));
      }} /></Button>
      {selected && <Button component="a" sx={{ flexShrink: 0 }} href={api.templateUrl(projectId, selected.id)} download="workflow-template.json">{t("download")}</Button>}
    </Stack>
    <LaterWork of="templates" count={later} />
    {selected && <>
      {pending && <Alert severity="info">{t("pending")}</Alert>}
      {inputs.map((source, index) => <TableChoice key={`${template}-${index}`} source={source} table={tables[index] ?? null} disabled={blocked}
        onFile={(chosen) => void run(async () => {
          const file = (await workbooks.asTables([chosen]))?.[0];
          if (file) setTable(index, { file, columns: await api.columns(projectId, template, index, file), fields: {} });
        })}
        onFields={(fields) => setTable(index, { ...tables[index]!, fields })} />)}
      {workbooks.notices(chosen.map((table) => table.file))}
      <Box><Button variant={check ? "outlined" : "contained"} disabled={blocked || chosen.length < inputs.length} onClick={() => void compare()}>{t("compare")}</Button></Box>
    </>}
    {check && <Stack spacing={2} data-testid="replacement-preview">
      {!selected?.hasResults && <Alert severity="info">{t("noResults")}</Alert>}
      {check.imageAfter && <Box sx={{ display: "grid", gap: 1.5, gridTemplateColumns: { xs: "1fr", md: check.imageBefore ? "1fr 1fr" : "1fr" } }}>
        {check.imageBefore && <Picture label={t("before")} image={check.imageBefore} />}
        <Picture label={t("after")} image={check.imageAfter} />
      </Box>}
      {check.panels.map((panel, index) => <Stack key={index} spacing={1} data-testid="template-panel">
        <Typography component="h4" variant="subtitle1">{heading(panel)}</Typography>
        {panel.status === "blocked" ? <Alert severity="warning">{refusalText({ ...panel.refusal, message: panel.message })}</Alert>
          : panel.difference ? <ResultDifferenceTable name={heading(panel)} compared={!!selected?.hasResults} difference={panel.difference} />
          : <Typography variant="body2">{t("observations", { count: panel.observations })}</Typography>}
      </Stack>)}
      {check.figureError && <Alert severity="warning">{refusalText({ ...check.figureRefusal, message: check.figureError })}</Alert>}
      {check.expectedRevision !== revision && <Alert severity="info">{t("stale")}</Alert>}
      {check.readyCount > 0 && <Box><Button variant="contained" disabled={blocked || check.expectedRevision !== revision} onClick={() => void run(async () => {
        await api.apply(projectId, check.token, check.expectedRevision);
        setCheck(null); await onApplied(); setMessage("applied");
      })}>{check.figureReady ? t("apply") : t("applyReady", { ready: check.readyCount, total: check.panels.length })}</Button></Box>}
    </Stack>}
    {workbooks.picker}
    {!!error && <Alert severity="error" action={(error as { code?: string }).code === "table-labels-open"
      && <Button color="inherit" variant="outlined" size="small" disabled={blocked || chosen.length < inputs.length} onClick={() => void compare(true)}>{tt("labelsAsData")}</Button>}>{refusalText(error)}</Alert>}
    <Typography role="status" variant="body2" color="text.secondary">{busy ? t("working") : message ? t(message) : ""}</Typography>
  </Stack>;
}

/** One table of the template: its new file, with the columns that still need a match kept in view. */
function TableChoice({ source, table, disabled, onFile, onFields }: {
  source: Source; table: NewTable | null; disabled: boolean;
  onFile: (file: File) => void; onFields: (fields: Record<string, string>) => void;
}) {
  const t = useTranslations("researchTemplates");
  const [open, setOpen] = useState(false);
  const panels = source.panels.join(", ");
  const missing = table ? source.columns.filter((field) => !table.columns.includes(field)) : [];
  const matched = table ? source.columns.filter((field) => table.columns.includes(field)) : [];
  const choices = (fields: string[]) => <Box sx={{ display: "grid", gap: 1.5, pt: 1.5, gridTemplateColumns: { xs: "1fr", sm: "1fr 1fr", md: "repeat(3, 1fr)" } }}>
    {fields.map((field) => <TextField key={field} select size="small" label={t("column", { field })} value={columnOf(table!, field)} disabled={disabled}
      onChange={(event) => onFields({ ...table!.fields, [field]: event.target.value })}>
      <MenuItem value="">{t("noColumn")}</MenuItem>
      {table!.columns.map((column) => <MenuItem key={column} value={column}>{column}</MenuItem>)}
    </TextField>)}
  </Box>;
  return <Paper variant="outlined" role="group" aria-label={t("data", { panels })} sx={{ p: 1.5 }}>
    <Stack direction="row" useFlexGap sx={{ alignItems: "center", flexWrap: "wrap", gap: 1 }}>
      <Typography sx={{ fontWeight: 600 }}>{t("data", { panels })}</Typography>
      {table && <Typography variant="body2" sx={{ overflowWrap: "anywhere" }}>{table.file.name}</Typography>}
      <Box sx={{ flexGrow: 1 }} />
      {matched.length > 0 && <Button aria-expanded={open} onClick={() => setOpen(!open)}>{t("matched", { count: matched.length })}</Button>}
      <Button component="label" variant={table ? "text" : "outlined"} disabled={disabled}>{table ? t("replaceFile") : t("chooseFile")}
        <input hidden type="file" accept={RESEARCH_FILES} data-testid="replacement-file" disabled={disabled} onChange={(event) => {
          const file = event.target.files?.[0]; event.target.value = ""; if (file) onFile(file);
        }} /></Button>
    </Stack>
    {missing.length > 0 && choices(missing)}
    <Collapse in={open && matched.length > 0} timeout={200} unmountOnExit>{choices(matched)}</Collapse>
  </Paper>;
}

function Picture({ label, image }: { label: string; image: string }) {
  return <Box component="figure" sx={{ m: 0, minWidth: 0 }}>
    <Typography component="figcaption" variant="subtitle2" sx={{ mb: 0.5 }}>{label}</Typography>
    <Box component="img" src={`data:image/png;base64,${image}`} alt={label}
      sx={{ display: "block", width: "100%", maxHeight: 480, objectFit: "contain", bgcolor: "common.white", border: 1, borderColor: "divider", borderRadius: 1 }} />
  </Box>;
}
