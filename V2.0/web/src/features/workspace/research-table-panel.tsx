"use client";

import { Alert, Button, MenuItem, Paper, Stack, TextField, ToggleButton, ToggleButtonGroup } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";

import { isGridStep, type PreparationPlan } from "@/domain/research-preparation";
import { tableHasValues } from "@/domain/table-draft";

import { ResearchFiles } from "./research-files";
import { ResearchPreparationSteps } from "./research-preparation-steps";
import { ResearchPrismImport } from "./research-prism-import";
import { ExclusionsDropped } from "./research-quality";
import { ResearchTableEntry } from "./research-table-entry";
import { useWording } from "./research-words";
import type { ColumnNumbersStore } from "./table-foot";
import { useRefusalText } from "./use-refusal-text";
import type { ResearchDetails } from "./use-research-details";
import type { ResearchProject } from "./use-research-project";

/** The table or the files a project is made from, and what prepares them. */
export function ResearchTablePanel({ project, details, columnNumbers, onLeave }: {
  project: ResearchProject; details: ResearchDetails; columnNumbers: ColumnNumbersStore;
  /** Another saved table is asked for while this one has changes. */
  onLeave: (revision: string) => void;
}) {
  const zh = useLocale().startsWith("zh");
  const text = useWording();
  const tt = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const { view, preview, beside, holdings, entry, table, struck, plan, files, chartTableEntry, dirty, busy, tableProblem, exclusionsDropped, prismOpened, offeredPrism, pasted,
    editor, run, edit, editTable, chooseEntry, openPrism, readPrism, openSaved, previewPreparation, applyPreview, saveTable } = project;
  const survivalEntry = entry === "table" && table.tableType === "survival";
  return <Stack spacing={2}>
    <Paper variant="outlined" sx={{ p: 1.5 }}>
      <Stack spacing={2}>
        <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
        <ToggleButtonGroup exclusive size="small" value={entry} aria-label={tt("source")}
          onChange={(_, next: "files" | "table" | null) => { if (next) chooseEntry(next); }}>
          <ToggleButton value="files" sx={{ minHeight: 44, px: 2 }}>{tt("files")}</ToggleButton>
          <ToggleButton value="table" sx={{ minHeight: 44, px: 2 }}>{tt("table")}</ToggleButton>
        </ToggleButtonGroup>
        <ResearchPrismImport disabled={busy} offered={offeredPrism} onOpen={openPrism} read={readPrism} />
        </Stack>
        {entry === "table" && table.origin && prismOpened?.origin === table.origin && <Alert severity="info" role="status"
          data-testid="research-prism-status" sx={{ overflowWrap: "anywhere" }}>
          {[tt("prismOpened", { file: table.origin.file, table: table.origin.table }),
            ...(table.struck?.length && !chartTableEntry ? [tt("prismStruck", { count: table.struck.length })] : []),
            ...prismOpened.notes.map((note) => tt(`prismNote.${note}`))].join(zh ? "" : " ")}
        </Alert>}
        {holdings.length > 1 && <ToggleButtonGroup exclusive size="small" value={beside ?? view?.revisionId ?? null} aria-label={tt("kept.label")}
          sx={{ flexWrap: "wrap" }} onChange={(_, revision: string | null) => {
            if (!revision) return;
            if (dirty || preview) onLeave(revision); else void run(() => openSaved(revision));
          }}>
          {holdings.map(({ name, revisionId }) => <ToggleButton key={name} value={revisionId} sx={{ minHeight: 44, px: 2 }}>{tt(`kept.${name}`)}</ToggleButton>)}
        </ToggleButtonGroup>}
        {entry === "table" ? <>
          <ResearchTableEntry key={pasted ? "pasted" : "table"} pasted={pasted} value={table} disabled={busy}
            // The user's own steps change the values, so the figure's are not those of the columns.
            numbers={table.tableType === "column" && !plan.steps.some((step) => !isGridStep(step)) ? columnNumbers : undefined}
            measurement={<TextField size="small" label={tt("measurement")} value={editor.settings.valueTitle ?? ""} slotProps={{ htmlInput: { maxLength: 160 } }}
              onChange={(event) => editor.change({ valueTitle: event.target.value || null })} />}
            onChange={editTable} />
          {!preview && <ExclusionsDropped count={exclusionsDropped} />}
          {tableProblem && <Alert severity="error" data-testid="research-table-problem">{refusalText(tableProblem)}</Alert>}
          {chartTableEntry && struck && <Alert severity="info" data-testid="research-struck-left-out">
            {survivalEntry ? tt("prismStruckSubjects", { count: new Set(struck.map(([row]) => row)).size })
              : tt("prismStruckCounts", { count: struck.length })}</Alert>}
          {chartTableEntry && <Button variant="contained" sx={{ alignSelf: "flex-start" }}
            disabled={busy || !dirty || !tableHasValues(table.cells)}
            onClick={() => void saveTable()}>
            {tt("saveTable")}
          </Button>}
        </> : <ResearchFiles project={project} details={details} />}
        {!chartTableEntry && <TextField select label={text("Analysis unit", "分析单位")} value={plan.analysisUnit}
          onChange={(event) => edit({ ...plan, analysisUnit: event.target.value as PreparationPlan["analysisUnit"] })}>
          <MenuItem value="observation">{text("Observation — each reading", "观测值：每次读数")}</MenuItem>
          <MenuItem value="sample">{text("Sample — mean of declared technical repeats", "样本：先汇总已声明的技术重复")}</MenuItem>
          <MenuItem value="experimental_unit">{text("Independent experimental unit", "独立实验单位")}</MenuItem>
        </TextField>}
      </Stack>
    </Paper>
    {!chartTableEntry && <>
    <ResearchPreparationSteps project={project} details={details} />
    <Stack direction="row" spacing={2}>
      <Button variant="outlined" onClick={() => previewPreparation()}
        disabled={entry === "table" ? !tableHasValues(table.cells) || !table.replicates : !plan.mapping.value || (!files.length && !view?.data)}>
        {text("Preview preparation", "预览数据准备")}</Button>
      <Button variant="contained" disabled={!preview}
        onClick={() => void applyPreview()}>
        {text("Apply preview and save revision", "应用预览并保存版本")}
      </Button>
    </Stack>
    </>}
  </Stack>;
}
