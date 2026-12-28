"use client";

import { Alert, Button, MenuItem, Paper, Stack, TextField, ToggleButton, ToggleButtonGroup } from "@mui/material";
import { useLocale, useTranslations } from "next-intl";

import { isGridStep, type PreparationPlan } from "@/domain/research-preparation";
import { tableHasValues } from "@/domain/table-draft";
import { tableOffer } from "@/features/workspace/shared/table-offer";
import type { TraceStore } from "@/features/workspace/shared/trace";
import { useRefusalText } from "@/lib/use-refusal-text";

import { LinkedWorkbookNotice, LinkWorkbookButton } from "./linked-workbook";
import { ResearchFiles } from "./research-files";
import { PreviewPreparation } from "./research-preparation-steps";
import { ResearchPrismImport } from "./research-prism-import";
import { ExclusionsDropped } from "./research-quality";
import { ResearchTableEntry } from "./research-table-entry";
import { useWording } from "./research-words";
import type { TableFigureStore } from "./table-foot";
import type { LinkedWorkbook } from "./use-linked-workbook";
import type { ResearchDetails } from "./use-research-details";
import type { ResearchProject } from "./use-research-project";

/** The table or the files a project is made from. */
export function ResearchTablePanel({ project, details, figure, trace, onLeave, onSteps, workbook }: {
  project: ResearchProject; details: ResearchDetails;
  /** What the figure says of the table. */
  figure: TableFigureStore;
  /** What is marked in the figure and in the grid. */
  trace: TraceStore;
  /** Another saved table is asked for while this one has changes. */
  onLeave: (revision: string) => void;
  onSteps: () => void;
  /** The workbook in Excel that the data follow. */
  workbook: LinkedWorkbook;
}) {
  const zh = useLocale().startsWith("zh");
  const text = useWording();
  const tt = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const { opened, view, preview, beside, holdings, entry, table, struck, plan, chartTableEntry, dirty, busy, tableProblem, exclusionsDropped, prismOpened, offeredPrism, pasted, proposeTable,
    editor, run, chooseUnit, editTable, readTableAs, chooseEntry, openPrism, readPrism, openSaved, saveTable } = project;
  const survivalEntry = entry === "table" && table.tableType === "survival";
  const steps = plan.steps.filter((step) => !isGridStep(step)).length;
  const source = <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
    <ToggleButtonGroup exclusive size="small" value={entry} aria-label={tt("source")}
      onChange={(_, next: "files" | "table" | null) => { if (next) chooseEntry(next); }}>
      <ToggleButton value="files" sx={{ px: 2 }}>{tt("files")}</ToggleButton>
      <ToggleButton value="table" sx={{ px: 2 }}>{tt("table")}</ToggleButton>
    </ToggleButtonGroup>
    <ResearchPrismImport disabled={busy} offered={offeredPrism} onOpen={openPrism} read={readPrism} />
    <LinkWorkbookButton workbook={workbook} disabled={busy} />
  </Stack>;
  const analysisUnit = <TextField select size="small" label={text("Analysis unit", "分析单位")} value={plan.analysisUnit}
    onChange={(event) => chooseUnit(event.target.value as PreparationPlan["analysisUnit"])}>
    <MenuItem value="observation">{text("Observation — each reading", "观测值：每次读数")}</MenuItem>
    <MenuItem value="sample">{text("Sample — mean of declared technical repeats", "样本：先汇总已声明的技术重复")}</MenuItem>
    <MenuItem value="experimental_unit">{text("Independent experimental unit", "独立实验单位")}</MenuItem>
  </TextField>;
  return <Paper variant="outlined" sx={{ p: 1, display: "flex", flexDirection: "column", gap: 1, minWidth: 0, "& > .MuiAlert-root": { flex: "none" }, "@media (min-width:900px)": { height: 1, overflowY: "auto", scrollbarWidth: "thin" } }}>
    {holdings.length > 1 && <ToggleButtonGroup exclusive size="small" value={beside ?? view?.revisionId ?? null} aria-label={tt("kept.label")}
      sx={{ flex: "none", flexWrap: "wrap" }} onChange={(_, revision: string | null) => {
        if (!revision) return;
        if (dirty || preview) onLeave(revision); else void run(() => openSaved(revision));
      }}>
      {holdings.map(({ name, revisionId }) => <ToggleButton key={name} value={revisionId} sx={{ px: 1.5 }}>{tt(`kept.${name}`)}</ToggleButton>)}
    </ToggleButtonGroup>}
    <LinkedWorkbookNotice workbook={workbook} disabled={busy} />
    {entry === "table" && table.origin && prismOpened?.origin === table.origin && <Alert severity="info" role="status"
      data-testid="research-prism-status" sx={{ overflowWrap: "anywhere" }}>
      {[tt("prismOpened", { file: table.origin.file, table: table.origin.table }),
        ...(table.struck?.length && !chartTableEntry ? [tt("prismStruck", { count: table.struck.length })] : []),
        ...prismOpened.notes.map((note) => tt(`prismNote.${note}`))].join(zh ? "" : " ")}
    </Alert>}
    {entry === "table" ? <>
      <ResearchTableEntry key={pasted ? "pasted" : "table"} pasted={pasted} value={table} disabled={busy} figure={figure} trace={trace}
        // The user's own steps change the values, so the figure's are not those of the columns.
        foot={table.tableType === "column" && !steps}
        source={source} more={!chartTableEntry && analysisUnit} folded={<LinkWorkbookButton workbook={workbook} disabled={busy} compact />}
        measured={editor.settings.valueTitle ?? ""}
        measurement={<TextField size="small" label={tt("measurement")} value={editor.settings.valueTitle ?? ""} slotProps={{ htmlInput: { maxLength: 160 } }}
          onChange={(event) => editor.change({ valueTitle: event.target.value || null })} />}
        onChange={editTable} onPasted={(cells) => void proposeTable(cells)} />
      {!preview && <ExclusionsDropped count={exclusionsDropped} />}
      {tableProblem && <Alert severity="error" data-testid="research-table-problem" action={tableOffer(tableProblem, readTableAs, busy)}>{refusalText(tableProblem)}</Alert>}
      {chartTableEntry && struck && <Alert severity="info" data-testid="research-struck-left-out">
        {survivalEntry ? tt("prismStruckSubjects", { count: new Set(struck.map(([row]) => row)).size })
          : tt("prismStruckCounts", { count: struck.length })}</Alert>}
      {chartTableEntry && <Button variant="contained" sx={{ flex: "none", alignSelf: "flex-start" }}
        disabled={busy || !dirty || !tableHasValues(table.cells)}
        onClick={() => void saveTable()}>
        {tt("saveTable")}
      </Button>}
    </> : opened && <Stack spacing={2} sx={{ p: 0.5 }}>
      {source}
      <ResearchFiles project={project} details={details} />
      {analysisUnit}
      <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
        <PreviewPreparation project={project} variant="contained" />
        <Button onClick={onSteps}>{tt("stepsButton", { count: steps })}</Button>
      </Stack>
    </Stack>}
  </Paper>;
}
