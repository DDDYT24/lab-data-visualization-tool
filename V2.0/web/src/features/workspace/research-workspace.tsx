"use client";

import FactCheckOutlinedIcon from "@mui/icons-material/FactCheckOutlined";
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, IconButton, Paper, Stack, Tab, Tabs, Tooltip, Typography,
} from "@mui/material";
import { useTranslations } from "next-intl";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState, type ComponentProps } from "react";

import { segments, unseen } from "@/components/common/styles";
import { groupColumns } from "@/domain/table-draft";
import type { ChartOrigin } from "@/domain/research-charts";
import { fittedGroupCount, PASTED_TABLE, type PreparationPlan } from "@/domain/research-preparation";
import { researchApi } from "@/lib/api/research-api";
import { rememberResearchNavigation, researchTaskFromQuery, asksForDetails, type ResearchTask } from "@/lib/research-navigation";
import { useRefusalText } from "@/lib/use-refusal-text";

import { InBar } from "./shared/bar-places";
import { LaterWork } from "./shared/later-work";
import { COLUMN_HEIGHT, ownScroll } from "./shared/own-scroll";
import { tableOffer } from "./shared/table-offer";
import { traceStore } from "./shared/trace";
import { TableChartTypes } from "./chart/chart-type-strip";
import { ResearchCountChart } from "./chart/research-count-chart";
import { ResearchDetailsDrawer } from "./table/research-details-drawer";
import { ResearchSurvivalChart } from "./chart/research-survival-chart";
import { TableLabels } from "./table/table-labels";
import { ResearchTablePanel } from "./table/research-table-panel";
import { firstRoles, useWording } from "./table/research-words";
import { tableFigureStore } from "./table/table-foot";
import { EditHistoryButtons } from "./shared/use-edit-history";
import { useLinkedWorkbook } from "./table/use-linked-workbook";
import { useResearchDetails } from "./table/use-research-details";
import { useResearchProject } from "./table/use-research-project";

const ResearchChartWorkspace = dynamic(() => import("./chart/research-chart-workspace").then((module) => module.ResearchChartWorkspace));
const ResearchReuseWorkspace = dynamic(() => import("./reuse/research-reuse-workspace").then((module) => module.ResearchReuseWorkspace));
const ResearchFigureWorkspace = dynamic(() => import("./figure-board/research-figure-workspace").then((module) => module.ResearchFigureWorkspace));
const none: string[] = [];

/** The screen of a project: its table, its chart, its figures and its outputs. */
export function ResearchWorkspace({ projectId, active = true, initialTask = "data", initialDetails = false, onTaskChange }: {
  projectId: string; active?: boolean; initialTask?: ResearchTask; initialDetails?: boolean; onTaskChange?: (task: ResearchTask) => void;
}) {
  const text = useWording();
  const tt = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const [task, setTask] = useState<ResearchTask>(initialTask);
  const chosen = useRef<ResearchTask | null>(null);
  const [openedTasks, setOpenedTasks] = useState<Set<string>>(() => new Set([initialTask]));
  const [discardOpen, setDiscardOpen] = useState(false);
  // Where to go once the draft is discarded; null stays with what is open.
  const [leaveFor, setLeaveFor] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(initialDetails);
  const [savedChart, setSavedChart] = useState<ChartOrigin | null>(null);
  const [chartGeneration, setChartGeneration] = useState(0);
  const [figureGeneration, setFigureGeneration] = useState(0);
  const [reuseGeneration, setReuseGeneration] = useState(0);
  const details = useResearchDetails(projectId);
  const kept = { task, openedTasks: [...openedTasks], ...details.form, detailsOpen };
  const project = useResearchProject({
    projectId, editing: active && task === "data", kept,
    onRestore(draft, view, run) {
      // Recreate the active editor first. Other drafts remain in DesktopSession
      // and hydrate when their tab is opened, without replaying hidden queries.
      // A tab the user chose while the project was still loading stays.
      const restored = chosen.current ?? researchTaskFromQuery(draft.task);
      setTask(restored); setOpenedTasks(new Set([restored]));
      setDetailsOpen(draft.detailsOpen || asksForDetails(draft.task));
      details.restore(draft, view, run);
    },
    onPreview: () => setDetailsOpen(true), onAccept: details.reset, onApplied: () => setDetailsOpen(false),
  });
  const { view, preview, entry, table, struck, parked, chartTableEntry, draftTable, dirty, busy, operation, error, previewRunning, cancelled, edits, editor } = project;

  // The count chart's test, which the workbook's notice computes as well.
  const [fisher, setFisher] = useState(false);
  const workbook = useLinkedWorkbook(project, fisher);
  useEffect(() => { onTaskChange?.(task); }, [task, onTaskChange]);

  function selectTask(value: ResearchTask) {
    setOpenedTasks((old) => new Set(old).add(value));
    setTask(value);
    rememberResearchNavigation(true, value);
  }

  // Kept out of the state here, so that a drawing does not render this whole screen again.
  const [figure] = useState(tableFigureStore);
  const [trace] = useState(traceStore);
  // A saved chart names the columns of the grid as the revision's plan does; the revision's own are those after its steps.
  const gridColumns = useMemo(() => {
    const read = (view?.data?.plan as PreparationPlan | undefined)?.steps[0];
    if (read?.kind !== "table_to_long") return undefined;
    const { rowField, blocks } = read as { rowField?: string | null; blocks: { columns: string[] }[] };
    return [...(rowField ? [rowField] : []), ...blocks.flatMap(({ columns }) => columns)];
  }, [view]);
  const tellTable = useCallback<NonNullable<ComponentProps<typeof ResearchChartWorkspace>["onColumns"]>>((found) => {
    const names = found?.columns ?? gridColumns;
    figure.setState(found ? { current: found.current, colors: found.colors, numbers: new Map(names ? found.numbers.map((item) => [names.indexOf(item.column), item]) : []) } : null, true);
  }, [figure, gridColumns]);
  // The applied revision's groups, offered where a chart's test or normalisation names one.
  const chartGroups = useMemo(() => view?.data?.groups ?? [...new Set([...(view?.data?.samples ?? []), ...(view?.data?.observations ?? [])]
    .map((item) => item.group).filter((group): group is string => group !== null))], [view]);
  const chartLevels = useMemo(() => [...new Set(view?.data?.levels ?? [...(view?.data?.samples ?? []), ...(view?.data?.observations ?? [])]
    .map((item) => item.factorB).filter((level): level is string => !!level))], [view]);
  const applied = view?.data;
  const fitGroupCount = applied && !applied.previewSampled
    ? fittedGroupCount(applied.observations)
    : undefined;

  const survivalEntry = entry === "table" && table.tableType === "survival";
  const appliedChartTable = (view?.data?.plan as PreparationPlan | undefined)?.steps[0]?.kind === "chart_table";
  // What the chart is drawn from, counted as the user would: each value of the grid, or of the revision.
  const chartValues = draftTable ? draftTable.cells.slice(1).flat().filter((cell) => cell.trim()).length : view?.data?.summary.observations ?? 0;
  const waits = dirty || preview !== null;
  // Files that wait beside a table that is saved: nothing of it is theirs.
  const otherData = entry === "files" && waits && view?.data?.sources[0]?.name === PASTED_TABLE;
  const status = cancelled ? text("Preview cancelled — draft retained", "已取消预览：已保留草稿") : error ? text("Save or computation failed — draft retained", "保存或计算失败：已保留草稿")
    : busy ? operation === "saving" ? text("Saving locally…", "正在保存到本地…") : operation === "computing" ? text("Computing…", "正在计算…") : text("Loading…", "正在加载…")
    : preview ? text("Preview — not applied", "预览：尚未应用")
    : dirty ? chartTableEntry ? tt(survivalEntry ? "survivalDraft" : "countDraft") : entry === "table" ? tt("tableDraft") : text("Changes need preview", "修改后请重新预览")
    : text("Saved state", "已保存状态");
  // Beside a chart, whether the table is saved is said with it.
  const told = cancelled || !!error || busy || preview !== null || (dirty && (entry === "files" || chartTableEntry));
  const names = entry === "table" ? [table.origin ?? table.workbook].flatMap((origin) => origin?.file ?? [])
    : (project.files.length ? project.files : view?.data?.sources ?? []).map(({ name }) => name).filter((name) => name !== PASTED_TABLE);
  const source = names.length > 1 ? `${names[0]} +${names.length - 1}` : names[0];
  const withheld = preview || chartTableEntry ? 0 : view?.data?.summary.withheldReasons.length ?? 0;
  const discard = () => { setLeaveFor(null); setDiscardOpen(true); };
  return (
    <Stack spacing={1} data-testid="research-workspace" sx={{ minWidth: 0, "@media (prefers-reduced-motion: reduce)": { "& *, & *::before, & *::after": { transition: "none !important", animation: "none !important" } } }}>
      {active && <InBar place="tabs">
        <Tabs value={task} onChange={(_, value: ResearchTask) => selectTask(value)} aria-label={text("Research tasks", "研究任务")} sx={segments}>
          {([["data", "Data and chart", "数据与图"], ["figures", "Figures", "组合图"], ["outputs", "Outputs", "输出"]] as const).map(([id, en, cn]) =>
            <Tab key={id} disableRipple value={id} id={`research-tab-${id}`} aria-controls={`research-region-${id}`} label={text(en, cn)}
              // Also of the tab that is shown already, which is no change.
              onClick={() => { chosen.current = id; }} />)}
        </Tabs>
        {source && <Typography variant="body2" color="text.secondary" noWrap title={names.join("\n")} data-testid="project-source" sx={{ minWidth: 0, maxWidth: 200, display: { xs: "none", sm: "block" } }}>{source}</Typography>}
      </InBar>}
      {active && <InBar place="state">
        <Typography role="status" variant="body2" noWrap color={error ? "error" : "text.secondary"} data-testid="research-status" sx={told ? { minWidth: 0 } : unseen}>{status}</Typography>
        {previewRunning && <Button size="small" onClick={project.cancelPreview}>{text("Cancel preparation preview", "取消数据准备预览")}</Button>}
        {task === "data" && <Box onKeyDown={edits.onKeyDown} sx={{ order: 1 }}><EditHistoryButtons compact history={edits} disabled={busy} /></Box>}
        {view?.supported && <Tooltip title={tt("details")}><IconButton aria-label={tt("details")} aria-haspopup="dialog" onClick={() => setDetailsOpen(true)} sx={{ order: 2, width: 36, height: 36 }}><FactCheckOutlinedIcon fontSize="small" /></IconButton></Tooltip>}
      </InBar>}
      {!!error && <Alert severity="error" action={tableOffer(error, project.readTableAs, busy) ??
        <Button onClick={() => void project.reload()}>
          {text("Reload saved status", "刷新已保存状态")}
        </Button>
      }>{refusalText(error)}</Alert>}
      {task === "data" && <LaterWork of="tables" count={project.laterTables} />}
      {view && !view.supported ? <Alert severity="info">
        {text("Research preparation currently requires the local SQLite profile.", "研究数据准备目前适用于本地 SQLite 版本。")}
      </Alert> : <>
      {task === "data" && (preview || withheld > 0 || cancelled) && <Alert severity={cancelled || preview ? "info" : "warning"} data-testid="data-finding" sx={{ py: 0, "& .MuiAlert-action": { pt: 0, alignItems: "center" } }}
        action={cancelled ? undefined : <Button color="inherit" size="small" onClick={() => setDetailsOpen(true)}>{tt("openDetails")}</Button>}>
        {cancelled ? text("No data revision was applied. Server processing may finish its discarded preview.", "未应用数据版本。服务端可能继续完成已放弃的预览计算。")
          : preview ? text("Preview — not applied", "预览：尚未应用") : tt("withheld", { count: withheld })}</Alert>}
      <TableLabels project={project} active={active && task === "data"} />
      <ResearchDetailsDrawer project={project} details={details} open={active && detailsOpen} chart={savedChart} onClose={() => setDetailsOpen(false)} onDiscard={discard} />
      <Dialog open={discardOpen} onClose={() => setDiscardOpen(false)} aria-labelledby="discard-research-title"
        aria-describedby="discard-research-loss">
        <DialogTitle id="discard-research-title">{tt("discardDraftTitle")}</DialogTitle>
        <DialogContent>
          <DialogContentText id="discard-research-loss">{tt(entry === "table" || parked
            ? "discardTableLoss" : "discardPreparationLoss")}</DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button autoFocus onClick={() => setDiscardOpen(false)}>{tt("keepEditing")}</Button>
          <Button color="error" variant="contained" disabled={busy || !view} onClick={() => {
            setDiscardOpen(false); setDetailsOpen(false);
            void project.discard(leaveFor);
          }}>{tt("confirmDiscardDraft")}</Button>
        </DialogActions>
      </Dialog>
      <Box role="tabpanel" id="research-region-data" aria-labelledby="research-tab-data" onKeyDown={edits.onKeyDown} hidden={task !== "data"}>
      <Box sx={{ display: "grid", gap: 1.5, alignItems: "start", gridTemplateColumns: "minmax(0,1fr)", "@media (min-width:900px)": { gridTemplateColumns: "minmax(300px,372px) minmax(0,1fr)" } }}>
      {active && task === "data" && <Box component="fieldset" disabled={busy}
        // With a scroll of its own it has to be reached by the keys, also while its controls are disabled.
        tabIndex={0} aria-label={text("Data table and files", "数据表与文件")}
        sx={{ m: 0, p: 0, border: 0, minWidth: 0, "@media (min-width:900px)": { ...ownScroll, height: COLUMN_HEIGHT } }}>
        <ResearchTablePanel project={project} workbook={workbook} details={details} figure={figure} trace={trace} onLeave={(revision) => { setLeaveFor(revision); setDiscardOpen(true); }}
          onSteps={() => { details.change({ expandedSections: { ...details.form.expandedSections, preparation: true } }); setDetailsOpen(true); }} />
      </Box>}
      {active && task === "data" && chartTableEntry && <Stack spacing={1} sx={{ minWidth: 0 }}><Paper variant="outlined" sx={{ p: 2, minWidth: 0 }}>
        {table.tableType === "contingency" ? <ResearchCountChart key={projectId} projectId={projectId} cells={table.cells} struck={struck} disabled={busy}
          fisher={fisher} onFisher={setFisher}
          onCaptured={() => setChartGeneration((value) => value + 1)} />
          : <ResearchSurvivalChart key={projectId} projectId={projectId} cells={table.cells} struck={struck} disabled={busy}
            onCaptured={() => setChartGeneration((value) => value + 1)} />}
      </Paper><TableChartTypes table={table.tableType} /></Stack>}
      {openedTasks.has("data") && view && <Box hidden={chartTableEntry} sx={{ minWidth: 0 }}>
        <ResearchChartWorkspace active={active && task === "data" && !chartTableEntry} refreshKey={reuseGeneration} projectId={projectId} editor={editor}
          revisionId={appliedChartTable ? null : view.revisionId} table={draftTable} values={chartValues} saveTable={project.saveTable}
          place={entry} onNameColumn={(role) => { if (!firstRoles.has(role)) details.change({ expandedSections: { ...details.form.expandedSections, metadata: true } }); details.lookFor(role); }}
          // Files say what their columns hold as soon as it is named, also before they are applied.
          mapping={entry === "files" ? project.plan.mapping : (view.data?.plan as PreparationPlan | undefined)?.mapping} groups={otherData ? none : chartGroups} levels={otherData ? none : chartLevels} times={otherData ? none : view.data?.times} fitGroupCount={otherData ? undefined : fitGroupCount}
          onPairRows={entry === "table" && table.tableType === "column" && groupColumns(table)?.map(({ columns }) => columns.length).join() === "1,1" ? project.pairRows : undefined}
          // While another revision takes over, a chart of the one before would be refused as out of date.
          pending={(waits && !draftTable) || (busy && operation !== "computing")} unapplied={entry === "files" && waits} loading={entry === "files" && busy} onApply={() => void project.applyFiles()} restored={project.restored}
          trace={entry === "table" ? trace : undefined} onColumns={tellTable} onChart={setSavedChart} onReadTable={project.readTableAs} onSaved={() => setChartGeneration((value) => value + 1)} />
      </Box>}
      </Box>
      </Box>
      </>}
      <Box role="tabpanel" id="research-region-figures" aria-labelledby="research-tab-figures" hidden={task !== "figures"}>
      {openedTasks.has("figures") && view?.supported && <ResearchFigureWorkspace active={active && task === "figures"} projectId={projectId} currentRevision={view.revisionId}
        saveData={draftTable && !busy ? project.saveTable : undefined} onSelectAnalysis={() => selectTask("data")} refreshKey={chartGeneration} onSaved={() => setFigureGeneration((n) => n + 1)} />}
      </Box>
      <Box role="tabpanel" id="research-region-outputs" aria-labelledby="research-tab-outputs" hidden={task !== "outputs"}>
      {openedTasks.has("outputs") && view?.supported && <ResearchReuseWorkspace projectId={projectId} revision={view.revisionId}
        pending={busy || waits} refreshKey={figureGeneration} onApplied={async () => {
          await project.accept(await researchApi.get(projectId)); setReuseGeneration((n) => n + 1); setChartGeneration((n) => n + 1);
          setFigureGeneration((n) => n + 1);
        }} />}
      </Box>
    </Stack>
  );
}
