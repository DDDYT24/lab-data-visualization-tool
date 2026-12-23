"use client";

import {
  Alert, Box, Button, Chip, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Drawer, Paper, Stack, Tab, Tabs, Typography,
} from "@mui/material";
import { useTranslations } from "next-intl";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useState, type ComponentProps } from "react";

import { useInterfaceMode } from "@/components/layout/interface-mode";
import { fittedGroupCount, type PreparationPlan } from "@/domain/research-preparation";
import { researchApi } from "@/lib/api/research-api";
import { rememberResearchNavigation, researchTaskFromQuery, type ResearchTask } from "@/lib/research-navigation";

import { FigureStatus } from "./figure-status";
import type { FigureWorkspaceState } from "./figure-workspace-state";
import { OverviewProjectContents } from "./overview-project-contents";
import { ownScroll } from "./own-scroll";
import { ResearchCountChart } from "./research-count-chart";
import { ResearchProjectList } from "./research-project-list";
import { ResearchQuality } from "./research-quality";
import { ResearchRevisions } from "./research-revisions";
import { ResearchSurvivalChart } from "./research-survival-chart";
import { ResearchTablePanel } from "./research-table-panel";
import { useWording } from "./research-words";
import { columnNumbersStore } from "./table-foot";
import { EditHistoryButtons } from "./use-edit-history";
import { useRefusalText } from "./use-refusal-text";
import { useResearchDetails } from "./use-research-details";
import { useResearchProject } from "./use-research-project";

const ResearchChartWorkspace = dynamic(() => import("./research-chart-workspace").then((module) => module.ResearchChartWorkspace));
const ResearchReuseWorkspace = dynamic(() => import("./research-reuse-workspace").then((module) => module.ResearchReuseWorkspace));
const ResearchFigureWorkspace = dynamic(() => import("./research-figure-workspace").then((module) => module.ResearchFigureWorkspace));

/** The screen of a project: its table, its chart, its figures and its outputs. */
export function ResearchWorkspace({ projectId, active = true, initialTask = "data", onFigureStateChange, onTaskChange }: { projectId: string; active?: boolean; initialTask?: ResearchTask; onFigureStateChange?: (state: FigureWorkspaceState) => void; onTaskChange?: (task: ResearchTask) => void }) {
  const overview = useInterfaceMode().mode === "overview";
  const text = useWording();
  const tt = useTranslations("researchTable");
  const refusalText = useRefusalText();
  const [task, setTask] = useState<ResearchTask>(initialTask);
  const [openedTasks, setOpenedTasks] = useState<Set<string>>(() => new Set([initialTask]));
  const [discardOpen, setDiscardOpen] = useState(false);
  // Where to go once the draft is discarded; null stays with what is open.
  const [leaveFor, setLeaveFor] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [projectsOpen, setProjectsOpen] = useState(false);
  const [projectsCollapsed, setProjectsCollapsed] = useState(false);
  const [figureState, setFigureState] = useState<FigureWorkspaceState | null>(null);
  const [chartGeneration, setChartGeneration] = useState(0);
  const [figureGeneration, setFigureGeneration] = useState(0);
  const [reuseGeneration, setReuseGeneration] = useState(0);
  const details = useResearchDetails(projectId);
  const kept = { task, openedTasks: [...openedTasks], ...details.form, detailsOpen, projectsOpen, projectsCollapsed };
  const project = useResearchProject({
    projectId, editing: active && task === "data", kept,
    onRestore(draft, view, run) {
      // Recreate the active editor first. Other drafts remain in DesktopSession
      // and hydrate when their tab is opened, without replaying hidden queries.
      const restored = researchTaskFromQuery(draft.task);
      setTask(restored); setOpenedTasks(new Set([restored]));
      setDetailsOpen(draft.detailsOpen); setProjectsOpen(draft.projectsOpen); setProjectsCollapsed(draft.projectsCollapsed);
      details.restore(draft, view, run);
    },
    onPreview: () => selectTask("quality"), onAccept: details.reset,
  });
  const { view, preview, data, entry, table, struck, parked, chartTableEntry, draftTable, dirty, busy, operation, error, previewRunning, cancelled, edits, editor } = project;

  useEffect(() => { onTaskChange?.(task); }, [task, onTaskChange]);
  useEffect(() => { if (figureState) onFigureStateChange?.(figureState); }, [figureState, onFigureStateChange]);

  function selectTask(value: ResearchTask) {
    setOpenedTasks((old) => new Set(old).add(value));
    setTask(value);
    rememberResearchNavigation(true, value);
  }

  // Kept out of the state here, so that a drawing does not render this whole screen again.
  const [columnNumbers] = useState(columnNumbersStore);
  // A saved chart names the columns of the grid as the revision's plan does; the revision's own are those after its steps.
  const gridColumns = useMemo(() => {
    const read = (view?.data?.plan as PreparationPlan | undefined)?.steps[0];
    if (read?.kind !== "table_to_long") return undefined;
    const { rowField, blocks } = read as { rowField?: string | null; blocks: { columns: string[] }[] };
    return [...(rowField ? [rowField] : []), ...blocks.flatMap(({ columns }) => columns)];
  }, [view]);
  const showColumnNumbers = useCallback<NonNullable<ComponentProps<typeof ResearchChartWorkspace>["onColumns"]>>((found) => {
    const names = found?.columns ?? gridColumns;
    columnNumbers.setState(found && names ? { current: found.current, numbers: new Map(found.numbers.map((item) => [names.indexOf(item.column), item])) } : null, true);
  }, [columnNumbers, gridColumns]);
  // The applied revision's groups, offered where a chart's test or normalisation names one.
  const chartGroups = useMemo(() => view?.data?.groups ?? [...new Set([...(view?.data?.samples ?? []), ...(view?.data?.observations ?? [])]
    .map((item) => item.group).filter((group): group is string => group !== null))], [view]);
  const chartLevels = useMemo(() => [...new Set(view?.data?.levels ?? [...(view?.data?.samples ?? []), ...(view?.data?.observations ?? [])]
    .map((item) => item.factorB).filter((level): level is string => !!level))]
    .sort(new Intl.Collator(undefined, { numeric: true }).compare), [view]);
  const applied = view?.data;
  const fitGroupCount = applied && !applied.previewSampled
    ? fittedGroupCount(applied.observations)
    : undefined;

  const survivalEntry = entry === "table" && table.tableType === "survival";
  const appliedChartTable = (view?.data?.plan as PreparationPlan | undefined)?.steps[0]?.kind === "chart_table";
  // What the chart is drawn from, counted as the user would: each value of the grid, or of the revision.
  const chartValues = draftTable ? draftTable.cells.slice(1).flat().filter((cell) => cell.trim()).length : view?.data?.summary.observations ?? 0;
  const projectsButton = <Button aria-expanded={projectsOpen} onClick={() => setProjectsOpen(true)} sx={{ alignSelf: "flex-start", ...(task !== "data" && { "@media (min-width:1400px)": { display: "none" } }) }}>{overview ? text("Project contents", "项目内容") : text("Project list", "项目列表")}</Button>;
  return (
    <Stack spacing={2} data-testid="research-workspace" sx={{ minWidth: 0, "& .MuiButton-root": { minHeight: 44 }, "@media (prefers-reduced-motion: reduce)": { "& *, & *::before, & *::after": { transition: "none !important", animation: "none !important" } } }}>
      <Paper variant="outlined" sx={{ position: "sticky", top: 0, zIndex: 2, bgcolor: "background.paper", ...(overview && { borderRadius: 0, borderWidth: "0 0 1px" }) }}>
        <Typography component={overview ? "h2" : "h1"} variant="h5" sx={{ position: "absolute", width: "1px", height: "1px", m: "-1px", p: 0, overflow: "hidden", clipPath: "inset(50%)", whiteSpace: "nowrap" }}>{text("Research workspace", "研究工作台")}</Typography>
        <Tabs value={task} onChange={(_, value: ResearchTask) => selectTask(value)} variant="scrollable" scrollButtons="auto" aria-label={text("Research tasks", "研究任务")} sx={overview ? { "& .MuiTabs-list": { justifyContent: { sm: "center" } } } : undefined}>
          {[["data", "Data and chart", "数据与图"], ["quality", "Quality", "质量"], ["figures", "Figures", "图表"], ["outputs", "Outputs", "输出"]].map(([id,en,cn]) =>
            <Tab key={id} value={id} id={`research-tab-${id}`} aria-controls={`research-region-${id}`} label={text(en,cn)} />)}
        </Tabs>
        {overview && task === "figures" && figureState && <Box data-testid="figure-status-sticky" sx={{ px: 1.5, pb: 1 }}><FigureStatus state={figureState} compact /></Box>}
      </Paper>
      {/* The overview's figures hide the row below, which holds this button otherwise. */}
      {((overview && task === "figures") || (view && !view.supported)) && projectsButton}
      <Drawer slotProps={{ paper: { role: "dialog", "aria-label": text("Project contents", "项目内容"), "aria-modal": true } }} open={projectsOpen} onClose={() => setProjectsOpen(false)}>
        <Stack spacing={2} sx={{ width: 280, p: 2 }}>
          <Button onClick={() => setProjectsOpen(false)}>{text("Return to active task", "返回当前任务")}</Button>
          {overview ? <OverviewProjectContents data={data ?? null} revisionId={view?.revisionId ?? null} preview={Boolean(preview)} figureState={figureState} onSelectTask={(next) => { selectTask(next); setProjectsOpen(false); }} /> : <ResearchProjectList projectId={projectId} />}
        </Stack>
      </Drawer>
      <Box sx={{ display: "grid", gridTemplateColumns: "minmax(0,1fr)", gap: 2, alignItems: "start", ...(task !== "data" && { "@media (min-width:1400px)": { gridTemplateColumns: `${projectsCollapsed ? "64px" : overview ? "220px" : "180px"} minmax(0,1fr)` } }) }}>
        <Paper component="aside" variant="outlined" aria-label={overview ? text("Project contents", "项目内容") : text("Project list", "项目列表")} sx={{ p: 1, position: "sticky", top: overview ? 104 : 56, display: "none", ...(task !== "data" && { "@media (min-width:1400px)": { display: "block" } }) }}>
          <Button aria-expanded={!projectsCollapsed} onClick={() => setProjectsCollapsed(!projectsCollapsed)}>{projectsCollapsed ? text("Open", "展开") : text("Collapse", "收起")}</Button>
          {!projectsCollapsed && (overview ? <OverviewProjectContents data={data ?? null} revisionId={view?.revisionId ?? null} preview={Boolean(preview)} figureState={figureState} onSelectTask={selectTask} /> : <ResearchProjectList projectId={projectId} />)}
        </Paper>
        <Stack spacing={2} sx={{ minWidth: 0 }}>
      {!!error && <Alert severity="error" action={
        <Button onClick={() => void project.reload()}>
          {text("Reload saved status", "刷新已保存状态")}
        </Button>
      }>{refusalText(error)}</Alert>}
      {view && !view.supported ? <Alert severity="info">
        {text("Research preparation currently requires the local SQLite profile.", "研究数据准备目前适用于本地 SQLite 版本。")}
      </Alert> : <>
      <Box hidden={overview && task === "figures"}>
      <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1, alignItems: "center" }}>
        {projectsButton}
        <Chip role="status" label={cancelled ? text("Preview cancelled — draft retained", "已取消预览：已保留草稿") : error ? text("Save or computation failed — draft retained", "保存或计算失败：已保留草稿") : busy ? operation === "saving" ? text("Saving locally…", "正在保存到本地…") : operation === "computing" ? text("Computing…", "正在计算…") : text("Loading…", "正在加载…") : preview ? text("Preview — not applied", "预览：尚未应用")
          : dirty ? chartTableEntry ? tt(survivalEntry ? "survivalDraft" : "countDraft")
            : entry === "table" ? tt("tableDraft") : text("Changes need preview", "修改后请重新预览") : text("Saved state", "已保存状态")} />
        {view?.revisionId && <Chip label={text("Revision ", "版本 ") + view.revisionId.slice(0, 8)} />}
        {task === "data" && <Box onKeyDown={edits.onKeyDown}><EditHistoryButtons compact history={edits} disabled={busy} /></Box>}
        <Button onClick={() => setDetailsOpen(true)}>{text("Save and computation details", "保存与计算详情")}</Button>
        {previewRunning && <Button onClick={project.cancelPreview}>{text("Cancel preparation preview", "取消数据准备预览")}</Button>}
        {(dirty || preview) && <Button disabled={busy || !view} onClick={() => { setLeaveFor(null); setDiscardOpen(true); }}>
          {tt("discardDraftButton")}
        </Button>}
      </Stack>
      <Drawer anchor="right" open={detailsOpen} onClose={() => setDetailsOpen(false)}>
        <Stack spacing={2} sx={{ width: "min(360px, 90vw)", p: 2, overflowWrap: "anywhere" }}>
          <Button onClick={() => setDetailsOpen(false)}>{text("Return to active task", "返回当前任务")}</Button>
          {detailsOpen && <ResearchRevisions project={project} />}
        </Stack>
      </Drawer>
      {cancelled && <Typography variant="caption">{text("No data revision was applied. Server processing may finish its discarded preview.", "未应用数据版本。服务端可能继续完成已放弃的预览计算。")}</Typography>}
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
            setDiscardOpen(false);
            void project.discard(leaveFor);
          }}>{tt("confirmDiscardDraft")}</Button>
        </DialogActions>
      </Dialog>
      </Box>
      <Box role="tabpanel" id="research-region-data" aria-labelledby="research-tab-data" onKeyDown={edits.onKeyDown} hidden={task !== "data"}>
      <Box sx={{ display: "grid", gap: 2, alignItems: "start", gridTemplateColumns: "minmax(0,1fr)", "@media (min-width:900px)": { gridTemplateColumns: "minmax(300px,376px) minmax(0,1fr)" } }}>
      {active && task === "data" && <Box component="fieldset" disabled={busy}
        // With a scroll of its own it has to be reached by the keys, also while its controls are disabled.
        tabIndex={0} aria-label={text("Data table and preparation", "数据表与准备")}
        sx={{ m: 0, p: 0, border: 0, minWidth: 0, "@media (min-width:900px)": ownScroll }}>
        <ResearchTablePanel project={project} details={details} columnNumbers={columnNumbers} onLeave={(revision) => { setLeaveFor(revision); setDiscardOpen(true); }} />
      </Box>}
      {active && task === "data" && chartTableEntry && <Paper variant="outlined" sx={{ p: 2, minWidth: 0 }}>
        {table.tableType === "contingency" ? <ResearchCountChart key={projectId} projectId={projectId} cells={table.cells} struck={struck} disabled={busy}
          onCaptured={() => setChartGeneration((value) => value + 1)} />
          : <ResearchSurvivalChart key={projectId} projectId={projectId} cells={table.cells} struck={struck} disabled={busy} />}
      </Paper>}
      {openedTasks.has("data") && view && <Box hidden={chartTableEntry} sx={{ minWidth: 0 }}>
        <ResearchChartWorkspace active={active && task === "data" && !chartTableEntry} refreshKey={reuseGeneration} projectId={projectId} editor={editor}
          revisionId={appliedChartTable ? null : view.revisionId} table={draftTable} values={chartValues} saveTable={project.saveTable}
          mapping={(view.data?.plan as PreparationPlan | undefined)?.mapping} groups={chartGroups} levels={chartLevels} fitGroupCount={fitGroupCount}
          // While another revision takes over, a chart of the one before would be refused as out of date.
          pending={((dirty || preview !== null) && !draftTable) || (busy && operation !== "computing")} unapplied={entry === "files" && (dirty || preview !== null)}
          onColumns={showColumnNumbers} onSaved={() => setChartGeneration((value) => value + 1)} />
      </Box>}
      </Box>
      </Box>
      <Box role="tabpanel" id="research-region-quality" aria-labelledby="research-tab-quality" hidden={task !== "quality"}>
        <ResearchQuality project={project} details={details} active={active && task === "quality"} onReview={() => selectTask("data")} />
      </Box>
      </>}
      <Box role="tabpanel" id="research-region-figures" aria-labelledby="research-tab-figures" hidden={task !== "figures"}>
      {openedTasks.has("figures") && view?.supported && <ResearchFigureWorkspace active={active && task === "figures"} projectId={projectId} currentRevision={view.revisionId}
        onStateChange={setFigureState} onSelectAnalysis={() => selectTask("data")} refreshKey={chartGeneration} onSaved={() => setFigureGeneration((n) => n + 1)} />}
      </Box>
      <Box role="tabpanel" id="research-region-outputs" aria-labelledby="research-tab-outputs" hidden={task !== "outputs"}>
      {openedTasks.has("outputs") && view?.supported && <ResearchReuseWorkspace projectId={projectId} revision={view.revisionId}
        pending={busy || dirty || preview !== null} refreshKey={figureGeneration} onApplied={async () => {
          await project.accept(await researchApi.get(projectId)); setReuseGeneration((n) => n + 1); setChartGeneration((n) => n + 1);
          setFigureGeneration((n) => n + 1);
        }} />}
      </Box>
        </Stack>
      </Box>
    </Stack>
  );
}
