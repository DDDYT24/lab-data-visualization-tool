"use client";

import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Autocomplete, Box, Button,
  Chip, Dialog, DialogActions, DialogContent, DialogContentText, DialogTitle, Drawer, MenuItem,
  Paper, Stack, Table, TableBody, TableCell, TableContainer, TableHead,
  TableRow, Tabs, Tab, TextField, ToggleButton, ToggleButtonGroup, Typography,
} from "@mui/material";
import { useLocale, useTranslations } from "next-intl";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState, type ComponentProps } from "react";
import { fittedGroupCount, PASTED_TABLE, shownUnit, sourceCell, unspecifiedUnit, type PreparationPlan, type PrismTable, type ResearchPage, type ResearchPreview, type ResearchTable, type ResearchView } from "@/domain/research-preparation";
import { researchApi } from "@/lib/api/research-api";

import { rememberResearchNavigation, researchTaskFromQuery, type ResearchTask } from "@/lib/research-navigation";
import { forgetHandoff, handedOver, updateHandoff } from "@/lib/handoff";
import { ResearchProjectList } from "./research-project-list";
import { FigureStatus } from "./figure-status";
import type { FigureWorkspaceState } from "./figure-workspace-state";
import { OverviewProjectContents } from "./overview-project-contents";
import { useInterfaceMode } from "@/components/layout/interface-mode";
import { startOf, useWorkspaceStore } from "./workspace-store";
import { desktopDraftValue, useDesktopDraft } from "./desktop-session";
import { useRefusalText } from "./use-refusal-text";
import { ResearchPrismImport } from "./research-prism-import";
import { RESEARCH_FILES, useWorkbooks } from "./use-workbooks";
import { EditHistoryButtons, useEditHistory } from "./use-edit-history";
import { newChartSettings, storedChartSettings, type ChartSettings } from "@/domain/chart-settings";
import { joinEdits, MAX_HISTORY, sameValue, stackSize } from "@/domain/edit-history";
import { patchTable, rebaseSteps, tablePatch, type TablePatch } from "@/domain/table-patch";
import { letter, newTableDraft, orNone, strikes, struckCells, tableHasValues, type TableDraft } from "@/domain/table-draft";
import { ResearchTableEntry } from "./research-table-entry";
import { ownScroll } from "./own-scroll";
import type { DraftTable } from "./research-chart-workspace";
import { chartEditor } from "./chart-editor";
import { columnNumbersStore } from "./table-foot";
import { ResearchCountChart } from "./research-count-chart";
import { ResearchSurvivalChart } from "./research-survival-chart";

const SourceDataTools = dynamic(() => import("./source-data-tools").then((module) => module.SourceDataTools));

const ResearchChartWorkspace = dynamic(() => import("./research-chart-workspace").then((module) => module.ResearchChartWorkspace));
const ResearchReuseWorkspace = dynamic(() => import("./research-reuse-workspace").then((module) => module.ResearchReuseWorkspace));
const ResearchFigureWorkspace = dynamic(() => import("./research-figure-workspace").then((module) => module.ResearchFigureWorkspace));

const emptyPlan: PreparationPlan = {
  mapping: { value: "", defaultUnit: "unspecified" }, steps: [], exclusions: [],
  analysisUnit: "observation", validatePairs: false, pairTimes: [],
};
const roles = [
  ["value", "Measurement value", "测量值"], ["sample", "Sample ID", "样本编号"],
  ["experimentalUnit", "Independent experimental unit", "独立实验单位"],
  ["technicalRepeat", "Technical repeat", "技术重复编号"], ["unit", "Unit column", "单位列"],
  ["state", "Measurement state", "测量状态"], ["group", "Group", "分组"],
  ["parentSample", "Parent sample", "母样本编号"], ["time", "Time point", "时间点"],
  ["batch", "Batch", "批次"], ["pair", "Pair key", "配对键"], ["limit", "Limit value", "检出／定量限"],
  ["reported", "Reported text", "原始报告文本"], ["measurementType", "Measurement type", "测量类型"],
  ["role", "Sample / blank / standard / control", "样本／空白／标准／对照"],
  ["notes", "Notes", "实验备注"], ["recordLink", "Local record reference", "本地实验记录引用"],
] as const;
// Roles added in V2.5, worded from the messages.
const newRoles = [["factorB", "roleFactorB"], ["x", "roleX"]] as const;
const states: Record<string, [string, string]> = {
  observed: ["Observed", "已测得"], missing: ["Missing", "缺失"],
  not_measured: ["Not measured", "未测量"], failed: ["Failed", "测量失败"],
  below_detection: ["Below detection", "低于检出限"],
  below_quantification: ["Below quantification", "低于定量限"],
  out_of_range: ["Out of range", "超量程"], saturated: ["Saturated", "饱和"],
};
const PRISM_FILE = /\.(pzfx|pzf|prism)$/i;
const splitLines = (value: string) => value.split("\n").map((part) => part.trim()).filter(Boolean);
// The type matters too: in a grouped or XY table the first column holds no observations.
const sameTable = (a: TableDraft, b: TableDraft) => a.tableType === b.tableType && tablePatch({ cells: a.cells }, { cells: b.cells }) === null;
const tablePlan: PreparationPlan = { ...emptyPlan, analysisUnit: "experimental_unit" };
const isGridStep = (step: Record<string, unknown>) => step.kind === "table_to_long" || step.kind === "chart_table";

/** What a table is prepared with, beside its cells. */
type Around = {
  entry: "files" | "table"; parked: { plan: PreparationPlan; files: File[] } | null;
  files: File[]; plan: PreparationPlan;
};
/** The table and the settings of its chart, which one history holds. */
type WorkState = { table: TableDraft; around: Around; settings: ChartSettings };
/** Null for what the step leaves; the steps of a desktop draft of 2.6 or before have no `settings`. */
type WorkStep = { cells: TablePatch | null; around: Around | null; settings?: ChartSettings | null };

/** The table a revision was pasted or typed from; null for one made from files. */
async function savedTableOf(projectId: string, view: ResearchView, beside: string | null = null): Promise<TableDraft | null> {
  const sources = view.data?.sources ?? [];
  if (!beside && (!view.revisionId || sources.length !== 1 || sources[0].name !== PASTED_TABLE)) return null;
  const { table } = await researchApi.savedTable(projectId, beside ?? view.revisionId!);
  return table && { ...table, struck: table.struck && strikes(table.cells, table.struck) };
}

export function ResearchWorkspace({ projectId, active = true, initialTask = "data", onFigureStateChange, onTaskChange }: { projectId: string; active?: boolean; initialTask?: ResearchTask; onFigureStateChange?: (state: FigureWorkspaceState) => void; onTaskChange?: (task: ResearchTask) => void }) {
  const zh = useLocale().startsWith("zh");
  const overview = useInterfaceMode().mode === "overview";
  const importedFile = useWorkspaceStore((state) => state.selectedFile?.sourceFile);
  const text = (en: string, cn: string) => zh ? cn : en;
  const previewAbort = useRef<AbortController | null>(null);
  const [previewRunning, setPreviewRunning] = useState(false);
  const [cancelled, setCancelled] = useState(false);
  const [discardOpen, setDiscardOpen] = useState(false);
  // Where to go once the draft is discarded; null stays with what is open.
  const [leaveFor, setLeaveFor] = useState<string | null>(null);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [operation, setOperation] = useState<"loading" | "computing" | "saving">("loading");
  const [projectsOpen, setProjectsOpen] = useState(false);
  const [projectsCollapsed, setProjectsCollapsed] = useState(false);
  const [figureState, setFigureState] = useState<FigureWorkspaceState | null>(null);
  const [task, setTask] = useState<ResearchTask>(initialTask);
  const [expandedSections, setExpandedSections] = useState<Record<string, boolean>>({});
  const [openedTasks, setOpenedTasks] = useState<Set<string>>(() => new Set([initialTask]));
  const [rawValues, setRawValues] = useState(false);
  const [rowSearch, setRowSearch] = useState("");
  const [chartGeneration, setChartGeneration] = useState(0);
  const [figureGeneration, setFigureGeneration] = useState(0);
  const [reuseGeneration, setReuseGeneration] = useState(0);
  const [view, setView] = useState<ResearchView | null>(null);
  // The counts or survival table in the grid that is kept beside the current data.
  const [beside, setBeside] = useState<string | null>(null);
  const [preview, setPreview] = useState<ResearchPreview | null>(null);
  const [plan, setPlan] = useState<PreparationPlan>(emptyPlan);
  const [files, setFiles] = useState<File[]>([]);
  const workbooks = useWorkbooks(projectId);
  const [columns, setColumns] = useState<string[]>([]);
  const [sourceRows, setSourceRows] = useState<number | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const refusalText = useRefusalText();
  const tt = useTranslations("researchTable");
  const [entry, setEntry] = useState<"files" | "table">("files");
  const [table, setTable] = useState<TableDraft>(() => newTableDraft(tt));
  // One list for one table, so a chart knows whether it was drawn without these values.
  const struck = useMemo(() => {
    const cells = struckCells(table).map(({ row, column }) => [row, column]);
    return cells.length ? cells : undefined;
  }, [table]);
  const [tableProblem, setTableProblem] = useState<ResearchTable["refusal"]>(null);
  const [tableNotice, setTableNotice] = useState<ResearchTable["notice"]>();
  // What the home screen was given: a Prism file still to be read, or the cells pasted there.
  const [offeredPrism, setOfferedPrism] = useState<File>();
  const [pasted, setPasted] = useState<string[][]>();
  const [exclusionsDropped, setExclusionsDropped] = useState(0);
  // The observations listed are not of the table in the grid, so none can be excluded there.
  const [excludeRefused, setExcludeRefused] = useState(false);
  // What the draft holds when nothing in it waits to be applied.
  const [lastApplied, setLastApplied] = useState<{ entry: "files" | "table"; table: TableDraft | null; plan: PreparationPlan }>({ entry: "files", table: null, plan: emptyPlan });
  // What was opened from Prism, told while the table still is that one.
  const [prismOpened, setPrismOpened] = useState<{ origin: TableDraft["origin"]; notes: PrismTable["notes"] } | null>(null);
  // The plan and files of the entry not shown, kept while the user tries the other.
  const [parked, setParked] = useState<{ plan: PreparationPlan; files: File[] } | null>(null);
  const [dirty, setDirty] = useState(false);
  const [kind, setKind] = useState("filter");
  const [field, setField] = useState("");
  const [values, setValues] = useState("");
  const [nameField, setNameField] = useState("measurement");
  const [valueField, setValueField] = useState("reading");
  const [targetUnit, setTargetUnit] = useState("V");
  const [selected, setSelected] = useState("");
  const [reason, setReason] = useState("");
  const [pages, setPages] = useState<Partial<Record<"samples" | "observations", ResearchPage & { key: string }>>>({});
  const [pageOffsets, setPageOffsets] = useState<Partial<Record<"samples" | "observations", number>>>({});
  // Opening a Prism file also replaces what surrounds the table, so its step holds that too.
  const around: Around = { entry, parked, files, plan };
  const [settings, setSettings] = useState<ChartSettings>(newChartSettings);
  const work: WorkState = { table, around, settings };
  const chartTableEntry = entry === "table" && (table.tableType === "contingency" || table.tableType === "survival");
  const edits = useEditHistory({
    value: work, active: active && task === "data" && !busy,
    restore(next) {
      if (next.table !== table || next.around !== around) showTable(next);
      setSettings(next.settings);
    },
    // The files entry shows no table, so of its steps only the opening of a Prism file leads to or from it.
    reaches: (step: WorkStep) => entry === "table" || step.around !== null || step.cells === null,
    diff(from: WorkState, to: WorkState): WorkStep | null {
      const cells = tablePatch(from.table, to.table);
      const surroundings = (Object.keys(to.around) as (keyof Around)[]).some((key) => from.around[key] !== to.around[key]) ? to.around : null;
      const chosen = sameValue(from.settings, to.settings) ? null : to.settings;
      return cells || surroundings || chosen ? { cells, around: surroundings, settings: chosen } : null;
    },
    apply: (from, step: WorkStep) => ({
      table: step.cells ? patchTable(from.table, step.cells) : from.table, around: step.around ?? from.around,
      // A step from a desktop draft can hold the settings of an older version.
      settings: step.settings ? storedChartSettings(step.settings) : from.settings,
    }),
  });
  const editor = chartEditor({ state: work, setSettings, edits, step: (next): WorkStep => ({ cells: null, around: null, settings: next }) });
  useDesktopDraft(`research:${projectId}`, projectId, { research: view?.revisionId ?? null }, {
    task, expandedSections, openedTasks: [...openedTasks], rawValues, rowSearch, plan, files, columns, sourceRows,
    // A preview is not restored, so what it showed needs one again and is not saved.
    entry, table, beside, parked, dirty: dirty || preview !== null, kind,
    // One step over the limit (a whole table replaced) stays in memory only: a checkpoint holds 16 MB.
    history: stackSize(edits.stack) > MAX_HISTORY ? null : edits.stack,
    field, values, nameField, valueField, targetUnit, selected, reason, detailsOpen, projectsOpen, projectsCollapsed, pageOffsets,
  }, draft => {
    // Recreate the active editor first. Other drafts remain in DesktopSession
    // and hydrate when their tab is opened, without replaying hidden queries.
    const restored = researchTaskFromQuery(draft.task);
    setTask(restored); setOpenedTasks(new Set([restored])); setExpandedSections(draft.expandedSections);
    setRawValues(draft.rawValues); setRowSearch(draft.rowSearch); setPlan(draft.plan); setFiles(draft.files);
    setColumns(draft.columns); setSourceRows(draft.sourceRows); setDirty(draft.dirty); setKind(draft.kind);
    // Drafts saved before tables existed have none.
    setEntry(draft.entry ?? "files"); if (draft.table) setTable(draft.table);
    // Drafts saved before 2.7 name their exclusions by id only: they are placed when the saved
    // table has the same ones. Their undo steps do not say where a paste left an exclusion.
    const older = (draft as { keptExclusions?: unknown }).keptExclusions ? (draft.entry === "table" ? draft.plan : draft.parked?.plan)?.exclusions : undefined;
    if (older?.length && draft.table) {
      if (sameTable(draft.table, table) && sameValue(older, plan.exclusions)) setTable({ ...draft.table, excluded: table.excluded });
      else setExclusionsDropped(Math.max(0, older.length - struckCells(draft.table).length));
    }
    if (draft.beside) {
      setBeside(draft.beside);
      if (!draft.dirty) setLastApplied({ entry: "table", table: draft.table, plan: draft.plan });
    }
    setParked(draft.parked ?? null);
    // The chart may have brought its own steps of an older draft before this.
    if (draft.history && !older?.length) edits.load((now) => joinEdits(draft.history!, now));
    setField(draft.field); setValues(draft.values); setNameField(draft.nameField); setValueField(draft.valueField);
    setTargetUnit(draft.targetUnit); setSelected(draft.selected); setReason(draft.reason); setDetailsOpen(draft.detailsOpen);
    setProjectsOpen(draft.projectsOpen); setProjectsCollapsed(draft.projectsCollapsed);
    setPreview(null); setPages({}); // Old preview capabilities are never restored.
    const offsets = draft.pageOffsets ?? {};
    setPageOffsets(offsets);
    const revision = view?.revisionId;
    const kinds = (["samples", "observations"] as const).filter(kind => Number.isInteger(offsets[kind]) && offsets[kind]! > 0 && offsets[kind]! < 100000);
    if (revision && kinds.length) {
      setBusy(true);
      void Promise.all(kinds.map(async kind => [kind, { ...await researchApi.page(projectId, kind, offsets[kind]!, revision), key: revision }] as const))
        .then(entries => setPages(Object.fromEntries(entries)))
        .catch((cause: unknown) => setError(cause))
        .finally(() => setBusy(false));
    }
  }, !busy, busy || previewRunning);

  async function run(action: () => Promise<void>, phase: "loading" | "computing" | "saving" = "loading") {
    setOperation(phase);
    setBusy(true); setError(null);
    try { await action(); }
    catch (cause) { setError(cause); }
    finally { setBusy(false); }
  }
  function inspectSources(chosen: File[], otherRow = false) {
    if (!chosen.length) return;
    updateHandoff(projectId, { files: chosen });
    void run(async () => {
      const tables = await workbooks.asTables(chosen, otherRow);
      if (!tables) return;
      setPreview(null); setDirty(true);
      const inspected = await researchApi.inspect(projectId, tables);
      setFiles(tables); setColumns(inspected.columns); setSourceRows(inspected.rows);
    });
  }

  useEffect(() => {
    let active = true;
    let offered: File[] = [];
    Promise.all([researchApi.get(projectId), startOf(projectId)]).then(async ([result, start]) => {
      if (!active) return;
      setView(result);
      if (result.data) {
        setPlan(result.data.plan as PreparationPlan);
        setColumns(result.data.columns);
      }
      // A revision made from a table opens that table again, to be edited and applied.
      const saved = await savedTableOf(projectId, result);
      if (!active) return;
      if (saved) { setEntry("table"); setTable(saved); }
      // A desktop draft that was worked in already holds what was handed over.
      const draft = desktopDraftValue(`research:${projectId}`) as { dirty?: boolean } | undefined;
      const given = draft?.dirty ? undefined : handedOver(projectId);
      const kept = given && "table" in given ? given : null;
      // A project that began without a file opens on its table.
      const empty = !result.data && (start !== "file" || given !== undefined) && !(given && "files" in given);
      if (empty || kept) { setEntry("table"); setPlan(tablePlan); }
      setLastApplied({ entry: saved || empty ? "table" : "files", table: saved, plan: (result.data?.plan as PreparationPlan | undefined) ?? (empty ? tablePlan : emptyPlan) });
      if (given && "files" in given) {
        if (given.files.length === 1 && PRISM_FILE.test(given.files[0].name)) setOfferedPrism(given.files[0]);
        else offered = given.files;
      }
      else if (kept) {
        setTable(kept.table); setTableProblem(kept.refusal); setDirty(true);
        if (kept.pasted) setPasted(kept.table.cells);
      }
    }).catch((cause: unknown) => {
      if (active) setError(cause);
    }).finally(() => {
      if (!active) return;
      setBusy(false);
      inspectSources(offered);
    });
    return () => { active = false; previewAbort.current?.abort(); };
    // Asked once for a project: the language of the grid's words does not change that.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  useEffect(() => { onTaskChange?.(task); }, [task, onTaskChange]);
  useEffect(() => { if (figureState) onFigureStateChange?.(figureState); }, [figureState, onFigureStateChange]);

  function selectTask(value: ResearchTask) {
    setOpenedTasks((old) => new Set(old).add(value));
    setTask(value);
    rememberResearchNavigation(true, value);
  }

  function changeTable(next: TableDraft) {
    setCancelled(false);
    setTable(next); setPreview(null); setDirty(true); setTableProblem(null); setExclusionsDropped(0); setExcludeRefused(false);
    updateHandoff(projectId, { table: next, refusal: null, pasted: false });
  }
  /** Show what a step of the history leads to. */
  function showTable({ table: next, around: { entry: nextEntry, parked: nextParked, files: nextFiles, plan: nextPlan } }: Pick<WorkState, "table" | "around">) {
    changeTable(next);
    setEntry(nextEntry); setParked(nextParked); setFiles(nextFiles); setPlan(nextPlan);
    setDirty(!isApplied(nextEntry, next, nextFiles, nextPlan));
    setTableNotice(undefined);
  }
  /** Whether a draft is what was last applied, so it needs no preview. */
  function isApplied(nextEntry: Around["entry"], { cells, ...settings }: TableDraft, nextFiles: File[], nextPlan: PreparationPlan) {
    // A table's plan is written from its cells at preview, exclusions included.
    const planOf = (item: PreparationPlan) => (nextEntry === "table" ? { ...item, exclusions: null } : item);
    if (nextEntry !== lastApplied.entry || !sameValue(planOf(nextPlan), planOf(lastApplied.plan))) return false;
    // A table's file is written from its cells at preview.
    if (nextEntry === "files") return !nextFiles.length;
    if (!lastApplied.table) return false;
    const { cells: appliedCells, ...appliedSettings } = lastApplied.table;
    return tablePatch({ cells: appliedCells }, { cells }) === null && sameValue(settings, appliedSettings);
  }
  function chooseEntry(next: "files" | "table") {
    setEntry(next); setPreview(null); setTableProblem(null); setExclusionsDropped(0);
    // Each entry keeps its own plan and files: a table's plan reads the table's columns. A table
    // declares its units, so it is analysed by unit unless the user chooses otherwise (P13).
    const restored = parked ?? { plan: next === "table" ? tablePlan : emptyPlan, files: [] };
    setParked({ plan, files });
    setFiles(restored.files); edit(restored.plan);
  }
  function openPrism(file: string, opened: PrismTable) {
    const tableType = opened.tableType!;
    const next: TableDraft = {
      ...newTableDraft(tt), tableType, cells: opened.cells, batchLabel: opened.name.slice(0, 128),
      // Each row of a column table is a unit, unless a data set has several columns (a blank
      // header). Elsewhere Prism does not say what its replicates are.
      replicates: tableType === "column" && !opened.cells[0].includes("") ? "experimental_units" : "",
      struck: strikes(opened.cells, opened.struck), struckReason: tt("prismStruckReason"),
      origin: { file: file.slice(0, 255), table: opened.name.slice(0, 255) },
    };
    const state: WorkState = { settings, table: next, around: {
      ...around, ...(entry !== "table" && { entry: "table", parked: { plan, files }, files: parked?.files ?? [] }),
      // The steps of the table before are not this one's.
      plan: tablePlan,
    } };
    edits.record(state, { key: "prism" });
    showTable(state);
    setPrismOpened({ origin: next.origin, notes: opened.notes });
  }
  /** What the API reads beside the cells. A blank row header is named in the user's language. */
  const tableInput = useMemo(() => ({
    // A counts or survival table has no replicates; the choice is sent but not used.
    tableType: table.tableType, replicates: table.replicates || "experimental_units" as const, unit: table.unit, xUnit: table.xUnit,
    rowHeader: tt(table.tableType === "xy" ? "templateX" : table.tableType === "contingency" ? "templateOutcome" : "templateFactorB"),
    origin: table.origin, ...(struck && { struck, struckReason: table.struckReason ?? tt("prismStruckReason") }),
    ...(table.excluded && { excluded: table.excluded }),
  }), [table, struck, tt]);
  const batchLabel = table.batchLabel.trim() || tt("defaultBatch");
  const { analysisUnit } = plan;
  /** The table as edited since the revision, which the chart is drawn from; saving it gives the same numbers. */
  const draftTable = useMemo((): DraftTable | null => {
    if (entry !== "table" || !(dirty || preview) || !table.replicates || !tableHasValues(table.cells)) return null;
    const { tableType } = tableInput;
    if (tableType === "contingency" || tableType === "survival") return null;
    return { ...tableInput, tableType, cells: table.cells, steps: plan.steps.filter((step) => !isGridStep(step)), analysisUnit, batchLabel };
  }, [entry, dirty, preview, table, tableInput, plan.steps, analysisUnit, batchLabel]);

  /** The grid as a plan and a file to prepare; `source` is null when it cannot be read, which is then shown. */
  async function readTable() {
    const read = await researchApi.table(projectId, tableInput, table.cells);
    setTableProblem(read.refusal);
    setTableNotice(read.notice);
    let tidy: TableDraft | null = null, unplaced = 0;
    if (read.cells.length) {
      // Told once; then only those the API could place are left.
      const lost = new Set(read.exclusionNotice?.cells.map(String));
      const placed = table.excluded?.filter(({ row, column }) => !lost.has(String([row, column])));
      // A mark goes by the text of its cell, which the API may have tidied.
      const retold = struck && struckCells({ ...table, cells: read.cells }).length < struck.length && strikes(read.cells, struck);
      tidy = { ...table, cells: read.cells, ...(retold && { struck: retold }), ...(lost.size && { excluded: orNone(placed) }) };
      // Values a later step made have exclusions too, but no cell in the grid that could keep them.
      const saved = lastApplied.entry === "table" && lastApplied.table && sameValue(plan.exclusions, lastApplied.plan.exclusions) ? lastApplied.table : null;
      const cellless = saved ? plan.exclusions.length - (saved.excluded?.length ?? 0) - struckCells(saved).length : 0;
      unplaced = lost.size + Math.max(0, cellless);
    }
    const found = chartTableEntry ? read.source : read.table && "plan" in read.table ? read.table : null;
    if (!found) return { tidy, unplaced, source: null };
    const readPlan = found.plan as PreparationPlan;
    return { tidy, unplaced, source: {
      plan: chartTableEntry ? readPlan : {
        ...readPlan,
        // The user's own steps follow the table's step. Pairing needs pair and time columns,
        // which a table has not, so it stays off.
        steps: [...readPlan.steps, ...plan.steps.filter((step) => !isGridStep(step))],
        analysisUnit,
      },
      files: [new File([found.text], found.name, { type: "text/tab-separated-values" })],
    } };
  }
  /** The preview of a plan; null when the user cancelled it. */
  async function prepare(nextPlan: PreparationPlan, nextFiles: File[], batch?: string) {
    const controller = new AbortController(); previewAbort.current = controller;
    setPreviewRunning(true); setCancelled(false);
    try {
      const result = await researchApi.preview(projectId, nextPlan, nextFiles, view?.revisionId ?? null, controller.signal, batch);
      return controller.signal.aborted ? null : result;
    } catch (cause) {
      if (!controller.signal.aborted) throw cause;
      return null;
    } finally { previewAbort.current = null; setPreviewRunning(false); }
  }
  function previewPreparation() {
    if (entry === "table" && !table.replicates) return;
    setExclusionsDropped(0);
    setTableNotice(undefined);
    void run(async () => {
      let next = { plan, files };
      if (entry === "table") {
        const { tidy, unplaced, source } = await readTable();
        setExclusionsDropped(unplaced);
        if (tidy) { edits.record({ ...work, table: tidy }, { key: "tidy" }); setTable(tidy); }
        if (!source) return;
        next = source;
      }
      const result = await prepare(next.plan, next.files, entry === "table" ? batchLabel : undefined);
      if (!result) return;
      setPlan(next.plan); setFiles(next.files);
      setPreview(result); selectTask("quality"); setDirty(false);
    }, "computing");
  }
  /** Save the grid as a revision in one step, and give its id; the draft is untouched when that fails. */
  async function saveTable() {
    let revision: string | null = null;
    await run(async () => {
      const { source, unplaced } = await readTable();
      const result = source && await prepare(source.plan, source.files, batchLabel);
      if (!result) return;
      const next = await researchApi.apply(projectId, result.token, result.expectedRevision);
      await accept(next, chartTableEntry ? next.tables?.find((item) => item.tableType === table.tableType)?.revisionId : undefined, true);
      setExclusionsDropped(unplaced);
      revision = next.revisionId;
    }, "saving");
    return revision;
  }
  const sourceName = (name: string) => name === PASTED_TABLE ? tt("pastedTable") : name;

  function edit(next: PreparationPlan) {
    setCancelled(false);
    setPlan(next); setPreview(null); setDirty(true);
  }
  /** Exclude the selected observation for a reason, or take its exclusion back (null). */
  function exclude(because: string | null) {
    if (entry === "files") {
      const others = plan.exclusions.filter((item) => item.observationId !== selected);
      edit({ ...plan, exclusions: because ? [...others, { observationId: selected, reason: because }] : others });
      return;
    }
    // Of a table, the cell is what stays the same when it is edited, so the grid keeps the exclusion.
    const applied = !beside && lastApplied.entry === "table" ? lastApplied.table : null;
    const listed = preview || (applied && sameTable(applied, table)) ? table.cells[0] : [];
    const cell = pageObservations.find((row) => row.id === selected)?.lineage[0];
    const column = cell ? listed.indexOf(cell.column) : -1;
    if (!cell || column < 0) { setExcludeRefused(true); return; }
    const row = cell.row - 1;
    const others = <T extends { row: number; column: number }>(marks: T[] | undefined) => marks?.filter((mark) => mark.row !== row || mark.column !== column) ?? [];
    const excluded = [...others(table.excluded), ...(because ? [{ row, column, reason: because }] : [])];
    const struckLeft = others(table.struck);
    if (!because && excluded.length + struckLeft.length === (table.excluded?.length ?? 0) + (table.struck?.length ?? 0)) return;
    const next = { ...table, struck: orNone(struckLeft), excluded: orNone(excluded) };
    edits.record({ ...work, table: next }, { key: because ? "exclude" : "include", on: `${letter(column)}${row + 1}` }, true);
    changeTable(next);
  }
  /**
   * Show a revision applied, undone, redone or returned to; the grid shows its table, if any, or one
   * kept beside it. When it `saves` the table in the grid, the steps that led there stay.
   */
  async function accept(next: ResearchView, opened: string | null = null, saves = false) {
    const nextBeside = opened === next.revisionId ? null : opened;
    // Read the saved grid first, so a failed read leaves the whole draft as it was.
    const saved = await savedTableOf(projectId, next, nextBeside);
    if (saves && saved) edits.load((now) => rebaseSteps(now, table, saved));
    // The steps lead back to tables and plans of the revision before.
    else edits.restart(next.revisionId !== view?.revisionId || nextBeside !== beside);
    forgetHandoff(projectId);
    setView(next); setBeside(nextBeside); setPreview(null);
    setCancelled(false);
    setFiles([]); setDirty(false); setSelected("");
    setPages({}); setPageOffsets({}); setParked(null); setTableProblem(null); setExclusionsDropped(0); setExcludeRefused(false);
    setTableNotice(undefined); setSourceRows(null);
    const nextEntry = saved ? "table" : next.data ? "files" : entry;
    const nextPlan = (nextBeside ? undefined : next.data?.plan as PreparationPlan | undefined) ?? (nextEntry === "table" ? tablePlan : emptyPlan);
    const nextTable = saved ?? newTableDraft(tt);
    setPlan(nextPlan); setEntry(nextEntry); setTable(nextTable); setLastApplied({ entry: nextEntry, table: nextTable, plan: nextPlan });
    setColumns(next.data?.columns ?? []);
  }
  /** Open the measurements or a table kept beside them. */
  async function openSaved(revision: string) {
    let next = view!;
    if (revision === next.measurementsId) {
      // Undoing the tables that 2.6 saved over the measurements makes these current again.
      while (next.revisionId !== next.measurementsId) next = await researchApi.history(projectId, "undo", next.revisionId!);
    }
    await accept(next, revision);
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
  const data = preview?.data ?? view?.data;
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
  const pageKey = preview?.token ?? view?.revisionId ?? "";
  const observationPage = pages.observations?.key === pageKey ? pages.observations : null;
  const samplePage = pages.samples?.key === pageKey ? pages.samples : null;
  const pageObservations = observationPage?.observations ?? data?.observations ?? [];
  const visibleObservations = pageObservations.filter((row) => !rowSearch || JSON.stringify(row).toLocaleLowerCase().includes(rowSearch.toLocaleLowerCase()));
  const visibleSamples = samplePage?.samples ?? data?.samples ?? [];
  const factorBMapped = Boolean((data?.plan as PreparationPlan | undefined)?.mapping.factorB);
  const xMapped = Boolean((data?.plan as PreparationPlan | undefined)?.mapping.x);
  function pageControls(kind: "samples" | "observations", total: number) {
    const current = kind === "samples" ? samplePage : observationPage;
    const offset = current?.offset ?? 0;
    const size = kind === "samples" ? 200 : 100;
    const move = (next: number) => void run(async () => {
      const result = await researchApi.page(projectId, kind, next, view?.revisionId ?? null, preview?.token);
      setPages((previous) => ({ ...previous, [kind]: { ...result, key: pageKey } }));
      if (!preview) setPageOffsets(previous => ({ ...previous, [kind]: next }));
      setSelected("");
    });
    return <Stack direction="row" spacing={1} sx={{ alignItems: "center" }}>
      <Button disabled={busy || offset === 0} onClick={() => move(Math.max(0, offset - size))}>{text("Previous page", "上一页")}</Button>
      <Typography variant="body2">{total ? offset + 1 : 0}–{Math.min(offset + size, total)} / {total}</Typography>
      <Button disabled={busy || offset + size >= total} onClick={() => move(offset + size)}>{text("Next page", "下一页")}</Button>
    </Stack>;
  }

  const allColumns = [...new Set([...columns, ...(data?.columns ?? []), ...plan.steps.flatMap((step) =>
    step.kind === "wide_to_long" ? [String(step.nameField), String(step.valueField)] : [])])];
  const roleInput = ([key, en, cn]: readonly [string, string, string]) => (
    <Autocomplete key={key} freeSolo options={allColumns}
      inputValue={plan.mapping[key] ?? ""}
      onInputChange={(_, value) => edit({ ...plan, mapping: { ...plan.mapping, [key]: value || null } })}
      renderInput={(params) => <TextField {...params} label={text(en, cn)} size="small" />}
    />
  );

  function addStep() {
    let step: Record<string, unknown>;
    if (kind === "filter") step = { kind, field, values: splitLines(values), keep: true };
    else if (kind === "convert_unit") step = {
      kind, valueField: plan.mapping.value, unitField: plan.mapping.unit, toUnit: targetUnit,
      limitField: plan.mapping.limit ?? null,
    };
    else if (kind === "wide_to_long") step = { kind, fields: splitLines(values), nameField, valueField };
    else step = { kind, indexFields: splitLines(values), nameField, valueField };
    edit({ ...plan, steps: [...plan.steps, step] });
  }

  const countEntry = entry === "table" && table.tableType === "contingency";
  const survivalEntry = entry === "table" && table.tableType === "survival";
  const appliedChartTable = (view?.data?.plan as PreparationPlan | undefined)?.steps[0]?.kind === "chart_table";
  /** What the project holds that opens here: the measurements, and the tables kept beside them. */
  const holdings = [
    ...(view?.measurementsId ? [{ name: "measurements" as const, revisionId: view.measurementsId }] : []),
    ...(view?.tables ?? []).map(({ tableType, revisionId }) => ({ name: tableType, revisionId })),
  ];
  const droppedNotice = exclusionsDropped > 0 && <Alert severity="warning" data-testid="research-exclusions-dropped">{tt("exclusionsDropped", { count: exclusionsDropped })}</Alert>;
  // What the chart is drawn from, counted as the user would: each value of the grid, or of the revision.
  const chartValues = draftTable ? draftTable.cells.slice(1).flat().filter((cell) => cell.trim()).length : view?.data?.summary.observations ?? 0;
  const preparationSteps = plan.steps.filter((step) => entry === "files" || !isGridStep(step));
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
        <Button onClick={() => void run(async () => { const latest = await researchApi.get(projectId); setView(latest); if (!dirty && !preview) await accept(latest); })}>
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
        {previewRunning && <Button onClick={() => { previewAbort.current?.abort(); setCancelled(true); }}>{text("Cancel preparation preview", "取消数据准备预览")}</Button>}
        {(dirty || preview) && <Button disabled={busy || !view} onClick={() => { setLeaveFor(null); setDiscardOpen(true); }}>
          {tt("discardDraftButton")}
        </Button>}
      </Stack>
      <Drawer anchor="right" open={detailsOpen} onClose={() => setDetailsOpen(false)}>
        <Stack spacing={2} sx={{ width: "min(360px, 90vw)", p: 2, overflowWrap: "anywhere" }}>
          <Button onClick={() => setDetailsOpen(false)}>{text("Return to active task", "返回当前任务")}</Button>
          <Typography component="h2" variant="h6">{text("Save and computation details", "保存与计算详情")}</Typography>
          <Typography>{text("Applied revision", "已应用版本")}: {view?.revisionId ?? text("None", "暂无")}</Typography>
          <Typography>{text("Draft", "草稿")}: {preview ? text("Preview only; apply to save", "仅预览，应用后保存") : dirty ? text("Needs preview", "需要重新预览") : text("No pending preparation changes", "没有待应用的数据准备修改")}</Typography>
          <Typography>{text("Preview cancellation prevents applying its result. Server work may finish. Saved charts, figures and outputs retain their own revisions.", "取消预览会阻止应用其结果，服务端可能继续计算。已保存图表、组合图和输出保留各自的版本。")}</Typography>
          <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
            <Button disabled={busy || !view?.canUndo || dirty} onClick={() => void run(async () =>
              await accept(await researchApi.history(projectId, "undo", view!.revisionId!)))}>
              {text("Undo research change", "撤销研究修改")}
            </Button>
            <Button disabled={busy || !view?.canRedo || dirty} onClick={() => void run(async () =>
              await accept(await researchApi.history(projectId, "redo", view!.revisionId!)))}>
              {text("Redo", "重做")}
            </Button>
          </Stack>
          {!!error && <Alert severity="error">{refusalText(error)}</Alert>}
          {detailsOpen && <SourceDataTools />}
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
            if (view) void run(() => leaveFor ? openSaved(leaveFor) : accept(view, beside));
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
        <Stack spacing={2}>
          <Paper variant="outlined" sx={{ p: 1.5 }}>
            <Stack spacing={2}>
              <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
              <ToggleButtonGroup exclusive size="small" value={entry} aria-label={tt("source")}
                onChange={(_, next: "files" | "table" | null) => { if (next) chooseEntry(next); }}>
                <ToggleButton value="files" sx={{ minHeight: 44, px: 2 }}>{tt("files")}</ToggleButton>
                <ToggleButton value="table" sx={{ minHeight: 44, px: 2 }}>{tt("table")}</ToggleButton>
              </ToggleButtonGroup>
              <ResearchPrismImport disabled={busy} offered={offeredPrism} onOpen={openPrism} read={async (file) => {
                let found = null;
                await run(async () => { found = await researchApi.prism(projectId, file); });
                return found;
              }} />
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
                  if (dirty || preview) { setLeaveFor(revision); setDiscardOpen(true); } else void run(() => openSaved(revision));
                }}>
                {holdings.map(({ name, revisionId }) => <ToggleButton key={name} value={revisionId} sx={{ minHeight: 44, px: 2 }}>{tt(`kept.${name}`)}</ToggleButton>)}
              </ToggleButtonGroup>}
              {entry === "table" ? <>
                <ResearchTableEntry key={pasted ? "pasted" : "table"} pasted={pasted} value={table} disabled={busy}
                  // The user's own steps change the values, so the figure's are not those of the columns.
                  numbers={table.tableType === "column" && !plan.steps.some((step) => !isGridStep(step)) ? columnNumbers : undefined}
                  measurement={<TextField size="small" label={tt("measurement")} value={editor.settings.valueTitle ?? ""} slotProps={{ htmlInput: { maxLength: 160 } }}
                    onChange={(event) => editor.change({ valueTitle: event.target.value || null })} />}
                  onChange={(next, label) => { edits.record({ ...work, table: next }, label); changeTable(next); }} />
                {!preview && droppedNotice}
                {tableProblem && <Alert severity="error" data-testid="research-table-problem">{refusalText(tableProblem)}</Alert>}
                {chartTableEntry && struck && <Alert severity="info" data-testid="research-struck-left-out">
                  {survivalEntry ? tt("prismStruckSubjects", { count: new Set(struck.map(([row]) => row)).size })
                    : tt("prismStruckCounts", { count: struck.length })}</Alert>}
                {chartTableEntry && <Button variant="contained" sx={{ alignSelf: "flex-start" }}
                  disabled={busy || !dirty || !tableHasValues(table.cells)}
                  onClick={() => void saveTable()}>
                  {tt("saveTable")}
                </Button>}
              </> : <>
              <Typography variant="body2">{text(
                "Choose 1–5 Excel (.xlsx) or UTF-8 CSV/TSV/TXT files with identical headers. Maximum: 50 MiB each, 100 MiB and 100,000 rows combined. Blank identity fields remain unknown.",
                "选择 1–5 个表头一致的 Excel (.xlsx) 或 UTF-8 CSV/TSV/TXT 文件；单文件不超过 50 MiB，总计不超过 100 MiB、10 万行。未指定的样本身份保持未知。")}</Typography>
              {importedFile && /\.(csv|tsv|txt|xlsx|xlsm)$/i.test(importedFile.name) && <Button variant="outlined" disabled={busy} onClick={() => inspectSources([importedFile])}>
                {text("Use the file just imported", "使用刚导入的文件")}: {importedFile.name}
              </Button>}
              <Button component="label" variant="outlined">
                {text("Choose research files", "选择研究数据文件")}
                <input hidden multiple type="file" accept={RESEARCH_FILES}
                  aria-label={text("Research source files", "研究数据文件")}
                  onChange={(event) => {
                    const chosen = Array.from(event.target.files ?? []);
                    event.target.value = "";
                    if (!chosen.length) return;
                    inspectSources(chosen);
                  }} />
              </Button>
              {workbooks.picker}
              {workbooks.readFrom(files).length > 0 && <Button sx={{ alignSelf: "flex-start" }} onClick={() => inspectSources(files, true)}>
                {tt("workbookOtherRow")}
              </Button>}
              <Typography variant="body2" sx={{ overflowWrap: "anywhere" }}>
                {files.length ? files.map((file) => sourceName(file.name)).join(" + ")
                  : data?.sources.map((source) => sourceName(source.name)).join(" + ") ?? text("No research files yet.", "尚未选择研究文件。")}
                {sourceRows !== null && ` · ${sourceRows} ${text("source rows", "原始行")}`}
              </Typography>
              {workbooks.notices(files)}
              <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,180px),1fr))", gap: 2 }}>
                {roles.slice(0, 6).map(roleInput)}
              </Box>
              <Accordion expanded={expandedSections.metadata ?? false} onChange={(_, value) => setExpandedSections((old) => ({ ...old, metadata: value }))}>
                <AccordionSummary>{text("More metadata, limits and experimental records", "分组、配对、检出限与实验记录")}</AccordionSummary>
                <AccordionDetails>
                  <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,180px),1fr))", gap: 2 }}>
                    {roles.slice(6).map(roleInput)}
                    {newRoles.map(([key, label]) => roleInput([key, tt(label), tt(label)]))}
                    <TextField label={text("Unit when no unit column is mapped", "未映射单位列时使用的单位")}
                      value={shownUnit(plan.mapping.defaultUnit)}
                      onChange={(event) => edit({ ...plan, mapping: { ...plan.mapping, defaultUnit: event.target.value.trim() ? event.target.value : unspecifiedUnit } })} />
                    <TextField label={tt("roleXUnit")} value={shownUnit(plan.mapping.xUnit)}
                      onChange={(event) => edit({ ...plan, mapping: { ...plan.mapping, xUnit: event.target.value.trim() ? event.target.value : unspecifiedUnit } })} />
                  </Box>
                </AccordionDetails>
              </Accordion>
              </>}
              {!chartTableEntry && <TextField select label={text("Analysis unit", "分析单位")} value={plan.analysisUnit}
                onChange={(event) => edit({ ...plan, analysisUnit: event.target.value as PreparationPlan["analysisUnit"] })}>
                <MenuItem value="observation">{text("Observation — each reading", "观测值：每次读数")}</MenuItem>
                <MenuItem value="sample">{text("Sample — mean of declared technical repeats", "样本：先汇总已声明的技术重复")}</MenuItem>
                <MenuItem value="experimental_unit">{text("Independent experimental unit", "独立实验单位")}</MenuItem>
              </TextField>}
            </Stack>
          </Paper>
          {!chartTableEntry && <>
          <Accordion expanded={expandedSections.preparation ?? false} onChange={(_, value) => setExpandedSections((old) => ({ ...old, preparation: value }))}>
            <AccordionSummary>{text("Preparation steps and explicit pairing", "数据准备步骤与显式配对")}</AccordionSummary>
            <AccordionDetails>
              <Stack spacing={2}>
                {/* In table mode the table's own step is the grid above. */}
                {!preparationSteps.length && <Typography variant="body2" role="status">{tt("emptyPreparationSteps")}</Typography>}
                {preparationSteps.map((step, index) => <Stack key={index} direction="row" spacing={2} sx={{ alignItems: "center" }}>
                  <Typography>{index + 1}. {String(step.kind)} {String(step.field ?? step.toUnit ?? "")}</Typography>
                  <Button onClick={() => edit({ ...plan, steps: plan.steps.filter((item) => item !== step) })}>{text("Remove", "移除")}</Button>
                </Stack>)}
                <TextField select label={text("Operation", "处理操作")} value={kind} onChange={(event) => setKind(event.target.value)}>
                  <MenuItem value="filter">{text("Keep selected field values", "保留指定字段值")}</MenuItem>
                  <MenuItem value="convert_unit">{text("Convert mapped value, unit and limit", "换算已映射的测量值、单位及检出限")}</MenuItem>
                  <MenuItem value="wide_to_long">{text("Wide to long", "宽表转长表")}</MenuItem>
                  <MenuItem value="long_to_wide">{text("Long to wide", "长表转宽表")}</MenuItem>
                </TextField>
                {kind === "filter" && <TextField label={text("Filter field", "筛选字段")} value={field} onChange={(e) => setField(e.target.value)} />}
                {kind !== "convert_unit" && <TextField multiline minRows={2}
                  label={kind === "filter" ? text("Values to keep — one per line", "保留的值：每行一个")
                    : kind === "wide_to_long" ? text("Measurement columns — one per line", "测量列名：每行一个")
                    : text("Identifier columns — one per line", "标识列名：每行一个")}
                  value={values} onChange={(e) => setValues(e.target.value)} />}
                {(kind === "wide_to_long" || kind === "long_to_wide") && <>
                  <TextField label={text("Measurement-name field", "测量名称字段")} value={nameField} onChange={(e) => setNameField(e.target.value)} />
                  <TextField label={text("Measurement-value field", "测量数值字段")} value={valueField} onChange={(e) => setValueField(e.target.value)} />
                </>}
                {kind === "convert_unit" && <TextField select label={text("Target unit", "目标单位")} value={targetUnit} onChange={(e) => setTargetUnit(e.target.value)}>
                  {["V", "mV", "uV", "s", "min", "h", "g", "mg", "ug", "L", "mL", "uL", "mol/L", "mmol/L", "umol/L"]
                    .map((unit) => <MenuItem key={unit} value={unit}>{unit}</MenuItem>)}
                </TextField>}
                <Button variant="outlined" onClick={addStep}>{text("Add preparation step", "添加准备步骤")}</Button>
                {/* Pairing reads mapped pair and time columns, which a table has not. */}
                {entry === "files" && <TextField select label={text("Pair validation", "配对校验")} value={plan.validatePairs ? "yes" : "no"}
                  onChange={(e) => edit({ ...plan, validatePairs: e.target.value === "yes" })}>
                  <MenuItem value="no">{text("No paired calculation", "不进行配对计算")}</MenuItem>
                  <MenuItem value="yes">{text("Explicit sample + pair + time keys", "使用显式样本、配对键和时间点")}</MenuItem>
                </TextField>}
                {entry === "files" && plan.validatePairs && [0, 1].map((index) => <TextField key={index}
                  label={index === 0 ? text("First time label", "起始时间标签") : text("Second time label (second minus first)", "结束时间标签（结束减起始）")}
                  value={plan.pairTimes[index] ?? ""} onChange={(e) => {
                    const times = [...plan.pairTimes]; times[index] = e.target.value;
                    edit({ ...plan, pairTimes: times });
                  }} />)}
              </Stack>
            </AccordionDetails>
          </Accordion>
          <Stack direction="row" spacing={2}>
            <Button variant="outlined" onClick={() => previewPreparation()}
              disabled={entry === "table" ? !tableHasValues(table.cells) || !table.replicates : !plan.mapping.value || (!files.length && !view?.data)}>
              {text("Preview preparation", "预览数据准备")}</Button>
            <Button variant="contained" disabled={!preview}
              onClick={() => void run(async () => accept(await researchApi.apply(projectId, preview!.token, preview!.expectedRevision), null, entry === "table"), "saving")}>
              {text("Apply preview and save revision", "应用预览并保存版本")}
            </Button>
          </Stack>
          </>}
        </Stack>
      </Box>}
      {active && task === "data" && chartTableEntry && <Paper variant="outlined" sx={{ p: 2, minWidth: 0 }}>
        {countEntry ? <ResearchCountChart key={projectId} projectId={projectId} cells={table.cells} struck={struck} disabled={busy}
          onCaptured={() => setChartGeneration((value) => value + 1)} />
          : <ResearchSurvivalChart key={projectId} projectId={projectId} cells={table.cells} struck={struck} disabled={busy} />}
      </Paper>}
      {openedTasks.has("data") && view && <Box hidden={chartTableEntry} sx={{ minWidth: 0 }}>
        <ResearchChartWorkspace active={active && task === "data" && !chartTableEntry} refreshKey={reuseGeneration} projectId={projectId} editor={editor}
          revisionId={appliedChartTable ? null : view.revisionId} table={draftTable} values={chartValues} saveTable={saveTable}
          mapping={(view.data?.plan as PreparationPlan | undefined)?.mapping} groups={chartGroups} levels={chartLevels} fitGroupCount={fitGroupCount}
          // While another revision takes over, a chart of the one before would be refused as out of date.
          pending={((dirty || preview !== null) && !draftTable) || (busy && operation !== "computing")} unapplied={entry === "files" && (dirty || preview !== null)}
          onColumns={showColumnNumbers} onSaved={() => setChartGeneration((value) => value + 1)} />
      </Box>}
      </Box>
      </Box>
      <Box role="tabpanel" id="research-region-quality" aria-labelledby="research-tab-quality" hidden={task !== "quality"}>
      <Stack spacing={2}>
      {!data && <Alert severity="info">{text("Preview or save data in Data and chart to inspect quality.", "请先在数据与图中预览或保存数据，再检查质量。")}</Alert>}
      {preview && droppedNotice}
      {preview && tableNotice && <Alert severity="info" role="status">{tt(tableNotice)}</Alert>}
      {preview && <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap" }}>
        <Button variant="contained" disabled={busy} onClick={() => void run(async () => accept(await researchApi.apply(projectId, preview.token, preview.expectedRevision), null, entry === "table"), "saving")}>{text("Apply preview and save revision", "应用预览并保存版本")}</Button>
        <Button disabled={busy} onClick={() => selectTask("data")}>{text("Review field mapping", "返回检查字段映射")}</Button>
      </Stack>}
      {active && task === "quality" && data && <>
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Stack spacing={1}>
            <Typography component="h2" variant="h6">{text("Samples, observations and QC", "样本、观测与 QC")}</Typography>
            <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
              {/* A table's batch is its label, not a column (`__labviz_batch`). */}
              {roles.filter(([key]) => (data.plan as PreparationPlan).mapping[key] && !(data.plan as PreparationPlan).mapping[key]!.startsWith("__labviz_")).map(([key,en,cn]) => <Chip key={key} label={`${text(en,cn)}: ${(data.plan as PreparationPlan).mapping[key]}`} />)}
              {newRoles.filter(([key]) => (data.plan as PreparationPlan).mapping[key]).map(([key, label]) => <Chip key={key} label={`${tt(label)}: ${(data.plan as PreparationPlan).mapping[key]}`} />)}
            </Stack>
            <Typography data-testid="research-counts">
              {text("Independent units", "独立实验单位")}: {data.summary.independentUnits ?? text("unknown", "未知")}
              {" · "}{text("Samples", "样本")}: {data.summary.samples}
              {" · "}{text("Observations", "观测值")}: {data.summary.observations}
              {" · "}{text("Excluded", "已排除")}: {data.summary.excluded}
            </Typography>
            <Typography variant="body2">
              {text("Known units / unknown identities", "已知独立单位／身份未知观测")}: {data.summary.knownIndependentUnits} / {data.summary.unknownIdentity}
              {" · "}{text("Included observed readings", "纳入的已测得读数")}: {data.summary.includedObserved}
            </Typography>
            <Stack direction="row" sx={{ flexWrap: "wrap", gap: 1 }}>
              {Object.entries(data.summary.states).map(([state, count]) => <Chip key={state}
                label={`${states[state]?.[zh ? 1 : 0] ?? state}: ${count}`} />)}
            </Stack>
            {data.summary.withheldReasons.length ? <Alert severity="warning">
              {text("Summary withheld: ", "暂不计算汇总：")}{data.summary.withheldReasons.join(" ")}
            </Alert> : <Typography data-testid="research-mean">
              {text("Descriptive mean", "描述性均值")}: {data.summary.mean === null ? "—" : Number(data.summary.mean.toPrecision(8))}
              {" · "}{text("Analysis n", "分析 n")}: {data.summary.analysisN ?? "—"}
            </Typography>}
            {data.history.map((entry, index) => <Typography key={index} variant="body2">
              {index + 1}. {String(entry.step.kind)}: {entry.inputRows} → {entry.outputRows} {text("rows", "行")}
            </Typography>)}
          </Stack>
        </Paper>
        <Accordion expanded={expandedSections.samples ?? false} onChange={(_, value) => setExpandedSections((old) => ({ ...old, samples: value }))}>
          <AccordionSummary>{text("Sample inventory", "样本清单")} ({visibleSamples.length}/{data.summary.samples})</AccordionSummary>
          <AccordionDetails>
            {pageControls("samples", data.summary.samples)}
            <TableContainer><Table size="small" sx={{ minWidth: 600 }}>
              <TableHead><TableRow>
                {[text("Sample", "样本"), text("Independent unit", "独立单位"), text("Parent", "母样本"), text("Group", "分组"),
                  ...(factorBMapped ? [tt("factorB")] : [])]
                  .map((label) => <TableCell key={label}>{label}</TableCell>)}
              </TableRow></TableHead>
              <TableBody>{active && task === "quality" && visibleSamples.map((sample) => <TableRow key={sample.id}>
                <TableCell>{sample.label}</TableCell><TableCell>{sample.experimentalUnit ?? "—"}</TableCell>
                <TableCell>{sample.parentSample ?? "—"}</TableCell><TableCell>{sample.group ?? "—"}</TableCell>
                {factorBMapped && <TableCell>{sample.factorB ?? "—"}</TableCell>}
              </TableRow>)}</TableBody>
            </Table></TableContainer>
          </AccordionDetails>
        </Accordion>
        <Typography variant="body2">
          {text("Displayed observations / total", "显示观测／总数")}: {visibleObservations.length}/{data.summary.observations}.
          {" "}{text("Summaries use the full prepared input, not only these displayed rows.", "汇总使用完整准备数据，而不是只使用显示行。")}
        </Typography>
        {pageControls("observations", data.summary.observations)}
        <TextField label={text("Search displayed rows", "搜索当前页数据行")} value={rowSearch} onChange={(e) => setRowSearch(e.target.value)} />
        <Button aria-pressed={rawValues} onClick={() => setRawValues(!rawValues)}>{rawValues ? text("Show derived values", "显示处理后值") : text("Show reported values", "显示原始报告值")}</Button>
        <TableContainer component={Paper} variant="outlined" sx={{ maxHeight: 560, "& th:first-of-type, & td:first-of-type": { position: "sticky", left: 0, width: 120, minWidth: 120, maxWidth: 120, bgcolor: "background.paper", zIndex: 1 }, "& th:nth-of-type(2), & td:nth-of-type(2)": { position: "sticky", left: 120, bgcolor: "background.paper", zIndex: 1 } }}>
          <Table stickyHeader size="small" sx={{ minWidth: 900, tableLayout: "fixed", "& td": { overflowWrap: "anywhere" } }} aria-label={text("Research observations", "研究观测表")}>
            <colgroup><col style={{ width: 120 }} /><col style={{ width: 200 }} /><col /><col /><col /><col /></colgroup>
            <TableHead><TableRow>
              {[text("Select", "选择"), text("Sample / unit", "样本／独立单位"), text("Batch / time / repeat", "批次／时间／重复"),
                text("Value / state", "数值／状态"), text("Source cell", "来源单元格"), text("Notes / exclusion", "备注／排除原因")]
                .map((label) => <TableCell key={label}>{label}</TableCell>)}
            </TableRow></TableHead>
            <TableBody>{active && task === "quality" && visibleObservations.map((observation) => <TableRow key={observation.id} selected={selected === observation.id}>
              <TableCell><Button size="small" aria-pressed={selected === observation.id}
                onClick={() => setSelected(selected === observation.id ? "" : observation.id)}>{text("Select", "选择")}</Button></TableCell>
              <TableCell>{observation.sampleLabel ?? "—"} / {observation.experimentalUnit ?? "—"}</TableCell>
              <TableCell>{observation.batch ?? "—"} / {observation.time ?? "—"} / {observation.technicalRepeat ?? "—"}
                {factorBMapped && <><br />{tt("factorB")}: {observation.factorB ?? "—"}</>}
                {xMapped && <><br />X: {observation.xValue ?? "—"}</>}</TableCell>
              <TableCell>{rawValues ? observation.reportedText || "—" : observation.value ?? "—"} {shownUnit(rawValues ? observation.reportedUnit : observation.unit)}<br />
                {text("Reported", "原始报告")}: {observation.reportedText || "—"} {shownUnit(observation.reportedUnit)}<br />
                {states[observation.state]?.[zh ? 1 : 0] ?? observation.state}
                {observation.limit !== null && ` (limit ${observation.limit})`}
              </TableCell>
              <TableCell>{observation.lineage.map((cell, index) => <Box key={index}>
                {sourceCell(cell, sourceName(data.sources.find((source) => source.id === cell.sourceId)?.name ?? ""))}
              </Box>)}</TableCell>
              <TableCell>{observation.notes} {observation.recordLink} {observation.exclusionReason}</TableCell>
            </TableRow>)}</TableBody>
          </Table>
        </TableContainer>
        <Stack direction={{ xs: "column", md: "row" }} spacing={1}>
          <TextField fullWidth label={text("Exclusion reason", "排除原因")} value={reason} onChange={(e) => setReason(e.target.value)} />
          <Button disabled={busy || !selected || !reason.trim()} onClick={() => exclude(reason.trim())}>{text("Exclude selected observation", "排除选中观测")}</Button>
          <Button disabled={busy || !selected} onClick={() => exclude(null)}>{text("Remove exclusion", "撤销排除")}</Button>
        </Stack>
        {excludeRefused && <Alert severity="warning" data-testid="research-exclude-refused">{tt("excludeNotInGrid")}</Alert>}
      </>}
      </Stack></Box>
      </>}
      <Box role="tabpanel" id="research-region-figures" aria-labelledby="research-tab-figures" hidden={task !== "figures"}>
      {openedTasks.has("figures") && view?.supported && <ResearchFigureWorkspace active={active && task === "figures"} projectId={projectId} currentRevision={view.revisionId}
        onStateChange={setFigureState} onSelectAnalysis={() => selectTask("data")} refreshKey={chartGeneration} onSaved={() => setFigureGeneration((n) => n + 1)} />}
      </Box>
      <Box role="tabpanel" id="research-region-outputs" aria-labelledby="research-tab-outputs" hidden={task !== "outputs"}>
      {openedTasks.has("outputs") && view?.supported && <ResearchReuseWorkspace projectId={projectId} revision={view.revisionId}
        pending={busy || dirty || preview !== null} refreshKey={figureGeneration} onApplied={async () => {
          await accept(await researchApi.get(projectId)); setReuseGeneration((n) => n + 1); setChartGeneration((n) => n + 1);
          setFigureGeneration((n) => n + 1);
        }} />}
      </Box>
        </Stack>
      </Box>
    </Stack>
  );
}
