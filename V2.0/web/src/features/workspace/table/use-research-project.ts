"use client";

import { useTranslations } from "next-intl";
import { useEffect, useMemo, useRef, useState } from "react";

import { useWorkbooks } from "@/components/common/use-workbooks";
import { desktopDraftBase, desktopDraftValue, forgetDesktopDraft, moveDesktopDrafts, useDesktopDraft } from "@/components/layout/desktop-session";
import { alongXKind, pairedKind } from "@/domain/capabilities";
import { changedKind, newChartSettings, withRenamedGroup, withRenamedGroups, type ChartSettings } from "@/domain/chart-settings";
import { joinEdits, MAX_HISTORY, sameValue, stackSize } from "@/domain/edit-history";
import type { DraftTable } from "@/domain/research-charts";
import { emptyPlan, fitsReplicates, isGridStep, PASTED_TABLE, tablePlan, type DecimalSign, type LabelledTable, type LabelQuestion, type LabelRole, type PreparationPlan, type PrismTable, type ResearchPreview, type ResearchTable, type ResearchView, type TableProposal, VALUE_TITLE_LENGTH, type WorkbookOrigin } from "@/domain/research-preparation";
import { clipboardText, letter, newTableDraft, numericFirstRow, orNone, strikes, struckCells, tableHasValues, type TableDraft } from "@/domain/table-draft";
import { rebaseSteps, tablePatch } from "@/domain/table-patch";
import { chartEditor } from "@/features/workspace/shared/chart-editor";
import { useEditHistory } from "@/features/workspace/shared/use-edit-history";
import type { TableReading } from "@/features/workspace/shared/table-offer";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { researchApi, type WorkbookComparison } from "@/lib/api/research-api";
import { forgetHandoff, handedOver, takePasted, updateHandoff } from "@/lib/handoff";
import { startOf, useWorkspaceStore } from "@/lib/workspace-store";

import { renamedSince, stepBetween, stepReaches, takeStep, type Around, type WorkState, type WorkStep } from "./research-steps";

/** What the server takes as the name of an axis. */
const PRISM_FILE = /\.(pzfx|pzf|prism)$/i;
// The type matters too: in a grouped or XY table the first column holds no observations.
const sameTable = (a: TableDraft, b: TableDraft) => a.tableType === b.tableType && tablePatch({ cells: a.cells }, { cells: b.cells }) === null;

/**
 * The table a revision was pasted or typed from; null for one made from files. The current one may
 * be `locked`: only a later version can open it, and the rest of the project is shown without it.
 */
async function savedTableOf(projectId: string, view: ResearchView, beside: string | null = null): Promise<{ saved: TableDraft | null; locked: boolean }> {
  const sources = view.data?.sources ?? [];
  if (!beside && (!view.revisionId || sources.length !== 1 || sources[0].name !== PASTED_TABLE)) return { saved: null, locked: false };
  try {
    const { table } = await researchApi.savedTable(projectId, beside ?? view.revisionId!);
    return { saved: table && { ...table, struck: table.struck && strikes(table.cells, table.struck) }, locked: false };
  } catch (cause) {
    if (beside || !(cause instanceof LabVizApiError && cause.code === "later-version")) throw cause;
    return { saved: null, locked: true };
  }
}

/**
 * The program may have ended after a save and before the draft was kept again. A draft with nothing
 * that is not in the revision is over then, and those of the other screens go along with it.
 */
async function settleDraft(projectId: string, view: ResearchView) {
  const key = `research:${projectId}`, before = desktopDraftBase(key)?.research;
  if (before === undefined || before === view.revisionId) return;
  const left = desktopDraftValue(key) as { dirty?: boolean; entry?: string; table?: TableDraft };
  if (left.dirty) {
    const saved = left.entry === "table" ? (await savedTableOf(projectId, view)).saved : null;
    if (!saved || !left.table || !sameTable(left.table, saved)) return;
  }
  forgetDesktopDraft(key);
  moveDesktopDrafts(projectId, before, view.revisionId);
}

/** Works on the project while the screen waits; what goes wrong is told as its error. */
export type Run = (action: () => Promise<void>, phase?: "loading" | "computing" | "saving") => Promise<void>;
/** What the parts of the screen keep in the same desktop draft as the data. */
export type ScreenDraft = Record<string, unknown>;

/**
 * The data of a project as they are worked on: the table or the files, the plan that prepares
 * them, the steps back and forth, and the saved revisions. The screen shows it; its parts talk to
 * each other through what this gives.
 */
export function useResearchProject<Kept extends ScreenDraft>({ projectId, editing, kept, onRestore, onPreview, onAccept, onApplied }: {
  projectId: string;
  /** The table and its chart are what the undo keys act on. */
  editing: boolean;
  kept: Kept; onRestore: (kept: Kept, view: ResearchView | null, run: Run) => void;
  onPreview: () => void;
  /** Another revision, or the same one again, is on the screen now. */
  onAccept: () => void;
  /** The preview is saved. */
  onApplied: () => void;
}) {
  const previewAbort = useRef<AbortController | null>(null);
  const [previewRunning, setPreviewRunning] = useState(false);
  const [cancelled, setCancelled] = useState(false);
  const [operation, setOperation] = useState<"loading" | "computing" | "saving">("loading");
  const [view, setView] = useState<ResearchView | null>(null);
  // The counts or survival table in the grid that is kept beside the current data.
  const [beside, setBeside] = useState<string | null>(null);
  // The current table was saved by a later version and is not in the grid.
  const [locked, setLocked] = useState(false);
  const [preview, setPreview] = useState<ResearchPreview | null>(null);
  const [plan, setPlan] = useState<PreparationPlan>(emptyPlan);
  const [files, setFiles] = useState<File[]>([]);
  const workbooks = useWorkbooks(projectId);
  const [columns, setColumns] = useState<string[]>([]);
  // The files that were saved as they were opened: what was found in them is still told.
  const [openedFiles, setOpenedFiles] = useState<File[]>([]);
  const [sourceRows, setSourceRows] = useState<number | null>(null);
  const [busy, setBusy] = useState(true);
  // Until then it is not known whether the project begins with a table or with files.
  const [opened, setOpened] = useState(false);
  const [error, setError] = useState<unknown>(null);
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
  /** The cells of a table that was pasted before the project was open, to be read as what they seem to be. */
  const [unread, setUnread] = useState<string[][] | null>(null);
  const confirmedNames = useRef<string[][] | null>(null);
  /** The table whose rows below the names wait for the user to say what they are. */
  const [labelQuestion, setLabelQuestion] = useState<LabelQuestion | null>(null);
  // The files handed over or chosen last. A step back to the files keeps these again, not the table.
  const lastFiles = useRef<File[]>([]);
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
  /** The draft on the screen is one of an earlier time. */
  const [restored, setRestored] = useState(false);
  // Opening a Prism file also replaces what surrounds the table, so its step holds that too.
  const around: Around = { entry, parked, files, plan };
  const [settings, setSettings] = useState<ChartSettings>(newChartSettings);
  const work: WorkState = { table, around, settings };
  const chartTableEntry = entry === "table" && (table.tableType === "contingency" || table.tableType === "survival");
  const edits = useEditHistory({
    value: work, active: editing && !busy,
    restore(next) {
      if (next.table !== table || next.around !== around) showTable(next);
      setSettings(next.settings);
    },
    reaches: (step: WorkStep) => stepReaches(step, entry),
    diff: stepBetween, apply: takeStep,
  });
  const editor = chartEditor({ state: work, setSettings, edits, step: (next): WorkStep => ({ cells: null, around: null, settings: next }) });
  useDesktopDraft(`research:${projectId}`, projectId, { research: view?.revisionId ?? null }, {
    ...kept, plan, files, columns, sourceRows,
    // A preview is not restored, so what it showed needs one again and is not saved.
    entry, table, beside, parked, dirty: dirty || preview !== null,
    // Files that were chosen and then set aside for the table are in no revision either.
    unsaved: dirty || preview !== null || !!parked?.files.length,
    // One step over the limit (a whole table replaced) stays in memory only: a checkpoint holds 16 MB.
    history: stackSize(edits.stack) > MAX_HISTORY ? null : edits.stack,
  }, draft => {
    setPlan(draft.plan); setFiles(draft.files); setColumns(draft.columns); setSourceRows(draft.sourceRows); setDirty(draft.dirty); setRestored(draft.dirty);
    // Drafts saved before tables existed have none.
    setEntry(draft.entry ?? "files"); if (draft.table) setTable(draft.table);
    // Drafts saved before 2.7 name their exclusions by id only: they are placed when the saved
    // table has the same ones. Their undo steps do not say where a paste left an exclusion.
    const older = "tableKey" in draft ? (draft.entry === "table" ? draft.plan : draft.parked?.plan)?.exclusions : undefined;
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
    setPreview(null); // Old preview capabilities are never restored.
    onRestore(draft, view, run);
  }, !busy, busy || previewRunning);

  /** The preview saved as a revision. A project without a name of its own takes one from its first table. */
  async function applied({ token, expectedRevision }: Pick<ResearchPreview, "token" | "expectedRevision">) {
    const { title, ...next } = await researchApi.apply(projectId, token, expectedRevision);
    if (title && useWorkspaceStore.getState().projectId === projectId) useWorkspaceStore.setState({ title });
    return next;
  }
  async function run(action: () => Promise<void>, phase: "loading" | "computing" | "saving" = "loading") {
    setOperation(phase);
    setBusy(true); setError(null);
    try { await action(); }
    catch (cause) { setError(cause); }
    finally { setBusy(false); }
  }
  /** `pasted`: the files are the records of this table, which stays beside them to be edited. */
  function inspectSources(chosen: File[], otherRow = false, pasted?: TableDraft) {
    if (!chosen.length) return;
    lastFiles.current = chosen;
    updateHandoff(projectId, { files: chosen });
    void run(async () => {
      const tables = await workbooks.asTables(chosen, otherRow);
      if (!tables) return;
      setPreview(null); setDirty(true);
      const inspected = await researchApi.inspect(projectId, tables);
      // As a table it can be asked what the rows below its names are.
      if (inspected.cells && !pasted) return openLabelled(inspected.cells, tables[0]);
      setFiles(tables); setOpenedFiles([]); setColumns(inspected.columns); setSourceRows(inspected.rows);
      // Files chosen by hand are not the version of the linked workbook, and what they miss was not looked at.
      const next = { ...latest.current.plan, workbook: undefined, missingReason: undefined, dateOrder: undefined, dataRows: pasted?.dataRows };
      setPlan(next);
      const { defaultUnit = null, xUnit, ...named } = next.mapping;
      // Whoever chose a column that these files have knows them; others were chosen for other files.
      if (!inspected.proposal || next.steps.length || Object.values(named).some((name) => name && inspected.columns.includes(name))) return;
      const { kind, ...roles } = inspected.proposal, { settings: charted } = latest.current;
      const proposed = { ...next, mapping: { defaultUnit, ...(xUnit && { xUnit }), ...roles } };
      setPlan(proposed);
      // The first files of a project are saved and drawn at once as what they seem to hold, as a
      // pasted table is. What cannot be prepared so waits with its columns named, to be put right,
      // and so do files beside a table that was worked on: saving would take its place.
      if (latest.current.view?.revisionId || (latest.current.worked && !pasted)) return;
      if (sameValue(charted, newChartSettings())) setSettings({ ...charted, ...changedKind(charted, kind) });
      setOperation("computing");
      const result = await prepare(proposed, tables);
      if (!result) return;
      await accept(await applied(result));
      setSourceRows(inspected.rows); setOpenedFiles(tables);
      if (pasted) setTable(pasted);
    });
  }

  useEffect(() => {
    let active = true;
    let offered: File[] = [];
    Promise.all([researchApi.get(projectId), startOf(projectId)]).then(async ([result, start]) => {
      if (active) await settleDraft(projectId, result);
      if (!active) return;
      setView(result);
      if (result.data) {
        setPlan(result.data.plan as PreparationPlan);
        setColumns(result.data.columns);
      }
      // A revision made from a table opens that table again, to be edited and applied.
      const { saved, locked } = await savedTableOf(projectId, result);
      if (!active) return;
      setLocked(locked);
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
        lastFiles.current = given.files;
        if (given.files.length === 1 && PRISM_FILE.test(given.files[0].name)) setOfferedPrism(given.files[0]);
        else offered = given.files;
      }
      else if (kept) {
        // What the rows below the names are is asked at once, and the chart says it too.
        setTable(kept.table); setTableProblem(kept.refusal?.code === "table-labels-open" ? null : kept.refusal); setDirty(true);
        if (kept.pasted) { setPasted(kept.table.cells); setUnread(kept.table.cells); }
      }
      if (takePasted(projectId) && saved) setUnread(saved.cells);
    }).catch((cause: unknown) => {
      if (active) setError(cause);
    }).finally(() => {
      if (!active) return;
      setBusy(false); setOpened(true);
      inspectSources(offered);
    });
    return () => { active = false; previewAbort.current?.abort(); };
    // Asked once for a project: the language of the grid's words does not change that.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  function changeTable(next: TableDraft) {
    setCancelled(false); setLabelQuestion(null);
    setTable(next); setPreview(null); setDirty(true); setTableProblem(null); setExclusionsDropped(0); setExcludeRefused(false);
    updateHandoff(projectId, { table: next, refusal: null, pasted: false });
  }
  /** Show what a step of the history leads to. */
  function showTable({ table: next, around: { entry: nextEntry, parked: nextParked, files: nextFiles, plan: nextPlan } }: Pick<WorkState, "table" | "around">) {
    changeTable(next);
    setEntry(nextEntry); setParked(nextParked); setFiles(nextFiles); setPlan(nextPlan);
    setDirty(!isApplied(nextEntry, next, nextFiles, nextPlan));
    setTableNotice(undefined);
    if (nextEntry === "files" && lastFiles.current.length) updateHandoff(projectId, { files: lastFiles.current });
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
    // What was refused is of the entry that is left; its buttons would act on the other one.
    setEntry(next); setPreview(null); setTableProblem(null); setError(null); setExclusionsDropped(0);
    // Each entry keeps its own plan and files: a table's plan reads the table's columns. A table
    // declares its units, so it is analysed by unit unless the user chooses otherwise (P13).
    const set = parked ?? { plan: next === "table" ? tablePlan : emptyPlan, files: [] };
    setParked({ plan, files });
    setFiles(set.files); edit(set.plan);
  }
  /** Shows a file with rows of labels in the grid, as one step that undo takes back. */
  function openLabelled(cells: string[][], file: File, workbook?: WorkbookOrigin) {
    const now = latest.current.work;
    const next: TableDraft = { ...newTableDraft(tt), cells, batchLabel: file.name.replace(/\.[^.]+$/, "").slice(0, 128), workbook };
    const state: WorkState = { ...now, table: next, around: {
      ...now.around, ...(now.around.entry !== "table" && { entry: "table", parked: { plan: now.around.plan, files: now.around.files }, files: now.around.parked?.files ?? [] }),
      plan: tablePlan,
    } };
    edits.record(state, { key: "paste", on: "A1" });
    showTable(state);
    setUnread(cells);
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
    ...(table.replicates === "paired_rows" && { unpairedReason: tt("unpairedReason") }),
    ...(table.excluded && { excluded: table.excluded }), ...(table.workbook && { workbook: table.workbook }),
    ...(table.dataRows && { dataRows: table.dataRows }),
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

  /** What a linked workbook is compared with, and the version of it that these data were read from. */
  const comparable = useMemo(() => entry === "files" ? { origin: plan.workbook ?? null, question: { plan, revisionId: view?.revisionId ?? null }, files } : {
    origin: table.workbook ?? null, files: [],
    question: { table: { ...tableInput, cells: table.cells, ...(!chartTableEntry && { steps: plan.steps.filter((step) => !isGridStep(step)), analysisUnit, batchLabel }) } },
  }, [entry, plan, view, files, table, tableInput, chartTableEntry, analysisUnit, batchLabel]);
  /** Put a version of the linked workbook in the place of the data, as one step that undo takes back. */
  function takeWorkbook({ workbook, next }: WorkbookComparison) {
    const renamed = { ...work, settings: withRenamedGroups(settings, next.groups) };
    let state: WorkState;
    if ("cells" in next) {
      const steps = [...plan.steps.filter(isGridStep), ...next.steps];
      state = { ...renamed, around: sameValue(steps, plan.steps) ? around : { ...around, plan: { ...plan, steps } }, table: {
        ...table, cells: next.cells, excluded: orNone(next.excluded), struck: orNone(strikes(next.cells, next.struck)),
        struckReason: next.struck.length ? table.struckReason : undefined, origin: undefined, workbook,
      } };
    } else state = { ...renamed, around: { ...around, plan: next.plan as PreparationPlan, files: [new File([next.text], next.name, { type: "text/tab-separated-values" })] } };
    edits.record(state, { key: "workbook" });
    showTable(state); setSettings(state.settings);
    if ("cells" in next) return;
    // The columns say what the roles can be given to; with a value among them the preview is next.
    void run(async () => {
      const inspected = await researchApi.inspect(projectId, state.around.files);
      setColumns(inspected.columns); setSourceRows(inspected.rows);
      if (state.around.plan.mapping.value) await showPreview(state.around);
    }, "computing");
  }
  /** Reads a refused grid as what it seems to mean, as one step that undo takes back; `kind` is its chart. */
  function readTableAs(reading: TableReading, kind?: ChartSettings["kind"]) {
    if (reading === "records") {
      // What was left out stays out: as a file the values would come back. Spare rows and columns are none.
      const left = new Set([...struckCells(table), ...(table.excluded ?? [])].map(({ row, column }) => `${row},${column}`));
      const width = Math.max(...table.cells.map((row) => row.findLastIndex((cell) => cell.trim()) + 1));
      const cells = table.cells.map((row, at) => row.slice(0, width).map((cell, column) => left.has(`${at},${column}`) ? "" : cell))
        .filter((_, at) => table.cells[at].some((cell) => cell.trim()));
      // The table stays as it is; what was saved is not replaced before the preparation of the file is applied.
      chooseEntry("files");
      return inspectSources([new File([clipboardText(cells)], `${tt("pastedTable")}.tsv`, { type: "text/tab-separated-values" })], false, table);
    }
    if (reading === "grouped" || reading === "datesAsX") {
      const tableType = reading === "grouped" ? reading : "xy";
      const replicates = fitsReplicates(tableType, table.replicates) ? table.replicates : "experimental_units";
      const next: TableDraft = { ...table, tableType, replicates };
      // Whoever wants the dates as X wants to see them along the axis.
      return reading === "datesAsX" ? takeWithChart(next, alongXKind, "tableType") : editTable(next, { key: "tableType" });
    }
    if (reading === "leftOut") return leaveOutMissing(true);
    if (reading === "labels" && entry === "table") return void run(async () => askWhatLabelsAre(table, await researchApi.proposal(projectId, table.cells, { dataRows: table.dataRows })));
    if (reading === "labels" || reading === "labelsAsData") return void run(async () => {
      const { cells, labelled = [] } = await researchApi.inspect(projectId, files);
      if (reading === "labels" && cells) return openLabelled(cells, files[0], plan.workbook);
      await showPreview({ plan: { ...plan, dataRows: labelled.flatMap(({ rows }) => rows) }, files });
    }, "computing");
    const dated = typeof reading === "object" && "dateOrder" in reading ? reading : null;
    if (dated && entry === "files") return planned({ ...plan, ...dated });
    const long = typeof reading === "object" && !("dateOrder" in reading) ? reading : null;
    const asked = dated ?? (long ? { long } : reading === "cleared" ? { clearWords: true } : { decimalSign: reading as DecimalSign });
    // The cells of a long table move, so it is no longer the table of its file.
    const unlinked = long && { origin: undefined, workbook: undefined };
    void run(async () => {
      const read = await researchApi.table(projectId, { ...tableInput, ...asked, ...unlinked }, table.cells);
      if (!read.cells.length) return setTableProblem(read.refusal);
      // The chart may have been set meanwhile: its settings and steps stay. Another table is not this answer's.
      const now = latest.current;
      if (now.table !== table) return;
      const percent = Object.fromEntries((read.percent ?? []).filter((name) => table[name] === "unspecified").map((name) => [name, "%"]));
      // A mark goes by the text of its cell, and with its cell where that moves.
      const marked = read.marks ? { struck: orNone(strikes(read.cells, read.marks.struck)), excluded: orNone(read.marks.excluded) }
        : struck && { struck: strikes(read.cells, struck) };
      const next = { ...table, ...unlinked, ...percent, cells: read.cells, ...marked };
      // Parting that moved nothing is no step, and a chart that was chosen meanwhile stays.
      if (long && sameValue(read.cells, table.cells)) return;
      // Parted into groups, the header of the values is no longer in the table, so it names the axis.
      const titled = long && now.settings.valueTitle === null && long.value.length <= VALUE_TITLE_LENGTH ? { valueTitle: long.value.trim() } : undefined;
      const drawn = kind && sameValue(now.settings, settings) ? kind : now.settings.kind;
      if (titled || drawn !== now.settings.kind) now.takeWithChart(next, drawn, "tidy", titled); else now.editTable(next, { key: "tidy" });
    }, "computing");
  }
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
      await showPreview(next, entry === "table" ? batchLabel : undefined);
    }, "computing");
  }
  async function showPreview(next: Pick<Around, "plan" | "files">, batch?: string) {
    const result = await prepare(next.plan, next.files, batch);
    if (!result) return;
    setPlan(next.plan); setFiles(next.files);
    setPreview(result); setDirty(false); onPreview();
  }
  /** Save the grid as a revision in one step, and give its id; the draft is untouched when that fails. */
  async function saveTable() {
    let revision: string | null = null;
    await run(async () => {
      const { source, unplaced } = await readTable();
      const result = source && await prepare(source.plan, source.files, batchLabel);
      if (!result) return;
      const next = await applied(result);
      await accept(next, chartTableEntry ? next.tables?.find((item) => item.tableType === table.tableType)?.revisionId : undefined, true);
      setExclusionsDropped(unplaced);
      revision = next.revisionId;
    }, "saving");
    return revision;
  }
  /**
   * Leave out every observation without a value, or keep them all again. What is applied already
   * becomes a revision at once; a draft gets its preview.
   */
  function leaveOutMissing(on: boolean) {
    planned({ ...plan, missingReason: on ? tt("missingReason") : undefined });
  }
  function planned(next: PreparationPlan) {
    void run(async () => {
      if (dirty || preview) return showPreview({ plan: next, files });
      const result = await prepare(next, files);
      if (result) await accept(await applied(result));
    }, "saving");
  }
  const sourceName = (name: string) => name === PASTED_TABLE ? tt("pastedTable") : name;

  function edit(next: PreparationPlan) {
    setCancelled(false);
    setPlan(next); setPreview(null); setDirty(true);
  }
  /** Choose which values are independent; unlike the rest of the plan it is one step of the history. */
  function chooseUnit(unit: PreparationPlan["analysisUnit"]) {
    const next = { ...plan, analysisUnit: unit };
    edits.record({ ...work, around: { ...around, plan: next } }, { key: "analysisUnit" }, true);
    edit(next);
  }
  /** Exclude an observation for a reason, or take its exclusion back (null). */
  function exclude(observation: { id: string; lineage: { row: number; column: string }[] } | undefined, because: string | null) {
    if (!observation) return;
    if (entry === "files") {
      const others = plan.exclusions.filter((item) => item.observationId !== observation.id);
      edit({ ...plan, exclusions: because ? [...others, { observationId: observation.id, reason: because }] : others });
      return;
    }
    // Of a table, the cell is what stays the same when it is edited, so the grid keeps the exclusion.
    const applied = !beside && lastApplied.entry === "table" ? lastApplied.table : null;
    const listed = preview || (applied && sameTable(applied, table)) ? table.cells[0] : [];
    const cell = observation.lineage[0];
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
    const { saved, locked } = await savedTableOf(projectId, next, nextBeside);
    if (saves && saved) edits.load((now) => rebaseSteps(now, table, saved));
    // The steps lead back to tables and plans of the revision before.
    else edits.restart(next.revisionId !== view?.revisionId || nextBeside !== beside);
    forgetHandoff(projectId);
    if (next.revisionId !== view?.revisionId) moveDesktopDrafts(projectId, view?.revisionId ?? null, next.revisionId);
    setView(next); setLocked(locked); setBeside(nextBeside); setPreview(null);
    setCancelled(false); setRestored(false);
    setFiles([]); setDirty(false); onAccept();
    setParked(null); setTableProblem(null); setExclusionsDropped(0); setExcludeRefused(false);
    setTableNotice(undefined); setSourceRows(null); setOpenedFiles([]);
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

  /** Apply the preview on the screen as a revision. */
  const applyPreview = () => run(async () => {
    await accept(await applied(preview!), null, entry === "table");
    onApplied();
  }, "saving");
  /** Save the files as they are set, without looking at their preview first; the step can be undone. */
  const applyFiles = () => run(async () => {
    const result = preview ?? await prepare(plan, files);
    if (!result) return;
    await accept(await applied(result)); onApplied();
  }, "saving");
  const stepRevision = (direction: "undo" | "redo") => run(async () => accept(await researchApi.history(projectId, direction, view!.revisionId!)));
  /** Read what is saved again; a draft stays. */
  const reload = () => run(async () => { const latest = await researchApi.get(projectId); setView(latest); if (!dirty && !preview) await accept(latest); });
  /** Leave the draft for what is saved, or for a table kept beside it. */
  const discard = (leaveFor: string | null) => run(() => leaveFor ? openSaved(leaveFor) : accept(view!, beside));
  const cancelPreview = () => { previewAbort.current?.abort(); setCancelled(true); };
  /** Take the table as edited; the step is one of the history, with what the chart has chosen for a group that is renamed. */
  function editTable(next: TableDraft, label: Parameters<typeof edits.record>[1]) {
    // Pairs are shown as pairs: in another chart they would stand, and be compared, as independent values.
    if (next.replicates === "paired_rows" && table.replicates !== "paired_rows" && settings.kind !== pairedKind) return takeWithChart(next, pairedKind, "replicates");
    const renamed = renamedSince(work, edits.stack.undo, next);
    const state = { ...work, table: renamed?.table ?? next, settings: renamed ? withRenamedGroup(settings, renamed.from, renamed.to) : settings };
    edits.record(state, label);
    changeTable(state.table); setSettings(state.settings);
  }
  /** Reads each row of the table as a pair and shows them so, as one step that undo takes back. */
  function pairRows() {
    takeWithChart({ ...table, replicates: "paired_rows" }, pairedKind, "replicates");
  }
  /** The table read in another way and the chart that shows it, as one step. */
  function takeWithChart(next: TableDraft, kind: ChartSettings["kind"], key: "replicates" | "tableType" | "tidy", titled?: Pick<ChartSettings, "valueTitle">) {
    const nextSettings = { ...settings, ...changedKind(settings, kind), ...titled };
    edits.record({ ...work, table: next, settings: nextSettings }, { key });
    changeTable(next); setSettings(nextSettings);
  }
  /** Opens the question what the rows below the names are, if the table is still the one it was asked of. */
  function askWhatLabelsAre(of: TableDraft, found: TableProposal) {
    if (found.labels && found.header && latest.current.table === of) setLabelQuestion({ cells: of.cells, found: { ...found, header: found.header, labels: found.labels } });
  }
  /** How the table is read with what the user says of its rows and names. */
  async function askLabels(cells: string[][], roles: (LabelRole | null)[], names: string[] | null) {
    const found = await researchApi.proposal(projectId, cells, { roles, ...(names && { names }) });
    return { ...found, header: found.header!, labels: found.labels! };
  }
  /** Takes the names into the header and the rows of labels out, as one step that undo takes back to the question. */
  function takeLabels(cells: string[][], { tableType, kind, replicates, header, labels: { measure } }: LabelledTable, roles: LabelRole[]) {
    setLabelQuestion(null);
    if (table.cells !== cells) return;
    const gone = roles.flatMap((role, at) => role === "data" ? [] : [at + 1]);
    const moved = <T extends { row: number }>(marks: T[] | undefined) => marks && orNone(marks.filter(({ row }) => !gone.includes(row))
      .map((mark) => ({ ...mark, row: mark.row - gone.filter((row) => row < mark.row).length })));
    const left = [[...header, ...cells[0]!.slice(header.length)], ...cells.slice(1).filter((_, at) => !gone.includes(at + 1))];
    const own = (row: string[]) => row.slice(0, header.length);
    const said = roles.slice(0, -1).flatMap((role, at) => role === "data" ? [own(cells[at + 1]!)] : []);
    const near = left.slice(1, roles.length + 1).map(own);
    const last = gone.at(-1);
    const kept = replicates ?? (fitsReplicates(tableType, table.replicates) ? table.replicates : "experimental_units");
    const { workbook } = table;
    const next: TableDraft = { ...table, tableType, replicates: kept, cells: left, origin: undefined,
      excluded: moved(table.excluded), struck: moved(table.struck),
      dataRows: orNone([...(table.dataRows ?? []).filter((row) => near.some((other) => sameValue(other, row)) && !said.includes(row)), ...said]),
      // The next version of the workbook is read in the same way while these cells stay as they are.
      workbook: workbook && (workbook.labels ? { ...workbook, labels: undefined, edited: true }
        : last ? { ...workbook, labels: { rows: cells.slice(0, last + 1).map((row) => own(row).map((cell) => cell.trim())), roles: roles.slice(0, last), names: header } }
          : sameValue(own(cells[0]!), header) ? workbook : { ...workbook, edited: true }) };
    // What stood above all columns is no longer in the table, so it names the axis.
    takeWithChart(next, kind ?? settings.kind, "tableType", settings.valueTitle === null && measure?.trim() ? { valueTitle: measure.trim() } : undefined);
    // Without its labels it can be a list of names and values, or records.
    if (tableType === "column" && !replicates) { confirmedNames.current = left; setUnread(left); }
  }
  function takeProposal({ tableType, kind, replicates, header, long, records }: TableProposal) {
    if (records) return readTableAs("records");
    // The repeats of a series under the one name they share, as the grid knows them.
    if (header) return takeWithChart({ ...table, tableType, cells: [[...header, ...table.cells[0]!.slice(header.length)], ...table.cells.slice(1)],
      ...(replicates ? { replicates } : {}), origin: undefined, workbook: table.workbook && { ...table.workbook, edited: true } }, kind ?? settings.kind, "tableType");
    if (long) return readTableAs(long, kind ?? undefined);
    if (replicates && kind) return takeWithChart({ ...table, tableType, replicates }, kind, "tableType");
    if (!kind) return editTable({ ...table, tableType }, { key: "tableType" });
    if (tableType !== "column") return takeWithChart({ ...table, tableType }, kind, "tableType");
    if (kind !== settings.kind) editor.change(changedKind(settings, kind), true);
  }
  /** Reads a table that was just pasted as what it seems to be, as one step that undo takes back. */
  async function proposeTable(cells: string[][]) {
    if (!tableHasValues(cells) || numericFirstRow(cells)) return;
    // Without an answer it stays the plain table that it is.
    const { dataRows } = latest.current.table;
    const found = await (dataRows ? researchApi.proposal(projectId, cells, { dataRows }) : researchApi.proposal(projectId, cells)).catch(() => null);
    const now = latest.current;
    if (now.entry !== "table" || now.saving) return;
    // The names were just confirmed: they stand as they are.
    if (found?.header && !found.records && confirmedNames.current === cells) return;
    if (found?.labels) return now.table.cells === cells ? now.askWhatLabelsAre(now.table, found) : undefined;
    // Whoever has edited the table or chosen something meanwhile has said what it is.
    if (found && now.table.cells === cells && now.table.tableType === "column" && sameValue(now.settings, settings)) now.takeProposal(found);
  }
  const current = {
    work, askWhatLabelsAre, table, plan, view, settings, entry, editTable, takeWithChart, takeProposal, saving: busy && operation === "saving",
    worked: tableHasValues(table.cells) || edits.stack.undo.length + edits.stack.redo.length > 0,
  };
  const latest = useRef(current);
  useEffect(() => { latest.current = current; });
  // Asked once the table is on the screen: an answer that comes before would find another one there.
  useEffect(() => {
    if (unread) void proposeTable(unread);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [unread]);
  const readPrism = async (file: File) => {
    let found: Awaited<ReturnType<typeof researchApi.prism>> | null = null;
    await run(async () => { found = await researchApi.prism(projectId, file); });
    return found;
  };

  const data = preview?.data ?? view?.data;
  /** What the project holds that opens here: the measurements, and the tables kept beside them. */
  const holdings = [
    ...(view?.measurementsId ? [{ name: "measurements" as const, revisionId: view.measurementsId }] : []),
    ...(view?.tables ?? []).map(({ tableType, revisionId }) => ({ name: tableType, revisionId })),
  ];
  return {
    projectId, opened, view, preview, data, beside, laterTables: (view?.laterTables ?? 0) + Number(locked), holdings, entry, table, struck, plan, files, openedFiles, columns, sourceRows, workbooks, parked, chartTableEntry, draftTable,
    comparable, takeWorkbook, dirty, restored, busy, operation, error, previewRunning, cancelled, tableProblem, tableNotice, exclusionsDropped, excludeRefused, prismOpened, offeredPrism, pasted,
    labelQuestion, askLabels, takeLabels, leaveLabels: () => setLabelQuestion(null),
    edits, editor, run, edit, chooseUnit, editTable, proposeTable, pairRows, readTableAs, leaveOutMissing, exclude, chooseEntry, inspectSources, openPrism, readPrism, openSaved, previewPreparation, cancelPreview, applyPreview, applyFiles, saveTable,
    accept, stepRevision, reload, discard, sourceName,
  };
}
export type ResearchProject = ReturnType<typeof useResearchProject>;
