"use client";

import FileDownloadOutlinedIcon from "@mui/icons-material/FileDownloadOutlined";
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import { Alert, Box, Button, Chip, Collapse, MenuItem, Paper, Skeleton, Stack, TextField, Tooltip, Typography } from "@mui/material";

import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { CHART_HEIGHT } from "@/components/common/render-plan-option";
import { desktopDraftValue, useDesktopDraft } from "@/components/layout/desktop-session";
import { layers, pairedKind } from "@/domain/capabilities";
import { changedKind, chartChoices, newChartSettings, settingsOfChart, storedChartSettings, type ChartData, type ChartSettings } from "@/domain/chart-settings";
import { densePointThreshold } from "@/domain/chart-render-contract";
import { sameValue, type EditStack } from "@/domain/edit-history";
import type { RenderPlan } from "@/domain/render-plan";
import { hasInexactIntervals } from "@/domain/research-analysis";
import type { ChartDraftInput, ChartDraftSource, ChartHistory, ChartOrigin, DraftTable, DrawnChart, PeakFit, ScientificChart, ScientificChartSpec } from "@/domain/research-charts";
import { askedPeakFit } from "@/domain/research-charts";
import { shownUnit, sourceCell } from "@/domain/research-preparation";
import { letter } from "@/domain/table-draft";
import { InBar } from "@/features/workspace/shared/bar-places";
import type { ChartEditor } from "@/features/workspace/shared/chart-editor";
import { LaterWork } from "@/features/workspace/shared/later-work";
import { tableOffer, type TableReading } from "@/features/workspace/shared/table-offer";
import type { TraceStore } from "@/features/workspace/shared/trace";
import { COLUMN_HEIGHT, ownScroll } from "@/features/workspace/shared/own-scroll";
import { ChartTestResults, TestNotices } from "@/features/workspace/shared/research-chart-results";
import { isRefusal } from "@/lib/api/labviz-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { useRefusalText } from "@/lib/use-refusal-text";
import { ChartComparisons, hasComparisons } from "./chart-comparisons";
import { ChartPartLayer } from "./chart-part-layer";
import type { ChartPart, Drawn } from "./chart-parts";
import { ChartResultLine, RESULT_LINE_HEIGHT } from "./chart-result-line";
import { dataEnds, drawnPeaks, PeakPlacer, withoutPeak, withPeak } from "./chart-peaks";
import { ChartTypePreview, ChartTypeStrip, useLackText } from "./chart-type-strip";
import { missingRoles } from "./chart-types";
import { CopyFigure } from "./copy-figure";
import { ChartNumbers, ChartXYResults } from "./chart-numbers";
import { ResearchChartSettings } from "./research-chart-settings";
import { SavedChartExports, SavedChartSource } from "./saved-chart-details";
import { TraceNumbers } from "./trace-numbers";
import { useChartDraft } from "./use-chart-draft";
import { useChartTypes } from "./use-chart-types";
import { useTypePictures } from "./use-type-pictures";
import { useChartTrace } from "./use-chart-trace";

/** The values above which a change is drawn when it is asked for (V2.7 plan, M3b); a first chart comes unasked. */
export const LIVE_VALUES = 10_000;

/**
 * A saved chart and what it was opened with. It is shown as it was saved for as long as the
 * settings, the table and the revision are still those; any change draws a new one.
 */
type Opened = {
  chart: ScientificChart; settings: ChartSettings | null; revisionId: string | null;
  /** Null when it has none a browser can hold; the frozen picture is shown then. */
  plan?: RenderPlan | null;
  /** The drawing it was saved from: its numbers stay on the screen without being fetched again. */
  drawn?: DrawnChart["chart"];
};

/** Whether settings ask for the same chart: whether its fit parameters are shown, or which control is named in a chart that marks none, is no part of it. */
const sameChart = (a: ChartSettings, b: ChartSettings) => sameValue(...[a, b].map((one) => ({ ...one, showFitParameters: null,
  control: one.marks || !one.base || one.base.spec.marks ? one.control : null })) as [object, object]);
const interactive = (chart: ScientificChart) => chart.hasPlan && chart.observations <= densePointThreshold;
const UNFOLD_MS = 220;
const reducible = { "@media (prefers-reduced-motion: reduce)": { transition: "none" } };

export function ResearchChartWorkspace({ projectId, editor, revisionId, table = null, values = 0, saveTable, active = true, pending, unapplied = false, loading = false, onApply, restored: restoredData = false,
  place = "table", onNameColumn, onSaved, onColumns, onChart, onReadTable, trace, refreshKey = 0, mapping, groups = [], levels = [], times, fitGroupCount, onPairRows }: Partial<ChartData> & {
  projectId: string; editor: ChartEditor; revisionId: string | null; active?: boolean; onSaved?: () => void; refreshKey?: number;
  /** Told what the figure says of the table: the names of its columns in its order, their numbers, and the colours of its groups. */
  onColumns?: (found: { columns?: string[]; numbers: NonNullable<ScientificChart["columnNumbers"]>; colors: Map<string, string>; current: boolean } | null) => void;
  /** What is marked in the figure and in the grid beside it; none while there is no grid. */
  trace?: TraceStore;
  /** Told which saved chart is on the screen. */
  onChart?: (chart: ChartOrigin | null) => void;
  /** Reads each row of the two columns as a pair and shows them so; absent where the table has other columns. */
  onPairRows?: () => void;
  /** Reads a refused table as what it seems to mean. */
  onReadTable?: (reading: TableReading) => void;
  /** The table as edited since the revision; null while the revision is what is on the screen. */
  table?: DraftTable | null; values?: number;
  /** Saves that table and gives its revision; null when it could not be saved, which it says itself. */
  saveTable?: () => Promise<string | null>;
  /** What is on the screen cannot be drawn: nothing is there yet, or (`unapplied`) files wait to be applied. */
  pending: boolean; unapplied?: boolean;
  /** Files are being read or saved: what they lack is not known yet. */
  loading?: boolean;
  /** Applies the files that wait, as they are set. */
  onApply?: () => void;
  /** The data on the screen are a draft of an earlier time. */
  restored?: boolean;
  /** Whether the data are a table or files, and what leads to the field where a column of files gets a role. */
  place?: "table" | "files"; onNameColumn?: (role: string) => void;
}) {
  const zh = useLocale().startsWith("zh");
  const t = (en: string, cn: string) => zh ? cn : en;
  const text = useTranslations("researchChart");
  const settingsText = useTranslations("chartSettings");
  const sayLack = useLackText();
  const language = zh ? "zh" : "en";
  const refusalText = useRefusalText();
  const { settings, setSettings } = editor;
  const [history, setHistory] = useState<ChartHistory>({ charts: [], later: 0 });
  const [opened, setOpened] = useState<Opened | null>(null);
  const [selection, setSelection] = useState<{ of: string; ids: string[] } | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<{ tableSaved?: boolean; cause: unknown } | null>(null);
  const [saveAsked, setSaveAsked] = useState(false);
  // The part of the figure whose settings are open, and the one pointed at in the figure or in its list.
  const [part, setPart] = useState<ChartPart | null>(null);
  const [hovered, setHovered] = useState<ChartPart | null>(null);
  const [resultsOpen, setResultsOpen] = useState(false);
  /** The files were asked for: their buttons are to be shown once the chart is saved. */
  const [filesAsked, setFilesAsked] = useState(false);
  const files = useRef<HTMLDivElement>(null);
  /** The place of a new peak is being chosen in the figure of this chart, table and fit, and of no other. */
  const [placingIn, setPlacingIn] = useState<{ chart?: string; source: ChartDraftSource | null; kind: string; fit: PeakFit } | null>(null);
  /** How the peaks would be fitted by the option that is pointed at. */
  const [peek, setPeek] = useState<PeakFit | null>(null);
  const resultsId = useId();
  // What the unsaved table, or the saved chart `of`, offers the settings, as the server last read it.
  const [read, setRead] = useState<{ of: string | null; data: DrawnChart["data"] } | null>(null);
  const [recoveredDraft] = useState(() => desktopDraftValue(`chart:${projectId}`) as { selectedChartId?: string | null; selectedChartOffset?: number } | undefined);
  const initialSelection = useRef(recoveredDraft?.selectedChartId);
  const initialOffset = useRef(recoveredDraft?.selectedChartOffset ?? 0);

  const chart = opened?.chart ?? null;
  const savedSpec = chart?.spec as ScientificChartSpec | undefined;
  useEffect(() => { if (chart) initialOffset.current = chart.offset; }, [chart]);
  const savedGroups = chart?.revisionId === revisionId && savedSpec && layers[savedSpec.kind]?.xAxis === "numeric" ? chart!.groups.length : undefined;
  /**
   * A chart of older data stays with them whatever is changed in it, until the current ones are asked
   * for or the table is edited: what the types show before a click is what is there after it.
   */
  const older = opened?.settings && table === null && opened.revisionId === revisionId && opened.chart.revisionId !== revisionId
    && sameValue(settings.base, opened.settings.base) ? opened.chart : null;
  const dataOf = older?.id ?? null;
  const onData = useCallback((found: DrawnChart["data"]) => setRead({ of: dataOf, data: found }), [dataOf]);
  const known = read !== null && read.of === dataOf ? read.data : null;
  const data: ChartData = (table || older) && known ? { ...known, fitGroupCount: known.groups.length }
    : { mapping, groups, levels, times, fitGroupCount: fitGroupCount ?? savedGroups };
  const choices = chartChoices(settings, data, language);
  const { spec } = choices;
  // Of a revision the roles are known; what an unsaved table lacks, the answer to its draft says.
  const drawable = spec !== null && (older !== null || (!pending && (table !== null || (revisionId !== null && !choices.missingRoles))));
  const source: ChartDraftSource | null = useMemo(() => dataOf ? { chartId: dataOf } : table ? { table } : revisionId ? { revisionId } : null, [dataOf, table, revisionId]);
  const unchanged = opened !== null && opened.settings !== null && table === null && opened.revisionId === revisionId && sameChart(settings, opened.settings);

  const [restored, setRestored] = useState(false);
  if (restored && unchanged) setRestored(false);
  const state = unchanged ? "saved" : restored || restoredData ? "restored" : "notSaved";

  // What waits to be saved is drawn and compared to the end: large as it is, and while another tab is shown.
  const input = !(active || saveAsked) || busy || !drawable || unchanged ? null
    : JSON.stringify({ spec, ...source! } satisfies ChartDraftInput);
  const size = older?.observations ?? values;
  const live = saveAsked || size <= LIVE_VALUES;
  const draft = useChartDraft(projectId, input, live, onData, opened === null);

  useDesktopDraft(`chart:${projectId}`, projectId, { research: revisionId }, {
    ...settings,
    selectedChartId: chart?.id ?? recoveredDraft?.selectedChartId ?? null, selectedChartOffset: chart?.offset ?? recoveredDraft?.selectedChartOffset ?? 0,
    openedSettings: opened?.revisionId === revisionId ? opened.settings : null,
    unsaved: !unchanged && !sameValue(settings, newChartSettings()),
  }, (stored) => {
    const kept = storedChartSettings(stored);
    // The chart they were of cannot be opened here, as one that a later version saved: only changes not saved are kept.
    const gone = !!stored.selectedChartId && active && chart?.id !== stored.selectedChartId;
    if (gone && stored.unsaved === false) return;
    // Until 2.6 a saved chart was shown beside controls of its own. Those never used are the chart's now.
    if (!stored.openedSettings && sameValue(kept, newChartSettings())) return;
    setSettings(kept);
    if (stored.unsaved !== false) setRestored(true);
    setOpened((old) => old && { ...old, settings: stored.openedSettings && !gone ? storedChartSettings(stored.openedSettings) : null });
    const { history: older } = stored as { history?: EditStack<ChartSettings> | null };
    if (older) editor.takeOver(older);
  }, !active || !busy, active && busy);

  // Read when an answer arrives, which is after the settings or the table may have been changed.
  const latest = useRef(editor);
  useEffect(() => { latest.current = editor; });
  useEffect(() => {
    if (!active) return;
    let mounted = true;
    researchChartApi.list(projectId).then(async (list) => {
      if (!mounted) return;
      const selected = (list.charts.find(({ id }) => id === initialSelection.current) ?? list.charts[0])?.id;
      const saved = selected ? await researchChartApi.get(projectId, selected, initialOffset.current) : null;
      if (!mounted) return;
      initialSelection.current = saved?.id; setHistory(list);
      if (!saved) return;
      // Settings nobody touched become those of the chart that is opened with the project.
      const own = settingsOfChart(saved, place === "table");
      const untouched = !latest.current.touched && sameValue(latest.current.settings, newChartSettings());
      if (untouched) setSettings(own);
      setOpened((old) => old?.chart.id === saved.id ? { ...old, chart: saved } : { chart: saved, settings: untouched ? own : null, revisionId });
    }).catch((cause: unknown) => {
      if (mounted) setError({ cause });
    }).finally(() => { if (mounted) setBusy(false); });
    return () => { mounted = false; };
    // Applying another revision does not open another chart.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, refreshKey, active]);

  const planOf = opened && active && opened.plan === undefined && interactive(opened.chart) ? opened.chart.id : null;
  useEffect(() => {
    if (!planOf) return;
    let mounted = true;
    const show = (plan: RenderPlan | null) => { if (mounted) setOpened((old) => old?.chart.id === planOf ? { ...old, plan } : old); };
    researchChartApi.plan(projectId, planOf).then(show, () => show(null));
    return () => { mounted = false; };
  }, [planOf, projectId]);

  async function run(action: () => Promise<void>) {
    setBusy(true); setError(null);
    try { await action(); } catch (cause) { setError({ cause }); }
    finally { setBusy(false); }
  }
  const openChart = (id: string) => run(async () => {
    const saved = await researchChartApi.get(projectId, id);
    const own = settingsOfChart(saved, place === "table");
    initialSelection.current = id;
    // The table may have been edited while the chart was fetched.
    latest.current.change(own, true);
    setOpened({ chart: saved, settings: own, revisionId }); draft.clear();
  });
  /** Leaves the open chart, whose choices any change of it goes on from, for today's defaults. */
  function newChart() {
    initialSelection.current = null;
    editor.change(newChartSettings(), true);
    setOpened(null); draft.clear();
  }
  const turnPage = (offset: number) => run(async () => {
    const page = await researchChartApi.get(projectId, chart!.id, offset);
    setOpened((old) => old && { ...old, chart: page });
  });

  /** Saving it again would change nothing: neither its words nor its numbers. */
  const savedAsItIs = unchanged && savedSpec?.locale === language && !(chart?.analysis && hasInexactIntervals(chart.analysis));
  // A chart is saved of the applied data only.
  const canSave = drawable && !older && !busy && !savedAsItIs && !draft.error;
  /** The revision of an edited table, then its chart: what is on the screen, in one step. */
  async function save() {
    await run(async () => {
      const drawn = draft.current ? draft.view : null;
      const revision = table ? await saveTable!() : revisionId;
      if (!revision) return;
      let created: ScientificChart;
      try { created = await researchChartApi.create(projectId, revision, spec!); }
      catch (cause) { setError({ tableSaved: table !== null, cause }); return; }
      initialSelection.current = created.id;
      const same = drawn?.chart.resultSha256 === created.resultSha256 ? drawn : null;
      setOpened({ chart: created, settings, revisionId: revision, plan: same?.plan, drawn: same?.chart });
      setHistory((old) => ({ ...old, charts: [created, ...old.charts] }));
      draft.clear(); onSaved?.();
    });
  }
  /** Files are of a saved chart: it is saved first, then its files are shown. */
  function askFiles() {
    setFilesAsked(true); setResultsOpen(true);
    if (!unchanged) setSaveAsked(true);
  }
  useEffect(() => {
    if (!filesAsked || saveAsked) return;
    // Once the results are unfolded. A chart that could not be saved has no files, and says why.
    const timer = setTimeout(() => {
      setFilesAsked(false);
      files.current?.scrollIntoView({ block: "center", behavior: window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      files.current?.querySelector("a")?.focus({ preventScroll: true });
    }, UNFOLD_MS + 20);
    return () => clearTimeout(timer);
  }, [filesAsked, saveAsked]);
  // A click between a change and its figure saves once that is there with its comparison: what is
  // saved was seen, and a comparison that is refused does not leave a saved table without its chart.
  const saveNow = saveAsked && !draft.drawing && !draft.pending;
  const saving = useRef(false);
  useEffect(() => {
    if (!saveNow || saving.current) return;
    saving.current = true;
    const done = () => { saving.current = false; setSaveAsked(false); };
    void (canSave ? save() : Promise.resolve()).then(done);
  });

  // Until the first drawing of a change is there, the chart it started from stays.
  const drawn = unchanged ? null : draft.view;
  const shownSpec = (drawn?.chart.spec ?? savedSpec) as ScientificChartSpec | undefined;
  const shownChart = drawn?.chart ?? chart;
  const plan = drawn ? drawn.plan : opened?.plan;
  const partNames = useMemo(() => ({ groups: shownChart?.groups.map(({ label }) => label) ?? [],
    levels: (shownSpec?.categoryStyles ?? []).flatMap(({ group }) => group ?? []) }), [shownChart, shownSpec]);
  const upToDate = unchanged || draft.current;
  const outdated = !upToDate && !busy;
  const computing = draft.drawing || draft.pending;
  // A figure of another type, with its numbers, is not left standing for one that cannot be drawn.
  const dataPlace = older ? "chart" : place;
  const lacking = missingRoles(settings.kind, data.mapping, dataPlace === "files");
  const straight = [shownChart?.peakFit, ...(shownChart?.offsetCurves?.peakFit?.map(({ fit }) => fit) ?? [])].filter((fit) => !!fit);
  const unnamed = !upToDate && !busy && !loading && !draft.drawing && !draft.error && (table || older ? known !== null : revisionId !== null || unapplied) ? lacking : [];
  const blank = unnamed.length > 0 || (!!draft.error && !upToDate && !!shownSpec && shownSpec.kind !== settings.kind);
  const pairable = !!onPairRows && dataPlace === "table" && missingRoles(pairedKind, data.mapping).length > 0;
  const types = useChartTypes({ projectId, source, place: dataPlace, data, onData, settings, language, known: older ? known !== null || !!draft.error : !table || known !== null || !!draft.error, live: size <= LIVE_VALUES,
    idle: active && (!pending || older !== null) && !busy && !saveAsked && !computing, shown: upToDate ? plan ?? null : null, kept: unchanged, settled: upToDate || !!draft.error || blank,
    onTake: (kind) => { if (pairable && kind === pairedKind) onPairRows!(); else if (kind !== settings.kind) editor.change(changedKind(settings, kind), true); } });
  const peaks = useMemo(() => drawnPeaks(shownChart?.peakFit?.components, plan), [shownChart, plan]);
  const span = useMemo(() => dataEnds(plan), [plan]);
  const peekSpec = !peek || !spec ? null : spec.peakFit ? { ...spec, peakFit: askedPeakFit(peek) }
    : spec.offset?.peakFit ? { ...spec, offset: { ...spec.offset, peakFit: askedPeakFit({ ...peek, positions: null }) } } : null;
  const peekInput = peekSpec && source ? JSON.stringify({ spec: peekSpec, ...source }) : null;
  const peeked = useTypePictures({ projectId, wanted: peekInput ? { [settings.kind]: peekInput } : {}, order: [settings.kind], idle: active && !busy && !computing && size <= LIVE_VALUES, drawn: null })[settings.kind];
  // One that was taken stays until its figure is drawn.
  const peekPlan = peekInput && peeked?.of === peekInput && !(upToDate && sameValue(peek, settings.peakFit)) ? peeked.plan : null;
  const setPeakFit = (peakFit: PeakFit) => editor.change({ peakFit }, true);
  const placing = placingIn !== null && placingIn.source === source && placingIn.chart === chart?.id && placingIn.kind === settings.kind && sameValue(placingIn.fit, settings.peakFit);
  // It ends there: coming back does not begin it again.
  if (placingIn && !placing) setPlacingIn(null);
  const setPlacing = (on: boolean, fit = settings.peakFit) => setPlacingIn(on ? { chart: chart?.id, source, kind: settings.kind, fit } : null);
  // The last comparison keeps its place, unseen, while the next is computed: no old p is shown.
  // Saving asks for nothing, and what it saves is what is drawn.
  const resultsAreCurrent = unchanged || ((draft.current || (busy && saveAsked)) && !draft.view?.pending);
  const compared = unchanged ? chart : draft.compared?.chart ?? (drawn ? null : chart);
  const analysis = resultsAreCurrent && !(draft.error && !unchanged) ? compared?.analysis : null;
  const comparisonNames = compared && "revisionId" in compared && compared.revisionId !== revisionId ? {}
    : { group: data.mapping?.group, factorB: data.mapping?.factorB, x: data.mapping?.x };
  const nameOf = (item: ScientificChartSpec) => item.title || layers[item.kind].short[language];
  const showFit = settings.showFitParameters ?? (unchanged && savedSpec?.fit ? interactive(chart!) : true);
  const fitInPlan = showFit && shownSpec?.locale === language && !!plan?.panels.some((panel) => panel.parameterTables?.length);

  // Those of a saved chart are of the table only while its revision is the one in the grid.
  const ofTable = older ? null : drawn || opened?.revisionId === revisionId && chart?.revisionId === revisionId ? shownChart : null;
  useEffect(() => {
    onColumns?.(ofTable ? { columns: drawn?.columns, numbers: ofTable.columnNumbers ?? [], current: upToDate,
      colors: new Map(((ofTable.spec as ScientificChartSpec).categoryStyles ?? []).flatMap(({ group, color }) => group && color ? [[group, color] as const] : [])) } : null);
  }, [onColumns, ofTable, drawn, upToDate]);
  const savedChart = unchanged ? chart : null;
  useEffect(() => {
    onChart?.(savedChart && { seed: (savedChart.spec as ScientificChartSpec).jitterSeed, sha256: savedChart.resultSha256, revisionId: savedChart.revisionId });
  }, [onChart, savedChart]);

  const tracing = useChartTrace({ trace, projectId, saved: active && unchanged && plan ? chart!.id : null, sha: shownChart?.resultSha256,
    draft: drawn, compared: draft.view?.pending ? draft.compared : null, current: upToDate && ofTable !== null });
  function openPart(next: ChartPart | null, mark?: Drawn | null) { setPart(next); tracing.choose(mark ? tracing.entryOf(mark) : null); }

  const figure = drawn ? "draft" : chart?.id ?? "";
  const selected = tracing.knows ? tracing.selected : selection?.of === figure ? selection.ids : [];
  const selectedRow = drawn ? undefined : chart?.rows.find((row) => row.id === selected[0]);
  const selectedCell = selected[0] && !older ? drawn?.cells[selected[0]] : undefined;
  function selectObservations(ids: string[]) {
    setSelection({ of: figure, ids });
    if (drawn || !chart || chart.rows.some((row) => row.id === ids[0])) return;
    researchChartApi.getWithObservation(projectId, chart.id, ids[0]!).then((next) => {
      setOpened((old) => (old?.chart.id === next.id ? { ...old, chart: next } : old));
    }, (cause: unknown) => setError({ cause }));
  }

  // Values of a file without a group are drawn as undeclared; nobody may have meant them to be.
  const ungrouped = dataPlace === "files" && onReadTable && !older && !blank && !draft.error && shownChart && shownChart.groups.length > 1
    ? shownChart.groups.find(({ label }) => label === null)?.observations ?? 0 : 0;
  // A peak that the data do not show is told by its place, and can be given up there.
  const unseen = draft.error as { code?: string; params?: { x?: string } } | null;
  const refusedPeak = settings.peakFit.positions && ["peaks-indistinct", "peaks-outside"].includes(unseen?.code ?? "") ? Number(unseen?.params?.x) : null;
  // Where they cannot be found, the figure comes without peaks, and they are placed in it.
  const unfound = choices.takes("peakFit") && !settings.peakFit.positions && ["peaks-many", "fit-nonconvergent", "fit-too-few"].includes(unseen?.code ?? "");
  function placeThem() {
    const fit = { ...settings.peakFit, positions: [] };
    setPeakFit(fit); setPlacing(true, fit);
  }
  const refusal = !!draft.error && <Alert severity="error" data-testid="chart-refusal" action={refusedPeak !== null
    ? <Button color="inherit" size="small" onClick={() => setPeakFit(withoutPeak(settings.peakFit, [], refusedPeak))}>{text("removePeak")}</Button>
    : unfound ? <Button color="inherit" size="small" onClick={placeThem}>{text("placePeaks")}</Button> : isRefusal(draft.error) ? onReadTable && tableOffer(draft.error, onReadTable, busy)
    : <Button color="inherit" size="small" onClick={draft.redraw}>{text("retry")}</Button>}>
    {text(draft.current ? "resultsNotComputed" : "notDrawn", { reason: refusalText(draft.error) })}</Alert>;

  return <Box data-testid="research-charts" sx={{ display: "grid", gap: 2, alignItems: "start", minWidth: 0, gridTemplateColumns: "minmax(0,1fr)",
    "@media (min-width:1200px)": { gridTemplateColumns: "minmax(0,1fr) 288px" } }}>
    {/* Left of undo and details: what comes and goes here moves no button from under the pointer. */}
    {active && <InBar place="state">
      {(shownChart || table) && <Tooltip describeChild title={text(`${state}Here`)}><Chip size="small" variant="outlined" data-testid="chart-state" color={unchanged ? "success" : "default"} label={text(state)} /></Tooltip>}
      {size > LIVE_VALUES && !unchanged && <Button size="small" variant="outlined" disabled={!drawable || busy || saveAsked || draft.drawing || draft.current} onClick={draft.redraw}>{text("redraw")}</Button>}
    </InBar>}
    {/* Stays while another tab is shown: a copy that is on its way is not given up. */}
    <InBar place="actions"><CopyFigure projectId={projectId} source={unchanged ? { chart: chart!.id } : input && !draft.error && (live || draft.current) ? { draft: input } : null} away={!active} /></InBar>
    {active && <InBar place="actions">
      <Button size="small" variant="outlined" startIcon={<FileDownloadOutlinedIcon />} sx={{ "& .MuiButton-startIcon": { display: { xs: "none", sm: "inherit" } } }} disabled={saveAsked || !(canSave || unchanged)} onClick={askFiles}>{text("download")}</Button>
      <Button size="small" variant="contained" disabled={!canSave && !saveAsked} onClick={() => setSaveAsked(true)}>{saveAsked ? text("saving") : text("saveChart")}</Button>
    </InBar>}
    <Stack component="section" aria-label={text("figure")} spacing={1} sx={{ minWidth: 0 }}>
      {unapplied && !busy && !loading && <Alert severity="info" data-testid="chart-unapplied" action={onApply && <Button color="inherit" size="small" onClick={onApply}>{text("apply")}</Button>}>{text("unapplied")}</Alert>}
      {error && <Alert severity="error">{error.tableSaved ? text("tableSavedOnly", { reason: refusalText(error.cause) })
        : <>{t("Chart unavailable: ", "图表暂不可用：")}{refusalText(error.cause)}</>}</Alert>}
      <LaterWork of="charts" count={history.later} />
      {!blank && refusal}
      {/* The header of numbers is told beside the table; an exclusion that finds no value is told here, where its value would show. */}
      {!!drawn?.exclusionNotice && <Alert severity="warning" data-testid="chart-exclusions-unplaced">
        {text("exclusionsUnplaced", { cells: drawn.exclusionNotice.cells.map(([row, column]) => `${letter(column)}${row + 1}`).join(", ") })}</Alert>}
      {!!drawn?.unlike && !blank && <Alert severity="warning" data-testid="chart-unlike">{text("unlike", { names: new Intl.ListFormat(language, { type: "unit" }).format(drawn.unlike) })}</Alert>}
      {ungrouped > 0 && <Alert severity="info" data-testid="chart-ungrouped" action={<Button color="inherit" size="small" disabled={busy} onClick={() => onReadTable!("leftOut")}>{text("leaveOutUngrouped")}</Button>}>
        {text("ungrouped", { count: ungrouped })}</Alert>}
      {older && <Alert severity="info" data-testid="chart-older-data"
        // In a narrow window the button goes below the text.
        sx={{ flexWrap: "wrap", "& .MuiAlert-message": { flex: "1 1 200px" }, "& .MuiButton-root": { whiteSpace: "nowrap" } }} action={revisionId && !pending
        ? <Button color="inherit" size="small" onClick={() => { setOpened({ ...opened!, settings: null }); draft.clear(); }}>{text("useCurrentData")}</Button> : undefined}>
        {unchanged ? t("Historical chart: its data differ from the current research revision.", "历史图表：其数据版本与当前研究版本不同。") : text("olderData")}</Alert>}
      <Paper variant="outlined" aria-busy={computing} sx={{ p: { xs: 1, sm: 1.5 }, position: "relative", minWidth: 0 }}>
        {/* A drawing that is not of the table and settings any more steps back when the next takes long. */}
        <Box sx={{ opacity: outdated && !blank ? 0.4 : 1, transition: "opacity 180ms ease", transitionDelay: outdated ? "200ms" : "0ms", ...reducible }}>
          {!active ? null : blank ? <Stack data-testid="chart-missing" spacing={1.5} sx={{ minHeight: CHART_HEIGHT, alignItems: "center", justifyContent: "center", textAlign: "center", px: 2 }}>
            {unnamed.length === 0 ? refusal : <>
              <Typography role="status">{dataPlace === "files" ? settingsText("rolesMissing", { roles: unnamed.map((role) => settingsText(`role.${role}`)).join(zh ? "、" : ", ") })
                : sayLack({ roles: unnamed }, dataPlace)}</Typography>
              {dataPlace === "files" && onNameColumn && <Button variant="outlined" onClick={() => onNameColumn(unnamed[0]!)}>{settingsText("chooseColumn")}</Button>}
            </>}
          </Stack> : plan && shownSpec ? <RenderPlanChart label={nameOf(shownSpec)} onSelect={selectObservations} plan={plan}
            // Points whose cells are known are ringed over the drawing, which then stays as it is.
            selected={tracing.knows ? [] : selected} showParameterTables={!shownSpec.fit || fitInPlan}
            over={(canvas) => <>
              <ChartPartLayer chart={canvas} plan={plan} {...partNames} part={part} hovered={hovered} onHover={setHovered} onPart={openPart} tracing={tracing} />
              {placing && peaks && <PeakPlacer chart={canvas} plan={plan} ready={upToDate} onCancel={() => setPlacing(false)}
                onPlace={(x) => { setPlacingIn(null); setPeakFit(withPeak(settings.peakFit, peaks, x)); }} />}
            </>} />
            : chart && savedSpec && !planOf ? <Stack spacing={1}>
              {interactive(chart) && <Alert severity="warning" role="status">{t("Interactive view unavailable; showing the saved image.", "交互视图暂不可用，显示已保存的图片。")}</Alert>}
              <Box component="img" src={researchChartApi.artifact(projectId, chart.id, "png", false, true)}
                alt={nameOf(savedSpec)} sx={{ width: "100%", height: "auto", bgcolor: "white" }} />
            </Stack>
            : planOf || draft.drawing || busy || loading ? <Skeleton height={CHART_HEIGHT} variant="rounded" />
            : <Stack sx={{ height: CHART_HEIGHT, alignItems: "center", justifyContent: "center" }}>
              <Typography color="text.secondary">{text("figureHere")}</Typography></Stack>}
        </Box>
        {active && <ChartTypePreview of={types.preview ?? (peekPlan && { kind: settings.kind, plan: peekPlan })} />}
      </Paper>
      {selectedRow && <Typography role="status" variant="body2" data-testid="chart-selection">
        {selectedRow.sampleLabel ?? "?"} · {selectedRow.group ?? t("Undeclared group", "未声明分组")} · {selectedRow.value ?? "—"} {shownUnit(selectedRow.unit)} ·{" "}
        {selectedRow.lineage.map((cell) => sourceCell(cell, chart!.sources.find((source) => source.id === cell.sourceId)?.name ?? "")).join("; ")}
      </Typography>}
      {selectedCell && <Typography role="status" variant="body2" data-testid="chart-selection">
        {text("pointCell", { column: drawn!.columns[selectedCell[2]] ?? "", row: selectedCell[1] + 1 })}</Typography>}
      {/* The numbers are of the figure, not of a type that is only looked at. Their line is kept free before
          the first figure too: a press on a type during which it comes would otherwise end beside the type. */}
      <Box sx={{ minWidth: 0, minHeight: RESULT_LINE_HEIGHT, opacity: types.preview ? 0 : 1, transition: "opacity 140ms ease", ...reducible }}>
        {shownChart && shownSpec && !blank && <ChartResultLine projectId={projectId} chart={chart} drawn={drawn} spec={shownSpec} analysis={analysis ?? null} failed={!!draft.error && !unchanged}
          names={comparisonNames} language={language} current={!outdated} computing={computing} open={resultsOpen} onOpen={setResultsOpen} panel={resultsId}
          label={text(unchanged ? "resultsAndDownloads" : "results")} />}
      </Box>
      {/* One child of the column: what stands under the strip takes no room while there is nothing,
          and the room of its scroll bar is part of the page's margin. */}
      <Box sx={{ minWidth: 0 }}>
        {active && <Box sx={{ mb: -1 }}><ChartTypeStrip {...types.strip} pairable={pairable} disabled={busy} /></Box>}
        {shownChart && shownSpec && !blank && <>
          {analysis && <Stack spacing={1} sx={{ "&:not(:empty)": { pt: 2 } }}><TestNotices analysis={analysis} language={language} /></Stack>}
          <Collapse id={resultsId} in={resultsOpen} timeout={UNFOLD_MS} unmountOnExit role="region" aria-label={text("results")}
            sx={{ "@media (prefers-reduced-motion: reduce)": { transition: "none !important" } }}>
            <Stack spacing={2} sx={{ pt: 3, minWidth: 0 }}>
              {unchanged && <Box ref={files}><SavedChartExports projectId={projectId} chart={chart!} active={active} /></Box>}
              <Stack spacing={1} sx={{ minWidth: 0, ...(outdated && { visibility: "hidden" }) }}>
                <Typography variant="body2" data-testid="chart-counts">
                  {t("Observations", "观测")}: {shownChart.observations} · {t("Excluded", "已排除")}: {shownChart.excluded}
                  {unchanged && <> · {t("Research revision", "研究版本")}: {chart!.revisionId.slice(0, 8)}</>}
                </Typography>
                <ChartNumbers chart={shownChart} spec={shownSpec} language={language} />
                {(shownSpec.fit || shownSpec.auc) && <ChartXYResults projectId={projectId} chartId={chart?.id ?? ""} given={drawn?.chart ?? opened?.drawn}
                  showFit={!!shownSpec.fit && showFit && !fitInPlan} showAuc={!!shownSpec.auc} language={language} />}
              </Stack>
              {compared?.analysis && !(draft.error && !unchanged) && <Box sx={{ minWidth: 0, ...(!resultsAreCurrent && { visibility: "hidden" }) }}>
                <ChartTestResults noticesShown analysis={compared.analysis} normalisation={compared.normalisation} spec={compared.spec as ScientificChartSpec} language={language} names={comparisonNames} />
              </Box>}
              {unchanged && <SavedChartSource chart={chart!} active={active} busy={busy} selected={selected} onPage={turnPage} />}
            </Stack>
          </Collapse>
        </>}
      </Box>
    </Stack>
    <Stack sx={{ gap: 2, minWidth: 0, "@media (min-width:1200px)": { position: ownScroll.position, top: ownScroll.top, maxHeight: ownScroll.maxHeight } }}>
      {/* Positioned, so that what stands absolutely in it scrolls with it and does not make the page higher. */}
      <Paper component="section" variant="outlined" tabIndex={0} aria-label={text("settings")} sx={{ position: "relative", p: 1.5, minWidth: 0, "@media (min-width:1200px)": { minHeight: 0, overflowY: "auto", scrollbarWidth: "thin" } }}>
        {history.charts.length > 0 && <TextField select size="small" label={t("Saved charts", "已保存图表")} value={chart?.id ?? ""} fullWidth sx={{ mb: 1.5 }}
          disabled={busy} onChange={(e) => e.target.value === "new" ? newChart() : void openChart(e.target.value)}
          // The chart that is open can be chosen again, to leave the changes made since.
          slotProps={{ select: { onClose: (event) => {
            const id = (event.currentTarget as HTMLElement | null)?.dataset?.value;
            if (id && id === chart?.id && !unchanged) void openChart(id);
          } } }}>
          <MenuItem value="new">{text("newChart")}</MenuItem>
          {history.charts.map((item) => <MenuItem key={item.id} value={item.id}>{nameOf(item.spec as ScientificChartSpec)} · {item.id.slice(0, 8)}</MenuItem>)}
        </TextField>}
        <ResearchChartSettings disabled={busy} editor={editor} choices={choices} data={data} showFit={showFit} language={language}
          drawn={shownSpec} marksFit={compared?.marksFit ?? "all"} peaks={peaks} straight={straight.length > 0 && straight.every((fit) => fit.degree === 1)} onPairRows={pairable ? onPairRows : undefined} span={span} barWidth={shownChart?.bins?.width} curveStep={shownChart?.offsetCurves?.step} legend={!!plan?.panels[0]?.legend.length} rows={shownSpec?.heat?.show === "mean" ? shownChart?.heat?.rows : undefined} placing={placing} onPlacing={draft.error ? undefined : setPlacing} onPeek={setPeek} part={part} onPart={openPart} hovered={hovered} onHover={setHovered}
          numbers={part && <TraceNumbers part={part} tracing={tracing} language={language} current={part.kind === "test" ? resultsAreCurrent : upToDate} compared={resultsAreCurrent} />} />
      </Paper>
      {/* Below the figure, in a narrow window, the opened results hold the same comparisons. */}
      {compared?.analysis && !blank && !(draft.error && !unchanged) && hasComparisons(compared.analysis) && <Paper component="section" variant="outlined" tabIndex={0} aria-label={text("comparisons")} data-testid="chart-comparisons"
        sx={{ display: "none", position: "relative", p: 2, minWidth: 0, "@media (min-width:1200px)": { display: "block", flex: "none", maxHeight: `calc(${COLUMN_HEIGHT} * 0.36)`, overflowY: "auto", scrollbarWidth: "thin" }, ...(!resultsAreCurrent && { visibility: "hidden" }) }}>
        <ChartComparisons analysis={compared.analysis} language={language} />
      </Paper>}
    </Stack>
  </Box>;
}
