"use client";

import { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, Drawer, FormControlLabel, MenuItem, useMediaQuery, Paper, Stack, Switch, Tab, Tabs, TextField, Typography,
} from "@mui/material";
import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";
import { FigureArrangementPicker } from "./figure-arrangement-picker";
import { FigureCanvas } from "./figure-canvas";
import { FigureStatus } from "./figure-status";
import { figureFilesReady, figureWorkspaceState } from "./figure-workspace-state";
import { ResearchFigureInspector } from "./research-figure-inspector";
import { LegendField, ResearchFigurePanelEditor } from "./research-figure-panel-editor";
import {
  chartIdsOf, draftFromSpec, draftProblems, duplicatePanel, emptyDraft, figureEdit, figureOf, MAX_PANELS, movePanel, PANEL_LABELS, panelLayers, sameDraft, savedFigureName, shares, specFromDraft, samePlace, storedDraft, withChart, withCount, withMove,
  type DraftProblem, type FigureDraft, type PanelDraft,
} from "@/domain/figure-draft";
import { layerKinds, layers } from "@/domain/capabilities";
import type { EditLabel } from "@/domain/edit-history";
import { FIGURE_FONTS, isJournalPreset, type FigureFont } from "@/domain/figure-spec";
import { onScreen, type RenderPlan } from "@/domain/render-plan";
import type { Distance, FigureBoard, FigureBoardHistory, FigurePart, FigureSources } from "@/domain/research-figure-board";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { researchFigureApi, type FigureRedraw } from "@/lib/api/research-figure-api";
import { unseen } from "@/components/common/styles";
import { desktopDraftBase, desktopDraftValue, forgetDesktopDraft, useDesktopDraft } from "@/components/layout/desktop-session";
import { InBar } from "@/features/workspace/shared/bar-places";
import { GenerationProgress } from "@/features/workspace/shared/generation-progress";
import { LaterWork } from "@/features/workspace/shared/later-work";
import { ResearchLabelField } from "@/features/workspace/shared/research-label-field";
import { EditHistoryButtons, useEditHistory } from "@/features/workspace/shared/use-edit-history";
import { useRefusalText } from "@/lib/use-refusal-text";
import { useWorkspaceStore } from "@/lib/workspace-store";
import { HoldPlace } from "./hold-place";
import { OtherProjectChart } from "./other-project-chart";
import { useDraftRender } from "./use-draft-render";

/** The field that sets a part of the figure, by its `data-figure-field`. */
function fieldOf(part: FigurePart): string {
  return part.kind === "panelTitle" ? `panelTitle:${part.panel}` : part.kind === "note" ? `note:${part.index}` : part.kind;
}
/** Moves the focus to a field, and says whether it could: one in a drawer or section that opens takes a moment. */
function focusField(name: string): boolean {
  const field = document.querySelector<HTMLElement>(`[data-figure-field="${name}"]`);
  const target = field?.matches("button, [tabindex]") ? field : field?.querySelector<HTMLElement>('[role="combobox"], input, textarea');
  target?.focus();
  return !!target && document.activeElement === target;
}

/** The choice in the list of a panel's charts that leads to those of other projects. */
const OTHER_PROJECT = "other-project";
/** A chart of a counts or survival table, which belongs to no research revision. */
const fromTable = (kind?: string) => kind === "contingency" || kind === "survival";
const unsaved = (draft: FigureDraft, saved: FigureBoard | null) => !saved || !sameDraft(draft, draftFromSpec(saved.spec));

type FigureState = { draft: FigureDraft; saved: FigureBoard | null };
type FigureStep = { draft: FigureDraft; opened?: { board: FigureBoard | null } | null };

export function ResearchFigureWorkspace({ projectId, active = true, currentRevision, saveData, refreshKey, onSaved, onSelectAnalysis }: {
  active?: boolean; projectId: string; currentRevision: string | null; refreshKey: number;
  /** Saves the changed table and gives its revision; there while the table has changes this figure does not show. */
  saveData?: () => Promise<string | null>; onSaved?: () => void; onSelectAnalysis?: () => void;
}) {
  const wide = useMediaQuery("(min-width:1400px)");
  const figureText = useTranslations("figureAppearance");
  const canvasText = useTranslations("figureCanvas");
  const redrawText = useTranslations("figureRedraw");
  const generation = useTranslations("generation");
  // Only a project with a file has one.
  const quickPlot = useWorkspaceStore((state) => state.sourceKind) === "file";
  const zh = useLocale().startsWith("zh");
  const t = (en: string, cn: string) => zh ? cn : en;
  const language = zh ? "zh" : "en";
  const [catalog, setCatalog] = useState<FigureSources>({ charts: [], later: 0 });
  const [history, setHistory] = useState<FigureBoardHistory>({ boards: [], later: 0 });
  const historyRefresh = useRef({ projectId, refreshKey });
  const [editOpen, setEditOpen] = useState(true);
  const [readyPreview, setReadyPreview] = useState<FigureBoard | null>(null);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [saved, setSaved] = useState<FigureBoard | null>(null);
  const [draft, setDraft] = useState<FigureDraft>(emptyDraft);
  const [captureSample, setCaptureSample] = useState("");
  const [capturePanel, setCapturePanel] = useState(1);
  const [selectedPanel, setSelectedPanel] = useState(0);
  /** The panel that a chart of another project is being chosen for. */
  const [choosingFor, setChoosingFor] = useState<number | null>(null);
  const [inspectorSource, setInspectorSource] = useState<"layout" | "preview">("layout");
  const [previewPanel, setPreviewPanel] = useState(0);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [showPanelPreviews, setShowPanelPreviews] = useState(false);
  const [canvasOpen, setCanvasOpen] = useState(false);
  const [selectedPart, setSelectedPart] = useState<FigurePart | null>(null);
  const [wantedField, setWantedField] = useState<string | null>(null);
  const [appearanceOpen, setAppearanceOpen] = useState(false);
  const [inspectorTab, setInspectorTab] = useState("data");
  const [dirty, setDirty] = useState(false);
  // What the last redrawing did, told while its draft is the one shown.
  const [redrawn, setRedrawn] = useState<{ draft: FigureDraft; answer: FigureRedraw } | null>(null);
  const [busy, setBusy] = useState(false);
  const [operation, setOperation] = useState<"load" | "save" | "capture" | "retry" | "cancel" | "redraw">("load");
  const [cancelRequest, setCancelRequest] = useState<{ id: string; accepted: boolean } | null>(null);
  const generationAction = useRef<HTMLButtonElement>(null);
  const figureHeading = useRef<HTMLHeadingElement>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const refusalText = useRefusalText();
  // Only the plan's axes are used by the panel editor.
  const [sourceAxes, setSourceAxes] = useState<Record<string, RenderPlan["panels"][number]["axes"] | null>>({});
  const { title, axisMode, palette, fontSize, grid, pointRendering, labelStyle, labelTitle, canvas, fontFamily, categoryCounts, provenanceOnFigure, chartNotes, fitTable, count, panels } = draft;
  const editableCanvas = isJournalPreset(canvas.sizePreset) || canvas.sizePreset === "custom";
  const invalidDimension = (value: number | null) => value === null
    ? canvas.sizePreset === "custom"
    : !Number.isFinite(value) || value <= 0 || value > 2000;
  const invalidCanvas = editableCanvas && [canvas.width, canvas.height].some(invalidDimension);
  /** The drop whose image is on its way, and the draft it leads to. */
  const moving = useRef<{ stop: AbortController; done: Promise<FigureDraft | null> } | null>(null);
  const stopMoving = () => {
    const was = moving.current;
    moving.current = null;
    was?.stop.abort();
    return was !== null;
  };
  const edits = useEditHistory({
    value: { draft, saved }, active: active && !loading && !busy, interrupt: stopMoving,
    // Opening a layout also changes which one is the saved one, and only then does a step hold it.
    diff(from: FigureState, to): FigureStep | null {
      const opened = from.saved?.id !== to.saved?.id;
      return opened || !sameDraft(from.draft, to.draft) ? { draft: to.draft, ...(opened && { opened: { board: to.saved } }) } : null;
    },
    apply: (from, step: FigureStep) => ({ draft: step.draft, saved: step.opened ? step.opened.board : from.saved }),
    restore(next) {
      if (next.saved?.id !== saved?.id) canvasRender.clear();
      setDraft(next.draft); setSaved(next.saved); setDirty(unsaved(next.draft, next.saved));
      if (next.saved !== saved && next.saved && figureFilesReady(next.saved)) setReadyPreview(next.saved);
    },
  });
  useDesktopDraft(`figure:${projectId}`, projectId, { research: currentRevision, figure: saved?.id ?? null }, {
    draft, captureSample, capturePanel, selectedPanel, inspectorSource, previewPanel, inspectorOpen, showPanelPreviews, inspectorTab,
    history: edits.stack, dirty, unsaved: dirty, editOpen,
  }, stored => {
    setDraft(storedDraft(stored.draft ?? stored)); setCaptureSample(stored.captureSample); setCapturePanel(stored.capturePanel);
    setSelectedPanel(stored.selectedPanel); setInspectorSource(stored.inspectorSource); setPreviewPanel(stored.previewPanel);
    setInspectorOpen(stored.inspectorOpen); setShowPanelPreviews(stored.showPanelPreviews); setInspectorTab(stored.inspectorTab);
    // A draft stored by V2.5 has its undo steps without names; they are not kept.
    if (stored.history) edits.load(stored.history);
    setDirty(stored.dirty); setEditOpen(stored.editOpen);
  }, !loading, busy || loading);
  useEffect(() => {
    let active = true;
    researchFigureApi.sources(projectId).then((result) => {
      if (active) setCatalog(result);
    }).catch((cause: unknown) => {
      if (active) setError(cause);
    });
    return () => { active = false; };
  }, [projectId, refreshKey, loadAttempt]);
  useEffect(() => {
    let active = true;
    researchFigureApi.list(projectId).then(async (result) => {
      // A draft of a layout that was never saved has no figure, also when one was saved since.
      const kept = desktopDraftBase(`figure:${projectId}`);
      // One that a later version saved cannot be opened here.
      const gone = !!kept?.figure && !result.boards.some(({ id }) => id === kept.figure);
      if (gone && (desktopDraftValue(`figure:${projectId}`) as { unsaved?: boolean }).unsaved === false) forgetDesktopDraft(`figure:${projectId}`);
      const selected = kept && !gone ? kept.figure : result.boards[0]?.id;
      if (active) setHistory(result);
      const board = selected ? await researchFigureApi.get(projectId, selected) : null;
      if (!active) return;
      if (board) {
        if (figureFilesReady(board)) setReadyPreview(board);
        setSaved(board); setDraft(draftFromSpec(board.spec));
      }
    }).catch((cause: unknown) => {
      if (active) setError(cause);
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [projectId, loadAttempt]);
  const refreshed = useEffectEvent((result: FigureBoardHistory) => {
    const newest = result.boards[0]?.id;
    const made = newest && !loading && !history.boards.some(({ id }) => id === newest) && newest !== saved?.id;
    setHistory(result);
    // A figure made elsewhere, from new data, is the one looked for; an edited layout is not left for it.
    if (made && !dirty && !busy) void run(async () => accept(await researchFigureApi.get(projectId, newest), { key: "openLayout" }));
  });
  useEffect(() => {
    const previous = historyRefresh.current;
    historyRefresh.current = { projectId, refreshKey };
    // Initial/project loads already fetch history above. Refreshing the catalog
    // after a chart/template operation must not reset an edited layout.
    if (previous.projectId !== projectId || previous.refreshKey === refreshKey) return;
    let active = true;
    researchFigureApi.list(projectId).then((result) => { if (active) refreshed(result); })
      .catch((cause: unknown) => { if (active) setError(cause); });
    return () => { active = false; };
  }, [projectId, refreshKey]);
  const savedIdentifier = saved?.id;
  const artifactState = saved?.artifactState;
  const generating = artifactState === "queued" || artifactState === "running";
  const cancelled = saved?.artifactRefusal === "job-cancelled";
  // It does not lie in the figure: the same revision can be drawn once there is room.
  const storageFull = saved?.artifactRefusal === "storage-full";
  // Nor does this, but only the version that saved the chart can draw it.
  const repeatable = storageFull || saved?.artifactRefusal === "later-version";
  useEffect(() => {
    if (!active || !savedIdentifier || !["queued", "running"].includes(artifactState ?? "")) return;
    const identifier = savedIdentifier;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const board = await researchFigureApi.get(projectId, identifier);
        if (disposed) return;
        const pending = board.artifactState === "queued" || board.artifactState === "running";
        if (!pending && board.artifactRefusal !== "job-cancelled" && document.activeElement === generationAction.current) {
          figureHeading.current?.focus();
        }
        // Polling updates the saved revision only; ongoing layout edits remain a draft.
        setSaved((previous) => previous?.id === identifier ? board : previous);
        if (figureFilesReady(board)) { setReadyPreview(board); onSaved?.(); }
        if (pending) timer = setTimeout(poll, 1000);
      } catch {
        if (!disposed) timer = setTimeout(poll, 2000);
      }
    }
    timer = setTimeout(poll, 500);
    return () => { disposed = true; clearTimeout(timer); };
  }, [active, projectId, savedIdentifier, artifactState, onSaved]);
  /** Every edit goes through here, so undo restores the whole figure as it was. */
  function update(next: FigureDraft, label = figureEdit(draft, next)) { edits.record({ draft: next, saved }, label); setDirty(unsaved(next, saved)); setDraft(next); }
  function updatePanel(index: number, panel: PanelDraft) { update({ ...draft, panels: panels.map((item, i) => (i === index ? panel : item)) }); }
  function duplicate(index: number) {
    const result = duplicatePanel(draft, index);
    if (!result) return;
    update(result.draft, { key: "duplicatePanel", on: PANEL_LABELS[index] }); setSelectedPanel(result.target);
  }
  /** Show a saved layout. Opening one and discarding the draft are edits; saving is not, and keeps the steps before it. */
  function accept(board: FigureBoard, label?: EditLabel) {
    if (figureFilesReady(board)) setReadyPreview(board);
    const opened = draftFromSpec(board.spec);
    if (label?.key === "openLayout") canvasRender.clear();
    if (label) { stopMoving(); edits.record({ draft: opened, saved: board }, label); }
    setSaved(board); setDraft(opened);
    setDirty(false); setError(null);
  }
  async function run(action: () => Promise<void>, phase: typeof operation = "load") {
    setOperation(phase); setBusy(true); setError(null);
    try { await action(); }
    catch (cause) { setError(cause); }
    finally { setBusy(false); }
  }
  /** The figure on the data as they are now, as a draft; the saved one and its charts stay. */
  const redraw = () => run(async () => {
    const revision = saveData ? await saveData() : currentRevision;
    if (!revision) return;
    const answer = await researchFigureApi.redraw(projectId, specFromDraft(draft), revision);
    setCatalog(await researchFigureApi.sources(projectId));
    const next = answer.redrawn.length ? draftFromSpec(answer.figure) : draft;
    if (next !== draft) update(next, { key: "redraw" });
    setRedrawn({ draft: next, answer });
  }, "redraw");
  const retryFigure = (id: string) => run(async () => {
    const board = await researchFigureApi.retry(projectId, id);
    setCancelRequest(null);
    setSaved(board);
    if (figureFilesReady(board)) { setReadyPreview(board); onSaved?.(); }
  }, "retry");
  const cancelling = (busy && operation === "cancel") || (cancelRequest?.id === savedIdentifier && cancelRequest?.accepted);
  const cancellationPending = generating && (cancelling || cancelRequest?.id === savedIdentifier);
  const generationLabel = cancelled ? generation("cancelled") : cancelling
    ? generation("cancelling") : generating ? generation(artifactState === "queued" ? "queued" : "figureRunning") : "";
  const blocked = loading || busy;
  const selectedIds = panels.slice(0, count).map((panel) => panel.chartId);
  const chartOf = (id: string) => catalog.charts.find((chart) => chart.id === id);
  const lies = (chart: FigureSources["charts"][number] | undefined) => chart?.spec.orientation === "horizontal";
  const lying = [...PANEL_LABELS].filter((_, index) => index < count && lies(chartOf(panels[index]!.chartId)));
  // A figure of lying charts only shares its axes as they are seen; in a mixed one the service shares none.
  const [acrossMode, upMode] = onScreen({ orientation: count > 0 && lying.length === count ? "horizontal" : null }, "shared_x", "shared_y");
  const hasFit = panels.slice(0, count).flatMap(panelLayers).some((id) => { const spec = chartOf(id)?.spec; return spec?.fit || spec?.peakFit; });
  const complete = panels.slice(0, count).every((panel) => panel.chartId && panelLayers(panel).every((id) => chartOf(id)));
  const problems = draftProblems(draft);
  // An unsaved draft is drawn as it is edited; a saved figure, once someone asks to edit on it.
  const drawable = active && !blocked && (dirty || canvasOpen) && editOpen && complete && !invalidCanvas && !problems.length;
  const draftSpec = useMemo(() => drawable ? JSON.stringify(specFromDraft(draft)) : null, [drawable, draft]);
  const canvasRender = useDraftRender(projectId, draftSpec);
  const showCanvas = (dirty || canvasOpen) && (draftSpec !== null || canvasRender.drawn !== null);
  function selectPart(part: FigurePart) {
    // The draft stays drawn where it is being edited, also once it is saved.
    setCanvasOpen(true); setSelectedPart(part); setWantedField(fieldOf(part));
    if (part.kind === "panelLabel") setAppearanceOpen(true);
    const index = part.panel === null ? -1 : PANEL_LABELS.indexOf(part.panel);
    if (index < 0) return;
    setSelectedPanel(index);
    if (part.kind === "panelTitle" || part.kind === "panelLabel") return;
    setInspectorSource("layout"); setInspectorTab("appearance"); setInspectorOpen(!wide);
  }
  const latest = useRef({ draft, update });
  useEffect(() => { latest.current = { draft, update }; });
  /**
   * A dropped part: the service finds the value that puts it there, and answers with the image.
   * False when the drop was taken back, or its part was edited meanwhile.
   */
  function movePart(part: FigurePart, by: Distance): Promise<boolean> {
    setCanvasOpen(true);
    const stop = new AbortController();
    const done = canvasRender.move(draftSpec!, part, by, stop.signal).then((moved) => {
      if (moving.current?.stop === stop) moving.current = null;
      const now = latest.current;
      if (!moved || !samePlace(draft, now.draft, part)) return null;
      const next = withMove(now.draft, part, moved.change);
      if (now.draft === draft) canvasRender.show(JSON.stringify(specFromDraft(next)), moved);
      now.update(next);
      return next;
    }, (error: unknown) => { if (moving.current?.stop === stop) moving.current = null; throw error; });
    moving.current = { stop, done };
    return done.then((next) => next !== null);
  }
  const hasLegend = (index: number) => !!panels[index]?.legendAt
    || !!canvasRender.drawn?.elements.some((part) => part.kind === "legend" && part.panel === PANEL_LABELS[index]);
  useEffect(() => {
    if (!wantedField) return;
    let frame = 0, tries = 0;
    const look = () => {
      // A captured chart has no fields in the inspector, which then takes the focus itself.
      if (focusField(wantedField) || (++tries > 60 && (focusField("panel") || tries > 120))) setWantedField(null);
      else frame = requestAnimationFrame(look);
    };
    // Whoever goes on by hand meanwhile keeps the focus.
    const stop = () => setWantedField(null);
    look();
    for (const kind of ["pointerdown", "keydown"]) window.addEventListener(kind, stop, true);
    return () => {
      cancelAnimationFrame(frame);
      for (const kind of ["pointerdown", "keydown"]) window.removeEventListener(kind, stop, true);
    };
  }, [wantedField]);
  const problemText: Record<DraftProblem["kind"], string> = {
    "limits-half": t("give both axis limits, or clear both", "请填写两个坐标轴界限，或都清空"),
    "limits-order": t("the lower axis limit must be below the upper", "坐标轴下限须小于上限"),
    "log-limit": t("a log axis needs limits above zero", "对数轴的界限须大于零"),
    "text-empty": t("a text annotation needs text", "文字标注不能为空"),
  };
  const names: Record<string, string> = {
    line: t("Line", "折线"), scatter: t("Scatter", "散点"), box: t("Box", "箱线"), heatmap: t("Correlation", "相关图"), contingency: t("Counts", "计数图"), survival: t("Survival", "生存曲线"),
    ...Object.fromEntries(layerKinds.map((kind) => [kind, layers[kind].short[language]])),
  };
  const titleOf = ({ spec }: FigureSources["charts"][number]) => spec.title || names[spec.kind] || spec.kind;
  const chartTitle = (id: string) => {
    const chart = chartOf(id);
    return chart ? titleOf(chart) : id.slice(0, 8);
  };
  const chartName = (id: string) => [chartTitle(id), chartOf(id)?.origin?.title, id.slice(0, 8)].filter(Boolean).join(" · ");
  // A panel's layers are research charts of its own chart's research revision on the same x axis:
  // Paired charts also require the same ordered time labels, and a lying chart takes lying ones.
  const xAxisOf = (chart: FigureSources["charts"][number]) => layers[chart.spec.kind]?.xAxis === "pairTimes" ? `times:${chart.spec.pairTimes?.join("\n")}` : layers[chart.spec.kind]?.xAxis;
  const fitsWith = (own: string) => (id: string) => {
    const chart = chartOf(id), base = chartOf(own);
    return !!chart && !!base && !chart.legacy && !base.legacy && chart.revisionId === base.revisionId && xAxisOf(chart) === xAxisOf(base) && lies(chart) === lies(base);
  };
  // A count chart is drawn from its own table, and one of another project from the data there.
  const ofThisTable = (id: string) => { const chart = chartOf(id); return !chart?.origin && !fromTable(chart?.spec.kind); };
  const sameRevision = selectedIds.every((id) => !ofThisTable(id) || chartOf(id)?.revisionId === currentRevision);
  const inspectingPreview = inspectorSource === "preview" && !!readyPreview;
  const inspectedIds = inspectingPreview ? chartIdsOf(readyPreview.spec) : selectedIds;
  const inspectedIndex = Math.min(inspectingPreview ? previewPanel : selectedPanel, inspectedIds.length - 1);
  const inspected = catalog.charts.find((c) => c.id === inspectedIds[inspectedIndex]);
  const inspectedBoard = inspectingPreview ? readyPreview : saved;
  const inspectedMetadata = inspectedBoard?.panels.find((panel) => panel.chartId === inspected?.id);
  const editedChart = inspectorTab === "appearance" && (wide || inspectorOpen)
    && !inspectingPreview && inspected && !inspected.legacy ? inspected.id : null;
  useEffect(() => {
    if (!active || !editedChart || editedChart in sourceAxes) return;
    let mounted = true;
    // A chart whose plan cannot be read still takes axis controls and notes, without the hints.
    researchChartApi.plan(projectId, editedChart).then((plan) => plan.panels[0]?.axes ?? null, () => null)
      .then((axes) => { if (mounted) setSourceAxes((previous) => ({ ...previous, [editedChart]: axes })); });
    return () => { mounted = false; };
  }, [active, editedChart, projectId, sourceAxes]);
  function inspectIndex(index: number) { if (inspectingPreview) setPreviewPanel(index); else setSelectedPanel(index); }
  const state = useMemo(() => figureWorkspaceState({ saved, preview: readyPreview, loading,
    saving: busy && operation === "save", retrying: busy && operation === "retry", saveFailed: !!error && operation === "save", dirty }),
    [saved, readyPreview, loading, busy, operation, error, dirty]);
  const previewBoard = readyPreview;
  const drawnFromData = selectedIds.some((id) => !!chartOf(id)?.revisionId && !chartOf(id)?.legacy && ofThisTable(id));
  const inspectorBody = <Stack spacing={2}>
    <Typography component="h3" variant="h6" data-figure-field="panel" tabIndex={-1}>{t("Selected panel", "选中面板")} {PANEL_LABELS[inspectedIndex]}</Typography>
    <Tabs value={inspectorTab} onChange={(_, value: string) => setInspectorTab(value)} variant="fullWidth" aria-label={t("Panel inspector sections", "面板设置分区")}>
      <Tab value="data" aria-label={t("Panel data", "面板数据")} label={t("Data", "数据")} sx={{ minWidth: 0, px: 0.5, fontSize: 12 }} />
      <Tab value="method" aria-label={t("Panel method", "面板方法")} label={t("Method", "方法")} sx={{ minWidth: 0, px: 0.5, fontSize: 12 }} />
      <Tab value="appearance" aria-label={t("Panel appearance", "面板外观")} label={t("Appearance", "外观")} sx={{ minWidth: 0, px: 0.5, fontSize: 12 }} />
    </Tabs>
    {inspectorTab === "data" && <>
      <TextField select label={t("Panel to inspect", "检查面板")} value={inspectedIndex} onChange={(e) => inspectIndex(Number(e.target.value))}>
        {inspectedIds.map((_, index) => <MenuItem key={index} value={index}>{PANEL_LABELS[index]}</MenuItem>)}
      </TextField>
      <Typography variant="caption">{inspectingPreview ? t("Saved preview binding", "已保存预览绑定") : dirty ? t("Draft panel binding", "草稿面板绑定") : t("Saved panel binding", "已保存面板绑定")}</Typography>
      {inspectingPreview && <Typography variant="caption" sx={{ overflowWrap: "anywhere" }}>{t("Preview revision", "预览修订")}: {inspectedBoard?.id}</Typography>}
      <Typography sx={{ overflowWrap: "anywhere" }}>{t("Source chart", "来源图表")}: {inspected?.spec.title || (inspected ? names[inspected.spec.kind] : "—")}</Typography>
      <Typography variant="caption" sx={{ overflowWrap: "anywhere" }}>{inspected?.id}</Typography>
      {inspectedMetadata && <Typography variant="caption">{t("Observations", "观测")}: {inspectedMetadata.observations} · {t("Independent units", "独立单位")}: {inspectedMetadata.independentUnits ?? t("Undetermined", "未确定")}</Typography>}
      {!fromTable(inspected?.spec.kind) && <Typography sx={{ overflowWrap: "anywhere" }}>{t("Bound revision", "绑定版本")}: {inspected?.revisionId ?? "—"}</Typography>}<Typography>{t("Changing a binding never modifies the saved source chart.", "调整绑定不会修改已保存的来源图表。")}</Typography></>}
    {inspectorTab === "method" && <><Typography>{t("Chart method", "图表方法")}: {inspected ? names[inspected.spec.kind] : "—"}. {t("Parameters belong to the saved chart. Make a new chart to change them.", "参数属于已保存图表，修改方法请生成新图表。")}</Typography>{onSelectAnalysis && <Button onClick={() => { setInspectorOpen(false); onSelectAnalysis(); }}>{t("Open data and chart", "前往数据与图")}</Button>}</>}
    {inspectorTab === "appearance" && inspected?.legacy && !inspectingPreview
      && <><Typography>{t("Captured panels keep the axes they were captured with.", "捕获的面板保留捕获时的坐标轴。")}</Typography>
        {hasLegend(inspectedIndex) && <LegendField panel={panels[inspectedIndex]!} disabled={blocked} t={t} onChange={(panel) => updatePanel(inspectedIndex, panel)} />}</>}
    {inspectorTab === "appearance" && !inspected?.legacy && (inspectingPreview || !inspected
      ? <Typography>{t("Palette, font, grid and axis sharing apply to the whole figure. Preview and exports use the saved revision until you save.", "配色、字号、网格与坐标共享作用于整个组合图。保存前，预览及导出仍使用已保存版本。")}</Typography>
      : <ResearchFigurePanelEditor key={`${inspectedIndex}:${inspected.id}`} panel={panels[inspectedIndex]!} label={PANEL_LABELS[inspectedIndex]!}
        axes={sourceAxes[inspected.id] ?? null} orientation={inspected.spec.orientation} legend={hasLegend(inspectedIndex)} sharedX={shares(axisMode, "x")} sharedY={shares(axisMode, "y")}
        candidates={catalog.charts.filter((chart) => fitsWith(inspected.id)(chart.id) && !panelLayers(panels[inspectedIndex]!).includes(chart.id)).map((chart) => chart.id)}
        chartName={chartName} chartTitle={chartTitle} projectId={projectId} language={language}
        disabled={blocked} t={t} onChange={(panel) => updatePanel(inspectedIndex, panel)} />)}
  </Stack>;
  return <Paper variant="outlined" sx={{ p: 2 }} data-testid="figure-workspace" onKeyDown={edits.onKeyDown}>
    {active && <>
      <InBar place="state">
        <Box sx={{ display: { xs: "none", sm: "block" } }}><FigureStatus state={state} /></Box>
        <Box onKeyDown={edits.onKeyDown} sx={{ order: 1 }}><EditHistoryButtons compact history={edits} disabled={blocked} /></Box>
      </InBar>
      <InBar place="actions">
        <Button size="small" variant="contained" disabled={blocked || !complete || invalidCanvas || problems.length > 0 || (!dirty && !!saved && (saved.composed || ["queued", "running", "failed"].includes(saved.artifactState ?? "")))}
          onClick={() => void run(async () => {
            // A part dropped just now belongs to what is saved; a drop that fails says so on the figure.
            const dropped = await moving.current?.done.catch(() => null);
            const board = await researchFigureApi.save(projectId, specFromDraft(dropped ?? draft));
            accept(board);
            setHistory((previous) => ({ ...previous, boards: [board, ...previous.boards] }));
            onSaved?.();
          }, "save")}>{t("Save new layout revision", "保存新的布局版本")}</Button>
      </InBar>
    </>}
    <Box sx={{ display: "grid", gridTemplateColumns: "minmax(0,1fr)", "@media (min-width:1400px)": { gridTemplateColumns: "minmax(0,1fr) 272px" }, gap: 2, alignItems: "start" }}>
    <Stack spacing={1} sx={{ minWidth: 0 }}>
      <Typography component="h2" variant="h5" ref={figureHeading} tabIndex={-1}>{t("Figure layout", "组合图布局")}</Typography>
      {saved && <Typography variant="subtitle1">{figureOf(saved.spec).title || t("Untitled layout", "未命名布局")}</Typography>}
      <Box data-testid="saved-figure-summary" sx={{ display: "flex", gap: 1, flexWrap: "wrap", color: "text.secondary" }}>
        <Typography variant="caption">{t("Saved layout revision", "已保存布局修订")}: {saved?.id.slice(0, 12) ?? t("None", "暂无")}</Typography>
        <Typography variant="caption">{t("Panels", "面板")}: {saved ? chartIdsOf(saved.spec).length : 0}</Typography>
      </Box>
      <Typography role="status" data-testid="figure-save-state" sx={unseen}>
        {loading ? t("Loading layout…", "正在加载布局…") : busy && operation === "save" ? t("Saving layout…", "正在保存布局…") : busy && operation === "capture" ? t("Capturing and validating chart…", "正在捕获并验证图表…") : busy && operation === "load" ? t("Loading saved layout…", "正在加载已保存布局…") : error ? operation === "save" ? t("Save failed — draft retained", "保存失败：已保留草稿") : t("Request failed — draft retained", "请求失败：已保留草稿") : dirty || !saved ? t("Unsaved layout", "布局尚未保存") : t("Saved locally", "已保存到本地")}
      </Typography>
      {!!error && <Alert severity="error">{operation === "save" ? t("Save failed; layout draft retained. ", "保存失败，已保留布局草稿。") : t("Request failed; layout draft retained. ", "请求失败，已保留布局草稿。")}{refusalText(error)}{operation === "load" && !dirty && <Button onClick={() => { setError(null); setLoading(true); setLoadAttempt((n) => n + 1); }}>{t("Retry loading layout", "重新加载布局")}</Button>}</Alert>}
      <LaterWork of="figures" count={history.later} />
      <LaterWork of="charts" count={catalog.later} />
      {complete && (!sameRevision || (!!saveData && drawnFromData)) && redrawn?.draft !== draft && <Alert severity="info" data-testid="figure-older-data"
        sx={{ flexWrap: "wrap", "& .MuiAlert-message": { flex: "1 1 180px" }, "& .MuiAlert-action": { alignItems: "center", pt: 0, whiteSpace: "nowrap" } }}
        action={currentRevision && <Button color="inherit" size="small" disabled={blocked} onClick={() => void redraw()}>{redrawText(saveData ? "saveAndRedraw" : "redraw")}</Button>}>
        {saveData ? redrawText("unsaved") : t(
          "Some panels use historical data revisions. Saving preserves those exact chart bindings.",
          "部分面板使用历史数据版本；保存时会保留这些图表绑定，不会替换为当前数据。")}</Alert>}
      {redrawn?.draft === draft && <Alert severity={redrawn.answer.kept.length ? "warning" : "success"} role="status" data-testid="figure-redrawn">
        {redrawn.answer.redrawn.length > 0 && <Box>{redrawText("redrawn", { count: redrawn.answer.redrawn.length, panels: redrawn.answer.redrawn.join(", ") })}</Box>}
        {redrawn.answer.kept.map(({ panels: labels, refusal, redrawable }) => <Box key={labels.join()}>
          {redrawText("kept", { count: labels.length, panels: labels.join(", "), reason: refusal ? refusalText(refusal) : redrawText(redrawable ? "otherData" : "notRedrawn") })}</Box>)}
      </Alert>}
      <Button sx={{ "@media (min-width:1400px)": { display: "none" } }} aria-expanded={inspectorOpen} onClick={() => setInspectorOpen(!inspectorOpen)}>{t("Selected panel settings", "选中面板设置")}</Button>
      <Stack spacing={1} sx={{ order: 1, minWidth: 0 }} data-testid="saved-figure-region">
      {saved && (generating || cancelled) && <Paper variant="outlined" sx={{ p: 1.25 }} data-testid="figure-generation">
        <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1, alignItems: "center", justifyContent: "space-between" }}>
          <Typography variant="body2" role="status">{generationLabel}</Typography>
          <Button ref={generationAction} aria-disabled={blocked || cancellationPending} disableRipple
            sx={{ "&.Mui-focusVisible": { outline: "2px solid", outlineColor: "primary.main", outlineOffset: 2 } }}
            onClick={() => {
              if (blocked || cancellationPending) return;
              if (cancelled) void retryFigure(saved.id);
              else void run(async () => {
                const result = await researchFigureApi.cancel(projectId, saved.id);
                setCancelRequest({ id: saved.id, accepted: result.status !== "not-cancellable" });
              }, "cancel");
            }}>{generation(cancelled ? "regenerate" : "cancel")}</Button>
        </Stack>
        {generating && <GenerationProgress label={generationLabel} />}
      </Paper>}
      {saved?.artifactRefusal && !cancelled && !repeatable && <Alert severity="error" data-testid="figure-refused">
        {t("This revision cannot be drawn: ", "此修订无法绘制：")}{refusalText({ code: saved.artifactRefusal, params: saved.artifactRefusalParams, message: saved.artifactError })} {t("Change the draft and save a new revision.", "请修改草稿后保存新的修订。")}
      </Alert>}
      {(saved?.artifactState === "failed" || saved?.artifactState === "unavailable") && (!saved.artifactRefusal || repeatable) && <Alert severity="error">{t("Layout saved locally; figure generation failed. Retry uses the same saved inputs.", "布局已保存到本地，但组合图生成失败。重试将使用同一份已保存输入。")}{repeatable && ` ${refusalText({ code: saved.artifactRefusal! })}`}
        <Button disabled={blocked} onClick={() => void retryFigure(saved.id)}>{busy && operation === "retry" ? t("Retrying figure generation…", "正在重试生成组合图…") : t("Retry figure generation", "重试生成组合图")}</Button>
      </Alert>}
      {saved && !state.downloadsReady && <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }} data-testid="figure-download-gate">
        <Typography sx={{ width: "100%" }}>{t("Waiting for complete figure · PNG / SVG / PDF", "等待完整图形就绪 · PNG / SVG / PDF")}</Typography>
        {["PNG", "SVG", "PDF"].map((format) => <Button disabled key={format}>{t("Download figure", "下载组合图")} {format}</Button>)}
      </Stack>}
      {!previewBoard && !loading && <Paper variant="outlined" sx={{ p: { xs: 2, md: 4 }, textAlign: "center" }}>
        <Typography component="h3" variant="h6">{t("No saved preview yet", "尚无已保存预览")}</Typography>
        <Typography color="text.secondary">{t("Choose saved charts in the draft editor, then save a layout. The preview appears when generation completes.", "在草稿编辑区选择已保存图表并保存布局，生成完成后显示预览。")}</Typography>
        {!editOpen && <Button onClick={() => setEditOpen(true)}>{t("Open draft editor", "打开草稿编辑区")}</Button>}
        {!catalog.charts.length && onSelectAnalysis && <Button onClick={onSelectAnalysis}>{t("Open data and chart", "前往数据与图")}</Button>}
      </Paper>}
      {previewBoard && <>
        <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }} aria-label={t("Saved panels", "已保存面板")}>
          {previewBoard.panels.map((panel, index) => <Button key={panel.label} size="small" variant="outlined" sx={{ px: 1, minWidth: 0, fontSize: 12 }}
            title={`${panel.observations} ${t("observations", "观测")} · ${panel.independentUnits ?? t("Undetermined", "未确定")} ${t("independent units", "独立单位")}`}
            aria-pressed={inspectingPreview && inspectedIndex === index} onClick={() => { setPreviewPanel(index); setInspectorSource("preview"); setInspectorOpen(!wide); }}>
            {t("Panel", "面板")} {panel.label} · {panel.observations} {t("obs", "观测")}
          </Button>)}
        </Stack>
        {dirty && <Alert severity="warning">{t("The preview and downloads belong to the saved revision and exclude draft edits.", "组合图预览及下载属于已保存修订，不包含草稿修改。")}</Alert>}
        <Typography variant="caption" data-testid="figure-preview-revision" sx={{ display: previewBoard.id === saved?.id ? "none" : undefined }}>
          {previewBoard.id !== saved?.id ? t("Previous saved preview; current generation is not ready", "上一已保存预览；当前生成未就绪") : t("Preview of saved revision", "已保存修订预览")}: {previewBoard.id.slice(0, 12)}
        </Typography>
        <ResearchFigureInspector key={previewBoard.id} projectId={projectId} boardId={previewBoard.id} active={active}
          font={figureOf(previewBoard.spec).fontFamily}
          downloadsEnabled={state.downloadsReady && previewBoard.id === saved?.id} />
      </>}
      </Stack>
      <Accordion expanded={editOpen} onChange={(_, expanded) => setEditOpen(expanded)} disableGutters
        sx={{ order: 2, minWidth: 0 }} data-testid="figure-draft-editor">
        <AccordionSummary expandIcon={<ExpandMoreRoundedIcon />} aria-controls="figure-draft-controls" id="figure-draft-toggle">
          {t("Edit draft and panel layout", "编辑草稿与面板布局")}{dirty ? t(" · Unsaved", " · 未保存") : ""}
        </AccordionSummary>
        <AccordionDetails id="figure-draft-controls" sx={{ px: { xs: 0, sm: 2 } }}>
          <Stack spacing={2} sx={{ minWidth: 0 }}>
      <HoldPlace>
        <Stack spacing={2}>
      <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", alignItems: "center", columnGap: 2 }}>
        {dirty && saved && <Button disabled={blocked} onClick={() => accept(saved, { key: "discardDraft" })}>
          {t("Discard draft and restore saved layout", "放弃草稿并恢复已保存布局")}</Button>}
      </Stack>
      {showCanvas ? <FigureCanvas lying={lying} drawn={canvasRender.drawn} drawing={canvasRender.drawing} error={canvasRender.error} selected={selectedPart} onSelect={selectPart}
        onMove={draftSpec !== null && !blocked && !canvasRender.drawing && canvasRender.error === null ? movePart : undefined}
        onRetry={canvasRender.retry} onUndo={edits.can.undo && !blocked ? edits.undo : undefined} />
        : !dirty && complete && saved && <Button variant="outlined" disabled={blocked} sx={{ alignSelf: "flex-start" }}
          onClick={() => setCanvasOpen(true)}>{canvasText("edit")}</Button>}
        </Stack>
      </HoldPlace>
      {!catalog.charts.length && <Typography>{t(
        "Save a chart in Data and chart to start a layout.",
        "先在数据与图中保存图表，再选择面板。")}</Typography>}
      {quickPlot && <Accordion>
        <AccordionSummary>{t("Capture from Quick plot (optional)", "从快速出图捕获（可选）")}</AccordionSummary>
        <AccordionDetails><Stack spacing={2}>
      <TextField select label={t("Main workspace panel to capture", "捕获主工作台面板")} value={capturePanel} onChange={(e) => setCapturePanel(Number(e.target.value))} disabled={blocked}>
        {[1, 2, 3, 4].map((n) => <MenuItem key={n} value={n}>{n}</MenuItem>)}
      </TextField>
      <TextField label={t("Sample column for cross-workspace linking (optional)", "跨工作台联动的样本列（可选）")} value={captureSample}
        disabled={blocked} onChange={(e) => setCaptureSample(e.target.value)} helperText={t("Declare a column whose labels identify the same samples as the applied research data. Without this mapping, legacy panels link by source row only.", "请指定与已应用研究数据使用相同样本标识的列。未声明时，旧图表仅按来源行联动，不推测样本身份。")} />
      <Button disabled={blocked} onClick={() => void run(async () => {
        await researchFigureApi.capture(projectId, capturePanel, captureSample.trim());
        setCatalog(await researchFigureApi.sources(projectId));
      }, "capture")}>{t("Capture saved main-workspace chart", "捕获主工作台已保存图表")}</Button>
      <Typography variant="caption">{t("Save the chart in the main workspace first. Capture supports line, scatter, box and correlation; its original panel assignments and 3D charts stay unchanged.", "请先在主工作台保存图表。可捕获折线、散点、箱线和相关图；原面板分配及独立 3D 图保持不变。")}</Typography>
        </Stack></AccordionDetails>
      </Accordion>}
      <TextField select label={t("Saved layouts", "已保存布局")} value={saved?.id ?? ""}
        disabled={blocked || dirty || !history.boards.length}
        onChange={(e) => void run(async () => accept(await researchFigureApi.get(projectId, e.target.value), { key: "openLayout" }))}>
        {!saved && <MenuItem value="">{t("New layout", "新布局")}</MenuItem>}
        {history.boards.map((board) => <MenuItem key={board.id} value={board.id}>
          {savedFigureName(board, language)}
        </MenuItem>)}
      </TextField>
      <ResearchLabelField data-figure-field="title" label={t("Figure title", "组合图标题")} value={title} disabled={blocked}
        onChange={(e) => update({ ...draft, title: e.target.value })} />
      <TextField select label={t("Panel count", "面板数量")} value={count} disabled={blocked}
        onChange={(e) => update(withCount(draft, Number(e.target.value)))}>
        {Array.from({ length: MAX_PANELS }, (_, i) => i + 1).map((n) => <MenuItem value={n} key={n}>{n}</MenuItem>)}
      </TextField>
      <FigureArrangementPicker count={count} value={draft.layout} disabled={blocked} t={t} onChange={(layout) => update({ ...draft, layout })} />
      <Accordion expanded={appearanceOpen} onChange={(_, expanded) => setAppearanceOpen(expanded)}>
        <AccordionSummary>{t("Figure appearance and shared axes", "组合图外观与共享坐标")}</AccordionSummary>
        <AccordionDetails><Stack spacing={2}>
      <TextField select label={figureText("canvasPreset")} value={canvas.sizePreset} disabled={blocked}
        onChange={(e) => update({ ...draft, canvas: { ...canvas, sizePreset: e.target.value as FigureDraft["canvas"]["sizePreset"], width: null, height: null } })}>
        <MenuItem value="single_column">{t("Single column", "单栏")}</MenuItem>
        <MenuItem value="double_column">{t("Double column", "双栏")}</MenuItem>
        <MenuItem value="journal_89">{figureText("journalWidth", { width: 89 })}</MenuItem>
        <MenuItem value="journal_183">{figureText("journalWidth", { width: 183 })}</MenuItem>
        <MenuItem value="custom">{t("Custom", "自定义")}</MenuItem>
      </TextField>
      {editableCanvas && <Stack direction={{ xs: "column", sm: "row" }} spacing={2}>
        {(["width", "height"] as const).map((dimension) => <TextField key={dimension} fullWidth type="number"
          label={figureText(dimension, { unit: canvas.unit })} value={canvas[dimension] ?? ""}
          disabled={blocked} required={canvas.sizePreset === "custom"} error={invalidDimension(canvas[dimension])}
          slotProps={{ htmlInput: { min: 0, max: 2000, step: "any" } }}
          onChange={(e) => update({ ...draft, canvas: {
            ...canvas, [dimension]: e.target.value === "" ? null : Number(e.target.value),
          } })} />)}
      </Stack>}
      <TextField select label={t("Axis sharing", "坐标轴共享")} value={axisMode} disabled={blocked}
        onChange={(e) => update({ ...draft, axisMode: e.target.value as FigureDraft["axisMode"] })}>
        {[["independent", t("Independent", "独立")], [acrossMode, t("Shared X", "共享 X")], [upMode, t("Shared Y", "共享 Y")], ["shared_xy", t("Shared X and Y", "共享 X 和 Y")]].map(([v, label]) => <MenuItem key={v} value={v}>{label}</MenuItem>)}
      </TextField>
      <TextField select label={t("Figure palette", "组合图配色")} value={palette} disabled={blocked} onChange={(e) => update({ ...draft, palette: e.target.value as FigureDraft["palette"] })}>
        <MenuItem value="blue_teal">{t("Blue / teal", "蓝／青")}</MenuItem><MenuItem value="grayscale">{t("Grayscale", "灰度")}</MenuItem>
        <MenuItem value="okabe_ito">Okabe–Ito</MenuItem>
      </TextField>
      <TextField select data-figure-field="panelLabel" label={t("Panel labels", "面板标号")} value={labelStyle} disabled={blocked} onChange={(e) => update({ ...draft, labelStyle: e.target.value as FigureDraft["labelStyle"] })}>
        <MenuItem value="upper">A, B, C</MenuItem><MenuItem value="lower">a, b, c</MenuItem><MenuItem value="none">{t("None", "无")}</MenuItem>
        <MenuItem value="journal">{figureText("journalLabels")}</MenuItem>
      </TextField>
      {labelStyle === "journal" && <FormControlLabel label={figureText("showPanelTitles")} disabled={blocked}
        control={<Switch checked={labelTitle} onChange={(e) => update({ ...draft, labelTitle: e.target.checked })} />} />}
      <TextField select label={t("Point layer export", "点层导出")} value={pointRendering}
        disabled={blocked} onChange={(e) => update({ ...draft, pointRendering: e.target.value as FigureDraft["pointRendering"] })}
        helperText={t("Auto embeds all points at 300 dpi above 20,000 observations per panel. Text, axes and density stay vector; embedded points are not individually editable. Source data is complete.", "自动模式在每面板超过 20,000 个观测时以 300 dpi 嵌入全部点。文字、坐标轴、密度保留矢量；嵌入点无法逐个编辑，源数据完整保留。")}>
        <MenuItem value="auto">{t("Auto (large data hybrid)", "自动（大数据混合导出）")}</MenuItem>
        <MenuItem value="vector">{t("Force vector (slower for large data)", "强制全矢量（大数据较慢）")}</MenuItem>
        <MenuItem value="raster">{t("300 dpi point layer", "300 dpi 点层")}</MenuItem>
      </TextField>
      <TextField select label={t("Figure font", "组合图字体")} value={fontFamily} disabled={blocked} onChange={(e) => update({ ...draft, fontFamily: e.target.value as FigureFont })}>
        {FIGURE_FONTS.map((font) => <MenuItem key={font} value={font}>{font}</MenuItem>)}
      </TextField>
      <TextField select label={t("Figure font size", "组合图字号")} value={fontSize} disabled={blocked} onChange={(e) => update({ ...draft, fontSize: Number(e.target.value) })}>
        {[8, 10, 12, 14, 16].map((size) => <MenuItem key={size} value={size}>{size}</MenuItem>)}
      </TextField>
      <Button disabled={blocked} onClick={() => update({ ...draft, grid: !grid })}>{grid ? t("Hide figure grid", "隐藏组合图网格") : t("Show figure grid", "显示组合图网格")}</Button>
      <FormControlLabel label={t("Counts under category names", "分类名下显示计数")} disabled={blocked}
        control={<Switch checked={categoryCounts} onChange={(e) => update({ ...draft, categoryCounts: e.target.checked })} />} />
      <FormControlLabel label={figureText("chartNotes")} disabled={blocked}
        control={<Switch checked={chartNotes} onChange={(e) => update({ ...draft, chartNotes: e.target.checked })} />} />
      <FormControlLabel label={t("Source details under each panel", "每个面板下显示来源信息")} disabled={blocked}
        control={<Switch checked={provenanceOnFigure} onChange={(e) => update({ ...draft, provenanceOnFigure: e.target.checked })} />} />
      {(fitTable !== "panel" || hasFit) && <TextField select label={figureText("fitTable")} value={fitTable} disabled={blocked}
        onChange={(e) => update({ ...draft, fitTable: e.target.value as FigureDraft["fitTable"] })}>
        {(["panel", "below", "none"] as const).map((place) => <MenuItem key={place} value={place}>{figureText(`fitTablePlaces.${place}`)}</MenuItem>)}
      </TextField>}
        </Stack></AccordionDetails>
      </Accordion>
      {saved?.composed && !dirty && <Button aria-pressed={showPanelPreviews} onClick={() => setShowPanelPreviews(!showPanelPreviews)}>
        {showPanelPreviews ? t("Hide source chart thumbnails", "收起来源图表缩略图") : t("Show source chart thumbnails", "显示来源图表缩略图")}
      </Button>}
      <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", md: count === 1 ? "1fr" : "repeat(2, minmax(0, 1fr))" }, gap: 2 }}>
        {selectedIds.map((id, index) => {
          const label = PANEL_LABELS[index]!;
          const chart = catalog.charts.find((item) => item.id === id);
          const spec = chart?.spec;
          const metadata = saved?.panels.find((panel) => panel.chartId === id);
          const noted = panels[index]!.notes.length, layered = panels[index]!.layers.length;
          // A control on a shared axis is not sent, so it does not count as the panel's own.
          const scaled = (["x", "y"] as const).some((dimension) => !shares(axisMode, dimension)
            && (panels[index]!.axes[dimension].scale !== "linear" || panels[index]!.axes[dimension].domain));
          return <Paper component="section" variant="outlined" key={label} sx={{ p: 1.5, minWidth: 0 }}
            aria-label={t(`Panel ${label}`, `面板 ${label}`)} data-testid={`figure-panel-${label}`}>
            <Stack spacing={1}>
              <Typography component="h3" variant="h6">{label}</Typography>
              <Button aria-pressed={selectedPanel === index} onClick={() => { setSelectedPanel(index); setInspectorSource("layout"); setInspectorOpen(!wide); }}>{t(`Inspect panel ${label}`, `检查面板 ${label}`)}</Button>
              <TextField select label={t(`Chart for panel ${label}`, `面板 ${label} 的图表`)} value={id} disabled={blocked}
                onChange={(e) => e.target.value === OTHER_PROJECT ? setChoosingFor(index)
                  : updatePanel(index, withChart(panels[index]!, e.target.value, fitsWith(e.target.value)))}>
                <MenuItem value="">{t("Choose saved chart", "选择已保存图表")}</MenuItem>
                {catalog.charts.map((item) => <MenuItem key={item.id} value={item.id}>{chartName(item.id)}</MenuItem>)}
                <MenuItem value={OTHER_PROJECT} sx={{ borderTop: 1, borderColor: "divider" }}>{t("From another project…", "使用其他项目的图…")}</MenuItem>
              </TextField>
              <ResearchLabelField data-figure-field={`panelTitle:${label}`} label={t(`Panel ${label} title (figure only)`, `面板 ${label} 标题（仅作用于组合图）`)}
                value={panels[index]!.title} disabled={blocked}
                onChange={(e) => updatePanel(index, { ...panels[index]!, title: e.target.value })} />
              <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap" }}>
                <Button disabled={blocked || index === 0} onClick={() => update(movePanel(draft, index, -1), { key: "movePanel", on: label })}
                  aria-label={t(`Move panel ${label} earlier`, `面板 ${label} 前移`)}>{t("Earlier", "前移")}</Button>
                <Button disabled={blocked || index === count - 1} onClick={() => update(movePanel(draft, index, 1), { key: "movePanel", on: label })}
                  aria-label={t(`Move panel ${label} later`, `面板 ${label} 后移`)}>{t("Later", "后移")}</Button>
                <Button disabled={blocked || !id || (count === MAX_PANELS && selectedIds.every(Boolean))} onClick={() => duplicate(index)}>{t(`Duplicate panel ${label}`, `复制面板 ${label}`)}</Button>
                <Button disabled={blocked || !id} onClick={() => updatePanel(index, withChart(panels[index]!, "", () => false))}>{t(`Clear panel ${label}`, `清空面板 ${label}`)}</Button>
              </Stack>
              {chart && spec && <>
                {active && !loading && (!saved?.composed || dirty || showPanelPreviews) && !chart.legacy && <Box component="img" src={researchChartApi.artifact(projectId, chart.id, "png", false, true, 480)}
                  alt={`${label}: ${spec.title || names[spec.kind]}`}
                  sx={{ width: "100%", height: "auto", bgcolor: "white" }} />}
                {chart.legacy && (!saved?.composed || dirty) && <Typography>{t("Captured chart; save to preview the figure.", "已捕获的图表；保存后预览组合图。")}</Typography> }
                <Typography variant="body2" sx={{ overflowWrap: "anywhere" }}>
                  {scaled ? t("Own axis settings", "自定坐标轴") : t("Independent axes", "独立坐标轴")}{layered ? ` · ${layered} ${t("layers", "个图层")}` : ""}{noted ? ` · ${noted} ${t(noted === 1 ? "annotation" : "annotations", "个标注")}` : ""}{fromTable(chart.spec.kind) ? "" : ` · ${t("research revision", "研究版本")}: ${chart.revisionId.slice(0, 8)}`}
                </Typography>
                {metadata && <Typography variant="caption">
                  {t("Observations", "观测")}: {metadata.observations} · {t("Independent units", "独立单位")}: {metadata.independentUnits ?? "?"} · {metadata.unit}
                </Typography>}
              </>}
            </Stack>
          </Paper>;
        })}
      </Box>
      {problems.length > 0 && <Alert severity="warning" data-testid="figure-draft-problems">
        {problems.map(({ panel, kind }) => <Typography key={`${panel}:${kind}`} variant="body2">{t(`Panel ${PANEL_LABELS[panel]}`, `面板 ${PANEL_LABELS[panel]}`)}: {problemText[kind]}</Typography>)}
      </Alert>}
          </Stack>
        </AccordionDetails>
      </Accordion>
    </Stack>
    <Paper id="panel-inspector" component="aside" variant="outlined" sx={{ p: 2, display: "none", position: "sticky", top: 56, minWidth: 0, "@media (min-width:1400px)": { display: "block" } }} aria-label={t("Selected panel inspector", "选中面板检查器")}>
      {wide && inspectorBody}
    </Paper>
    <Drawer slotProps={{ paper: { role: "dialog", "aria-label": t("Selected panel inspector", "选中面板检查器"), "aria-modal": true } }} anchor="right" open={inspectorOpen && !wide} onClose={() => setInspectorOpen(false)} sx={{ "@media (min-width:1400px)": { display: "none" } }}>
      <Stack sx={{ width: { xs: "min(340px, 90vw)", sm: 340 }, p: 2 }} spacing={2}>
        <Button onClick={() => setInspectorOpen(false)}>{t("Return to figure", "返回组合图")}</Button>
        {!wide && inspectorBody}
      </Stack>
    </Drawer>
    {choosingFor !== null && <OtherProjectChart projectId={projectId} nameOf={titleOf} onClose={() => setChoosingFor(null)}
      onBrought={async (chartId) => {
        setCatalog(await researchFigureApi.sources(projectId));
        updatePanel(choosingFor, withChart(panels[choosingFor]!, chartId, () => false));
        setChoosingFor(null);
      }} />}
    </Box>
  </Paper>;
}
