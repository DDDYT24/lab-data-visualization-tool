"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import {
  Alert, Box, Button, Chip, MenuItem, Paper, Skeleton, Stack, Table, TableBody, TableCell, TableContainer, TableHead, TableRow,
  TextField, Typography,
} from "@mui/material";

import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { layers } from "@/domain/capabilities";
import { chartChoices, newChartSettings, settingsOfChart, storedChartSettings, type ChartData, type ChartSettings } from "@/domain/chart-settings";
import { densePointThreshold } from "@/domain/chart-render-contract";
import { sameValue } from "@/domain/edit-history";
import type { RenderPlan } from "@/domain/render-plan";
import type { ChartDraftInput, ChartHistory, DrawnChart, ScientificChart, ScientificChartSpec } from "@/domain/research-charts";
import { shownUnit, sourceCell } from "@/domain/research-preparation";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { ChartPartLayer } from "./chart-part-layer";
import type { ChartPart } from "./chart-parts";
import { ChartPreflight } from "./chart-preflight";
import { DesktopPdfPreview } from "./desktop-pdf-preview";
import { desktopDraftValue, useDesktopDraft } from "./desktop-session";
import { ownScroll } from "./own-scroll";
import { ChartNumbers, ChartSourceTable, ChartTestResults, ChartXYResults } from "./research-chart-results";
import { ResearchChartSettings } from "./research-chart-settings";
import { letter } from "./research-table-entry";
import { TiffDownload } from "./tiff-download";
import { useChartDraft } from "./use-chart-draft";
import type { ChartEditor } from "./use-chart-settings";
import { EditHistoryButtons } from "./use-edit-history";
import { useRefusalText } from "./use-refusal-text";

/** The values above which a change is drawn when it is asked for (V2.7 plan, M3b). */
export const LIVE_VALUES = 10_000;

/** The chart data of an unsaved table, as a draft takes them. */
export type DraftTable = Extract<ChartDraftInput, { table: unknown }>["table"];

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
/** What asking again cannot change: a refusal, answered as one or, for settings no chart can have, as a 422. */
const isRefusal = (error: unknown) => !(error instanceof Error) || (error instanceof LabVizApiError && error.status === 422);
const interactive = (chart: ScientificChart) => chart.hasPlan && chart.observations <= densePointThreshold;
const reducible = { "@media (prefers-reduced-motion: reduce)": { transition: "none" } };

export function ResearchChartWorkspace({ projectId, editor, revisionId, table = null, values = 0, saveTable, active = true, pending, unapplied = false,
  onSaved, refreshKey = 0, mapping, groups = [], levels = [], fitGroupCount }: Partial<ChartData> & {
  projectId: string; editor: ChartEditor; revisionId: string | null; active?: boolean; onSaved?: () => void; refreshKey?: number;
  /** The table as edited since the revision; null while the revision is what is on the screen. */
  table?: DraftTable | null; values?: number;
  /** Saves that table and gives its revision; null when it could not be saved, which it says itself. */
  saveTable?: () => Promise<string | null>;
  /** What is on the screen cannot be drawn: nothing is there yet, or (`unapplied`) files wait to be applied. */
  pending: boolean; unapplied?: boolean;
}) {
  const zh = useLocale().startsWith("zh");
  const t = (en: string, cn: string) => zh ? cn : en;
  const text = useTranslations("researchChart");
  const language = zh ? "zh" : "en";
  const refusalText = useRefusalText();
  const { settings, edits } = editor;
  const [history, setHistory] = useState<ChartHistory>({ charts: [] });
  const [opened, setOpened] = useState<Opened | null>(null);
  const [selection, setSelection] = useState<{ of: string; ids: string[] } | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<{ tableSaved?: boolean; cause: unknown } | null>(null);
  const [saveAsked, setSaveAsked] = useState(false);
  // The part of the figure whose settings are open, and the one pointed at in the figure or in its list.
  const [part, setPart] = useState<ChartPart | null>(null);
  const [hovered, setHovered] = useState<ChartPart | null>(null);
  // What the unsaved table offers the settings, as the server last read it.
  const [read, setRead] = useState<DrawnChart["data"] | null>(null);
  const [recoveredDraft] = useState(() => desktopDraftValue(`chart:${projectId}`) as { selectedChartId?: string | null; selectedChartOffset?: number } | undefined);
  const initialSelection = useRef(recoveredDraft?.selectedChartId);
  const initialOffset = useRef(recoveredDraft?.selectedChartOffset ?? 0);

  const chart = opened?.chart ?? null;
  const savedSpec = chart?.spec as ScientificChartSpec | undefined;
  useEffect(() => { if (chart) initialOffset.current = chart.offset; }, [chart]);
  const savedGroups = chart?.revisionId === revisionId && savedSpec && layers[savedSpec.kind]?.xAxis === "numeric" ? chart!.groups.length : undefined;
  const data: ChartData = table && read ? { ...read, fitGroupCount: read.groups.length }
    : { mapping, groups, levels, fitGroupCount: fitGroupCount ?? savedGroups };
  const choices = chartChoices(settings, data, language);
  const { spec } = choices;
  // Of a revision the roles are known; what an unsaved table lacks, the answer to its draft says.
  const drawable = !pending && spec !== null && (table !== null || (revisionId !== null && !choices.missingRoles));
  const unchanged = opened !== null && opened.settings !== null && table === null && opened.revisionId === revisionId && sameChart(settings, opened.settings);

  const input = !active || busy || !drawable || unchanged ? null
    : JSON.stringify((table ? { spec, table } : { spec, revisionId: revisionId! }) satisfies ChartDraftInput);
  const live = values <= LIVE_VALUES;
  const draft = useChartDraft(projectId, input, live, setRead);

  useDesktopDraft(`chart:${projectId}`, projectId, { research: revisionId }, {
    ...settings, history: edits.stack,
    selectedChartId: chart?.id ?? recoveredDraft?.selectedChartId ?? null, selectedChartOffset: chart?.offset ?? recoveredDraft?.selectedChartOffset ?? 0,
    openedSettings: opened?.revisionId === revisionId ? opened.settings : null,
  }, (stored) => {
    const kept = storedChartSettings(stored);
    // Until 2.6 a saved chart was shown beside controls of its own. Those never used are the chart's now.
    if (!stored.openedSettings && sameValue(kept, newChartSettings())) return;
    editor.setSettings(kept);
    setOpened((old) => old && { ...old, settings: stored.openedSettings ? storedChartSettings(stored.openedSettings) : null });
    // Drafts stored before V2.6 have no undo steps.
    if (stored.history) edits.load(stored.history);
  }, !active || !busy, active && busy);

  // Read when a list arrives, which is after the settings may have been changed.
  const latest = useRef({ settings, stack: edits.stack });
  useEffect(() => { latest.current = { settings, stack: edits.stack }; });
  const { setSettings } = editor;
  useEffect(() => {
    if (!active) return;
    let mounted = true;
    researchChartApi.list(projectId).then(async (list) => {
      if (!mounted) return;
      const selected = initialSelection.current ?? list.charts[0]?.id;
      const saved = selected ? await researchChartApi.get(projectId, selected, initialOffset.current) : null;
      if (!mounted) return;
      initialSelection.current = saved?.id; setHistory(list);
      if (!saved) return;
      // Settings nobody touched become those of the chart that is opened with the project.
      const own = settingsOfChart(saved);
      const untouched = !latest.current.stack.undo.length && sameValue(latest.current.settings, newChartSettings());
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
    const own = settingsOfChart(saved);
    initialSelection.current = id;
    editor.change(own, true);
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

  const savedInThisLanguage = unchanged && savedSpec?.locale === language;
  const canSave = drawable && !busy && !savedInThisLanguage && !(draft.error && !draft.current);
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
      setHistory((old) => ({ charts: [created, ...old.charts] }));
      draft.clear(); onSaved?.();
    });
  }
  // A click between a change and its drawing saves once that is there, so what is saved was seen.
  const saveNow = saveAsked && !draft.drawing;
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
  // The last comparison keeps its place, unseen, while the next is computed: no old p is shown.
  // Saving asks for nothing, and what it saves is what is drawn.
  const resultsAreCurrent = unchanged || ((draft.current || (busy && saveAsked && live)) && !draft.view?.pending);
  const compared = unchanged ? chart : draft.compared?.chart ?? (drawn ? null : chart);
  // A chart saved by a later version can be of a kind this one does not know.
  const nameOf = (item: ScientificChartSpec) => item.title || layers[item.kind as string]?.title[language] || item.kind;
  const showFit = settings.showFitParameters ?? (unchanged && savedSpec?.fit ? interactive(chart!) : true);
  const fitInPlan = showFit && shownSpec?.locale === language && !!plan?.panels.some((panel) => panel.parameterTables?.length);

  const figure = drawn ? "draft" : chart?.id ?? "";
  const selected = selection?.of === figure ? selection.ids : [];
  const selectedRow = drawn ? undefined : chart?.rows.find((row) => row.id === selected[0]);
  const selectedCell = selected[0] ? drawn?.cells[selected[0]] : undefined;
  function selectObservations(ids: string[]) {
    setSelection({ of: figure, ids });
    if (drawn || !chart || chart.rows.some((row) => row.id === ids[0])) return;
    researchChartApi.getWithObservation(projectId, chart.id, ids[0]!).then((next) => {
      setOpened((old) => (old?.chart.id === next.id ? { ...old, chart: next } : old));
    }, (cause: unknown) => setError({ cause }));
  }
  const names = (of: ScientificChart | DrawnChart["chart"]) => "revisionId" in of && of.revisionId !== revisionId ? {}
    : { group: data.mapping?.group, factorB: data.mapping?.factorB, x: data.mapping?.x };

  return <Box data-testid="research-charts" onKeyDown={edits.onKeyDown} sx={{ display: "grid", gap: 2, alignItems: "start", minWidth: 0, gridTemplateColumns: "minmax(0,1fr)",
    "@media (min-width:1200px)": { gridTemplateColumns: "minmax(0,1fr) 288px" } }}>
    <Stack component="section" aria-label={text("figure")} spacing={1.5} sx={{ minWidth: 0 }}>
      <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1, alignItems: "center" }}>
        <TextField select size="small" label={t("Saved charts", "已保存图表")} value={chart?.id ?? ""} sx={{ flex: "1 1 180px", minWidth: 0 }}
          disabled={busy || !history.charts.length} onChange={(e) => e.target.value === "new" ? newChart() : void openChart(e.target.value)}
          // The chart that is open can be chosen again, to leave the changes made since.
          slotProps={{ select: { onClose: (event) => {
            const id = (event.currentTarget as HTMLElement | null)?.dataset?.value;
            if (id && id === chart?.id && !unchanged) void openChart(id);
          } } }}>
          {!history.charts.length && <MenuItem value="">{t("No saved charts", "暂无图表")}</MenuItem>}
          {!!history.charts.length && <MenuItem value="new">{text("newChart")}</MenuItem>}
          {history.charts.map((item) => <MenuItem key={item.id} value={item.id}>{nameOf(item.spec as ScientificChartSpec)} · {item.id.slice(0, 8)}</MenuItem>)}
        </TextField>
        {shownChart && <Chip size="small" variant="outlined" data-testid="chart-state" color={unchanged ? "success" : "default"} label={text(unchanged ? "saved" : "notSaved")} />}
        {!live && !unchanged && <Button variant="outlined" disabled={!drawable || busy || draft.drawing || draft.current} onClick={draft.redraw}>{text("redraw")}</Button>}
        <Button variant="contained" disabled={!canSave && !saveAsked} onClick={() => setSaveAsked(true)}>{busy && saveAsked ? text("saving") : text("saveChart")}</Button>
      </Stack>
      {unapplied && <Alert severity="info">{t(
        "Apply your research preparation before creating a chart. Existing charts keep their original revision.",
        "请先应用研究数据准备，再创建图表。历史图表仍绑定原版本。")}</Alert>}
      {error && <Alert severity="error">{error.tableSaved ? text("tableSavedOnly", { reason: refusalText(error.cause) })
        : <>{t("Chart unavailable: ", "图表暂不可用：")}{refusalText(error.cause)}</>}</Alert>}
      {!!draft.error && <Alert severity="error" data-testid="chart-refusal" action={!live || isRefusal(draft.error) ? undefined
        : <Button color="inherit" size="small" onClick={draft.redraw}>{text("retry")}</Button>}>
        {text(draft.current ? "resultsNotComputed" : "notDrawn", { reason: refusalText(draft.error) })}</Alert>}
      {/* The header of numbers is told beside the table; an exclusion that finds no value is told here, where its value would show. */}
      {!!drawn?.exclusionNotice && <Alert severity="warning" data-testid="chart-exclusions-unplaced">
        {text("exclusionsUnplaced", { cells: drawn.exclusionNotice.cells.map(([row, column]) => `${letter(column)}${row + 1}`).join(", ") })}</Alert>}
      {unchanged && chart!.revisionId !== revisionId && <Alert severity="info" action={revisionId && !pending
        ? <Button color="inherit" size="small" onClick={() => setOpened({ ...opened, settings: null })}>{text("useCurrentData")}</Button> : undefined}>
        {t("Historical chart: its data differ from the current research revision.", "历史图表：其数据版本与当前研究版本不同。")}</Alert>}
      <Paper variant="outlined" aria-busy={computing} sx={{ p: { xs: 1, sm: 1.5 }, position: "relative", minWidth: 0 }}>
        {/* A drawing that is not of the table and settings any more steps back when the next takes long. */}
        <Box sx={{ opacity: outdated ? 0.4 : 1, transition: "opacity 180ms ease", transitionDelay: outdated ? "200ms" : "0ms", ...reducible }}>
          {!active ? null : plan && shownSpec ? <RenderPlanChart label={nameOf(shownSpec)} onSelect={selectObservations} plan={plan}
            selected={selected} showParameterTables={!shownSpec.fit || fitInPlan}
            over={(canvas) => <ChartPartLayer chart={canvas} plan={plan} {...partNames} part={part} hovered={hovered} onHover={setHovered} onPart={setPart} />} />
            : chart && savedSpec && !planOf ? <Stack spacing={1}>
              {interactive(chart) && <Alert severity="warning" role="status">{t("Interactive view unavailable; showing the saved image.", "交互视图暂不可用，显示已保存的图片。")}</Alert>}
              <Box component="img" src={researchChartApi.artifact(projectId, chart.id, "png", false, true)}
                alt={nameOf(savedSpec)} sx={{ width: "100%", height: "auto", bgcolor: "white" }} />
            </Stack>
            : planOf || draft.drawing || busy ? <Skeleton height={440} variant="rounded" />
            : <Stack sx={{ height: 440, alignItems: "center", justifyContent: "center" }}>
              <Typography color="text.secondary">{text("figureHere")}</Typography></Stack>}
        </Box>
      </Paper>
      {selectedRow && <Typography role="status" variant="body2" data-testid="chart-selection">
        {selectedRow.sampleLabel ?? "?"} · {selectedRow.group ?? t("Undeclared group", "未声明分组")} · {selectedRow.value ?? "—"} {shownUnit(selectedRow.unit)} ·{" "}
        {selectedRow.lineage.map((cell) => sourceCell(cell, chart!.sources.find((source) => source.id === cell.sourceId)?.name ?? "")).join("; ")}
      </Typography>}
      {selectedCell && <Typography role="status" variant="body2" data-testid="chart-selection">
        {text("pointCell", { column: drawn!.columns[selectedCell[2]] ?? "", row: selectedCell[1] + 1 })}</Typography>}
      {computing && <Typography role="status" variant="body2" color="text.secondary" data-testid="chart-computing">{text("computing")}</Typography>}
      {shownChart && shownSpec && <Stack spacing={1} sx={{ minWidth: 0, ...(outdated && { visibility: "hidden" }) }}>
        <Typography variant="body2" data-testid="chart-counts">
          {t("Observations", "观测")}: {shownChart.observations} · {t("Excluded", "已排除")}: {shownChart.excluded}
          {unchanged && <> · {t("Research revision", "研究版本")}: {chart!.revisionId.slice(0, 8)}</>}
        </Typography>
        <ChartNumbers chart={shownChart} spec={shownSpec} language={language} />
        {(shownSpec.fit || shownSpec.auc) && <ChartXYResults projectId={projectId} chartId={chart?.id ?? ""} given={drawn?.chart ?? opened?.drawn}
          showFit={!!shownSpec.fit && showFit && !fitInPlan} showAuc={!!shownSpec.auc} language={language} />}
      </Stack>}
      {compared?.analysis && !(draft.error && !unchanged) && <Box sx={{ minWidth: 0, ...(!resultsAreCurrent && { visibility: "hidden" }) }}>
        <ChartTestResults analysis={compared.analysis} normalisation={compared.normalisation} spec={compared.spec as ScientificChartSpec} language={language} names={names(compared)} />
      </Box>}
      {unchanged && savedSpec && <>
        {!!chart!.pairCount && <TableContainer tabIndex={0}><Table size="small" aria-label={t("Paired changes", "配对变化表")}>
          <TableHead><TableRow>{[t("Sample", "样本"), savedSpec.pairTimes[0], savedSpec.pairTimes[1],
            t("Second minus first", "第二次减第一次")].map((label, i) => <TableCell key={i}>{label}</TableCell>)}</TableRow></TableHead>
          <TableBody>{active && chart!.pairs.map((pair) => <TableRow key={pair.sampleId}>
            <TableCell>{pair.sampleLabel}</TableCell><TableCell>{pair.first}</TableCell>
            <TableCell>{pair.second}</TableCell><TableCell>{pair.delta}</TableCell>
          </TableRow>)}</TableBody>
        </Table></TableContainer>}
        {active && <ChartPreflight queryKey={[projectId, chart!.id]} load={(signal) => researchChartApi.preflight(projectId, chart!.id, signal)} />}
        <Stack direction="row" sx={{ flexWrap: "wrap", gap: 1 }}>
          <TiffDownload key={chart!.id} filename={`research-${chart!.id}.tiff`} load={dpi => researchChartApi.tiff(projectId, chart!.id, dpi)} />
          <DesktopPdfPreview href={researchChartApi.artifact(projectId, chart!.id, "pdf", false)} />
          {(["png", "svg", "pdf", "json"] as const).map((format) => <Button component="a" key={format}
            href={researchChartApi.artifact(projectId, chart!.id, format, true)} download>
            {t("Download", "下载")} {format.toUpperCase()}</Button>)}
        </Stack>
        <Typography variant="body2">{t("Seed", "种子")}: {savedSpec.jitterSeed} · SHA256 {chart!.resultSha256.slice(0, 12)}</Typography>
        <Typography component="h3" variant="h6">{t("Chart source data", "图表来源数据")}</Typography>
        <ChartSourceTable rows={active ? chart!.rows : []} sources={chart!.sources} selected={selected} t={t} />
        <Stack direction="row" spacing={1} useFlexGap sx={{ flexWrap: "wrap", alignItems: "center" }}>
          <Button disabled={busy || chart!.offset === 0} onClick={() => void turnPage(Math.max(0, chart!.offset - 100))}>{t("Previous chart rows", "上一页图表数据")}</Button>
          <Typography>{chart!.offset + 1}–{Math.min(chart!.offset + 100, chart!.totalRows)} / {chart!.totalRows}</Typography>
          <Button disabled={busy || chart!.offset + 100 >= chart!.totalRows} onClick={() => void turnPage(chart!.offset + 100)}>{t("Next chart rows", "下一页图表数据")}</Button>
        </Stack>
      </>}
    </Stack>
    <Paper component="section" variant="outlined" tabIndex={0} aria-label={text("settings")} sx={{ p: 2, minWidth: 0, "@media (min-width:1200px)": ownScroll }}>
      <Box component="fieldset" disabled={busy} sx={{ border: 0, p: 0, m: 0, minWidth: 0 }}>
        <Stack spacing={2}>
          <EditHistoryButtons compact history={edits} disabled={busy} />
          <ResearchChartSettings editor={editor} choices={choices} data={data} showFit={showFit} language={language}
            drawn={shownSpec} marksFit={compared?.marksFit ?? "all"} part={part} onPart={setPart} hovered={hovered} onHover={setHovered} />
        </Stack>
      </Box>
    </Paper>
  </Box>;
}
