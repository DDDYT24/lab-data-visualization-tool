"use client";

import { useEffect, useState } from "react";
import { Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, IconButton, Menu, MenuItem, Paper, Stack, TextField, Typography } from "@mui/material";
import ArrowDownwardRoundedIcon from "@mui/icons-material/ArrowDownwardRounded";
import ArrowUpwardRoundedIcon from "@mui/icons-material/ArrowUpwardRounded";
import DeleteOutlineRoundedIcon from "@mui/icons-material/DeleteOutlineRounded";
import {
  addLayer, autoLimits, MAX_LAYERS, moveLayer, noteDefaults, panelLayers, removeLayer, type AxisDraft, type PanelDraft,
} from "@/domain/figure-draft";
import type { BoundBracket, FigureAnnotation } from "@/domain/figure-spec";
import { layers, methods } from "@/domain/capabilities";
import { dateText, typedDate } from "@/domain/dates";
import type { ScientificChart, ScientificChartSpec } from "@/domain/research-charts";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { onScreen, type RenderPlan } from "@/domain/render-plan";
import { ChartSourceTable, ChartTestResults, singleComparison, type Comparison } from "@/features/workspace/shared/research-chart-results";
import { ResearchLabelField } from "@/features/workspace/shared/research-label-field";

type T = (en: string, cn: string) => string;
type PlanAxes = RenderPlan["panels"][number]["axes"];
type PlanAxis = PlanAxes["x"];
type Orientation = RenderPlan["panels"][number]["orientation"];

const shown = (value: number) => String(Number(value.toPrecision(6)));

/** A number typed freely: the draft changes only when the text parses, and empty means none. */
/** A number, or on an axis of dates the date that is typed for it. */
function NumberField({ label, name, value, onChange, placeholder, required = false, disabled, dates, t }: {
  t: T; label: string; name?: string; value: number | null; onChange: (value: number | null) => void; placeholder?: string; required?: boolean; disabled?: boolean; dates?: boolean;
}) {
  const written = (given: number | null) => given === null ? "" : dates ? dateText(given) : String(given);
  const read = (typed: string) => dates ? typedDate(typed) ?? NaN : Number(typed);
  const [text, setText] = useState(written(value));
  const [last, setLast] = useState(value);
  if (value !== last) { setLast(value); setText(written(value)); }
  const parsed = text.trim() === "" ? null : read(text);
  const invalid = (parsed === null && required) || (parsed !== null && !Number.isFinite(parsed));
  // `name` is the accessible name when the visible label is short ("From" under "X axis").
  return <TextField size="small" label={label} value={text} placeholder={placeholder} disabled={disabled} error={invalid}
    helperText={invalid ? (parsed === null ? t("Required", "必填") : dates ? t("Enter a date, such as 2026-03-04", "请输入日期，例如 2026-03-04") : t("Enter a number", "请输入数字")) : undefined}
    slotProps={{ htmlInput: { inputMode: dates ? "text" : "decimal", ...(name ? { "aria-label": name } : {}) } }} sx={{ minWidth: 0 }}
    onChange={(event) => {
      setText(event.target.value);
      const next = event.target.value.trim() === "" ? null : read(event.target.value);
      if (next === null ? !required : Number.isFinite(next)) { setLast(next); onChange(next); }
    }} />;
}

/** A category axis places by group: its fields pick a group instead of taking a number. */
function PositionField({ label, value, onChange, axis, disabled, t }: {
  t: T; label: string; value: number; onChange: (value: number) => void; axis: PlanAxis | undefined; disabled?: boolean;
}) {
  // Text dragged between two groups has the place of neither.
  const between = axis?.scale === "category" && !axis.ticks.some((tick) => tick.value === value);
  if (axis?.scale !== "category") return <NumberField t={t} label={label} value={value} required dates={axis?.dates} disabled={disabled} onChange={(next) => onChange(next!)} />;
  return <TextField select size="small" label={label} value={value} disabled={disabled} onChange={(event) => onChange(Number(event.target.value))}>
    {axis.ticks.map((tick) => <MenuItem key={tick.value} value={tick.value}>{tick.label.split("\n")[0]}</MenuItem>)}
    {between && <MenuItem value={value}>{t("Placed by hand", "手动放置")}</MenuItem>}
  </TextField>;
}

function AxisControls({ field, name, axis, control, shared, disabled, onChange, t }: {
  field: string; name: string; axis: PlanAxis | undefined; control: AxisDraft; shared: boolean; disabled: boolean; onChange: (control: AxisDraft) => void; t: T;
}) {
  if (axis?.scale === "category" || shared) {
    return <Stack direction="row" spacing={1} sx={{ alignItems: "baseline" }} data-figure-field={field} tabIndex={-1}>
      <Typography variant="subtitle2">{name}</Typography>
      <Typography variant="body2" color="text.secondary">{shared ? t("Shared across panels", "各面板共享") : t("Categories", "分类")}</Typography>
    </Stack>;
  }
  const auto = autoLimits(axis, control.scale);
  const [low, high] = control.domain ?? [null, null];
  const limits = (next: [number | null, number | null]) => onChange({
    ...control, domain: next[0] === null && next[1] === null ? null : next as [number, number],
  });
  const place = (value: number) => axis?.dates ? dateText(value) : shown(value);
  const half = low === null || high === null ? (low === null && high === null ? null : t("Give both limits", "请填写上下限")) : low >= high ? t("Lower limit must be below upper", "下限须小于上限") : null;
  return <Stack spacing={1} data-figure-field={field}>
    <Typography variant="subtitle2">{name}</Typography>
    <Box sx={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 1, "& > :first-of-type": { gridColumn: "1 / -1" } }}>
      <TextField select size="small" label={t(`${name} scale`, `${name}刻度`)} value={control.scale} disabled={disabled}
        onChange={(event) => onChange({ ...control, scale: event.target.value as AxisDraft["scale"], ticks: null })}>
        <MenuItem value="linear">{t("Linear", "线性")}</MenuItem>
        {!axis?.dates && <MenuItem value="log10">{t("Log 10", "对数 10")}</MenuItem>}
        {!axis?.dates && <MenuItem value="symlog">{t("Symmetric log", "对称对数")}</MenuItem>}
      </TextField>
      <NumberField t={t} label={t("From", "下限")} name={t(`${name} from`, `${name}下限`)} value={low} disabled={disabled} dates={axis?.dates} placeholder={auto ? place(auto[0]) : t("Auto", "自动")} onChange={(value) => limits([value, high])} />
      <NumberField t={t} label={t("To", "上限")} name={t(`${name} to`, `${name}上限`)} value={high} disabled={disabled} dates={axis?.dates} placeholder={auto ? place(auto[1]) : t("Auto", "自动")} onChange={(value) => limits([low, value])} />
    </Box>
    {half && <Typography role="alert" variant="caption" color="error">{half}</Typography>}
  </Stack>;
}

/** Where the legend is: wherever it fits, or where it was dropped on the figure. */
export function LegendField({ panel, disabled, onChange, t }: { panel: PanelDraft; disabled: boolean; onChange: (panel: PanelDraft) => void; t: T }) {
  const { legendAt, ...automatic } = panel;
  return <TextField select size="small" data-figure-field="legend" label={t("Legend position", "图例位置")} value={legendAt ? "placed" : "automatic"}
    disabled={disabled} onChange={(event) => { if (event.target.value === "automatic") onChange(automatic); }}>
    <MenuItem value="automatic">{t("Automatic", "自动")}</MenuItem>
    {legendAt && <MenuItem value="placed">{t("Placed by hand", "手动放置")}</MenuItem>}
  </TextField>;
}

type ManualNote = Exclude<FigureAnnotation, BoundBracket>;
const KINDS: ManualNote["kind"][] = ["text", "hline", "vline", "rect", "bracket"];

function NoteFields({ field, note, axes, orientation, disabled, onChange, t }: {
  field: string; note: ManualNote; axes: PlanAxes | null; orientation: Orientation; disabled: boolean; onChange: (note: FigureAnnotation) => void; t: T;
}) {
  const label = <ResearchLabelField data-figure-field={field} size="small" label={note.kind === "text" ? t("Text", "文字") : t("Label", "标签")} disabled={disabled}
    value={note.kind === "text" ? note.text : note.label} error={note.kind === "text" && !note.text.trim()}
    onChange={(event) => onChange(note.kind === "text" ? { ...note, text: event.target.value } : { ...note, label: event.target.value })} />;
  const pair = (name: string, values: [number, number], axis: PlanAxis | undefined, set: (values: [number, number]) => void) => <>
    <PositionField t={t} label={t(`${name} from`, `${name} 起`)} value={values[0]} axis={axis} disabled={disabled} onChange={(value) => set([value, values[1]])} />
    <PositionField t={t} label={t(`${name} to`, `${name} 止`)} value={values[1]} axis={axis} disabled={disabled} onChange={(value) => set([values[0], value])} />
  </>;
  // The note states places in x and y of the upright chart; the fields say where they are seen.
  const [x, y] = onScreen({ orientation }, "X", "Y");
  const fields = (() => {
    switch (note.kind) {
      case "text": return <>
        <PositionField t={t} label={x} value={note.x} axis={axes?.x} disabled={disabled} onChange={(value) => onChange({ ...note, x: value })} />
        <PositionField t={t} label={y} value={note.y} axis={axes?.y} disabled={disabled} onChange={(value) => onChange({ ...note, y: value })} />
      </>;
      case "hline": case "vline": return <PositionField t={t} label={note.kind === "hline" ? y : x} value={note.value}
        axis={note.kind === "hline" ? axes?.y : axes?.x} disabled={disabled} onChange={(value) => onChange({ ...note, value })} />;
      case "rect": return <>
        {pair(x, note.x, axes?.x, (values) => onChange({ ...note, x: values }))}
        {pair(y, note.y, axes?.y, (values) => onChange({ ...note, y: values }))}
      </>;
      case "bracket": return <>
        {pair(x, note.x, axes?.x, (values) => onChange({ ...note, x: values }))}
        <PositionField t={t} label={orientation === "horizontal" ? y : t("Height", "高度")} value={note.y} axis={axes?.y} disabled={disabled} onChange={(value) => onChange({ ...note, y: value })} />
      </>;
    }
  })();
  // One column: the inspector is 240–340px wide, and group names must not be cut.
  return <Stack spacing={1}>{label}{fields}</Stack>;
}

/** The charts the panel draws, top first as they stack; added charts come from the same research revision. */
function LayerList({ panel, label, candidates, chartName, chartTitle, disabled, onChange, t }: {
  panel: PanelDraft; label: string; candidates: string[]; chartName: (id: string) => string; chartTitle: (id: string) => string; disabled: boolean;
  onChange: (panel: PanelDraft) => void; t: T;
}) {
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  const layers = panelLayers(panel);
  return <Stack spacing={1}>
    <Stack direction="row" sx={{ alignItems: "center", justifyContent: "space-between" }}>
      <Typography variant="subtitle2">{t("Layers", "图层")}</Typography>
      <Button size="small" disabled={disabled || !candidates.length || layers.length >= MAX_LAYERS} aria-haspopup="menu"
        onClick={(event) => setMenu(event.currentTarget)} aria-label={t(`Add layer to panel ${label}`, `添加图层到面板 ${label}`)}>
        {t("Add", "添加")}
      </Button>
      <Menu anchorEl={menu} open={!!menu} onClose={() => setMenu(null)}>
        {candidates.map((id) => <MenuItem key={id} onClick={() => { setMenu(null); onChange(addLayer(panel, id)); }}>{chartName(id)}</MenuItem>)}
      </Menu>
    </Stack>
    <Stack component="ol" spacing={0.5} aria-label={t(`Layers of panel ${label}`, `面板 ${label} 的图层`)} sx={{ m: 0, p: 0, listStyle: "none" }}>
      {[...layers].reverse().map((id, place) => {
        // The list is narrow: it shows the chart's title; the name with its id is the tooltip and accessible name.
        const name = chartName(id), own = id === panel.chartId;
        return <Box component="li" key={id} sx={{ display: "flex", alignItems: "center", gap: 0.5, minWidth: 0 }}>
          <Typography variant="body2" sx={{ flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontWeight: own ? 600 : undefined }}
            title={own ? `${name} · ${t("the panel's chart, changed on its card", "面板的图表，在面板卡片上更换")}` : name}>
            {chartTitle(id)}
            {own && <Box component="span" sx={{ position: "absolute", width: "1px", height: "1px", overflow: "hidden", clipPath: "inset(50%)" }}>{t(" (panel's chart)", "（面板的图表）")}</Box>}
          </Typography>
          {layers.length > 1 && <>
            <IconButton size="small" disabled={disabled || place === 0} aria-label={t(`Move ${name} up`, `上移 ${name}`)}
              onClick={() => onChange(moveLayer(panel, id, 1))}><ArrowUpwardRoundedIcon fontSize="small" /></IconButton>
            <IconButton size="small" disabled={disabled || place === layers.length - 1} aria-label={t(`Move ${name} down`, `下移 ${name}`)}
              onClick={() => onChange(moveLayer(panel, id, -1))}><ArrowDownwardRoundedIcon fontSize="small" /></IconButton>
          </>}
          {/* The panel's own chart is changed or cleared on its card; its row keeps the column so the arrows line up. */}
          {own ? layers.length > 1 && <Box aria-hidden sx={{ width: 30, flexShrink: 0 }} />
            : <IconButton size="small" disabled={disabled} aria-label={t(`Remove layer ${name}`, `删除图层 ${name}`)}
              onClick={() => onChange(removeLayer(panel, id))}><DeleteOutlineRoundedIcon fontSize="small" /></IconButton>}
        </Box>;
      })}
    </Stack>
  </Stack>;
}

/** The selected panel's layers, own axes and annotations. */
export function ResearchFigurePanelEditor({ projectId, language, panel, label, axes, orientation, sharedX, sharedY, legend, candidates, chartName, chartTitle, disabled, onChange, t }: {
  projectId: string; language: "zh" | "en"; legend: boolean;
  panel: PanelDraft; label: string; axes: PlanAxes | null; orientation?: Orientation; sharedX: boolean; sharedY: boolean;
  candidates: string[]; chartName: (id: string) => string; chartTitle: (id: string) => string; disabled: boolean;
  onChange: (panel: PanelDraft) => void; t: T;
}) {
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  const [editing, setEditing] = useState<number | null>(null);
  const edited = editing === null ? null : panel.notes[editing];
  // Named as they are seen: the axis of the groups of a lying chart stands upright, and so does a line at a value.
  const [xName, yName] = onScreen({ orientation }, t("X axis", "X 轴"), t("Y axis", "Y 轴"));
  const [vline, hline] = onScreen({ orientation }, t("Vertical line", "竖直线"), t("Horizontal line", "水平线"));
  const kinds: Record<FigureAnnotation["kind"], string> = {
    text: t("Text", "文字"), hline, vline,
    rect: t("Shaded range", "阴影区间"), bracket: t("Significance bracket", "显著性括线"),
    bound_bracket: t("Result-bound bracket", "绑定检验结果的括线"),
  };
  const setNote = (index: number, note: FigureAnnotation | null) => onChange({
    ...panel, notes: note ? panel.notes.map((item, i) => (i === index ? note : item)) : panel.notes.filter((_, i) => i !== index),
  });
  return <Stack spacing={2} data-testid="figure-panel-editor">
    <LayerList panel={panel} label={label} candidates={candidates} chartName={chartName} chartTitle={chartTitle} disabled={disabled} onChange={onChange} t={t} />
    <AxisControls field="xAxis" name={xName} axis={axes?.x} control={panel.axes.x} shared={sharedX} disabled={disabled} t={t}
      onChange={(x) => onChange({ ...panel, axes: { ...panel.axes, x } })} />
    <AxisControls field="yAxis" name={yName} axis={axes?.y} control={panel.axes.y} shared={sharedY} disabled={disabled} t={t}
      onChange={(y) => onChange({ ...panel, axes: { ...panel.axes, y } })} />
    {legend && <LegendField panel={panel} disabled={disabled} onChange={onChange} t={t} />}
    <Stack direction="row" sx={{ alignItems: "center", justifyContent: "space-between" }}>
      <Typography variant="subtitle2">{t("Annotations", "标注")}</Typography>
      <Button size="small" disabled={disabled || panel.notes.length >= 20} aria-haspopup="menu" onClick={(event) => setMenu(event.currentTarget)}
        aria-label={t(`Add annotation to panel ${label}`, `添加标注到面板 ${label}`)}>
        {t("Add", "添加")}
      </Button>
      <Menu anchorEl={menu} open={!!menu} onClose={() => setMenu(null)}>
        {KINDS.map((kind) => <MenuItem key={kind} onClick={() => {
          setMenu(null);
          const note = noteDefaults(kind, axes, panel.axes);
          onChange({ ...panel, notes: [...panel.notes, note.kind === "text" ? { ...note, text: t("Note", "注释") } : note] });
        }}>{kinds[kind]}</MenuItem>)}
        <MenuItem onClick={() => { setMenu(null); setEditing(panel.notes.length); }}>{kinds.bound_bracket}</MenuItem>
      </Menu>
    </Stack>
    {panel.notes.map((note, index) => <Paper key={index} variant="outlined" sx={{ p: 1.5 }} aria-label={`${kinds[note.kind]} ${index + 1}`} component="section">
      <Stack spacing={1}>
        <Stack direction="row" sx={{ alignItems: "center", justifyContent: "space-between" }}>
          <Typography variant="body2">{kinds[note.kind]}</Typography>
          <IconButton size="small" disabled={disabled} aria-label={t(`Remove ${kinds[note.kind]} ${index + 1}`, `删除${kinds[note.kind]} ${index + 1}`)}
            onClick={() => setNote(index, null)}><DeleteOutlineRoundedIcon fontSize="small" /></IconButton>
        </Stack>
        {note.kind === "bound_bracket" && note.offset !== undefined && <Button size="small" disabled={disabled}
          onClick={() => { const automatic = { ...note }; delete automatic.offset; setNote(index, automatic); }}>{orientation === "horizontal" ? t("Automatic position", "自动位置") : t("Automatic height", "自动高度")}</Button>}
        {note.kind === "bound_bracket"
          ? <Button disabled={disabled} data-figure-field={`note:${index}`} onClick={() => setEditing(index)}>{note.pair.map(String).join(" − ")}{note.at !== null && ` (${note.at})`}</Button>
          : <NoteFields field={`note:${index}`} note={note} axes={axes} orientation={orientation} disabled={disabled} t={t} onChange={(next) => setNote(index, next)} />}
      </Stack>
    </Paper>)}
    {editing !== null && <BracketDialog projectId={projectId} language={language} ids={panelLayers(panel)}
      note={edited?.kind === "bound_bracket" ? edited : undefined} chartName={chartName} t={t} onClose={() => setEditing(null)}
      onSave={(note) => {
        if (editing === panel.notes.length) onChange({ ...panel, notes: [...panel.notes, note] });
        else setNote(editing, note);
        setEditing(null);
      }} />}
  </Stack>;
}

function BracketDialog({ projectId, language, ids, note, chartName, t, onSave, onClose }: {
  projectId: string; language: "zh" | "en"; ids: string[]; note?: BoundBracket; chartName: (id: string) => string;
  t: T; onSave: (note: BoundBracket) => void; onClose: () => void;
}) {
  const [id, setId] = useState(note?.chartId ?? ids[0]!);
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<ScientificChart | null>(null);
  const [error, setError] = useState(false);
  const [selection, setSelection] = useState<Comparison | null>(note ?? null);
  const [style, setStyle] = useState<BoundBracket["labelStyle"]>(note?.labelStyle ?? "p");
  const [useStored, setUseStored] = useState(!!note);
  useEffect(() => {
    let active = true;
    researchChartApi.get(projectId, id, offset).then((result) => { if (active) setPage(result); },
      () => { if (active) setError(true); });
    return () => { active = false; };
  }, [projectId, id, offset]);
  const chart = page?.id === id ? page : null;
  const analysis = chart?.analysis;
  const spec = chart?.spec as ScientificChartSpec | undefined;
  const comparisons = analysis?.result.comparisons;
  const withinGroups = ["within_group", "levels_first", "levels_all"].includes(comparisons?.method ?? "");
  const family = analysis && methods[analysis.method]?.family;
  const layout = spec && layers[spec.kind].xAxis;
  const canSelect = (c: Comparison) => {
    const cell = (group: Comparison["at"], level: Comparison["at"]) =>
      chart?.groups.find((g) => g.label === group)?.cells?.some((item) => item.label === level);
    if (comparisons?.method === "per_time") return c.pair.every((group) => cell(group, c.at));
    if (withinGroups) return c.pair.every((level) => cell(c.at, level));
    return family === "paired_readings" ? layout === "pairTimes" : layout === "group";
  };
  const available = analysis && spec ? comparisons?.rows.map((r) => ({ pair: r.groups, at: r.at ?? null }))
    ?? [singleComparison(analysis, spec.pairTimes)].filter((c): c is Comparison => !!c) : [];
  const eitherOrder = (comparisons || family === "two_groups") && analysis?.parameters.alternative === "two-sided";
  const chosen = (!useStored || (note?.method === analysis?.method && note?.comparisonMethod === (comparisons?.method ?? null)))
    && available.find((c) => selection && c.at === selection.at && canSelect(c) &&
      (c.pair.every((v, i) => v === selection.pair[i]) || (eitherOrder
        && c.pair.every((v, i) => v === selection.pair[1 - i]))));
  const rows = !chart || !chosen ? [] : chart.rows.filter((r) => {
    if (r.exclusionReason || r.state !== "observed") return false;
    if (family === "paired_readings") return r.group === chosen.at && chosen.pair.includes(r.time);
    if (withinGroups) return r.group === chosen.at && chosen.pair.includes(r.factorB ?? null);
    if (comparisons?.method === "per_time") return r.factorB === chosen.at && chosen.pair.includes(r.group);
    return chosen.pair.includes(r.group);
  });
  // The figure behind the dialog does not take its keys (undo).
  return <Dialog open onClose={onClose} fullWidth maxWidth="md" aria-labelledby="bracket-title" onKeyDown={(event) => event.stopPropagation()}>
    <DialogTitle id="bracket-title">{t("Result-bound bracket", "绑定检验结果的括线")}</DialogTitle>
    <DialogContent dividers><Stack spacing={2}>
      {ids.length > 1 && <TextField select label={t("Chart", "图表")} value={id} onChange={(event) => {
        setId(event.target.value); setOffset(0); setSelection(null); setUseStored(false); setError(false);
      }}>{ids.map((key) => <MenuItem key={key} value={key}>{chartName(key)}</MenuItem>)}</TextField>}
      {error ? <Alert severity="error">{t("Could not load chart results.", "无法加载图表结果。")}</Alert>
        : !chart ? <Typography role="status">{t("Loading results…", "正在加载结果…")}</Typography>
        : !available.some(canSelect) ? <Typography>{t("No comparison can be placed on this chart.", "此图表没有可标注的比较。")}</Typography>
        : analysis && spec && <ChartTestResults analysis={analysis} normalisation={chart.normalisation} names={{}}
          language={language} spec={spec} canSelect={canSelect} selection={chosen || null}
          onSelect={(c) => { setSelection(c); setUseStored(false); }} />}
      {chart && chosen && <>
        <ChartSourceTable rows={rows} sources={chart.sources} t={t} />
        {chart.totalRows > 100 && <Stack direction="row">
          <Button disabled={offset === 0 || chart.offset !== offset} onClick={() => setOffset(offset - 100)}>{t("Previous chart rows", "上一页图表数据")}</Button>
          <Button disabled={offset + 100 >= chart.totalRows || chart.offset !== offset} onClick={() => setOffset(offset + 100)}>{t("Next chart rows", "下一页图表数据")}</Button>
        </Stack>}
      </>}
      <TextField select size="small" label={t("Label style", "标签格式")} value={style}
        onChange={(e) => setStyle(e.target.value as BoundBracket["labelStyle"])}>
        {Object.entries({ decimal: "0.0255", compact: ".0255", p: "p = 0.0255", stars: t("Stars", "星号") })
          .map(([key, label]) => <MenuItem key={key} value={key}>{label}</MenuItem>)}
      </TextField>
    </Stack></DialogContent>
    <DialogActions><Button onClick={onClose}>{t("Close", "关闭")}</Button>
      <Button disabled={!chosen || error} onClick={() => { if (chosen && analysis) onSave({
        kind: "bound_bracket", chartId: id, method: analysis.method, comparisonMethod: comparisons?.method ?? null,
        pair: chosen.pair, at: chosen.at, labelStyle: style, ...(note?.offset !== undefined && { offset: note.offset }),
      }); }}>{note ? t("Update bracket", "更新括线") : t("Add bracket", "添加括线")}</Button>
    </DialogActions>
  </Dialog>;
}
