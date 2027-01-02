"use client";

import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Box, Button, ButtonBase, IconButton, Stack, Table, TableBody, TableCell, TableRow, TextField, ToggleButton, ToggleButtonGroup, Typography } from "@mui/material";
import AddRoundedIcon from "@mui/icons-material/AddRounded";
import CloseRoundedIcon from "@mui/icons-material/CloseRounded";
import type { EChartsType } from "echarts";
import { useTranslations } from "next-intl";

import { focusRing, moves, spring, still } from "@/components/common/styles";
import type { ChartEditor } from "@/features/workspace/shared/chart-editor";
import type { RenderPlan } from "@/domain/render-plan";
import { askedPeakFit, peakBaselines, peakShapes, type FittedPeak, type PeakFit, type ScientificChartSpec } from "@/domain/research-charts";
import { paperAccent } from "@/theme/theme";
import { samePart, type ChartPart } from "./chart-parts";

/** A fitted peak, named by its number from the left, in the colour the figure has it in. */
export type DrawnPeak = FittedPeak & { name: string; color?: string };

export type PeakProps = {
  /** The data gave a straight line under the peaks, also where a curve was asked for. */
  straight?: boolean;
  /** Where the data begin and end on the x axis. */
  span?: [number, number];
  /** The fitted peaks of the figure on the screen, and what the workspace does with them. */
  peaks?: DrawnPeak[]; placing?: boolean; onPlacing?: (placing: boolean) => void;
  /** An option of the fit that is pointed at, to show what it would draw. */
  onPeek?: (fit: PeakFit | null) => void;
};

export function drawnPeaks(fitted: FittedPeak[] | undefined, plan: RenderPlan | null | undefined): DrawnPeak[] | undefined {
  return fitted?.map((peak, index) => {
    const mark = plan?.panels[0]?.marks.find(({ id }) => id === `peak:${index}`);
    return { ...peak, name: String(index + 1), color: mark && "color" in mark ? mark.color : undefined };
  });
}

/** Where the readings that are drawn begin and end. */
export function dataEnds(plan: RenderPlan | null | undefined): [number, number] | undefined {
  const marks = plan?.panels[0]?.marks ?? [];
  // Curves above each other have no points; the axis begins and ends with their readings.
  if (marks.some(({ id }) => id.startsWith("offset:"))) return plan!.panels[0]!.axes.x.domain as [number, number];
  const mark = marks.find(({ kind }) => kind === "points");
  if (mark?.kind !== "points" || !mark.x.length) return undefined;
  return [mark.x.reduce((a, b) => Math.min(a, b)), mark.x.reduce((a, b) => Math.max(a, b))];
}

/** The server gives a place back with ten digits. */
const samePlace = (a: number, b: number) => Math.abs(a - b) <= 1e-8 * Math.max(Math.abs(a), Math.abs(b));
/** Where the peaks are asked for: as chosen, or where the server found them. */
const placesOf = (fit: PeakFit, found: DrawnPeak[]) => fit.positions ?? found.map(({ position }) => position);
export const withPeak = (fit: PeakFit, found: DrawnPeak[], place: number): PeakFit => ({ ...fit, positions: [...placesOf(fit, found), Number(place.toPrecision(10))] });
/** Without the peak that was asked for nearest to a place. */
export function withoutPeak(fit: PeakFit, found: DrawnPeak[], place: number): PeakFit {
  const places = placesOf(fit, found);
  const nearest = places.reduce((best, each, index) => Math.abs(each - place) < Math.abs(places[best]! - place) ? index : best, 0);
  return { ...fit, positions: places.filter((_, index) => index !== nearest) };
}

/** An end that was cleared is gone from the settings, as in a chart that never had one. */
const ranged = (fit: PeakFit): PeakFit => ({ ...askedPeakFit(fit), positions: fit.positions });

const toggle = { textTransform: "none", px: 0.5, minHeight: 36, flex: "1 1 auto", width: "auto", whiteSpace: "nowrap" };
const row = { display: "flex", alignItems: "center", height: 40, borderRadius: 1, transition: "background-color 150ms", ...still };

/** One end of the part that is fitted: taken when it is left or with Enter, as half a number would be another fit. */
function RangeEnd({ label, value, placeholder, fits, onTake }: { label: string; value: number | undefined | null; placeholder?: string; fits: (value: number) => boolean; onTake: (value: number | null) => void }) {
  const t = useTranslations("chartSettings");
  const written = value == null ? "" : String(value);
  const [text, setText] = useState(written), [last, setLast] = useState(written);
  if (written !== last) { setLast(written); setText(written); }
  const typed = text.trim() === "" ? null : Number(text);
  const wrong = typed !== null && !(Number.isFinite(typed) && fits(typed));
  const take = () => { if (!wrong && typed !== (value ?? null)) onTake(typed); };
  return <TextField size="small" fullWidth label={label} value={text} placeholder={placeholder} error={wrong} helperText={wrong ? t("peak.badRange") : undefined}
    onChange={(event) => setText(event.target.value)} onBlur={take} onKeyDown={(event) => { if (event.key === "Enter") take(); }}
    slotProps={{ htmlInput: { inputMode: "decimal" }, inputLabel: { shrink: true } }} />;
}

const heading = (text: string) => <Typography component="h3" variant="body2" sx={{ fontWeight: 600, px: 0.75, minHeight: 36, display: "flex", alignItems: "center", flex: 1 }}>{text}</Typography>;

/** How peaks are fitted, of one curve or of each. An option that is pointed at is shown in the figure before it is taken. */
export function PeakOptions({ editor: { settings, change }, span, straight, onPeek }: Pick<PeakProps, "span" | "straight" | "onPeek"> & { editor: ChartEditor }) {
  const t = useTranslations("chartSettings");
  const fit = settings.peakFit;
  const choice = <T extends string>(name: string, options: readonly T[], value: T, label: (key: T) => string, taken: (key: T) => PeakFit) => <Box>
    {heading(name)}
    <ToggleButtonGroup exclusive fullWidth size="small" aria-label={name} value={value} onPointerLeave={() => onPeek?.(null)}
      onChange={(_, next: T | null) => { if (next) change({ peakFit: taken(next) }, true); }}>
      {options.map((key) => <ToggleButton key={key} value={key} sx={toggle}
        onPointerEnter={(event) => { if (event.pointerType !== "touch") onPeek?.(key === value ? null : taken(key)); }}>{label(key)}</ToggleButton>)}
    </ToggleButtonGroup>
  </Box>;
  return <>
    {choice(t("peak.shape"), peakShapes, fit.shape, (key) => t(`peak.shapes.${key}`), (shape) => ({ ...fit, shape }))}
    {choice(t("peak.baseline"), peakBaselines, fit.baseline, (key) => t(`peak.baselines.${key}`), (baseline) => ({ ...fit, baseline }))}
    {fit.baseline === "curve" && straight && <Typography role="status" variant="body2" color="text.secondary" sx={{ px: 0.75 }}>{t("peak.straight")}</Typography>}
    <Box role="group" aria-label={t("peak.range")}>
      {heading(t("peak.range"))}
      <Stack direction="row" spacing={1} sx={{ pt: 0.75 }}>
        <RangeEnd label={t("peak.low")} value={fit.low} placeholder={span && String(span[0])} fits={(low) => low < (fit.high ?? Infinity)} onTake={(low) => change({ peakFit: ranged({ ...fit, low }) }, true)} />
        <RangeEnd label={t("peak.high")} value={fit.high} placeholder={span && String(span[1])} fits={(high) => high > (fit.low ?? -Infinity)} onTake={(high) => change({ peakFit: ranged({ ...fit, high }) }, true)} />
      </Stack>
    </Box>
  </>;
}

/** How the peaks are fitted, and which. */
export function ChartPeaks({ editor, span, straight, peaks, placing = false, onPlacing, onPeek, hovered, onHover, onPart }: PeakProps & {
  editor: ChartEditor;
  hovered: ChartPart | null; onHover: (part: ChartPart | null) => void; onPart: (part: ChartPart) => void;
}) {
  const t = useTranslations("chartSettings");
  const { settings, change } = editor, fit = settings.peakFit, drawn = peaks ?? [];
  const add = useRef<HTMLButtonElement>(null), placed = useRef(placing);
  // What had the focus is gone when a peak is placed or taken out: the keyboard goes on from here.
  useEffect(() => {
    if (placed.current && !placing && document.activeElement === document.body) add.current?.focus({ preventScroll: true });
    placed.current = placing;
  }, [placing]);
  // One that was taken out is gone at once, not when the next fit is there.
  const listed = fit.positions ? drawn.filter(({ position }) => fit.positions!.some((place) => samePlace(place, position))) : drawn;
  return <Stack spacing={1.5} data-testid="chart-peaks">
    <PeakOptions editor={editor} span={span} straight={straight} onPeek={onPeek} />
    <Box>
      <Stack direction="row" sx={{ alignItems: "center" }}>
        {heading(t("peak.list"))}
        {fit.positions && <Button size="small" onClick={() => change({ peakFit: { ...fit, positions: null } }, true)}>{t("peak.find")}</Button>}
      </Stack>
      <Box component="ul" aria-label={t("peak.list")} sx={{ listStyle: "none", m: 0, p: 0 }}>
        {listed.map((peak) => {
          const part = { kind: "peak", name: peak.name } as const, lit = samePart(hovered, part);
          return <Box component="li" key={peak.position} onPointerEnter={() => onHover(part)} onPointerLeave={() => onHover(null)}
            sx={{ ...row, bgcolor: lit ? "action.hover" : "transparent" }}>
            <ButtonBase disableRipple data-part={`peak:${peak.name}`} onClick={() => onPart(part)}
              sx={{ flex: 1, minWidth: 0, height: 1, gap: 1.25, px: 0.75, justifyContent: "flex-start", textAlign: "left", borderRadius: 1, "&:focus-visible": focusRing }}>
              <Box aria-hidden sx={{ width: 14, height: 14, flex: "none", borderRadius: "4px", bgcolor: peak.color, transition: moves, ...(lit && { transform: "scale(1.15)" }), ...still }} />
              <Typography component="span" variant="body2" noWrap sx={{ flex: 1 }}>{t("partNamed.peak", { name: peak.name })}</Typography>
              <Typography component="span" variant="body2" color="text.secondary" sx={{ fontVariantNumeric: "tabular-nums" }}>{peak.centre.text.split(" ± ")[0]}</Typography>
            </ButtonBase>
            <IconButton size="small" aria-label={t("peak.remove", { name: peak.name })} title={t("peak.remove", { name: peak.name })}
              onClick={() => { onHover(null); add.current?.focus({ preventScroll: true }); change({ peakFit: withoutPeak(fit, drawn, peak.position) }, true); }}
              sx={{ color: "text.disabled", "li:hover &, &:focus-visible": { color: "text.secondary" }, "&:focus-visible": focusRing }}><CloseRoundedIcon fontSize="small" /></IconButton>
          </Box>;
        })}
      </Box>
      {(peaks || fit.positions) && !listed.length && <Typography variant="body2" color="text.secondary" sx={{ px: 0.75, py: 1 }}>{t("peak.none")}</Typography>}
      {/* It keeps the focus where a fit is refused right after a peak was placed. */}
      <Button ref={add} fullWidth size="small" disabled={!peaks} variant={placing ? "contained" : "outlined"} aria-pressed={placing} startIcon={<AddRoundedIcon />} aria-disabled={!onPlacing || undefined}
        onClick={() => onPlacing?.(!placing)} sx={{ mt: 0.5, minHeight: 36, ...(!onPlacing && { opacity: 0.5, cursor: "default" }) }}>
        {t(placing ? "peak.place" : "peak.add")}</Button>
    </Box>
  </Stack>;
}

/** What the fit says of one peak. */
export function PeakNumbers({ editor: { settings, change }, drawn, peaks = [], name }: PeakProps & { editor: ChartEditor; drawn: ScientificChartSpec | undefined; name: string }) {
  const t = useTranslations("chartSettings");
  const peak = peaks.find((each) => each.name === name);
  if (!peak) return null;
  const rows: [string, string][] = [
    ...(["centre", "width", "height", "area"] as const).map((key) => [t(`peak.${key}`), peak[key].text] as [string, string]),
    [t("peak.share"), `${(peak.share * 100).toFixed(1)} %`],
    ...(drawn?.peakFit?.shape === "pseudo_voigt" ? [[t("peak.mixture"), peak.mixture.text] as [string, string]] : []),
  ];
  return <Stack spacing={2}>
    <Table size="small" sx={{ fontVariantNumeric: "tabular-nums", "& td, & th": { px: 0.5 } }}><TableBody>
      {rows.map(([label, value]) => <TableRow key={label}>
        <TableCell component="th" scope="row" sx={{ color: "text.secondary" }}>{label}</TableCell><TableCell align="right" sx={{ whiteSpace: "nowrap" }}>{value}</TableCell>
      </TableRow>)}
    </TableBody></Table>
    <Button size="small" variant="outlined" onClick={() => change({ peakFit: withoutPeak(settings.peakFit, peaks, peak.position) }, true)}>{t("peak.remove", { name })}</Button>
  </Stack>;
}

type Plot = { left: number; top: number; width: number; height: number; low: number; high: number };

/** The plot while the place of a new peak is chosen in it, by the pointer or the arrow keys; Enter or a click takes it. */
export function PeakPlacer({ chart, plan, ready = true, onPlace, onCancel }: { chart: EChartsType; plan: RenderPlan; ready?: boolean; onPlace: (x: number) => void; onCancel: () => void }) {
  const t = useTranslations("chartSettings");
  const [plot, setPlot] = useState<Plot | null>(null);
  const [place, setPlace] = useState<number | null>(null);
  const own = useRef<HTMLDivElement>(null);
  const curve = plan.panels[0]!.marks.find(({ id }) => id === "fit:total");
  const ends = curve?.kind === "polyline" ? [curve.x[0]!, curve.x.at(-1)!] as const : plan.panels[0]!.axes.x.domain;
  const [first, last] = ends;

  useEffect(() => {
    const measure = () => {
      if (chart.isDisposed()) return;
      const [grid] = chart.getOption().grid as { left: number; right: number; top: number; bottom: number }[];
      const width = chart.getWidth() - grid!.left - grid!.right;
      const xAt = (pixel: number) => chart.convertFromPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [pixel, grid!.top])[0]!;
      const next = { left: grid!.left, top: grid!.top, width, height: chart.getHeight() - grid!.top - grid!.bottom, low: xAt(grid!.left), high: xAt(grid!.left + width) };
      setPlot((old) => JSON.stringify(old) === JSON.stringify(next) ? old : next);
    };
    measure();
    chart.on("finished", measure);
    return () => { if (!chart.isDisposed()) chart.off("finished", measure); };
  }, [chart]);
  const there = plot !== null;
  useEffect(() => { if (there) own.current?.focus(); }, [there]);
  if (!plot) return null;

  const span = plot.high - plot.low, step = span / plot.width;
  const kept = (x: number) => Math.min(last, Math.max(first, x));
  const at = place ?? kept((plot.low + plot.high) / 2);
  // As exact as a pixel.
  const digits = Math.min(10, Math.max(0, -Number(step.toExponential().split("e")[1])));
  const under = (event: { clientX: number }) => kept(plot.low + (event.clientX - own.current!.getBoundingClientRect().left) * step);
  const take = (x: number) => ready && onPlace(kept(Number(x.toFixed(digits))));
  function keyDown(event: KeyboardEvent) {
    const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
    if (by) setPlace(kept(at + by * step * (event.shiftKey ? 25 : 4)));
    else if (event.key === "Enter" || event.key === " ") take(at);
    else if (event.key === "Escape") onCancel();
    else return;
    event.preventDefault(); event.stopPropagation();
  }
  return <Box ref={own} role="slider" tabIndex={0} aria-label={t("peak.newPeak")} aria-valuemin={first} aria-valuemax={last} aria-valuenow={at} aria-valuetext={at.toFixed(digits)} data-testid="peak-placer"
    onKeyDown={keyDown} onPointerDown={(event) => setPlace(under(event))} onPointerMove={(event) => setPlace(under(event))} onClick={(event) => take(under(event))}
    style={{ left: plot.left, top: plot.top, width: plot.width, height: plot.height }}
    sx={{ position: "absolute", zIndex: 1, cursor: ready ? "crosshair" : "progress", outline: "none", borderRadius: 1, boxShadow: `inset 0 0 0 1.5px ${paperAccent}`, touchAction: "none",
      "@keyframes labviz-place": { from: { opacity: 0 } }, animation: `labviz-place 180ms ${spring}`, ...still }}>
    <Box aria-hidden style={{ transform: `translateX(${(at - plot.low) / step}px)` }} sx={{ position: "absolute", top: 0, bottom: 0, left: 0, width: 0, borderLeft: `1.5px solid ${paperAccent}` }}>
      <Box sx={{ position: "absolute", top: 6, left: 0, transform: "translateX(-50%)", px: 0.75, py: 0.25, borderRadius: 1, bgcolor: paperAccent, color: "white", fontSize: 12, lineHeight: 1.4, whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{at.toFixed(digits)}</Box>
    </Box>
  </Box>;
}
