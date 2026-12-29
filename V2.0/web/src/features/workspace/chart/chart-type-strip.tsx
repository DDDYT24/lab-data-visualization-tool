"use client";

import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { useLocale, useTranslations } from "next-intl";
import { Box, ButtonBase, Fade, Tooltip, Typography } from "@mui/material";

import { planPicture } from "@/components/common/plan-picture";
import { RenderPlanChart } from "@/components/common/render-plan-chart";
import { focusRing, moves, still } from "@/components/common/styles";
import { layers, pairedKind, type LayerKind } from "@/domain/capabilities";
import type { RenderPlan } from "@/domain/render-plan";
import type { TableType } from "@/domain/research-preparation";
import { useRefusalText } from "@/lib/use-refusal-text";
import { chartTypes, isOwnChart, type ChartType, type ChartTypeKey, type DataPlace, type Lack } from "./chart-types";

const WIDTH = 96, HEIGHT = 58;
/** Crossing the strip on the way to somewhere else shows nothing. */
const POINT_MS = 80;
/** How far a pointer slips during a press that is still meant. */
const SLIP = 16;
const none: readonly string[] = [];
const ignore = () => {};

type StripProps = {
  types: (ChartType & { plan?: RenderPlan | null; current?: boolean })[]; chosen: ChartTypeKey; place?: DataPlace;
  /** Until the table is read its place is kept. */
  ready?: boolean; disabled?: boolean;
  /** The rows of the table can be read as the pairs that a type needs. */
  pairable?: boolean;
  onPoint?: (key: ChartTypeKey | null) => void; onInside?: (inside: boolean) => void; onTake?: (key: ChartTypeKey) => void;
};

/** A plain sign of a type, from what the registry says of it. */
function Sign({ type }: { type: ChartTypeKey }) {
  const layer = isOwnChart(type) ? null : layers[type];
  const lines = type === "survival" ? "M14 12H34V22H54V34H82" : layer?.options.includes("peakFit") ? "M12 48C26 48 28 24 34 24S42 46 50 46S58 11 65 11S74 48 88 48" : layer?.options.includes("offset") ? "M12 48C32 48 33 37 40 37S48 48 88 48M12 33C32 33 33 21 40 21S48 33 88 33M12 18C32 18 33 6 40 6S48 18 88 18" : layer?.xAxis === "numeric" ? "M14 46C40 44 44 14 82 13" : layer?.xAxis === "pairTimes" ? "M30 40L66 16M30 32L66 24M30 46L66 34" : null;
  const counts = layer?.xAxis === "value", bars = !layer || counts || !!layer.limits.minimumSummaries;
  const places = counts ? [22, 34, 46, 58, 70] : layer?.xAxis === "groupFactorB" ? [20, 33, 58, 71] : [24, 48, 72];
  const top = (at: number) => (counts ? [42, 26, 12, 22, 38] : [30, 16, 24, 34])[at]!;
  const half = counts ? 6 : 5;
  return <Box component="svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} aria-hidden data-sign sx={{ width: 1, height: 1, display: "block", fill: "none", stroke: "currentColor", strokeWidth: 1.5, color: "text.secondary" }}>
    <path d="M8 6V52H90" strokeWidth={1} />
    {layer?.options.includes("heat") ? [0, 1, 2].flatMap((row) => [0, 1, 2, 3].map((at) => <rect key={`${row}:${at}`} x={16 + 17 * at} y={9 + 14 * row} width={15} height={12} fill="currentColor" stroke="none" opacity={[0.15, 0.7, 0.4, 0.25, 0.55][(3 * row + 2 * at) % 5]} />))
      : lines ? <path d={lines} /> : places.map((x, at) => bars ? <rect key={x} x={x - half} y={top(at)} width={2 * half} height={52 - top(at)} />
      : layer!.options.includes("bandwidth") ? <path key={x} d={`M${x} ${top(at) - 8}q9 13 0 24q-9 -11 0 -24`} />
        : layer!.defaultSummary === "none" ? <path key={x} d={`M${x - 6} ${top(at) - 4}h12v14h-12zM${x - 6} ${top(at) + 3}h12M${x} ${top(at) - 4}v-6M${x} ${top(at) + 10}v6`} />
          : [0, 7, 14].map((step) => <circle key={`${x}:${step}`} cx={x + (step === 7 ? 3 : -2)} cy={top(at) + step - 4} r={1.8} />))}
  </Box>;
}

/** The marks of a plan as a still picture, drawn when the browser has time. */
function Picture({ plan, type }: { plan: RenderPlan; type: ChartTypeKey }) {
  const [address, setAddress] = useState<string | null>(null);
  useEffect(() => {
    let wanted = true;
    const draw = () => void planPicture(plan).then((next) => { if (wanted) setAddress(next); }, () => { /* The sign stays. */ });
    // Not every browser has the idle callback.
    const idle = "requestIdleCallback" in window ? window.requestIdleCallback(draw, { timeout: 1000 }) : null;
    const timer = idle === null ? setTimeout(draw, 0) : undefined;
    return () => { wanted = false; clearTimeout(timer); if (idle !== null) window.cancelIdleCallback(idle); };
  }, [plan]);
  return address ? <Box component="img" src={address} alt="" draggable={false} data-picture={plan.planHash}
    sx={{ width: 1, height: 1, display: "block", "@keyframes labviz-picture": { from: { opacity: 0 } }, animation: "labviz-picture 180ms ease", ...still }} /> : <Sign type={type} />;
}

/** What the data lack for a type, in words. */
export function useLackText() {
  const t = useTranslations("chartTypes");
  const role = useTranslations("chartSettings.role");
  const zh = useLocale().startsWith("zh");
  const refusalText = useRefusalText();
  return (lack: Lack, place: DataPlace) => {
    if ("refusal" in lack) return refusalText(lack.refusal);
    if ("table" in lack) return t(`needsTable.${lack.table}`);
    // What a table holds is a matter of its type; pairs are named only in files.
    if (place === "table") return t(lack.roles.includes("x") ? "needsTable.xy" : lack.roles.includes("factorB") ? "needsTable.grouped" : "needsTable.pairs");
    return t("needsRoles", { roles: lack.roles.map((name) => role(name)).join(zh ? "、" : ", ") });
  };
}

/**
 * The types of chart, drawn small from the user's own table. The arrow keys go from one to the
 * next; Enter or a click takes one.
 */
export function ChartTypeStrip({ types, chosen, place = "table", ready = true, pairable = false, disabled = false, onPoint = ignore, onInside = ignore, onTake = ignore }: StripProps) {
  const t = useTranslations("chartTypes");
  const zh = useLocale().startsWith("zh");
  const say = useLackText();
  const strip = useRef<HTMLDivElement>(null);
  /** Where the pointer went down. A key and a screen reader click without one. */
  const press = useRef<{ x: number; y: number }>(undefined);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  /** Where the pointer was last, and the type that slid under it while it rested: that one is not pointed at. */
  const rest = useRef<{ x: number; y: number }>(undefined);
  const slid = useRef<ChartTypeKey>(undefined);
  const [stop, setStop] = useState<ChartTypeKey | null>(null);
  /** The type whose lack is told. */
  const [told, setTold] = useState<ChartTypeKey | null>(null);
  useEffect(() => () => clearTimeout(timer.current), []);
  // One chosen elsewhere, as by undo, or put in another place when the table is read, is brought into view, without moving the page.
  const order = types.map(({ key }) => key).join();
  useEffect(() => {
    const list = strip.current, tile = list?.querySelector<HTMLElement>("[aria-pressed=true]");
    if (!list || !tile) return;
    const left = tile.offsetLeft;
    if (left < list.scrollLeft || left + tile.offsetWidth > list.scrollLeft + list.clientWidth) list.scrollLeft = left - 8;
  }, [chosen, ready, order]);

  const point = (key: ChartTypeKey | null, after = 0) => {
    clearTimeout(timer.current);
    if (after) timer.current = setTimeout(() => onPoint(key), after); else onPoint(key);
  };
  function over(event: PointerEvent, key: ChartTypeKey, entered: boolean) {
    if (event.pointerType === "touch" || (!entered && slid.current !== key)) return;
    const moved = rest.current?.x !== event.clientX || rest.current.y !== event.clientY;
    slid.current = moved ? undefined : key;
    if (moved) { onInside(true); point(key, POINT_MS); }
  }
  function move(event: KeyboardEvent<HTMLDivElement>) {
    const tiles = Array.from(strip.current!.querySelectorAll<HTMLElement>("button"));
    const at = tiles.indexOf(document.activeElement as HTMLElement);
    const to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: tiles.length - 1 }[event.key];
    if (to === undefined || at < 0) return;
    event.preventDefault();
    tiles[Math.min(tiles.length - 1, Math.max(0, to))]!.focus();
  }
  const reached = stop ?? chosen;
  return <Box ref={strip} role="group" aria-label={t("label")} data-testid="chart-types" onKeyDown={move}
    onPointerMove={(event) => { rest.current = { x: event.clientX, y: event.clientY }; }}
    onPointerLeave={() => { point(null); onInside(false); }}
    onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) { point(null); onInside(false); setStop(null); } }}
    sx={{ position: "relative", display: "flex", gap: 1, minWidth: 0, minHeight: HEIGHT + 42, overflowX: "auto", overscrollBehaviorX: "contain", scrollbarWidth: "thin", mx: -0.5, px: 0.5, pt: 0.5, pb: 0.5 }}>
    {ready && types.map(({ key, lacks, plan, current = true }) => {
      const pressed = key === chosen;
      // One that needs other data cannot be taken. The columns of files can still be named, and values changed, after a type was taken.
      const pairs = pairable && key === pairedKind;
      const closed = disabled || (!pairs && !pressed && (isOwnChart(key) || (!!lacks && ("table" in lacks || ("roles" in lacks && place !== "files")))));
      // A finger has no way to point: its tap on a closed one says why. The tooltip's own touch timer ends with a quick tap.
      return <Tooltip key={key} describeChild title={pairs ? t("pairRows") : lacks ? say(lacks, place) : ""} leaveTouchDelay={4000}
        open={told === key} onOpen={() => setTold(key)} onClose={() => setTold((old) => old === key ? null : old)}>
        <ButtonBase disableRipple aria-pressed={pressed} aria-disabled={closed || undefined} tabIndex={key === reached ? 0 : -1} data-type={key} data-fits={!lacks} data-current={current}
          // A press is on this type also when the strip moves under it, as with a figure that needs more room.
          onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); press.current = { x: event.clientX, y: event.clientY }; }}
          onClick={({ detail, clientX, clientY }) => {
            const from = detail ? press.current : undefined;
            press.current = undefined;
            // One that slides off before it is let go is taken back.
            if (from && Math.max(Math.abs(clientX - from.x), Math.abs(clientY - from.y)) > SLIP) return;
            if (closed) setTold(key); else onTake(key);
          }}
          onPointerEnter={(event) => over(event, key, true)} onPointerMove={(event) => over(event, key, false)}
          onFocus={(event) => { setStop(key); if (event.target.matches(":focus-visible")) { onInside(true); point(key); } }}
          sx={{ flex: "none", width: WIDTH, flexDirection: "column", justifyContent: "flex-start", gap: 0.5, borderRadius: 1, cursor: closed ? "default" : "pointer",
            // A press is on the button: one on a sign that its picture replaces meanwhile would be no click.
            "& > *": { pointerEvents: "none" },
            "& > span:first-of-type": { transition: moves, ...still }, "&:hover > span:first-of-type": closed ? {} : { transform: "translateY(-2px)" }, "&.Mui-focusVisible": focusRing }}>
          <Box component="span" sx={{ display: "block", width: 1, height: HEIGHT, overflow: "hidden", borderRadius: 1, border: 1, borderStyle: lacks ? "dashed" : "solid", borderColor: "divider",
            bgcolor: plan ? "white" : "background.paper", ...(pressed && { outline: "2px solid", outlineColor: "primary.main", outlineOffset: "1px" }) }}>
            <Box component="span" sx={{ display: "block", width: 1, height: 1, opacity: lacks ? 0.4 : current ? 1 : 0.5, transition: "opacity 180ms ease", transitionDelay: current ? "0ms" : "600ms", ...still }}>
              {plan ? <Picture plan={plan} type={key} /> : <Sign type={key} />}</Box>
          </Box>
          <Typography component="span" noWrap sx={{ width: 1, textAlign: "center", fontSize: "0.75rem", lineHeight: 1.5, fontWeight: pressed ? 600 : 400, color: pressed ? "text.primary" : "text.secondary" }}>
            {isOwnChart(key) ? t(`tables.${key}`) : layers[key].short[zh ? "zh" : "en"]}</Typography>
        </ButtonBase>
      </Tooltip>;
    })}
  </Box>;
}

/** The strip beside the chart of a counts or survival table, which is of one type. */
export function TableChartTypes({ table }: { table: TableType }) {
  return isOwnChart(table) ? <ChartTypeStrip types={chartTypes({ table })} chosen={table} /> : null;
}

/** A type as it would be taken, over the figure, which keeps its size and its state below. One that says more in words reaches over the line below. */
export function ChartTypePreview({ of }: { of: { kind: LayerKind; plan: RenderPlan } | null }) {
  const zh = useLocale().startsWith("zh");
  // The last one, while it goes.
  const [last, setLast] = useState(of);
  if (of && of !== last && (of.plan !== last?.plan || of.kind !== last.kind)) setLast(of);
  const drawn = of ?? last;
  return <Fade in={of !== null} timeout={{ enter: 140, exit: 120 }} unmountOnExit>
    <Box inert data-testid="chart-type-preview" sx={{ position: "absolute", top: -1, left: -1, right: -1, minHeight: "calc(100% + 2px)", zIndex: 2, p: "inherit", border: 1, borderColor: "divider", borderRadius: "inherit", bgcolor: "background.paper" }}>
      {drawn && <RenderPlanChart label={layers[drawn.kind].short[zh ? "zh" : "en"]} plan={drawn.plan} selected={none} onSelect={ignore} showParameterTables={false} />}
    </Box>
  </Fade>;
}
