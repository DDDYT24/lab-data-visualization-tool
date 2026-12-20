"use client";

import { useEffect, useId, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from "react";
import { Alert, Box, Button, ButtonBase, LinearProgress } from "@mui/material";
import { useTranslations } from "next-intl";

import type { Distance, DrawnFigure, FigurePart } from "@/domain/research-figure-board";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { useRefusalText } from "./use-refusal-text";

/** A part thinner than this on the screen is still easy to point at. */
const MIN_TARGET = 24;
/** Pixels the pointer travels before a press is a drag. */
const DRAG_START = 4;
/** Pixels an arrow key moves a part, and with Shift; the part is dropped once the keys rest. */
const NUDGE = 1, LONG_NUDGE = 10, NUDGE_REST = 450;
const ARROWS: Record<string, Distance> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const ACCENT = "#1565c0";
const percent = (share: number) => `${share * 100}%`;
const keyOf = (part: FigurePart) => `${part.kind}:${part.panel}:${part.index}`;
export const samePart = (a: FigurePart | null, b: FigurePart) => !!a && keyOf(a) === keyOf(b);
const isEdge = (part: FigurePart) => part.kind === "columnEdge" || part.kind === "rowEdge";
const within = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** A part away from where it is drawn: following the hand, waiting for its image, or going back. */
type Held = { part: FigurePart; by: Distance; state: "held" | "dropped" | "back" };

/**
 * The draft as it will be saved. Its parts are buttons that open the field which sets them, and
 * those with a `reach` can be dragged or moved by arrow keys. `onMove` ends with the new image,
 * or without one when the part stays where it was; it is absent while the image is not the draft.
 */
export function FigureCanvas({ drawn, drawing, error, selected, onSelect, onMove, onRetry, onUndo }: {
  drawn: DrawnFigure | null; drawing: boolean; error: unknown;
  selected: FigurePart | null; onSelect: (part: FigurePart) => void; onMove?: (part: FigurePart, by: Distance) => Promise<void>;
  onRetry: () => void; onUndo?: () => void;
}) {
  const t = useTranslations("figureCanvas");
  const refusalText = useRefusalText();
  const hint = useId();
  const figure = useRef<HTMLDivElement>(null);
  const press = useRef<{ part: FigurePart; x: number; y: number } | null>(null);
  const rest = useRef<ReturnType<typeof setTimeout>>(undefined);
  const dragged = useRef(false);
  const [held, setHeld] = useState<Held | null>(null);
  const [moveError, setMoveError] = useState<unknown>(null);
  // The service refuses a draft it cannot draw; anything else may work the next time.
  const refused = error instanceof LabVizApiError && error.status === 422;
  // A part that lies on a larger one takes the pointer.
  const parts = useMemo(() => {
    const area = (part: FigurePart) => part.box[2] * part.box[3];
    const elements = drawn?.elements ?? [];
    return elements.map((part) => ({ part, level: elements.filter((other) => area(other) > area(part)).length + 1 }));
  }, [drawn]);
  const busy = held?.state === "dropped";
  const movable = (part: FigurePart) => !!onMove && !busy && part.reach !== null;

  useEffect(() => () => clearTimeout(rest.current), []);

  function offset(part: FigurePart, x: number, y: number, from: Distance = [0, 0]): Distance {
    const { width, height } = figure.current!.getBoundingClientRect();
    const [left, right, top, bottom] = part.reach!;
    return [within(from[0] + x / width, left, right), within(from[1] + y / height, top, bottom)];
  }
  function release() { press.current = null; clearTimeout(rest.current); }
  function cancel(part: FigurePart) { release(); setHeld({ part, by: [0, 0], state: "back" }); }
  async function drop(part: FigurePart, by: Distance) {
    release();
    if (!onMove || (!by[0] && !by[1])) { setHeld(null); return; }
    setHeld({ part, by, state: "dropped" });
    setMoveError(null);
    try { await onMove(part, by); setHeld(null); }
    catch (cause) { setMoveError(cause); setHeld({ part, by: [0, 0], state: "back" }); }
  }

  function pointerMove(event: PointerEvent<HTMLElement>) {
    const from = press.current;
    if (!from || busy) return;
    const x = event.clientX - from.x, y = event.clientY - from.y;
    if (!dragged.current && Math.hypot(x, y) < DRAG_START) return;
    if (!dragged.current) { dragged.current = true; event.currentTarget.setPointerCapture?.(event.pointerId); }
    setHeld({ part: from.part, by: offset(from.part, x, y), state: "held" });
  }
  function keyDown(event: KeyboardEvent, part: FigurePart) {
    const own = held?.state === "held" && samePart(held.part, part) ? held : null;
    if (event.key === "Escape" && own) { event.preventDefault(); event.stopPropagation(); cancel(part); return; }
    const direction = ARROWS[event.key];
    if (!direction || !part.reach || event.altKey || event.ctrlKey || event.metaKey) return;
    // Also while the part waits for its image: the page must not scroll away under the keys.
    event.preventDefault();
    if (!movable(part) || press.current) return;
    const pixels = event.shiftKey ? LONG_NUDGE : NUDGE;
    const by = offset(part, direction[0] * pixels, direction[1] * pixels, own?.by);
    setHeld({ part, by, state: "held" });
    clearTimeout(rest.current);
    rest.current = setTimeout(() => void drop(part, by), NUDGE_REST);
  }

  const at = ({ box: [left, top, width, height] }: FigurePart, by: Distance = [0, 0]): CSSProperties => ({
    left: percent(left + width / 2 + by[0]), top: percent(top + height / 2 + by[1]), width: percent(width), height: percent(height),
  });
  /** The part's own picture, taken out of the figure's image. */
  const picture = ({ box: [left, top, width, height] }: FigurePart): CSSProperties => ({
    backgroundImage: `url(data:image/png;base64,${drawn!.image})`, backgroundSize: `${100 / width}% ${100 / height}%`,
    backgroundPosition: `${width < 1 ? left / (1 - width) * 100 : 0}% ${height < 1 ? top / (1 - height) * 100 : 0}%`,
  });
  const shown = held && held.state !== "back" && !isEdge(held.part) && held.part.box[2] > 0 && held.part.box[3] > 0 ? held : null;

  return <Box data-testid="figure-canvas">
    {error !== null && <Alert severity="error" sx={{ mb: 1 }} action={refused ? onUndo && <Button color="inherit" onClick={onUndo}>{t("undo")}</Button>
      : <Button color="inherit" onClick={onRetry}>{t("retry")}</Button>}>
      {refused ? `${t(drawn ? "failedKept" : "failed")} ` : ""}{refusalText(error)}
    </Alert>}
    {moveError !== null && <Alert severity="error" sx={{ mb: 1 }} onClose={() => setMoveError(null)}>{refusalText(moveError)}</Alert>}
    <Box ref={figure} data-hold-place aria-busy={drawing || busy} sx={{ position: "relative", bgcolor: "white", border: "1px solid", borderColor: "divider", overflow: "hidden",
      aspectRatio: drawn ? `${drawn.width} / ${drawn.height}` : undefined, minHeight: drawn ? undefined : 160 }}>
      {(drawing || busy) && <LinearProgress aria-label={t("drawing")} sx={{ position: "absolute", top: 0, left: 0, right: 0, height: 2, zIndex: 100 }} />}
      {drawn && <Box component="img" src={`data:image/png;base64,${drawn.image}`} alt={t("image")} draggable={false}
        sx={{ display: "block", width: "100%", height: "100%" }} />}
      {shown && <Box aria-hidden sx={{ "& > *": { position: "absolute", transform: "translate(-50%, -50%)", pointerEvents: "none" } }}>
        <Box style={at(shown.part)} sx={{ bgcolor: "white", opacity: 0.65 }} />
        <Box data-testid="moved-part" style={{ ...at(shown.part, shown.by), ...picture(shown.part) }} sx={{ zIndex: 98, mixBlendMode: "multiply" }} />
      </Box>}
      {drawn && <Box role="group" aria-label={t("parts")}>
        <span id={hint} hidden>{t("move")}</span>
        {parts.map(({ part, level }) => {
          const own = held && samePart(held.part, part) ? held : null;
          const edge = isEdge(part), across = part.kind === "columnEdge";
          const [left, right, top, bottom] = part.reach ?? [0, 0, 0, 0];
          const sideways = left !== right, upright = top !== bottom;
          return <ButtonBase key={keyOf(part)} disableRipple {...(!edge && { "aria-pressed": samePart(selected, part) })}
            aria-label={t(part.kind, { panel: part.panel ?? "", number: (part.index ?? 0) + 1, next: (part.index ?? 0) + 2 })}
            aria-describedby={part.reach ? hint : undefined} style={at(part, own?.by)}
            onPointerDown={(event) => {
              dragged.current = false;
              if (event.button === 0 && movable(part)) { release(); press.current = { part, x: event.clientX, y: event.clientY }; }
            }}
            onPointerMove={pointerMove}
            onPointerUp={() => { if (press.current && dragged.current && own) void drop(part, own.by); else press.current = null; }}
            onPointerCancel={() => { if (press.current) cancel(part); }}
            onKeyDown={(event) => keyDown(event, part)}
            onBlur={() => { if (own?.state === "held" && !press.current) void drop(part, own.by); }}
            // The click that ends a drag selects nothing.
            onClick={() => { if (!dragged.current && !edge) onSelect(part); dragged.current = false; }}
            sx={{ position: "absolute", transform: "translate(-50%, -50%)", minWidth: MIN_TARGET, minHeight: MIN_TARGET, borderRadius: 0.5, zIndex: own ? 99 : level,
              outline: "2px solid transparent", outlineOffset: -1,
              transition: `outline-color 120ms, background-color 120ms${own?.state === "back" ? ", left 160ms ease-out, top 160ms ease-out" : ""}`,
              ...(part.reach && { touchAction: sideways && upright ? "none" : sideways ? "pan-y" : "pan-x" }),
              ...(movable(part) && { cursor: own?.state === "held" ? "grabbing" : edge ? (across ? "col-resize" : "row-resize") : "grab" }),
              "@media (prefers-reduced-motion: reduce)": { transition: "none" },
              // The image is white in both themes.
              ...(edge ? {
                "&::after": { content: '""', position: "absolute", borderRadius: 1, bgcolor: own ? ACCENT : "transparent", transition: "background-color 120ms",
                  ...(across ? { width: 2, top: 0, bottom: 0 } : { height: 2, left: 0, right: 0 }) },
                "&:hover::after, &.Mui-focusVisible::after": { bgcolor: ACCENT },
              } : {
                "&:hover": { outlineColor: "rgba(21, 101, 192, 0.45)", bgcolor: "rgba(21, 101, 192, 0.05)" },
                "&.Mui-focusVisible, &[aria-pressed=true]": { outlineColor: ACCENT },
                ...(own && own.state !== "back" && { outlineColor: ACCENT }),
              }) }} />;
        })}
      </Box>}
    </Box>
  </Box>;
}
