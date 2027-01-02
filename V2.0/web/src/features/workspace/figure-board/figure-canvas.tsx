"use client";

import { useEffect, useId, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from "react";
import { Alert, Box, Button, ButtonBase, LinearProgress } from "@mui/material";
import { useTranslations } from "next-intl";

import { onScreen } from "@/domain/render-plan";
import type { Distance, DrawnFigure, FigurePart } from "@/domain/research-figure-board";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { useRefusalText } from "@/lib/use-refusal-text";
import { paperAccent } from "@/theme/theme";

/** A part thinner than this on the screen is still easy to point at. */
const MIN_TARGET = 24;
/** Pixels the pointer travels before a press is a drag. */
const DRAG_START = 4;
/** Pixels an arrow key moves a part, and with Shift; the part is dropped once the keys rest. */
const NUDGE = 1, LONG_NUDGE = 10, NUDGE_REST = 450;
const ARROWS: Record<string, Distance> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const percent = (share: number) => `${share * 100}%`;
const keyOf = (part: FigurePart) => `${part.kind}:${part.panel}:${part.index}`;
export const samePart = (a: FigurePart | null, b: FigurePart) => !!a && keyOf(a) === keyOf(b);
const isEdge = (part: FigurePart) => part.kind === "columnEdge" || part.kind === "rowEdge";
const within = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** A part away from where it is drawn: following the hand, waiting for its image, or going back. */
type Held = { part: FigurePart; by: Distance; state: "held" | "dropped" | "back" };

/**
 * The draft as it will be saved. Its parts are buttons that open the field which sets them, and
 * those with a `reach` can be dragged or moved by arrow keys. `onMove` ends once the new image is
 * shown, or with false when the part stays where it was; it is absent while the image is not the
 * draft.
 */
export function FigureCanvas({ drawn, drawing, error, lying = [], selected, onSelect, onMove, onRetry, onUndo }: {
  drawn: DrawnFigure | null; drawing: boolean; error: unknown;
  /** The labels of the panels whose groups stand at the side: their axes are named as they are seen. */
  lying?: readonly string[];
  selected: FigurePart | null; onSelect: (part: FigurePart) => void; onMove?: (part: FigurePart, by: Distance) => Promise<boolean>;
  onRetry: () => void; onUndo?: () => void;
}) {
  const t = useTranslations("figureCanvas");
  const refusalText = useRefusalText();
  const hint = useId();
  const figure = useRef<HTMLDivElement>(null);
  const press = useRef<{ part: FigurePart; pointer: number; x: number; y: number } | null>(null);
  const rest = useRef<ReturnType<typeof setTimeout>>(undefined);
  const dragged = useRef(false);
  const [held, setHeld] = useState<Held | null>(null);
  // Several events may come before the next render, and the timer comes long after its own.
  const now = useRef({ held, onMove });
  useEffect(() => { now.current.onMove = onMove; });
  const hold = (next: Held | null) => { now.current.held = next; setHeld(next); };
  const [moveError, setMoveError] = useState<unknown>(null);
  // The service refuses a draft it cannot draw; anything else may work the next time.
  const refused = error instanceof LabVizApiError && error.status === 422;
  // A part that lies on a larger one takes the pointer. An edge lies on the panels and under the
  // titles and axes in the same gap, which are hard to point at anywhere else.
  const parts = useMemo(() => {
    const layer = (part: FigurePart) => part.kind === "panel" ? 0 : isEdge(part) ? 1 : 2;
    const area = (part: FigurePart) => part.box[2] * part.box[3];
    const below = (other: FigurePart, part: FigurePart) => layer(other) < layer(part) || (layer(other) === layer(part) && area(other) > area(part));
    const elements = drawn?.elements ?? [];
    return elements.map((part) => ({ part, level: elements.filter((other) => below(other, part)).length + 1 }));
  }, [drawn]);
  const nameOf = ({ kind, panel }: FigurePart) => {
    const [across, up] = onScreen({ orientation: lying.includes(panel ?? "") ? "horizontal" : null }, "xAxis", "yAxis");
    return kind === across ? "xAxis" : kind === up ? "yAxis" : kind;
  };
  const busy = held?.state === "dropped";
  const movable = (part: FigurePart) => !!onMove && !busy && part.reach !== null;

  useEffect(() => () => clearTimeout(rest.current), []);

  function offset(part: FigurePart, x: number, y: number, from: Distance = [0, 0]): Distance {
    const { width, height } = figure.current!.getBoundingClientRect();
    const [left, right, top, bottom] = part.reach!;
    return [within(from[0] + x / width, left, right), within(from[1] + y / height, top, bottom)];
  }
  function cancel() {
    press.current = null; clearTimeout(rest.current);
    const own = now.current.held;
    if (own?.state === "held") hold({ part: own.part, by: [0, 0], state: "back" });
  }
  async function drop() {
    press.current = null; clearTimeout(rest.current);
    const { held: own, onMove: move } = now.current;
    if (own?.state !== "held") return;
    const { part, by } = own;
    if (!by[0] && !by[1]) { hold(null); return; }
    // The figure was changed since: it is being drawn again.
    if (!move) { cancel(); return; }
    hold({ part, by, state: "dropped" });
    setMoveError(null);
    const back: Held = { part, by: [0, 0], state: "back" };
    try { hold(await move(part, by) ? null : back); }
    catch (cause) { setMoveError(cause); hold(back); }
  }

  function pointerDown(event: PointerEvent<HTMLElement>, part: FigurePart) {
    if (press.current) return;
    dragged.current = false;
    // What the arrow keys moved is dropped first.
    if (now.current.held?.state === "held") { void drop(); return; }
    if (event.button !== 0 || !movable(part)) return;
    press.current = { part, pointer: event.pointerId, x: event.clientX, y: event.clientY };
    // From the start, so that the release is seen wherever it happens.
    event.currentTarget.setPointerCapture?.(event.pointerId);
  }
  function pointerMove(event: PointerEvent) {
    const from = press.current;
    if (from?.pointer !== event.pointerId) return;
    const x = event.clientX - from.x, y = event.clientY - from.y;
    if (!dragged.current && Math.max(Math.abs(x), Math.abs(y)) < DRAG_START) return;
    dragged.current = true;
    hold({ part: from.part, by: offset(from.part, x, y), state: "held" });
  }
  function keyDown(event: KeyboardEvent, part: FigurePart) {
    const current = now.current.held;
    const own = current?.state === "held" && samePart(current.part, part) ? current : null;
    const undoes = (event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === "z";
    if (own && (event.key === "Escape" || undoes)) { event.preventDefault(); event.stopPropagation(); cancel(); return; }
    const direction = ARROWS[event.key];
    if (!direction || !part.reach || event.altKey || event.ctrlKey || event.metaKey) return;
    // Also while the part waits for its image: the page must not scroll away under the keys.
    event.preventDefault();
    if (!movable(part) || press.current) return;
    const pixels = event.shiftKey ? LONG_NUDGE : NUDGE;
    hold({ part, by: offset(part, direction[0] * pixels, direction[1] * pixels, own?.by), state: "held" });
    clearTimeout(rest.current);
    rest.current = setTimeout(() => void drop(), NUDGE_REST);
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
      aspectRatio: drawn ? `${drawn.width} / ${drawn.height}` : undefined, minHeight: drawn ? undefined : 160,
      maxWidth: drawn ? `calc(max(300px, 100dvh - 200px) * ${drawn.width / drawn.height})` : undefined, mx: "auto" }}>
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
            aria-label={t(nameOf(part), { panel: part.panel ?? "", number: (part.index ?? 0) + 1, next: (part.index ?? 0) + 2 })}
            aria-describedby={part.reach ? hint : undefined} style={at(part, own?.by)}
            onPointerDown={(event) => pointerDown(event, part)}
            onPointerMove={pointerMove}
            onPointerUp={(event) => {
              if (press.current?.pointer !== event.pointerId) return;
              pointerMove(event);
              void drop();
            }}
            // Taken away, as by a scroll; after a release there is nothing left to cancel.
            onLostPointerCapture={(event) => { if (press.current?.pointer === event.pointerId) cancel(); }}
            onKeyDown={(event) => keyDown(event, part)}
            onBlur={() => { if (!press.current) void drop(); }}
            // The click that ends a drag selects nothing.
            onClick={() => { if (!dragged.current && !edge) onSelect(part); dragged.current = false; }}
            sx={{ position: "absolute", transform: "translate(-50%, -50%)", minWidth: MIN_TARGET, minHeight: MIN_TARGET, borderRadius: 0.5, zIndex: own && own.state !== "back" ? 99 : level,
              outline: "2px solid transparent", outlineOffset: -1,
              transition: `outline-color 120ms, background-color 120ms${own?.state === "back" ? ", left 160ms ease-out, top 160ms ease-out" : ""}`,
              ...(part.reach && { touchAction: sideways && upright ? "none" : sideways ? "pan-y" : "pan-x" }),
              ...(movable(part) && { cursor: own?.state === "held" ? "grabbing" : edge ? (across ? "col-resize" : "row-resize") : "grab" }),
              "@media (prefers-reduced-motion: reduce)": { transition: "none" },
              // The image is white in both themes.
              ...(edge ? {
                "&::after": { content: '""', position: "absolute", borderRadius: 1, bgcolor: own ? paperAccent : "transparent", transition: "background-color 120ms",
                  ...(across ? { width: 2, top: 0, bottom: 0 } : { height: 2, left: 0, right: 0 }) },
                "&:hover::after, &.Mui-focusVisible::after": { bgcolor: paperAccent },
              } : {
                "&:hover": { outlineColor: "rgba(21, 101, 192, 0.45)", bgcolor: "rgba(21, 101, 192, 0.05)" },
                "&.Mui-focusVisible, &[aria-pressed=true]": { outlineColor: paperAccent },
                ...(own && own.state !== "back" && { outlineColor: paperAccent }),
              }) }} />;
        })}
      </Box>}
    </Box>
  </Box>;
}
