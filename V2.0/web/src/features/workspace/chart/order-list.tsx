"use client";

import { useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { Box, ButtonBase, IconButton, Typography } from "@mui/material";
import DragIndicatorRoundedIcon from "@mui/icons-material/DragIndicatorRounded";
import { useTranslations } from "next-intl";

import { LabelMarkup, labelText } from "@/components/common/label-markup";
import { focusRing, moves, spring, still, unseen } from "@/components/common/styles";

const ROW = 40;
/** Pixels the pointer travels before a press is a drag. */
const DRAG_START = 4;
const SETTLE = 240;

type Item = { name: string; color?: string; note?: ReactNode };
type Drag = { name: string; from: number; to: number; by: number };

const moved = <T,>(list: T[], from: number, to: number) => {
  const next = [...list];
  next.splice(to, 0, ...next.splice(from, 1));
  return next;
};

/**
 * Names in the order they are drawn in: a row is dragged to its place, or moved from its handle by
 * the arrow keys, and slides there. A click opens what belongs to the name.
 */
export function OrderList({ label, items, selected, onOrder, onOpen, onHover }: {
  label: string; items: Item[]; selected?: string;
  onOrder: (names: string[]) => void; onOpen: (name: string) => void; onHover: (name: string | null) => void;
}) {
  const t = useTranslations("chartSettings");
  const [drag, setDrag] = useState<Drag | null>(null);
  const [said, setSaid] = useState("");
  const press = useRef<{ name: string; index: number; y: number; pointer: number } | null>(null);
  const dragged = useRef(false);
  const rows = useRef(new Map<string, HTMLElement>());
  /** Where each row was last seen, to slide from. */
  const tops = useRef(new Map<string, number>());
  const names = items.map(({ name }) => name);
  const order = names.join("\n");
  const shift = (index: number) => {
    if (!drag) return 0;
    if (index === drag.from) return drag.by;
    if (index > drag.from && index <= drag.to) return -ROW;
    return index < drag.from && index >= drag.to ? ROW : 0;
  };

  // The row let go of slides from the hand into its place, and one moved by a key or an undo from its old place.
  useLayoutEffect(() => {
    if (drag) return;
    const calm = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    for (const [name, row] of rows.current) {
      const from = tops.current.get(name), to = row.offsetTop;
      if (from !== undefined && from !== to && !calm) row.animate?.([{ transform: `translateY(${from - to}px)` }, { transform: "none" }], { duration: SETTLE, easing: spring });
      tops.current.set(name, to);
    }
  }, [order, drag]);

  const place = (name: string, from: number, to: number) => {
    if (from === to) return;
    onOrder(moved(names, from, to));
    setSaid(t("placed", { name: labelText(name), place: to + 1, count: names.length }));
  };
  function start(event: PointerEvent<HTMLElement>, name: string, index: number) {
    dragged.current = false;
    // A finger on the row scrolls the column; on the handle it drags.
    const handle = (event.target as Element).closest("[data-handle]");
    if (event.button !== 0 || names.length < 2 || (event.pointerType === "touch" && !handle)) return;
    press.current = { name, index, y: event.clientY, pointer: event.pointerId };
  }
  function move(event: PointerEvent<HTMLElement>) {
    const from = press.current;
    if (from?.pointer !== event.pointerId) return;
    const y = event.clientY - from.y;
    if (!dragged.current) {
      if (Math.abs(y) < DRAG_START) return;
      dragged.current = true;
      event.currentTarget.setPointerCapture?.(event.pointerId);
    }
    const by = Math.min(Math.max(y, -from.index * ROW), (names.length - 1 - from.index) * ROW);
    setDrag({ name: from.name, from: from.index, by, to: from.index + Math.round(by / ROW) });
  }
  function end(event: PointerEvent, drop: boolean) {
    if (press.current?.pointer !== event.pointerId) return;
    press.current = null;
    if (!drag) return;
    items.forEach(({ name }, index) => tops.current.set(name, index * ROW + shift(index)));
    setDrag(null);
    if (drop) place(drag.name, drag.from, drag.to);
  }
  function keyDown(event: KeyboardEvent, name: string, index: number) {
    const to = index + (event.key === "ArrowUp" ? -1 : event.key === "ArrowDown" ? 1 : 0);
    if (to === index || event.altKey || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    if (to >= 0 && to < names.length) place(name, index, to);
  }

  return <Box>
    <Box component="ul" aria-label={label} sx={{ listStyle: "none", m: 0, p: 0, position: "relative" }}>
      {items.map(({ name, color, note }, index) => {
        const held = drag?.name === name;
        return <Box component="li" key={name} ref={(row: HTMLElement | null) => { if (row) rows.current.set(name, row); else { rows.current.delete(name); tops.current.delete(name); } }}
          onPointerDown={(event) => start(event, name, index)} onPointerMove={move}
          onPointerUp={(event) => end(event, true)} onPointerCancel={(event) => end(event, false)}
          onPointerEnter={() => onHover(name)} onPointerLeave={() => onHover(null)}
          style={{ transform: drag ? `translateY(${shift(index)}px)${held ? " scale(1.02)" : ""}` : undefined }}
          sx={{ display: "flex", alignItems: "center", height: ROW, borderRadius: 1, position: "relative", userSelect: "none",
            bgcolor: held ? "background.paper" : selected === name ? "action.selected" : "transparent",
            ...(names.length > 1 && { cursor: held ? "grabbing" : "grab" }),
            ...(held ? { zIndex: 1, boxShadow: 3 } : { "&:hover": { bgcolor: "action.hover" } }),
            transition: drag && !held ? `transform 180ms ease-out, background-color 150ms` : "background-color 150ms", ...(!drag && still) }}>
          {names.length > 1 && <IconButton data-handle size="small" disableRipple aria-label={t("move", { name: labelText(name) })} title={t("moveKeys")}
            onKeyDown={(event) => keyDown(event, name, index)}
            sx={{ color: "text.disabled", cursor: "inherit", touchAction: "none", p: 0.5, "li:hover &, &:focus-visible": { color: "text.secondary" }, "&:focus-visible": focusRing }}>
            <DragIndicatorRoundedIcon fontSize="small" /></IconButton>}
          <ButtonBase disableRipple aria-current={selected === name || undefined} onClick={() => { if (!dragged.current) onOpen(name); dragged.current = false; }}
            sx={{ flex: 1, minWidth: 0, height: 1, gap: 1.25, px: 0.5, justifyContent: "flex-start", textAlign: "left", cursor: "inherit", borderRadius: 1, "&:focus-visible": focusRing }}>
            {color && <Box aria-hidden sx={{ width: 14, height: 14, flex: "none", borderRadius: "4px", bgcolor: color, transition: moves, "li:hover &": { transform: "scale(1.1)" }, ...still }} />}
            <Typography component="span" variant="body2" noWrap title={labelText(name)} sx={{ flex: 1 }}><LabelMarkup label={name} /></Typography>
            {note && <Typography component="span" variant="body2" color="text.secondary" sx={{ pr: 0.5 }}>{note}</Typography>}
          </ButtonBase>
        </Box>;
      })}
    </Box>
    <Box role="status" sx={unseen}>{said}</Box>
  </Box>;
}
