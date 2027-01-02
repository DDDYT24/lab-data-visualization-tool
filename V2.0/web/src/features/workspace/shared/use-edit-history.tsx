"use client";

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { Box, Button, IconButton, Stack, Typography } from "@mui/material";
import RedoRoundedIcon from "@mui/icons-material/RedoRounded";
import UndoRoundedIcon from "@mui/icons-material/UndoRounded";
import { useTranslations } from "next-intl";

import { edit, emptyStack, pushEdit, takeEdit, type EditLabel, type EditStack } from "@/domain/edit-history";

const isTextEntry = (element: EventTarget | null) => element instanceof HTMLElement && (element.isContentEditable
  || element instanceof HTMLTextAreaElement
  || (element instanceof HTMLInputElement && !["checkbox", "radio", "button", "range", "file", "color"].includes(element.type)));
const isColour = (element: EventTarget | null): element is HTMLInputElement => element instanceof HTMLInputElement && element.type === "color";
/** Fields that keep the browser's own undo while they are edited; a pick leaves a combobox with nothing typed to undo. */
const undoesItself = (element: EventTarget | null) => isTextEntry(element)
  && !(element instanceof HTMLInputElement && element.role === "combobox" && !element.value);

/**
 * The undo stack of one editing surface (a figure draft, or a table with the settings of its chart).
 * `diff` gives what leads from one state to another, or null when they are the same; `apply`
 * follows it. Ctrl+Z and Ctrl+Y act on the surface that has the focus, or on the active one
 * when nothing has it. `reaches` leaves out the steps that cannot be taken from what is shown.
 * `interrupt` stops an edit that is still on its way, and says whether there was one: undo takes
 * back that one.
 */
export function useEditHistory<T, P>({ value, restore, diff, apply, active, reaches = () => true, interrupt = () => false }: {
  value: T; restore: (next: T) => void; active: boolean;
  diff: (from: T, to: T) => P | null; apply: (from: T, patch: P) => T;
  reaches?: (patch: P) => boolean;
  interrupt?: () => boolean;
}) {
  const [stack, setStack] = useState<EditStack<P>>(emptyStack);
  const [restarted, setRestarted] = useState(false);
  const typed = useRef<Element | null>(null);
  const reached = (from: "undo" | "redo") => { const last = stack[from].at(-1); return last && reaches(last.patch) ? last : undefined; };

  /** Record an edit that leads to `next`; the caller applies it. `picked`: not typed, though a field has the focus. */
  function record(next: T, label: EditLabel, picked = false) {
    const patch = diff(next, value);
    if (patch === null) return;
    setRestarted(false);
    const field = document.activeElement;
    const focused = !picked && (isTextEntry(field) || isColour(field)) ? field : null;
    const last = stack.undo.at(-1)?.label;
    // Text typed into one field without leaving it is one step, and so are the colours a pointer passes in one picker.
    const continues = focused !== null && typed.current === focused && last?.key === label.key && last.on === label.on;
    typed.current = focused;
    setStack(continues ? { undo: stack.undo, redo: [] } : pushEdit(stack, edit(label, patch)));
  }
  function step(from: "undo" | "redo") {
    if (interrupt() && from === "undo") return;
    const last = reached(from);
    if (!last) return;
    const next = apply(value, last.patch), back = diff(next, value);
    typed.current = null;
    setStack(takeEdit(stack, from, back === null ? null : edit(last.label, back)));
    restore(next);
  }
  function onKeyDown(event: KeyboardEvent | ReactKeyboardEvent) {
    if (!active || event.altKey || !(event.ctrlKey || event.metaKey) || undoesItself(event.target)) return;
    const key = event.key.toLowerCase();
    const from = key === "z" ? (event.shiftKey ? "redo" : "undo") : key === "y" && !event.shiftKey ? "redo" : null;
    if (!from) return;
    event.preventDefault();
    step(from);
  }
  const latest = useRef(onKeyDown);
  useEffect(() => { latest.current = onKeyDown; });
  useEffect(() => {
    // A button that is disabled by its own click leaves the focus on the page.
    const listen = (event: KeyboardEvent) => { if (event.target === document.body) latest.current(event); };
    const leave = () => { typed.current = null; };
    // The browser's `change` of a colour comes when its picker is closed; the field keeps the focus.
    const picked = (event: Event) => { if (isColour(event.target)) leave(); };
    document.addEventListener("keydown", listen);
    document.addEventListener("focusout", leave);
    document.addEventListener("change", picked);
    return () => {
      document.removeEventListener("keydown", listen);
      document.removeEventListener("focusout", leave);
      document.removeEventListener("change", picked);
    };
  }, []);
  return {
    stack, restarted, record, onKeyDown, can: { undo: !!reached("undo"), redo: !!reached("redo") },
    undo: () => step("undo"), redo: () => step("redo"), load: setStack,
    /** Forget the edits, which belong to data that are no longer the current ones. */
    restart(tell: boolean) {
      setRestarted(tell && stack.undo.length + stack.redo.length > 0);
      setStack(emptyStack());
    },
  };
}

export type EditHistory = Pick<ReturnType<typeof useEditHistory>, "stack" | "can" | "restarted" | "undo" | "redo" | "onKeyDown">;

/** Undo and redo, each naming the step it takes; `compact` ones in their tooltip. */
export function EditHistoryButtons({ history, disabled, compact = false }: { history: EditHistory; disabled: boolean; compact?: boolean }) {
  const t = useTranslations("editHistory");
  const name = (direction: "undo" | "redo") => {
    const label = history.can[direction] ? history.stack[direction].at(-1)!.label : undefined;
    return label ? t(`${direction}Step`, { step: t(`step.${label.key}` as "undo", { on: label.on ?? "" }) }) : t(direction);
  };
  // Pressed, a button names the next step at once; its tip would read as the step just taken.
  const [pressed, setPressed] = useState(false);
  const press = (direction: "undo" | "redo") => ({ title: pressed ? undefined : name(direction), disabled: disabled || !history.can[direction],
    onClick: () => { setPressed(true); history[direction](); } });
  // One line each however long the names are: what lies below must not move with each step.
  const icons = { undo: <UndoRoundedIcon />, redo: <RedoRoundedIcon /> };
  const button = (direction: "undo" | "redo") => compact ? <IconButton {...press(direction)} aria-label={name(direction)}>{icons[direction]}</IconButton>
    : <Button startIcon={icons[direction]} {...press(direction)} sx={{ minWidth: 0, maxWidth: "100%" }}>
    <Box component="span" sx={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{name(direction)}</Box>
  </Button>;
  return <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1, alignItems: "center", minWidth: 0 }}>
    <Stack direction={{ xs: compact ? "row" : "column", sm: "row" }} useFlexGap sx={{ gap: { xs: 0, sm: 1 }, minWidth: 0, alignItems: "flex-start" }}
      onMouseLeave={() => setPressed(false)} onBlur={() => setPressed(false)}>{button("undo")}{button("redo")}</Stack>
    {history.restarted && <Typography variant="caption" role="status">{t("restarted")}</Typography>}
  </Stack>;
}
