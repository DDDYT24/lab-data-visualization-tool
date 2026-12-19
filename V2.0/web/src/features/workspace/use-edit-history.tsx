"use client";

import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { Button, Stack, Typography } from "@mui/material";
import RedoRoundedIcon from "@mui/icons-material/RedoRounded";
import UndoRoundedIcon from "@mui/icons-material/UndoRounded";
import { useTranslations } from "next-intl";

import { edit, emptyStack, pushEdit, type EditLabel, type EditStack } from "@/domain/edit-history";

/** Fields that keep the browser's own undo while they are edited. */
const isTextEntry = (element: EventTarget | null) => element instanceof HTMLElement && (element.isContentEditable
  || element instanceof HTMLTextAreaElement
  || (element instanceof HTMLInputElement && !["checkbox", "radio", "button", "range", "file"].includes(element.type)));

/**
 * The undo stack of one editing surface (a figure draft, a chart's settings, the table grid).
 * `diff` gives what leads from one state to another, or null when they are the same; `apply`
 * follows it. Ctrl+Z and Ctrl+Y act on the surface that has the focus, or on the active one
 * when nothing has it.
 */
export function useEditHistory<T, P>({ value, restore, diff, apply, active }: {
  value: T; restore: (next: T) => void; active: boolean;
  diff: (from: T, to: T) => P | null; apply: (from: T, patch: P) => T;
}) {
  const [stack, setStack] = useState<EditStack<P>>(emptyStack);
  const [restarted, setRestarted] = useState(false);
  const typed = useRef<Element | null>(null);

  /** Record an edit that leads to `next`; the caller applies it. */
  function record(next: T, label: EditLabel) {
    const patch = diff(next, value);
    if (patch === null) return;
    setRestarted(false);
    const focused = isTextEntry(document.activeElement) ? document.activeElement : null;
    const last = stack.undo.at(-1)?.label;
    // Text typed into one field is one step.
    const continues = focused !== null && typed.current === focused && last?.key === label.key && last.on === label.on;
    typed.current = focused;
    setStack(continues ? { undo: stack.undo, redo: [] } : pushEdit(stack, edit(label, patch)));
  }
  function step(from: "undo" | "redo") {
    const last = stack[from].at(-1);
    if (!last) return;
    const next = apply(value, last.patch), back = diff(next, value);
    const to = from === "undo" ? "redo" : "undo";
    typed.current = null;
    setStack({ ...stack, [from]: stack[from].slice(0, -1), ...(back !== null && { [to]: [...stack[to], edit(last.label, back)] }) });
    restore(next);
  }
  function onKeyDown(event: KeyboardEvent | ReactKeyboardEvent) {
    if (!active || event.altKey || !(event.ctrlKey || event.metaKey) || isTextEntry(event.target)) return;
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
    document.addEventListener("keydown", listen);
    return () => document.removeEventListener("keydown", listen);
  }, []);
  return {
    stack, restarted, record, onKeyDown,
    undo: () => step("undo"), redo: () => step("redo"), load: setStack,
    /** Forget the edits, which belong to data that are no longer the current ones. */
    restart(tell: boolean) {
      setRestarted(tell && stack.undo.length + stack.redo.length > 0);
      setStack(emptyStack());
    },
  };
}

export type EditHistory = Pick<ReturnType<typeof useEditHistory>, "stack" | "restarted" | "undo" | "redo" | "onKeyDown">;

/** Undo and redo, each naming the step it takes. */
export function EditHistoryButtons({ history, disabled }: { history: EditHistory; disabled: boolean }) {
  const t = useTranslations("editHistory");
  const name = (direction: "undo" | "redo") => {
    const label = history.stack[direction].at(-1)?.label;
    return label ? t(`${direction}Step`, { step: t(`step.${label.key}` as "undo", { on: label.on ?? "" }) }) : t(direction);
  };
  return <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1, alignItems: "center" }}>
    <Button startIcon={<UndoRoundedIcon />} disabled={disabled || !history.stack.undo.length} onClick={history.undo}>{name("undo")}</Button>
    <Button startIcon={<RedoRoundedIcon />} disabled={disabled || !history.stack.redo.length} onClick={history.redo}>{name("redo")}</Button>
    {history.restarted && <Typography variant="caption" role="status">{t("restarted")}</Typography>}
  </Stack>;
}
