/** What an edit did, as a message key of `editHistory` and the part of the screen it names. */
export type EditLabel = { key: string; on?: string };
/** One step: `patch` leads from the state after the edit back to the one before (or, undone, forward). */
export type Edit<P> = { label: EditLabel; patch: P; size: number };
export type EditStack<P> = { undo: Edit<P>[]; redo: Edit<P>[] };

export const MAX_EDITS = 50;
/** Characters of JSON one stack holds. The newest edit is kept whatever its size. */
export const MAX_HISTORY = 2_000_000;

export function emptyStack<P>(): EditStack<P> { return { undo: [], redo: [] }; }
export function edit<P>(label: EditLabel, patch: P): Edit<P> { return { label, patch, size: JSON.stringify(patch).length }; }
export function stackSize<P>(stack: EditStack<P>) { return [...stack.undo, ...stack.redo].reduce((sum, step) => sum + step.size, 0); }

/** The stack after a new edit: what was undone can no longer be redone, and the oldest edits go first. */
export function pushEdit<P>(stack: EditStack<P>, step: Edit<P>): EditStack<P> {
  const undo = [step];
  let size = step.size;
  for (const older of [...stack.undo].reverse()) {
    size += older.size;
    if (undo.length === MAX_EDITS || size > MAX_HISTORY) break;
    undo.unshift(older);
  }
  return { undo, redo: [] };
}

/** Takes the last step of `from` off, and puts what leads back (`null` for nothing) on the other side. */
export function takeEdit<P>(stack: EditStack<P>, from: "undo" | "redo", back: Edit<P> | null): EditStack<P> {
  const to = from === "undo" ? "redo" : "undo";
  const left = stack[from].slice(0, -1), right = back ? [...stack[to], back] : [...stack[to]];
  let size = [...left, ...right].reduce((sum, step) => sum + step.size, 0);
  // The way back may be larger than the step; the steps farthest from here go first.
  while (size > MAX_HISTORY && left.length + right.length > 1) size -= (left.length ? left : right).shift()!.size;
  return from === "undo" ? { undo: left, redo: right } : { undo: right, redo: left };
}

/** Two histories of separate things as one: the steps of `last` are taken first. */
export function joinEdits<P>(first: EditStack<P>, last: EditStack<P>): EditStack<P> {
  const undo = [...first.undo, ...last.undo], redo = [...first.redo, ...last.redo];
  let size = stackSize({ undo, redo });
  while (size > MAX_HISTORY && undo.length + redo.length > 1) size -= (undo.length ? undo : redo).shift()!.size;
  return { undo, redo };
}

/**
 * Whether two drafts hold the same. A desktop checkpoint gives back its objects with their keys
 * in another order, and null for a field that was left out.
 */
export function sameValue(a: unknown, b: unknown): boolean {
  if ((a ?? null) === (b ?? null)) return true;
  if (typeof a !== "object" || typeof b !== "object" || !a || !b || Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a) && a.length !== (b as unknown[]).length) return false;
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  return [...keys].every((key) => sameValue((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key]));
}
