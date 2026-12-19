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
