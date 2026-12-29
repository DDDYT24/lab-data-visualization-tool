import { create } from "zustand";

import type { ResearchTable } from "@/domain/research-preparation";

import type { TableDraft } from "@/domain/table-draft";

/** What the home screen was given and the research workspace opens: files, or a table still to be saved. */
export type Handoff =
  | { files: File[] }
  | { table: TableDraft; refusal: ResearchTable["refusal"]; pasted: boolean };

// Files and unsaved cells cannot travel in an address. They wait here, in memory only, until they
// are saved or discarded, so that leaving a screen and coming back does not lose them.
const waiting = new Map<string, Handoff>();
/** Of deleted projects, which can be restored. */
const setAside = new Map<string, Handoff>();
/** The cells typed on the home screen and not used yet. */
export const useStartCells = create<{ cells: string[][] | null }>(() => ({ cells: null }));

/** Only what a reload or a closed tab would lose is asked about; the desktop keeps drafts itself. */
function ask(event: BeforeUnloadEvent) {
  if (!window.labvizDesktopTransport?.session) event.preventDefault();
}
function changed() {
  if (waiting.size || useStartCells.getState().cells) window.addEventListener("beforeunload", ask);
  else window.removeEventListener("beforeunload", ask);
}

export function handOver(projectId: string, given: Handoff) {
  waiting.set(projectId, given);
  changed();
}

export const handedOver = (projectId: string) => waiting.get(projectId);

/** What was handed over was changed in its workspace, and still is not saved. */
export function updateHandoff(projectId: string, given: Handoff) {
  if (waiting.has(projectId)) waiting.set(projectId, given);
}

// Projects made from a table that was pasted just now, so nobody has said yet what it is.
const pasted = new Set<string>();
export const markPasted = (projectId: string) => { pasted.add(projectId); };
/** Whether the project was made so; said once. */
export const takePasted = (projectId: string) => pasted.delete(projectId);

/** It is saved or discarded, or its project is gone for good. */
export function forgetHandoff(projectId: string) {
  waiting.delete(projectId);
  setAside.delete(projectId);
  changed();
}

/** Its project was deleted and can be restored. */
export function setAsideHandoff(projectId: string) {
  const given = waiting.get(projectId);
  forgetHandoff(projectId);
  if (given) setAside.set(projectId, given);
}

/** Its project was restored. */
export function takeBackHandoff(projectId: string) {
  const given = setAside.get(projectId);
  setAside.delete(projectId);
  if (given) handOver(projectId, given);
}

export function keepStartCells(cells: string[][] | null) {
  useStartCells.setState({ cells: cells?.some((row) => row.some((cell) => cell.trim())) ? cells : null });
  changed();
}

/** Nothing unsaved stays for the next account. */
export function forgetUnsaved() {
  waiting.clear();
  setAside.clear();
  keepStartCells(null);
}
