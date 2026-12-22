import type { ResearchTable } from "@/domain/research-preparation";

/** What the home screen was given and the research workspace opens: files, or cells still to be saved. */
export type Handoff =
  | { files: File[] }
  | { cells: string[][]; refusal: ResearchTable["refusal"] };

// Files and unsaved cells cannot travel in an address, so they wait here for the next screen.
const waiting = new Map<string, Handoff>();

export function handOver(projectId: string, given: Handoff) {
  waiting.set(projectId, given);
}

export function takeHandoff(projectId: string): Handoff | undefined {
  const given = waiting.get(projectId);
  waiting.delete(projectId);
  return given;
}
