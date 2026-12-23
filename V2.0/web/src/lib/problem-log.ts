import { z } from "zod";

export const problemSchema = z.object({ time: z.string(), code: z.string(), status: z.number().int(), place: z.string(), count: z.number().int() });
export type Problem = z.infer<typeof problemSchema>;

const KEY = "labviz:problems:v1";
const SCREENS: Record<string, string> = { "": "home", workspace: "workspace", history: "history", help: "help", settings: "settings", about: "about", share: "shared-chart" };
const KINDS = ["TypeError", "RangeError", "ReferenceError", "SyntaxError", "Error"];

/** Failures that only the page sees, in this window: a code and the kind of screen, never a message or an address. */
export function pageProblems(): Problem[] {
  try {
    return z.array(problemSchema).parse(JSON.parse(window.sessionStorage.getItem(KEY) ?? "[]"));
  } catch { return []; }
}

export function noteProblem(code: "network-unavailable" | "invalid-contract-response" | "page-error", kind = "") {
  if (typeof window === "undefined") return;
  const screen = SCREENS[window.location.pathname.split("/")[1]] ?? "other";
  const next: Problem = { time: `${new Date().toISOString().slice(0, 19)}Z`, code, status: 0, place: kind ? `${kind} on ${screen}` : screen, count: 1 };
  const listed = pageProblems();
  const last = listed.at(-1);
  if (last?.code === next.code && last.place === next.place) { next.count = last.count + 1; listed.pop(); }
  try {
    window.sessionStorage.setItem(KEY, JSON.stringify([...listed, next].slice(-20)));
  } catch { /* A full or blocked store must not turn one failure into two. */ }
}

/** An error nobody caught, by its kind: its text can repeat what the user typed. */
export function notePageError(error: unknown) {
  // Aborted work is no failure, and what the service refused is in its own list.
  if (error instanceof Error && ["AbortError", "LabVizApiError"].includes(error.name)) return;
  noteProblem("page-error", error instanceof Error && KINDS.includes(error.name) ? error.name : "Error");
}

export function watchPageErrors() {
  const failed = (event: ErrorEvent) => { if (event.error) notePageError(event.error); };
  const rejected = (event: PromiseRejectionEvent) => notePageError(event.reason);
  window.addEventListener("error", failed);
  window.addEventListener("unhandledrejection", rejected);
  return () => { window.removeEventListener("error", failed); window.removeEventListener("unhandledrejection", rejected); };
}
