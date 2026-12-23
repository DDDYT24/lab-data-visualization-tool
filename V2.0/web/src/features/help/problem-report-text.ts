import type { Problem } from "@/lib/problem-log";
import type { UserPreferences } from "@/lib/user-preferences";

/** Codes that no screen words, so that the message files do not list them. */
export const UNWORDED = [
  "desktop-request", "exclusions-unplaced", "feature-not-migrated", "invalid-chart", "page-error", "service-failed", "sleep-blocked", "unexpected-error", "validation-error",
  "update-request", "update-setting-not-saved",
  "workbook-dialog-open", "workbook-dialog-unavailable", "workbook-incomplete", "workbook-link-limit", "workbook-link-not-saved", "workbook-link-unknown", "workbook-links-damaged",
  "workbook-locked", "workbook-not-found", "workbook-project-unknown", "workbook-request", "workbook-too-large", "workbook-type",
];
const TIME = /^(\d{4}-\d\d-\d\d)T(\d\d:\d\d:\d\d)Z$/;
/** The template of a route, a kind of error with a line of the program, or a kind of error with a kind of screen. */
const PLACE = /^(?:[A-Z]{3,7} (?:\/[a-z0-9-]+|\/\{[a-z_]+\})+)?(?: ?[A-Za-z]{1,60} in [a-z0-9_/]+\.py:\d+)?$|^(?:[A-Za-z]{1,20} on )?(?:home|workspace|history|help|settings|about|shared-chart|other)$/;
const SYSTEM = /^(?:Windows (?:10|11) \(\d{4,6}\)|linux|darwin)$/;

export type ReportInput = {
  now: Date;
  version: string;
  desktop: boolean;
  /** Null when the local service did not answer. */
  service: { system: string; problems: Problem[] } | null;
  problems: Problem[];
  locale: string;
  scale: number;
  preferences: UserPreferences;
  automaticUpdates: boolean | null;
};
type Words = (key: string) => string;

/**
 * The whole report. Everything in it is a word of LabViz, a choice from a fixed list, a number or a
 * time; whatever else comes in is replaced, so a name can only appear here if LabViz itself uses it.
 */
export function problemReport(input: ReportInput, known: ReadonlySet<string>, t: Words): string {
  const time = (value: string) => { const [, day, clock] = TIME.exec(value) ?? []; return day ? `${day} ${clock}` : null; };
  const errors = [...(input.service?.problems ?? []), ...input.problems]
    .filter((problem) => time(problem.time)).sort((a, b) => a.time.localeCompare(b.time)).slice(-20)
    .map(({ time: at, code, status, place, count }) => [
      time(at), known.has(code) || UNWORDED.includes(code) ? code : "other", status || "-", place && PLACE.test(place) ? place : "-", ...(count > 1 ? [`×${count}`] : []),
    ].join("  "));
  const { preferences } = input;
  const chosen = (["appearance", "figureLanguage", "fontFamily", "sizePreset", "unit", "dpi"] as const).map((key) => [key, String(preferences[key])]);
  const onOff = (on: boolean) => t(on ? "on" : "off");
  const lines = (rows: string[][]) => rows.map(([key, value]) => `${t(key)}: ${value}`);
  return [
    t("heading"),
    "",
    ...lines([
      ["created", `${input.now.toISOString().slice(0, 16).replace("T", " ")} UTC`],
      ["version", `${input.version} (${t(input.desktop ? "desktop" : "browser")})`],
      ["system", input.service && SYSTEM.test(input.service.system) ? input.service.system : t("unknown")],
      ["language", input.locale === "zh" ? "zh" : "en"],
      ["scale", `${Math.round(input.scale * 100)}%`],
    ]),
    "",
    t("settings"),
    ...lines([...chosen, ["grayscalePreview", onOff(preferences.grayscalePreview)], ...(input.automaticUpdates === null ? [] : [["updates", onOff(input.automaticUpdates)]])]).map((line) => `  ${line}`),
    "",
    t("errors"),
    ...(errors.length ? errors : [t("none")]).map((line) => `  ${line}`),
    ...(input.service ? [] : [`  ${t("silent")}`]),
    "",
  ].join("\n");
}
