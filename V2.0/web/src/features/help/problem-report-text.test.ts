import { readFileSync } from "node:fs";
import { expect, it } from "vitest";

import { defaultUserPreferences } from "@/lib/user-preferences";
import type { Problem } from "@/lib/problem-log";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { problemReport, UNWORDED, type ReportInput } from "./problem-report-text";

const known = new Set([...Object.keys(en.refusals), ...Object.keys(en.serviceErrors)]);
const words = (messages: typeof en) => (key: string) => messages.help.report[key as keyof typeof en.help.report];
const problem = (over: Partial<Problem> = {}): Problem => ({ time: "2027-01-05T09:30:00Z", code: "project-not-found", status: 404, place: "GET /api/v1/projects/{project_id}/workspace", count: 1, ...over });
const input = (over: Partial<ReportInput> = {}): ReportInput => ({
  now: new Date("2027-01-05T10:00:00Z"), version: "2.7.0", desktop: true, service: { system: "Windows 11 (26300)", problems: [] }, problems: [],
  locale: "en", scale: 1.5, preferences: defaultUserPreferences, automaticUpdates: false, ...over,
});

it("says what a maintainer needs, in both languages", () => {
  const problems = [problem({ count: 3 }), problem({ time: "2027-01-05T09:40:00Z", code: "unexpected-error", status: 0, place: "KeyError in engine/two_way.py:212" })];
  expect(problemReport(input({ service: { system: "Windows 11 (26300)", problems } }), known, words(en))).toBe(`LabViz problem report

Created: 2027-01-05 10:00 UTC
LabViz version: 2.7.0 (desktop program)
System: Windows 11 (26300)
Language: en
Display scale: 150%

Settings
  Color theme: system
  Figure text: same
  Font: Arial
  Figure size: ${defaultUserPreferences.sizePreset}
  Unit: ${defaultUserPreferences.unit}
  DPI: ${defaultUserPreferences.dpi}
  Black-and-white preview: off
  Automatic update check: off

Last errors (time in UTC, code, HTTP status, place in the program)
  2027-01-05 09:30:00  project-not-found  404  GET /api/v1/projects/{project_id}/workspace  ×3
  2027-01-05 09:40:00  unexpected-error  -  KeyError in engine/two_way.py:212
`);
  const chinese = problemReport(input({ locale: "zh", service: null }), known, words(zh));
  expect(chinese).toContain("LabViz 问题报告");
  expect(chinese).toContain(zh.help.report.silent);
  expect(Object.keys(zh.help.report)).toEqual(Object.keys(en.help.report));
});

it("lets nothing through that is not on a list, whatever the sources hand over", () => {
  const mark = "zebrafish7f3";
  const hostile = [mark, `The column ${mark} is empty`, `C:\\Users\\${mark}\\${mark}.xlsx`, `${mark}@example.com`, `GET /api/v1/projects ${mark}`, `${mark} in main.py:1 ${mark}`, `page-error\n${mark}`];
  const problems = hostile.flatMap((text) => [problem({ code: text }), problem({ place: text }), problem({ time: text }), problem({ code: text, place: text })]);
  const text = problemReport(input({ service: { system: `Windows 11 (${mark})`, problems }, problems, locale: mark }), known, words(en));
  expect(text.toLowerCase()).not.toContain(mark);
  expect(text).toContain("other");
});

it("keeps the last twenty errors in the order they happened", () => {
  const at = (minute: number) => problem({ time: `2027-01-05T09:${String(minute).padStart(2, "0")}:00Z` });
  const text = problemReport(input({ service: { system: "Windows 11 (26300)", problems: Array.from({ length: 15 }, (_, index) => at(index * 2)) }, problems: Array.from({ length: 15 }, (_, index) => at(index * 2 + 1)) }), known, words(en));
  const times = Array.from(text.matchAll(/09:(\d\d):00/g), ([, minute]) => Number(minute));
  expect(times).toEqual(Array.from({ length: 20 }, (_, index) => index + 10));
});

it("knows every code of the desktop runtime", () => {
  const contract = JSON.parse(readFileSync("../../desktop/contracts/desktop-v1.json", "utf-8"));
  const codes: string[] = [...contract.workbookLinks.refusals, ...contract.problemReport.codes, "update-request", "update-setting-not-saved"];
  expect(codes.filter((code) => !UNWORDED.includes(code) && !known.has(code))).toEqual([]);
  expect(UNWORDED.filter((code) => known.has(code))).toEqual([]);
});
