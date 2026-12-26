// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";

import { labvizApi } from "@/lib/api/labviz-api";
import { notePageError, pageProblems, watchPageErrors } from "./problem-log";

const mark = "zebrafish7f3";
afterEach(() => { window.sessionStorage.clear(); window.history.replaceState(null, "", "/"); vi.unstubAllGlobals(); });

it("notes the kind of an error and of the screen, not its text or the address", () => {
  window.history.replaceState(null, "", `/workspace/${mark}?name=${mark}`);
  const stop = watchPageErrors();
  window.dispatchEvent(new ErrorEvent("error", { error: new TypeError(`${mark} is undefined`) }));
  window.dispatchEvent(new ErrorEvent("error", { error: new TypeError(mark) }));
  const odd = new Error(mark);
  odd.name = mark;
  notePageError(odd);
  notePageError(mark);
  stop();
  const rejected = Object.assign(new Event("unhandledrejection"), { reason: new RangeError(mark) });
  window.dispatchEvent(rejected);
  expect(pageProblems().map(({ code, place, count }) => [code, place, count])).toEqual([["page-error", "TypeError on workspace", 2], ["page-error", "Error on workspace", 2]]);
  window.history.replaceState(null, "", `/${mark}`);
  notePageError(new SyntaxError(mark));
  expect(pageProblems().at(-1)!.place).toBe("SyntaxError on other");
  expect(window.sessionStorage.getItem("labviz:problems:v1")).not.toContain(mark);
});

it("notes that the local service was silent or answered nonsense, but not a request the page gave up", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError(mark)));
  await expect(labvizApi.getDiagnostics()).rejects.toThrow();
  await expect(labvizApi.getDiagnostics(AbortSignal.abort())).rejects.toThrow();
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ system: 7, name: mark })));
  await expect(labvizApi.getDiagnostics()).rejects.toThrow();
  expect(pageProblems().map(({ code, place, count }) => [code, place, count])).toEqual([["network-unavailable", "home", 1], ["invalid-contract-response", "home", 1]]);
});

it("starts again from a store that something else filled", () => {
  for (const stored of ["{", "7", `["${mark}"]`]) {
    window.sessionStorage.setItem("labviz:problems:v1", stored);
    expect(pageProblems()).toEqual([]);
  }
});
