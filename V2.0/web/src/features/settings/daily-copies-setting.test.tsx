// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";

import en from "@/messages/en.json";

import { DailyCopiesSetting } from "./daily-copies-setting";

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
let root: Root | undefined, container: HTMLDivElement;
const copies = [
  { id: "own-9", createdUtcSeconds: 1_798_000_000, checkedUtcSeconds: 1_798_100_000, complete: true },
  { id: "own-8", createdUtcSeconds: 1_797_900_000, checkedUtcSeconds: 1_797_900_000, complete: false },
];
const own = { folder: null, problem: null, copies, canChoose: true };

async function mount({ daily = own as object, chosen = own as object, operation = "waiting", code = undefined as string | undefined, desktop = true } = {}) {
  const asked: { path: string; body?: unknown }[] = [];
  if (desktop) Object.defineProperty(window, "labvizDesktopTransport", { configurable: true, value: { url: "http://127.0.0.1:51234/preferences", token: "test-only" } });
  vi.stubGlobal("fetch", vi.fn(async (url: URL, options: RequestInit) => {
    asked.push({ path: url.pathname, body: options.body && JSON.parse(String(options.body)) });
    const answers: Record<string, object> = {
      "/maintenance/daily": daily, "/maintenance/daily-folder": chosen,
      "/maintenance/submit": { requestId: "r", state: "waiting" }, "/maintenance/status": { operation: { requestId: "r", state: operation, code } },
    };
    return { ok: true, json: async () => answers[url.pathname] };
  }));
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => root!.render(<NextIntlClientProvider locale="en" messages={en} timeZone="UTC"><QueryClientProvider client={new QueryClient()}><DailyCopiesSetting /></QueryClientProvider></NextIntlClientProvider>));
  await settle();
  return asked;
}
const settle = () => act(async () => { await new Promise(done => setTimeout(done, 30)); });
const press = async (name: string, within: ParentNode = document) => {
  await act(async () => [...within.querySelectorAll("button")].find(({ textContent }) => textContent === name)!.click());
  await settle();
};
const dialog = () => document.querySelector('[role="dialog"]')!;
afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  root = undefined;
  container?.remove();
  Reflect.deleteProperty(window, "labvizDesktopTransport");
  vi.unstubAllGlobals();
});

it("goes back to the copy that was picked, after saying what happens to the work of now", async () => {
  const asked = await mount();
  await press("Go back…");
  expect(dialog().textContent).toContain("set aside, not deleted");
  await act(async () => dialog().querySelector<HTMLInputElement>('input[value="own-8"]')!.click());
  expect(asked.some(({ path }) => path === "/maintenance/submit")).toBe(false);
  await press("Go back", dialog());
  expect(asked.find(({ path }) => path === "/maintenance/submit")!.body).toEqual({ action: "go-back", copy: "own-8" });
  expect(dialog().textContent).toContain("Waiting until running work has finished");
});

it("says that nothing changed when going back fails", async () => {
  await mount({ operation: "failed" });
  await press("Go back…");
  await press("Go back", dialog());
  expect(dialog().textContent).toContain("Nothing was changed");
});

it("marks a copy with lost files, and asks once more before it is used", async () => {
  await mount({ operation: "failed", code: "copy-incomplete" });
  await press("Go back…");
  expect(dialog().textContent).toMatch(/· incomplete/);
  await press("Go back", dialog());
  expect(dialog().textContent).toContain("Press Go back again");
});

it("shows the folder that the window's dialog gave", async () => {
  const asked = await mount({ chosen: { ...own, folder: "E:\\Backups" } });
  expect(container.textContent).toContain("With the data of LabViz");
  await press("Change…");
  expect(asked.find(({ path }) => path === "/maintenance/daily-folder")!.body).toEqual({ own: false });
  expect(container.textContent).toContain("E:\\Backups");
  await press("Reset");
  expect(asked.at(-1)!.path === "/maintenance/daily-folder" || asked.some(({ body }) => (body as { own?: boolean })?.own)).toBe(true);
});

it("tells what kept the copy away, and offers no way back without one", async () => {
  await mount({ daily: { ...own, problem: "folder-missing", copies: [] } });
  expect(container.textContent).toContain("Connect its disk");
  expect(container.textContent).toContain("None yet");
  expect(container.textContent).not.toContain("Go back");
});

it("shows nothing in a browser", async () => {
  expect(await mount({ desktop: false })).toHaveLength(0);
  expect(container.textContent).toBe("");
});
