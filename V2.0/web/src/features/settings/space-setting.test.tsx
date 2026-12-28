// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";

import en from "@/messages/en.json";

import { SpaceSetting } from "./space-setting";

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
let root: Root | undefined, container: HTMLDivElement;
const upgrade = { id: `backups/${"a".repeat(32)}`, reason: "upgrade", createdUtcSeconds: 1_798_000_000, bytes: 3 * 1024 ** 3 };
const own = { id: `backups/${"b".repeat(32)}`, reason: "user", createdUtcSeconds: 1_797_000_000, bytes: 2048 };

async function mount({ desktop = true, refuses = false } = {}) {
  const asked: { path: string; body?: unknown }[] = [];
  if (desktop) Object.defineProperty(window, "labvizDesktopTransport", { configurable: true, value: { url: "http://127.0.0.1:51234/preferences", token: "test-only" } });
  vi.stubGlobal("fetch", vi.fn(async (url: URL, options: RequestInit) => {
    asked.push({ path: url.pathname, body: options.body && JSON.parse(String(options.body)) });
    if (options.method === "POST") return refuses ? { ok: false, status: 409 } : { ok: true, json: async () => ({ totalBytes: 4096, copies: [own] }) };
    return { ok: true, json: async () => ({ totalBytes: 3 * 1024 ** 3 + 4096, copies: [upgrade, own] }) };
  }));
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => root!.render(<NextIntlClientProvider locale="en" messages={en} timeZone="UTC"><QueryClientProvider client={new QueryClient()}><SpaceSetting /></QueryClientProvider></NextIntlClientProvider>));
  await act(async () => { await new Promise(done => setTimeout(done, 20)); });
  return asked;
}
const button = (name: string) => [...document.querySelectorAll("button")].find(({ ariaLabel, textContent }) => (ariaLabel ?? textContent)?.startsWith(name))!;
afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  root = undefined;
  container?.remove();
  Reflect.deleteProperty(window, "labvizDesktopTransport");
  vi.unstubAllGlobals();
});

it("deletes an upgrade copy only after saying that the way back goes with it", async () => {
  const asked = await mount();
  expect(container.textContent).toContain("3.00 GB");
  await act(async () => button("Delete: Before an upgrade").click());
  const dialog = document.querySelector('[role="dialog"]')!;
  expect(dialog.textContent).toContain("cannot be undone");
  expect(dialog.textContent).toContain("no longer go back to the version before this upgrade");
  expect(asked).toHaveLength(1);
  await act(async () => { [...dialog.querySelectorAll("button")].at(-1)!.click(); await new Promise(done => setTimeout(done, 20)); });
  expect(asked.at(-1)).toEqual({ path: "/maintenance/delete-copy", body: { id: upgrade.id } });
  await vi.waitFor(async () => { await act(async () => {}); expect(container.textContent).not.toContain("Before an upgrade"); }, 3000);
  expect(container.textContent).toContain("Backup you made");
  expect(container.textContent).toContain("4.0 KB");
});

it("keeps the copy and says so when the program refuses", async () => {
  await mount({ refuses: true });
  await act(async () => button("Delete: Backup you made").click());
  await act(async () => { [...document.querySelectorAll('[role="dialog"] button')].at(-1)!.dispatchEvent(new MouseEvent("click", { bubbles: true })); await new Promise(done => setTimeout(done, 20)); });
  expect(document.querySelector('[role="dialog"]')!.textContent).toContain("was not deleted completely");
  expect(container.textContent).toContain("Backup you made");
});

it("shows nothing in a browser", async () => {
  expect(await mount({ desktop: false })).toHaveLength(0);
  expect(container.textContent).toBe("");
});
