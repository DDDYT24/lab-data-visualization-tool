// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";

import { copyImage } from "./copy-image";

const picture = new Blob(["png"], { type: "image/png" });
class Item { constructor(public readonly items: Record<string, Promise<Blob>>) {} }

function clipboard(write?: (items: Item[]) => Promise<void>) {
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: write && { write } });
  vi.stubGlobal("ClipboardItem", Item);
}
afterEach(() => { vi.unstubAllGlobals(); delete window.labvizDesktopTransport; });

it("hands the browser the promise in the click, before the picture is there", async () => {
  let arrive!: (blob: Blob) => void;
  const promise = new Promise<Blob>((resolve) => { arrive = resolve; });
  const write = vi.fn(async ([item]: Item[]) => { expect(await item!.items["image/png"]).toBe(picture); });
  clipboard(write);
  const copied = copyImage(promise);
  expect(write).toHaveBeenCalledTimes(1);
  arrive(picture);
  expect(await copied).toBe(true);
});

it("tells a clipboard that refuses, or is missing, from a picture that could not be made", async () => {
  clipboard(async () => { throw new DOMException("denied", "NotAllowedError"); });
  expect(await copyImage(Promise.resolve(picture))).toBe(false);
  clipboard();
  expect(await copyImage(Promise.resolve(picture))).toBe(false);
  clipboard(async ([item]) => { await item!.items["image/png"]; });
  await expect(copyImage(Promise.reject(new Error("no chart")))).rejects.toThrow("no chart");
});

it.each([["verified", true], ["busy", false], ["unverified", false], ["network", false]])("asks the desktop's private bridge, and only it: %s", async (mode, expected) => {
  const write = vi.fn(async () => {});
  clipboard(write);
  Object.defineProperty(window, "labvizDesktopTransport", { configurable: true, value: { url: "http://127.0.0.1:51234/preferences", token: "test-only" } });
  const fetch = vi.fn(async () => {
    if (mode === "network") throw new Error("unavailable");
    return { ok: mode !== "busy", json: async () => ({ copied: true, verified: mode === "verified" }) };
  });
  vi.stubGlobal("fetch", fetch);
  expect(await copyImage(Promise.resolve(picture))).toBe(expected);
  const [url, options] = fetch.mock.calls[0] as unknown as [URL, RequestInit];
  expect(String(url)).toBe("http://127.0.0.1:51234/clipboard/image");
  expect(options.headers).toEqual({ "Content-Type": "image/png", "X-LabViz-Desktop": "test-only" });
  expect(options.body).toBe(picture);
  expect(write).not.toHaveBeenCalled();
});
