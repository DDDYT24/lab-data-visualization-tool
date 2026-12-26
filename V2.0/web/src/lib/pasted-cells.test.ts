// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";

import { pastedCells } from "./pasted-cells";

const TEXT = "WT\t2.0\r\n4.1\t7.0\r\n";
const SHOWN = [["WT", "2.0"], ["4.1", "7.0"]];
const answer = (body: unknown, ok = true) => vi.fn(async () => ({ ok, json: async () => body }));
const onDesktop = () => Object.assign(window, { labvizDesktopTransport: { url: "http://127.0.0.1:51234/preferences", token: "test-only" } });

afterEach(() => { vi.unstubAllGlobals(); Object.assign(window, { labvizDesktopTransport: undefined }); });

it("pastes what is shown in a browser, which asks nothing", async () => {
  const fetch = answer({ numbers: [[1, 0, "4.123456"]] });
  vi.stubGlobal("fetch", fetch);
  expect(await pastedCells(TEXT, true)).toEqual(SHOWN);
  expect(fetch).not.toHaveBeenCalled();
});

it("asks the desktop program for the digits that the text leaves out", async () => {
  onDesktop();
  const fetch = answer({ numbers: [[0, 1, "2.04"], [1, 0, "4.123456"], [1, 1, "7"]] });
  vi.stubGlobal("fetch", fetch);
  expect(await pastedCells(TEXT, true)).toEqual([["WT", "2.0"], ["4.123456", "7.0"]]);
  expect(await pastedCells(TEXT, false)).toEqual([["WT", "2.04"], ["4.123456", "7.0"]]);
  const [url, options] = fetch.mock.calls[0] as unknown as [URL, RequestInit];
  expect(String(url)).toBe("http://127.0.0.1:51234/clipboard/numbers");
  expect(options).toMatchObject({ method: "POST", headers: { "Content-Type": "text/plain", "X-LabViz-Desktop": "test-only" }, body: TEXT });
});

it.each<[string, () => unknown]>([
  ["came from another program", answer({ numbers: [] })],
  ["cannot be read", answer({ copied: false }, false)],
  ["gets no answer", vi.fn(async () => { throw new TypeError("unavailable"); })],
])("pastes what is shown when the range %s", async (_, fetch) => {
  onDesktop();
  vi.stubGlobal("fetch", fetch);
  expect(await pastedCells(TEXT, true)).toEqual(SHOWN);
});
