// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { DesktopSession } from "@/components/layout/desktop-session";
import { forgetHandoff, forgetUnsaved, handedOver, takePasted } from "@/lib/handoff";
import en from "@/messages/en.json";

import { HomeScreen } from "./home-screen";

const api = vi.hoisted(() => ({ createTableProject: vi.fn(), openProjectFile: vi.fn(), getJob: vi.fn(), listProjects: vi.fn(async () => ({ projects: [] as object[] })), push: vi.fn(), signedIn: false }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: api.push }) }));
vi.mock("@/lib/api/labviz-api", async (original) => {
  const actual = await original<typeof import("@/lib/api/labviz-api")>();
  return { ...actual, labvizApi: {
    ...actual.labvizApi, createTableProject: api.createTableProject, openProjectFile: api.openProjectFile, getJob: api.getJob, listProjects: api.listProjects,
    getAuthState: async () => ({ authenticated: api.signedIn }), listExamples: async () => ({ examples: [] }),
  } };
});
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let root: Root | undefined;
let checkpoint: { entries: Record<string, unknown> } | undefined;
let profiles = 0;

function Program() {
  const [home, setHome] = useState(true);
  return <><button id="elsewhere" onClick={() => setHome(!home)}>go</button>{home && <HomeScreen />}</>;
}

/** Starts the program: in a browser, or in the desktop window with what its last checkpoint held. */
async function start(desktop?: { entries: Record<string, unknown> } | null, profileId = `home-${++profiles}`, runningDraft = false) {
  Object.assign(window, { matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }) });
  if (desktop !== undefined) {
    const initial = desktop && { format: "labviz-desktop-checkpoint-v1", route: "/", checkpointId: "c", ...desktop, profileId };
    Object.assign(window, { labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "t", session: { initial, warning: null, runningDraft } } });
    vi.stubGlobal("fetch", async (url: URL, options: RequestInit) => {
      if (String(url).endsWith("/session/state")) return { ok: true, json: async () => ({ initial, warning: null }) };
      if (!/\/session\/(checkpoint|draft)$/.test(String(url))) return { ok: true, json: async () => ({}) };
      checkpoint = JSON.parse(String(options.body));
      return { ok: true, json: async () => ({ checkpointId: "c", saved: true }) };
    });
  }
  const container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => root!.render(
    <QueryClientProvider client={new QueryClient()}><NextIntlClientProvider locale="en" timeZone="UTC" messages={en}>
      <DesktopSession localRuntime={desktop !== undefined}><Program /></DesktopSession>
    </NextIntlClientProvider></QueryClientProvider>));
}
async function stop() {
  await act(async () => root!.unmount());
  root = undefined;
  document.body.replaceChildren();
}
const cell = (at: string) => document.querySelector<HTMLInputElement>(`[data-cell="${at}"]`)!;
async function type(at: string, text: string) {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(cell(at), text);
    cell(at).dispatchEvent(new Event("input", { bubbles: true }));
  });
}
const click = async (element: HTMLElement) => act(async () => element.click());
const elsewhere = () => click(document.querySelector<HTMLElement>("#elsewhere")!);
const button = (name: string) => [...document.querySelectorAll("button")].find((item) => item.textContent === name)!;
/** The desktop takes no checkpoint while it is still restoring. */
const settled = () => new Promise((resolve) => setTimeout(resolve, 260));
/** Whether closing the tab is asked about. */
const asks = () => !window.dispatchEvent(new Event("beforeunload", { cancelable: true }));
async function paste(text: string, on: Element = document.body) {
  const event = Object.assign(new Event("paste", { bubbles: true, cancelable: true }), { clipboardData: { files: [], getData: () => text } });
  await act(async () => { on.dispatchEvent(event); });
}

beforeEach(() => {
  checkpoint = undefined;
  api.push.mockReset();
  api.signedIn = false;
  api.createTableProject.mockReset().mockResolvedValue({ projectId: "p1" });
});
afterEach(async () => {
  if (root) await stop();
  await act(async () => forgetUnsaved());
  Object.assign(window, { labvizDesktopTransport: undefined, labvizDesktop: undefined });
  vi.unstubAllGlobals();
});

it("keeps typed cells when the screen is left, and asks before they are lost", async () => {
  await start();
  expect(asks()).toBe(false);
  await type("0-0", "WT");
  await type("1-0", "1.5");
  expect(asks()).toBe(true);
  await elsewhere();
  await elsewhere();
  expect([cell("0-0").value, cell("1-0").value]).toEqual(["WT", "1.5"]);

  // Opening a file is no use of them.
  const chooser = document.querySelector<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(chooser, "files", { value: [new File(["g,v\nA,1\n"], "other.csv")] });
  await act(async () => { chooser.dispatchEvent(new Event("change", { bubbles: true })); });
  expect(api.push).toHaveBeenCalledTimes(1);
  await elsewhere();
  await elsewhere();
  expect(cell("1-0").value).toBe("1.5");

  await click(button("Use this table"));
  expect(api.createTableProject.mock.lastCall![0].table.cells).toEqual([["WT"], ["1.5"]]);
  // Saved at once, the project still asks once what the table seems to be.
  expect([takePasted("p1"), takePasted("p1")]).toEqual([true, false]);
  // They are in a project now, and stay in sight until it opens.
  expect(cell("1-0").value).toBe("1.5");
  await elsewhere();
  await elsewhere();
  expect(cell("1-0").value).toBe("");
  await act(async () => forgetHandoff("p1"));
  expect(asks()).toBe(false);
});

it("does not list the project it has just made before that opens", async () => {
  api.signedIn = true;
  await start();
  await vi.waitFor(() => expect(api.listProjects).toHaveBeenCalled());
  const asked = api.listProjects.mock.calls.length;
  await paste("WT\tKO\n1\t2\n");
  expect(api.push).toHaveBeenCalledTimes(1);
  expect(api.listProjects).toHaveBeenCalledTimes(asked);
  await elsewhere();
  await elsewhere();
  expect(api.listProjects.mock.calls.length).toBeGreaterThan(asked);
});

it("keeps cells that no project took, and none for the next account", async () => {
  await start();
  api.createTableProject.mockRejectedValue(new Error("stopped"));
  await type("0-0", "WT");
  await type("1-0", "2");
  await click(button("Use this table"));
  expect(cell("1-0").value).toBe("2");
  await elsewhere();
  await act(async () => forgetUnsaved());
  await elsewhere();
  expect(cell("1-0").value).toBe("");
});

it("restores typed cells after a restart of the desktop, and not once they were used", async () => {
  await start(null);
  await type("0-0", "KO");
  // Also from another screen, as the window can be closed there.
  await elsewhere();
  await act(async () => window.labvizDesktopCheckpoint!("c"));
  // The desktop keeps them itself, so closing its window is not held up.
  expect(asks()).toBe(false);
  await stop();
  await act(async () => forgetUnsaved());

  await start(checkpoint);
  expect(cell("0-0").value).toBe("KO");
  await settled();
  await click(button("Use this table"));
  await elsewhere();
  await elsewhere();
  expect(cell("0-0").value).toBe("");
  await settled();
  checkpoint = undefined;
  await act(async () => window.labvizDesktopCheckpoint!("c"));
  expect(checkpoint).toBeDefined();
  expect(JSON.stringify(checkpoint)).not.toContain("KO");
});

it("has the typed cells after the desktop program ended without a word, and not once they were used", async () => {
  await start(null, undefined, true);
  await type("0-0", "KO");
  await type("1-0", "4.2");
  // No pause and no closing of the window: only what was kept while typing.
  await vi.waitFor(() => expect(JSON.stringify(checkpoint)).toContain("4.2"));
  await stop();
  await act(async () => forgetUnsaved());

  await start(checkpoint, undefined, true);
  expect([cell("0-0").value, cell("1-0").value]).toEqual(["KO", "4.2"]);
  await settled();
  await click(button("Use this table"));
  await vi.waitFor(() => expect(JSON.stringify(checkpoint)).not.toContain("4.2"));
});

it("hands a refused paste over whole, until it is saved or discarded", async () => {
  await start();
  api.createTableProject.mockResolvedValue({ projectId: "p2" });
  await paste("1\t2\n3\t4\n");
  expect(handedOver("p2")).toMatchObject({ table: { cells: [["1", "2"], ["3", "4"]] }, pasted: true });
  expect(asks()).toBe(true);
});

it("saves the digits that Excel does not show, but names as they are shown", async () => {
  await start();
  Object.assign(window, { labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "t" } });
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, json: async () => ({ numbers: [[0, 1, "0.123"], [1, 0, "4.123456"]] }) })));
  await paste("WT\t0.1\n4.1\t7\n");
  expect(api.createTableProject.mock.lastCall![0]).toMatchObject({ table: { cells: [["WT", "0.1"], ["4.123456", "7"]] } });
});

it("takes every digit of values pasted below names that were typed", async () => {
  await start();
  Object.assign(window, { labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "t" } });
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, json: async () => ({ numbers: [[0, 1, "0.123"], [1, 0, "4.123456"]] }) })));
  await type("0-0", "WT");
  await type("0-1", "KO");
  await paste("5\t0.1\n4.1\t7\n", cell("1-0"));
  expect(api.createTableProject.mock.lastCall![0]).toMatchObject({ table: { cells: [["WT", "KO"], ["5", "0.123"], ["4.123456", "7"]] } });
});

it("opens a file with the longest name Windows allows", async () => {
  await start();
  const chooser = document.querySelector<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(chooser, "files", { value: [new File(["g,v\nA,1\n"], `${"n".repeat(251)}.csv`)] });
  await act(async () => { chooser.dispatchEvent(new Event("change", { bubbles: true })); });
  expect(api.createTableProject.mock.lastCall![0]).toMatchObject({ title: "n".repeat(200), fileName: `${"n".repeat(251)}.csv` });
});

it("refuses a paste over the row limit in its own words, before sending it", async () => {
  await start();
  await paste(`A\n${"1\n".repeat(100_001)}`);
  expect(document.querySelector('[role="alert"]')!.textContent).toContain("The table exceeds 100,000 rows.");
  expect(api.createTableProject).not.toHaveBeenCalled();
  await paste(`A\n${"1\n".repeat(100_000)}`);
  expect(api.createTableProject).toHaveBeenCalledTimes(1);
});

it("says that a pasted word is no table, but lets a cell take it", async () => {
  await start();
  await paste("hello");
  expect(document.body.textContent).toContain("The pasted text is not a table.");
  expect(api.createTableProject).not.toHaveBeenCalled();
  await paste("WT\tKO\n1\t2\n");
  expect(document.body.textContent).not.toContain("The pasted text is not a table.");
});

it("leaves a word pasted into a cell to that cell", async () => {
  await start();
  await paste("hello", cell("0-0"));
  expect(document.body.textContent).not.toContain("The pasted text is not a table.");
});

async function choose(...files: File[]) {
  const chooser = document.querySelector<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(chooser, "files", { value: files, configurable: true });
  await act(async () => { chooser.dispatchEvent(new Event("change", { bubbles: true })); });
}
const saved = () => new File(["PK"], "Dose.LABVIZ");
const job = (stage: string, errorCode: string | null = null, errorParams = {}) => ({ id: "j", projectId: "p9", stage, progress: 40, message: "", errorCode, errorParams });

it("opens a project file where its work is", async () => {
  api.openProjectFile.mockResolvedValueOnce({ projectId: "p9", job: job("queued") });
  api.getJob.mockResolvedValueOnce(job("ready"));
  api.listProjects.mockResolvedValue({ projects: [{ id: "p9", title: "Dose", view: "figures" }] });
  await start();
  await choose(saved());
  await vi.waitFor(() => expect(api.push).toHaveBeenCalledWith("/workspace/p9?workspace=research&researchTask=figures"));
  expect(api.createTableProject).not.toHaveBeenCalled();
});

it("stays to say what is not as in the project file, and then opens it", async () => {
  const params = { changed: 1, changedNames: "Growth", missing: 7, missingNames: "A, B, C, D, E" };
  api.openProjectFile.mockResolvedValueOnce({ projectId: "p9", job: job("ready", "project-file-differs", params) });
  api.listProjects.mockResolvedValue({ projects: [{ id: "p9", title: "Dose", view: null, updatedAt: "2026-12-01T00:00:00Z" }] });
  await start();
  await choose(saved());
  await vi.waitFor(() => expect(document.body.textContent).toContain("1 chart has other numbers here than in the file: Growth."));
  expect(document.body.textContent).toContain("left out: A, B, C, D, E, ….");
  expect(api.push).not.toHaveBeenCalled();
  await click(button("Open project"));
  expect(api.push).toHaveBeenCalledWith("/workspace/p9");
});

it("says why a project file does not open, and takes only one", async () => {
  api.openProjectFile.mockClear().mockResolvedValueOnce({ projectId: "p9", job: job("failed", "project-file-unreadable") });
  await start();
  await choose(saved());
  await vi.waitFor(() => expect(document.body.textContent).toContain("This is not a LabViz project file, or it is damaged."));
  await choose(saved(), saved());
  expect(document.body.textContent).toContain("Research data are read from");
  expect(api.openProjectFile).toHaveBeenCalledTimes(1);
});
