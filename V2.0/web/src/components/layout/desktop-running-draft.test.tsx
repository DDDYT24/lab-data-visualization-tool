// @vitest-environment jsdom
import React, { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { DesktopSession, moveDesktopDrafts, useDesktopDraft } from "./desktop-session";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

type Kept = { route: string; checkpointId: string; entries: Record<string, { base: { research: string }; value: Record<string, unknown> }> };
const KEY = "chart:p1";
/** A turn of the real clock: the check of a kept file is worked out outside the test's own. */
const turn = setImmediate;
let root: Root | undefined, container: HTMLDivElement, sequence = 0;
let kept: Kept[], calls: string[];
/** What the desktop program answers instead of its usual reply, by path. */
let answers: Record<string, () => Response | Promise<Response>>;

const stored = (title: string, research = "r1") => ({
  format: "labviz-desktop-checkpoint-v1", route: "/workspace/p1", checkpointId: "draft",
  entries: { [KEY]: { version: 1, projectId: "p1", base: { research }, value: { title } } },
});

function Editor({ research = "r1" }: { research?: string }) {
  const [title, setTitle] = useState("Saved");
  const [file, setFile] = useState<File | null>(null);
  useDesktopDraft(KEY, "p1", { research }, { title, file }, (draft) => { setTitle(draft.title); setFile(draft.file ?? null); });
  return <><input value={title} readOnly /><button id="type" onClick={() => setTitle((now) => now + "!")} />
    <button id="file" onClick={() => setFile((now) => now ?? new File(["data"], "a.csv"))} /><button id="same" onClick={() => setTitle((now) => now)} /></>;
}
async function open(children: React.ReactNode = <Editor />, { initial = null as unknown, locale = "en", runningDraft = true } = {}) {
  const profileId = `running-${++sequence}`;
  const own = (value: unknown) => value && { ...value as object, profileId };
  answers["state"] ??= () => Response.json({ initial: own(initial), warning: null });
  Object.assign(window, {
    labvizDesktop: { profileId }, labvizDesktopPending: () => 0, labvizDesktopFlushPreferences: async () => {},
    labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial: own(initial), warning: null, ...(runningDraft && { runningDraft }) } },
  });
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  await act(async () => root!.render(
    <NextIntlClientProvider locale={locale} timeZone="UTC" messages={{}}><DesktopSession localRuntime>{children}</DesktopSession></NextIntlClientProvider>,
  ));
  await wait(0);
  while (container.textContent!.includes("Restoring local workspace")) await act(() => new Promise<void>((done) => { turn(done); }));
}
const wait = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const click = (id: string) => act(async () => container.querySelector<HTMLButtonElement>(`#${id}`)!.click());
const title = () => container.querySelector("input")!.value;
const last = () => kept.at(-1)!.entries[KEY]!;
const warning = () => container.querySelector('[data-testid="desktop-draft-warning"]')?.textContent;

beforeEach(() => {
  vi.useFakeTimers(); kept = []; calls = []; answers = {};
  vi.spyOn(globalThis, "fetch").mockImplementation(async (url, options) => {
    const path = String(url).split("/session/")[1]!;
    if (path !== "activity") calls.push(path);
    if (answers[path]) return answers[path]!();
    if (path === "files") return Response.json({ id: "f".repeat(64) });
    const body = options?.body ? JSON.parse(String(options.body)) : null;
    if (path === "draft") { kept.push(body); return Response.json({ saved: true }); }
    if (path === "checkpoint") { kept.push(body); return Response.json({ saved: true, checkpointId: body.checkpointId }); }
    return Response.json({});
  });
});
afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  // A draft that was about to be kept is asked for once more, and the next test begins without it.
  await vi.runOnlyPendingTimersAsync();
  root = undefined; container?.remove(); vi.useRealTimers(); vi.restoreAllMocks();
  Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
});

it("keeps every change within a quarter of a second, also while the person goes on", async () => {
  await open(); await wait(400); kept = [];
  for (let step = 0; step < 10; step++) { await click("type"); await wait(100); }
  // Typing on does not put it off: at most the last 250 ms are missing.
  expect(kept.length).toBeGreaterThanOrEqual(3);
  expect((last().value.title as string).length).toBeGreaterThanOrEqual("Saved".length + 7);
  await wait(300);
  expect(last().value.title).toBe("Saved" + "!".repeat(10));
  expect(kept.at(-1)!.checkpointId).toBe("draft");
  const count = kept.length;
  await click("same"); await wait(2000);
  expect(kept).toHaveLength(count);
});

it("sends a file once and refers to it from then on", async () => {
  await open(); await click("file"); await wait(300); await click("type"); await wait(300);
  expect(calls.filter((path) => path === "files")).toHaveLength(1);
  expect(last().value.file).toMatchObject({ __labvizFile: "f".repeat(64), name: "a.csv", size: 4 });
});

it.each([["en", "no room left on the disk"], ["zh", "磁盘空间已满"]])("says a full disk in %s, and keeps the draft when there is room", async (locale, words) => {
  await open(<Editor />, { locale }); await wait(400);
  answers["draft"] = () => Response.json({ saved: false, code: "storage-full", message: "" }, { status: 409 });
  await click("type"); await wait(300);
  expect(warning()).toContain(words);
  await wait(4000);
  expect(title()).toBe("Saved!");
  delete answers["draft"]; kept = [];
  await wait(8000);
  expect(last().value.title).toBe("Saved!"); expect(warning()).toBeUndefined();
});

it("starts from the draft of now when the page is opened again, not from the one of the start", async () => {
  answers["state"] = () => Response.json({ initial: { ...stored("Typed since"), profileId: `running-${sequence}` }, warning: null });
  await open(<Editor />, { initial: stored("Old") }); await wait(300);
  expect(title()).toBe("Typed since");
});

it("asks a desktop program from before 2.7 for nothing it does not know, and keeps the draft at a pause", async () => {
  await open(<Editor />, { initial: stored("Given"), runningDraft: false }); await wait(300);
  expect(title()).toBe("Given");
  await click("type"); await wait(3000);
  expect(calls).toEqual([]); expect(warning()).toBeUndefined();
  await act(async () => window.labvizDesktopCheckpoint!("pause"));
  expect(calls).toEqual(["checkpoint"]); expect(last().value.title).toBe("Given!");
});

it("lets go of projects left with nothing unsaved but the last ones, and never of unsaved work", async () => {
  // A draft of an earlier version does not say whether it is saved.
  const drafts: Record<string, object> = { typed: { unsaved: true }, earlier: {}, imported: { unsaved: false, files: [new File(["x"], "x.csv")] } };
  function Screen({ id }: { id: string }) {
    useDesktopDraft(`research:${id}`, id, { research: "r1" }, drafts[id] ?? { unsaved: false }, () => {});
    useDesktopDraft(`navigation:${id}`, id, {}, { unsaved: false }, () => {});
    return null;
  }
  const visits = ["typed", "earlier", "a", "b", "c", "imported", "d"];
  function Program() {
    const [at, setAt] = useState(0);
    return <><button id="next" onClick={() => setAt(at + 1)} /><Screen key={at} id={visits[at]!} /></>;
  }
  await open(<Program />); await wait(300);
  for (let left = visits.length - 1; left > 0; left--) { await click("next"); await wait(300); }
  // The files of an import are in its project already.
  expect(Object.keys(kept.at(-1)!.entries).filter((key) => key.startsWith("research")).sort())
    .toEqual(["research:b", "research:c", "research:d", "research:earlier", "research:typed"]);
});

it.each([[false, "Saved", false], [true, "Saved", true]])("of an older revision with unsaved = %s asks the user only for unsaved work", async (unsaved, shown, asks) => {
  const older = stored("Old");
  Object.assign(older.entries[KEY]!.value, { unsaved });
  await open(<Editor research="r2" />, { initial: older }); await wait(300);
  expect(title()).toBe(shown);
  expect(container.querySelector('[data-testid="desktop-recovery-warning"]') !== null).toBe(asks);
  await click("type"); await wait(400);
  // What the user has still to choose about is what is kept.
  expect(last()).toMatchObject(asks ? { base: { research: "r1" }, value: { title: "Old" } } : { base: { research: "r2" }, value: { title: "Saved!" } });
});

it("does not write over a draft that could not be read before the user lets go of it", async () => {
  const broken = stored("Old");
  Object.assign(broken.entries[KEY]!.value, { file: { __labvizFile: "a".repeat(64), name: "a.csv", size: 4, type: "", lastModified: 0 } });
  answers["files/" + "a".repeat(64)] = () => new Response("other");
  await open(<Editor />, { initial: broken });
  await click("type"); await wait(2000);
  expect(kept).toEqual([]);
  const accept = [...container.querySelectorAll("button")].find((item) => item.textContent === "Use current saved state")!;
  await act(async () => accept.click()); await wait(400);
  expect(last().value.title).toBe("Saved!");
});

it("lets a checkpoint wait for a draft on its way, so the older one never comes last", async () => {
  await open(); await wait(400); kept = []; calls = [];
  let arrive = () => {};
  answers["draft"] = () => new Promise((done) => { arrive = () => done(Response.json({ saved: true })); });
  await click("type"); await wait(300); await click("type");
  let done = false;
  await act(async () => { void window.labvizDesktopCheckpoint!("pause").then(() => { done = true; }); });
  expect(calls).toEqual(["draft"]);
  await act(async () => arrive()); await wait(0);
  expect(done).toBe(true); expect(calls.slice(0, 2)).toEqual(["draft", "checkpoint"]);
  expect(last().value.title).toBe("Saved!!");
});

it("takes a draft of a closed screen along to the revision the user made", async () => {
  function Scene() {
    const [screen, setScreen] = useState("none");
    return <><button id="open" onClick={() => setScreen("r2")} />{screen !== "none" && <Editor research={screen} />}</>;
  }
  await open(<Scene />, { initial: stored("Waiting") });
  moveDesktopDrafts("p2", "r1", "r3"); moveDesktopDrafts("p1", "r0", "r3");
  moveDesktopDrafts("p1", "r1", "r2");
  await click("open"); await wait(300);
  expect(title()).toBe("Waiting");
  expect(container.querySelector('[data-testid="desktop-recovery-warning"]')).toBeNull();
});

it("takes the draft of a busy screen along too, so one snapshot holds one revision", async () => {
  function Busy() {
    const [busy, setBusy] = useState(false);
    useDesktopDraft(KEY, "p1", { research: "r1" }, { title: "Typed" }, () => {}, !busy, busy);
    return <button id="busy" onClick={() => setBusy(true)} />;
  }
  await open(<><Busy /><Other /></>); await click("busy");
  moveDesktopDrafts("p1", "r1", "r2");
  await click("other"); await wait(300);
  expect(last().base.research).toBe("r2"); expect(last().value.title).toBe("Typed");
});
function Other() {
  const [count, setCount] = useState(0);
  useDesktopDraft("reuse:p1", "p1", {}, { count }, () => {});
  return <button id="other" onClick={() => setCount(1)} />;
}
