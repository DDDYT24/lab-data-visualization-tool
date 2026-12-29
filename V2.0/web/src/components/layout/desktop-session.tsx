"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { Alert, Box, Button, Stack, Typography } from "@mui/material";
import { useWorkspaceStore } from "@/lib/workspace-store";
import { useLocale } from "next-intl";

type Base = Partial<Record<"project" | "research" | "figure", string | null>>;
type Entry = { version: 1; projectId: string | null; base: Base; value: unknown };
type Snapshot = { format: "labviz-desktop-checkpoint-v1"; profileId: string; route: string; entries: Record<string, Entry>; checkpointId: string };
type Stored = { initial: Snapshot | null; warning: string | null };
/** `runningDraft`: this desktop program takes a draft at any time. One before 2.7 takes it at a pause only. */
type Transport = { url: string; token: string; session?: Stored & { runningDraft?: boolean } };
declare global {
  interface Window {
    labvizDesktop?: { profileId: string; apiBase: string; automaticSuspension: boolean };
    labvizDesktopTransport?: Transport;
    labvizDesktopCheckpoint?: (identifier: string) => Promise<void>;
    labvizDesktopPending?: () => number;
    labvizDesktopFlushPreferences?: () => Promise<void>;
  }
}

const records = new Map<string, { entry: Entry; ready: boolean; busy: boolean }>();
const pending = new Map<string, Entry>();
const conditions = new Map<string, { ready: boolean; busy: boolean }>();
const issues = new Map<string, string>();
let restoringUntil = 0;
let rootReady = false;
let capturing = false;
let activeProfile: string | null = null;
/** The profile whose stored drafts are in here, so another mount does not bring older ones back. */
let loadedProfile: string | null = null;
const notify = () => window.dispatchEvent(new Event("labviz:desktop-session"));
const enabled = () => typeof window !== "undefined" && !!window.labvizDesktopTransport?.session;
const keepsDrafts = () => enabled() && window.labvizDesktopTransport!.session!.runningDraft === true;
export function desktopDraftBase(key: string) { return pending.get(key)?.base; }
export function desktopDraftValue(key: string) { return pending.get(key)?.value; }

/** Its content was used, so no later screen may bring it back. */
export function forgetDesktopDraft(key: string) { records.delete(key); pending.delete(key); keepSoon(); }

/**
 * The project went on from one revision to another by the user's own step. A draft that waits for
 * a screen not open now goes along, and so does one of an open screen that is busy: a snapshot
 * with some drafts on the revision before would be a conflict when it is opened.
 */
export function moveDesktopDrafts(projectId: string, from: string | null, to: string | null) {
  const moved = (key: string, entry: Entry) => entry.projectId === projectId && !issues.has(key) && "research" in entry.base && entry.base.research === from
    ? { ...entry, base: { ...entry.base, research: to } } : null;
  for (const [key, entry] of pending) {
    const next = moved(key, entry);
    if (next) pending.set(key, next);
  }
  for (const [key, record] of records) {
    const next = moved(key, record.entry);
    if (next) records.set(key, { ...record, entry: next });
  }
}

// What a deleted project had, in memory only: a stored draft would outlive the project and then
// stand in the way of every pause.
const setAside = new Map<string, Map<string, Entry>>();
const draftsOf = (projectId: string) => new Map([
  ...[...records].map(([key, { entry }]) => [key, entry] as const), ...pending,
].filter(([, entry]) => entry.projectId === projectId));

/** Whether a screen of the project holds something that is not saved. */
export const hasUnsavedDrafts = (projectId: string) => [...draftsOf(projectId).values()].some((entry) => !settledEntry(entry));

/** The project was deleted and can be restored. */
export function setAsideDesktopProject(projectId: string) {
  const drafts = draftsOf(projectId);
  forgetDesktopProject(projectId);
  if (drafts.size) setAside.set(projectId, drafts);
}

/** The project was restored. */
export function takeBackDesktopProject(projectId: string) {
  for (const [key, entry] of setAside.get(projectId) ?? []) pending.set(key, entry);
  setAside.delete(projectId);
  notify(); keepSoon();
}

/** The project was removed for good. */
export function forgetDesktopProject(projectId: string) {
  setAside.delete(projectId);
  for (const key of new Set([...records.keys(), ...pending.keys()])) {
    if (records.get(key)?.entry.projectId === projectId || pending.get(key)?.projectId === projectId) {
      records.delete(key); pending.delete(key); conditions.delete(key); issues.delete(key);
    }
  }
  notify(); keepSoon();
}

/** What the desktop program answered; the code is there for what the page words itself. */
class TransportError extends Error {
  constructor(message: string, readonly code?: string) { super(message); }
}

async function transport(path: string, body?: BodyInit, binary = false) {
  const bridge = window.labvizDesktopTransport!;
  const response = await fetch(new URL(path, bridge.url), {
    method: body === undefined ? "GET" : "POST", body,
    headers: { "X-LabViz-Desktop": bridge.token, ...(binary ? { "Content-Type": "application/octet-stream" } : { "Content-Type": "application/json" }) },
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) {
    const value = await response.json().catch(() => ({}));
    throw new TransportError(value.message || "Desktop draft storage is unavailable. Keep this workspace open.", value.code);
  }
  return response;
}

/** The files in a draft; throws for what a checkpoint cannot hold. */
function filesIn(value: unknown, found = new Set<File>()) {
  if (value instanceof File) found.add(value);
  else if (Array.isArray(value)) for (const item of value) filesIn(item, found);
  else if (value && typeof value === "object") {
    if (Object.getPrototypeOf(value) !== Object.prototype) throw new Error("An unsaved object cannot be checkpointed. Keep the workspace open.");
    for (const item of Object.values(value)) filesIn(item, found);
  }
  else if (["function", "symbol", "bigint"].includes(typeof value)) throw new Error("Unsupported desktop draft value");
  return found;
}

/** A screen says in its draft with `unsaved` whether something in it is not saved. Those from before 2.7 do not. */
const settledEntry = (entry: Entry) => (entry.value as { unsaved?: boolean } | null)?.unsaved === false;
/** A project that was left with nothing unsaved needs its drafts for undo only, so those of the last few are enough. */
const SETTLED_KEPT = 3;

function letGoOfSettled() {
  const left = new Map<string, string[]>();
  for (const [key, { projectId }] of pending) if (projectId) left.set(projectId, [...left.get(projectId) ?? [], key]);
  for (const { entry } of records.values()) if (entry.projectId) left.delete(entry.projectId);
  // A draft that does not say so, as those from before 2.7, may hold unsaved work.
  const settled = [...left.values()].filter((keys) => keys.every((key) => !issues.has(key) && settledEntry(pending.get(key)!)));
  const recent = settled.slice(-SETTLED_KEPT);
  for (const keys of settled) {
    // The project has its files already; here they would only take the room of others.
    if (!recent.includes(keys) || keys.some((key) => filesIn(pending.get(key)!.value).size)) for (const key of keys) pending.delete(key);
  }
}

/** The snapshot of now as text. The files go to the desktop program first, those in `stored` only once. */
async function snapshotText(checkpointId: string, stored: Map<File, unknown> | WeakMap<File, unknown>) {
  letGoOfSettled();
  const snapshot: Snapshot = {
    format: "labviz-desktop-checkpoint-v1", profileId: window.labvizDesktop!.profileId,
    route: window.location.pathname + window.location.search, checkpointId,
    // The draft of a conflict stays until the user settles it.
    entries: Object.fromEntries([...[...records].map(([key, record]) => [key, record.entry] as const), ...pending]),
  };
  for (const file of filesIn(snapshot.entries)) {
    if (stored.has(file)) continue;
    const { id } = await (await transport("/session/files", file, true)).json();
    stored.set(file, { __labvizFile: id, size: file.size, name: file.name, type: file.type, lastModified: file.lastModified });
  }
  return JSON.stringify(snapshot, (_, value) => value === undefined ? null : value instanceof File ? stored.get(value) : value);
}

// A program that ends without a word loses what was not on the disk. So the draft is kept while the
// person works, soon after the first change and not only when they pause. A large draft is written
// less often, so that writing takes a fifth of the time at most.
const KEEP_DELAY = 250;
const RETRY_DELAY = 1000;
const RETRY_LIMIT = 30000;
let keepTimer: ReturnType<typeof setTimeout> | undefined;
let keeping: Promise<void> | null = null;
let keepDelay = KEEP_DELAY;
let keptText = "";
let keptFiles = new WeakMap<File, unknown>();
/** Why the last try failed; null when the draft is kept. */
let keepFailure: { code?: string } | null = null;
/** The stored draft could not be read here. Its original stays until the user lets go of it. */
let unread = false;

function keepSoon() {
  if (keepTimer !== undefined || !keepsDrafts()) return;
  keepTimer = setTimeout(() => {
    keepTimer = undefined;
    // A pause captures the same draft itself, and calls again when it fails.
    if (rootReady && !unread && !capturing && !keeping) keeping = keepNow().finally(() => { keeping = null; });
    else if (keeping) keepSoon();
  }, keepDelay);
}

async function keepNow() {
  const started = performance.now();
  try {
    const text = await snapshotText("draft", keptFiles);
    if (text !== keptText) {
      await transport("/session/draft", text);
      keptText = text;
    }
    keepDelay = Math.max(KEEP_DELAY, 4 * (performance.now() - started));
    if (keepFailure) { keepFailure = null; notify(); }
  } catch (error) {
    // The program may have let go of a file that is in use again.
    keptFiles = new WeakMap();
    keepDelay = keepFailure ? Math.min(RETRY_LIMIT, 2 * keepDelay) : RETRY_DELAY;
    keepFailure = { code: error instanceof TransportError ? error.code : undefined };
    notify(); keepSoon();
  }
}

/** Whether two renders of an editor hold the same draft: their parts are the same objects. */
function sameEntry(a: Entry | undefined, b: Entry) {
  const same = (one: unknown, other: unknown) => {
    const left = one as Record<string, unknown>, right = other as Record<string, unknown>;
    const keys = Object.keys(right);
    return keys.length === Object.keys(left).length && keys.every((key) => Object.is(left[key], right[key]));
  };
  return a !== undefined && a.projectId === b.projectId && same(a.base, b.base) && same(a.value, b.value);
}

function remember(key: string, record: { entry: Entry; ready: boolean; busy: boolean }) {
  const changed = !sameEntry(records.get(key)?.entry, record.entry);
  records.set(key, record);
  if (changed) keepSoon();
}

async function decode(value: unknown): Promise<unknown> {
  if (Array.isArray(value)) return Promise.all(value.map(decode));
  if (value && typeof value === "object") {
    const node = value as Record<string, unknown>;
    if (typeof node.__labvizFile === "string") {
      const data = await (await transport("/session/files/" + node.__labvizFile)).arrayBuffer();
      const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))].map(n => n.toString(16).padStart(2, "0")).join("");
      if (hash !== node.__labvizFile || data.byteLength !== node.size) throw new Error("A staged source file differs from its checkpoint. The original was retained.");
      return new File([data], String(node.name), { type: String(node.type), lastModified: Number(node.lastModified) });
    }
    return Object.fromEntries(await Promise.all(Object.entries(node).map(async ([key, item]) => [key, await decode(item)])));
  }
  return value;
}

/** Register editable state only. Reload result caches and never restore preview tokens. */
export function useDesktopDraft<T>(key: string, projectId: string | null, base: Base, value: T, restore: (draft: T) => void, ready = true, busy = false) {
  const restored = useRef<string | null>(null);
  useEffect(() => () => {
    conditions.delete(key);
    if (key.endsWith(":new")) { records.delete(key); pending.delete(key); }
    else {
      // A route change unmounts the editor, not its unsaved workspace. Keep
      // an existing conflict pending until the user resolves it explicitly.
      const current = records.get(key);
      if (current && !pending.has(key)) pending.set(key, current.entry);
      records.delete(key);
    }
  }, [key]);
  useEffect(() => {
    if (!enabled()) return;
    conditions.set(key, { ready, busy });
    const saved = pending.get(key);
    if (saved && ready && restored.current !== key) {
      restored.current = key;
      if (saved.projectId !== projectId || Object.keys(saved.base).length !== Object.keys(base).length || Object.entries(saved.base).some(([scope, revision]) => base[scope as keyof Base] !== revision)) {
        remember(key, { entry: { version: 1, projectId, base, value }, ready, busy });
        // Its screen was left while its own save was under way: nothing in it is lost.
        if (settledEntry(saved)) { pending.delete(key); notify(); return; }
        issues.set(key, "A saved revision changed or the project is unavailable. The previous draft is retained; it has not been applied. Until you choose, new edits are not kept as a draft: save them.");
        notify();
        return;
      }
      pending.delete(key);
      issues.delete(key);
      remember(key, { entry: saved, ready, busy });
      restoringUntil = Date.now() + 250;
      restore(saved.value as T);
      notify();
      return;
    }
    if (saved) return;
    if (!ready) return;
    remember(key, { entry: { version: 1, projectId, base, value }, ready, busy });
  });
}

function clientActivity() {
  return { ready: rootReady && Date.now() > restoringUntil && issues.size === 0,
    busy: capturing || [...conditions.values()].some(record => record.busy || !record.ready),
    pendingRequests: window.labvizDesktopPending?.() ?? 0 };
}

async function checkpoint(identifier: string) {
  if (capturing) return;
  capturing = true;
  try {
    if (!rootReady || issues.size || Date.now() < restoringUntil || [...conditions.values()].some(record => record.busy || !record.ready) || (window.labvizDesktopPending?.() ?? 0)) throw new Error("The editor is still busy. Its state and services were retained.");
    await window.labvizDesktopFlushPreferences?.();
    // An older draft on its way must not arrive after this one.
    await keeping;
    const result = await (await transport("/session/checkpoint", await snapshotText(identifier, new Map()))).json();
    if (result.checkpointId !== identifier || result.saved !== true) throw new Error("Draft storage did not acknowledge this checkpoint.");
  } catch (error) {
    const code = error instanceof TransportError ? error.code : undefined;
    await transport("/session/checkpoint-error", JSON.stringify({ checkpointId: identifier, message: String(error), code })).catch(() => {});
  } finally {
    capturing = false;
    keepSoon();
  }
}

/** The user goes on from what is saved instead of the draft that was held back. */
function letGo(key: string) {
  if (key === "checkpoint") { pending.clear(); unread = false; }
  else pending.delete(key);
  issues.delete(key);
  keepSoon();
}

export function DesktopSession({ children, localRuntime = false }: { children: ReactNode; localRuntime?: boolean }) {
  const zh = useLocale().startsWith('zh');
  const [ready, setReady] = useState(!localRuntime);
  const [messages, setMessages] = useState<[string, string][]>([]);
  const [notice, setNotice] = useState<{ text: string; code: string | null } | null>(null);
  const [failure, setFailure] = useState<{ code?: string } | null>(null);
  useEffect(() => {
    let disposed = false;
    const sync = () => { setMessages([...issues]); setFailure(keepFailure); };
    window.addEventListener("labviz:desktop-session", sync);
    async function initialize() {
      if (!enabled()) { setReady(true); return; }
      const profile = window.labvizDesktop!.profileId;
      try {
        if (activeProfile !== profile) {
          records.clear(); pending.clear(); conditions.clear(); issues.clear(); setAside.clear();
          restoringUntil = 0;
          activeProfile = profile; loadedProfile = null;
          keptText = ""; keepFailure = null; keepDelay = KEEP_DELAY; unread = false;
        }
        // What the page was given at the start of the program is old when it is opened again.
        const session: Stored = loadedProfile === profile ? { initial: null, warning: null }
          : keepsDrafts() ? await (await transport("/session/state")).json()
          : window.labvizDesktopTransport!.session!;
        if (disposed) return;
        if (session.warning) issues.set("checkpoint", session.warning);
        if (session.initial) {
          if (session.initial.profileId !== profile || session.initial.format !== "labviz-desktop-checkpoint-v1") throw new Error("Desktop checkpoint identity differs");
          const entries = await decode(session.initial.entries) as Record<string, Entry>;
          if (disposed) return;
          for (const [key, entry] of Object.entries(entries)) pending.set(key, entry);
          // An unsubmitted import needs its File objects before the upload hook mounts.
          const fresh = entries["workspace:new"];
          if (fresh && fresh.projectId === null && window.location.pathname === "/workspace/new") {
            const draft = fresh.value as Partial<ReturnType<typeof useWorkspaceStore.getState>>;
            useWorkspaceStore.setState(draft);
          }
        }
        loadedProfile = profile;
      } catch (error) { unread = true; issues.set("checkpoint", String(error)); }
      if (!disposed) { rootReady = true; setReady(true); sync(); }
    }
    void initialize();
    window.labvizDesktopCheckpoint = checkpoint;
    const timer = window.setInterval(() => {
      if (!enabled() || !rootReady) return;
      void transport("/session/activity", JSON.stringify(clientActivity())).then(r => r.json()).then(value => { if (!disposed) setNotice(value.error ? { text: value.error, code: value.code ?? null } : null); }).catch(() => {});
    }, 750);
    return () => { disposed = true; rootReady = false; clearInterval(timer); window.removeEventListener("labviz:desktop-session", sync); delete window.labvizDesktopCheckpoint; };
  }, []);
  async function continueSavedState(key: string) {
    letGo(key);
    await transport("/session/acknowledge-warning", "{}");
    setMessages([...issues]);
  }
  return <>
    {messages.length > 0 && <Stack spacing={1} sx={{ p: 2 }} data-testid="desktop-recovery-warning">
      {messages.map(([key, message]) => <Alert key={key} severity="warning" action={<Button onClick={() => void continueSavedState(key)}>{zh ? '使用已保存内容' : 'Use current saved state'}</Button>}>{zh ? key === 'checkpoint' ? '上次草稿暂时无法恢复，原文件已保留。请确认后再使用已保存内容。' : '项目版本已经变化，草稿已保留，尚未自动应用。在你选择之前，新的修改不会保留为草稿，请及时保存。' : message}</Alert>)}
    </Stack>}
    {failure && <Alert severity="warning" data-testid="desktop-draft-warning">{failure.code === 'storage-full'
      ? zh ? '磁盘空间已满，最近的修改尚未保留为草稿。请腾出空间，LabViz 会自动重试。' : 'There is no room left on the disk, so your latest changes are not kept as a draft. Free some space; LabViz tries again by itself.'
      : zh ? '最近的修改尚未保留为草稿，LabViz 会自动重试。关闭前请先保存。' : 'Your latest changes are not kept as a draft yet. LabViz tries again by itself; save before you close it.'}</Alert>}
    {notice && !failure && <Alert severity="warning" data-testid="desktop-suspend-warning">{notice.code === 'storage-full'
      ? zh ? '磁盘空间已满，无法暂停。窗口和后台服务会继续保留，请腾出空间后再试。' : 'There is no room left on the disk, so LabViz cannot pause. The window and its services stay; free some space and try again.'
      : zh ? '当前尚不能安全暂停，窗口和后台服务会继续保留。请检查后再试。' : notice.text}</Alert>}
    {ready ? children : <Box sx={{ p: 4 }}><Typography>Restoring local workspace… / 正在恢复本地工作区…</Typography></Box>}
  </>;
}
