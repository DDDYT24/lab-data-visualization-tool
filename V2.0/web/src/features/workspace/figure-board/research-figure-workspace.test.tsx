// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import type { RenderPlan } from "@/domain/render-plan";
import { DesktopSession } from "@/components/layout/desktop-session";
import { WithBar } from "@/features/workspace/shared/bar-fixture";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { ResearchFigureWorkspace } from "./research-figure-workspace";

vi.mock("next-intl", () => ({ useLocale: () => "en", useTranslations: () => (key: string) => key }));
vi.mock("@/lib/api/research-chart-api", () => ({ researchChartApi: { plan: vi.fn(), artifact: vi.fn(() => "") } }));
vi.mock("@/lib/api/research-figure-api", () => ({ researchFigureApi: { list: vi.fn(), get: vi.fn(), sources: vi.fn(), retry: vi.fn(), save: vi.fn(), redraw: vi.fn(),
  // A draft is asked for after a pause, which a slow computer reaches within a test.
  draft: vi.fn(() => new Promise(() => undefined)) } }));
vi.mock("./research-figure-inspector", () => ({ ResearchFigureInspector: () => null }));
vi.mock("./research-figure-panel-editor", () => ({
  ResearchFigurePanelEditor: ({ axes }: { axes: RenderPlan["panels"][number]["axes"] | null }) => <div>{axes?.x.title}</div>,
}));

it("loads the chart axes when the appearance tab opens and reuses them", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", vi.fn(() => ({
    matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })));
  const spec = { schemaVersion: 1, axisMode: "independent", title: "Saved figure", panelChartIds: ["chart"] } as const;
  const board = { id: "board", createdAt: "2026-12-28T09:00:00+00:00", spec: { ...spec, panelChartIds: [...spec.panelChartIds] } };
  vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board], later: 0 });
  vi.mocked(researchFigureApi.get).mockResolvedValue({ ...board, composed: true, panels: [] });
  vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 0, charts: [
    { id: "chart", revisionId: "revision", createdAt: "2026-12-28T09:00:00+00:00", legacy: false, spec: { kind: "grouped_strip", title: "Raw" } },
  ] });
  const axis: RenderPlan["panels"][number]["axes"]["x"] = {
    scale: "linear", domain: [0, 1], ticks: [], title: "Frozen axis", niceRule: null, grid: false,
  };
  vi.mocked(researchChartApi.plan).mockResolvedValue({
    schemaVersion: 1, contract: "render-plan-v1", planHash: "hash", disclosures: [],
    source: { kind: "grouped_strip", resultSha256: "result", algorithmVersion: "v1" },
    geometry: { contract: "chart-render-v2", axis: "linear", jitter: null, density: null, histogram: null, quantile: null, decimation: null },
    rendering: { pointRendering: "auto", rasterizePoints: false },
    panels: [{ id: "A", title: "", axes: { x: axis, y: axis, y2: null, z: null }, marks: [], legend: [] }],
  });
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const select = (name: string) => act(async () => {
    const tab = container.querySelector<HTMLButtonElement>(`[role="tab"][aria-label="${name}"]`);
    expect(tab).not.toBeNull();
    tab!.click();
  });
  try {
    await act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project"
      currentRevision="revision" refreshKey={0} /></WithBar>));
    expect(container.textContent).toContain("Raw");
    expect(researchChartApi.plan).not.toHaveBeenCalled();
    await select("Panel appearance");
    expect(researchChartApi.plan).toHaveBeenCalledWith("project", "chart");
    expect(container.textContent).toContain("Frozen axis");
    await select("Panel data");
    await select("Panel appearance");
    expect(researchChartApi.plan).toHaveBeenCalledTimes(1);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it("keeps the undo steps of a figure when it is saved", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", vi.fn(() => ({
    matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })));
  const board = { id: "board", createdAt: "2026-12-28T09:00:00+00:00", composed: true, panels: [], artifactState: "ready" as const,
    spec: { schemaVersion: 1 as const, axisMode: "independent" as const, title: "", panelChartIds: ["chart"] } };
  vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board], later: 0 });
  vi.mocked(researchFigureApi.get).mockResolvedValue(board);
  vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 0, charts: [
    { id: "chart", revisionId: "r", createdAt: "2026-12-28T09:00:00+00:00", legacy: false, spec: { kind: "xy", title: "" } }] });
  vi.mocked(researchFigureApi.save).mockImplementation(async (_, spec) => ({ ...board, id: "next", spec }));
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const button = (name: string) => Array.from(container.querySelectorAll("button")).find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name);
  const click = (name: string) => act(async () => button(name)!.click());
  try {
    await act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project" currentRevision="r" refreshKey={0} /></WithBar>));
    await click("Hide figure grid");
    await click("Save new layout revision");
    expect(button("Save new layout revision")!.disabled).toBe(true);
    await click("undoStep");
    expect(button("Hide figure grid")).toBeDefined();
    expect(button("Save new layout revision")!.disabled).toBe(false);
    // Forward again, the draft is the saved figure.
    await click("redoStep");
    expect(button("Show figure grid")).toBeDefined();
    expect(button("Save new layout revision")!.disabled).toBe(true);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it("goes back to the layout that was open, which then is the saved one again", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", vi.fn(() => ({
    matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })));
  const board = (id: string) => ({ id, createdAt: "2026-12-28T09:00:00+00:00", composed: true, panels: [], artifactState: "ready" as const,
    spec: { schemaVersion: 1 as const, axisMode: "independent" as const, title: id, panelChartIds: ["chart"] } });
  vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board("first"), board("second")], later: 0 });
  vi.mocked(researchFigureApi.get).mockImplementation(async (_, id) => board(id));
  vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 0, charts: [
    { id: "chart", revisionId: "r", createdAt: "2026-12-28T09:00:00+00:00", legacy: false, spec: { kind: "xy", title: "" } }] });
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const click = (name: string) => act(async () => Array.from(container.querySelectorAll("button")).find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name)!.click());
  const shown = () => [container.querySelector('[data-testid="saved-figure-summary"]')!.textContent!.match(/first|second/)![0],
    container.querySelector('[data-testid="figure-save-state"]')!.textContent];
  try {
    await act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project" currentRevision="r" refreshKey={0} /></WithBar>));
    expect(shown()).toEqual(["first", "Saved locally"]);
    const select = Array.from(container.querySelectorAll<HTMLElement>('[role="combobox"]')).find((item) => document.getElementById(item.getAttribute("aria-labelledby")!.split(" ")[0]!)?.textContent === "Saved layouts")!;
    await act(async () => select.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
    await act(async () => Array.from(document.querySelectorAll<HTMLElement>('[role="option"]')).find((item) => item.textContent!.includes("second"))!.click());
    expect(shown()).toEqual(["second", "Saved locally"]);
    await click("undoStep");
    expect(shown()).toEqual(["first", "Saved locally"]);
    await click("redoStep");
    expect(shown()).toEqual(["second", "Saved locally"]);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it.each([[false, "new"], [true, "old"]])("shows a figure made from new data, but leaves no edited layout for it (edited: %s)", async (edited, expected) => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
  const board = (id: string, hour: number) => ({ id, createdAt: `2026-12-28T0${hour}:00:00+00:00`, composed: true, panels: [], artifactState: "ready" as const,
    spec: { schemaVersion: 1 as const, axisMode: "independent" as const, title: "Dose", panelChartIds: ["chart"] } });
  const old = board("old", 8), made = board("new", 9);
  vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [old], later: 0 });
  vi.mocked(researchFigureApi.get).mockImplementation(async (_, id) => id === "new" ? made : old);
  vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 0, charts: [
    { id: "chart", revisionId: "r", createdAt: old.createdAt, legacy: false, spec: { kind: "xy", title: "" } }] });
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  const show = (refreshKey: number) => act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project" currentRevision="r" refreshKey={refreshKey} /></WithBar>));
  const layouts = () => Array.from(container.querySelectorAll<HTMLElement>('[role="combobox"]')).find((item) => document.getElementById(item.getAttribute("aria-labelledby")!.split(" ")[0]!)?.textContent === "Saved layouts")!;
  try {
    await show(0);
    if (edited) {
      const title = container.querySelector<HTMLInputElement>('[data-figure-field="title"] input')!;
      await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(title, "Dose 2");
        title.dispatchEvent(new Event("input", { bubbles: true }));
      });
    }
    const before = layouts().textContent;
    vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [made, old], later: 0 });
    await show(1);
    expect(layouts().textContent !== before).toBe(expected === "new");
    if (!edited) {
      await act(async () => layouts().dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0 })));
      const names = Array.from(document.querySelectorAll('[role="option"]')).map((item) => item.textContent);
      expect(new Set(names).size).toBe(2);
      expect(names.every((name) => name!.startsWith("Dose · Dec 28, 2026"))).toBe(true);
    }
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it("opens a cancelled figure with a focused action that becomes Cancel generation after retry", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", vi.fn(() => ({
    matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn(),
  })));
  const board = { id: "board", createdAt: "2026-12-28T09:00:00+00:00", composed: false, panels: [],
    spec: { schemaVersion: 1 as const, axisMode: "independent" as const, title: "Saved figure", panelChartIds: ["chart"] } };
  vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board], later: 0 });
  vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 0, charts: [] });
  vi.mocked(researchFigureApi.get).mockResolvedValue({ ...board, artifactState: "failed", artifactRefusal: "job-cancelled" });
  vi.mocked(researchFigureApi.retry).mockResolvedValue({ ...board, artifactState: "queued" });
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  try {
    await act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project" currentRevision={null} refreshKey={0} /></WithBar>));
    const section = container.querySelector('[data-testid="figure-generation"]')!;
    const action = section.querySelector("button")!;
    expect(section.querySelector('[role="status"]')?.textContent).toBe("cancelled");
    expect(container.querySelector('[data-testid="figure-refused"]')).toBeNull();
    action.focus();
    await act(async () => action.click());
    expect(researchFigureApi.retry).toHaveBeenCalledWith("project", "board");
    expect(action.textContent).toBe("cancel");
    expect(document.activeElement).toBe(action);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.unstubAllGlobals();
  }
});

it.each([[{ model: "four_parameter_logistic" }, true], [null, false]] as const)(
  "offers the fit table setting only for a fitted chart (%o)", async (fit, offered) => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("matchMedia", vi.fn(() => ({
      matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn(),
    })));
    const board = { id: "board", createdAt: "2026-12-28T09:00:00+00:00", composed: true, panels: [],
      spec: { schemaVersion: 1 as const, axisMode: "independent" as const, title: "", panelChartIds: ["chart"] } };
    vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board], later: 0 });
    vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 0, charts: [
      { id: "chart", revisionId: "r", createdAt: "2026-12-28T09:00:00+00:00", legacy: false, spec: { kind: "xy", title: "", fit } }] });
    vi.mocked(researchFigureApi.get).mockResolvedValue({ ...board, artifactState: "ready" });
    const container = document.body.appendChild(document.createElement("div"));
    const root = createRoot(container);
    try {
      await act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project" currentRevision={null} refreshKey={0} /></WithBar>));
      expect(container.textContent).toContain("Figure font size");
      expect(container.textContent!.includes("fitTablePlaces.panel")).toBe(offered);
    } finally {
      await act(async () => root.unmount());
      container.remove();
      vi.unstubAllGlobals();
    }
  });

it.each([["contingency", "counts:1", false], ["survival", "survival:1", false], ["xy", "older", true]] as const)(
  "tells a saved %s panel apart from one of an earlier research revision", async (kind, revisionId, historical) => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    const board = { id: "board", createdAt: "2026-12-28T09:00:00+00:00", composed: true, panels: [],
      spec: { schemaVersion: 1 as const, axisMode: "independent" as const, title: "Saved figure", panelChartIds: ["chart"] } };
    vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board], later: 0 });
    vi.mocked(researchFigureApi.get).mockResolvedValue(board);
    vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 0, charts: [
      { id: "chart", revisionId, createdAt: "2026-12-28T09:00:00+00:00", legacy: kind !== "xy", spec: { kind, title: "Counts" } },
    ] });
    const container = document.body.appendChild(document.createElement("div"));
    const root = createRoot(container);
    try {
      await act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project" currentRevision="revision" refreshKey={0} /></WithBar>));
      expect(container.textContent!.includes("historical data revisions")).toBe(historical);
      expect(container.textContent!.includes("research revision:")).toBe(historical);
      expect(container.textContent).not.toContain("save to preview the figure");
    } finally {
      await act(async () => root.unmount());
      container.remove();
      vi.unstubAllGlobals();
    }
  });

it.each([["the applied data", false], ["a changed table, saved first", true]] as const)(
  "redraws a figure on %s as a draft that undo takes back, and names the panel that stays", async (_, changedTable) => {
    vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
    vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
    const spec = { schemaVersion: 1 as const, axisMode: "independent" as const, title: "Saved figure", panelChartIds: ["old", "other"] };
    const board = { id: "board", createdAt: "2026-12-28T09:00:00+00:00", composed: true, panels: [], spec };
    vi.mocked(researchFigureApi.save).mockClear();
    vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board], later: 0 });
    vi.mocked(researchFigureApi.get).mockResolvedValue(board);
    const chart = (id: string, revisionId: string, title: string) => ({ id, revisionId, createdAt: "2026-12-28T09:00:00+00:00", legacy: false, spec: { kind: "xy" as const, title } });
    const old = [chart("old", changedTable ? "now" : "before", "First"), chart("other", "elsewhere", "Second")];
    vi.mocked(researchFigureApi.sources).mockResolvedValueOnce({ later: 0, charts: old }).mockResolvedValue({ later: 0, charts: [...old, chart("new", "next", "First")] });
    vi.mocked(researchFigureApi.redraw).mockReset().mockResolvedValue({ figure: { ...spec, panelChartIds: ["new", "other"] },
      charts: { old: "new" }, redrawn: ["A"], kept: [{ panels: ["B"], title: "Second", refusal: null, redrawable: false }] });
    const saveData = vi.fn(async () => "next");
    const container = document.body.appendChild(document.createElement("div"));
    const root = createRoot(container);
    const button = (name: string) => Array.from(container.querySelectorAll("button")).find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name)!;
    try {
      await act(async () => root.render(<WithBar><ResearchFigureWorkspace projectId="project" currentRevision={changedTable ? "now" : "next"}
        saveData={changedTable ? saveData : undefined} refreshKey={0} /></WithBar>));
      await act(async () => button(changedTable ? "saveAndRedraw" : "redraw").click());
      expect(saveData).toHaveBeenCalledTimes(changedTable ? 1 : 0);
      expect(vi.mocked(researchFigureApi.redraw).mock.lastCall).toEqual(["project", expect.objectContaining({ panelChartIds: ["old", "other"] }), "next"]);
      expect(container.querySelector('[data-testid="figure-redrawn"]')!.textContent).toContain("redrawn");
      expect(container.querySelector('[data-testid="figure-redrawn"]')!.textContent).toContain("kept");
      expect(container.querySelector('[data-testid="figure-save-state"]')!.textContent).toBe("Unsaved layout");
      // Only a draft: saving is left to the user, and the step can be taken back.
      expect(researchFigureApi.save).not.toHaveBeenCalled();
      await act(async () => button("undoStep").click());
      expect(container.querySelector('[data-testid="figure-save-state"]')!.textContent).toBe("Saved locally");
      expect(container.querySelector('[data-testid="figure-redrawn"]')).toBeNull();
    } finally {
      await act(async () => root.unmount());
      container.remove();
      vi.unstubAllGlobals();
    }
  });

it.each([false, true])("opens its own figure where a later version's was open last (changed: %s)", async (unsaved) => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", vi.fn(() => ({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })));
  const spec = { schemaVersion: 1 as const, axisMode: "independent" as const, title: "Own figure", panelChartIds: ["chart"] };
  const board = { id: "own", createdAt: "2026-12-28T09:00:00+00:00", spec, composed: true, panels: [] };
  vi.mocked(researchFigureApi.list).mockResolvedValue({ boards: [board], later: 1 });
  vi.mocked(researchFigureApi.get).mockClear().mockResolvedValue(board);
  vi.mocked(researchFigureApi.sources).mockResolvedValue({ later: 2, charts: [
    { id: "chart", revisionId: "revision", createdAt: "2026-12-28T09:00:00+00:00", legacy: false, spec: { kind: "xy", title: "Raw" } },
  ] });
  // A profile's drafts are read once.
  const profileId = crypto.randomUUID();
  const initial = { format: "labviz-desktop-checkpoint-v1", profileId, route: "/", checkpointId: "one", entries: {
    "figure:project": { version: 1, projectId: "project", base: { research: "revision", figure: "later" }, value: { draft: {}, unsaved } },
  } };
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({})));
  Object.assign(window, { labvizDesktop: { profileId }, labvizDesktopTransport: { url: "http://127.0.0.1:1/", token: "test-only", session: { initial, warning: null } } });
  const container = document.body.appendChild(document.createElement("div"));
  const root = createRoot(container);
  try {
    await act(async () => root.render(<DesktopSession localRuntime><WithBar><ResearchFigureWorkspace projectId="project" currentRevision="revision" refreshKey={0} /></WithBar></DesktopSession>));
    await act(async () => { await new Promise((done) => setTimeout(done, 50)); });
    expect(vi.mocked(researchFigureApi.get).mock.calls.map(([, id]) => id)).toEqual(["own"]);
    expect(Array.from(container.querySelectorAll("input"), (field) => field.value)).toContain("Own figure");
    expect(container.querySelector('[data-testid="later-figures"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="later-charts"]')).not.toBeNull();
    // Edits of the other figure are kept until the user lets them go.
    expect(container.querySelector('[data-testid="desktop-recovery-warning"]')?.textContent ?? "").toContain(unsaved ? "Use current saved state" : "");
    expect(container.querySelector('[data-testid="desktop-recovery-warning"]') !== null).toBe(unsaved);
  } finally {
    await act(async () => root.unmount());
    container.remove();
    Reflect.deleteProperty(window, "labvizDesktop"); Reflect.deleteProperty(window, "labvizDesktopTransport");
    vi.unstubAllGlobals();
  }
});
