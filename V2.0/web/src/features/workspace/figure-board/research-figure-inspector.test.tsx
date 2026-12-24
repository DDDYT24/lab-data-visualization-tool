// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

import type { FigureInteraction } from "@/domain/research-figure-board";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { ResearchFigureInspector } from "./research-figure-inspector";

vi.mock("next-intl", () => ({ useLocale: () => "en" }));
vi.mock("@/lib/use-refusal-text", () => ({ useRefusalText: () => String }));
vi.mock("@/components/layout/desktop-session", () => ({ useDesktopDraft: () => {} }));
vi.mock("@/features/workspace/shared/desktop-pdf-preview", () => ({ DesktopPdfPreview: () => null }));
vi.mock("@/features/workspace/shared/tiff-download", () => ({ TiffDownload: () => null }));
vi.mock("@/features/workspace/shared/figure-preflight-panel", () => ({ FigurePreflightPanel: () => <p>Report ready</p> }));
vi.mock("@/lib/api/research-figure-api", () => ({
  researchFigureApi: { artifact: () => "", interaction: vi.fn(), preflight: vi.fn() },
}));

it("starts automatic preflight after the initial view and a quiet selection interval", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const data: FigureInteraction = {
    marks: [], rows: [{ id: "row-1", panel: "A", sampleId: null, sampleLabel: "First sample",
      value: 1, unit: "mV", lineage: [] }],
    totalRows: 1, offset: 0, sampled: false, selectedKind: null, selectedInputs: 0,
  };
  let finishInitial!: (value: FigureInteraction) => void;
  vi.mocked(researchFigureApi.interaction)
    .mockImplementationOnce(() => new Promise(resolve => { finishInitial = resolve; }))
    .mockResolvedValue({ ...data, selectedKind: "row", selectedInputs: 1 });
  vi.mocked(researchFigureApi.preflight).mockResolvedValue({
    findings: [], warningCount: 0, noteCount: 0, widthMm: 89, heightMm: 70, unavailablePanels: [],
  });
  const client = new QueryClient();
  const element = document.body.appendChild(document.createElement("div"));
  const root = createRoot(element);
  const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
  try {
    await act(async () => root.render(<QueryClientProvider client={client}>
      <ResearchFigureInspector projectId="p" boardId="b" />
    </QueryClientProvider>));
    await advance(2000);
    expect(researchFigureApi.preflight).not.toHaveBeenCalled();
    await act(async () => finishInitial(data));
    await advance(800);
    const row = element.querySelector<HTMLButtonElement>("tbody button")!;
    await act(async () => row.click());
    expect(researchFigureApi.interaction).toHaveBeenCalledTimes(2);
    await advance(999);
    expect(researchFigureApi.preflight).not.toHaveBeenCalled();
    await advance(1);
    expect(researchFigureApi.preflight).toHaveBeenCalledOnce();
    await advance(25);
    expect(element.textContent).toContain("Report ready");
  } finally {
    await act(async () => root.unmount());
    client.clear();
    element.remove();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  }
});

it("draws nothing over a saved figure until a mark is selected", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const mark = { panel: "A", kind: "aggregate", label: "Treated: Alive", cx: 0.5, cy: 0.5, inputCount: 12 };
  vi.mocked(researchFigureApi.interaction).mockReset().mockResolvedValue({
    marks: [{ ...mark, id: "A:0", highlighted: false }, { ...mark, id: "A:1", cx: 0.7, highlighted: true }],
    rows: [], totalRows: 0, offset: 0, sampled: false, selectedKind: null, selectedInputs: 0,
  });
  const element = document.body.appendChild(document.createElement("div"));
  const root = createRoot(element);
  try {
    await act(async () => root.render(<QueryClientProvider client={new QueryClient()}>
      <ResearchFigureInspector projectId="p" boardId="b" />
    </QueryClientProvider>));
    const targets = [...element.querySelectorAll("circle[role=button]")];
    expect(targets).toHaveLength(2);
    for (const target of targets) {
      expect(target.getAttribute("fill")).toBe("transparent");
      expect(target.getAttribute("stroke") ?? "none").toMatch(/^(none|transparent)$/);
    }
    expect(element.querySelectorAll("circle[aria-hidden=true]")).toHaveLength(1);
  } finally {
    await act(async () => root.unmount());
    element.remove();
    vi.unstubAllGlobals();
  }
});
