// @vitest-environment jsdom
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { saveBlob } from "@/features/workspace/shared/tiff-download";
import en from "@/messages/en.json";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { copyImage } from "@/lib/copy-image";
import { CopyFigure, type FigureSource } from "./copy-figure";

vi.mock("@/lib/copy-image", () => ({ copyImage: vi.fn() }));
vi.mock("@/features/workspace/shared/tiff-download", () => ({ saveBlob: vi.fn() }));

const picture = new Blob(["png"], { type: "image/png" });
let root: Root, host: HTMLElement;
const shown = (source: FigureSource | null, away: boolean) => <NextIntlClientProvider locale="en" messages={en}><CopyFigure projectId="p" source={source} away={away} /></NextIntlClientProvider>;
const render = (source: FigureSource | null, away = false) => act(async () => root.render(shown(source, away)));
const named = (name: string) => [...host.querySelectorAll("button")].find((item) => item.textContent === name)!;
const button = () => named("Copy figure");
const click = (item: HTMLElement) => act(async () => item.click());

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  vi.spyOn(researchChartApi, "draftPicture").mockResolvedValue(picture);
  vi.spyOn(researchChartApi, "picture").mockResolvedValue(picture);
  vi.spyOn(researchChartApi, "cancelDraft").mockResolvedValue({ status: "cancelled" } as never);
  vi.mocked(copyImage).mockImplementation(async (promise) => { await promise; return true; });
});
afterEach(async () => { await act(async () => root.unmount()); host.remove(); vi.restoreAllMocks(); vi.clearAllMocks(); vi.unstubAllGlobals(); });

it("copies the draft on the screen and says so in place", async () => {
  let taken!: (copied: boolean) => void;
  vi.mocked(copyImage).mockReturnValue(new Promise((resolve) => { taken = resolve; }));
  await render({ draft: "{\"spec\":{}}" });
  await click(button());
  expect(button().getAttribute("aria-busy")).toBe("true");
  // One click, one picture.
  await click(button());
  expect(vi.mocked(researchChartApi.draftPicture).mock.calls).toEqual([["p", expect.any(String), 1, "{\"spec\":{}}"]]);
  await act(async () => taken(true));
  expect(host.querySelector('[role="status"]')!.textContent).toBe("Figure copied");
  expect(researchChartApi.picture).not.toHaveBeenCalled();
});

it("copies the stored picture of a saved chart, and nothing while there is no figure", async () => {
  await render({ chart: "c1" });
  await click(button());
  expect(researchChartApi.picture).toHaveBeenCalledWith("p", "c1");
  expect(researchChartApi.draftPicture).not.toHaveBeenCalled();
  await render(null);
  expect(button().disabled).toBe(true);
});

it("offers the same picture as a file when the clipboard refuses it", async () => {
  vi.mocked(copyImage).mockResolvedValue(false);
  await render({ draft: "{}" });
  await click(button());
  await click(named("Download PNG"));
  expect(saveBlob).toHaveBeenCalledWith(picture, "figure.png");
  expect(host.querySelector('[role="alert"]')).toBeNull();
});

it("gives the reason when the figure cannot be drawn", async () => {
  vi.mocked(researchChartApi.draftPicture).mockRejectedValue(new LabVizApiError("x", 429, "research-busy", {}));
  await render({ draft: "{}" });
  await click(button());
  expect(host.querySelector('[role="alert"]')!.textContent).toContain("The figure was not copied: Research processing is busy.");
});

it("finishes a copy while another tab is shown, and says when it fails there", async () => {
  let fail!: (cause: unknown) => void;
  vi.mocked(researchChartApi.draftPicture).mockReturnValue(new Promise((_, reject) => { fail = reject; }));
  await render({ draft: "{}" });
  await click(button());
  await render(null, true);
  expect(button()).toBeUndefined();
  expect(researchChartApi.cancelDraft).not.toHaveBeenCalled();
  await act(async () => fail(new LabVizApiError("x", 429, "research-busy", {})));
  expect(host.querySelector('[role="alert"]')!.textContent).toContain("The figure was not copied: ");
});

it("ends the drawing on the server when the screen is left", async () => {
  vi.mocked(copyImage).mockReturnValue(new Promise(() => {}));
  await render({ draft: "{}" });
  await click(button());
  await act(async () => root.unmount());
  expect(vi.mocked(researchChartApi.cancelDraft).mock.calls[0]!.slice(1)).toEqual([expect.any(String), 1]);
});
