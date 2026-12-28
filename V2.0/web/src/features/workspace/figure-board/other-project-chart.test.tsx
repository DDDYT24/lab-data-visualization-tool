// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { expect, it, vi } from "vitest";
import en from "@/messages/en.json";
import { labvizApi } from "@/lib/api/labviz-api";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { OtherProjectChart } from "./other-project-chart";

const project = (id: string, title: string, updatedAt: string) => ({ id, title, updatedAt }) as Awaited<ReturnType<typeof labvizApi.listProjects>>["projects"][number];

it("names the other projects, newest first, and brings the chosen chart over once", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.spyOn(labvizApi, "listProjects").mockResolvedValue({ projects: [
    project("own", "This one", "2026-12-28T10:00:00Z"), project("old", "Old batch", "2026-12-01T10:00:00Z"), project("new", "Liver", "2026-12-27T10:00:00Z"),
  ] } as Awaited<ReturnType<typeof labvizApi.listProjects>>);
  const sources = vi.spyOn(researchFigureApi, "sources").mockImplementation(async (id) => ({ later: 0, charts: [
    { id: `${id}-chart`, revisionId: "r", createdAt: "2026-12-27T10:00:00Z", legacy: false, spec: { kind: "violin", title: `Chart of ${id}` } },
  ] }));
  let finish: (made: { id: string }) => void = () => {};
  const bring = vi.spyOn(researchFigureApi, "bring").mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
  const brought = vi.fn(async () => {});
  const root = createRoot(document.body.appendChild(document.createElement("div")));
  const wait = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
  const buttons = () => [...document.querySelectorAll<HTMLButtonElement>("[role=dialog] button")];
  const button = (name: string) => buttons().find((item) => (item.getAttribute("aria-label") ?? item.textContent) === name)!;
  await act(async () => root.render(<QueryClientProvider client={new QueryClient()}><NextIntlClientProvider locale="en" messages={en}>
    <OtherProjectChart projectId="own" nameOf={({ spec }) => spec.title} onBrought={brought} onClose={() => {}} />
  </NextIntlClientProvider></QueryClientProvider>));
  await wait(); await wait();
  expect(buttons().filter((item) => item.hasAttribute("aria-pressed")).map((item) => item.textContent)).toEqual(["Liver", "Old batch"]);
  expect(button("Chart of new")).toBeTruthy();
  await act(async () => button("Old batch").click());
  await wait();
  expect(sources).toHaveBeenLastCalledWith("old");
  await act(async () => button("Chart of old").click());
  // Nothing else can be pressed while it is copied.
  expect(buttons().every((item) => item.disabled)).toBe(true);
  await act(async () => finish({ id: "copy" }));
  expect(bring).toHaveBeenCalledExactlyOnceWith("own", "old", "old-chart");
  expect(brought).toHaveBeenCalledExactlyOnceWith("copy");
  await act(async () => root.unmount());
});
