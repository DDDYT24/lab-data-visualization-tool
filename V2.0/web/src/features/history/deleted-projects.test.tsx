// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";

import { labvizApi } from "@/lib/api/labviz-api";
import zh from "@/messages/zh.json";
import { DeletedProjects, DeletedProjectsLink } from "./deleted-projects";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root, container: HTMLDivElement;
afterEach(async () => { await act(async () => root.unmount()); container.remove(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

async function render(titles: string[]) {
  const projects = titles.map((title) => ({ id: title, title, purgeAfter: new Date(Date.now() + 86_400_000).toISOString() }));
  vi.spyOn(labvizApi, "listDeletedProjects").mockResolvedValue({ apiVersion: "v1", projects } as never);
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  await act(async () => root.render(<QueryClientProvider client={new QueryClient()}>
    <NextIntlClientProvider locale="zh" messages={zh} timeZone="UTC"><DeletedProjectsLink /><main /><DeletedProjects /></NextIntlClientProvider>
  </QueryClientProvider>));
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
}

it("leads from the top of the list to the projects that can still be restored", async () => {
  vi.stubGlobal("matchMedia", () => ({ matches: true }));
  const scroll = Element.prototype.scrollIntoView = vi.fn();
  await render(["One", "Two"]);
  const link = container.querySelector("button")!;
  expect(link.textContent).toBe("最近删除（2）");
  await act(async () => link.click());
  expect(scroll).toHaveBeenCalledWith({ block: "start", behavior: "auto" });
  expect(document.activeElement).toBe(container.querySelector('[data-testid="deleted-projects"]'));
});

it("shows neither the way nor the list where nothing was deleted", async () => {
  await render([]);
  expect(container.textContent).toBe("");
});
