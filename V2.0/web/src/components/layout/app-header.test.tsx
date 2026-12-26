// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";

import { labvizApi } from "@/lib/api/labviz-api";
import en from "@/messages/en.json";
import { AppHeader } from "./app-header";

vi.mock("next/navigation", () => ({ usePathname: () => "/workspace/one", useRouter: () => ({ refresh() {} }) }));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root, container: HTMLDivElement;

async function show(bar: ReactNode) {
  vi.spyOn(labvizApi, "getAuthState").mockResolvedValue({ authenticated: true, user: { id: "local-profile", email: "" } } as never);
  container = document.body.appendChild(document.createElement("div"));
  root = createRoot(container);
  await act(async () => root.render(<QueryClientProvider client={new QueryClient()}><NextIntlClientProvider locale="en" messages={en} timeZone="UTC">{bar}</NextIntlClientProvider></QueryClientProvider>));
}
const items = async () => {
  await act(async () => container.querySelector<HTMLElement>(`button[aria-label="${en.app.menu}"]`)!.click());
  return Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]'));
};

afterEach(async () => { await act(async () => root.unmount()); container.remove(); vi.restoreAllMocks(); });

it("gives a screen the place of the page links and keeps language, theme and pages in the menu", async () => {
  const back = vi.fn();
  await show(<AppHeader menu={[{ label: "Back to quick plot", onClick: back }]}><p>Tumour volume</p></AppHeader>);
  expect(container.querySelector("header")!.textContent).toContain("Tumour volume");
  expect(container.querySelector("nav")).toBeNull();
  const found = await items();
  expect(found.map((item) => item.textContent)).toEqual(["Back to quick plot", en.app.switchToDarkTheme, "中文", en.app.history, en.app.help, en.app.navAbout, en.app.settings]);
  await act(async () => found[0]!.click());
  expect(back).toHaveBeenCalledOnce();
});

it("shows the page links, language and theme where a screen has no controls", async () => {
  await show(<AppHeader />);
  expect(container.querySelector("nav")!.textContent).toContain(en.app.navProjects);
  expect(container.querySelector(`button[aria-label="${en.app.switchToDarkTheme}"]`)).not.toBeNull();
  expect((await items()).map((item) => item.textContent)).toEqual([en.app.history, en.app.help, en.app.navAbout, en.app.settings]);
});
