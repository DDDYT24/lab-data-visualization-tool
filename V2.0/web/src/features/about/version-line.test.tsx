// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NextIntlClientProvider } from "next-intl";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { AppHeader } from "@/components/layout/app-header";
import { SettingsScreen } from "@/features/settings/settings-screen";
import { labvizApi } from "@/lib/api/labviz-api";
import { APP_VERSION } from "@/lib/app-version";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { VersionLine } from "./version-line";

vi.mock("next/navigation", () => ({ usePathname: () => "/about", useRouter: () => ({ refresh() {} }) }));
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

const page = "https://github.com/DDDYT24/lab-data-visualization-tool/releases/tag/v2.10.0";
const newer = { outcome: "newer", version: "2.10.0", published: "2027-01-05", url: page };
const quiet = { version: APP_VERSION, automatic: false, checking: false, result: null as unknown };
let root: Root, host: HTMLElement;
let answers: Record<string, () => { status?: number; body: unknown }>;
let asked: { route: string; body: unknown; token: string | null }[];

beforeEach(() => {
  asked = [];
  answers = { "/updates": () => ({ body: quiet }) };
  vi.spyOn(labvizApi, "getAuthState").mockResolvedValue({ authenticated: true, user: { id: "local-profile", email: "" } } as never);
  vi.stubGlobal("fetch", vi.fn(async (url: URL, init: RequestInit) => {
    const { origin, pathname } = new URL(url);
    expect(origin).toBe("http://127.0.0.1:51234");
    asked.push({ route: pathname, body: init.body ? JSON.parse(String(init.body)) : undefined, token: new Headers(init.headers).get("X-LabViz-Desktop") });
    const { status = 200, body } = answers[pathname]();
    return Response.json(body, { status });
  }));
});
afterEach(async () => {
  await act(async () => root.unmount());
  document.body.replaceChildren();
  Reflect.deleteProperty(window, "labvizDesktopTransport");
  vi.restoreAllMocks(); vi.unstubAllGlobals();
});

const settle = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
async function show(screen: React.ReactNode, { desktop = true, locale = "en" } = {}) {
  if (desktop) Object.assign(window, { labvizDesktopTransport: { url: "http://127.0.0.1:51234/preferences", token: "test-only", updates: true } });
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
  await act(async () => root.render(<QueryClientProvider client={new QueryClient()}>
    <NextIntlClientProvider locale={locale} messages={locale === "zh" ? zh : en} timeZone="UTC">{screen}</NextIntlClientProvider>
  </QueryClientProvider>));
  await settle();
}
const press = async (name: string) => {
  await act(async () => Array.from(host.querySelectorAll("button")).find((button) => button.textContent === name)!.click());
  await settle();
};
const switched = () => host.querySelector<HTMLInputElement>(`input[aria-label="${en.settings.updatesTitle}"]`);

it("asks on the click only and links to the page of a newer version", async () => {
  await show(<VersionLine />);
  expect(host.textContent).toContain(`Version ${APP_VERSION}`);
  expect(asked.map(({ route }) => route)).toEqual(["/updates"]);
  answers["/updates/check"] = () => ({ body: { ...quiet, result: newer } });
  await press(en.about.checkForUpdates);
  expect(asked.at(-1)).toEqual({ route: "/updates/check", body: undefined, token: "test-only" });
  expect(host.querySelector('[role="alert"]')!.textContent).toContain("LabViz 2.10.0 is available, published January 5, 2027.");
  expect(host.querySelector("a")!.getAttribute("href")).toBe(page);
});

it("says that this is the newest, and in the reader's language why nobody answered", async () => {
  await show(<VersionLine />, { locale: "zh" });
  answers["/updates/check"] = () => ({ body: { ...quiet, result: { outcome: "current" } } });
  await press(zh.about.checkForUpdates);
  expect(host.querySelector('[role="alert"]')!.textContent).toBe(zh.about.upToDate);
  answers["/updates/check"] = () => ({ body: { ...quiet, result: { outcome: "failed", problem: { code: "update-unreachable", message: { en: "No.", zh: "无法连接。" } } } } });
  await press(zh.about.checkForUpdates);
  expect(host.querySelector('[role="alert"]')!.textContent).toBe("无法连接。");
});

it("offers no link that leads elsewhere", async () => {
  await show(<VersionLine />);
  answers["/updates/check"] = () => ({ body: { ...quiet, result: { ...newer, url: "https://github.com.evil.example/releases/tag/v2.10.0" } } });
  await press(en.about.checkForUpdates);
  expect(host.querySelector('[role="alert"]')!.textContent).toBe(en.about.updateFailed);
  expect(host.querySelector("a")).toBeNull();
});

it("has a link instead of the button outside the desktop program, and asks nobody", async () => {
  await show(<><VersionLine /><SettingsScreen /></>, { desktop: false });
  expect(host.textContent).not.toContain(en.about.checkForUpdates);
  expect(host.querySelector("a")!.getAttribute("href")).toBe("https://github.com/DDDYT24/lab-data-visualization-tool/releases");
  expect(switched()).toBeNull();
  expect(asked).toEqual([]);
});

it("checks by itself only once the setting is on, which it is not at first", async () => {
  await show(<SettingsScreen />);
  expect(switched()!.checked).toBe(false);
  answers["/updates/automatic"] = () => ({ body: { ...quiet, automatic: true } });
  answers["/updates"] = () => ({ body: { ...quiet, automatic: true, result: newer } });
  await act(async () => switched()!.click());
  await settle();
  expect(asked.find(({ route }) => route === "/updates/automatic")!.body).toEqual({ automatic: true });
  expect(switched()!.checked).toBe(true);
});

it("stays off and says so when the setting could not be saved", async () => {
  await show(<SettingsScreen />);
  answers["/updates/automatic"] = () => ({ status: 409, body: { code: "update-setting-not-saved", message: { en: "Not saved.", zh: "未保存。" } } });
  await act(async () => switched()!.click());
  await settle();
  expect(host.textContent).toContain("Not saved.");
  expect(switched()!.checked).toBe(false);
});

it("marks the menu for what an automatic check found, not for a click", async () => {
  answers["/updates"] = () => ({ body: { ...quiet, result: newer } });
  await show(<AppHeader />);
  expect(host.querySelector(`button[aria-label="${en.app.menu}"]`)).not.toBeNull();
  await act(async () => root.unmount());
  answers["/updates"] = () => ({ body: { ...quiet, automatic: true, result: newer } });
  await show(<AppHeader />);
  await act(async () => host.querySelector<HTMLElement>(`button[aria-label="${en.app.menu}, LabViz 2.10.0 is available"]`)!.click());
  const item = Array.from(document.querySelectorAll('[role="menuitem"]')).find((entry) => entry.getAttribute("href") === "/about")!;
  expect(item.textContent).toBe("LabViz 2.10.0 is available");
});
