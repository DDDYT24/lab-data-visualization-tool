import { expect, it } from "vitest";

import { resolveLocale } from "./locale";

it("starts in the language the system asks for, and keeps a chosen one", () => {
  expect(resolveLocale(undefined, "zh-CN,zh;q=0.9,en;q=0.8")).toBe("zh");
  expect(resolveLocale(undefined, "zh-Hant-TW")).toBe("zh");
  expect(resolveLocale(undefined, "en-US,en;q=0.9,zh-CN;q=0.8")).toBe("en");
  expect(resolveLocale(undefined, "de-DE,de;q=0.9")).toBe("en");
  expect(resolveLocale(undefined, null)).toBe("en");
  expect(resolveLocale("en", "zh-CN")).toBe("en");
  expect(resolveLocale("zh", "en-US")).toBe("zh");
  expect(resolveLocale("fr", "zh-CN")).toBe("zh");
});
