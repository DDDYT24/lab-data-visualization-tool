// @vitest-environment jsdom
import { NextIntlClientProvider } from "next-intl";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";

import type { PreflightReport } from "@/domain/preflight-report";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { FigurePreflightPanel } from "./figure-preflight-panel";

function render(findings: PreflightReport["findings"], locale: "en" | "zh") {
  const report: PreflightReport = {
    findings,
    warningCount: findings.filter((finding) => finding.severity === "warning").length,
    noteCount: findings.filter((finding) => finding.severity === "note").length,
    widthMm: 89,
    heightMm: 70,
    unavailablePanels: [],
  };
  const container = document.createElement("div");
  container.innerHTML = renderToStaticMarkup(
    <NextIntlClientProvider locale={locale} messages={locale === "zh" ? zh : en} timeZone="UTC">
      <FigurePreflightPanel report={report} />
    </NextIntlClientProvider>,
  );
  return container;
}

const note = {
  code: "bar-small-n-no-points",
  severity: "note",
  panel: "B",
  measured: { groups: [{ group: "Control", n: 2 }] },
  en: "Some small-sample bars do not show individual points.",
  zh: "部分小样本柱未显示个体点。",
} as const satisfies PreflightReport["findings"][number];

it.each([["en", "No layout problems found"], ["zh", "版面未发现问题"]] as const)(
  "renders a single status line for a clean figure in %s", (locale, message) => {
    const content = render([], locale);
    expect(content.querySelector("[role=status]")?.textContent).toBe(message);
    expect(content.querySelectorAll("p, h4, li")).toHaveLength(1);
  },
);

it("shows a note and its nested measurements in the selected locale", () => {
  const content = render([note], "zh");
  expect(content.querySelector("[role=status]")?.textContent).toBe("0 条警告 · 1 条提示");
  expect(content.querySelector("h4")?.textContent).toBe("面板 B");
  expect(content.querySelector("li")?.textContent).toContain(note.zh);
  expect(content.querySelector("li")?.textContent).toContain("组别 Control · n 2");
});

it("groups interleaved findings by panel and labels figure-wide warnings", () => {
  const textWarning = {
    code: "font-too-small", severity: "warning", panel: "A", measured: { pt: 4.5 },
    zh: "最终字号低于阈值。", en: "Text is too small at final size.",
  } as const;
  const pdfWarning = {
    code: "pdf-type3-font", severity: "warning", panel: null, measured: { fontCount: 1 },
    zh: "PDF 含 Type 3 字体。", en: "The PDF contains Type 3 fonts.",
  } as const;
  const content = render([textWarning, note, pdfWarning, { ...note, panel: "A" }], "en");
  expect(content.querySelector("section")?.getAttribute("aria-label")).toBe("Layout check");
  expect(content.querySelector("[role=status]")?.textContent).toBe("2 warnings · 2 notes");
  expect(Array.from(content.querySelectorAll("h4"), (heading) => heading.textContent))
    .toEqual(["Panel A", "Panel B", "Whole figure"]);
  const lists = content.querySelectorAll("ul");
  expect(lists[0].querySelectorAll("li")).toHaveLength(2);
  expect(lists[0].textContent).toContain("Final size (pt) 4.5");
  expect(lists[1].textContent).toContain(note.en);
  expect(lists[2].textContent).toContain("Font count 1");
});
