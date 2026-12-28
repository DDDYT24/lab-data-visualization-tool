import { NextIntlClientProvider } from "next-intl";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { refusals } from "@/domain/capabilities";
import { LabVizApiError } from "@/lib/api/labviz-api";
import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { useRefusalText } from "./use-refusal-text";

function Worded({ cause }: { cause: unknown }) {
  return <>{useRefusalText()(cause)}</>;
}
function shown(cause: unknown, locale: "en" | "zh" = "en") {
  return renderToStaticMarkup(
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC"><Worded cause={cause} /></NextIntlClientProvider>,
  );
}

/** A value for a refusal: a number where its text counts. */
const given = (code: string, name: string) => name === "count" ? 71 : code === "missing-values" && ["x", "half", "group"].includes(name) ? { x: 23, half: 48, group: 31 }[name]! : `<${name}>`;

describe("refusal text", () => {
  it.each(Object.entries(refusals))("%s is worded in both languages with its values", (code, needed) => {
    const params = Object.fromEntries(needed!.map((name) => [name, given(code, name)]));
    for (const locale of ["en", "zh"] as const) {
      const text = shown(new LabVizApiError("API message", 422, code, params), locale);
      expect(text).not.toContain("API message");
      expect(text).not.toContain("refusals.");
      // `reason` and `files` choose the sentence, which may leave out `where`: tried below.
      for (const name of needed!.filter((name) => !["reason", "where", "files"].includes(name))) {
        const value = given(code, name);
        expect(text).toContain(typeof value === "number" ? `${value}` : `&lt;${name}&gt;`);
      }
    }
  });

  it.each([
    ["invalid-chart-fields", { reason: "missing", where: "剂量" }, "表格中没有这些列：剂量。请重新选择要画的列。", "The table has no column 剂量. Choose the columns to draw again."],
    ["invalid-chart-fields", { reason: "text", where: "name" }, "不是数值列：name。请选择数值列，或先在源文件中改正其中的文字。", "Not a column of numbers: name. Choose a column of numbers, or correct the text in the source file."],
    ["invalid-chart-fields", { reason: "repeated", where: "x" }, "x 已用作 X，不能同时作为 Y。请另选一列。", "x is already X and cannot be Y as well. Choose another column."],
    ["invalid-chart-fields", { reason: "surface", where: 2 }, "面板 2 的 3D 曲面需要一个 Y 字段和一个 Z 字段，且两者不同。请重新选择。", "The 3D surface in panel 2 needs one Y field and one Z field that differ. Choose them again."],
    ["invalid-chart-fields", { reason: "heatmap", where: 1 }, "面板 1 的热图至少需要两个数值列。请再添加一列。", "The heatmap in panel 1 needs at least two columns of numbers. Add another column."],
    ["fit-not-suitable", { reason: "points" }, "完整的数据点太少，无法拟合这条曲线。请增加不同 X 值的测量，或改用更简单的模型。", "There are too few complete points for this curve. Add measurements at other X values or choose a simpler model."],
    ["surface-missing-grid", { count: 1 }, "X/Y 网格缺少 1 个点。请补齐每一对坐标，或改用散点图。", "The X/Y grid lacks 1 point. Fill in every pair of coordinates or use a scatter chart."],
    ["table-repeated-level", { files: 1, file: "pasted-table.tsv", row: 3, level: "0 h" }, "第 3 行：0 h 已在上方出现；跨行追踪的同一单位在每个水平只测一次。", "Row 3: 0 h is already a row above; a unit followed across the rows is measured once at each level."],
    ["table-repeated-level", { files: 2, file: "b.csv", row: 1234, level: "0 h" }, "b.csv 第 1234 行：0 h 已在上方出现；跨行追踪的同一单位在每个水平只测一次。", "b.csv, row 1234: 0 h is already a row above; a unit followed across the rows is measured once at each level."],
  ])("chooses the sentence of %s by its values %o", (code, params, chinese, english) => {
    const error = new LabVizApiError("API message", 422, code, params as Record<string, string | number>);
    expect(shown(error, "zh")).toBe(chinese);
    expect(shown(error)).toBe(english);
  });

  it("writes a row number as it is", () => {
    const error = new LabVizApiError("", 422, "row-width", { file: "a.csv", row: 1234 });
    expect(shown(error)).toBe("a.csv, row 1234: the number of cells differs from the header.");
    expect(shown(error, "zh")).toBe("a.csv 第 1234 行的单元格数与表头不一致。");
  });

  it("has the same service errors in both languages", () => {
    expect(Object.keys(zh.serviceErrors)).toEqual(Object.keys(en.serviceErrors));
    expect(Object.keys(en.serviceErrors).filter((code) => code in refusals)).toEqual([]);
  });

  it.each(Object.entries(zh.serviceErrors))("words the service error %s by its code", (code, text) => {
    expect(shown(new LabVizApiError("API message", 503, code), "zh")).toBe(text);
    expect(shown(new LabVizApiError("API message", 503, code))).toBe(en.serviceErrors[code as keyof typeof en.serviceErrors]);
  });

  it("keeps the message of a stored refusal without its values, and of any other error", () => {
    const stored = { code: "figure-shared-axis-control", params: undefined, message: "A shared x axis…" };
    expect(shown(stored, "zh")).toBe("A shared x axis…");
    expect(shown(new LabVizApiError("Too few points.", 422, "fit-not-suitable"), "zh")).toBe("Too few points.");
    expect(shown(new Error("Broken."))).toBe("Broken.");
    expect(shown(new DOMException("Stopped.", "AbortError"), "zh")).toBe("Stopped.");
  });
});
