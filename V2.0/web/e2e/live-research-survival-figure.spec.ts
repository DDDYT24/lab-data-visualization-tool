import AxeBuilder from "@axe-core/playwright";
import { readFile } from "node:fs/promises";
import type { RenderPlan } from "../src/domain/render-plan";
import { expect, test } from "./fixtures";
import { fromMenu, openEmptyTable, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");
test.use({ viewport: { width: 1440, height: 1000 } });

const TIMES = { Vehicle: [9, 13, 17, 21, 24, 28, 33, 40], Treated: [16, 25, 34, 41, 47, 52, 60, 60] };
const TABLE = ["time\tevent\tgroup", ...Object.entries(TIMES).flatMap(([group, times]) =>
  times.map((time, index) => `${time}\t${index === 3 || time === 60 ? 0 : 1}\t${group}`))].join("\n");

for (const { locale, dark } of [{ locale: "en", dark: false }, { locale: "zh", dark: true }]) {
  const t = (en: string, zh: string) => locale === "zh" ? zh : en;
  test(`a survival table becomes a saved figure with its numbers at risk (${locale})`, async ({ page }, testInfo) => {
    test.setTimeout(180_000);
    await unlock(page);
    const research = await openEmptyTable(page);
    if (locale === "zh") await fromMenu(page, "中文");
    if (dark) await fromMenu(page, t("Switch to dark theme", "切换到暗色主题"));
    await research.getByRole("button", { name: t("Table", "表格"), exact: true }).click();
    await research.getByRole("button", { name: t("Survival", "生存表"), exact: true }).click();
    await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
    await page.evaluate((text) => navigator.clipboard.writeText(text), TABLE);
    await research.getByTestId("research-table-grid").locator('[role="row"][data-id="0"] [data-field="c0"]').click();
    await page.keyboard.press("ControlOrMeta+V");
    const drawn = page.waitForResponse((reply) => reply.url().endsWith("/research/table/chart"));
    await research.getByRole("button", { name: t("Preview chart", "预览图表"), exact: true }).click();
    const alone: RenderPlan = (await (await drawn).json()).plan;
    const result = alone.panels[0]!.notes![0]!;
    expect(result).toMatchObject({ kind: "text", text: expect.stringMatching(/ p [=<] 0\.\d+$/) });

    await research.getByRole("button", { name: t("Use in a figure", "用于组合图"), exact: true }).click();
    await expect(research.getByRole("button", { name: t("Added to figures", "已加入组合图来源"), exact: true })).toBeDisabled();
    await page.screenshot({ path: testInfo.outputPath("table.png"), fullPage: true });

    await page.getByRole("tab", { name: t("Figures", "组合图"), exact: true }).click();
    const board = page.getByTestId("figure-workspace");
    const choose = board.getByRole("combobox", { name: t("Chart for panel A", "面板 A 的图表"), exact: true });
    await expect(choose).toBeEnabled();
    await choose.click();
    await page.getByRole("option", { name: t("Survival (Vehicle, Treated)", "生存曲线 (Vehicle, Treated)") }).click();
    const canvas = board.getByTestId("figure-canvas");
    await expect(canvas.locator("img")).toBeVisible({ timeout: 60_000 });
    // The curves, the legend and the axes can be taken hold of as in any other panel.
    await expect(canvas.getByRole("button", { name: t("X axis of panel A", "面板 A 的 X 轴"), exact: true })).toBeVisible();
    await expect(canvas.getByRole("button", { name: t("Legend of panel A", "面板 A 的图例"), exact: true })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("draft.png"), fullPage: true });

    const committed = page.waitForResponse((reply) => reply.request().method() === "POST"
      && reply.url().endsWith("/research/figure-boards?deferArtifacts=true"));
    await page.getByRole("button", { name: t("Save new layout revision", "保存新的布局版本"), exact: true }).click();
    const response = await committed;
    const url = `${response.url().split("?")[0]}/${(await response.json()).id}`;
    await expect.poll(async () => (await (await page.request.get(url)).json()).artifactState, { timeout: 120_000 }).toBe("ready");

    const panel = (await (await page.request.get(`${url}/plans/A`)).json() as RenderPlan).panels[0]!;
    expect(panel.riskTable!.rows.map((row) => row.counts[0])).toEqual([8, 8]);
    expect(panel.riskTable!.rows.map((row) => row.counts)).toEqual(alone.panels[0]!.riskTable!.rows.map((row) => row.counts));
    expect(panel.notes![0]).toMatchObject({ text: (result as { text: string }).text });
    await expect(board.getByRole("img", { name: t("Saved composed figure", "已保存组合图"), exact: true })).toBeVisible({ timeout: 60_000 });

    await board.getByRole("button", { name: t("Interactive panels", "交互面板"), exact: true }).click();
    const risk = board.getByRole("table", { name: t("Number at risk", "风险人数") });
    await expect(risk.getByRole("rowheader")).toHaveText(["Vehicle", "Treated"]);
    await expect(risk.getByRole("row").nth(1).getByRole("cell")).toHaveText(panel.riskTable!.rows[0]!.counts.map(String));
    const accessibility = await new AxeBuilder({ page }).include('[data-testid="figure-workspace"]')
      .withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
    expect(accessibility.violations).toEqual([]);
    await page.screenshot({ path: testInfo.outputPath("panels.png"), fullPage: true });

    for (const format of ["svg", "png", "pdf", "tiff"]) {
      const file = await page.request.get(`${url}/artifact/${format}?download=true&dpi=300`);
      expect(file.ok(), format).toBe(true);
      if (format === "svg") expect(await file.text()).toContain('id="survival-risk-table-A"');
      else expect((await file.body()).length).toBeGreaterThan(5000);
    }
    const link = board.getByRole("link", { name: /PNG/ });
    const downloaded = page.waitForEvent("download");
    await link.click();
    expect((await readFile(await (await downloaded).path())).subarray(1, 4).toString()).toBe("PNG");
  });
}
