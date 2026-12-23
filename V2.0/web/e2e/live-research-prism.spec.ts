import { readFile } from "node:fs/promises";
import { expect, test } from "./fixtures";
import { openEmptyTable, openFiles, unlock, openResults } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const prism = async (name: string) => ({
  name, mimeType: "application/octet-stream", buffer: await readFile(`../api/tests/fixtures/prism/${name}`),
});
/** Where to leave screenshots of each step, when someone wants to look at them. */
const shots = process.env.LABVIZ_E2E_SCREENSHOTS;

for (const [width, locale, scheme] of [[1440, "en", "light"], [1440, "en", "dark"], [390, "zh", "light"]] as const) {
  test(`a Prism file becomes a chart without its struck values at ${width}px, ${locale}, ${scheme}`, async ({ page }) => {
    test.setTimeout(120_000);
    const t = (en: string, zh: string) => locale === "zh" ? zh : en;
    const shot = async (step: string) => { if (shots) await page.screenshot({ path: `${shots}/${width}-${scheme}-${step}.png`, fullPage: true }); };
    await page.emulateMedia({ colorScheme: scheme });
    await page.setViewportSize({ width, height: 1000 });
    await unlock(page);
    const research = await openEmptyTable(page);
    if (locale === "zh") {
      await page.getByLabel("Language", { exact: true }).click();
      await page.getByRole("option", { name: "中文", exact: true }).click();
    }
    const open = research.locator('input[accept^=".pzfx"]');
    const grid = research.getByTestId("research-table-grid");
    const preview = research.getByRole("button", { name: t("Preview preparation", "预览数据准备"), exact: true });
    await expect(research.getByRole("button", { name: t("Open Prism file", "打开 Prism 文件"), exact: true })).toBeEnabled();
    await research.getByRole("button", { name: t("Files", "文件"), exact: true }).click();

    // A table of means says what is needed instead.
    await open.setInputFiles(await prism("column_sd.pzfx"));
    const dialog = page.getByRole("dialog");
    await expect(dialog).toContainText(t("This table holds means with errors", "这个表只有均值和误差"));
    await shot("0-refused");
    await dialog.getByRole("button", { name: t("Cancel", "取消"), exact: true }).click();

    // Made by Prism: two replicates, three struck out. What the replicates are is asked.
    await open.setInputFiles(await prism("x_y_with_strike.pzfx"));
    await expect(research.getByTestId("research-prism-status")).toContainText(t("3 values struck out in Prism are excluded", "剔除的 3 个值已排除"));
    await expect(grid.locator(".labviz-struck")).toHaveText(["90", "60", "2"]);
    await expect(preview).toBeDisabled();
    await shot("1-opened");
    // Taken back to the files it was opened over, it can be opened again from there.
    await research.getByRole("button", { name: t("Undo: open Prism file", "撤销：打开 Prism 文件"), exact: true }).click();
    await expect(grid).toHaveCount(0);
    await shot("1-undone");
    await research.getByRole("button", { name: t("Redo: open Prism file", "重做：打开 Prism 文件"), exact: true }).click();
    await expect(grid.locator(".labviz-struck")).toHaveText(["90", "60", "2"]);
    await research.getByRole("combobox", { name: t("Replicate columns", "重复列") }).click();
    await page.getByRole("option", { name: t("Technical repeats of one unit", "同一单位的技术重复") }).click();
    await preview.click();
    const counts = research.getByTestId("research-counts");
    await expect(counts).toContainText(`${t("Excluded", "已排除")}: 3`);
    await expect(research.getByText(/x_y_with_strike\.pzfx \/ Data 1: 2, Ya/).first()).toBeVisible();
    await shot("2-preview");
    await research.getByRole("button", { name: t("Apply preview and save revision", "应用预览并保存版本") }).first().click();
    await expect(research.getByText(t("Saved state", "已保存状态"), { exact: true })).toBeVisible();

    // The applied table keeps its struck values struck out.
    await page.getByRole("tab", { name: t("Data and chart", "数据与图"), exact: true }).click();
    await expect(grid.locator(".labviz-struck")).toHaveText(["90", "60", "2"]);
    await page.getByRole("tab", { name: t("Data and chart", "数据与图"), exact: true }).click();
    const charts = page.getByTestId("research-charts");
    await charts.getByRole("button", { name: t("Save chart", "保存图表") }).click();
    await expect(charts.getByTestId("chart-state")).toHaveText(t("Saved", "已保存"));
    await openResults(charts);
    await expect(charts.getByTestId("chart-counts")).toContainText(`${t("Excluded", "已排除")}: 3`);
    await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
    await page.waitForTimeout(500);
    await shot("3-chart");
    const downloaded = page.waitForEvent("download");
    await charts.getByRole("link", { name: /SVG/ }).or(charts.getByRole("button", { name: /SVG/ })).first().click();
    expect(await readFile((await (await downloaded).path())!, "utf8")).toContain("<svg");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width + 1);
  });
}

test("Prism survival and contingency tables open as their charts", async ({ page }) => {
  await unlock(page);
  // Opened from the home screen, the file is read without being asked for again.
  const research = await openFiles(page, await prism("survival.pzfx"));
  const open = research.locator('input[accept^=".pzfx"]');
  const drawn = research.getByTestId("render-plan-chart").locator("canvas").first();
  await expect(research.getByTestId("research-prism-status")).toContainText("Three groups");
  await research.getByRole("button", { name: "Preview chart", exact: true }).click();
  await expect(drawn).toBeVisible();
  await expect(research.getByRole("table", { name: "Median survival" }).getByRole("row")).toHaveCount(4);
  if (shots) { await page.waitForTimeout(500); await page.screenshot({ path: `${shots}/survival.png`, fullPage: true }); }

  await open.setInputFiles(await prism("contingency.pzfx"));
  await expect(research.getByTestId("research-prism-status")).toContainText("Data 1");
  await research.getByRole("button", { name: "Preview chart", exact: true }).click();
  await expect(drawn).toBeVisible();
  if (shots) { await page.waitForTimeout(500); await page.screenshot({ path: `${shots}/contingency.png`, fullPage: true }); }
});
