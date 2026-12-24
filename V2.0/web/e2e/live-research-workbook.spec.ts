import { readdir, readFile } from "node:fs/promises";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
const samples = "../api/tests/fixtures/historical-v21";
/** Where to leave screenshots of each step, when someone wants to look at them. */
const shots = process.env.LABVIZ_E2E_SCREENSHOTS;

for (const [width, locale] of [[1440, "en"], [390, "zh"]] as const) {
  test(`a sheet of an Excel workbook becomes research data at ${width}px, ${locale}`, async ({ page, expectConsoleError }) => {
    const t = (en: string, zh: string) => locale === "zh" ? zh : en;
    await page.setViewportSize({ width, height: 900 });
    const folder = (await readdir(samples)).find((name) => name.startsWith("01_"));
    const buffer = await readFile(`${samples}/${folder}/11_excel_sheets.xlsx`);
    const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
    await page.goto(`/#labviz-access=${encodeURIComponent(process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY!)}`);
    expect((await unlocked).ok()).toBeTruthy();
    await page.locator('input[type="file"]').setInputFiles({ name: "start.csv", mimeType: "text/csv", buffer: Buffer.from("x,y\n1,2\n") });
    await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
    await page.getByRole("button", { name: "Research workspace", exact: true }).press("Enter");
    if (locale === "zh") {
      await page.getByLabel("Language", { exact: true }).click();
      await page.getByRole("option", { name: "中文", exact: true }).click();
    }
    const research = page.getByTestId("research-workspace");
    const files = research.getByLabel(t("Research source files", "研究数据文件"), { exact: true });
    expectConsoleError(/status of 422/);
    await files.setInputFiles({ name: "old.xls", mimeType: type, buffer: Buffer.from("x") });
    await expect(research.getByRole("alert").filter({ hasText: ".xlsx" })).toBeVisible();

    await files.setInputFiles({ name: "runs.xlsx", mimeType: type, buffer });
    const dialog = page.getByRole("dialog", { name: "runs.xlsx" });
    const sheets = dialog.getByRole("list", { name: t("Sheets with values", "有数据的工作表") }).getByRole("button");
    await expect(sheets.first()).toBeVisible();
    expect(await sheets.count()).toBeGreaterThan(1);
    const name = await sheets.last().textContent();
    if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/workbook-${width}-1.png` }); }
    await dialog.getByRole("button", { name: t("Cancel", "取消"), exact: true }).click();
    await expect(dialog).toBeHidden();
    await expect(research.getByText(`runs.xlsx [${name}].tsv`)).toHaveCount(0);

    await files.setInputFiles({ name: "runs.xlsx", mimeType: type, buffer });
    await sheets.last().click();
    await expect(research.getByText(`runs.xlsx [${name}].tsv`).first()).toBeVisible();
    if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/workbook-${width}-2.png`, fullPage: true }); }
  });
}
