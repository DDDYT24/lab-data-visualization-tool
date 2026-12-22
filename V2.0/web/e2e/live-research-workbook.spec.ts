import { readdir, readFile } from "node:fs/promises";
import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
const samples = "../api/tests/fixtures/historical-v21";
/** Where to leave screenshots of each step, when someone wants to look at them. */
const shots = process.env.LABVIZ_E2E_SCREENSHOTS;

type Locale = "en" | "zh";
async function openResearch(page: Page, locale: Locale) {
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
  return research;
}

for (const [width, locale] of [[1440, "en"], [390, "zh"]] as const) {
  test(`a sheet of an Excel workbook becomes research data at ${width}px, ${locale}`, async ({ page, expectConsoleError }) => {
    const t = (en: string, zh: string) => locale === "zh" ? zh : en;
    await page.setViewportSize({ width, height: 900 });
    const folder = (await readdir(samples)).find((name) => name.startsWith("01_"));
    const buffer = await readFile(`${samples}/${folder}/11_excel_sheets.xlsx`);
    const research = await openResearch(page, locale);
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

for (const [width, locale] of [[1440, "en"], [390, "zh"]] as const) {
  test(`a sheet with a title is read from the row chosen, and says what Excel hides at ${width}px, ${locale}`, async ({ page, expectConsoleError }) => {
    const t = (en: string, zh: string) => locale === "zh" ? zh : en;
    await page.setViewportSize({ width, height: 900 });
    const buffer = await readFile("../api/tests/fixtures/workbooks/title_merged_hidden.xlsx");
    const research = await openResearch(page, locale);
    await research.getByLabel(t("Research source files", "研究数据文件"), { exact: true }).setInputFiles({ name: "plate.xlsx", mimeType: type, buffer });
    const dialog = page.getByRole("dialog", { name: t("Which row holds the column names?", "列名在哪一行？") });
    const row = (number: number) => dialog.getByRole("button", { name: new RegExp(t(`^Row ${number}:`, `^第 ${number} 行`)) });
    await expect(row(1)).toContainText("Plate reader export, run 12");
    if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/header-row-${width}-1.png` }); }
    await row(4).click();
    await expect(research.getByText(/plate\.xlsx \[Plate 1\]\.tsv · 8 /)).toBeVisible();
    const notice = research.getByTestId("workbook-notices");
    await expect(notice).toContainText("A5:A8, A9:A12");
    await expect(notice).toContainText(t("3 rows hidden in Excel are in the table: 7, 10–11", "3 个在 Excel 中隐藏的行：7, 10–11"));
    if (shots) { await notice.scrollIntoViewIfNeeded(); await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/header-row-${width}-2.png` }); }
    // Another row can be chosen without choosing the file again; the keyboard is enough.
    await research.getByRole("button", { name: t("Column names are in another row", "列名在其他行") }).press("Enter");
    // Row 3 names two columns of a table of four. The table read before stays until a row is right.
    expectConsoleError(/status of 422/);
    await row(3).press("Enter");
    await expect(research.getByRole("alert").filter({ hasText: t("row 4: the number of cells", "第 4 行的单元格数") })).toBeVisible();
    await expect(notice).toBeVisible();
    await research.getByRole("button", { name: t("Column names are in another row", "列名在其他行") }).press("Enter");
    await row(4).press("Enter");
    await expect(research.getByRole("alert").filter({ hasText: t("row 4", "第 4 行") })).toHaveCount(0);
    await expect(research.getByText(/plate\.xlsx \[Plate 1\]\.tsv · 8 /)).toBeVisible();
  });
}
