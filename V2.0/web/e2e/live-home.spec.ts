import { readFile } from "node:fs/promises";
import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { openEmptyTable, openFiles, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const cells = (page: Page) => page.getByTestId("research-table-grid").getByRole("row")
  .evaluateAll((rows) => rows.slice(1).map((row) => [...row.querySelectorAll('[data-field^="c"]')].map((cell) => cell.textContent)));

async function paste(page: Page, text: string) {
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate((value) => navigator.clipboard.writeText(value), text);
  await page.keyboard.press("ControlOrMeta+V");
}

test("cells copied from a spreadsheet are pasted on the home screen and become a chart", async ({ page }) => {
  await unlock(page);
  await expect(page.getByRole("grid", { name: "New table", exact: true })).toBeVisible();
  await paste(page, "WT\tKO\r\n1.2\t2.1\r\n1.4\t2.6\r\n1.1\t2.4\r\n");
  const research = page.getByTestId("research-workspace");
  await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
  expect(await cells(page)).toEqual([["WT", "KO"], ["1.2", "2.1"], ["1.4", "2.6"], ["1.1", "2.4"]]);
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  await page.getByRole("button", { name: "Generate and save chart", exact: true }).click();
  await expect(page.getByTestId("research-charts").getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();

  // The chart is the project's picture on the home screen, and the way back to it.
  await Promise.all([
    page.waitForResponse((r) => r.url().endsWith("/api/v1/projects") && r.ok()),
    page.getByRole("link", { name: "LabViz" }).first().click(),
  ]);
  const recent = page.getByTestId("recent-project").first();
  await expect(recent.locator("img")).toHaveJSProperty("naturalWidth", 480);
  await recent.click();
  await expect(page.getByRole("tab", { name: "Analysis", exact: true })).toHaveAttribute("aria-selected", "true");
});

test("a pasted table that cannot be saved yet arrives whole, with the reason", async ({ page, expectConsoleError }) => {
  await unlock(page);
  await paste(page, "1\t2\n3\t4");
  const research = page.getByTestId("research-workspace");
  await expect(research.getByRole("status").filter({ hasText: /numbers .*column names/i })).toBeVisible();
  expect(await cells(page)).toEqual([["1", "2"], ["3", "4"]]);

  expectConsoleError(/422/);
  await page.goto("/");
  await expect(page.getByTestId("examples")).toBeVisible();
  await paste(page, "WT\tKO\nhigh\t2\n3\t4");
  await expect(research.getByRole("alert").first()).toBeVisible();
  expect(await cells(page)).toEqual([["WT", "KO"], ["high", "2"], ["3", "4"]]);
});

test("an empty table needs no file, is renamed in place and found again under its name", async ({ page }) => {
  await unlock(page);
  await openEmptyTable(page);
  const name = page.getByRole("textbox", { name: "Project name", exact: true });
  await expect(name).toHaveValue("Untitled table");
  await name.fill("Thrown away");
  await name.press("Escape");
  await expect(name).toHaveValue("Untitled table");
  const title = `Western blot ${Date.now()}`;
  await name.fill(title);
  await Promise.all([page.waitForResponse((r) => r.url().endsWith("/title") && r.ok()), name.press("Enter")]);
  await page.goBack();
  await page.getByTestId("recent-projects").getByText(title).click();
  // Not the name it had when it was opened before.
  await expect(name).toHaveValue(title);
  await page.waitForLoadState("networkidle");
  await expect(name).toHaveValue(title);
  await page.goto("/history");
  await page.getByRole("article").or(page.locator("main")).filter({ hasText: title }).getByRole("link", { name: "Continue editing" }).first().click();
  await expect(name).toHaveValue(title);
  await expect(page.getByTestId("research-table-grid")).toBeVisible();
});

test("a chosen file is the file used: Excel, text and Prism open without being asked for again", async ({ page }) => {
  await unlock(page);
  const research = await openFiles(page, { name: "plate.xlsx", mimeType: "application/octet-stream",
    buffer: await readFile("../api/tests/fixtures/workbooks/title_merged_hidden.xlsx") });
  await expect(page.getByRole("dialog", { name: "Which row holds the column names?" })).toContainText("plate.xlsx");

  for (const [file, text] of [["runs.txt", "group\tvalue\nA\t1\nB\t2\n"], ["runs.tsv", "group\tvalue\nA\t1\nB\t2\n"], ["runs.csv", "group,value\nA,1\nB,2\n"]]) {
    await page.goto("/");
    await openFiles(page, { name: file, mimeType: "text/plain", buffer: Buffer.from(text) });
    await expect(research.getByText(`${file} · 2 source rows`)).toBeVisible();
    await expect(page.getByRole("textbox", { name: "Project name", exact: true })).toHaveValue("runs");
  }

  await page.goto("/");
  await openFiles(page, { name: "survival.pzfx", mimeType: "application/octet-stream", buffer: await readFile("../api/tests/fixtures/prism/survival.pzfx") });
  await expect(research.getByTestId("research-prism-status")).toContainText("Three groups");
});

for (const [example, tab] of [["Three groups and a control test (synthetic example)", "Analysis"], ["Six panels for a journal page (synthetic example)", "Figures"]]) {
  test(`one click opens the finished example "${example}" as a project of one's own`, async ({ page }) => {
    test.setTimeout(120_000);
    await unlock(page);
    const card = page.getByRole("region", { name: "Examples" }).getByRole("button", { name: example });
    await expect(card.locator("img")).toHaveJSProperty("complete", true);
    await card.click();
    await expect(card.getByRole("progressbar")).toBeVisible();
    await expect(page.getByRole("tab", { name: tab, exact: true })).toHaveAttribute("aria-selected", "true", { timeout: 60_000 });
    await expect(page.getByRole("textbox", { name: "Project name", exact: true })).toHaveValue(example);
    const drawing = tab === "Figures" ? page.getByRole("img", { name: "Saved composed figure", exact: true })
      : page.getByTestId("research-charts").getByTestId("render-plan-chart").locator("canvas").first();
    await expect(drawing).toBeVisible({ timeout: 60_000 });
  });
}
