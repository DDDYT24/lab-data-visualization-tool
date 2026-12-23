import { expect, type Locator, type Page } from "@playwright/test";

type Chosen = Parameters<Locator["setInputFiles"]>[0];

/** Opens a page of a real local server with the launcher's key. */
export async function unlock(page: Page, path = "/") {
  const unlocked = page.waitForResponse((response) =>
    response.url().endsWith("/api/v1/local/session") && response.request().method() === "POST");
  await page.goto(`${path}#labviz-access=${encodeURIComponent(process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY!)}`);
  expect((await unlocked).ok()).toBeTruthy();
}

/** The older single-chart flow, which still needs a file. */
export const QUICK_PLOT = "/?workspace=quick";

/** Gives the home screen data files; the research workspace opens with them. */
export async function openFiles(page: Page, files: Chosen) {
  await page.getByTestId("home-dropzone").locator('input[type="file"]').setInputFiles(files);
  const research = page.getByTestId("research-workspace");
  await expect(research).toBeVisible();
  return research;
}

/** Starts an empty table on the home screen; the research workspace opens on it. */
export async function openEmptyTable(page: Page) {
  await page.getByRole("button", { name: /^(Empty table|空白表格)$/ }).click();
  const research = page.getByTestId("research-workspace");
  await expect(research.getByTestId("research-table-grid")).toBeVisible();
  await expect(research.getByText(/^(Saved state|已保存状态)$/)).toBeVisible();
  return research;
}

/** Opens the settings of a part of the figure from their list, as `title`, `curve` or `group:Drug`; null shows those of the whole figure. */
export async function openPart(charts: Locator, part: string | null) {
  const back = charts.getByRole("button", { name: /^(All settings|全部设置)$/ });
  if (await back.isVisible()) await back.click();
  if (part) await charts.locator(`[data-part="${part}"]`).click();
}

/** Titles the chart and goes back to the settings of the whole figure. */
export async function titleChart(charts: Locator, title: string) {
  await openPart(charts, "title");
  await charts.getByRole("textbox", { name: /^(Chart title|图表标题)$/ }).fill(title);
  await openPart(charts, null);
}

export async function chooseTest(charts: Locator, name: string) {
  await openPart(charts, null);
  await charts.getByTestId("chart-test").getByRole("radio", { name, exact: true }).check();
}

/** Opens the line under a chart to its tables, its numbers and, once saved, its files. */
export async function openResults(charts: Locator) {
  const button = charts.getByTestId("chart-result").getByRole("button", { name: /^(Results|结果)/ });
  if (await button.getAttribute("aria-expanded") !== "true") await button.click();
}

/** Undoes or redoes an applied revision in the details, and goes back to the task. */
export async function changeRevision(page: Page, name: "Undo research change" | "Redo") {
  await page.getByRole("button", { name: "Save and computation details", exact: true }).click();
  const details = page.locator(".MuiDrawer-paper").filter({ has: page.getByRole("heading", { name: "Save and computation details", exact: true }) });
  await Promise.all([
    page.waitForResponse((response) => response.url().endsWith("/research/history") && response.ok()),
    details.getByRole("button", { name, exact: true }).click(),
  ]);
  await details.getByRole("button", { name: "Return to active task", exact: true }).click();
}
