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
  await expect(status(page)).toHaveText(/^(Saved state|已保存状态)$/);
  return research;
}

/** Opens the settings of a part of the figure from their list, as `title`, `curve` or `group:Drug`; null shows those of the whole figure. */
export async function openPart(charts: Locator, part: string | null) {
  const back = charts.getByRole("button", { name: /^(All settings|全部设置)$/ });
  if (await back.isVisible()) await back.click();
  if (part) await charts.locator(`[data-part="${part}"]`).click();
}

/** Takes a type of chart in the strip below the figure, by the name it is shown with. */
export async function takeType(charts: Locator, name: string) {
  const type = charts.getByTestId("chart-types").getByRole("button", { name, exact: true });
  await type.click();
  await expect(type).toHaveAttribute("aria-pressed", "true");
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

/** Opens the choices made once for a table (file or table, type, replicates, unit), folded into a line when it has values. */
export async function openSetup(page: Page) {
  const fold = page.getByTestId("table-setup");
  if (await fold.getAttribute("aria-expanded") !== "true") await fold.click();
}

/** What the bar says of the data: saved, a draft, or at work. */
export const status = (page: Page) => page.getByTestId("research-status");

/** The one place for findings, preparation steps, revisions and storage. */
export const details = (page: Page) => page.getByRole("dialog", { name: /^(Project details|项目详情)$/ });

export async function openDetails(page: Page) {
  if (await details(page).isVisible()) return;
  await page.getByRole("banner").getByRole("button", { name: /^(Project details|项目详情)$/ }).click();
  await expect(details(page)).toBeVisible();
}

export async function closeDetails(page: Page) {
  if (!await details(page).isVisible()) return;
  await details(page).getByRole("button", { name: /^(Close details|关闭详情)$/ }).click();
  await expect(details(page)).toBeHidden();
}

/** The button that prepares the data without saving them: beside the roles of a file, in the details for a table. */
export async function previewPreparation(page: Page) {
  const name = /^(Preview preparation|预览数据准备)$/;
  const beside = page.getByTestId("research-workspace").getByRole("button", { name });
  if (!await details(page).isVisible() && await beside.count()) return beside.click();
  await openDetails(page);
  await details(page).getByRole("button", { name }).click();
}

/** Saves what the preview shows; the details, which hold it, close then. */
export async function applyPreparation(page: Page) {
  await details(page).getByRole("button", { name: /^(Apply preview and save revision|应用预览并保存版本)$/ }).click();
  await expect(details(page)).toBeHidden();
}

/** Takes an item of the bar's menu: another language, the other theme, the quick plot. */
export async function fromMenu(page: Page, name: string) {
  const item = page.getByRole("menuitem", { name, exact: true });
  // On a phone the bar still grows while a screen opens, and a press can end beside the button.
  await expect(async () => {
    if (!await item.isVisible()) await page.getByRole("banner").getByRole("button", { name: /^(Open navigation and account menu|打开导航和账户菜单)$/ }).click({ timeout: 2_000 });
    await expect(item).toBeVisible({ timeout: 2_000 });
  }).toPass({ timeout: 30_000 });
  await item.click();
  // The menu fades out over the page; a role query no longer finds it by then.
  await expect(page.locator('[role="menu"]')).toHaveCount(0);
}

/** Undoes or redoes an applied revision in the details, and goes back to the task. */
export async function changeRevision(page: Page, name: "Undo research change" | "Redo") {
  await openDetails(page);
  await Promise.all([
    page.waitForResponse((response) => response.url().endsWith("/research/history") && response.ok()),
    details(page).getByRole("button", { name, exact: true }).click(),
  ]);
  await closeDetails(page);
}
