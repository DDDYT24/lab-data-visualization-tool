import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { chooseTest, openPart, titleChart, unlock, openResults, openDetails, closeDetails, details } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const TABLE = "Vehicle\tDrug 1\tDrug 10\r\n797\t703\t341\r\n866\t632\t290\r\n800\t646\t403\r\n792\t540\t288\r\n";

async function pasteAtHome(page: Page) {
  await unlock(page);
  await expect(page.getByRole("grid", { name: "New table", exact: true })).toBeVisible();
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate((value) => navigator.clipboard.writeText(value), TABLE);
  await page.keyboard.press("ControlOrMeta+V");
}

test("the figure follows the table and the settings, and is saved as it is seen", async ({ page }) => {
  const drafts: { resultSha256: string; pending: boolean }[] = [];
  page.on("response", async (response) => {
    if (!new URL(response.url()).pathname.endsWith("/research/chart-drafts") || !response.ok()) return;
    const answer = await response.json().catch(() => null);
    if (answer?.chart) drafts.push({ resultSha256: answer.chart.resultSha256, pending: answer.pending });
  });
  // One paste leads to the figure, without another action.
  await pasteAtHome(page);
  const charts = page.getByTestId("research-charts");
  const figure = charts.getByTestId("render-plan-chart");
  await expect(figure.locator("canvas").first()).toBeVisible();
  await openResults(charts);
  await expect(charts.getByTestId("chart-counts")).toContainText("Observations: 12");
  const hash = () => figure.getAttribute("data-plan-hash");
  const pasted = await hash();

  const cell = page.getByTestId("research-table-grid").locator('[role="row"][data-id="1"] [data-field="c0"]');
  await cell.click();
  await page.keyboard.type("650");
  await page.keyboard.press("Enter");
  await expect.poll(hash).not.toBe(pasted);
  await openResults(charts);
  await expect(charts.getByText(/^Vehicle .*=777 /)).toBeVisible();

  // What cannot be read keeps the figure and says which cell it is.
  const edited = await hash();
  await cell.click();
  await page.keyboard.type("6.5.0");
  await page.keyboard.press("Enter");
  await expect(charts.getByTestId("chart-refusal")).toContainText("Row 2, Vehicle: enter a number");
  expect(await hash()).toBe(edited);
  await expect(page.getByRole("button", { name: "Save chart", exact: true })).toBeDisabled();
  await cell.click();
  await page.keyboard.press("ControlOrMeta+Z");
  await expect(charts.getByTestId("chart-refusal")).toHaveCount(0);

  await chooseTest(charts, "One-way ANOVA");
  await openResults(charts);
  await expect(charts.getByTestId("chart-test-results")).toContainText("One-way ANOVA");

  const created = page.waitForResponse((r) => r.request().method() === "POST" && r.url().endsWith("/research/charts"));
  await page.getByRole("button", { name: "Save chart", exact: true }).dblclick();
  const saved = await (await created).json();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  expect(saved.resultSha256).toBe(drafts.at(-1)!.resultSha256);
  expect(drafts.at(-1)!.pending).toBe(false);
  const project = new URL(page.url()).pathname.split("/").at(-1);
  const list = await (await page.request.get(`/api/v1/projects/${project}/research/charts`)).json();
  expect(list.charts).toHaveLength(1);

  // Opened again it is on the same screen, beside its table and its settings.
  const last = await hash();
  await page.reload();
  await expect.poll(hash).toBe(last);
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await openDetails(page);
  await expect(details(page).getByTestId("chart-origin")).toContainText(saved.resultSha256.slice(0, 12));
  await closeDetails(page);
  await expect(cell).toHaveText("650");
  await expect(charts.getByRole("radio", { name: "One-way ANOVA", exact: true })).toBeChecked();
});

test("a chart that cannot be saved leaves the draft as it was", async ({ page, expectConsoleError }) => {
  expectConsoleError(/500/);
  await pasteAtHome(page);
  const charts = page.getByTestId("research-charts");
  const save = page.getByRole("button", { name: "Save chart", exact: true });
  await openResults(charts);
  await expect(charts.getByTestId("chart-counts")).toContainText("Observations: 12");
  await titleChart(charts, "Kept");
  await page.route("**/research/charts", (route) => route.request().method() === "POST"
    ? route.fulfill({ status: 500, json: { code: "internal", message: "The disk is full." } }) : route.continue());
  await save.click();
  await expect(charts.getByRole("alert")).toContainText("The disk is full.");
  await openPart(charts, "title");
  await expect(charts.getByRole("textbox", { name: "Chart title", exact: true })).toHaveValue("Kept");
  await expect(page.getByTestId("chart-state")).toHaveText("Not saved");
  await page.unroute("**/research/charts");
  await save.click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
});

test("on a phone the table, the figure and the settings follow each other without a sideways scroll", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await pasteAtHome(page);
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
  const top = async (name: string) => (await page.locator(name).boundingBox())!.y;
  expect(await top('[data-testid="research-table-grid"]')).toBeLessThan(await top('section[aria-label="Figure"]'));
  expect(await top('section[aria-label="Figure"]')).toBeLessThan(await top('section[aria-label="Chart settings"]'));
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
});
