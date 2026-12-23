import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { chooseTest, closeDetails, details, fromMenu, openDetails, openEmptyTable, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");
test.use({ permissions: ["clipboard-read", "clipboard-write"] });

const TABLE = "Vehicle\tDrug 1\tDrug 10\n797\t703\t341\n866\t632\t290\n800\t646\t403\n792\t540\t288\n736\t889\t365\n801\t610\t313\n";
const INTERFACE = "labviz:v23:interface-mode:v1";

async function pasteTable(page: Page) {
  await unlock(page);
  await page.evaluate((text) => navigator.clipboard.writeText(text), TABLE);
  await page.keyboard.press("ControlOrMeta+V");
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
  return charts;
}
const fits = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1);

for (const [width, height] of [[1440, 900], [1280, 720]] as const) {
  test(`table, whole figure and result line are in view at ${width}x${height}, under one bar`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    // The interface a profile of 2.6 had chosen is no longer read, and stays as it was written.
    await page.addInitScript(([key]) => localStorage.setItem(key!, "classic"), [INTERFACE]);
    const charts = await pasteTable(page);
    await chooseTest(charts, "One-way ANOVA");
    await expect(charts.getByTestId("chart-result-text")).toContainText("p < 0.0001");
    for (const part of [page.getByTestId("research-table-grid"), charts.getByTestId("render-plan-chart"), charts.getByTestId("chart-result")]) await expect(part).toBeInViewport({ ratio: 1 });
    expect(await page.evaluate(() => [scrollY, document.documentElement.scrollHeight - innerHeight])).toEqual([0, 0]);
    const bar = page.getByRole("banner");
    await expect(bar).toHaveCount(1);
    expect((await bar.boundingBox())!.height).toBeLessThanOrEqual(56);
    for (const name of ["Undo: statistical test", "Project details", "Copy figure", "Save chart"]) await expect(bar.getByRole("button", { name, exact: true })).toBeVisible();
    await expect(bar.getByRole("tab")).toHaveText(["Data and chart", "Figures", "Outputs"]);
    await expect(bar.getByTestId("chart-state")).toHaveText("Not saved");
    await expect(page.getByRole("heading", { level: 1 })).toHaveCount(1);

    // The heads of the table have the colours of their groups, as the server gave them to the figure.
    const heads = page.getByTestId("research-table-grid").getByTestId("head-color");
    await expect(heads).toHaveCount(3);
    const colors = await heads.evaluateAll((items) => items.map((item) => getComputedStyle(item).backgroundColor));
    expect(new Set(colors).size).toBe(3);

    // What is chosen once is one line, and opens.
    const setup = page.getByTestId("table-setup");
    await expect(setup).toHaveAttribute("aria-expanded", "false");
    await expect(setup).toContainText("Column · Separate experimental units");
    await setup.press("Enter");
    await expect(page.getByRole("combobox", { name: "Replicate columns" })).toBeVisible();
    await setup.press("Enter");
    await expect(page.getByRole("combobox", { name: "Replicate columns" })).toHaveCount(0);
    expect(await page.evaluate((key) => localStorage.getItem(key), INTERFACE)).toBe("classic");

    // What is told of the chart comes after the buttons are there, and moves none of them from under the pointer.
    await page.reload();
    const buttons = ["Project details", "Copy figure", "Save chart"].map((name) => bar.getByRole("button", { name, exact: true }));
    const places = () => Promise.all(buttons.map(async (button) => (await button.boundingBox())!.x));
    await expect(buttons[0]!).toBeVisible();
    const first = await places();
    await expect(bar.getByTestId("chart-state")).toBeVisible();
    await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
    expect(await places()).toEqual(first);
  });
}

test("the menu and the details are reached and left with the keyboard, in light and dark, and fit a phone", async ({ page }) => {
  test.setTimeout(90_000);
  const charts = await pasteTable(page);
  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  const opener = page.getByRole("banner").getByRole("button", { name: "Project details", exact: true });
  await opener.focus();
  await page.keyboard.press("Enter");
  const sheet = details(page);
  await expect(sheet).toBeVisible();
  // Findings, steps, revisions and where the chart comes from, in one place.
  for (const name of ["Samples, observations and QC", "Revisions and storage", "Projects"]) await expect(sheet.getByRole("heading", { name, exact: true })).toBeVisible();
  await expect(sheet.getByRole("button", { name: "Preparation steps and explicit pairing", exact: true })).toBeVisible();
  await expect(sheet.getByTestId("chart-origin")).toHaveText(/Seed \S+ · SHA256 [0-9a-f]{12} · Revision [0-9a-f]{8}/);
  await expect(sheet.getByRole("button", { name: "Undo research change", exact: true })).toBeVisible();
  // The sheet slides in; half-way it would be measured as pale.
  await page.waitForTimeout(400);
  const scan = () => new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
  expect((await scan()).violations).toEqual([]);
  await page.keyboard.press("Escape");
  await expect(sheet).toBeHidden();
  await expect(opener).toBeFocused();

  await fromMenu(page, "Switch to dark theme");
  await expect(page.locator("html")).toHaveAttribute("data-labviz-theme", "dark");
  await page.mouse.move(0, 0);
  await page.waitForTimeout(400);
  expect((await scan()).violations).toEqual([]);
  await fromMenu(page, "中文");
  await expect(page.getByRole("tab", { name: "数据与图", exact: true })).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(charts.getByTestId("render-plan-chart")).toBeVisible();
  expect(await fits(page)).toBe(true);
  await openDetails(page);
  expect(await fits(page)).toBe(true);
  await closeDetails(page);
  await fromMenu(page, "English");
  await expect(page.getByRole("tab", { name: "Data and chart", exact: true })).toBeVisible();
});

test("a link of 2.6 to the quality of the data opens the details", async ({ page }) => {
  await pasteTable(page);
  const path = new URL(page.url()).pathname;
  await page.goto(`${path}?workspace=research&researchTask=quality`);
  await expect(details(page)).toBeVisible();
  await expect(details(page).getByTestId("research-counts")).toContainText("Observations: 18");
  await closeDetails(page);
  await expect(page.getByRole("tab", { name: "Data and chart", exact: true })).toHaveAttribute("aria-selected", "true");
});

test("two captured count charts are told apart in a figure", async ({ page }) => {
  await unlock(page);
  const research = await openEmptyTable(page);
  const base = `/api/v1/projects/${new URL(page.url()).pathname.split("/").at(-1)}/research`;
  for (const cells of [[["Outcome", "Control", "Drug"], ["Alive", "12", "20"], ["Dead", "18", "10"]], [["Genotype", "Male", "Female"], ["WT", "4", "6"], ["KO", "5", "3"]]])
    expect((await page.request.post(`${base}/figure-sources/counts`, { data: { cells } })).ok()).toBe(true);
  await expect(research).toBeVisible();
  await page.reload();
  await page.getByRole("tab", { name: "Figures", exact: true }).click();
  await page.getByRole("combobox", { name: "Chart for panel A", exact: true }).click();
  await expect(page.getByRole("option", { name: /Alive \/ Dead \(Control, Drug\)/ })).toHaveCount(1);
  await expect(page.getByRole("option", { name: /WT \/ KO \(Male, Female\)/ })).toHaveCount(1);
});
