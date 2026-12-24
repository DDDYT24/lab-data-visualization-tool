import { expect, test, type Locator, type Page } from "@playwright/test";

import { chooseTest, openEmptyTable, openSetup, unlock } from "./support/live";

test.skip(process.env.LABVIZ_E2E_LIVE !== "1", "Requires the local API and built web app.");
test.use({ permissions: ["clipboard-read", "clipboard-write"], viewport: { width: 1440, height: 900 } });

const TABLE = "Vehicle\tDrug 1\tDrug 10\n797\t703\t341\n866\t632\t290\n800\t646\t403\n792\t540\t288\n736\t889\t365\n801\t610\t313\n920\t655\t275\n858\t571\t351\n";

async function paste(page: Page) {
  await unlock(page);
  await page.evaluate((text) => navigator.clipboard.writeText(text), TABLE);
  await page.keyboard.press("ControlOrMeta+V");
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
  return charts;
}
const strip = (charts: Locator) => charts.getByTestId("chart-types");
const tile = (charts: Locator, name: string) => strip(charts).getByRole("button", { name, exact: true });
const small = (charts: Locator, name: string) => tile(charts, name).locator("img").getAttribute("data-picture");
const preview = (charts: Locator) => charts.getByTestId("chart-type-preview");
const figure = (charts: Locator) => charts.getByTestId("render-plan-chart").first();

test("a pasted table is drawn in every type that fits; pointing shows one, a click takes it, undo gives it back", async ({ page }) => {
  const charts = await paste(page);
  await expect(strip(charts).locator("img")).toHaveCount(4);
  await expect(strip(charts).getByRole("button").first()).toHaveText("Raw points");
  await expect(tile(charts, "Raw points")).toHaveAttribute("aria-pressed", "true");
  const before = (await figure(charts).getAttribute("data-plan-hash"))!;
  expect(await small(charts, "Raw points")).toBe(before);
  // The strip is in view with the figure.
  await expect(strip(charts)).toBeInViewport({ ratio: 1 });
  const place = await figure(charts).boundingBox();

  const violin = (await small(charts, "Violin"))!;
  await tile(charts, "Violin").hover();
  await expect(preview(charts).locator(`[data-plan-hash="${violin}"] canvas`).first()).toBeVisible();
  expect(await figure(charts).getAttribute("data-plan-hash")).toBe(before);
  expect(await figure(charts).boundingBox()).toEqual(place);
  await expect(page.getByRole("button", { name: "Undo edit", exact: true })).toBeDisabled();
  await page.mouse.move(5, 5);
  await expect(preview(charts)).toHaveCount(0);
  expect(await figure(charts).getAttribute("data-plan-hash")).toBe(before);

  // What is missing is told where it is pointed at.
  await tile(charts, "XY").hover();
  await expect(page.getByRole("tooltip")).toHaveText("Needs an XY table");
  await expect(preview(charts)).toHaveCount(0);

  await tile(charts, "Violin").click();
  await page.mouse.move(5, 5);
  await expect(preview(charts)).toHaveCount(0);
  await expect(figure(charts)).toHaveAttribute("data-plan-hash", violin);
  await page.getByRole("button", { name: "Undo: chart type", exact: true }).click();
  await expect(figure(charts)).toHaveAttribute("data-plan-hash", before);
  await expect(tile(charts, "Raw points")).toHaveAttribute("aria-pressed", "true");
});

test("the same by keyboard, and a chosen test goes along", async ({ page }) => {
  const charts = await paste(page);
  await chooseTest(charts, "One-way ANOVA, Tukey-Kramer");
  await expect(charts.getByTestId("chart-result-text")).toContainText("p < 0.0001");
  await tile(charts, "Raw points").focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await expect(tile(charts, "Bar with points")).toBeFocused();
  await expect(preview(charts).locator("canvas").first()).toBeVisible();
  await page.keyboard.press("Enter");
  await expect(tile(charts, "Bar with points")).toHaveAttribute("aria-pressed", "true");
  await expect(preview(charts)).toHaveCount(0);
  await expect(charts.getByTestId("chart-result-text")).toContainText("p < 0.0001");
  await expect(tile(charts, "Bar with points")).toBeFocused();
});

test("on a phone the strip scrolls within itself; a counts table names its own chart", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const charts = await paste(page);
  await expect(strip(charts).locator("img")).toHaveCount(4);
  const [inner, outer] = await strip(charts).evaluate((element) => [element.scrollWidth, element.clientWidth]);
  expect(inner).toBeGreaterThan(outer!);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await tile(charts, "Box with points").click();
  await expect(tile(charts, "Box with points")).toHaveAttribute("aria-pressed", "true");

  await page.goto("/");
  await openEmptyTable(page);
  await openSetup(page);
  await page.getByRole("button", { name: "Counts", exact: true }).click();
  const types = page.getByTestId("chart-types").getByRole("button");
  await expect(types.first()).toHaveText("Count chart");
  await expect(types.first()).toHaveAttribute("aria-pressed", "true");
  await expect(types.nth(1)).toHaveAttribute("aria-disabled", "true");
  await expect(types.nth(1)).toHaveAttribute("title", "Needs a table of measured values");
});
