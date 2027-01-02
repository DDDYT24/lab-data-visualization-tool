import { resolve } from "node:path";
import { expect, test, type Locator, type Page } from "@playwright/test";

import { applyPreparation, chooseTest, openEmptyTable, openFiles, openSetup, previewPreparation, status, unlock } from "./support/live";

test.skip(process.env.LABVIZ_E2E_LIVE !== "1", "Requires the local API and built web app.");
test.use({ permissions: ["clipboard-read", "clipboard-write"], viewport: { width: 1440, height: 900 } });

const TABLE = "Vehicle\tDrug 1\tDrug 10\n797\t703\t341\n866\t632\t290\n800\t646\t403\n792\t540\t288\n736\t889\t365\n801\t610\t313\n920\t655\t275\n858\t571\t351\n";

async function paste(page: Page, table = TABLE) {
  await unlock(page);
  await page.evaluate((text) => navigator.clipboard.writeText(text), table);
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
  await expect(strip(charts).locator("img")).toHaveCount(5);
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
  await expect(strip(charts).locator("img")).toHaveCount(5);
  const [inner, outer] = await strip(charts).evaluate((element) => [element.scrollWidth, element.clientWidth]);
  expect(inner).toBeGreaterThan(outer!);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await tile(charts, "Box with points").click();
  await expect(tile(charts, "Box with points")).toHaveAttribute("aria-pressed", "true");
  // A quick tap on one that cannot be taken says why; a phone has no pointer resting on the strip.
  await page.mouse.move(5, 5);
  await tile(charts, "XY").scrollIntoViewIfNeeded();
  await tile(charts, "XY").dispatchEvent("click");
  await expect(page.getByRole("tooltip")).toHaveText("Needs an XY table");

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

test("a chart of older data is looked at and changed with those data until the current ones are asked for", async ({ page }) => {
  const charts = await paste(page);
  const save = async () => {
    await page.getByRole("button", { name: "Save chart", exact: true }).click();
    await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  };
  await expect(strip(charts).locator("img")).toHaveCount(5);
  const old = (await small(charts, "Violin"))!;
  await save();
  // Another table takes the place of the first, and is saved with a chart of its own.
  await page.locator('[data-id="1"] [data-field="c0"]').click();
  await page.keyboard.type("150");
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("chart-state")).toHaveText("Not saved");
  await save();
  await charts.getByRole("combobox", { name: "Saved charts", exact: true }).click();
  await page.getByRole("option").last().click();
  const notice = charts.getByTestId("chart-older-data");
  await expect(notice).toBeVisible();
  // What is shown before the click is what is there after it: the first table, as a violin.
  await expect.poll(() => small(charts, "Violin")).toBe(old);
  await tile(charts, "Violin").click();
  await page.mouse.move(5, 5);
  await expect(preview(charts)).toHaveCount(0);
  await expect(figure(charts)).toHaveAttribute("data-plan-hash", old);
  await expect(notice).toBeVisible();
  await expect(page.getByRole("button", { name: "Save chart", exact: true })).toBeDisabled();
  await notice.getByRole("button", { name: "Draw with the current data", exact: true }).click();
  await expect(notice).toHaveCount(0);
  await expect(figure(charts)).not.toHaveAttribute("data-plan-hash", old);
  await expect(tile(charts, "Violin")).toHaveAttribute("aria-pressed", "true");
  await save();
});

test("a type is taken by a press during which the first figure comes", async ({ page }) => {
  let draw = () => {};
  const asked = new Promise<void>((done) => { draw = done; });
  await page.route("**/research/chart-drafts?**", async (route) => { await asked; await route.continue(); });
  await unlock(page);
  const research = await openFiles(page, resolve("../contracts/fixtures/v25", "R14_enzyme_kinetics.csv"));
  await research.getByRole("button", { name: "Sample, unit, X and other columns" }).click();
  for (const [name, column] of [["Measurement value", "rate"], ["Sample ID", "replicate"], ["X, a number or date", "substrate_uM"]]) {
    const field = research.getByRole("combobox", { name, exact: true });
    await field.fill(column!);
    await field.press("Tab");
  }
  await previewPreparation(page);
  await applyPreparation(page);

  const charts = page.getByTestId("research-charts");
  const xy = tile(charts, "XY");
  await xy.hover();
  const place = await xy.boundingBox();
  await page.mouse.down();
  draw();
  await expect(figure(charts).locator("canvas").first()).toBeVisible();
  await expect(charts.getByTestId("chart-result")).toBeVisible();
  expect(await xy.boundingBox()).toEqual(place);
  await page.mouse.up();
  await expect(xy).toHaveAttribute("aria-pressed", "true");
});

test("a press takes its type wherever the strip moves, also as the first act after typing in a saved table", async ({ page }) => {
  const charts = await paste(page);
  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await page.locator('[data-id="1"] [data-field="c0"]').click();
  await page.keyboard.type("150");
  // The press ends the edit, and a figure with more to say than the last one moves the strip.
  const violin = tile(charts, "Violin");
  await violin.hover();
  await page.mouse.down();
  await strip(charts).evaluate((list) => { list.style.marginTop = "90px"; });
  await page.mouse.up();
  await expect(violin).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator('[data-id="1"] [data-field="c0"]')).toHaveText(/150/);
  await expect(page.getByTestId("chart-state")).toHaveText("Not saved");
});

test("a file is drawn at once as what it seems to hold", async ({ page }) => {
  await unlock(page);
  const lines = Array.from({ length: 24 }, (_, i) => `${i + 1},${["Placebo", "Low", "High"][i % 3]},${50 + (i * 7) % 11}.5`);
  const research = await openFiles(page, { name: "trial.csv", mimeType: "text/csv", buffer: Buffer.from(["id,arm,weight", ...lines].join("\n")) });
  const charts = page.getByTestId("research-charts");
  await expect(figure(charts)).toBeVisible();
  await expect(tile(charts, "Raw points")).toHaveAttribute("aria-pressed", "true");
  await expect(charts.getByTestId("chart-result")).toContainText("n = 8, 8, 8");
  await expect(research.getByRole("combobox", { name: "Measurement value", exact: true })).toHaveValue("weight");
  await expect(research.getByRole("combobox", { name: "Group", exact: true })).toHaveValue("arm");
  await expect(status(page)).toHaveText("Saved state");
});

test("a pasted curve is read as XY and drawn so; undo makes it a table of groups again", async ({ page }) => {
  const charts = await paste(page, "Time (h)\tControl\tDrug\n0\t1.0\t0.9\n2\t1.6\t2.4\n4\t2.2\t4.9\n8\t2.9\t7.7\n");
  await expect(tile(charts, "XY")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("table-setup")).toContainText("XY");
  await page.getByRole("button", { name: "Undo: table type", exact: true }).click();
  await expect(page.getByTestId("table-setup")).toContainText("Column");
  await expect(tile(charts, "Raw points")).toHaveAttribute("aria-pressed", "true");
});

test("files say in the place of the figure which column a type needs, and lead to its field", async ({ page }) => {
  await unlock(page);
  await openEmptyTable(page);
  await openSetup(page);
  await page.getByRole("button", { name: "Files", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  // Without a named measurement nothing fits.
  await page.getByLabel("Research source files", { exact: true }).setInputFiles({ name: "assay.csv", mimeType: "text/csv", buffer: Buffer.from("reading,other\n1.9,2.4\n1.4,1.1\n1.2,2.2\n2.9,1.7\n2.4,1.2\n2.2,2.9\n") });
  await expect(charts.getByTestId("chart-missing")).toContainText("measurement");
  await expect(strip(charts).locator("[data-fits=true]")).toHaveCount(0);
  await charts.getByRole("button", { name: "Choose the column", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Measurement value", exact: true })).toBeFocused();
  await page.keyboard.type("reading");
  await page.keyboard.press("Escape");
  await tile(charts, "Grouped bar").click();
  await expect(charts.getByTestId("chart-missing")).toContainText("Map second grouping (factor B) in the data");
  await charts.getByRole("button", { name: "Choose the column", exact: true }).click();
  const field = page.getByRole("combobox", { name: "Second grouping (factor B)", exact: true });
  await expect(field).toBeFocused();
  await expect(field).toBeInViewport();
});
