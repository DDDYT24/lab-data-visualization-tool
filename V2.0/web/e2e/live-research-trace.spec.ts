import type { Locator, Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { chooseTest, openPart, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const VALUES = [[797, 703, 341], [866, 632, 290], [800, 646, 1203], [792, 540, 288]];
const TABLE = ["Vehicle\tDrug 1\tDrug 10", ...VALUES.map((row) => row.join("\t"))].join("\r\n");

async function paste(page: Page, table = TABLE) {
  await unlock(page);
  await expect(page.getByRole("grid", { name: "New table", exact: true })).toBeVisible();
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate((value) => navigator.clipboard.writeText(value), table);
  await page.keyboard.press("ControlOrMeta+V");
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
  await expect(page.getByTestId("figure-points")).toHaveCount(1);
  return charts;
}
const hashOf = (charts: Locator) => charts.getByTestId("render-plan-chart").getAttribute("data-plan-hash");
const cell = (page: Page, name: string) => page.locator(`[data-id="${Number(name.slice(1)) - 1}"] [data-field="c${name.charCodeAt(0) - 65}"]`);
/** The cells with a mark, by their names. */
const marked = (page: Page, how = "picked") => page.getByTestId("research-table-grid").locator(`[data-traced=${how}]`).evaluateAll((marks) => marks.map((mark) => {
  const cell = mark.closest<HTMLElement>("[data-field]")!;
  return String.fromCharCode(65 + Number(cell.dataset.field!.slice(1))) + (Number(cell.closest<HTMLElement>("[data-id]")!.dataset.id) + 1);
}).sort());
/** Where the rings are on the page. */
async function rings(page: Page, how = "picked") {
  const box = (await page.getByTestId("traced-points").boundingBox())!;
  const path = page.getByTestId("traced-points").locator(`[data-traced=${how}] path`).first();
  if (!await path.count()) return [];
  return [...(await path.getAttribute("d"))!.matchAll(/M([\d.-]+),([\d.-]+)/g)].map(([, x, y]) => ({ x: box.x + Number(x) + 8, y: box.y + Number(y) }));
}

test("a point leads to its cell, a cell and a range to their points, and a mean and a bracket to theirs", async ({ page }) => {
  const charts = await paste(page);
  await chooseTest(charts, "One-way ANOVA, Tukey-Kramer");
  await expect(charts.getByRole("group", { name: "Marks on the figure", exact: true })).toBeVisible();
  await expect(charts.getByTestId("chart-computing")).toHaveCount(0);
  const drawing = await hashOf(charts);
  // The small drawings of the types, asked for after the test was chosen, are there.
  await expect(charts.getByTestId("chart-types").locator("[data-fits=true]:not([data-current=true])")).toHaveCount(0);
  const asked: string[] = [];
  page.on("request", (request) => { if (request.url().includes("/research/")) asked.push(request.url()); });

  // From the table: a cell, and a range by dragging.
  await cell(page, "C4").click();
  await expect.poll(() => rings(page)).toHaveLength(1);
  const [outlier] = await rings(page);
  await cell(page, "B2").hover();
  await page.mouse.down();
  await cell(page, "C4").hover();
  await page.mouse.up();
  await expect.poll(() => rings(page)).toHaveLength(6);
  expect(await marked(page)).toEqual(["B2", "B3", "B4", "C2", "C3", "C4"]);
  // The focus stays where the range began, and a click with Shift ends it elsewhere.
  await expect(cell(page, "B2")).toBeFocused();
  await cell(page, "B5").click({ modifiers: ["Shift"] });
  expect(await marked(page)).toEqual(["B2", "B3", "B4", "B5"]);
  await expect(cell(page, "B2")).toBeFocused();
  const drug = await rings(page);
  expect(drug).toHaveLength(4);

  // From the figure: pointing at the outlier, then a click on it.
  await page.mouse.move(outlier!.x, outlier!.y);
  await expect.poll(() => marked(page, "pointed")).toEqual(["C4"]);
  await page.mouse.click(outlier!.x, outlier!.y);
  await expect.poll(() => marked(page)).toEqual(["C4"]);
  await expect(charts.getByTestId("chart-selection")).toHaveText("Drug 10, row 4");
  expect(await rings(page)).toEqual([outlier]);

  // A mean: its line is as high as the values are on average, and wider than they are spread.
  const column = (await charts.getByRole("button", { name: "Group Drug 1", exact: true }).boundingBox())!;
  await page.mouse.click(column.x + column.width * 0.7, drug.reduce((sum, { y }) => sum + y, 0) / drug.length);
  const numbers = charts.getByTestId("trace-numbers");
  await expect(numbers.getByRole("combobox", { name: "Result", exact: true })).toHaveText("Drug 1");
  await expect(numbers).toContainText("630.3");
  await expect(numbers).toContainText("B2:B5");
  expect(await marked(page)).toEqual(["B2", "B3", "B4", "B5"]);

  // The highest bracket, between the first group and the last.
  const test = (await charts.getByRole("group", { name: "Parts of the figure", exact: true }).getByRole("button", { name: "Statistical test", exact: true }).boundingBox())!;
  await page.mouse.click(test.x + test.width / 2, test.y + 10);
  await expect(numbers.getByRole("combobox", { name: "Result", exact: true })).toHaveText("Vehicle − (Drug 10)");
  await expect(numbers).toContainText("A2:A5, C2:C5");
  await expect(numbers).toContainText("4 / 4");
  // Nothing of this asked the server for anything, and the drawing is the one that was there.
  expect(asked).toEqual([]);
  expect(await hashOf(charts)).toBe(drawing);
});

test("the way there and back by the keys alone, over an edit, an inserted row and a save", async ({ page }) => {
  const charts = await paste(page);
  const points = page.getByRole("slider", { name: "Points of the figure", exact: true });
  await points.focus();
  await page.keyboard.press("End");
  await page.keyboard.press("ArrowLeft");
  expect(await marked(page)).toEqual(["C4"]);
  await expect(points).toHaveAttribute("aria-valuetext", "Drug 10, 1203, C4");
  // On to the cell, which is corrected at once.
  await page.keyboard.press("Enter");
  await expect(cell(page, "C4")).toBeFocused();
  const before = await rings(page), drawing = await hashOf(charts);
  await page.keyboard.type("303");
  await page.keyboard.press("Enter");
  await expect.poll(() => hashOf(charts)).not.toBe(drawing);
  await page.keyboard.press("ArrowUp");
  await expect.poll(() => rings(page)).toHaveLength(1);
  expect(await rings(page)).not.toEqual(before);
  await page.keyboard.press("Shift+ArrowUp");
  await page.keyboard.press("Shift+ArrowLeft");
  await expect.poll(() => rings(page)).toHaveLength(4);
  expect(await marked(page)).toEqual(["B3", "B4", "C3", "C4"]);
  // A row above moves the cells and what is marked with them.
  await page.getByRole("button", { name: "Row 3", exact: false }).first().click();
  await page.getByRole("menuitem", { name: "Insert row above", exact: true }).click();
  await expect.poll(() => rings(page)).toHaveLength(4);
  expect(await marked(page)).toEqual(["B4", "B5", "C4", "C5"]);

  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await page.reload();
  await expect(points).toHaveCount(1);
  await points.focus();
  await page.keyboard.press("Home");
  await expect(points).toHaveAttribute("aria-valuetext", "Vehicle, 797, A2");
  expect(await marked(page)).toEqual(["A2"]);
  // The part with the results, by the list beside the figure.
  await openPart(charts, "summary");
  await charts.getByTestId("trace-numbers").getByRole("combobox").focus();
  await page.keyboard.press("Enter");
  await page.keyboard.press("End");
  await page.keyboard.press("Enter");
  await expect(charts.getByTestId("trace-numbers")).toContainText("C2");
  await page.keyboard.press("Escape");
  await expect.poll(() => marked(page)).toEqual([]);
});

test("a range is copied as typed, cleared in one step and pasted elsewhere", async ({ page }) => {
  const charts = await paste(page);
  const clipboard = () => page.evaluate(() => navigator.clipboard.readText()).then((text) => text.replaceAll("\r\n", "\n"));
  await cell(page, "B2").click();
  await cell(page, "C4").click({ modifiers: ["Shift"] });
  await page.keyboard.press("ControlOrMeta+C");
  await expect.poll(clipboard).toBe("703\t341\n632\t290\n646\t1203");
  const drawing = await hashOf(charts);
  await page.keyboard.press("Delete");
  await expect(cell(page, "C4")).toHaveText("");
  await expect(cell(page, "B5")).toHaveText("540");
  await expect.poll(() => hashOf(charts)).not.toBe(drawing);
  await page.getByRole("button", { name: "Undo: clear B2:C4", exact: true }).click();
  await expect(cell(page, "C4")).toHaveText("1203");
  await expect.poll(() => hashOf(charts)).toBe(drawing);
  // It goes in where it is pasted, and one cell is copied as before.
  await cell(page, "A2").click();
  await page.keyboard.press("ControlOrMeta+V");
  await expect(cell(page, "B4")).toHaveText("1203");
  await cell(page, "A5").click();
  await page.keyboard.press("ControlOrMeta+C");
  await expect.poll(clipboard).toBe("792");
});

test("the keys mark one point and one cell at a time", async ({ page }) => {
  await paste(page);
  const points = page.getByRole("slider", { name: "Points of the figure", exact: true });
  await cell(page, "B2").click();
  await points.focus();
  for (const [key, name] of [["ArrowRight", "B3"], ["ArrowRight", "B4"], ["ArrowLeft", "B3"], ["Home", "A2"]] as const) {
    await page.keyboard.press(key);
    await expect.poll(() => marked(page)).toEqual([name]);
    expect((await marked(page, "pointed")).filter((other) => other !== name)).toEqual([]);
    expect(await rings(page)).toHaveLength(1);
  }
});
