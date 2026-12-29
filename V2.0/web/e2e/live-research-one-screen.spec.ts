import { expect, test, type Locator, type Page } from "@playwright/test";

import { chooseTest, unlock, openDetails, closeDetails } from "./support/live";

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
const line = (charts: Locator) => charts.getByTestId("chart-result-text");
const hash = (charts: Locator) => charts.getByTestId("render-plan-chart").getAttribute("data-plan-hash");
const cellOf = (page: Page, row: number, column: number) => page.getByTestId("research-table-grid").locator(`[data-id="${row}"] [data-field="c${column}"]`);
async function type(page: Page, row: number, column: number, value: string) {
  await cellOf(page, row, column).click();
  await page.keyboard.type(value);
  await page.keyboard.press("Enter");
}
/** The base of the project's research API, for what the screen leaves out. */
const api = (page: Page) => `/api/v1/projects/${new URL(page.url()).pathname.split("/").at(-1)}/research`;
const saveChart = async (page: Page) => {
  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
};

/** The picture on the clipboard of the page: its bytes' hash as the server would give it, its size, and how much of it is drawn on. */
const copied = (page: Page) => page.evaluate(async () => {
  const [item] = await navigator.clipboard.read();
  const bitmap = await createImageBitmap(await item!.getType("image/png"));
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext("2d")!;
  context.drawImage(bitmap, 0, 0);
  const { data } = context.getImageData(0, 0, bitmap.width, bitmap.height);
  let inked = 0, clear = 0;
  for (let at = 0; at < data.length; at += 4) { if (data[at + 3] !== 255) clear++; if (data[at]! + data[at + 1]! + data[at + 2]! < 720) inked++; }
  const digest = [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  return { types: item!.types, width: bitmap.width, height: bitmap.height, inked, clear, corner: [...data.slice(0, 3)], digest };
});
const pixels = (page: Page, url: string) => page.evaluate(async (address) => {
  const bitmap = await createImageBitmap(await (await fetch(address)).blob());
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), context = canvas.getContext("2d")!;
  context.drawImage(bitmap, 0, 0);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", context.getImageData(0, 0, bitmap.width, bitmap.height).data));
  return [...digest].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}, url);

test("the line under the figure gives the saved analysis, the excluded values and the picture for a slide", async ({ page }) => {
  const charts = await paste(page);
  // Without a test: what is drawn, and its n.
  await expect(line(charts)).toHaveText(/Mean ± SD\s*n = 8, 8, 8/);
  await chooseTest(charts, "One-way ANOVA, Tukey-Kramer");
  await expect(line(charts)).toContainText("p < 0.0001");
  const shown = (await line(charts).innerText()).replace(/\s+/g, " ");
  // Figure and line are both in view, without scrolling.
  for (const part of [charts.getByTestId("render-plan-chart"), charts.getByTestId("chart-result")]) await expect(part).toBeInViewport({ ratio: 1 });
  await expect(charts.getByTestId("chart-comparisons").getByRole("listitem")).toHaveCount(3);
  // The foot of the table: mean and n by column.
  const foot = page.getByTestId("table-foot").getByRole("row");
  await expect(foot).toHaveText([/Mean\s*821.3\s*655.8\s*328.3/, /n\s*8\s*8\s*8/]);

  await saveChart(page);
  await expect(foot).toHaveText([/Mean\s*821.3\s*655.8\s*328.3/, /n\s*8\s*8\s*8/]);
  const { charts: [{ id }] } = await (await page.request.get(`${api(page)}/charts`)).json();
  const { analysis } = await (await page.request.get(`${api(page)}/charts/${id}`)).json();
  const { statistic, df, p } = analysis.result;
  expect(shown).toContain(`F(${df.join(", ")}) = ${Number(statistic.value.toPrecision(4))}, p ${p < 0.0001 ? "< 0.0001" : `= ${p.toPrecision(2)}`}`);
  expect(shown).toContain(`n = ${analysis.groups.map((group: { n: number }) => group.n).join(", ")}`);

  // One value is left out. Until the next p is there, none is shown.
  let release = () => {};
  const held = new Promise<void>((resolve) => { release = resolve; });
  await openDetails(page);
  const observations = page.getByRole("table", { name: "Research observations" });
  await observations.getByRole("row").filter({ hasText: "889" }).getByRole("button", { name: "Select" }).click();
  await page.getByLabel("Exclusion reason").fill("Animal was ill");
  await page.route(/chart-drafts\?.*part=(plan|results)/, async (route) => { await held; await route.continue(); });
  await page.getByRole("button", { name: "Exclude selected observation", exact: true }).click();
  await closeDetails(page);
  await expect(charts.getByTestId("chart-computing")).toHaveText("Computing…");
  await expect(line(charts)).toHaveText(/^One-way ANOVA, Tukey-Kramer\s*Computing…$/);
  await expect(charts.getByTestId("chart-comparisons")).toBeHidden();
  release();
  await expect(line(charts)).toContainText("n = 8, 7, 8");
  await expect(line(charts)).toContainText("p < 0.0001");
  await expect(foot.last()).toHaveText(/n\s*8\s*7\s*8/);
  await line(charts).getByRole("button", { name: /1 excluded/ }).click();
  const list = page.getByRole("dialog", { name: "Excluded values", exact: true });
  await expect(list.getByRole("listitem")).toHaveText([/Drug 1.*889.*Animal was ill/]);
  await page.keyboard.press("Escape");
  await expect(list).toBeHidden();

  // The picture of the unsaved chart: nothing is stored, and it is the one a save gives.
  const before = await (await page.request.get(`${api(page)}/charts`)).json();
  const copy = page.getByRole("button", { name: "Copy figure", exact: true });
  await copy.click();
  await expect(page.getByRole("status").filter({ hasText: "Figure copied" })).toHaveCount(1);
  const picture = await copied(page);
  expect(picture).toMatchObject({ types: ["image/png"], width: 2400, height: 1650, clear: 0, corner: [255, 255, 255] });
  expect(picture.inked).toBeGreaterThan(20_000);
  expect((await (await page.request.get(`${api(page)}/charts`)).json()).charts).toHaveLength(before.charts.length);
  await saveChart(page);
  const { charts: [latest] } = await (await page.request.get(`${api(page)}/charts`)).json();
  expect(await pixels(page, `${api(page)}/charts/${latest.id}/artifact/png`)).toBe(picture.digest);
});

test("a refused clipboard offers the same picture as a file", async ({ page, context }) => {
  await paste(page);
  await context.clearPermissions();
  await page.evaluate(() => { navigator.clipboard.write = () => Promise.reject(new DOMException("denied", "NotAllowedError")); });
  await page.getByRole("button", { name: "Copy figure", exact: true }).click();
  await expect(page.getByText("The clipboard did not take the figure. Download it instead.")).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download PNG", exact: true }).click();
  expect((await download).suggestedFilename()).toBe("figure.png");
});

test("a double click replaces a value, and Download saves the figure and shows its files", async ({ page }, testInfo) => {
  const charts = await paste(page);
  const cell = page.locator('[role=row][data-id="1"] [data-field="c0"]');
  await cell.dblclick();
  await expect(cell.getByRole("textbox")).toBeFocused();
  await page.waitForTimeout(100);
  await page.keyboard.type("777");
  await page.keyboard.press("Enter");
  await expect(cell).toHaveText("777");
  const files = page.getByRole("button", { name: "Download…", exact: true });
  await files.click();
  const png = charts.getByRole("link", { name: "Download PNG", exact: true });
  await expect(png).toBeFocused();
  await expect(png).toBeInViewport({ ratio: 1 });
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  const place = await png.boundingBox();
  await page.waitForLoadState("networkidle");
  expect(await png.boundingBox()).toEqual(place);
  await testInfo.attach("files", { body: await page.screenshot({ path: testInfo.outputPath("files.png") }), contentType: "image/png" });
  // Asked for again, the saved chart is not saved twice.
  await page.evaluate(() => window.scrollTo(0, 0));
  await files.click();
  await expect(png).toBeInViewport({ ratio: 1 });
  expect((await (await page.request.get(`${api(page)}/charts`)).json()).charts).toHaveLength(1);
});

test("steps of the table and of the settings are undone in their order, also after a save", async ({ page }) => {
  const charts = await paste(page);
  await type(page, 1, 0, "777");
  await expect(cellOf(page, 1, 0)).toHaveText("777");
  await chooseTest(charts, "One-way ANOVA, Tukey-Kramer");
  await type(page, 2, 1, "600");
  await expect(cellOf(page, 2, 1)).toHaveText("600");
  const undo = (step: string) => page.getByRole("button", { name: `Undo: ${step}`, exact: true });
  await expect(undo("cell B3")).toBeEnabled();
  await expect(page.getByRole("button", { name: /^Undo/ })).toHaveCount(1);
  await page.keyboard.press("ControlOrMeta+Z");
  await expect(cellOf(page, 2, 1)).toHaveText("632");
  await undo("statistical test").click();
  await expect(charts.getByRole("radio", { name: "None", exact: true })).toBeChecked();
  await expect(cellOf(page, 1, 0)).toHaveText("777");
  await page.keyboard.press("ControlOrMeta+Z");
  await expect(cellOf(page, 1, 0)).toHaveText("797");
  for (const step of ["cell A2", "statistical test", "cell B3"]) await page.getByRole("button", { name: `Redo: ${step}`, exact: true }).click();
  await expect(cellOf(page, 2, 1)).toHaveText("600");

  await expect(line(charts)).toContainText("p < 0.0001");
  await saveChart(page);
  const saved = await hash(charts);
  const { charts: stored } = await (await page.request.get(`${api(page)}/charts`)).json();
  // Back to before the save, as an unsaved change; what was saved stays.
  await undo("cell B3").click();
  await expect(cellOf(page, 2, 1)).toHaveText("632");
  await expect(page.getByTestId("chart-state")).toHaveText("Not saved");
  await expect.poll(() => hash(charts)).not.toBe(saved);
  expect((await (await page.request.get(`${api(page)}/charts`)).json()).charts).toEqual(stored);
  // Forward again, it is the saved one.
  await page.getByRole("button", { name: "Redo: cell B3", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await undo("cell B3").click();
  await page.reload();
  await expect.poll(() => hash(charts)).toBe(saved);
  await expect(cellOf(page, 2, 1)).toHaveText("600");
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await expect(page.getByTestId("table-foot").getByRole("row").last()).toHaveText(/n\s*8\s*8\s*8/);
});
