import type { Locator, Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { chooseTest, openPart, openResults, titleChart, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const LONG = "Compound A with an inhibitor of the pathway";
const VALUES = [[797, 703, 341], [866, 632, 290], [800, 646, 1203], [792, 540, 288]];
const TABLE = [["Vehicle", LONG, "Drug 10"], ...VALUES].map((row) => row.join("\t")).join("\r\n");

async function paste(page: Page) {
  await unlock(page);
  await expect(page.getByRole("grid", { name: "New table", exact: true })).toBeVisible();
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate((value) => navigator.clipboard.writeText(value), TABLE);
  await page.keyboard.press("ControlOrMeta+V");
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
  return charts;
}
const hashOf = (charts: Locator) => charts.getByTestId("render-plan-chart").getAttribute("data-plan-hash");
async function redrawn(charts: Locator, change: () => Promise<unknown>) {
  const before = await hashOf(charts);
  await change();
  await expect.poll(() => hashOf(charts)).not.toBe(before);
  await expect(charts.getByTestId("chart-computing")).toHaveCount(0);
}
const direction = (charts: Locator, name: "Vertical" | "Horizontal") => charts.getByRole("group", { name: "Direction", exact: true }).getByRole("button", { name, exact: true });
const boxOf = async (charts: Locator, part: string) => {
  const target = charts.getByRole("group", { name: "Parts of the figure", exact: true }).getByRole("button", { name: part, exact: true });
  await target.scrollIntoViewIfNeeded();
  return (await target.boundingBox())!;
};
const research = (page: Page) => `/api/v1/projects/${new URL(page.url()).pathname.split("/").at(-1)}/research`;

test("a chart is laid on its side with one setting; its parts, points and brackets answer there, and it is saved so", async ({ page }) => {
  const charts = await paste(page);
  await redrawn(charts, () => chooseTest(charts, "One-way ANOVA, Tukey-Kramer"));
  const upright = await hashOf(charts);
  await redrawn(charts, () => direction(charts, "Horizontal").click());
  await expect(direction(charts, "Horizontal")).toHaveAttribute("aria-pressed", "true");

  // The groups are rows, the first at the top, and each is found by its name at the left.
  const rows = [await boxOf(charts, "Group Vehicle"), await boxOf(charts, `Group ${LONG}`), await boxOf(charts, "Group Drug 10")];
  for (const row of rows) expect(row.width).toBeGreaterThan(3 * row.height);
  expect(rows[0]!.y).toBeLessThan(rows[1]!.y);
  expect(rows[1]!.y).toBeLessThan(rows[2]!.y);
  await page.mouse.click(rows[1]!.x + 30, rows[1]!.y + rows[1]!.height / 2);
  await expect(charts.getByRole("heading", { name: LONG, exact: true })).toBeVisible();
  await openPart(charts, null);
  // The values stand below, and their axis opens there.
  const axis = await boxOf(charts, "Value axis");
  expect(axis.y).toBeGreaterThan(rows[2]!.y + rows[2]!.height - 10);
  await page.mouse.click(axis.x + axis.width / 2, axis.y + axis.height / 2);
  await expect(charts.getByRole("textbox", { name: "Name of the measurement", exact: true })).toBeFocused();
  await redrawn(charts, () => page.keyboard.type("Volume"));
  await openPart(charts, null);

  // A cell leads to its point: the outlier is far right in the last row, and a click on it leads back.
  await page.locator('[data-id="3"] [data-field="c2"]').click();
  const ring = page.getByTestId("traced-points").locator("[data-traced=picked] path").first();
  await expect(ring).toHaveCount(1);
  const layer = (await page.getByTestId("traced-points").boundingBox())!;
  const [, x, y] = /M([\d.-]+),([\d.-]+)/.exec((await ring.getAttribute("d"))!)!;
  const point = { x: layer.x + Number(x) + 8, y: layer.y + Number(y) };
  expect(point.y).toBeGreaterThan(rows[2]!.y);
  expect(point.x).toBeGreaterThan(axis.x + axis.width / 2);
  await page.locator('[data-id="1"] [data-field="c0"]').click();
  await page.mouse.click(point.x, point.y);
  await expect(charts.getByTestId("chart-selection")).toHaveText("Drug 10, row 4");
  // The bracket furthest right compares the first group with the last.
  const brackets = await boxOf(charts, "Statistical test");
  await page.mouse.click(brackets.x + brackets.width - 8, brackets.y + brackets.height / 2);
  await expect(charts.getByTestId("trace-numbers").getByRole("combobox", { name: "Result", exact: true })).toHaveText("Vehicle − (Drug 10)");
  await openPart(charts, null);

  // The list keeps the order of the rows.
  await charts.getByRole("button", { name: "Move Drug 10", exact: true }).focus();
  await redrawn(charts, () => page.keyboard.press("ArrowUp"));
  expect((await boxOf(charts, "Group Drug 10")).y).toBeLessThan((await boxOf(charts, `Group ${LONG}`)).y);
  // Zoomed in, the drawing is the same plan, and the rows grow.
  const whole = await boxOf(charts, "Group Drug 10"), drawn = await hashOf(charts);
  await charts.getByRole("button", { name: "Zoom in", exact: true }).click();
  await expect.poll(async () => (await boxOf(charts, "Group Drug 10")).height).toBeGreaterThan(whole.height);
  expect(await hashOf(charts)).toBe(drawn);

  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  const { charts: [saved] } = await (await page.request.get(`${research(page)}/charts`)).json();
  expect(saved.spec.orientation).toBe("horizontal");
  for (const format of ["png", "svg", "pdf"]) expect((await page.request.get(`${research(page)}/charts/${saved.id}/artifact/${format}`)).ok()).toBe(true);
  await page.reload();
  await expect.poll(() => hashOf(charts)).toBe(drawn);
  await expect(direction(charts, "Horizontal")).toHaveAttribute("aria-pressed", "true");
  // Upright again, with the order and the title chosen since: no numbers have changed.
  await openResults(charts);
  const numbers = await charts.getByRole("table", { name: "Comparisons", exact: true }).innerText();
  await redrawn(charts, () => direction(charts, "Vertical").click());
  expect(await charts.getByRole("table", { name: "Comparisons", exact: true }).innerText()).toBe(numbers);
  expect(await hashOf(charts)).not.toBe(upright);
  await page.getByRole("button", { name: "Undo: direction", exact: true }).click();
  await expect(direction(charts, "Horizontal")).toHaveAttribute("aria-pressed", "true");
});

test("a kind that does not fit is not taken and the direction stays", async ({ page }) => {
  const charts = await paste(page);
  await redrawn(charts, () => direction(charts, "Horizontal").click());
  // Paired change needs samples, pairs and times, which a column table has not (since the review of M3c).
  await expect(charts.getByTestId("chart-types").getByRole("button", { name: "Paired change", exact: true })).toHaveAttribute("aria-disabled", "true");
  await expect(direction(charts, "Horizontal")).toHaveAttribute("aria-pressed", "true");
  await expect(charts.getByTestId("chart-computing")).toHaveCount(0);
});

test("a figure takes a lying chart beside an upright one; its axes, lines and drags are as they are seen", async ({ page, expectConsoleError }, testInfo) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1440, height: 1000 });
  const charts = await paste(page);
  const save = async (title: string) => {
    await titleChart(charts, title);
    await page.getByRole("button", { name: "Save chart", exact: true }).click();
    await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  };
  await save("Standing bars");
  await redrawn(charts, () => direction(charts, "Horizontal").click());
  await save("Lying bars");
  await page.getByRole("tab", { name: "Figures", exact: true }).click();
  const board = page.getByTestId("figure-workspace"), canvas = board.getByTestId("figure-canvas");
  const pick = async (label: string, option: RegExp | string) => {
    await page.getByRole("combobox", { name: label, exact: true }).click();
    await page.getByRole("option", { name: option, exact: typeof option === "string" }).click();
  };
  await pick("Panel count", "2");
  await pick("Chart for panel A", /Lying bars/);
  await pick("Chart for panel B", /Standing bars/);
  const part = (name: string) => canvas.getByRole("button", { name, exact: true });
  const box = async (name: string) => (await part(name).boundingBox())!;
  await expect(part("Y axis of panel B")).toBeVisible();
  // The groups of the lying panel stand at its left, as its Y axis, and the values below.
  const plot = await box("Panel A"), side = await box("Y axis of panel A"), below = await box("X axis of panel A");
  expect(side.x + side.width).toBeLessThan(plot.x + 12);
  expect(below.y).toBeGreaterThan(plot.y + plot.height - 12);
  await part("Y axis of panel A").click();
  const editor = page.getByTestId("figure-panel-editor");
  await expect(editor.locator('[data-figure-field="xAxis"]')).toHaveText(/Y axis.*Categories/);

  // A vertical line is at a value here: it is drawn upright and moves sideways only.
  await editor.getByRole("button", { name: "Add annotation to panel A", exact: true }).click();
  await page.getByRole("menuitem", { name: "Vertical line", exact: true }).click();
  await expect(part("Annotation 1 of panel A")).toBeVisible();
  await expect(canvas.getByRole("progressbar")).toHaveCount(0);
  const line = await box("Annotation 1 of panel A");
  expect(line.height).toBeGreaterThan(4 * line.width);
  const place = editor.getByRole("textbox", { name: "X", exact: true });
  const value = Number(await place.inputValue());
  await page.mouse.move(line.x + line.width / 2, line.y + line.height / 2);
  await page.mouse.down();
  await page.mouse.move(line.x + line.width / 2 + 60, line.y + line.height / 2 + 40, { steps: 6 });
  await page.mouse.up();
  await expect.poll(async () => Number(await place.inputValue())).toBeGreaterThan(value);
  await expect(canvas.getByRole("progressbar")).toHaveCount(0);
  const moved = await box("Annotation 1 of panel A");
  expect(moved.x - line.x).toBeGreaterThan(55);
  expect(moved.x - line.x).toBeLessThan(65);
  expect(Math.abs(moved.y - line.y)).toBeLessThan(2);
  await page.screenshot({ path: testInfo.outputPath("figure-lying-and-standing.png"), fullPage: true });

  const committed = page.waitForResponse((response) => response.request().method() === "POST" && response.url().endsWith("/research/figure-boards?deferArtifacts=true"));
  await page.getByRole("button", { name: "Save new layout revision" }).click();
  const saved = `${research(page)}/figure-boards/${(await (await committed).json()).id}`;
  await expect.poll(async () => (await (await page.request.get(saved)).json()).artifactState, { timeout: 60_000 }).toBe("ready");
  const plan = await (await page.request.get(`${saved}/plans/A`)).json();
  expect(plan.panels[0]).toMatchObject({ orientation: "horizontal", notes: [{ kind: "hline" }] });
  await board.getByRole("button", { name: "Interactive panels", exact: true }).click();
  await expect(board.getByTestId("render-plan-chart")).toHaveCount(2);
  await page.screenshot({ path: testInfo.outputPath("figure-lying-interactive.png"), fullPage: true });

  // Panels that lie differently have no axis in common, and the figure says why.
  expectConsoleError(/422/);
  await board.getByRole("button", { name: "Figure appearance and shared axes", exact: true }).click();
  await pick("Axis sharing", "Shared Y");
  await expect(page.getByText("Panels that share the y axis need the same meaning, unit and categories, and charts that lie or stand the same way.").first()).toBeVisible();
});

test("on a phone long names stand beside their rows and nothing is wider than the page", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const charts = await paste(page);
  await redrawn(charts, () => direction(charts, "Horizontal").click());
  const row = await boxOf(charts, `Group ${LONG}`), figure = (await charts.getByTestId("render-plan-chart").boundingBox())!;
  expect(row.x).toBeGreaterThanOrEqual(figure.x);
  expect(row.x + row.width).toBeLessThanOrEqual(figure.x + figure.width);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
});
