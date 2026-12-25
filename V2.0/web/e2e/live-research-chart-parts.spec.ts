import type { Locator, Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { chooseTest, openPart, unlock, openResults, openSetup } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const TABLE = "Vehicle\tDrug 1\tDrug 10\r\n797\t703\t341\r\n866\t632\t290\r\n800\t646\t403\r\n792\t540\t288\r\n";

async function paste(page: Page, table = TABLE) {
  await unlock(page);
  await expect(page.getByRole("grid", { name: "New table", exact: true })).toBeVisible();
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate((value) => navigator.clipboard.writeText(value), table);
  await page.keyboard.press("ControlOrMeta+V");
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();
  return charts;
}

/** The parts of the figure lie over it as buttons that let the pointer through to the canvas. */
const partOf = (charts: Locator, name: string) => charts.getByRole("group", { name: "Parts of the figure", exact: true }).getByRole("button", { name, exact: true });
async function clickPart(page: Page, charts: Locator, name: string, down = 0.5) {
  await partOf(charts, name).scrollIntoViewIfNeeded();
  const box = (await partOf(charts, name).boundingBox())!;
  await page.mouse.click(box.x + box.width / 2, box.y + box.height * down);
}
const hashOf = (charts: Locator) => charts.getByTestId("render-plan-chart").getAttribute("data-plan-hash");
/** Does something that changes the figure and waits for the next drawing. */
async function redrawn(charts: Locator, change: () => Promise<unknown>) {
  const before = await hashOf(charts);
  await change();
  await expect.poll(() => hashOf(charts)).not.toBe(before);
}
/** Each comparison with its difference, whatever the order of the rows. */
const differences = async (charts: Locator) => (await charts.getByRole("table", { name: "Comparisons", exact: true }).getByRole("row").allInnerTexts())
  .slice(1).map((row) => row.split("\t").slice(0, 2).join(" ").replace(/\s+/g, " ")).sort();

test("a part of the figure is clicked, its settings change it, and the groups are ordered by key and by hand", async ({ page }) => {
  const charts = await paste(page);
  const groups = charts.getByRole("list", { name: "Order of groups", exact: true }).getByRole("listitem");
  const names = async () => (await groups.allInnerTexts()).map((text) => text.replace(/\s*Control$/, "").trim());
  expect(await names()).toEqual(["Vehicle", "Drug 1", "Drug 10"]);
  await chooseTest(charts, "One-way ANOVA, Tukey-Kramer");
  await openResults(charts);
  await expect(charts.getByRole("table", { name: "Comparisons", exact: true })).toBeVisible();
  const compared = await differences(charts);
  expect(compared).toHaveLength(3);

  // The title: it is typed at once.
  await clickPart(page, charts, "Title");
  await expect(charts.getByRole("textbox", { name: "Chart title", exact: true })).toBeFocused();
  await redrawn(charts, () => page.keyboard.type("Tumour volume"));
  // The value axis.
  await clickPart(page, charts, "Value axis");
  await expect(charts.getByRole("textbox", { name: "Name of the measurement", exact: true })).toBeFocused();
  await redrawn(charts, () => page.keyboard.type("Volume"));
  // The place beside the table is the same setting.
  await expect(page.getByTestId("table-setup")).toContainText("Volume");
  await openSetup(page);
  await expect(page.getByRole("textbox", { name: "Measurement", exact: true })).toHaveValue("Volume");
  // A group by its name under the axis, and its colour.
  await clickPart(page, charts, "Group Drug 1", 0.98);
  await expect(charts.getByRole("heading", { name: "Drug 1", exact: true })).toBeVisible();
  await redrawn(charts, () => charts.getByLabel("Colour", { exact: true }).fill("#cc3366"));
  // The error bars, by keyboard, and back to where the key was pressed.
  await partOf(charts, "Error bars").focus();
  await page.keyboard.press("Enter");
  await expect(charts.getByRole("heading", { name: "Error bars", exact: true })).toBeFocused();
  await redrawn(charts, async () => {
    await charts.getByRole("combobox", { name: "Summary mark", exact: true }).click();
    await page.getByRole("option", { name: "Mean ± SEM", exact: true }).click();
  });
  await page.keyboard.press("Escape");
  await expect(partOf(charts, "Error bars")).toBeFocused();
  await expect(charts.getByRole("button", { name: "SEM", exact: true })).toHaveAttribute("aria-pressed", "true");

  // By keyboard, then by hand; no difference is turned around.
  await charts.getByRole("button", { name: "Move Drug 10", exact: true }).focus();
  await redrawn(charts, () => page.keyboard.press("ArrowUp"));
  expect(await names()).toEqual(["Vehicle", "Drug 10", "Drug 1"]);
  await expect(charts.getByRole("button", { name: "Move Drug 10", exact: true })).toBeFocused();
  await expect(charts.getByTestId("chart-computing")).toHaveCount(0);
  expect(await differences(charts)).toEqual(compared);
  await groups.nth(2).scrollIntoViewIfNeeded();
  const from = (await groups.nth(2).boundingBox())!, to = (await groups.nth(0).boundingBox())!;
  await redrawn(charts, async () => {
    await page.mouse.move(from.x + 90, from.y + from.height / 2);
    await page.mouse.down();
    await page.mouse.move(to.x + 90, to.y + to.height / 2, { steps: 12 });
    await page.mouse.up();
  });
  expect(await names()).toEqual(["Drug 1", "Vehicle", "Drug 10"]);
  // Dropping is no click on the group.
  await expect(charts.getByTestId("chart-part")).toHaveCount(0);
  await expect(charts.getByTestId("chart-computing")).toHaveCount(0);
  expect(await differences(charts)).toEqual(compared);

  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  const project = new URL(page.url()).pathname.split("/").at(-1);
  const { charts: [saved] } = await (await page.request.get(`/api/v1/projects/${project}/research/charts`)).json();
  expect(saved.spec).toMatchObject({ title: "Tumour volume", valueTitle: "Volume", summary: "mean_sem", groupOrder: ["Drug 1", "Vehicle", "Drug 10"] });
  const last = await hashOf(charts);
  await page.reload();
  await expect.poll(() => hashOf(charts)).toBe(last);
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  expect(await names()).toEqual(["Drug 1", "Vehicle", "Drug 10"]);
  await openResults(charts);
  expect(await differences(charts)).toEqual(compared);
  // The colour chosen is still the group's own choice.
  await openPart(charts, null);
  await groups.nth(0).getByRole("button", { name: "Drug 1", exact: true }).click();
  await expect(charts.getByLabel("Colour", { exact: true })).toHaveValue("#cc3366");
  await expect(charts.getByRole("button", { name: "Automatic", exact: true })).toBeVisible();
});

test("the comparisons of the test are marked on the figure, in the preview as in the exports", async ({ page }) => {
  const charts = await paste(page);
  // Nobody named the figure: its place asks for a name, and the name of the chart kind is not drawn.
  await expect(charts.getByRole("img", { name: "Raw points", exact: true })).toBeVisible();
  await expect(charts.getByRole("group", { name: "Marks on the figure", exact: true })).toHaveCount(0);
  await redrawn(charts, () => chooseTest(charts, "One-way ANOVA, Tukey-Kramer"));
  await expect(partOf(charts, "Statistical test")).toHaveCount(1);
  const marks = charts.getByRole("group", { name: "Marks on the figure", exact: true });
  await expect(marks.getByRole("button", { name: "All", exact: true })).toHaveAttribute("aria-pressed", "true");
  await openResults(charts);
  await expect(charts.getByRole("table", { name: "Comparisons", exact: true })).toBeVisible();
  // Another label needs no other comparison, so the brackets never leave the figure.
  await redrawn(charts, () => charts.getByRole("button", { name: "Stars", exact: true }).click());
  await expect(partOf(charts, "Statistical test")).toHaveCount(1);
  await redrawn(charts, () => marks.getByRole("button", { name: "Control only", exact: true }).click());
  // A bracket leads to the test it shows the result of.
  await clickPart(page, charts, "Statistical test", 0.1);
  await expect(charts.getByRole("button", { name: "All settings", exact: true })).toBeVisible();
  await openPart(charts, null);
  await expect(charts.getByTestId("chart-computing")).toHaveCount(0);
  const shown = await hashOf(charts);
  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  expect(await hashOf(charts)).toBe(shown);
  const base = `/api/v1/projects/${new URL(page.url()).pathname.split("/").at(-1)}/research/charts`;
  const { charts: [saved] } = await (await page.request.get(base)).json();
  expect(saved.spec).toMatchObject({ title: "", marks: { show: "control", label: "stars" }, countLabels: "n", wording: "plain" });
  const plan = await (await page.request.get(`${base}/${saved.id}/plan`)).json();
  expect(plan.planHash).toBe(shown);
  const labels = plan.panels[0].notes.map((note: { label: string }) => note.label);
  expect(labels).toHaveLength(2);
  const svg = await (await page.request.get(`${base}/${saved.id}/artifact/svg`)).text();
  for (const text of [...labels, "n = 4", "Mean ± SD", "**** ≤ 0.0001"]) expect(svg).toContain(text);
  for (const text of ["obs=", "Raw points", "Grouped raw points", "Observations="]) expect(svg).not.toContain(text);
});

test("a chart of an earlier version keeps its order, colours and numbers when its title changes", async ({ page }) => {
  await paste(page);
  const charts = page.getByTestId("research-charts");
  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  const base = `/api/v1/projects/${new URL(page.url()).pathname.split("/").at(-1)}/research`;
  const { charts: [now] } = await (await page.request.get(`${base}/charts`)).json();
  // As V2.5 stored it: none of the choices that came later is made.
  const older = { schemaVersion: 1, kind: "grouped_strip", title: "Of 2.5", locale: "en", summary: "mean_sd", summaryUnit: "experimental_unit",
    test: { method: "one_way_anova", comparisons: "tukey", unit: "experimental_unit" },
    groupOrder: null, levelOrder: null, comparisonOrder: null, palette: null, errorLabel: null, jitterMethod: null, valueTitle: null,
    marks: null, countLabels: null, wording: null };
  const created = await page.request.post(`${base}/charts`, { data: { revisionId: now.revisionId, spec: older } });
  expect(created.ok(), await created.text()).toBe(true);
  const { id } = await created.json();
  const plan = async (chart: string) => (await page.request.get(`${base}/charts/${chart}/plan`)).json();
  await page.reload();
  await charts.getByRole("combobox", { name: "Saved charts", exact: true }).click();
  await page.getByRole("option", { name: /Of 2\.5/ }).click();
  await expect(charts.getByRole("img", { name: "Of 2.5", exact: true })).toBeVisible();
  // Its groups are listed as it draws them.
  await expect(charts.getByRole("list", { name: "Order of groups", exact: true }).getByRole("listitem")).toHaveText([/^Drug 1/, /^Drug 10/, /^Vehicle/]);
  const compared = await differences(charts);
  await redrawn(charts, async () => { await openPart(charts, "title"); await charts.getByRole("textbox", { name: "Chart title", exact: true }).fill("Renamed"); });
  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  expect(await differences(charts)).toEqual(compared);
  const { charts: [renamed] } = await (await page.request.get(`${base}/charts`)).json();
  expect(renamed.spec.title).toBe("Renamed");
  const [before, after] = [await plan(id), await plan(renamed.id)];
  expect({ ...after.panels[0], title: "" }).toEqual({ ...before.panels[0], title: "" });
});

test("on a phone an open part leaves the figure in view", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const charts = await paste(page);
  await clickPart(page, charts, "Title");
  const field = charts.getByRole("textbox", { name: "Chart title", exact: true });
  await expect(field).toBeFocused();
  await redrawn(charts, () => field.fill("Tumour volume"));
  await expect(field).toBeInViewport();
  await expect(partOf(charts, "Title")).toBeInViewport();
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);
});
