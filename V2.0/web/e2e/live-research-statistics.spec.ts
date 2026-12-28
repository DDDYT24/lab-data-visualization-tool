import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import type { APIResponse } from "@playwright/test";
import { expect, test } from "./fixtures";
import { chooseTest, openFiles, openPart, titleChart, unlock, openResults, previewPreparation, applyPreparation, takeType } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires isolated local API.");

// R01's design: two groups of eight animals, one value each.
const values = {
  Control: [1.259, 1.481, 1.302, 1.133, 1.592, 1.418, 1.207, 1.366],
  Treated: [1.705, 1.522, 1.938, 1.431, 1.867, 1.612, 1.744, 1.580],
};

test("a chart carries a test: picker, stored results, methods sentence and copy", async ({ page }, testInfo) => {
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await unlock(page);
  const rows = ["animal,group,value"];
  for (const [group, list] of Object.entries(values)) list.forEach((value, i) => rows.push(`${group[0]}${i + 1},${group},${value}`));
  const source = { name: "two-groups.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n") + "\n") };
  const research = await openFiles(page, source);
  await expect(research.getByText(/16 source rows/)).toBeVisible();
  await research.getByRole("button", { name: "Sample, unit, X and other columns" }).click();
  for (const [label, field] of [
    ["Measurement value", "value"], ["Sample ID", "animal"], ["Independent experimental unit", "animal"], ["Group", "group"],
  ]) {
    await research.getByRole("combobox", { name: label, exact: true }).fill(field);
    await research.getByRole("combobox", { name: label, exact: true }).press("Tab");
  }
  await previewPreparation(page);
  await expect(page.getByTestId("research-counts")).toContainText("Observations: 16");
  await applyPreparation(page);
  await page.getByRole("tab", { name: "Data and chart", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  await expect(page.getByRole("button", { name: "Save chart" })).toBeEnabled();

  // Without factor B or x the picker offers no two-factor, repeated or association test.
  const picker = charts.getByTestId("chart-test");
  await expect(picker.getByRole("radio", { name: "None", exact: true })).toBeChecked();
  await expect(picker.getByRole("radio", { name: "Welch's t-test", exact: true })).toBeVisible();
  await picker.getByRole("button", { name: "Other tests", exact: true }).click();
  await expect(picker.getByRole("radio", { name: "One-way ANOVA", exact: true })).toBeVisible();
  await expect(picker.getByRole("radio", { name: "Two-way ANOVA", exact: true })).toHaveCount(0);
  await expect(picker.getByRole("radio", { name: "Pearson correlation", exact: true })).toHaveCount(0);
  await chooseTest(charts, "Welch's t-test");
  await expect(picker.getByRole("button", { name: "What this test assumes", exact: true })).toBeVisible();
  await titleChart(charts, "Tested chart");
  await page.getByRole("button", { name: "Save chart" }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await expect(charts.getByRole("img", { name: "Tested chart", exact: true })).toBeVisible();

  await openResults(charts);
  const results = charts.getByTestId("chart-test-results");
  const table = results.getByRole("table", { name: "Test results", exact: true });
  await expect(table.getByRole("row")).toHaveCount(2);
  await expect(table.getByRole("row").nth(1)).toContainText("Welch's t-test");
  await expect(table.getByRole("row").nth(1)).toContainText("t = −");
  await expect(table.getByRole("row").nth(1)).toContainText("Control 8 · Treated 8");
  await expect(results.getByText(/^Shapiro-Wilk · Control \(n = 8\)/)).toBeVisible();
  const sentence = results.getByTestId("methods-sentence");
  await expect(sentence).toHaveText(/^Welch's t-test \(two-sided\) compared Control with Treated, using one value per independent experimental unit \(n = 8 and 8\)\./);

  // The stored analysis is what the table shows.
  const jsonUrl = await charts.getByRole("link", { name: "Download JSON", exact: true }).getAttribute("href");
  const frozen = await (await page.request.get(jsonUrl!)).json();
  expect(frozen.result.analysis.method).toBe("welch_t");
  expect(frozen.result.analysis.groups).toEqual([{ group: "Control", n: 8 }, { group: "Treated", n: 8 }]);

  await results.getByRole("button", { name: "Copy methods sentence", exact: true }).click();
  await expect(results.getByRole("status")).toHaveText("Copied");
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(await sentence.textContent());

  const scan = await new AxeBuilder({ page }).include('[data-testid="research-charts"]').analyze();
  expect(scan.violations.filter((item) => item.impact === "serious" || item.impact === "critical")).toEqual([]);
  await results.screenshot({ path: testInfo.outputPath("statistics-results.png") });
});

test("repeated measures with readings missing give the mixed model and say so", async ({ page }) => {
  const shots = process.env.LABVIZ_E2E_SCREENSHOTS;
  await unlock(page);
  // R12 without the last readings of three animals on the diet.
  const gone = /^g2-1,Diet,(90|120),|^g2-2,Diet,120,|^g2-3,Diet,(60|90|120),/;
  const text = (await readFile("../contracts/fixtures/v25/R12_time_course.csv", "utf8")).split(/\r?\n/).filter((line) => !gone.test(line)).join("\n");
  const file = { name: "time-course.csv", mimeType: "text/csv", buffer: Buffer.from(text) };
  const json = async (response: APIResponse) => { expect(response.ok(), await response.text()).toBeTruthy(); return response.json(); };
  const { projectId } = await json(await page.request.post("/api/v1/projects/table", { data: { table: null } }));
  const base = `/api/v1/projects/${projectId}/research`;
  const mapping = { value: "glucose", group: "group", sample: "animal", experimentalUnit: "animal", x: "time_min" };
  const { token } = await json(await page.request.post(`${base}/preview`, { multipart: { files: file, plan: JSON.stringify({ mapping }) } }));
  await json(await page.request.post(`${base}/apply`, { data: { token } }));

  await page.goto(`/workspace/${projectId}`);
  await page.getByRole("tab", { name: "Data and chart", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  await expect(page.getByRole("button", { name: "Save chart" })).toBeEnabled();
  const picker = charts.getByTestId("chart-test");
  await expect(picker.getByRole("radio", { name: "Mixed model (REML)", exact: true })).toBeVisible();
  await chooseTest(charts, "Repeated-measures ANOVA");
  await openPart(charts, "test");
  await charts.getByRole("combobox", { name: "Comparisons", exact: true }).click();
  await page.getByRole("option", { name: /each/ }).first().click();
  await page.getByRole("button", { name: "Save chart" }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");

  // What a reader has to know of the test stands under the figure, also while the results are closed.
  await expect(charts.getByTestId("chart-test-mixed")).toContainText("a mixed model was fitted");
  await expect(charts.getByTestId("chart-test-drop-out")).toContainText("3 units have no readings after some level");
  await openResults(charts);
  const results = charts.getByTestId("chart-test-results");
  await expect(results.getByRole("table", { name: "Test results", exact: true }).getByRole("row")).toHaveCount(4);
  await expect(results.getByTestId("methods-sentence")).toContainText("with 6 of 144 readings missing; the groups were compared at each level on the fitted model");
  if (shots) await results.screenshot({ path: `${shots}/mixed-model.png` });
});

test("levels are compared in natural or chosen order and bound to a figure's axis", async ({ page }) => {
  const shots = process.env.LABVIZ_E2E_SCREENSHOTS;
  await unlock(page);
  const days = ["Day 0", "Day 7", "Day 14"];
  const rows = [1, 2, 3, 4, 5].flatMap((mouse) => days.map((day, k) => `M${mouse},M${mouse} ${day},Drug,${day},${10 * k + mouse + (mouse * k) % 3}`));
  const file = { name: "days.csv", mimeType: "text/csv", buffer: Buffer.from(["mouse,reading,group,day,size", ...rows].join("\n")) };
  const json = async (response: APIResponse) => { expect(response.ok(), await response.text()).toBeTruthy(); return response.json(); };
  const { projectId } = await json(await page.request.post("/api/v1/projects/table", { data: { table: null } }));
  const base = `/api/v1/projects/${projectId}/research`;
  const mapping = { value: "size", group: "group", sample: "reading", experimentalUnit: "mouse", factorB: "day" };
  const { token } = await json(await page.request.post(`${base}/preview`, { multipart: { files: file, plan: JSON.stringify({ mapping }) } }));
  await json(await page.request.post(`${base}/apply`, { data: { token } }));

  await page.goto(`/workspace/${projectId}`);
  await page.getByRole("tab", { name: "Data and chart", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  const generate = page.getByRole("button", { name: "Save chart" });
  await expect(generate).toBeEnabled();
  const choose = async (label: string, option: string) => {
    await charts.getByRole("combobox", { name: label, exact: true }).click();
    await page.getByRole("option", { name: option, exact: true }).click();
  };
  await takeType(charts, "Grouped strip");
  await chooseTest(charts, "Repeated-measures ANOVA");
  await openPart(charts, "test");
  await choose("Comparisons", "Each level with the first");
  await generate.click();
  await openResults(charts);
  const results = charts.getByTestId("chart-test-results");
  const compared = results.getByRole("grid").or(results.getByRole("table", { name: "Comparisons", exact: true }));
  await expect(compared.getByRole("row")).toHaveText([/Comparison/, /Drug: \(Day 7\) − \(Day 0\)/, /Drug: \(Day 14\) − \(Day 0\)/]);
  await expect(results.getByTestId("methods-sentence")).toContainText("each level was compared with Day 0 on each unit's own change");
  if (shots) await charts.screenshot({ path: `${shots}/levels-natural.png` });

  await openPart(charts, null);
  // A key does not wait until the chart is saved and its settings can be used again.
  const handle = charts.getByRole("button", { name: "Move Day 7", exact: true });
  await expect(handle).toBeEnabled();
  await handle.press("ArrowUp");
  await expect(charts.getByRole("list", { name: "Order of day", exact: true }).getByRole("listitem")).toHaveText(["Day 7", "Day 0", "Day 14"]);
  await generate.click();
  await expect(compared.getByRole("row")).toHaveText([/Comparison/, /Drug: \(Day 0\) − \(Day 7\)/, /Drug: \(Day 14\) − \(Day 7\)/]);
});
