import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import type { APIResponse } from "@playwright/test";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires isolated local API.");

// R01's design: two groups of eight animals, one value each.
const values = {
  Control: [1.259, 1.481, 1.302, 1.133, 1.592, 1.418, 1.207, 1.366],
  Treated: [1.705, 1.522, 1.938, 1.431, 1.867, 1.612, 1.744, 1.580],
};

test("a chart carries a test: picker, stored results, methods sentence and copy", async ({ page }, testInfo) => {
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  const rows = ["animal,group,value"];
  for (const [group, list] of Object.entries(values)) list.forEach((value, i) => rows.push(`${group[0]}${i + 1},${group},${value}`));
  const source = { name: "two-groups.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n") + "\n") };
  await page.locator('input[type="file"]').setInputFiles(source);
  await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  const research = page.getByTestId("research-workspace");
  await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
  await research.locator('input[type="file"][accept^=".csv"]').first().setInputFiles(source);
  await expect(research.getByText(/16 source rows/)).toBeVisible();
  await research.getByRole("button", { name: "More metadata, limits and experimental records" }).click();
  for (const [label, field] of [
    ["Measurement value", "value"], ["Sample ID", "animal"], ["Independent experimental unit", "animal"], ["Group", "group"],
  ]) {
    await research.getByRole("combobox", { name: label, exact: true }).fill(field);
    await research.getByRole("combobox", { name: label, exact: true }).press("Tab");
  }
  await research.getByRole("button", { name: "Preview preparation", exact: true }).click();
  await expect(research.getByTestId("research-counts")).toContainText("Observations: 16");
  await research.getByRole("button", { name: "Apply preview and save revision" }).click();
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByRole("button", { name: "Generate and save chart" })).toBeEnabled();

  // Without factor B or x the picker offers no two-factor, repeated or association test.
  const picker = charts.getByTestId("chart-test");
  await picker.getByRole("combobox").first().click();
  await expect(page.getByRole("option", { name: "Welch's t-test", exact: true })).toBeVisible();
  await expect(page.getByRole("option", { name: "Two-way ANOVA", exact: true })).toHaveCount(0);
  await expect(page.getByRole("option", { name: "Pearson correlation", exact: true })).toHaveCount(0);
  await page.getByRole("option", { name: "Welch's t-test", exact: true }).click();
  await expect(picker.getByRole("button", { name: "What this test assumes", exact: true })).toBeVisible();
  await charts.getByRole("textbox", { name: "Chart title", exact: true }).fill("Tested chart");
  await charts.getByRole("button", { name: "Generate and save chart" }).click();
  await expect(charts.getByRole("img", { name: "Tested chart", exact: true })).toBeVisible();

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
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  // R12 without the last readings of three animals on the diet.
  const gone = /^g2-1,Diet,(90|120),|^g2-2,Diet,120,|^g2-3,Diet,(60|90|120),/;
  const text = (await readFile("../contracts/fixtures/v25/R12_time_course.csv", "utf8")).split(/\r?\n/).filter((line) => !gone.test(line)).join("\n");
  const file = { name: "time-course.csv", mimeType: "text/csv", buffer: Buffer.from(text) };
  const json = async (response: APIResponse) => { expect(response.ok(), await response.text()).toBeTruthy(); return response.json(); };
  const upload = await json(await page.request.post("/api/v1/projects", { multipart: { file: { ...file, buffer: Buffer.from("x,y\n1,2\n") } } }));
  await expect.poll(async () => (await json(await page.request.get(`/api/v1/jobs/${upload.job.id}`))).stage).toBe("ready");
  const base = `/api/v1/projects/${upload.projectId}/research`;
  const mapping = { value: "glucose", group: "group", sample: "animal", experimentalUnit: "animal", x: "time_min" };
  const { token } = await json(await page.request.post(`${base}/preview`, { multipart: { files: file, plan: JSON.stringify({ mapping }) } }));
  await json(await page.request.post(`${base}/apply`, { data: { token } }));

  await page.goto(`/workspace/${upload.projectId}`);
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByRole("button", { name: "Generate and save chart" })).toBeEnabled();
  const picker = charts.getByTestId("chart-test");
  await picker.getByRole("combobox").first().click();
  await expect(page.getByRole("option", { name: "Mixed model (REML)", exact: true })).toBeVisible();
  await page.getByRole("option", { name: "Repeated-measures ANOVA", exact: true }).click();
  await picker.getByRole("combobox", { name: "Comparisons", exact: true }).click();
  await page.getByRole("option", { name: /each/ }).first().click();
  await charts.getByRole("button", { name: "Generate and save chart" }).click();

  const results = charts.getByTestId("chart-test-results");
  await expect(results.getByTestId("chart-test-mixed")).toContainText("a mixed model was fitted");
  await expect(results.getByTestId("chart-test-drop-out")).toContainText("3 units have no readings after some level");
  await expect(results.getByRole("table", { name: "Test results", exact: true }).getByRole("row")).toHaveCount(4);
  await expect(results.getByTestId("methods-sentence")).toContainText("with 6 of 144 readings missing; the groups were compared at each level on the fitted model");
  if (shots) await results.screenshot({ path: `${shots}/mixed-model.png` });
});

test("levels are compared in natural or chosen order and bound to a figure's axis", async ({ page }) => {
  const shots = process.env.LABVIZ_E2E_SCREENSHOTS;
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  const days = ["Day 0", "Day 7", "Day 14"];
  const rows = [1, 2, 3, 4, 5].flatMap((mouse) => days.map((day, k) => `M${mouse},M${mouse} ${day},Drug,${day},${10 * k + mouse + (mouse * k) % 3}`));
  const file = { name: "days.csv", mimeType: "text/csv", buffer: Buffer.from(["mouse,reading,group,day,size", ...rows].join("\n")) };
  const json = async (response: APIResponse) => { expect(response.ok(), await response.text()).toBeTruthy(); return response.json(); };
  const upload = await json(await page.request.post("/api/v1/projects", { multipart: { file: { ...file, buffer: Buffer.from("x,y\n1,2\n") } } }));
  await expect.poll(async () => (await json(await page.request.get(`/api/v1/jobs/${upload.job.id}`))).stage).toBe("ready");
  const base = `/api/v1/projects/${upload.projectId}/research`;
  const mapping = { value: "size", group: "group", sample: "reading", experimentalUnit: "mouse", factorB: "day" };
  const { token } = await json(await page.request.post(`${base}/preview`, { multipart: { files: file, plan: JSON.stringify({ mapping }) } }));
  await json(await page.request.post(`${base}/apply`, { data: { token } }));

  await page.goto(`/workspace/${upload.projectId}`);
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  const generate = charts.getByRole("button", { name: "Generate and save chart" });
  await expect(generate).toBeEnabled();
  const choose = async (label: string, option: string) => {
    await charts.getByRole("combobox", { name: label, exact: true }).click();
    await page.getByRole("option", { name: option, exact: true }).click();
  };
  await choose("Chart family", "Grouped strip");
  await choose("Statistical test", "Repeated-measures ANOVA");
  await choose("Comparisons", "Each level with the first");
  await generate.click();
  const results = charts.getByTestId("chart-test-results");
  const compared = results.getByRole("grid").or(results.getByRole("table", { name: "Comparisons", exact: true }));
  await expect(compared.getByRole("row")).toHaveText([/Comparison/, /Drug: \(Day 7\) − \(Day 0\)/, /Drug: \(Day 14\) − \(Day 0\)/]);
  await expect(results.getByTestId("methods-sentence")).toContainText("each level was compared with the first on each unit's own change");
  if (shots) await charts.screenshot({ path: `${shots}/levels-natural.png` });

  await choose("Order of day", "Day 7");
  await generate.click();
  await expect(compared.getByRole("row")).toHaveText([/Comparison/, /Drug: \(Day 0\) − \(Day 7\)/, /Drug: \(Day 14\) − \(Day 7\)/]);
});
