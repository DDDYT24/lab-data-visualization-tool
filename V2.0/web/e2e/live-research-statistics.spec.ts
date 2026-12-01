import AxeBuilder from "@axe-core/playwright";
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
  await research.locator('input[type="file"]').first().setInputFiles(source);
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
