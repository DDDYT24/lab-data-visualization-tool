import type { Locator, Page } from "@playwright/test";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

async function researchWorkspace(page: Page) {
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${encodeURIComponent(process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY!)}`);
  expect((await unlocked).ok()).toBeTruthy();
  const source = { name: "start.csv", mimeType: "text/csv", buffer: Buffer.from("x,y\n1,2\n") };
  await page.locator('input[type="file"]').setInputFiles(source);
  await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
  await page.getByRole("button", { name: "Research workspace", exact: true }).press("Enter");
  const research = page.getByTestId("research-workspace");
  await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
  return research;
}

const cell = (grid: Locator, row: number, column: number) =>
  grid.locator(`[role="row"][data-id="${row}"] [data-field="c${column}"]`);

test("a column table typed with the keyboard alone becomes a revision and a chart traced to its cells", async ({ page }) => {
  const research = await researchWorkspace(page);
  await research.getByRole("button", { name: "Table", exact: true }).press("Enter");
  const grid = research.getByTestId("research-table-grid");
  const typed = [["Control", "Treated"], ["1.2", "2.3"], ["1.4", "2.1"], ["", "2.6"]];
  for (const [row, values] of typed.entries()) {
    for (const [column, value] of values.entries()) {
      if (!value) continue;
      // Typing on a focused cell opens its editor with that text; Enter keeps it.
      await cell(grid, row, column).focus();
      await page.keyboard.type(value);
      await page.keyboard.press("Enter");
      await expect(cell(grid, row, column)).toHaveText(value);
    }
  }
  await research.getByRole("button", { name: "Preview preparation", exact: true }).press("Enter");
  await expect(research.getByTestId("research-counts")).toContainText("Independent units: 5");
  await expect(research.getByTestId("research-counts")).toContainText("Observations: 5");
  await research.getByRole("button", { name: "Apply preview and save revision" }).first().press("Enter");
  await expect(research.getByText(/^Revision [0-9a-f]{8}$/)).toBeVisible();

  await page.getByRole("tab", { name: "Analysis", exact: true }).press("Enter");
  const charts = page.getByTestId("research-charts");
  await charts.getByRole("button", { name: "Generate and save chart" }).press("Enter");
  await expect(charts.getByTestId("chart-counts")).toContainText("Observations: 5");
  const jsonUrl = await charts.getByRole("link", { name: "Download JSON", exact: true }).getAttribute("href");
  const frozen = await (await page.request.get(jsonUrl!)).json();
  // The table's line 1 is its header, so a value's line is its grid row plus one.
  const traced = frozen.result.points.map((point: { observation: { value: number; lineage: { row: number; column: string }[] } }) =>
    [point.observation.lineage[0].row, point.observation.lineage[0].column, point.observation.value]);
  expect(traced).toEqual(expect.arrayContaining([[2, "Control", 1.2], [3, "Control", 1.4], [4, "Treated", 2.6]]));
  expect(traced).toHaveLength(5);

  // Reopened, the revision gives its table back to the grid.
  await page.reload();
  await page.getByRole("tab", { name: "Data", exact: true }).press("Enter");
  await expect(cell(page.getByTestId("research-table-grid"), 0, 1)).toHaveText("Treated");
  await expect(cell(page.getByTestId("research-table-grid"), 3, 1)).toHaveText("2.6");
});

test("a pasted grouped table gets canonical headers, and a header it cannot read stays to be corrected", async ({ page }) => {
  const research = await researchWorkspace(page);
  await research.getByRole("button", { name: "Table", exact: true }).click();
  await research.getByRole("button", { name: "Grouped", exact: true }).click();
  const grid = research.getByTestId("research-table-grid");
  const paste = (text: string) => cell(grid, 1, 1).evaluate((target, pasted) => {
    const data = new DataTransfer();
    data.setData("text/plain", pasted);
    target.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, text);

  await paste("Time\t\tKO\r\n0 h\t1\t2\r\n");
  await expect(research.getByTestId("research-table-problem")).toHaveText("Name the first column of each group in the header row.");
  await expect(cell(grid, 0, 2)).toHaveText("KO");

  // Spreadsheets copy merged group headers as blanks.
  await paste("Time\tWT\t\t\tKO\tKO\tKO\r\n0 h\t1.1\t1.3\t0.9\t2.4\t2.2\t2.8\r\n24 h\t1.8\t2.1\t1.7\t4.6\t4.1\t\r\n");
  await expect(research.getByTestId("research-table-problem")).toHaveCount(0);
  await expect(grid.locator('[role="row"][data-id="0"]')).toContainText("WT (2)");
  await expect(cell(grid, 0, 6)).toHaveText("KO (3)");
  await research.getByRole("button", { name: "Preview preparation", exact: true }).click();
  await expect(research.getByTestId("research-counts")).toContainText("Independent units: 11");
  await expect(research.getByText("Factor B: Time", { exact: true })).toBeVisible();
  const observations = research.getByRole("table", { name: "Research observations" });
  await expect(observations.getByRole("row").nth(2)).toContainText("WT 1.2");
  await expect(observations.getByRole("row").nth(2)).toContainText("Pasted table: 2, WT (2)");
});
