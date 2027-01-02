import type { Locator, Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { changeRevision, openEmptyTable, openPart, unlock, openResults, status, openDetails, previewPreparation, applyPreparation, details, closeDetails, openSetup } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

async function researchWorkspace(page: Page) {
  await unlock(page);
  return openEmptyTable(page);
}

const cell = (grid: Locator, row: number, column: number) =>
  grid.locator(`[role="row"][data-id="${row}"] [data-field="c${column}"]`);

/** A spreadsheet range on the clipboard, pasted with Ctrl+V on a cell (the first by default). */
async function paste(grid: Locator, text: string, row = 0, column = 0) {
  const page = grid.page();
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate((value) => navigator.clipboard.writeText(value), text);
  await cell(grid, row, column).click();
  await page.keyboard.press("ControlOrMeta+V");
}

/** The grid cell with keyboard focus: its row (-1 for the letters) and column (-1 for row numbers). */
const focused = (page: Page) => page.evaluate(() => {
  const active = document.activeElement;
  const field = active?.closest('[data-testid="research-table-grid"] [data-field]')?.getAttribute("data-field");
  if (!field) return null;
  const id = active!.closest("[data-id]")?.getAttribute("data-id");
  return { row: id ? Number(id) : -1, column: field.startsWith("c") ? Number(field.slice(1)) : -1 };
});

async function moveTo(page: Page, row: number, column: number) {
  const at = (await focused(page))!;
  for (let step = at.row; step !== row; step += Math.sign(row - at.row)) await page.keyboard.press(row > at.row ? "ArrowDown" : "ArrowUp");
  for (let step = at.column; step !== column; step += Math.sign(column - at.column)) await page.keyboard.press(column > at.column ? "ArrowRight" : "ArrowLeft");
  expect(await focused(page)).toEqual({ row, column });
}

test("a column table typed with the keyboard alone becomes a revision and a chart traced to its cells", async ({ page }) => {
  const research = await researchWorkspace(page);
  await research.getByRole("button", { name: "Table", exact: true }).press("Enter");
  const grid = research.getByTestId("research-table-grid");
  // Tab reaches the grid from the entry toggle; arrows move between its cells.
  for (let presses = 0; presses < 20 && !(await focused(page)); presses += 1) await page.keyboard.press("Tab");
  expect(await focused(page)).not.toBeNull();
  const typed = [["Control", "Treated"], ["1.2", "2.3"], ["1.4", "2.1"], ["", "2.6"]];
  for (const [row, values] of typed.entries()) {
    for (const [column, value] of values.entries()) {
      if (!value) continue;
      // Typing on a focused cell opens its editor with that text; Enter keeps it.
      await moveTo(page, row, column);
      await page.keyboard.type(value);
      await page.keyboard.press("Enter");
      await expect(cell(grid, row, column)).toHaveText(value);
    }
  }
  await page.getByRole("button", { name: "Project details", exact: true }).press("Enter");
  await details(page).getByRole("button", { name: "Preview preparation", exact: true }).press("Enter");
  await expect(page.getByTestId("research-counts")).toContainText("Independent units: 5");
  await expect(page.getByTestId("research-counts")).toContainText("Observations: 5");
  await details(page).getByRole("button", { name: "Apply preview and save revision", exact: true }).press("Enter");
  await expect(details(page)).toBeHidden();
  await page.getByRole("button", { name: "Project details", exact: true }).press("Enter");
  await expect(details(page).getByText(/^Applied revision: [0-9a-f]{32}$/)).toBeVisible();
  await page.keyboard.press("Escape");
  // Applying ends once the grid has the revision's table back.
  await expect(status(page)).toHaveText("Saved state");

  await page.getByRole("tab", { name: "Data and chart", exact: true }).press("Enter");
  const charts = page.getByTestId("research-charts");
  await page.getByRole("button", { name: "Save chart" }).press("Enter");
  await openResults(charts);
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
  await page.getByRole("tab", { name: "Data and chart", exact: true }).press("Enter");
  await expect(cell(page.getByTestId("research-table-grid"), 0, 1)).toHaveText("Treated");
  await expect(cell(page.getByTestId("research-table-grid"), 3, 1)).toHaveText("2.6");
});

test("a pasted grouped table gets canonical headers, and a header it cannot read stays to be corrected", async ({ page }) => {
  const research = await researchWorkspace(page);
  await research.getByRole("button", { name: "Table", exact: true }).click();
  await research.getByRole("button", { name: "Grouped", exact: true }).click();
  const grid = research.getByTestId("research-table-grid");

  await paste(grid, "Time\t\tKO\r\n0 h\t1\t2\r\n");
  await expect(cell(grid, 0, 2)).toHaveText("KO");
  await previewPreparation(page);
  await closeDetails(page);
  await expect(research.getByTestId("research-table-problem")).toHaveText("Name the first column of each group in the header row.");
  await expect(cell(grid, 0, 2)).toHaveText("KO");

  // Spreadsheets copy merged group headers as blanks.
  await paste(grid, "Time\tWT\t\t\tKO\tKO\tKO\r\n0 h\t1.1\t1.3\t0.9\t2.4\t2.2\t2.8\r\n24 h\t1.8\t2.1\t1.7\t4.6\t4.1\t\r\n");
  await expect(research.getByTestId("research-table-status")).toContainText("21 cells pasted");
  await previewPreparation(page);
  await expect(page.getByTestId("research-counts")).toContainText("Independent units: 11");
  await expect(details(page).getByText("Second grouping (factor B): Time", { exact: true })).toBeVisible();
  const observations = page.getByRole("table", { name: "Research observations" });
  await expect(observations.getByRole("row").nth(2)).toContainText("WT 1.2");
  await expect(observations.getByRole("row").nth(2)).toContainText("Pasted table: 2, WT (2)");
  // The batch label reaches every observation.
  await expect(observations.getByRole("row").nth(2)).toContainText("Pasted table / — / —");

  await closeDetails(page);
  await expect(research.getByTestId("research-table-problem")).toHaveCount(0);
  await expect(grid.locator('[role="row"][data-id="0"]')).toContainText("WT (2)");
  await expect(cell(grid, 0, 6)).toHaveText("KO (3)");
});

test("the grid follows undo and redo, and a reopened table keeps its exclusions", async ({ page }) => {
  const research = await researchWorkspace(page);
  await research.getByRole("button", { name: "Table", exact: true }).click();
  const grid = research.getByTestId("research-table-grid");
  /** The applied revision, as the details name it. */
  const revision = async () => {
    await openDetails(page);
    const name = (await details(page).getByText(/^Applied revision: [0-9a-f]{32}$/).textContent())!;
    await closeDetails(page);
    return name;
  };
  const data = page.getByRole("tab", { name: "Data and chart", exact: true });
  const counts = page.getByTestId("research-counts");
  const type = async (row: number, column: number, value: string) => {
    await cell(grid, row, column).click();
    await page.keyboard.type(value);
    await page.keyboard.press("Enter");
    await expect(cell(grid, row, column)).toHaveText(value);
  };

  await paste(grid, "WT\tKO\r\n1\t2\r\n3\t4\r\n");
  await previewPreparation(page);
  await applyPreparation(page);
  const first = await revision();
  await type(2, 1, "9");
  await previewPreparation(page);
  await applyPreparation(page);
  expect(await revision()).not.toBe(first);

  await changeRevision(page, "Undo research change");
  expect(await revision()).toBe(first);
  await expect(page.getByText("The data changed, so undo starts again from here.")).toBeVisible();
  await expect(cell(grid, 2, 1)).toHaveText("4");
  await changeRevision(page, "Redo");
  await expect(cell(grid, 2, 1)).toHaveText("9");

  await openDetails(page);
  await page.getByRole("table", { name: "Research observations" }).getByRole("button", { name: "Select" }).first().click();
  await details(page).getByLabel("Exclusion reason").fill("Pipetting error");
  await details(page).getByRole("button", { name: "Exclude selected observation" }).click();
  await previewPreparation(page);
  await applyPreparation(page);
  await openDetails(page);
  await expect(counts).toContainText("Excluded: 1");

  // Reopened, the exclusion stays with its cell: through a change to the table's details, to
  // another cell, to the cell itself and to the rows around it, and through a save.
  await page.reload();
  await data.click();
  const out = grid.locator(".labviz-struck");
  await expect(out).toHaveText(["1"]);
  await openSetup(page);
  await research.getByLabel("Unit of the values").fill("mg");
  await type(2, 0, "8");
  await type(1, 0, "5");
  await research.getByRole("button", { name: "Row 2: insert or delete" }).click();
  await page.getByRole("menuitem", { name: "Insert row above" }).click();
  await type(1, 0, "6");
  await expect(out).toHaveText(["5"]);
  await previewPreparation(page);
  await expect(counts).toContainText("Excluded: 1");
  await expect(page.getByTestId("research-exclusions-dropped")).toHaveCount(0);
  await expect(page.getByRole("table", { name: "Research observations" }).getByRole("row").filter({ hasText: "Pipetting error" })).toContainText("Pasted table: 3, WT");
  await applyPreparation(page);
  await page.reload();
  await data.click();
  await expect(out).toHaveText(["5"]);

  // A range pasted over it with a row more does not say which value is which.
  await paste(grid, "WT\tKO\r\n6\t\r\n7\t7\r\n5\t2\r\n8\t9\r\n");
  await expect(research.getByTestId("research-table-status")).toContainText("1 exclusion was removed");
  await expect(out).toHaveCount(0);
  await page.getByRole("button", { name: "Undo: paste at A1", exact: true }).click();
  await expect(out).toHaveText(["5"]);

  // The row takes its exclusion with it.
  await research.getByRole("button", { name: "Row 3: insert or delete" }).click();
  await page.getByRole("menuitem", { name: "Delete row" }).click();
  await previewPreparation(page);
  await expect(counts).toContainText("Excluded: 0");
});

test("edits of the grid, a chart's settings and a figure are taken back where they were made", async ({ page }) => {
  const shots = process.env.LABVIZ_E2E_SCREENSHOTS;
  const research = await researchWorkspace(page);
  await research.getByRole("button", { name: "Table", exact: true }).click();
  const grid = research.getByTestId("research-table-grid");
  await paste(grid, "WT\tKO\r\n1\t2\r\n3\t4\r\n");
  await cell(grid, 2, 1).click();
  await page.keyboard.type("9");
  // In the open cell editor the keys are the field's own.
  await page.keyboard.press("ControlOrMeta+Z");
  await page.keyboard.type("9");
  await page.keyboard.press("Enter");
  await expect(cell(grid, 2, 1)).toHaveText(/9$/);
  await expect(page.getByRole("button", { name: "Undo: cell B3", exact: true })).toBeEnabled();
  if (shots) await grid.locator("xpath=..").screenshot({ path: `${shots}/undo-grid.png` });
  await cell(grid, 1, 0).click();
  await page.keyboard.press("ControlOrMeta+Z");
  await expect(cell(grid, 2, 1)).toHaveText("4");
  await page.keyboard.press("ControlOrMeta+Z");
  await expect(cell(grid, 0, 0)).toHaveText("Group A");
  await page.keyboard.press("ControlOrMeta+Y");
  await expect(cell(grid, 2, 1)).toHaveText("4");
  await previewPreparation(page);
  await applyPreparation(page);
  await expect(status(page)).toHaveText("Saved state");
  await page.getByRole("tab", { name: "Data and chart", exact: true }).click();
  // The step stands, and the saved table is what it leads back from.
  await expect(page.getByRole("button", { name: "Undo: paste at A1", exact: true })).toBeEnabled();
  const charts = page.getByTestId("research-charts");
  await openPart(charts, "summary");
  const summary = charts.getByRole("combobox", { name: "Summary mark", exact: true });
  await summary.click();
  await page.getByRole("option", { name: "Mean ± SD", exact: true }).click();
  await page.getByRole("button", { name: "Save chart" }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await openResults(charts);
  await expect(charts.getByTestId("chart-counts")).toContainText("Observations: 4");
  // Saving keeps the steps; the keys act on the control that has the focus.
  await summary.focus();
  await page.keyboard.press("ControlOrMeta+Z");
  await expect(summary).toHaveText("Automatic");
  if (shots) await charts.screenshot({ path: `${shots}/undo-chart.png` });
  await page.keyboard.press("ControlOrMeta+Shift+Z");
  await expect(summary).toHaveText("Mean ± SD");

  await page.getByRole("tab", { name: "Figures", exact: true }).click();
  const board = page.getByTestId("figure-workspace");
  await board.getByRole("combobox", { name: "Chart for panel A", exact: true }).click();
  await page.getByRole("option").filter({ hasNotText: "From another project" }).last().click();
  await page.getByRole("button", { name: "Save new layout revision" }).click();
  await expect(board.getByTestId("figure-save-state")).toHaveText("Saved locally");
  if (shots) await board.screenshot({ path: `${shots}/undo-figure.png` });
  await page.getByRole("button", { name: "Undo: chart of panel A", exact: true }).click();
  await expect(board.getByTestId("figure-save-state")).toHaveText("Unsaved layout");
  // The button clicked is disabled now, so nothing has the focus.
  await page.keyboard.press("ControlOrMeta+Y");
  await expect(board.getByTestId("figure-save-state")).toHaveText("Saved locally");
});
