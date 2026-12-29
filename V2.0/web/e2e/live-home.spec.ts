import { readFile } from "node:fs/promises";
import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { openEmptyTable, openFiles, unlock, status, details, openDetails } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const cells = (page: Page) => page.getByTestId("research-table-grid").locator('[role="row"][data-id]')
  .evaluateAll((rows) => rows.map((row) => [...row.querySelectorAll('[data-field^="c"]')].map((cell) => cell.textContent)));

async function paste(page: Page, text: string) {
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate((value) => navigator.clipboard.writeText(value), text);
  await page.keyboard.press("ControlOrMeta+V");
}

const projectOf = (page: Page) => new URL(page.url()).pathname.split("/").at(-1)!;
/** A project's entry on the home screen: other specs make projects at the same time. */
const recent = (page: Page, projectId: string) => page.locator(`[data-testid="recent-project"][href*="${projectId}"]`);

test("cells copied from a spreadsheet are pasted on the home screen and become a chart", async ({ page }) => {
  await unlock(page);
  await expect(page.getByRole("grid", { name: "New table", exact: true })).toBeVisible();
  await paste(page, "WT\tKO\r\n1.2\t2.1\r\n1.4\t2.6\r\n1.1\t2.4\r\n");
  await expect(status(page)).toHaveText("Saved state");
  expect(await cells(page)).toEqual([["WT", "KO"], ["1.2", "2.1"], ["1.4", "2.6"], ["1.1", "2.4"]]);
  await page.getByRole("button", { name: "Save chart", exact: true }).click();
  await expect(page.getByTestId("chart-state")).toHaveText("Saved");
  await expect(page.getByTestId("research-charts").getByTestId("render-plan-chart").locator("canvas").first()).toBeVisible();

  // The chart is the project's picture on the home screen, and the way back to it.
  const own = recent(page, projectOf(page));
  await Promise.all([
    page.waitForResponse((r) => r.url().endsWith("/api/v1/projects") && r.ok()),
    page.getByRole("link", { name: "LabViz" }).first().click(),
  ]);
  await expect(own.locator("img")).toHaveJSProperty("naturalWidth", 480);
  await own.click();
  await expect(page.getByRole("tab", { name: "Data and chart", exact: true })).toHaveAttribute("aria-selected", "true");
});

test("a pasted table that cannot be saved yet arrives whole, with the reason", async ({ page, expectConsoleError }) => {
  await unlock(page);
  await paste(page, "1\t2\n3\t4");
  const research = page.getByTestId("research-workspace");
  await expect(research.getByRole("status").filter({ hasText: /numbers .*column names/i })).toBeVisible();
  expect(await cells(page)).toEqual([["1", "2"], ["3", "4"]]);

  expectConsoleError(/422/);
  await page.goto("/");
  await expect(page.getByTestId("examples")).toBeVisible();
  await paste(page, "WT\tKO\nhigh\t2\n3\t4");
  await expect(research.getByRole("alert").first()).toBeVisible();
  expect(await cells(page)).toEqual([["WT", "KO"], ["high", "2"], ["3", "4"]]);
});

test("a table that was never saved comes back with its deleted project", async ({ page, expectConsoleError }) => {
  expectConsoleError(/422/);
  await unlock(page);
  await expect(page.getByTestId("examples")).toBeVisible();
  await paste(page, "WT\tKO\nhigh\t2\n3\t4");
  await expect(page.getByTestId("research-workspace").getByRole("alert").first()).toBeVisible();
  const project = projectOf(page);
  await page.getByRole("link", { name: "LabViz" }).first().click();
  await page.getByRole("link", { name: "Projects", exact: true }).click();
  const card = page.locator(".MuiPaper-root").filter({ has: page.locator(`a[href*="${project}"]`) }).last();
  await card.getByRole("button", { name: /^Actions for / }).click();
  await page.getByRole("menuitem", { name: "Delete project" }).click();
  await expect(page.getByRole("dialog")).toContainText("until LabViz is closed");
  await page.getByRole("dialog").getByRole("button", { name: "Delete", exact: true }).click();
  await page.getByRole("button", { name: "Undo", exact: true }).click();
  await page.locator(`a[href*="${project}"]`).first().click();
  await expect(page.getByTestId("research-table-grid")).toBeVisible();
  expect(await cells(page)).toEqual([["WT", "KO"], ["high", "2"], ["3", "4"]]);
});

test("a refused paste is still there after leaving, until it is saved or discarded", async ({ page, expectConsoleError }) => {
  expectConsoleError(/422/);
  await unlock(page);
  await expect(page.getByTestId("examples")).toBeVisible();
  await paste(page, "WT\tKO\nhigh\t2\n3\t4");
  const research = page.getByTestId("research-workspace");
  await expect(research.getByRole("alert").first()).toBeVisible();
  const own = recent(page, projectOf(page));
  const reopen = async () => {
    await page.getByRole("link", { name: "LabViz" }).first().click();
    await own.click();
    await expect(page.getByTestId("research-table-grid")).toBeVisible();
  };
  await reopen();
  expect(await cells(page)).toEqual([["WT", "KO"], ["high", "2"], ["3", "4"]]);
  await expect(research.getByRole("alert").first()).toBeVisible();

  // What was put right since is kept as well.
  await page.getByRole("gridcell", { name: "high", exact: true }).dblclick();
  await page.keyboard.press("ControlOrMeta+A");
  await page.keyboard.type("5");
  await page.keyboard.press("Enter");
  await reopen();
  expect(await cells(page)).toEqual([["WT", "KO"], ["5", "2"], ["3", "4"]]);

  await openDetails(page);
  await details(page).getByRole("button", { name: /^Discard/ }).click();
  await page.getByRole("dialog", { name: "Discard preparation draft?", exact: true }).getByRole("button", { name: /^Discard/ }).click();
  await expect(status(page)).toHaveText("Saved state");
  await reopen();
  expect((await cells(page)).flat()).not.toContain("WT");
});

test("a file that was opened and not applied is offered again", async ({ page }) => {
  await unlock(page);
  const research = await openFiles(page, { name: "again.csv", mimeType: "text/csv", buffer: Buffer.from("group,note\nA,late\nB,early\n") });
  await expect(research.getByText("again.csv · 2 source rows")).toBeVisible();
  const own = recent(page, projectOf(page));
  await page.goBack();
  await own.click();
  await expect(research.getByText("again.csv · 2 source rows")).toBeVisible();
});

test("looking at the home screen leaves the order and the times of the projects", async ({ page }) => {
  await unlock(page);
  const own: string[] = [];
  for (const name of ["First", "Second"]) {
    const table = { tableType: "column", cells: [["A", "B"], ["1", "4"], ["2", "5"]] };
    const { projectId } = await (await page.request.post("/api/v1/projects/table", { data: { title: name, table } })).json();
    const base = `/api/v1/projects/${projectId}/research`;
    const { revisionId } = await (await page.request.get(base)).json();
    expect((await page.request.post(base + "/charts", { data: { revisionId, spec: {} } })).ok()).toBeTruthy();
    own.push(projectId);
  }
  const listed = async (): Promise<[string, string][]> => (await (await page.request.get("/api/v1/projects")).json()).projects
    .filter((item: { id: string }) => own.includes(item.id)).map((item: { id: string; updatedAt: string }) => [item.id, item.updatedAt]);
  const before = await listed();
  expect(before.map(([id]) => id)).toEqual([own[1], own[0]]);
  for (const id of own) {
    await page.goto("/");
    for (const shown of own) await expect(recent(page, shown).locator("img")).toHaveJSProperty("naturalWidth", 480);
    await recent(page, id).click();
    await expect(page.getByTestId("research-charts").getByTestId("render-plan-chart").first()).toBeVisible();
    await page.waitForLoadState("networkidle");
    expect(await listed()).toEqual(before);
  }
});

test("an empty table needs no file, is renamed in place and found again under its name", async ({ page }) => {
  await unlock(page);
  await openEmptyTable(page);
  const name = page.getByRole("textbox", { name: "Project name", exact: true });
  await expect(name).toHaveValue("Untitled table");
  await name.fill("Thrown away");
  await name.press("Escape");
  await expect(name).toHaveValue("Untitled table");
  const title = `Western blot ${Date.now()}`;
  await name.fill(title);
  await Promise.all([page.waitForResponse((r) => r.url().endsWith("/title") && r.ok()), name.press("Enter")]);
  await page.goBack();
  await page.getByTestId("recent-projects").getByText(title).click();
  // Not the name it had when it was opened before.
  await expect(name).toHaveValue(title);
  await page.waitForLoadState("networkidle");
  await expect(name).toHaveValue(title);
  await page.goto("/history");
  await page.getByRole("article").or(page.locator("main")).filter({ hasText: title }).getByRole("link", { name: "Continue editing" }).first().click();
  await expect(name).toHaveValue(title);
  await expect(page.getByTestId("research-table-grid")).toBeVisible();
});

test("a chosen file is the file used: Excel, text and Prism open without being asked for again", async ({ page }) => {
  await unlock(page);
  const research = await openFiles(page, { name: "plate.xlsx", mimeType: "application/octet-stream",
    buffer: await readFile("../api/tests/fixtures/workbooks/title_merged_hidden.xlsx") });
  await expect(page.getByRole("dialog", { name: "Which row holds the column names?" })).toContainText("plate.xlsx");

  for (const [file, text] of [["runs.txt", "group\tvalue\nA\t1\nB\t2\n"], ["runs.tsv", "group\tvalue\nA\t1\nB\t2\n"], ["runs.csv", "group,value\nA,1\nB,2\n"]]) {
    await page.goto("/");
    await openFiles(page, { name: file, mimeType: "text/plain", buffer: Buffer.from(text) });
    await expect(research.getByText(`${file} · 2 source rows`)).toBeVisible();
    await expect(page.getByRole("textbox", { name: "Project name", exact: true })).toHaveValue("runs");
  }

  // The longest name Windows allows: its title is cut, and nothing runs out of the page.
  await page.goto("/");
  await openFiles(page, { name: `${"n".repeat(251)}.csv`, mimeType: "text/csv", buffer: Buffer.from("group,value\nA,1\nB,2\n") });
  await expect(research.getByText(`${"n".repeat(251)}.csv · 2 source rows`)).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Project name", exact: true })).toHaveValue("n".repeat(200));
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);

  await page.goto("/");
  await openFiles(page, { name: "survival.pzfx", mimeType: "application/octet-stream", buffer: await readFile("../api/tests/fixtures/prism/survival.pzfx") });
  await expect(research.getByTestId("research-prism-status")).toContainText("Three groups");
});

for (const [example, tab] of [["Three groups and a control test (synthetic example)", "Data and chart"], ["Six panels for a journal page (synthetic example)", "Figures"]]) {
  test(`one click opens the finished example "${example}" as a project of one's own`, async ({ page }) => {
    test.setTimeout(120_000);
    await unlock(page);
    const card = page.getByRole("region", { name: "Examples" }).getByRole("button", { name: example });
    await expect(card.locator("img")).toHaveJSProperty("complete", true);
    await card.click();
    await expect(card.getByRole("progressbar")).toBeVisible();
    await expect(page.getByRole("tab", { name: tab, exact: true })).toHaveAttribute("aria-selected", "true", { timeout: 60_000 });
    await expect(page.getByRole("textbox", { name: "Project name", exact: true })).toHaveValue(example);
    const drawing = tab === "Figures" ? page.getByRole("img", { name: "Saved composed figure", exact: true })
      : page.getByTestId("research-charts").getByTestId("render-plan-chart").locator("canvas").first();
    await expect(drawing).toBeVisible({ timeout: 60_000 });
  });
}
