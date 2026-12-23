import { readFile } from "node:fs/promises";

import { expect, test } from "./fixtures";

import { installMockApi } from "./support/mock-api";

test("explains the local processing path and shows the whole problem report", async ({ page }) => {
  await installMockApi(page);
  await page.goto("/help");

  await expect(page.getByRole("heading", { name: "How an upload becomes a chart" })).toBeVisible();
  await expect(page.getByText("FastAPI receives it")).toBeVisible();
  await expect(
    page.getByText(/PNG, SVG, and PDF are generated independently by the Python backend/),
  ).toBeVisible();
  await expect(page.getByText("What is a prediction interval?", { exact: true })).toBeVisible();
  await expect(page.getByText("What is a simultaneous confidence band?", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Report a problem" })).toBeVisible();

  const report = page.getByRole("region", { name: "Text of the report" });
  await expect(report).toContainText("System: Windows 11 (26300)");
  await expect(report).toContainText("project-not-found  404  GET /api/v1/projects/{project_id}/workspace  ×2");
  await expect(report).not.toContainText("project-e2e");
  await page.getByRole("button", { name: "Copy", exact: true }).click();
  await expect(page.getByText("Copied.", { exact: true })).toBeVisible();
});

test("lets users dismiss and recover a local context tip", async ({ page }) => {
  await installMockApi(page);
  await page.goto("/help");

  const tip = page.getByText(/The problem report is prepared on this computer/);
  await expect(tip).toBeVisible();
  await page.getByRole("button", { name: "Dismiss tip" }).click();
  await expect(tip).toHaveCount(0);
  await page.getByRole("button", { name: "Show dismissed tips again" }).click();
  await expect(tip).toBeVisible();
});

test("saves the report as shown and opens the form without any of it in the address", async ({ page }) => {
  await installMockApi(page);
  await page.goto("/help");
  const text = await page.getByRole("region", { name: "Text of the report" }).textContent();

  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save as a file" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("LabViz-problem-report.txt");
  expect(await readFile(await download.path(), "utf-8")).toBe(text);

  await expect(page.getByRole("link", { name: "Open the form on GitHub" })).toHaveAttribute(
    "href", "https://github.com/DDDYT24/lab-data-visualization-tool/issues/new?template=1-problem.yml",
  );
});
