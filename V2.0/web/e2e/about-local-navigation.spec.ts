import { expect, test } from "./fixtures";

import { installMockApi } from "./support/mock-api";

test("About shows a synthetic figure, leads to the examples and to feedback", async ({ page }) => {
  await installMockApi(page);
  await page.goto("/");
  await page.getByRole("link", { name: "About", exact: true }).first().click();
  await expect(page).toHaveURL(/\/about$/);
  await expect(page.getByRole("heading", { name: "About LabViz" })).toBeVisible();
  const figure = page.getByRole("img", { name: "Six panels made by LabViz from synthetic data" });
  await figure.scrollIntoViewIfNeeded();
  await expect.poll(() => figure.evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(0);
  await expect(page.getByRole("link", { name: "Email liyutao982@gmail.com" })).toHaveAttribute(
    "href", "mailto:liyutao982@gmail.com",
  );
  await page.getByRole("link", { name: "start page" }).click();
  await expect(page.getByRole("heading", { name: "Examples" })).toBeVisible();
});

test("New analysis from history is ready for a paste", async ({ page }) => {
  await installMockApi(page, { history: "saved" });
  await page.goto("/history");
  await page.getByRole("link", { name: "New analysis" }).last().click();
  await expect(page).toHaveURL(/\/#import$/);
  await expect(page.getByRole("textbox", { name: "Name of column 1" })).toBeFocused();
});
