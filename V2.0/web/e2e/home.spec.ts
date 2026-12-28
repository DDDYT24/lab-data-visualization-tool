import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { installMockApi } from "./support/mock-api";

const cell = (page: Page, row: number, column: number) => page.locator(`[data-cell="${row}-${column}"]`);

for (const [language, heading, language2] of [["zh-CN", "示例", "zh"], ["en-US", "Examples", "en"], ["de-DE", "Examples", "en"]] as const) {
  test.describe(`a system in ${language}`, () => {
    test.use({ locale: language });

    test("speaks that language on the first start and keeps the one chosen", async ({ page }) => {
      await installMockApi(page);
      await page.goto("/");
      await expect(page.locator("html")).toHaveAttribute("lang", language2);
      await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
      await page.getByLabel(/^(Language|语言)$/).click();
      await page.getByRole("option", { name: language2 === "zh" ? "English" : "中文" }).click();
      await expect(page.locator("html")).toHaveAttribute("lang", language2 === "zh" ? "en" : "zh");
      await page.reload();
      await expect(page.locator("html")).toHaveAttribute("lang", language2 === "zh" ? "en" : "zh");
    });
  });
}

test("the empty table is typed into and left with the keyboard alone", async ({ page, expectConsoleError }) => {
  expectConsoleError(/503/);
  const sent: unknown[] = [];
  await installMockApi(page);
  await page.route("**/api/v1/projects/table", (route) => {
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 503, json: { code: "test-stop", message: "Stopped by the test." } });
  });
  await page.goto("/");
  await expect(cell(page, 0, 0)).toBeFocused();
  // Untouched, the table is one stop on the way to the buttons.
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Open file" })).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(cell(page, 0, 0)).toBeFocused();

  await page.keyboard.type("WT");
  await page.keyboard.press("Tab");
  await page.keyboard.type("KO");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.type("2,5");
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowLeft");
  await expect(cell(page, 1, 0)).toBeFocused();
  await page.keyboard.type("1");
  await page.keyboard.press("Enter");
  await expect(cell(page, 2, 0)).toBeFocused();

  await page.getByRole("button", { name: "Use this table" }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main").getByRole("alert")).toHaveText("Stopped by the test.");
  expect(sent).toMatchObject([{ locale: "en", table: { tableType: "column", cells: [["WT", "KO"], ["1", "2,5"]] } }]);
  // Nothing typed is lost by a failure.
  await expect(cell(page, 1, 1)).toHaveValue("2,5");
});

test("an example says how far its drawing is, and why it stopped", async ({ page }) => {
  await installMockApi(page);
  const job = (stage: string, progress: number, errorCode: string | null = null) =>
    ({ apiVersion: "v1", id: "job-example", projectId: "example-e2e", stage, progress, message: "Drawing.", errorCode });
  await page.route("**/api/v1/examples/six-panels/projects", (route) => route.fulfill({ json: {
    apiVersion: "v1", projectId: "example-e2e", title: "Six panels", storageMode: "saved-local", description: "", currentRevisionId: null,
    source: { kind: "example", name: "Six panels", size: 0, mediaType: "text/csv", sheetName: null, availableSheets: [], headerRow: null },
    job: job("queued", 0), expiresAt: null,
  } }));
  let now = job("profiling", 50);
  await page.route("**/api/v1/jobs/job-example", (route) => route.fulfill({ json: now }));
  await page.goto("/");
  const examples = page.getByRole("region", { name: "Examples" });
  await expect(examples).toContainText("Synthetic data");
  await expect(examples.getByRole("button")).toHaveCount(6);
  await expect(examples.locator("img")).toHaveCount(6);
  await examples.getByRole("button", { name: "Six panels for a journal page (synthetic example)" }).click();
  await expect(examples.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50");
  await expect(examples.getByRole("button").first()).toBeDisabled();
  now = job("failed", 50, "processing-interrupted");
  await expect(examples.getByRole("alert")).toBeVisible();
  await expect(examples.getByRole("progressbar")).toHaveCount(0);
  await expect(examples.getByRole("button").first()).toBeEnabled();
  await expect(page).toHaveURL(/\/$/);
});

test("a dropped JSON file is refused by name, and nothing leads to the quick plot", async ({ page }) => {
  await installMockApi(page);
  await page.goto("/");
  await expect(page.getByTestId("examples")).toBeVisible();
  const drop = async (type: string) => page.evaluate((name) => {
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(new File(['[{"time":0,"response":1}]'], "runs.json", { type: "application/json" }));
    document.body.dispatchEvent(new DragEvent(name, { bubbles: true, cancelable: true, dataTransfer }));
  }, type);
  await drop("dragover");
  await expect(page.getByTestId("home-dropzone")).not.toHaveCSS("transform", "none");
  await drop("drop");
  await expect(page.getByRole("alert").filter({ hasText: "CSV, TSV or TXT" })).toBeVisible();
  await expect(page).toHaveURL(/\/$/);
  await expect(page.locator('a[href*="workspace=quick"]')).toHaveCount(0);
});

test("typed cells are still there after another project was opened", async ({ page }) => {
  await installMockApi(page, { authenticated: true });
  await page.goto("/");
  await cell(page, 0, 0).fill("WT");
  await cell(page, 1, 0).fill("1.5");
  await page.getByTestId("recent-project").click();
  await expect(page).toHaveURL(/\/workspace\//);
  await page.goBack();
  await expect(cell(page, 1, 0)).toHaveValue("1.5");
  await page.getByTestId("recent-project").click();
  await expect(page).toHaveURL(/\/workspace\//);
  await page.getByRole("link", { name: "LabViz" }).first().click();
  await expect(cell(page, 0, 0)).toHaveValue("WT");

  // A reload would lose them, so the browser asks first.
  const asked = page.waitForEvent("dialog");
  await Promise.all([asked.then((dialog) => { expect(dialog.type()).toBe("beforeunload"); return dialog.accept(); }), page.reload()]);
  await expect(cell(page, 0, 0)).toHaveValue("");
});

for (const motion of ["reduce", "no-preference"] as const) {
  test(`what answers the pointer ${motion === "reduce" ? "stands still under reduced motion" : "moves"}`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: motion });
    await installMockApi(page, { authenticated: true });
    await page.goto("/");
    await expect(page.getByTestId("examples").getByRole("button")).toHaveCount(6);
    const parts = [page.getByTestId("home-dropzone").getByRole("button"), page.getByTestId("recent-project"), page.getByTestId("examples").getByRole("button")];
    for (const part of (await Promise.all(parts.map((found) => found.all()))).flat()) {
      const moved = motion === "reduce" ? expect(part) : expect(part).not;
      await part.hover();
      await moved.toHaveCSS("transform", "none");
      await page.mouse.down();
      await expect.poll(() => part.evaluate((element) => element.matches(":active"))).toBe(true);
      await moved.toHaveCSS("transform", "none");
      // Released elsewhere, nothing is opened.
      await page.mouse.move(2, 2);
      await page.mouse.up();
      await expect(part).toHaveCSS("transform", "none");
    }
  });
}

for (const scheme of ["light", "dark"] as const) {
  test(`the home screen fits and is accessible in ${scheme}`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme, reducedMotion: "reduce" });
    await installMockApi(page, { authenticated: true });
    for (const width of [1440, 900, 390]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto("/");
      await expect(page.getByTestId("recent-project")).toHaveCount(1);
      await expect(page.getByTestId("examples").getByRole("button")).toHaveCount(6);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
      const { violations } = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
      expect(violations).toEqual([]);
    }
  });
}
