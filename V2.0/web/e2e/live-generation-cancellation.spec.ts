import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires an isolated local API.");

async function openProject(page: Page) {
  await page.emulateMedia({ reducedMotion: "reduce" });
  const unlocked = page.waitForResponse((response) => response.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBe(true);
  await page.locator('input[type="file"]').setInputFiles({
    name: "cancellation.csv", mimeType: "text/csv",
    buffer: Buffer.from("time,response\n0,1\n1,2\n2,4\n3,6\n4,8\n"),
  });
  await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
}

async function checkWidth(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true);
}

for (const width of [1440, 390]) {
  test.describe(`${width}px`, () => {
    test.use({ viewport: { width, height: 1000 } });

    test("cancel a real figure build and publish the same revision on retry", async ({ page }, testInfo) => {
      await openProject(page);
      const projectId = new URL(page.url()).pathname.split("/").at(-1);
      const base = `/api/v1/projects/${projectId}/research`;
      const captured = await page.request.post(base + "/figure-sources?panel=1");
      expect(captured.ok(), await captured.text()).toBe(true);
      await page.getByRole("button", { name: "Research workspace", exact: true }).click();
      await page.getByRole("tab", { name: "Figures", exact: true }).click();
      const board = page.getByTestId("figure-workspace");
      const chart = board.getByRole("combobox", { name: "Chart for panel A", exact: true });
      await expect(chart).toBeEnabled();
      await chart.click();
      await page.getByRole("option").last().click();
      await board.getByText("Figure appearance and shared axes", { exact: true }).click();
      await board.getByRole("combobox", { name: "Canvas width preset" }).click();
      await page.getByRole("option", { name: "Custom", exact: true }).click();
      // Give the worker a substantial real raster to render on fast CI hosts.
      await board.getByRole("spinbutton", { name: "Width (mm)", exact: true }).fill("500");
      await board.getByRole("spinbutton", { name: "Height (mm)", exact: true }).fill("450");
      const saved = page.waitForResponse((r) => r.url().endsWith("/figure-boards?deferArtifacts=true"));
      await board.getByRole("button", { name: "Save new layout revision" }).click();
      const response = await saved;
      expect(response.status()).toBe(202);
      const { id } = await response.json();
      const generation = board.getByTestId("figure-generation");
      const cancel = generation.getByRole("button", { name: "Cancel generation" });
      await cancel.focus();
      await cancel.press("Enter");
      const regenerate = generation.getByRole("button", { name: "Regenerate" });
      await expect(generation.getByRole("status")).toHaveText("Cancelled");
      await expect(regenerate).toBeFocused();
      await checkWidth(page);
      await generation.screenshot({ path: testInfo.outputPath("figure-cancelled.png") });
      await regenerate.press("Enter");
      await expect(board.getByRole("img", { name: "Saved composed figure", exact: true })).toBeVisible({ timeout: 60_000 });
      const ready = await page.request.get(base + `/figure-boards/${id}`);
      expect((await ready.json()).artifactState).toBe("ready");
      const png = await page.request.get(base + `/figure-boards/${id}/artifact/png?download=true`);
      expect(png.ok()).toBe(true);
      expect((await png.body()).subarray(0, 8).toString("hex")).toBe("89504e470d0a1a0a");
    });

    test("cancel classic PNG and TIFF exports and regenerate them", async ({ page, expectConsoleError }, testInfo) => {
      await openProject(page);
      await page.getByRole("button", { name: "Review data quality" }).click();
      const keep = page.getByRole("radio", { name: "Keep as is" });
      for (let index = 0; index < await keep.count(); index++) await keep.nth(index).check();
      await page.getByRole("button", { name: "Create chart" }).click();
      await page.getByRole("button", { name: "Customize export" }).click();

      for (const format of ["PNG", "TIFF"]) {
        const tiff = format === "TIFF";
        if (tiff) {
          await page.getByRole("combobox", { name: "Format", exact: true }).click();
          await page.getByRole("option", { name: "TIFF", exact: true }).click();
        }
        // Delay transport until the real cancellation endpoint records the operation.
        // All requests and responses still come from the actual API.
        let release = () => {};
        const gate = new Promise<void>((resolve) => { release = resolve; });
        const endpoint = tiff ? /\/exports\/tiff\?dpi=/ : /\/exports$/;
        await page.route(endpoint, async (route) => {
          await gate;
          await route.continue();
        }, { times: 1 });
        const cancelled = page.waitForResponse((r) => endpoint.test(r.url()) && r.status() === 409);
        const generation = page.getByTestId("export-generation");
        const cancel = page.getByRole("button", { name: "Cancel generation" });
        expectConsoleError(/409/);
        try {
          await page.getByRole("button", { name: tiff ? "Download TIFF" : "Prepare export", exact: true }).click();
          await expect(generation.getByRole("progressbar")).toBeVisible();
          await checkWidth(page);
          await cancel.scrollIntoViewIfNeeded();
          await page.screenshot({ path: testInfo.outputPath(`cancel-${format}.png`) });
          const accepted = page.waitForResponse((r) => r.url().includes("/exports/operations/") && r.url().endsWith("/cancel"));
          await cancel.click();
          expect(await (await accepted).json()).toEqual({ status: "cancelled" });
        } finally {
          release();
        }
        expect(await (await cancelled).json()).toMatchObject({ code: "export-cancelled" });
        await expect(generation.getByRole("status")).toHaveText("Cancelled");
        const retry = page.getByRole("button", { name: "Regenerate" });
        await expect(retry).toBeFocused();
        if (tiff) {
          const downloaded = page.waitForEvent("download");
          await retry.press("Enter");
          expect((await downloaded).suggestedFilename()).toBe("chart.tiff");
        } else {
          await retry.press("Enter");
          const link = page.getByRole("link", { name: "Download PNG", exact: true });
          await expect(link).toBeVisible();
          const artifact = await page.request.get((await link.getAttribute("href"))!);
          expect((await artifact.body()).subarray(0, 8).toString("hex")).toBe("89504e470d0a1a0a");
        }
      }
    });
  });
}
