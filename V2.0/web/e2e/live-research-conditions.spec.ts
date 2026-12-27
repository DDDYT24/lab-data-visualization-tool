import { readFile } from "node:fs/promises";
import { expect, test } from "./fixtures";
import { openFiles, openPart, openResults, unlock, previewPreparation, applyPreparation, fromMenu } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

/** Where to leave screenshots, when someone wants to look at them. */
const shots = process.env.LABVIZ_E2E_SCREENSHOTS;
const groups = ["1 Vehicle", "2 Drug", "3 Inhibitor", "4 Both"];
const rows = groups.flatMap((group, g) => [0, 1, 2, 3].map((i) => `s${g}${i},${group},${4 + g + i * 0.5}`));

for (const [width, locale] of [[1440, "en"], [390, "zh"]] as const) {
  test(`a + / − table stands under the axis at ${width}px, ${locale}`, async ({ page }) => {
    const t = (en: string, zh: string) => locale === "zh" ? zh : en;
    await page.setViewportSize({ width, height: 900 });
    await unlock(page);
    const source = { name: "blot.csv", mimeType: "text/csv", buffer: Buffer.from(["sample,group,value", ...rows].join("\n") + "\n") };
    const research = await openFiles(page, source);
    await expect(research.getByText(/16 source rows/)).toBeVisible();
    await research.getByRole("button", { name: "More metadata, limits and experimental records" }).click();
    for (const [label, field] of [["Measurement value", "value"], ["Sample ID", "sample"],
      ["Independent experimental unit", "sample"], ["Group", "group"]] as const) {
      const control = research.getByRole("combobox", { name: label, exact: true });
      await control.fill(field);
      await control.press("Tab");
    }
    await previewPreparation(page);
    await applyPreparation(page);
    await page.getByRole("tab", { name: "Data and chart", exact: true }).click();
    if (locale === "zh") {
      await fromMenu(page, "中文");
    }
    const charts = page.getByTestId("research-charts");
    await openPart(charts, "xAxis");
    await charts.getByRole("checkbox", { name: t("+ / − table under the axis", "轴下 + / − 条件表") }).check();
    const table = charts.getByRole("table", { name: t("Conditions", "条件表") });
    const generate = page.getByRole("button", { name: t("Save chart", "保存图表") });
    await expect(generate).toBeDisabled();
    const given = [[t("Drug", "药物"), ["2 Drug", "4 Both"]], [t("Inhibitor", "抑制剂"), ["3 Inhibitor", "4 Both"]]] as const;
    for (const [index, [name, had]] of given.entries()) {
      if (index) await charts.getByRole("button", { name: t("Add condition", "添加条件") }).click();
      await table.getByRole("textbox").nth(index).fill(name);
      for (const group of had) await table.getByRole("button", { name: `${name} · ${group}`, exact: true }).click();
    }
    if (shots) { await table.scrollIntoViewIfNeeded(); await page.waitForTimeout(300); await page.screenshot({ path: `${shots}/conditions-${width}-1.png` }); }
    let saved = () => {};
    const held = new Promise<void>((resolve) => { saved = resolve; });
    await page.route((url) => url.pathname.endsWith("/research/charts"), async (route) => {
      if (route.request().method() === "POST") await held;
      await route.continue();
    });
    const asked = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/research/charts"));
    await generate.click();
    await asked;
    const drawn = charts.getByTestId("render-plan-chart");
    await expect(drawn.locator("canvas").first()).toBeVisible();
    if (shots) { await page.waitForTimeout(500); await drawn.screenshot({ path: `${shots}/conditions-${width}-2.png` }); }
    // Below 1200 px the open part is a sheet over the line; it can be left while the chart is being saved.
    await openPart(charts, null);
    await expect(charts.getByTestId("chart-part")).toHaveCount(0);
    saved();
    await openResults(charts);
    const downloaded = page.waitForEvent("download");
    await charts.getByRole("link", { name: /SVG/ }).first().click();
    const svg = await readFile((await (await downloaded).path())!, "utf8");
    for (const [name] of given) expect(svg).toContain(name);
    expect(svg).not.toContain("3 Inhibitor");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width + 1);
  });
}
