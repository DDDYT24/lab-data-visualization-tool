import { readFile } from "node:fs/promises";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

/** Where to leave screenshots, when someone wants to look at them. */
const shots = process.env.LABVIZ_E2E_SCREENSHOTS;
const groups = ["1 Vehicle", "2 Drug", "3 Inhibitor", "4 Both"];
const rows = groups.flatMap((group, g) => [0, 1, 2, 3].map((i) => `s${g}${i},${group},${4 + g + i * 0.5}`));

for (const [width, locale] of [[1440, "en"], [390, "zh"]] as const) {
  test(`a + / − table stands under the axis at ${width}px, ${locale}`, async ({ page }) => {
    const t = (en: string, zh: string) => locale === "zh" ? zh : en;
    await page.setViewportSize({ width, height: 900 });
    const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
    await page.goto(`/#labviz-access=${encodeURIComponent(process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY!)}`);
    expect((await unlocked).ok()).toBeTruthy();
    const source = { name: "blot.csv", mimeType: "text/csv", buffer: Buffer.from(["sample,group,value", ...rows].join("\n") + "\n") };
    await page.locator('input[type="file"]').setInputFiles(source);
    await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
    await page.getByRole("button", { name: "Research workspace", exact: true }).press("Enter");
    const research = page.getByTestId("research-workspace");
    await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
    await research.locator('input[type="file"][accept^=".csv"]').first().setInputFiles(source);
    await expect(research.getByText(/16 source rows/)).toBeVisible();
    await research.getByRole("button", { name: "More metadata, limits and experimental records" }).click();
    for (const [label, field] of [["Measurement value", "value"], ["Sample ID", "sample"],
      ["Independent experimental unit", "sample"], ["Group", "group"]] as const) {
      const control = research.getByRole("combobox", { name: label, exact: true });
      await control.fill(field);
      await control.press("Tab");
    }
    await research.getByRole("button", { name: "Preview preparation", exact: true }).click();
    await research.getByRole("button", { name: "Apply preview and save revision" }).click();
    await page.getByRole("tab", { name: "Analysis", exact: true }).click();
    if (locale === "zh") {
      await page.getByLabel("Language", { exact: true }).click();
      await page.getByRole("option", { name: "中文", exact: true }).click();
    }
    const charts = page.getByTestId("research-charts");
    await charts.getByRole("checkbox", { name: t("+ / − table under the axis", "轴下 + / − 条件表") }).check();
    const table = charts.getByRole("table", { name: t("Conditions", "条件表") });
    const generate = charts.getByRole("button", { name: t("Generate and save chart", "生成并保存图表") });
    await expect(generate).toBeDisabled();
    const given = [[t("Drug", "药物"), ["2 Drug", "4 Both"]], [t("Inhibitor", "抑制剂"), ["3 Inhibitor", "4 Both"]]] as const;
    for (const [index, [name, had]] of given.entries()) {
      if (index) await charts.getByRole("button", { name: t("Add condition", "添加条件") }).click();
      await table.getByRole("textbox").nth(index).fill(name);
      for (const group of had) await table.getByRole("button", { name: `${name} · ${group}`, exact: true }).click();
    }
    if (shots) { await table.scrollIntoViewIfNeeded(); await page.waitForTimeout(300); await page.screenshot({ path: `${shots}/conditions-${width}-1.png` }); }
    await generate.click();
    const drawn = charts.getByTestId("render-plan-chart");
    await expect(drawn.locator("canvas").first()).toBeVisible();
    if (shots) { await page.waitForTimeout(500); await drawn.screenshot({ path: `${shots}/conditions-${width}-2.png` }); }
    const downloaded = page.waitForEvent("download");
    await charts.getByRole("link", { name: /SVG/ }).first().click();
    const svg = await readFile((await (await downloaded).path())!, "utf8");
    for (const [name] of given) expect(svg).toContain(name);
    expect(svg).not.toContain("3 Inhibitor");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width + 1);
  });
}
