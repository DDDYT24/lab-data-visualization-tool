import { expect, test } from "./fixtures";
import { openPart, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

for (const locale of ["en", "zh"]) {
  const t = (en: string, zh: string) => locale === "zh" ? zh : en;
  test(`peaks are fitted in a part of the curve (${locale})`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await unlock(page);
    const top = (x: number, centre: number, height: number) => height * Math.exp(-((x - centre) ** 2) / 8);
    const rows = Array.from({ length: 81 }, (_, i) => i / 2).map((x) => [String(x), (10 + top(x, 12, 50) + top(x, 26, 80) + Math.sin(x * 97) / 2).toFixed(3)]);
    const table = { tableType: "xy", cells: [["Shift", "Signal"], ...rows] };
    const { projectId } = await (await page.request.post("/api/v1/projects/table", { data: { title: "Spectrum", table } })).json();
    const research = `/api/v1/projects/${projectId}/research`;
    const { revisionId } = await (await page.request.get(research)).json();
    const spec = { kind: "peaks", locale, peakFit: { shape: "gaussian", baseline: "line" } };
    const saved = await page.request.post(`${research}/charts`, { data: { revisionId, spec } });
    expect(saved.ok(), await saved.text()).toBe(true);

    await page.goto(`/workspace/${projectId}?workspace=research&researchTask=charts`);
    if (locale === "zh") {
      await page.getByRole("banner").getByRole("button", { name: "Open navigation and account menu" }).click();
      await page.getByRole("menuitem", { name: "中文", exact: true }).click();
      await expect(page.locator('[role="menu"]')).toHaveCount(0);
    }
    const charts = page.getByTestId("research-charts");
    await openPart(charts, null);
    const peaks = charts.getByTestId("chart-peaks").getByRole("listitem");
    await expect(peaks).toHaveCount(2);
    const range = charts.getByRole("group", { name: t("Range of X to fit", "拟合的 X 范围") });
    await expect(range.getByLabel(t("To", "到"))).toHaveAttribute("placeholder", "40");
    await range.getByLabel(t("To", "到")).fill("20");
    await range.getByLabel(t("To", "到")).press("Enter");
    await expect(peaks).toHaveCount(1);
    await testInfo.attach("range", { body: await page.screenshot({ path: testInfo.outputPath("range.png") }), contentType: "image/png" });
    await range.getByLabel(t("From", "从")).fill("30");
    await range.getByLabel(t("From", "从")).press("Tab");
    await expect(range).toContainText(t("From below To", "起点小于终点"));
    await range.getByLabel(t("From", "从")).fill("");
    await range.getByLabel(t("To", "到")).fill("");
    await range.getByLabel(t("To", "到")).press("Enter");
    await expect(peaks).toHaveCount(2);
    await page.goto("/about");
    await page.request.delete(`/api/v1/projects/${projectId}`);
  });
}
