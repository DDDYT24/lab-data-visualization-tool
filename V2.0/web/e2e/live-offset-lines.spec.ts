import { expect, test } from "./fixtures";
import { openPart, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

for (const locale of ["en", "zh"]) {
  const t = (en: string, zh: string) => locale === "zh" ? zh : en;
  test(`spectra stand above each other by a step that can be chosen (${locale})`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await unlock(page);
    const top = (x: number, centre: number, height: number) => height / (1 + ((x - centre) / 18) ** 2);
    const names = [t("Untreated", "未处理"), "1 h", "4 h", t("24 h, washed", "24 h，洗脱后")];
    const rows = Array.from({ length: 201 }, (_, i) => 1000 + 4 * i).map((x) => [String(x),
      ...names.map((_, k) => (5 + top(x, 1350, 60 + 25 * k) + top(x, 1585, 100 - 10 * k) + Math.sin(x * 97 + k)).toFixed(3))]);
    const table = { tableType: "xy", cells: [["Raman shift", ...names], ...rows] };
    const { projectId } = await (await page.request.post("/api/v1/projects/table", { data: { title: "Spectra", table } })).json();
    const research = `/api/v1/projects/${projectId}/research`;
    const { revisionId } = await (await page.request.get(research)).json();
    const saved = await page.request.post(`${research}/charts`, { data: { revisionId, spec: { kind: "xy", locale } } });
    expect(saved.ok(), await saved.text()).toBe(true);

    await page.goto(`/workspace/${projectId}?workspace=research&researchTask=charts`);
    if (locale === "zh") {
      await page.getByRole("banner").getByRole("button", { name: "Open navigation and account menu" }).click();
      await page.getByRole("menuitem", { name: "中文", exact: true }).click();
      await expect(page.locator('[role="menu"]')).toHaveCount(0);
    }
    const look = (name: string) => page.screenshot({ path: testInfo.outputPath(`${name}.png`) });
    const charts = page.getByTestId("research-charts");
    await charts.locator('[data-type="offset_lines"]').click();
    await openPart(charts, null);
    const step = charts.getByLabel(t("Step between curves", "曲线之间的间距"));
    // What the server found is told in the empty field.
    await expect(step).toHaveAttribute("placeholder", t("Automatic (20)", "自动（20）"));
    await look("found");
    // Peaks of each curve: over them in the figure, with their errors in the results.
    await charts.getByRole("checkbox", { name: t("Peaks", "标出峰位") }).check();
    await charts.getByRole("button", { name: t("Lorentzian", "洛伦兹"), exact: true }).click();
    await expect(step).not.toHaveAttribute("placeholder", t("Automatic (20)", "自动（20）"));
    await page.mouse.move(5, 5);
    await look("peaks");
    await charts.getByRole("button", { name: t("Results", "结果"), exact: true }).click();
    const peaks = charts.getByRole("table", { name: t("Peaks", "峰") });
    await expect(peaks.getByRole("row")).toHaveCount(9);
    await expect(peaks.getByRole("row").nth(1)).toContainText(/Untreated|未处理/);
    await expect(peaks.getByRole("row").nth(1)).toContainText(/13\d\d\.\d+ ± /);
    await peaks.scrollIntoViewIfNeeded();
    await look("results");
    await step.fill("-1");
    await expect(charts.getByText(t("Enter 0 or more.", "请输入 0 或更大的数。"))).toBeVisible();
    await step.fill("120");
    await step.press("Enter");
    await expect(charts.getByText(t("Enter 0 or more.", "请输入 0 或更大的数。"))).toHaveCount(0);
    await look("chosen");
    const lifted = await page.request.post(`${research}/charts`, { data: { revisionId, spec: { kind: "offset_lines", locale } } });
    const id = (await lifted.json()).id;
    const board = await page.request.post(`${research}/figure-boards`, { data: { title: "Figure 1", panelChartIds: [id, id] } });
    expect(board.ok(), await board.text()).toBe(true);
    await page.goto(`/workspace/${projectId}?workspace=research&researchTask=figures`);
    await expect(page.getByText(t("Files ready", "文件已就绪"))).toBeVisible({ timeout: 60_000 });
    // The faint lines at zero count as no curves whose colours are too close.
    await expect(page.getByText(t("No layout problems found", "版面未发现问题"))).toBeVisible();
    await look("figure");
    await page.goto("/about");
    await page.request.delete(`/api/v1/projects/${projectId}`);
  });
}
