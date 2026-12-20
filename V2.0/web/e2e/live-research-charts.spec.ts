import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import type { Locator, Page, TestInfo } from "@playwright/test";
import { buildPlanOption, planText } from "../src/components/common/render-plan-option";
import type { RenderPlan } from "../src/domain/render-plan";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires isolated local API.");

async function readSavedChart(page: Page, charts: Locator) {
  const jsonUrl = await charts.getByRole("link", { name: "Download JSON", exact: true }).getAttribute("href");
  const response = await page.request.get(jsonUrl!);
  expect(response.ok()).toBeTruthy();
  const planResponse = await page.request.get(jsonUrl!.replace(/artifact\/json.*$/, "plan"));
  expect(planResponse.ok()).toBeTruthy();
  const plan: RenderPlan = await planResponse.json();
  return { frozen: await response.json(), plan };
}

async function checkSavedPoint(page: Page, charts: Locator, img: Locator, plan: RenderPlan,
  points: { observation: { id: string; sampleLabel: string } }[]) {
  await expect(img).toHaveAttribute("data-plan-hash", /^[0-9a-f]{64}$/);
  await expect(img).toHaveAttribute("data-plan-hash", plan.planHash);
  const canvasElement = img.locator("canvas").first();
  await expect(canvasElement).toBeVisible();
  const panel = plan.panels[0]!;
  const drawn = panel.marks.flatMap((mark) => mark.kind === "points"
    ? mark.x.map((x, index) => ({ x, y: mark.y[index]!, group: mark.group, ref: mark.sourceRefs[index] })) : []);
  if (!drawn.length) throw new Error("Every saved chart here shows its points.");
  const grid = buildPlanOption({ plan, text: planText(false) }).grid[0] as { left: number; right: number; top: number; bottom: number };
  await img.scrollIntoViewIfNeeded();
  const canvas = (await canvasElement.boundingBox())!;
  const place = ([low, high]: [number, number], value: number) => (value - low) / (high - low);
  const placed = drawn.map((item) => ({ ...item,
    x: canvas.x + grid.left + place(panel.axes.x.domain, item.x) * (canvas.width - grid.left - grid.right),
    y: canvas.y + canvas.height - grid.bottom - place(panel.axes.y.domain, item.y) * (canvas.height - grid.top - grid.bottom),
  }));
  // Offsets follow the observation IDs, new in each run: click the point farthest from any other, never one half covered.
  const room = (item: (typeof placed)[number]) => Math.min(...placed.filter((other) => other !== item)
    .map((other) => Math.hypot(other.x - item.x, other.y - item.y)));
  const point = placed.reduce((best, item) => (room(item) > room(best) ? item : best));
  await page.mouse.move(point.x, point.y);
  await expect(img).toContainText(point.group);
  await page.mouse.click(point.x, point.y);
  const row = points.find((item) => item.observation.id === point.ref);
  if (!row) throw new Error("The point must refer to an observation in the saved chart.");
  await expect(charts.getByTestId("chart-selection")).toContainText(row.observation.sampleLabel);
  await expect(charts.getByRole("table", { name: "Chart source data" }).locator("tr.Mui-selected")).toHaveCount(1);
}

async function checkImageExports(page: Page, charts: Locator, testInfo: TestInfo, prefix: number) {
  for (const format of ["PNG", "SVG", "PDF"]) {
    const downloadEvent = page.waitForEvent("download");
    await charts.getByRole("link", { name: `Download ${format}`, exact: true }).click();
    const downloaded = await downloadEvent;
    const extension = format.toLowerCase();
    const output = testInfo.outputPath(`${prefix}-${extension}.${extension}`);
    await downloaded.saveAs(output);
    const bytes = await readFile(output);
    expect(bytes.length).toBeGreaterThan(1000);
    if (format === "PNG") expect(bytes.subarray(1, 4).toString()).toBe("PNG");
    if (format === "PDF") expect(bytes.subarray(0, 4).toString()).toBe("%PDF");
    if (format === "SVG") expect(bytes.toString()).toContain("<svg");
  }
}

async function checkAccessibility(page: Page, scope: string) {
  const scan = await new AxeBuilder({ page }).include(scope).analyze();
  expect(scan.violations.filter((item) => item.impact === "serious" || item.impact === "critical")).toEqual([]);
}

async function openXY(page: Page, csv: string, rowCount: number) {
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  const source = {
    name: "xy.csv",
    mimeType: "text/csv",
    buffer: Buffer.from(csv),
  };
  await page.locator('input[type="file"]').setInputFiles(source);
  await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  const research = page.getByTestId("research-workspace");
  await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
  await research.locator('input[type="file"][accept^=".csv"]').first().setInputFiles(source);
  await expect(research.getByText(new RegExp(`${rowCount} source rows`))).toBeVisible();
  await research.getByRole("button", { name: "More metadata, limits and experimental records" }).click();
  for (const [label, field] of [["Measurement value", "value"], ["Sample ID", "sample"],
    ["Independent experimental unit", "sample"], ["Numeric X", "dose"]]) {
    const control = research.getByRole("combobox", { name: label, exact: true });
    await control.fill(field);
    await control.press("Tab");
  }
  await research.getByRole("button", { name: "Preview preparation", exact: true }).click();
  await research.getByRole("button", { name: "Apply preview and save revision" }).click();
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  await charts.getByRole("combobox", { name: "Chart family", exact: true }).click();
  await page.getByRole("option", { name: "XY", exact: true }).click();
  return charts;
}

test("XY uses mapped numeric coordinates and saves a Pearson overlay", async ({ page }) => {
  const charts = await openXY(page, "sample,dose,value\na,10,4\nb,10,8\nc,2,1\nd,2,3\n", 4);
  await charts.getByRole("combobox", { name: "Statistical test", exact: true }).click();
  await page.getByRole("option", { name: "Pearson correlation", exact: true }).click();
  await charts.getByRole("textbox", { name: "Chart title" }).fill("XY fit");
  await charts.getByRole("button", { name: "Generate and save chart" }).click();
  const figure = charts.getByRole("img", { name: "XY fit", exact: true });
  await expect(figure).toBeVisible();
  const { plan, frozen } = await readSavedChart(page, charts);
  const panel = plan.panels[0]!;
  expect(panel.axes.x.scale).toBe("linear");
  expect(panel.marks.find((mark) => mark.id === "xy-regression")).toMatchObject({
    kind: "polyline", x: [2, 10], y: [2, 6],
  });
  const r = frozen.result.analysis.result.estimate.value as number;
  expect(panel.notes?.[0]).toMatchObject({ kind: "text", text: expect.stringContaining(`Pearson r = ${r.toPrecision(4)}`) });
  await expect(figure).toHaveAttribute("data-plan-hash", plan.planHash);
});

test("a saved nonlinear XY plan draws its curve, legend and parameter table", async ({ page }) => {
  const charts = await openXY(page, "sample,dose,value\na,0,10.1\nb,1,7.0\nc,2,5.7\nd,3,4.5\ne,4,4.4\nf,6,4.05\n", 6);
  // Supply the fit through the chart API. The chart renderer consumes the server's saved plan.
  await page.route("**/api/v1/projects/*/research/charts", async (route) => {
    const request = route.request();
    if (request.method() !== "POST") return route.continue();
    const data = request.postDataJSON();
    return route.continue({ postData: { ...data, spec: { ...data.spec, fit: { model: "one_phase_decay" } } } });
  });
  await charts.getByRole("textbox", { name: "Chart title" }).fill("Decaying response");
  await charts.getByRole("button", { name: "Generate and save chart" }).click();
  const figure = charts.getByRole("img", { name: "Decaying response", exact: true });
  await expect(figure.locator("canvas").first()).toBeVisible();
  const { plan, frozen } = await readSavedChart(page, charts);
  await expect(figure).toHaveAttribute("data-plan-hash", plan.planHash);
  const panel = plan.panels[0]!;
  const mark = panel.marks.find((item) => item.id === "xy-fit:0");
  expect(mark).toMatchObject({ kind: "polyline", lineStyle: "dashed", x: frozen.result.fits.curves[0].x, y: frozen.result.fits.curves[0].y });
  expect(buildPlanOption({ plan, text: planText(false) }).series).toContainEqual(expect.objectContaining({ id: "xy-fit:0", type: "line" }));
  expect(panel.legend[0]?.label).toMatch(/k = .*t½ = /);
  const savedTable = panel.parameterTables![0]!;
  const table = charts.getByRole("table", { name: savedTable.title });
  await expect(table).toBeVisible();
  await expect(table.getByRole("columnheader", { name: "Estimate ± SE" })).toBeVisible();
  for (const [group, parameter, estimate, interval] of savedTable.rows) {
    const row = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: parameter, exact: true }) });
    await expect(row).toContainText(group);
    await expect(row).toContainText(estimate);
    await expect(row).toContainText(interval);
  }
});

test("new chart families and keyboard selection of a result-bound bracket", async ({ page }, testInfo) => {
  test.setTimeout(180_000);
  await page.setViewportSize({ width: 1440, height: 1000 });
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  const source = { name: "comparison.csv", mimeType: "text/csv",
    buffer: await readFile("../contracts/fixtures/v25/R09_two_factor.csv") };
  await page.locator('input[type="file"]').setInputFiles(source);
  await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  const research = page.getByTestId("research-workspace");
  await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
  await research.locator('input[type="file"][accept^=".csv"]').first().setInputFiles(source);
  await expect(research.getByText(/\d+ source rows/)).toBeVisible();
  await research.getByRole("button", { name: "More metadata, limits and experimental records" }).click();
  for (const [label, field] of [["Measurement value", "value"], ["Sample ID", "animal"],
    ["Independent experimental unit", "animal"], ["Group", "genotype"], ["Factor B", "treatment"]]) {
    const control = research.getByRole("combobox", { name: label, exact: true });
    await control.fill(field);
    await control.press("Tab");
  }
  await research.getByRole("button", { name: "Preview preparation", exact: true }).click();
  await research.getByRole("button", { name: "Apply preview and save revision" }).click();
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  const select = async (label: string, option: string | RegExp) => {
    await page.getByRole("combobox", { name: label, exact: true }).click();
    await page.getByRole("option", { name: option, exact: typeof option === "string" }).click();
  };
  for (const [index, family] of ["Box with points", "Bar with points", "Grouped strip", "Grouped bar"].entries()) {
    await select("Chart family", family);
    if (family === "Grouped bar") {
      await select("Statistical test", "Two-way ANOVA");
      await select("Comparisons", "Within each group");
    }
    await charts.getByRole("textbox", { name: "Chart title" }).fill(family);
    await charts.getByRole("button", { name: "Generate and save chart" }).click();
    const img = charts.getByRole("img", { name: family, exact: true });
    await expect(img).toBeVisible();
    const { frozen, plan } = await readSavedChart(page, charts);
    await checkSavedPoint(page, charts, img, plan, frozen.result.points);
    if (family === "Grouped bar") {
      const results = charts.getByRole("table", { name: "Comparisons", exact: true });
      await expect(results).toBeVisible();
      await expect(results.locator("tr[tabindex], tr[aria-selected]")).toHaveCount(0);
    }
    await checkImageExports(page, charts, testInfo, index);
    await checkAccessibility(page, '[data-testid="research-charts"]');
  }
  await page.getByRole("tab", { name: "Figures", exact: true }).click();
  await select("Chart for panel A", /Grouped bar/);
  await page.getByRole("button", { name: "Inspect panel A", exact: true }).click();
  await select("Inspector section", "Appearance");
  const editor = page.getByTestId("figure-panel-editor");
  await editor.getByRole("button", { name: "Add annotation to panel A" }).click();
  await page.getByRole("menuitem", { name: "Result-bound bracket" }).click();
  const dialog = page.getByRole("dialog", { name: "Result-bound bracket" });
  const grid = dialog.getByRole("grid", { name: "Comparisons" });
  const rows = grid.getByRole("row");
  await expect(grid.locator('tr[tabindex="0"]')).toHaveCount(1);
  await expect(rows.nth(1)).toHaveAttribute("tabindex", "0");
  await rows.nth(1).focus();
  await page.keyboard.press("ArrowDown");
  await expect(rows.nth(2)).toBeFocused();
  await expect(rows.nth(1)).toHaveAttribute("tabindex", "-1");
  await expect(rows.nth(2)).toHaveAttribute("tabindex", "0");
  await page.keyboard.press("Space");
  await expect(rows.nth(2)).toHaveAttribute("aria-selected", "true");
  await select("Label style", "Stars");
  await dialog.getByRole("button", { name: "Add bracket" }).click();
  await editor.getByRole("button", { name: /Drug − Vehicle/ }).press("Enter");
  await expect(dialog.getByText(/Shapiro-Wilk/).first()).toBeVisible();
  await expect(dialog.getByRole("table", { name: "Chart source data" })).toContainText("comparison.csv");
  await expect(grid.locator('tr[aria-selected="true"]')).toHaveAttribute("tabindex", "0");
  // The reopened dialog fades in; scan it once fully opaque, not mid-transition.
  await expect(page.locator(".MuiDialog-container").filter({ has: dialog })).toHaveCSS("opacity", "1");
  await checkAccessibility(page, '[role="dialog"][aria-labelledby="bracket-title"]');
  await dialog.getByRole("button", { name: "Close" }).click();
  await page.getByRole("button", { name: "Save new layout revision" }).click();
  await expect(page.getByRole("img", { name: "Saved composed figure", exact: true })).toBeVisible();
});

test("three scientific charts persist and export the same saved data", async ({ expectConsoleError, page }, testInfo) => {
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  const rows = ["sample,value,unit,time,pair,group"];
  for (let s = 1; s <= 6; s++) {
    rows.push(`s${s},${s},mV,before,p${s},A`, `s${s},${s + 2},mV,after,p${s},A`);
  }
  const source = { name: "paired-chart.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n") + "\n") };
  await page.locator('input[type="file"]').setInputFiles(source);
  await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  const research = page.getByTestId("research-workspace");
  await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
  await research.locator('input[type="file"][accept^=".csv"]').first().setInputFiles(source);
  await expect(research.getByText(/12 source rows/)).toBeVisible();
  await research.getByRole("button", { name: "More metadata, limits and experimental records" }).click();
  for (const [label, field] of [
    ["Measurement value", "value"], ["Sample ID", "sample"],
    ["Independent experimental unit", "sample"], ["Unit column", "unit"],
    ["Group", "group"], ["Time point", "time"], ["Pair key", "pair"],
  ]) {
    await research.getByRole("combobox", { name: label, exact: true }).fill(field);
    await research.getByRole("combobox", { name: label, exact: true }).press("Tab");
  }
  await research.getByRole("button", { name: "Preview preparation", exact: true }).click();
  await expect(research.getByTestId("research-counts")).toContainText("Observations: 12");
  await research.getByRole("button", { name: "Apply preview and save revision" }).click();
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  const charts = page.getByTestId("research-charts");
  await expect(charts.getByRole("button", { name: "Generate and save chart" })).toBeEnabled();
  const titles = ["Raw saved", "Paired saved", "Violin saved"];
  for (const [index, family] of ["Grouped raw points", "Paired change", "Violin distribution"].entries()) {
    await charts.getByRole("combobox", { name: "Chart family", exact: true }).click();
    await page.getByRole("option", { name: family, exact: true }).click();
    await charts.getByRole("textbox", { name: "Chart title", exact: true }).fill(titles[index]);
    await charts.getByRole("button", { name: "Generate and save chart" }).click();
    const img = charts.getByRole("img", { name: titles[index], exact: true });
    await expect(img).toBeVisible();
    await expect(charts.getByTestId("chart-counts")).toContainText("Observations: 12");
    if (index === 1) {
      await expect(charts.getByRole("table", { name: "Paired changes" }).getByRole("row")).toHaveCount(7);
      await expect(charts.getByRole("table", { name: "Paired changes" }).getByRole("row").nth(1)).toContainText("2");
    }
    const { frozen, plan } = await readSavedChart(page, charts);
    expect(frozen.result.points).toHaveLength(12);
    if (index === 1) expect(frozen.result.pairs.map((p: { delta: number }) => p.delta)).toEqual([2, 2, 2, 2, 2, 2]);
    if (index === 2) expect(frozen.result.densities[0].grid.length).toBeGreaterThanOrEqual(129);
    await checkSavedPoint(page, charts, img, plan, frozen.result.points);
    await charts.getByRole("button", { name: "Zoom in", exact: true }).click();
    await expect(charts.getByRole("button", { name: "Reset view", exact: true })).toBeEnabled();
    await charts.getByRole("button", { name: "Reset view", exact: true }).click();
    await expect(charts.getByRole("button", { name: "Reset view", exact: true })).toBeDisabled();
    await checkImageExports(page, charts, testInfo, index);
    await checkAccessibility(page, '[data-testid="research-charts"]');
    await charts.screenshot({ path: testInfo.outputPath(`chart-${index}.png`) });
  }
  await page.reload();
  await expect(page.getByRole("button", { name: "Back to quick plot", exact: true })).toBeVisible();
  await page.getByRole("tab", { name: "Analysis", exact: true }).click();
  await expect(charts.getByRole("img", { name: "Violin saved", exact: true })).toBeVisible();
  await charts.getByRole("combobox", { name: "Saved charts", exact: true }).click();
  await page.getByRole("option", { name: /Raw saved/ }).click();
  await expect(charts.getByRole("img", { name: "Raw saved", exact: true })).toBeVisible();
  await page.getByLabel("Language").click();
  await page.getByRole("option", { name: "中文", exact: true }).click();
  await expect(charts.getByRole("heading", { name: "科学图表", exact: true })).toBeVisible();
  await charts.getByRole("textbox", { name: "图表标题", exact: true }).fill("研究原始点图");
  await charts.getByRole("button", { name: "生成并保存图表", exact: true }).click();
  const chinese = charts.getByRole("img", { name: "研究原始点图", exact: true });
  await expect(chinese.locator("canvas").first()).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
  await charts.screenshot({ path: testInfo.outputPath("chart-mobile-zh.png") });
  await page.setViewportSize({ width: 1280, height: 720 });
  // A bandwidth the API cannot use is marked and not sent.
  await charts.getByRole("combobox", { name: "图表类型", exact: true }).click();
  await page.getByRole("option", { name: "小提琴分布图", exact: true }).click();
  await charts.getByRole("spinbutton", { name: "带宽（留空使用 Scott）", exact: true }).fill("-1");
  await expect(charts.getByText("必须大于零", { exact: true })).toBeVisible();
  await expect(charts.getByRole("button", { name: "生成并保存图表", exact: true })).toBeDisabled();
  await charts.getByRole("spinbutton", { name: "带宽（留空使用 Scott）", exact: true }).fill("");
  // A refusal is worded in the reader's language, also when the settings are refused before any data.
  expectConsoleError(/422/);
  await charts.getByRole("combobox", { name: "图表类型", exact: true }).click();
  await page.getByRole("option", { name: "配对变化图", exact: true }).click();
  await charts.getByRole("textbox", { name: "第一个时间点", exact: true }).fill("第一周");
  await charts.getByRole("textbox", { name: "第二个时间点", exact: true }).fill("第一周");
  await charts.getByRole("button", { name: "生成并保存图表", exact: true }).click();
  const refused = charts.getByRole("alert").filter({ hasText: "图表暂不可用" });
  await expect(refused).toHaveText("图表暂不可用：请填写两个不同的时间点。");
  expectConsoleError(/422/);
  await charts.getByRole("textbox", { name: "第二个时间点", exact: true }).fill("第二周");
  await charts.getByRole("button", { name: "生成并保存图表", exact: true }).click();
  await expect(refused).toHaveText("图表暂不可用：请筛选到所选的两个时间点。");
  await refused.screenshot({ path: testInfo.outputPath("chart-refused-zh.png") });
  // A saved chart whose plan the API refuses shows its saved image and says so.
  expectConsoleError(/422/);
  await page.route("**/research/charts/*/plan", (route) => route.fulfill({
    status: 422, contentType: "application/json",
    body: JSON.stringify({ code: "plan-invalid", message: "The saved drawing data cannot be read.", params: {} }),
  }));
  await charts.getByRole("combobox", { name: "已保存图表", exact: true }).click();
  await page.getByRole("option", { name: /Violin saved/ }).click();
  await expect(charts.getByText("交互视图暂不可用，显示已保存的图片。", { exact: true })).toBeVisible();
  await expect(charts.getByRole("img", { name: "Violin saved", exact: true })).toHaveJSProperty("complete", true);
  await charts.screenshot({ path: testInfo.outputPath("chart-plan-refused-zh.png") });
});
