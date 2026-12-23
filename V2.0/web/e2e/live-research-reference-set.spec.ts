import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import type { Locator, Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { openFiles, openPart, titleChart, unlock, openResults } from "./support/live";

// Read at run time: the web image builds this folder alone, without the API fixtures.
type FitParameter = { name: string; estimate: number; se: number; lower: number; upper: number };
type AnswerKey = { case: string; units?: { group: string; unit: string; area: number }[];
  parameters?: FitParameter[]; statistic?: number; df?: unknown; p?: number; ratio?: number; lower?: number; upper?: number };
const answerKeys = (name: string): { cases: AnswerKey[] } =>
  JSON.parse(readFileSync(resolve("../api/tests/fixtures/answer_keys", `${name}.json`), "utf8"));
const aucKeys = answerKeys("auc");
const fitKeys = answerKeys("fits");

const accessKey = process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY;
test.skip(!accessKey, "Requires the live local API launcher.");

const cases = [
  { id: "R12", csv: "time_course", x: "time_min", y: "glucose", sample: "animal", group: "group" },
  { id: "R13", csv: "dose_response", x: "concentration_uM", y: "viability_pct", sample: "replicate", group: "compound",
    model: ["4-parameter logistic (4PL)", "四参数逻辑模型（4PL）"], keys: ["Compound A", "Compound B"] },
  { id: "R14", csv: "enzyme_kinetics", x: "substrate_uM", y: "rate", sample: "replicate",
    model: ["Michaelis–Menten", "Michaelis–Menten（米氏模型）"], keys: ["R14"] },
  { id: "R15", csv: "decay", x: "time_h", y: "abundance", sample: "replicate",
    model: ["One-phase decay", "单相衰减"], keys: ["R15"] },
] as const;

type Reference = typeof cases[number];
type Translate = (en: string, zh: string) => string;
/** Why the EC50s were not compared, said under the figure. */
const notCompared = (charts: Locator) => charts.locator('.MuiAlert-root[role="status"]').filter({ hasText: "EC50" });

async function select(page: Page, section: Locator, label: string, value: string) {
  await section.getByRole("combobox", { name: label, exact: true }).click();
  await page.getByRole("option", { name: value, exact: true }).click();
}

async function openReference(page: Page, reference: Reference, zh: boolean, t: Translate, declareUnits = reference.id === "R12") {
  await unlock(page);

  const source = resolve("../contracts/fixtures/v25", `${reference.id}_${reference.csv}.csv`);
  const research = await openFiles(page, source);
  if (zh) {
    await page.getByLabel("Language", { exact: true }).click();
    await page.getByRole("option", { name: "中文", exact: true }).click();
    await expect(research.getByRole("tab", { name: "数据与图", exact: true })).toBeVisible();
  }

  await expect(research.getByText(new RegExp(t("\\d+ source rows", "\\d+ 原始行")))).toBeVisible();
  await research.getByRole("button", { name: t("More metadata, limits and experimental records", "分组、配对、检出限与实验记录") }).click();
  const mapping = [
    [t("Measurement value", "测量值"), reference.y],
    [t("Sample ID", "样本编号"), reference.sample],
    [t("Numeric X", "数值 X"), reference.x],
  ];
  if ("group" in reference) mapping.push([t("Group", "分组"), reference.group]);
  // R13 is read both ways: without units its curves are not compared.
  if (declareUnits) mapping.push([t("Independent experimental unit", "独立实验单位"), reference.sample]);
  for (const [label, field] of mapping) {
    const input = research.getByRole("combobox", { name: label, exact: true });
    await input.fill(field);
    await input.press("Tab");
  }
  await research.getByRole("button", { name: t("Preview preparation", "预览数据准备"), exact: true }).click();
  await research.getByRole("button", { name: t("Apply preview and save revision", "应用预览并保存版本"), exact: true }).click();
  await page.getByRole("tab", { name: t("Data and chart", "数据与图"), exact: true }).click();
  const charts = page.getByTestId("research-charts");
  await select(page, charts, t("Chart family", "图表类型"), t("XY", "XY 图"));
  return charts;
}

function displayNumbers(text: string) {
  return (text.replaceAll("−", "-").match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi) ?? []).map(Number);
}

async function captureTable(table: Locator, path: string) {
  const container = table.locator("..");
  await container.screenshot({ path: `${path}.png`, animations: "disabled" });
  if (await container.evaluate((node) => node.scrollWidth > node.clientWidth)) {
    await container.hover();
    await table.page().mouse.wheel(2000, 0);
    await expect.poll(() => container.evaluate((node) => node.scrollLeft)).toBeGreaterThan(0);
    await container.screenshot({ path: `${path}-right.png`, animations: "disabled" });
  }
}

async function expectFit(table: Locator, group: string, parameters: FitParameter[]) {
  for (const parameter of parameters) {
    const row = table.getByRole("row").filter({ has: table.page().getByRole("rowheader", { name: parameter.name, exact: true }) })
      .filter({ has: table.page().getByRole("cell", { name: group, exact: true }) });
    const cells = row.getByRole("cell");
    await expect(cells).toHaveCount(3);
    const displayed = [...displayNumbers(await cells.nth(1).innerText()), ...displayNumbers(await cells.nth(2).innerText())];
    const expected = [parameter.estimate, parameter.se, parameter.lower, parameter.upper];
    expect(displayed).toHaveLength(expected.length);
    for (const [index, value] of expected.entries()) {
      // Match the tolerances of the API's nonlinear R-key test.
      expect(Math.abs(displayed[index]! - value), `${group} ${parameter.name} ${index}`).toBeLessThanOrEqual(Math.max(1e-4, Math.abs(value) * 2e-3));
    }
  }
}

for (const locale of ["en", "zh"] as const) {
  for (const width of [1440, 390]) {
    for (const reference of cases) {
      test(`${reference.id} from import to saved XY results (${locale}, ${width}px)`, async ({ page }) => {
        const zh = locale === "zh";
        const t: Translate = (en, cn) => zh ? cn : en;
        await page.setViewportSize({ width, height: 1000 });
        const charts = await openReference(page, reference, zh, t);
        const title = `${reference.id} · ${reference.csv.replaceAll("_", " ")}`;
        await titleChart(charts, title);
        const auc = t("Area under the curve (AUC)", "曲线下面积（AUC）");
        if (reference.id === "R12") {
          await openPart(charts, "summary");
          await select(page, charts, t("Summary mark", "汇总标记"), t("Mean ± SEM", "均值 ± 标准误"));
          await openPart(charts, "curve");
          await charts.getByRole("checkbox", { name: t("Area under the curve (AUC) by experimental unit", "按实验单位计算曲线下面积（AUC）"), exact: true }).check();
        } else {
          await openPart(charts, "curve");
          await select(page, charts, t("Fit model", "拟合模型"), reference.model[zh ? 1 : 0]);
          if (reference.id === "R13") await charts.getByRole("checkbox", { name: t("Compare EC50", "比较 EC50"), exact: true }).check();
        }
        await charts.getByRole("button", { name: t("Save chart", "保存图表"), exact: true }).click();
        await expect(charts.getByTestId("chart-state")).toHaveText(t("Saved", "已保存"));
        const figure = charts.getByRole("img", { name: title, exact: true });
        await expect(figure.locator("canvas").first()).toBeVisible();
        const shot = `e2e/test-results/reference-set/${reference.id}-${locale}-${width}`;
        if (reference.id === "R12") {
          // On a phone the settings of an open part lie over what is below the figure.
          await openPart(charts, null);
          await openResults(charts);
          await charts.getByRole("button", { name: auc, exact: true }).click();
          const table = charts.getByRole("table", { name: auc, exact: true });
          const units = aucKeys.cases.find((key) => key.case === "R12 zero")!.units!;
          await expect(table.getByRole("row")).toHaveCount(units.length + 1);
          for (const { group, unit, area } of units) {
            const row = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: unit, exact: true }) });
            await expect(row.getByRole("cell").first()).toHaveText(group);
            await expect(row.getByRole("cell").last()).toHaveText(String(Number(area.toPrecision(4))));
          }
          await captureTable(table, `${shot}-auc`);
        } else {
          const toggle = charts.getByRole("checkbox", { name: t("Show fit parameters", "显示拟合参数"), exact: true });
          await openPart(charts, null);
          await openResults(charts);
          await openPart(charts, "curve");
          const table = charts.getByRole("table", { name: t("Fit parameters", "拟合参数"), exact: true });
          await expect(table).toBeVisible();
          await toggle.uncheck();
          await expect(table).toHaveCount(0);
          await toggle.check();
          await openPart(charts, null);
          await expect(table.getByRole("columnheader").last()).toHaveText(t("95% CI", "95% 置信区间"));
          for (const name of reference.keys) {
            const { parameters } = fitKeys.cases.find((key) => key.case === name)!;
            await expectFit(table, reference.id === "R13" ? name : t("All", "全部"), parameters!);
          }
          if (reference.id === "R13") {
            const comparison = charts.getByTestId("chart-test-results");
            await expect(notCompared(charts)).toContainText(t(
              "some or all observations lack experimental unit IDs", "部分或全部观测未声明实验单位"));
            await expect(notCompared(charts)).toContainText(t("at least two units per group", "每组至少两个单位"));
            await expect(comparison.getByRole("columnheader", { name: "P", exact: true })).toHaveCount(0);
            for (const name of reference.keys) {
              const ec50 = fitKeys.cases.find((key) => key.case === name)!.parameters!.find((row) => row.name === "EC50")!;
              const cells = comparison.getByRole("row").filter({ has: page.getByRole("cell", { name, exact: true }) }).getByRole("cell");
              const shown = [...displayNumbers(await cells.nth(1).innerText()), ...displayNumbers(await cells.nth(2).innerText())];
              for (const [index, value] of [ec50.estimate, ec50.lower, ec50.upper].entries()) {
                expect(Math.abs(shown[index]! - value)).toBeLessThanOrEqual(Math.max(1e-4, Math.abs(value) * 2e-3));
              }
            }
            const download = page.waitForEvent("download");
            await charts.getByRole("link", { name: t("Download JSON", "下载 JSON"), exact: true }).click();
            const { result: { analysis } } = JSON.parse(await readFile(await (await download).path(), "utf8"));
            expect(analysis).toMatchObject({ method: "ec50_intervals", ec50NotCompared: { reason: "units-not-declared" }, result: { p: null, statistic: null } });
            await comparison.screenshot({ path: `${shot}-ec50.png`, animations: "disabled" });
            if (width === 390) await captureTable(comparison.getByRole("table"), `${shot}-ec50-values`);
          }
          await captureTable(table, `${shot}-parameters`);
        }
        await figure.screenshot({ path: `${shot}-chart.png`, animations: "disabled" });
      });
    }
  }
}

for (const locale of ["en", "zh"] as const) {
  test(`R13 with declared units gives the ratio of the EC50s (${locale})`, async ({ page }) => {
    const zh = locale === "zh";
    const t: Translate = (en, cn) => zh ? cn : en;
    await page.setViewportSize({ width: 1440, height: 1000 });
    const reference = cases[1];
    const charts = await openReference(page, reference, zh, t, true);
    await openPart(charts, "curve");
    await select(page, charts, t("Fit model", "拟合模型"), reference.model[zh ? 1 : 0]);
    await charts.getByRole("checkbox", { name: t("Compare EC50", "比较 EC50"), exact: true }).check();
    await charts.getByRole("button", { name: t("Save chart", "保存图表"), exact: true }).click();
    await expect(charts.getByTestId("chart-state")).toHaveText(t("Saved", "已保存"));
    await openResults(charts);
    const comparison = charts.getByTestId("chart-test-results");
    const row = comparison.getByRole("row").filter({ hasText: t("Welch t-test on per-unit log10 EC50", "按实验单位的 log10 EC50 进行 Welch t 检验") });
    const key = fitKeys.cases.find((item) => item.case === "R13 per-unit EC50 ratio")!;
    const cells = row.getByRole("cell");
    await expect(cells.nth(4)).toContainText(t("Geometric mean EC50 ratio", "EC50 几何均值比"));
    // The ratio, its confidence level, and its interval, in the units and direction of the table.
    const [ratio, , lower, upper] = displayNumbers((await cells.nth(4).innerText()).replace(/^.*?(?=[\d.]+ \()/, ""));
    for (const [shown, expected] of [[ratio, key.ratio], [lower, key.lower], [upper, key.upper]]) {
      expect(Math.abs(shown! / expected! - 1)).toBeLessThan(3e-3);
    }
    await expect(cells.nth(5)).toHaveText("Compound A 3 · Compound B 3");
    await expect(notCompared(charts)).toHaveCount(0);
    await comparison.screenshot({ path: `e2e/test-results/reference-set/R13-units-${locale}.png`, animations: "disabled" });
  });
}
