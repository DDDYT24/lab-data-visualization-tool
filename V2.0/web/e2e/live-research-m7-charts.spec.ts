import { mkdir, mkdtemp, readFile, realpath } from "node:fs/promises";
import { tmpdir } from "node:os";
import { isAbsolute, join, relative, resolve, sep } from "node:path";
import type { Locator, Page } from "@playwright/test";
import type { RenderPlan } from "../src/domain/render-plan";
import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

const shotRoot = process.env.LABVIZ_E2E_SCREENSHOT_DIR ??
  (process.env.LABVIZ_E2E_LIVE === "1" ? join(tmpdir(), "labviz-m7-shots") : undefined);

async function evidenceDirectory(name: string) {
  if (!shotRoot) return undefined;
  // On Windows tmpdir() can be an 8.3 short path while realpath() returns the long one; accept either.
  const temporary = [resolve(tmpdir()), await realpath(tmpdir())];
  const target = resolve(shotRoot);
  const insideTemp = (path: string) =>
    temporary.some((root) => {
      const child = relative(root, path);
      return child !== ".." && !child.startsWith(`..${sep}`) && !isAbsolute(child);
    });
  if (!insideTemp(target)) throw new Error("M7 browser evidence must be saved under the OS temporary directory.");
  await mkdir(target, { recursive: true });
  const actual = await realpath(target);
  if (!insideTemp(actual)) throw new Error("M7 browser evidence directory resolves outside the OS temporary directory.");
  const directory = await mkdtemp(join(actual, `${name}-`));
  console.log(`M7 browser evidence: ${directory}`);
  return directory;
}

async function openTable(page: Page, type: "Counts" | "Survival", zh: boolean) {
  const unlocked = page.waitForResponse((response) => response.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${encodeURIComponent(process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY!)}`);
  expect((await unlocked).ok()).toBeTruthy();
  await page.locator('input[type="file"]').setInputFiles({
    name: "start.csv", mimeType: "text/csv", buffer: Buffer.from("x,y\n1,2\n"),
  });
  await expect(page.getByRole("heading", { name: "Confirm your data" })).toBeVisible();
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  const research = page.getByTestId("research-workspace");
  await expect(research.getByText("Saved state", { exact: true })).toBeVisible();
  if (zh) {
    await page.getByLabel("Language").click();
    await page.getByRole("option", { name: "中文", exact: true }).click();
  }
  await research.getByRole("button", { name: zh ? "表格" : "Table", exact: true }).click();
  await research.getByRole("button", { name: zh ? (type === "Counts" ? "计数表" : "生存表") : type, exact: true }).click();
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  return research;
}

const cell = (research: Locator, row: number, column: number) =>
  research.getByTestId("research-table-grid").locator(`[role="row"][data-id="${row}"] [data-field="c${column}"]`);

async function paste(research: Locator, value: string, row = 0, column = 0) {
  const page = research.page();
  await page.evaluate((text) => navigator.clipboard.writeText(text), value);
  await cell(research, row, column).click();
  await page.keyboard.press("ControlOrMeta+V");
}

async function fixtureRows(name: string) {
  return (await readFile(`../contracts/fixtures/v25/${name}.csv`, "utf8"))
    .trim().split(/\r?\n/).slice(1).map((row) => row.split(","));
}

async function preview(research: Locator, zh: boolean, label: string) {
  const response = research.page().waitForResponse((reply) => reply.url().endsWith("/research/table/chart"));
  await research.getByRole("button", { name: zh ? "预览图表" : "Preview chart", exact: true }).click();
  const reply = await response;
  expect(reply.ok()).toBeTruthy();
  const { plan }: { plan: RenderPlan } = await reply.json();
  const figure = research.getByRole("img", { name: label, exact: true });
  await expect(figure).toHaveAttribute("data-plan-hash", plan.planHash);
  await expect(figure.locator("canvas")).toBeVisible();
  return plan.panels[0]!;
}

async function capture(research: Locator, directory: string | undefined, name: string, exports: boolean) {
  if (!directory) return;
  await research.screenshot({ path: join(directory, `${name}.png`), animations: "disabled" });
  if (!exports) return;
  for (const format of ["PNG", "SVG", "PDF"]) {
    const downloaded = research.page().waitForEvent("download");
    await research.getByRole("button", { name: `Download ${format}`, exact: true }).click();
    const file = join(directory, `${name}-export.${format.toLowerCase()}`);
    await (await downloaded).saveAs(file);
    const bytes = await readFile(file);
    expect(bytes.length).toBeGreaterThan(1000);
    if (format === "PNG") expect(bytes.subarray(1, 4).toString()).toBe("PNG");
    if (format === "SVG") expect(bytes.toString()).toContain("<svg");
    if (format === "PDF") expect(bytes.subarray(0, 4).toString()).toBe("%PDF");
  }
}

const variants = [
  { locale: "en", width: 1440 },
  ...(shotRoot ? [{ locale: "en", width: 390 }, { locale: "zh", width: 1440 }, { locale: "zh", width: 390 }] : []),
];

test.use({ viewport: { width: 1440, height: 1000 } });

for (const { locale, width } of variants) {
  const zh = locale === "zh";
  const suffix = `${locale}-${width}`;
  const exports = !zh && width === 1440;
  test(`R17 stacked and percent stacked counts with Pearson chi-square (${suffix})`, async ({ page }) => {
    const directory = await evidenceDirectory(`r17-${suffix}`);
    const research = await openTable(page, "Counts", zh);
    await page.setViewportSize({ width, height: 1000 });
    const rows = await fixtureRows("R17_proportions");
    const groups = [...new Set(rows.map(([group]) => group))];
    const outcomes = [...new Set(rows.map(([, outcome]) => outcome))];
    await paste(research, [
      ["Outcome", ...groups],
      ...outcomes.map((outcome) => [outcome, ...groups.map((group) =>
        rows.find(([condition, label]) => condition === group && label === outcome)![2])]),
    ].map((row) => row.join("\t")).join("\n"));
    await expect(cell(research, 1, 1)).toHaveText("26");
    const stacked = zh ? "堆叠柱" : "Stacked bars";
    const percent = zh ? "百分比堆叠柱" : "100% stacked bars";
    const result = research.getByText(zh ? "Pearson χ²(2) = 25.11，p < 0.0001。" : "Pearson χ²(2) = 25.11, p < 0.0001.", { exact: true });
    await preview(research, zh, stacked);
    await expect(result).toBeVisible();
    await capture(research, directory, "stacked", exports);
    await research.getByRole("combobox", { name: zh ? "图表样式" : "Chart style", exact: true }).click();
    await page.getByRole("option", { name: percent, exact: true }).click();
    await preview(research, zh, percent);
    await expect(result).toBeVisible();
    await capture(research, directory, "percent-stacked", exports);
  });

  test(`R16 Kaplan–Meier confidence bands, censoring, risk and log-rank (${suffix})`, async ({ page, expectConsoleError }) => {
    const directory = await evidenceDirectory(`r16-${suffix}`);
    const research = await openTable(page, "Survival", zh);
    await page.setViewportSize({ width, height: 1000 });
    const rows = await fixtureRows("R16_survival");
    await paste(research, [
      "time\tevent\tgroup", ...rows.map(([, group, time, event]) => [time, event, group].join("\t")),
    ].join("\n"));
    await expect(cell(research, 1, 1)).toHaveText("0");
    const label = zh ? "Kaplan–Meier 生存曲线" : "Kaplan–Meier survival";
    const result = research.getByText(zh ? "对数秩检验 χ²(2) = 2.123，p = 0.35。" : "Log-rank χ²(2) = 2.123, p = 0.35.", { exact: true });
    const risk = research.getByRole("table", { name: zh ? "风险人数" : "Number at risk" });
    const panel = await preview(research, zh, label);
    expect(panel.marks.filter((mark) => mark.kind === "band")).toHaveLength(3);
    expect(panel.marks.filter((mark) => mark.kind === "points" && mark.marker === "|")).toHaveLength(3);
    await expect(risk.getByRole("rowheader")).toHaveText(["Control", "Treatment A", "Treatment B"]);
    await expect(result).toBeVisible();
    await capture(research, directory, "survival-band", exports);

    await research.getByRole("switch", { name: zh ? "95% log-log 置信区间带" : "95% log-log confidence band" }).uncheck();
    const withoutBand = await preview(research, zh, label);
    expect(withoutBand.marks).toEqual(panel.marks.filter((mark) => mark.kind !== "band"));
    await expect(risk).toBeVisible();
    await expect(result).toBeVisible();
    await capture(research, directory, "survival-no-band", exports);

    await paste(research, "2", 1, 1);
    await expect(cell(research, 1, 1)).toHaveText("2");
    expectConsoleError(/422/);
    await research.getByRole("button", { name: zh ? "预览图表" : "Preview chart", exact: true }).click();
    const warning = research.getByRole("alert").filter({
      hasText: zh ? "第 2 行：事件须填写 0 或 1。" : "Row 2: enter 0 or 1 for the event.",
    });
    await expect(warning).toBeVisible();
    await expect(research.getByRole("img", { name: label, exact: true })).toHaveCount(0);
    await capture(research, directory, "survival-refusal", false);
  });
}
