import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";
import type { APIResponse, Locator, Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { unlock, openResults } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires isolated local API.");

const references = "../contracts/fixtures/v25";
const richTitle = "M8 *Rate*_{index} \\alpha";
const r20 = {
  R01: {
    mapping: { sample: "animal", group: "group", value: "value" },
    spec: { summary: "mean_sd", test: { method: "welch_t", alternative: "two-sided" } },
    methods: ["Welch's t-test", "Welch t 检验"],
  },
  R05: {
    mapping: { sample: "well", group: "treatment", value: "value" },
    spec: { kind: "bar_points", summary: "mean_sd", test: { method: "one_way_anova", comparisons: "dunnett" } },
    methods: ["One-way ANOVA", "单因素方差分析"],
  },
  R09: {
    mapping: { sample: "animal", group: "genotype", factorB: "treatment", value: "value" },
    spec: { kind: "factor_bar", summary: "mean_sd", test: { method: "two_way_anova", comparisons: "within_group" } },
    methods: ["Two-way ANOVA", "双因素方差分析"],
  },
  R12: {
    mapping: { sample: "animal", group: "group", x: "time_min", value: "glucose" },
    spec: { kind: "xy", summary: "mean_sem", showPoints: false,
      test: { method: "repeated_anova", comparisons: "per_time", adjustment: "sidak" } },
    methods: ["Repeated-measures ANOVA", "重复测量方差分析"],
  },
};

async function json(response: APIResponse) {
  expect(response.ok(), `${response.url()} returned ${response.status()}`).toBeTruthy();
  return response.json();
}

const csv = (name: string, buffer: Buffer) => ({ name, mimeType: "text/csv", buffer });

// Follow the live figure setup: real upload, preparation preview, apply, and frozen charts.
async function applySource(page: Page, base: string, files: ReturnType<typeof csv>, mapping: Record<string, string>, expectedRevision?: string) {
  const { token } = await json(await page.request.post(`${base}/preview`, { multipart: {
    files, plan: JSON.stringify({ mapping: { ...mapping, experimentalUnit: mapping.sample }, analysisUnit: "experimental_unit" }),
    ...(expectedRevision ? { expectedRevision } : {}),
  } }));
  const { revisionId } = await json(await page.request.post(`${base}/apply`, { data: { token, expectedRevision } }));
  return revisionId as string;
}

async function select(scope: Locator, name: string, option: string | RegExp) {
  const field = scope.getByRole("combobox", { name, exact: true });
  await expect(field).toBeEnabled();
  await field.click();
  await scope.page().getByRole("option", { name: option, exact: typeof option === "string" }).click();
}

async function download(control: Locator, file: string) {
  await expect(control).toBeVisible();
  await expect(control).toBeEnabled();
  const pending = control.page().waitForEvent("download");
  await control.click();
  const artifact = await pending;
  await artifact.saveAs(file);
  expect(await artifact.failure()).toBeNull();
}

async function expectPreflightAbove(preflight: Locator, control: Locator) {
  await expect(preflight).toBeVisible();
  await expect(control).toBeVisible();
  // The page still settles as a chart loads: two boxes taken apart are not of one layout.
  await expect(async () => {
    const position = (await preflight.boundingBox())!;
    const below = (await control.boundingBox())!;
    expect(await preflight.boundingBox()).toEqual(position);
    expect(position.y + position.height).toBeLessThanOrEqual(below.y + 1);
  }).toPass({ timeout: 10_000 });
}

async function expectFits(page: Page, control: Locator, width: number) {
  await expect(control).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width + 1);
  const bounds = (await control.boundingBox())!;
  expect(bounds.x).toBeGreaterThanOrEqual(0);
  expect(bounds.x + bounds.width).toBeLessThanOrEqual(width + 1);
}

type PaintedLabel = { text: string; font: string; y: number };

async function observeLabels(page: Page) {
  await page.addInitScript(() => {
    const labels: PaintedLabel[] = [];
    Object.defineProperty(window, "m8PaintedLabels", { value: labels });
    const original = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function (text, x, y, maxWidth) {
      if (this.canvas.closest('[data-testid="render-plan-chart"]') && ["Rate", "index", " α"].includes(text)) {
        labels.push({ text, font: this.font, y });
      }
      return original.call(this, text, x, y, maxWidth);
    };
  });
}

async function readResearchZip(file: string) {
  // Use the same API Python as the live distribution artifact check.
  const python = process.env.LABVIZ_E2E_ARTIFACT_PYTHON ?? "../api/.venv/Scripts/python.exe";
  const { stdout } = await promisify(execFile)(python, ["-c", `
import io, json, sys, zipfile
from openpyxl import load_workbook

with zipfile.ZipFile(sys.argv[1]) as archive:
    assert archive.testzip() is None
    assert archive.read("figure.png").startswith(b"\\x89PNG\\r\\n\\x1a\\n")
    assert b"<svg" in archive.read("figure.svg")
    assert archive.read("figure.pdf").startswith(b"%PDF")
    assert archive.read("figure.tiff")[:4] in (b"II*\\x00", b"MM\\x00*")
    with io.BytesIO(archive.read("Source Data.xlsx")) as source:
        workbook = load_workbook(source, read_only=True)
        assert workbook.sheetnames == ["A", "B", "C", "D", "Stored analyses"]
        assert all(len(list(sheet.iter_rows(max_row=2, values_only=True))) == 2 for sheet in workbook)
        workbook.close()
    print(json.dumps([archive.read(f"notes.{language}.txt").decode("utf-8") for language in ("en", "zh")]))
`, file], { timeout: 30_000 });
  return JSON.parse(stdout) as string[];
}

for (const locale of ["en", "zh"] as const) {
  for (const width of [1440, 390]) {
    test(`M8 live research export (${locale}-${width})`, async ({ page }, testInfo) => {
      test.setTimeout(240_000);
      const t = (en: string, zh: string) => locale === "zh" ? zh : en;
      await page.setViewportSize({ width, height: 900 });
      await observeLabels(page);
      await unlock(page);

      const manifest = JSON.parse(await readFile(join(references, "manifest.json"), "utf8")) as {
        entries: Array<{ id: string; file: string; panels?: Array<keyof typeof r20> }>;
      };
      const entries = new Map(manifest.entries.map((entry) => [entry.id, entry]));
      const panels = entries.get("R20")!.panels!;
      expect(panels).toEqual(["R01", "R05", "R09", "R12"]);
      const source = async (id: string) => {
        const file = entries.get(id)!.file;
        return csv(file, await readFile(join(references, file)));
      };
      const uploaded = await json(await page.request.post("/api/v1/projects", { multipart: { file: await source("R01") } }));
      await expect.poll(async () => (await json(await page.request.get(`/api/v1/jobs/${uploaded.job.id}`))).stage).toBe("ready");
      const workspace = `/workspace/${uploaded.projectId}`;
      const base = `/api/v1/projects/${uploaded.projectId}/research`;
      const saveChart = async (revisionId: string, spec: object) => json(await page.request.post(`${base}/charts`, { data: { revisionId, spec } }));
      const small = await applySource(page, base, csv("small-sd.csv", Buffer.from("sample,value,unit\na,2,mV\nb,4,mV\n")),
        { sample: "sample", value: "value", unit: "unit" });
      await saveChart(small, { title: "Small SD", kind: "grouped_strip", summary: "mean_sd" });
      const chartIds: string[] = [];
      let revision = small;
      for (const id of panels) {
        const { mapping, spec } = r20[id];
        revision = await applySource(page, base, await source(id), mapping, revision);
        if (id === "R01") await saveChart(revision, { title: richTitle, kind: "grouped_strip", summary: "none" });
        chartIds.push((await saveChart(revision, { ...spec, title: id })).id);
      }
      const figure = await json(await page.request.post(`${base}/figure-boards`, { data: {
        schemaVersion: 2, title: "R20", layout: { rows: 2, cols: 2, labelStyle: "journal" },
        canvas: { sizePreset: "journal_183" },
        panels: chartIds.map((chartId, index) => ({ id: `p${index + 1}`, label: "ABCD"[index], layers: [{ kind: "chart", chartId }] })),
      } }));
      expect(figure.spec.canvas.sizePreset).toBe("journal_183");

      await page.goto(workspace);
      await page.getByRole("button", { name: "Research workspace", exact: true }).click();
      if (locale === "zh") {
        await page.getByLabel("Language", { exact: true }).click();
        await page.getByRole("option", { name: "中文", exact: true }).click();
      }

      await page.getByRole("tab", { name: t("Data and chart", "数据与图"), exact: true }).click();
      const charts = page.getByTestId("research-charts");
      await openResults(charts);
      const png = charts.getByRole("link", { name: t("Download PNG", "下载 PNG"), exact: true });
      const cleanText = t("No problems found", "未发现问题");
      await select(charts, t("Saved charts", "已保存图表"), /^M8 /);
      const clean = charts.getByText(cleanText, { exact: true });
      await expectPreflightAbove(clean, png);
      const preview = charts.getByRole("img", { name: "M8 Rateindex α", exact: true });
      await expect(preview.locator("canvas")).toBeVisible();
      await expect.poll(() => preview.evaluate(() => {
        const labels = (window as unknown as { m8PaintedLabels: PaintedLabel[] }).m8PaintedLabels;
        const rate = labels.findLast((label) => label.text === "Rate");
        const index = labels.findLast((label) => label.text === "index");
        const alpha = labels.findLast((label) => label.text === " α");
        const size = (label: PaintedLabel) => Number(label.font.match(/([\d.]+)px/)?.[1]);
        return !!(rate && index && alpha && rate.font.includes("italic") && size(index) < size(rate) && index.y > rate.y);
      }), "canvas paints italics, a smaller lowered subscript and α").toBe(true);
      await expectFits(page, clean, width);
      await preview.screenshot({ path: testInfo.outputPath("rich-text-preview.png"), animations: "disabled" });

      await select(charts, t("Saved charts", "已保存图表"), /^Small SD /);
      const title = t("Figure preflight", "组合图预检");
      const preflight = charts.getByRole("region", { name: title, exact: true });
      await expect(preflight.getByRole("status")).toHaveText(t("1 warning · 0 notes", "1 条警告 · 0 条提示"));
      await expect(preflight.getByRole("heading", { name: t("Panel A", "面板 A"), exact: true })).toBeVisible();
      const warning = preflight.getByRole("listitem").filter({ hasText: t("Some SD bars use very small samples.", "部分 SD 误差线的样本量过小。") });
      await expectFits(page, warning, width);
      await expectPreflightAbove(preflight, png);
      await expectFits(page, png, width);
      await expect(charts.getByRole("button", { name: t("Download TIFF", "下载 TIFF"), exact: true })).toBeEnabled();
      await preflight.screenshot({ path: testInfo.outputPath("chart-preflight.png"), animations: "disabled" });
      const pngFile = testInfo.outputPath("small-sd.png");
      await download(png, pngFile);
      expect((await readFile(pngFile)).subarray(0, 8)).toEqual(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));

      await page.getByRole("tab", { name: t("Figures", "图表"), exact: true }).click();
      const board = page.getByTestId("figure-workspace");
      const image = board.getByRole("img", { name: t("Saved composed figure", "已保存组合图"), exact: true });
      await expect.poll(() => image.evaluate((el) => (el as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
      await board.getByRole("button", { name: t("Figure appearance and shared axes", "组合图外观与共享坐标"), exact: true }).click();
      const preset = board.getByRole("combobox", { name: t("Canvas width preset", "画布宽度预设"), exact: true });
      const journal = t("Journal", "期刊");
      await expect(preset).toHaveText(`${journal} · 183 mm`);
      await preset.click();
      await expect(page.getByRole("option", { name: `${journal} · 89 mm`, exact: true })).toBeVisible();
      await page.keyboard.press("Escape");
      const report = await json(await page.request.get(`${base}/figure-boards/${figure.id}/preflight`));
      expect(report.widthMm).toBe(183);
      expect(report.unavailablePanels).toEqual([]);
      const inspector = board.getByTestId("figure-inspector");
      const figurePreflight = report.findings.length ? inspector.getByRole("region", { name: title, exact: true })
        : inspector.getByText(cleanText, { exact: true });
      const figurePng = inspector.getByRole("link", { name: t("Download figure PNG", "下载组合图 PNG"), exact: true });
      await expectPreflightAbove(figurePreflight, figurePng);
      if (report.findings.length) {
        await expect(figurePreflight.getByRole("listitem")).toHaveCount(report.findings.length);
        const findings: string[] = report.findings.map((finding: { en: string; zh: string }) => finding[locale]);
        for (const message of new Set(findings)) {
          await expect(figurePreflight.getByRole("listitem").filter({ hasText: message }))
            .toHaveCount(findings.filter((finding) => finding === message).length);
        }
      }
      await expectFits(page, figurePreflight, width);
      await expectFits(page, figurePng, width);
      await figurePreflight.screenshot({ path: testInfo.outputPath("r20-preflight.png"), animations: "disabled" });

      await page.getByRole("tab", { name: t("Outputs", "输出"), exact: true }).click();
      const outputs = page.getByTestId("reuse-workspace");
      await select(outputs, t("Saved figure for template / output", "用于模板／输出的已保存组合图"), /^R20 · /);
      await outputs.getByRole("spinbutton", { name: t("TIFF resolution (dpi)", "TIFF 分辨率（dpi）"), exact: true }).fill("300");
      await outputs.getByRole("button", { name: t("Preview included output files", "预览输出内容"), exact: true }).click();
      const output = outputs.getByTestId("output-preview");
      await expect(output).toContainText("Source Data.xlsx");
      await output.getByRole("checkbox", { name: t("I reviewed the included data, identifiers and notes", "我已核对包含的数据、标识符及说明"), exact: true }).check();
      const freeze = output.getByRole("button", { name: t("Save frozen output", "保存冻结输出"), exact: true });
      await expectFits(page, freeze, width);
      await output.screenshot({ path: testInfo.outputPath("r20-output.png"), animations: "disabled" });
      await freeze.click();
      const zip = outputs.getByRole("link", { name: new RegExp(`^${t("Download research ZIP", "下载研究 ZIP")} · `) });
      await expectFits(page, zip, width);
      const zipFile = testInfo.outputPath("r20.zip");
      await download(zip, zipFile);
      const notes = await readResearchZip(zipFile);
      for (const [language, text] of notes.entries()) {
        const paragraphs = text.split("\n\n");
        expect(paragraphs).toHaveLength(8);
        for (const [index, id] of panels.entries()) {
          const label = "ABCD"[index];
          expect(paragraphs[index]).toMatch(new RegExp(`^${label}.*\\bn = \\d+`));
          expect(paragraphs[index + panels.length]).toMatch(new RegExp(`^${label}`));
          expect(paragraphs[index + panels.length]).toContain(r20[id].methods[language]);
        }
      }

      await page.getByRole("button", { name: t("Back to quick plot", "返回快速出图"), exact: true }).click();
      await page.goto(`${workspace}?step=export`);
      const main = page.getByRole("main");
      await expect(main.getByRole("heading", { name: t("Prepare publication export", "准备论文图导出"), exact: true })).toBeVisible();
      await select(main, t("Figure size", "图表尺寸"), t("Double column", "双栏图"));
      await select(main, t("Format", "格式"), "TIFF");
      const tiff = main.getByRole("button", { name: t("Download TIFF", "下载 TIFF"), exact: true });
      await expectFits(page, tiff, width);
      await expect(tiff).toBeEnabled();
      const back = main.getByRole("button", { name: t("Back", "上一步"), exact: true });
      await expectFits(page, back, width);
      await expect.poll(() => back.evaluate((button) => {
        const label = Array.from(button.childNodes).find((node) => node.nodeType === Node.TEXT_NODE && node.textContent?.trim());
        if (!label) return 0;
        const range = document.createRange();
        range.selectNodeContents(label);
        return range.getClientRects().length;
      }), "export back button label fits on one line").toBe(1);
      await tiff.scrollIntoViewIfNeeded();
      await page.screenshot({ path: testInfo.outputPath("publication-export.png"), animations: "disabled" });
    });
  }
}
