import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures";
import { unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

/** Where to leave screenshots of each step, when someone wants to look at them. */
const shots = process.env.LABVIZ_E2E_SCREENSHOTS;
type Rows = (string | number | null)[][];

/** A workbook with the rows on its sheet `Data`, as Excel would hold them. */
function workbook(rows: Rows): Buffer {
  const python = process.env.LABVIZ_E2E_ARTIFACT_PYTHON ?? "../api/.venv/Scripts/python.exe";
  return execFileSync(python, ["-I", "-c", `
import io, json, sys
from openpyxl import Workbook
book = Workbook(); sheet = book.active; sheet.title = "Data"
for row in json.load(sys.stdin): sheet.append(row)
stream = io.BytesIO(); book.save(stream); sys.stdout.buffer.write(stream.getvalue())
`], { input: JSON.stringify(rows) });
}

/** Stands in for the desktop program, which follows the file; the page knows it by an id and a name. */
async function desktop(page: Page, linked: Buffer | null, chosen: Rows = START) {
  let bytes = linked, away = false;
  const taken: string[] = [];
  const sha = () => createHash("sha256").update(bytes!).digest("hex");
  const link = () => ({
    id: "link-1", projectId: "p", name: "assay.xlsx", taken: taken.at(-1) ?? null, state: away ? "not-found" : "linked",
    problem: away ? { code: "workbook-not-found", message: { en: "The file was moved, renamed or deleted. Locate it to keep the link.", zh: "文件已被移动、重命名或删除。请重新定位文件以保留链接。" } } : null,
    copy: { sha256: sha(), size: bytes!.length, savedUtcSeconds: 1 },
  });
  await page.addInitScript(() => {
    Object.defineProperty(window, "labvizDesktopTransport", { configurable: true, value: { url: `${location.origin}/preferences`, token: "stand-in", workbookLinks: { canChoose: true } } });
  });
  // The project details ask the same program for its backups.
  await page.route(/\/maintenance\/status/, (route) => route.fulfill({ json: { operation: null, backups: [] } }));
  await page.route(/\/workbook-links/, async (route) => {
    const action = new URL(route.request().url()).pathname.split("/").at(-1);
    if (action === "content") return route.fulfill({ body: bytes!, contentType: "application/octet-stream", headers: { "X-LabViz-SHA256": sha() } });
    if (action === "choose" || action === "locate") { away = false; bytes ??= workbook(chosen); return route.fulfill({ json: { link: link() } }); }
    if (action === "take") { taken.push(route.request().postDataJSON().sha256); return route.fulfill({ json: { link: link() } }); }
    if (action === "unlink") { bytes = null; return route.fulfill({ json: { id: "link-1", state: "unlinked" } }); }
    return route.fulfill({ json: { canChoose: true, problem: null, links: bytes ? [link()] : [] } });
  });
  return { save(rows: Rows) { bytes = workbook(rows); }, move() { away = true; }, taken, sha };
}

const START: Rows = [["Sample", "WT", "KO"], ["s1", 4.1, 6.2], ["s2", 4.4, 6.8], ["s3", 3.9, 7.1], ["s4", 4.6, 6.5], ["s5", 4.2, 6.9]];
/** The grid of a grouped table reads its first column as the names of the rows. */
const table = (rows: Rows, sha256: string, excluded: { row: number; column: number; reason: string }[] = []) => ({
  tableType: "grouped", replicates: "experimental_units", cells: rows.map((row) => row.map((cell) => String(cell ?? ""))), excluded,
  workbook: { file: "assay.xlsx", sheet: "Data", headerRow: 1, sha256 },
});
const COLUMNS: Rows = START.map((row) => row.slice(1));

for (const [width, locale, scheme] of [[1440, "en", "light"], [1440, "zh", "dark"], [390, "en", "dark"], [390, "zh", "light"]] as const) {
  test(`a save in Excel is told, taken over and undone at ${width}px, ${locale}, ${scheme}`, async ({ page }) => {
    const t = (en: string, zh: string) => locale === "zh" ? zh : en;
    const shot = async (name: string) => { if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/${width}-${locale}-${scheme}-${name}.png` }); } };
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: scheme });
    const file = await desktop(page, workbook(COLUMNS));
    await unlock(page);
    if (locale === "zh") {
      await page.getByLabel("Language", { exact: true }).click();
      await page.getByRole("option", { name: "中文", exact: true }).click();
    }
    // 6.8 is left out by hand.
    const made = await page.request.post("/api/v1/projects/table", { data: { title: "Assay", table: { ...table(COLUMNS, file.sha(), [{ row: 2, column: 1, reason: "Spilled" }]), tableType: "column" } } });
    expect(made.ok(), await made.text()).toBeTruthy();
    const { projectId } = await made.json();
    const base = `/api/v1/projects/${projectId}/research`;
    const { revisionId } = await (await page.request.get(base)).json();
    const chart = async (title: string, test: object | null) => {
      const answer = await page.request.post(base + "/charts", { data: { revisionId, spec: { title, summary: "mean_sd", ...(test && { test }) } } });
      expect(answer.ok(), await answer.text()).toBeTruthy();
      return (await answer.json()).id as string;
    };
    const board = await page.request.post(base + "/figure-boards", { data: { title: "Figure 1", panelChartIds: [await chart("Shown", null), await chart("Compared", { method: "welch_t" })] } });
    expect(board.ok(), await board.text()).toBeTruthy();
    const boardUrl = `${base}/figure-boards/${(await board.json()).id}`;
    const picture = async () => {
      await expect.poll(async () => (await (await page.request.get(boardUrl)).json()).artifactState).toBe("ready");
      return { spec: (await (await page.request.get(boardUrl)).json()).spec, svg: await (await page.request.get(boardUrl + "/artifact/svg")).text() };
    };
    const before = await picture();

    await page.goto(`/workspace/${projectId}`);
    const research = page.getByTestId("research-workspace");
    const linked = research.getByTestId("linked-workbook");
    await expect(linked).toContainText("assay.xlsx · Data");
    const notice = research.getByTestId("workbook-changes");
    await expect(notice).toHaveCount(0);
    // The chart shown is the last one saved, which compares the two groups.
    await shot("1-linked");

    // Three cells changed, a row inserted, a row added and a column renamed, in one save.
    file.save([["Control", "KO"], [4.1, 6.2], [5.0, 7.7], [4.4, 6.8], [3.8, 7.3], [4.6, 6.4], [4.2, 6.9], [4.5, 7]]);
    const saved = Date.now();
    await expect(notice).toBeVisible();
    await expect(notice).toContainText(t("assay.xlsx has changed", "assay.xlsx 有改动"));
    expect(Date.now() - saved).toBeLessThan(5000);
    for (const words of [t("Column WT is now called Control", "列 WT 改名为 Control"), t("3 cells changed", "改动了 3 个单元格"), "7.1 → 7.3",
      t("1 row added at the end", "末尾新增 1 行"), t("1 row inserted", "中间插入 1 行"), t("1 exclusion stays with its value", "1 个排除项仍跟随原来的数值")]) await expect(notice).toContainText(words);
    const result = notice.getByRole("table");
    await expect(result.getByRole("row").filter({ has: page.getByRole("rowheader", { name: /^n · / }) }).first()).toContainText("5");
    // n, the difference with its interval, and P: before and after.
    for (const name of [/^n · Control/, /^n · KO/, t("^Difference|difference", "差"), /^P|^Adjusted P|P/]) {
      const cells = result.getByRole("row").filter({ has: page.getByRole("rowheader", { name: new RegExp(name) }) }).first().getByRole("cell");
      await expect(cells).toHaveCount(2);
      expect(await cells.nth(0).textContent()).not.toBe(await cells.nth(1).textContent());
    }
    await notice.scrollIntoViewIfNeeded();
    await shot("2-notice");
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();

    const grid = research.getByTestId("research-table-grid");
    await expect(grid).not.toContainText("Control");
    await notice.getByRole("button", { name: t("Take over", "采用新数据"), exact: true }).click();
    await expect(grid).toContainText("Control");
    await expect(notice).toHaveCount(0);
    await expect.poll(() => file.taken).toEqual([file.sha()]);
    await shot("3-taken");
    const banner = page.getByRole("banner");
    await banner.getByRole("button", { name: t("Undo: take over workbook", "撤销：采用工作簿数据") }).click();
    await expect(grid).not.toContainText("Control");
    await expect(notice).toBeVisible();
    await banner.getByRole("button", { name: t("Redo: take over workbook", "重做：采用工作簿数据") }).click();
    await expect(grid).toContainText("Control");

    // The figure is redone on the new data as a draft; the saved one stays as it is.
    await page.getByRole("tab", { name: t("Figures", "组合图"), exact: true }).click();
    const older = page.getByTestId("figure-older-data");
    await expect(older).toContainText(t("The table has changes that this figure does not show.", "表格中有此组合图尚未反映的改动。"));
    await shot("4-figure");
    await older.getByRole("button", { name: t("Save table and redraw", "保存表格并重画") }).click();
    await expect(page.getByTestId("figure-redrawn")).toContainText(t("Panels A, B are drawn on the current data in this draft.", "此草稿中的面板 A, B 已用当前数据重画。"));
    await expect(page.getByTestId("figure-save-state")).toHaveText(t("Unsaved layout", "布局尚未保存"));
    await page.waitForTimeout(shots ? 2500 : 0);
    await shot("5-redrawn");
    expect(await picture()).toEqual(before);
    const { charts } = await (await page.request.get(base + "/charts")).json();
    expect(charts).toHaveLength(4);
    const saves = await (await page.request.get(base)).json();
    expect(saves.data.plan.workbook).toEqual({ file: "assay.xlsx", sheet: "Data", headerRow: 1, sha256: file.sha() });
    expect(saves.data.summary.excluded).toBe(1);

    // A file that is gone keeps the data and offers to be found again.
    await page.getByRole("tab", { name: t("Data and chart", "数据与图"), exact: true }).click();
    file.move();
    const problem = research.getByTestId("workbook-problem");
    await expect(problem).toContainText(t("The file was moved", "文件已被移动"));
    await expect(grid).toContainText("Control");
    await problem.scrollIntoViewIfNeeded();
    await shot("6-gone");
    await problem.getByRole("button", { name: t("Locate file", "重新定位文件") }).click();
    await expect(problem).toHaveCount(0);
  });
}

test("an excluded value that two rows could be is asked about, and a sorted table is named as sorted", async ({ page }) => {
  const rows: Rows = [["WT", "KO"], [1, 5], [2, 6], [2, 7], [4, 8]];
  const file = await desktop(page, workbook(rows));
  await unlock(page);
  const made = await page.request.post("/api/v1/projects/table", { data: { title: "Twins", table: { ...table(rows, file.sha(), [{ row: 2, column: 1, reason: "Spilled" }]), tableType: "column" } } });
  expect(made.ok(), await made.text()).toBeTruthy();
  await page.goto(`/workspace/${(await made.json()).projectId}`);
  const notice = page.getByTestId("workbook-changes");
  // Sorted downwards, and both values beside a 2 were corrected: the two rows cannot be told apart.
  file.save([["WT", "KO"], [4, 8], [2, 6.5], [2, 7.5], [1, 5]]);
  await expect(notice).toContainText("Sorted by WT, descending");
  const take = notice.getByRole("button", { name: "Take over", exact: true });
  await expect(take).toBeDisabled();
  await notice.getByRole("combobox").click();
  if (shots) await page.screenshot({ path: `${shots}/question.png` });
  await page.getByRole("option", { name: "Row 4, KO: 7.5", exact: true }).click();
  await expect(take).toBeEnabled();
  if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/answered.png` }); }
  await take.click();
  await expect(notice).toHaveCount(0);
});

test("an empty table takes a chosen workbook at once, and nothing is offered in a browser", async ({ page, browser }) => {
  const file = await desktop(page, null);
  await unlock(page);
  await page.getByRole("button", { name: "Empty table", exact: true }).click();
  const research = page.getByTestId("research-workspace");
  if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/link-button.png` }); }
  await research.getByRole("button", { name: "Grouped", exact: true }).click();
  await research.getByRole("button", { name: "Link workbook", exact: true }).click();
  await expect(research.getByTestId("research-table-grid")).toContainText("6.2");
  await expect(research.getByTestId("linked-workbook")).toContainText("assay.xlsx · Data");
  await expect.poll(() => file.taken).toHaveLength(1);
  if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/linked-empty.png` }); }
  await research.getByRole("button", { name: "Options for assay.xlsx" }).click();
  await page.getByRole("menuitem", { name: "Unlink", exact: true }).click();
  await expect(research.getByTestId("linked-workbook")).not.toContainText("assay.xlsx");
  await expect(research.getByTestId("research-table-grid")).toContainText("6.2");

  const context = await browser.newContext();
  const plain = await context.newPage();
  await unlock(plain);
  await plain.getByRole("button", { name: "Empty table", exact: true }).click();
  await expect(plain.getByTestId("research-table-grid")).toBeVisible();
  await expect(plain.getByRole("button", { name: "Link workbook" })).toHaveCount(0);
  await context.close();
});

test("a long table is followed on the side of the files, with its roles and exclusions", async ({ page }) => {
  const rows: Rows = [["animal", "group", "value"], ["a1", "WT", 4.1], ["a2", "WT", 4.4], ["a3", "WT", 3.9], ["b1", "KO", 6.2], ["b2", "KO", 6.8], ["b3", "KO", 7.1]];
  const file = await desktop(page, null, rows);
  await unlock(page);
  await page.getByRole("button", { name: "Empty table", exact: true }).click();
  const research = page.getByTestId("research-workspace");
  await research.getByRole("button", { name: "Files", exact: true }).click();
  await research.getByRole("button", { name: "Link workbook", exact: true }).click();
  await expect(research.getByText(/assay\.xlsx \[Data\]\.tsv · 6 /)).toBeVisible();
  await expect.poll(() => file.taken).toHaveLength(1);
  const projectId = page.url().match(/workspace\/([^/?#]+)/)![1];
  const base = `/api/v1/projects/${projectId}/research`;
  // Its roles and an exclusion, as the screen would send them.
  const plan = { mapping: { sample: "animal", experimentalUnit: "animal", group: "group", value: "value" }, analysisUnit: "experimental_unit",
    workbook: { file: "assay.xlsx", sheet: "Data", headerRow: 1, sha256: file.sha() } };
  const text = rows.map((row) => row.join("\t")).join("\n");
  const applied = async (exclusions: object[], expectedRevision?: string) => {
    const staged = await page.request.post(base + "/preview", { multipart: { plan: JSON.stringify({ ...plan, exclusions }), ...(expectedRevision && { expectedRevision }),
      files: { name: "assay.xlsx [Data].tsv", mimeType: "text/tab-separated-values", buffer: Buffer.from(text) } } });
    expect(staged.ok(), await staged.text()).toBeTruthy();
    const answer = await page.request.post(base + "/apply", { data: { token: (await staged.json()).token, ...(expectedRevision && { expectedRevision }) } });
    expect(answer.ok(), await answer.text()).toBeTruthy();
    return answer.json();
  };
  const first = await applied([]);
  const spilled = first.data.observations.find((item: { value: number }) => item.value === 6.8);
  await applied([{ observationId: spilled.id, reason: "Spilled" }], first.revisionId);
  await page.goto(`/workspace/${projectId}`);
  await expect(research.getByTestId("linked-workbook")).toContainText("assay.xlsx · Data");
  // Sorted by the value, one cell corrected and one animal more: the animals say which row is which.
  file.save([["animal", "group", "value"], ["b3", "KO", 7.3], ["b2", "KO", 6.8], ["b1", "KO", 6.2], ["a2", "WT", 4.4], ["a1", "WT", 4.1], ["a3", "WT", 3.9], ["a4", "WT", 3.5]]);
  const notice = research.getByTestId("workbook-changes");
  for (const words of ["Sorted by value, descending", "1 cell changed", "7.1 → 7.3", "1 row added at the end", "1 exclusion stays with its value"]) await expect(notice).toContainText(words);
  if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/files-notice.png` }); }
  await notice.getByRole("button", { name: "Take over", exact: true }).click();
  const details = page.getByRole("dialog", { name: "Project details" });
  await expect(details).toBeVisible();
  if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/files-preview.png` }); }
  await details.getByRole("button", { name: "Apply preview and save revision", exact: true }).click();
  await expect(details).toBeHidden();
  const { data } = await (await page.request.get(base)).json();
  expect(data.plan.workbook.sha256).toBe(file.sha());
  expect(data.summary).toMatchObject({ observations: 7, excluded: 1 });
  expect(data.observations.find((item: { exclusionReason: string | null }) => item.exclusionReason).value).toBe(6.8);
});
