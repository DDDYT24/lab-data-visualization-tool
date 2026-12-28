import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";
import { fromMenu, unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");
test.use({ viewport: { width: 1440, height: 1000 } });

/** A project with one saved chart, as a person leaves it. */
async function project(page: Page, title: string, kind: string, shift: number) {
  const send = async (path: string, data: unknown) => {
    const reply = await page.request.post(`/api/v1/projects${path}`, { data });
    expect(reply.ok(), await reply.text()).toBe(true);
    return reply.json();
  };
  const cells = [["Control", "Drug"], ...[1, 2, 3, 4, 5, 6].map((value) => [String(value + shift), String(value * 1.4 + shift)])];
  const { projectId } = await send("/table", { title, table: { tableType: "column", cells } });
  const { revisionId } = await (await page.request.get(`/api/v1/projects/${projectId}/research`)).json();
  await send(`/${projectId}/research/charts`, { revisionId, spec: { kind, title: `${title}: result` } });
  return projectId as string;
}

for (const { locale, dark } of [{ locale: "en", dark: false }, { locale: "zh", dark: true }]) {
  const t = (en: string, zh: string) => locale === "zh" ? zh : en;
  test(`a figure takes charts of other projects and keeps them (${locale})`, async ({ page }, testInfo) => {
    test.setTimeout(180_000);
    await unlock(page);
    const liver = await project(page, "Liver", "violin", 2);
    const kidney = await project(page, "Kidney", "bar_points", 5);
    const own = await project(page, "Heart", "grouped_strip", 0);
    await page.goto(`/workspace/${own}?workspace=research&researchTask=figures`);
    if (locale === "zh") await fromMenu(page, "中文");
    if (dark) await fromMenu(page, t("Switch to dark theme", "切换到暗色主题"));
    const board = page.getByTestId("figure-workspace");
    await board.getByRole("combobox", { name: t("Panel count", "面板数量"), exact: true }).click();
    await page.getByRole("option", { name: "3", exact: true }).click();
    const choose = (label: string) => board.getByRole("combobox", { name: t(`Chart for panel ${label}`, `面板 ${label} 的图表`), exact: true });
    await choose("A").click();
    await page.getByRole("option", { name: /^Heart: result/ }).click();
    const dialog = page.getByRole("dialog", { name: t("Chart from another project", "使用其他项目的图"), exact: true });
    for (const [label, name] of [["B", "Liver"], ["C", "Kidney"]] as const) {
      await choose(label).click();
      if (label === "C") await page.screenshot({ path: testInfo.outputPath("menu.png") });
      await page.getByRole("option", { name: t("From another project…", "使用其他项目的图…"), exact: true }).click();
      await dialog.getByRole("button", { name, exact: true }).click();
      const chart = dialog.getByRole("button", { name: `${name}: result`, exact: true });
      await expect(chart.locator("img")).toHaveJSProperty("complete", true);
      await page.waitForTimeout(400);
      await page.screenshot({ path: testInfo.outputPath(`choose-${label}.png`) });
      if (label === "B") {
        const accessibility = await new AxeBuilder({ page }).include('[role="dialog"]').withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
        expect(accessibility.violations).toEqual([]);
      }
      await chart.click();
      await expect(dialog).toHaveCount(0);
      await expect(choose(label)).toContainText(`${name}: result · ${name} · `);
    }
    await expect(board.getByTestId("figure-older-data")).toHaveCount(0);
    await expect(board.getByTestId("figure-canvas").locator("img")).toBeVisible({ timeout: 60_000 });
    await page.screenshot({ path: testInfo.outputPath("draft.png"), fullPage: true });

    const committed = page.waitForResponse((reply) => reply.request().method() === "POST" && reply.url().endsWith("/research/figure-boards?deferArtifacts=true"));
    await page.getByRole("button", { name: t("Save new layout revision", "保存新的布局版本"), exact: true }).click();
    const response = await committed;
    const url = `${response.url().split("?")[0]}/${(await response.json()).id}`;
    await expect.poll(async () => (await (await page.request.get(url)).json()).artifactState, { timeout: 120_000 }).toBe("ready");
    const image = async () => (await page.request.get(`${url}/artifact/svg`)).text();
    const before = await image();
    for (const other of [liver, kidney]) {
      await page.request.delete(`/api/v1/projects/${other}`);
    }
    await page.reload();
    await expect(board.getByRole("img", { name: t("Saved composed figure", "已保存组合图"), exact: true })).toBeVisible({ timeout: 60_000 });
    await expect(choose("B")).toContainText("Liver: result · Liver · ");
    expect(await image()).toBe(before);
    await page.screenshot({ path: testInfo.outputPath("kept.png"), fullPage: true });
  });
}
