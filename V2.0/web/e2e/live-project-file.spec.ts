import AxeBuilder from "@axe-core/playwright";
import { readFile } from "node:fs/promises";

import { expect, test } from "./fixtures";
import { unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

for (const locale of ["en", "zh"]) {
  const t = (en: string, zh: string) => locale === "zh" ? zh : en;
  test(`a project is saved as a file and opened again (${locale})`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1280, height: 900 });
    await unlock(page);
    const title = `Assay / file ${locale} ${Date.now()}`;
    const table = { tableType: "column", cells: [["A", "B"], ["1", "4"], ["2", "5"], ["4", "7"]] };
    const { projectId } = await (await page.request.post("/api/v1/projects/table", { data: { title, table } })).json();
    const research = `/api/v1/projects/${projectId}/research`;
    const { revisionId } = await (await page.request.get(research)).json();
    const chart = await (await page.request.post(`${research}/charts`, { data: { revisionId, spec: { kind: "grouped_strip", title: "Kept" } } })).json();
    const board = await page.request.post(`${research}/figure-boards`, { data: { title: "Figure 1", panelChartIds: [chart.id] } });
    expect(board.ok(), await board.text()).toBe(true);

    await page.goto("/history");
    if (locale === "zh") {
      await page.getByRole("banner").getByText("English", { exact: true }).click();
      await page.getByRole("option", { name: "中文" }).click();
      await page.getByRole("button", { name: "切换到暗色主题", exact: true }).click();
    }
    const saving = page.waitForEvent("download");
    await page.getByRole("button", { name: t(`Actions for ${title}`, `${title} 的操作`), exact: true }).click();
    await page.getByRole("menuitem", { name: t("Save as file", "存成文件") }).click();
    const download = await saving;
    expect(download.suggestedFilename()).toMatch(/^Assay . file .*\.labviz$/);
    const buffer = await readFile(await download.path());

    // With an output package, which is not in the file, the person is asked first.
    const { boards } = await (await page.request.get(`${research}/figure-boards`)).json();
    await expect.poll(async () => (await (await page.request.get(`${research}/figure-boards/${boards[0].id}`)).json()).artifactState, { timeout: 60_000 }).toBe("ready");
    const bundle = await page.request.post(`${research}/outputs/bundle`, { data: { boardId: boards[0].id, reviewedIncludedData: true } });
    expect(bundle.ok(), await bundle.text()).toBe(true);
    await page.goto(`/workspace/${projectId}?workspace=research&researchTask=data`);
    await page.getByRole("banner").getByRole("button", { name: t("Open navigation and account menu", "打开导航和账户菜单") }).click();
    await page.getByRole("menuitem", { name: t("Save as file", "存成文件") }).click();
    const question = page.getByRole("dialog", { name: t("These stay out of the file", "以下内容不在文件里") });
    await expect(question).toContainText(t("1 output package", "1 个输出包"));
    expect((await new AxeBuilder({ page }).include('[role="dialog"]').analyze()).violations).toEqual([]);
    await testInfo.attach("question", { body: await page.screenshot({ path: testInfo.outputPath("question.png") }), contentType: "image/png" });
    await question.getByRole("button", { name: t("Cancel", "取消") }).click();
    await expect(question).toHaveCount(0);

    await page.goto("/");
    await page.getByLabel(t("Data file", "数据文件")).setInputFiles({ name: "mine.labviz", mimeType: "application/octet-stream", buffer });
    await page.waitForURL(/\/workspace\/.*researchTask=figures/, { timeout: 60_000 });
    expect(page.url()).not.toContain(projectId);
    await expect(page.getByLabel(t("Project name", "项目名称"))).toHaveValue(title);
    await expect(page.getByTestId("figure-workspace").getByRole("img").first()).toBeVisible();
    await testInfo.attach("opened", { body: await page.screenshot({ path: testInfo.outputPath("opened.png") }), contentType: "image/png" });
    const opened = page.url().match(/workspace\/([0-9a-f]+)/)![1];
    await page.goto("/about");
    for (const id of [projectId, opened]) await page.request.delete(`/api/v1/projects/${id}`);
  });
}
