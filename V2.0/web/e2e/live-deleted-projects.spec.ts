import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "./fixtures";
import { unlock } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires the real local API and launcher bootstrap.");

for (const { locale, width } of [{ locale: "en", width: 1280 }, { locale: "zh", width: 390 }]) {
  const t = (en: string, zh: string) => locale === "zh" ? zh : en;
  test(`a project made and deleted today comes back (${locale})`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1280, height: 900 });
    await unlock(page);
    const title = `Today's assay ${locale} ${Date.now()}`;
    const table = { tableType: "column", cells: [["A", "B"], ["1", "4"], ["2", "5"]] };
    const { projectId } = await (await page.request.post("/api/v1/projects/table", { data: { title, table } })).json();
    await page.goto("/history");
    if (locale === "zh") {
      await page.getByRole("banner").getByText("English", { exact: true }).click();
      await page.getByRole("option", { name: "中文" }).click();
      await page.getByRole("button", { name: "切换到暗色主题", exact: true }).click();
    }
    await page.setViewportSize({ width, height: 900 });
    const actions = page.getByRole("button", { name: t(`Actions for ${title}`, `${title} 的操作`), exact: true });
    const bin = page.getByTestId("deleted-projects").getByRole("listitem").filter({ hasText: title });
    const erase = async () => {
      await actions.click();
      await page.getByRole("menuitem", { name: t("Delete project", "删除项目") }).click();
      const question = page.getByRole("dialog");
      await expect(question).toContainText(t("30 days", "30 天"));
      await question.getByRole("button", { name: t("Delete", "删除"), exact: true }).click();
      await expect(actions).toHaveCount(0);
    };
    await erase();
    await expect(bin).toContainText(t("30 days left", "还剩 30 天"));
    await testInfo.attach("deleted", { body: await page.screenshot({ path: testInfo.outputPath("deleted.png"), fullPage: true }), contentType: "image/png" });
    await page.getByRole("button", { name: t("Undo", "撤销"), exact: true }).click();
    await expect(actions).toBeVisible();
    await expect(bin).toHaveCount(0);

    await erase();
    await bin.getByRole("button", { name: t(`Restore ${title}`, `恢复 ${title}`) }).click();
    await expect(actions).toBeVisible();
    expect((await page.request.get(`/api/v1/projects/${projectId}/research`)).ok()).toBe(true);

    await erase();
    await bin.scrollIntoViewIfNeeded();
    expect((await new AxeBuilder({ page }).include('[data-testid="deleted-projects"]').analyze()).violations).toEqual([]);
    await bin.getByRole("button", { name: t(`Delete ${title} now`, `立即删除 ${title}`) }).click();
    const question = page.getByRole("dialog", { name: t("Delete this project for good?", "彻底删除这个项目？") });
    await question.getByRole("button", { name: t("Delete now", "立即删除"), exact: true }).click();
    await expect(question).toHaveCount(0);
    await expect(bin).toHaveCount(0);
    expect((await page.request.post(`/api/v1/projects/${projectId}/restore`)).status()).toBe(404);
  });
}
