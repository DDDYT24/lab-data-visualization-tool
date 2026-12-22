import { expect, type Locator, type Page } from "@playwright/test";

type Chosen = Parameters<Locator["setInputFiles"]>[0];

/** Opens a page of a real local server with the launcher's key. */
export async function unlock(page: Page, path = "/") {
  const unlocked = page.waitForResponse((response) =>
    response.url().endsWith("/api/v1/local/session") && response.request().method() === "POST");
  await page.goto(`${path}#labviz-access=${encodeURIComponent(process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY!)}`);
  expect((await unlocked).ok()).toBeTruthy();
}

/** The older single-chart flow, which still needs a file. */
export const QUICK_PLOT = "/?workspace=quick";

/** Gives the home screen data files; the research workspace opens with them. */
export async function openFiles(page: Page, files: Chosen) {
  await page.getByTestId("home-dropzone").locator('input[type="file"]').setInputFiles(files);
  const research = page.getByTestId("research-workspace");
  await expect(research).toBeVisible();
  return research;
}

/** Starts an empty table on the home screen; the research workspace opens on it. */
export async function openEmptyTable(page: Page) {
  await page.getByRole("button", { name: /^(Empty table|空白表格)$/ }).click();
  const research = page.getByTestId("research-workspace");
  await expect(research.getByTestId("research-table-grid")).toBeVisible();
  await expect(research.getByText(/^(Saved state|已保存状态)$/)).toBeVisible();
  return research;
}
