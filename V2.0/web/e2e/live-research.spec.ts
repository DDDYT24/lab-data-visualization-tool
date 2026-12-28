import { expect, test } from "./fixtures";
import { changeRevision, openFiles, unlock, status, openDetails, previewPreparation, applyPreparation, fromMenu, details, closeDetails } from "./support/live";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires an isolated local API.");
test("research preview, sample counts, exclusions and revision history survive reopening", async ({ page }, testInfo) => {
  await unlock(page);
  const rows = ["sample,unitId,repeat,value,unit"];
  for (let sample = 1; sample <= 6; sample += 1) {
    for (let repeat = 1; repeat <= 3; repeat += 1) {
      rows.push(`s${sample},u${sample},${repeat},${sample + repeat - 2},mV`);
    }
  }
  const source = { name: "research-repeat.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n") + "\n") };
  const research = await openFiles(page, source);
  await expect(research.getByText(/18 source rows/)).toBeVisible();
  await research.getByRole("button", { name: "Sample, unit, X and other columns" }).click();
  for (const [label, field] of [
    ["Measurement value", "value"], ["Sample ID", "sample"],
    ["Independent experimental unit", "unitId"], ["Technical repeat", "repeat"], ["Unit column", "unit"],
  ]) {
    await research.getByRole("combobox", { name: label, exact: true }).fill(field);
    await research.getByRole("combobox", { name: label, exact: true }).press("Tab");
  }
  // The details open and close from the keyboard, and what was typed stays.
  const opener = page.getByRole("button", { name: "Project details", exact: true });
  await opener.focus();
  await page.keyboard.press("Enter");
  await expect(details(page)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(details(page)).toBeHidden();
  await expect(opener).toBeFocused();
  await expect(research.getByRole("combobox", { name: "Measurement value", exact: true })).toHaveValue("value");
  await research.getByRole("combobox", { name: "Analysis unit", exact: true }).click();
  await page.getByRole("option", { name: "Independent experimental unit", exact: true }).click();
  await previewPreparation(page);
  await expect(page.getByTestId("research-counts")).toContainText("Independent units: 6");
  await expect(page.getByTestId("research-counts")).toContainText("Observations: 18");
  await expect(page.getByTestId("research-mean")).toContainText("3.5");
  await applyPreparation(page);
  await expect(status(page)).toHaveText("Saved state");
  await openDetails(page);
  await details(page).getByRole("button", { name: "Select", exact: true }).first().click();
  await expect(page.getByTestId("research-counts")).toContainText("Excluded: 0");
  await details(page).getByRole("textbox", { name: "Exclusion reason", exact: true }).fill("Instrument log identifies this reading as invalid.");
  await details(page).getByRole("button", { name: "Exclude selected observation", exact: true }).click();
  await previewPreparation(page);
  await expect(page.getByTestId("research-counts")).toContainText("Excluded: 1");
  await expect(page.getByTestId("research-counts")).toContainText("Independent units: 6");
  await applyPreparation(page);
  await expect(status(page)).toHaveText("Saved state");
  await changeRevision(page, "Undo research change");
  await openDetails(page);
  await expect(page.getByTestId("research-counts")).toContainText("Excluded: 0");
  await changeRevision(page, "Redo");
  await openDetails(page);
  await expect(page.getByTestId("research-counts")).toContainText("Excluded: 1");
  // A mapping change is a research revision too, so the same history undoes and redoes it.
  await closeDetails(page);
  const repeat = research.getByRole("combobox", { name: "Technical repeat", exact: true });
  await repeat.fill("");
  await repeat.press("Tab");
  await previewPreparation(page);
  await applyPreparation(page);
  await expect(status(page)).toHaveText("Saved state");
  await page.getByRole("tab", { name: "Data and chart", exact: true }).click();
  await expect(repeat).toHaveValue("");
  await changeRevision(page, "Undo research change");
  await expect(repeat).toHaveValue("repeat");
  await changeRevision(page, "Redo");
  await expect(repeat).toHaveValue("");
  await changeRevision(page, "Undo research change");
  await expect(repeat).toHaveValue("repeat");
  await page.reload();
  await expect(page.getByTestId("research-workspace")).toBeVisible();
  await openDetails(page);
  await expect(page.getByTestId("research-counts")).toContainText("Excluded: 1");
  await page.screenshot({ path: testInfo.outputPath("research-desktop.png"), fullPage: true });
  await closeDetails(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(research.getByRole("button", { name: "Preview preparation" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1)).toBe(true);
  await page.screenshot({ path: testInfo.outputPath("research-mobile.png"), fullPage: true });
  await fromMenu(page, "中文");
  await expect(page.getByRole("tab", { name: "数据与图", exact: true })).toBeVisible();
  await openDetails(page);
  await expect(page.getByTestId("research-counts")).toContainText("独立实验单位: 6");
  await page.screenshot({ path: testInfo.outputPath("research-mobile-zh.png"), fullPage: true });
});


test("two-file stacking exposes observations beyond the sampled first page", async ({ page }) => {
  page.setDefaultTimeout(10_000);
  await unlock(page);
  const research = await openFiles(page, [
    { name: "part-1.csv", mimeType: "text/csv", buffer: Buffer.from("v\n" + Array.from({ length: 100 }, (_, index) => index).join("\n") + "\n") },
    { name: "part-2.csv", mimeType: "text/csv", buffer: Buffer.from("v\n" + Array.from({ length: 105 }, (_, index) => index + 100).join("\n") + "\n") },
  ]);
  await expect(research.getByText(/205 source rows/)).toBeVisible();
  await research.getByRole("combobox", { name: "Measurement value", exact: true }).fill("v");
  await research.getByRole("combobox", { name: "Measurement value", exact: true }).press("Tab");
  await previewPreparation(page);
  await expect(page.getByTestId("research-counts")).toContainText("Observations: 205");
  await expect(page.getByTestId("research-mean")).toContainText("102");
  await expect(details(page).getByRole("button", { name: "Next page", exact: true })).toBeEnabled();
  await details(page).getByRole("button", { name: "Next page", exact: true }).focus();
  await details(page).getByRole("button", { name: "Next page", exact: true }).press("Enter");
  await expect(details(page).getByText("101–200 / 205", { exact: true })).toBeVisible();
  await expect(details(page).getByRole("button", { name: "Next page", exact: true })).toBeEnabled();
  await details(page).getByRole("button", { name: "Next page", exact: true }).focus();
  await details(page).getByRole("button", { name: "Next page", exact: true }).press("Enter");
  await expect(details(page).getByText("201–205 / 205", { exact: true })).toBeVisible();
  const table = page.getByRole("table", { name: "Research observations" });
  await expect(table.getByRole("row")).toHaveCount(6);
  await expect(table).toContainText("204");
});
