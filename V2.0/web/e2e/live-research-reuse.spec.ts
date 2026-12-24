import { readFileSync } from "node:fs";
import path from "node:path";

import { expect, test } from "./fixtures";

test.skip(!process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY, "Requires isolated local API.");

test("template replacement and frozen research output survive reopen", async ({ page }, testInfo) => {
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  const source = "s,repeat,v,unit\na,1,1,mV\na,2,3,mV\nb,1,5,mV\nb,2,7,mV\n";
  const upload = await page.request.post("/api/v1/projects", { multipart: { file: { name: "original.csv", mimeType: "text/csv", buffer: Buffer.from(source) } } });
  expect(upload.ok()).toBeTruthy();
  const uploaded = await upload.json();
  const id = uploaded.projectId;
  await expect.poll(async () => (await (await page.request.get(`/api/v1/jobs/${uploaded.job.id}`)).json()).stage).toBe("ready");
  const base = `/api/v1/projects/${id}/research`;
  const prepared = await page.request.post(base + "/preview", { multipart: {
    plan: JSON.stringify({ mapping: { value: "v", sample: "s", experimentalUnit: "s", technicalRepeat: "repeat", unit: "unit" }, analysisUnit: "experimental_unit" }),
    files: { name: "original.csv", mimeType: "text/csv", buffer: Buffer.from(source) },
  } });
  expect(prepared.ok(), await prepared.text()).toBeTruthy();
  const applied = await page.request.post(base + "/apply", { data: { token: (await prepared.json()).token } });
  expect(applied.ok()).toBeTruthy();
  const chart = await page.request.post(base + "/charts", { data: { revisionId: (await applied.json()).revisionId, spec: { title: "Reusable points" } } });
  expect(chart.ok()).toBeTruthy();
  const figure = await page.request.post(base + "/figure-boards", { data: { title: "Original figure", panelChartIds: [(await chart.json()).id] } });
  expect(figure.ok()).toBeTruthy();
  await page.goto(`/workspace/${id}`);
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  await page.getByRole("tab", { name: "Outputs", exact: true }).click();
  const reuse = page.getByTestId("reuse-workspace");
  const select = async (label: string, option: string | RegExp) => {
    await reuse.getByRole("combobox", { name: label, exact: true }).click();
    await page.getByRole("option", { name: option, exact: typeof option === "string" }).click();
  };
  await select("Saved figure for template / output", /Original figure/);
  const templates = reuse.getByTestId("template-workspace");
  await templates.getByRole("textbox", { name: "Template name", exact: true }).fill("Repeat experiment");
  await templates.getByRole("button", { name: "Save figure as template", exact: true }).click();
  await expect(templates.getByRole("status")).toHaveText("Template saved.");
  const compare = templates.getByRole("button", { name: "Compare with new data", exact: true });
  await expect(compare).toBeDisabled();
  await templates.getByTestId("replacement-file").setInputFiles({ name: "next-batch.csv", mimeType: "text/csv", buffer: Buffer.from(source.replace(",v,", ",voltage,").replace(",7,", ",17,")) });
  await select("Column for v", "voltage");
  await compare.click();
  const preview = templates.getByTestId("replacement-preview");
  await expect(preview.getByRole("img", { name: "Before", exact: true })).toBeVisible();
  await expect(preview.getByRole("img", { name: "New data", exact: true })).toBeVisible();
  const changes = preview.getByRole("region", { name: "Changes: Panel A", exact: true });
  await expect(changes.getByRole("row").filter({ has: page.getByRole("rowheader", { name: /^n/ }) })).toContainText("n440");
  await templates.getByRole("button", { name: "Create figure from new data", exact: true }).click();
  await expect(templates.getByRole("status")).toHaveText("New figure saved. The old one is unchanged.");
  const boards = (await (await page.request.get(base + "/figure-boards")).json()).boards;
  await select("Saved figure for template / output", new RegExp(boards[0].id.slice(0, 8)));
  await reuse.getByRole("button", { name: "Preview included output files", exact: true }).click();
  await expect(reuse.getByTestId("output-preview")).toContainText("panels/A-source.csv");
  await reuse.getByRole("textbox", { name: "Figure legend (Chinese)", exact: true }).fill("已核对的新批次图注");
  await expect(reuse.getByRole("button", { name: "Save frozen output", exact: true })).toBeDisabled();
  await reuse.getByRole("checkbox", { name: "I reviewed the included data, identifiers and notes" }).check();
  await reuse.getByRole("button", { name: "Save frozen output", exact: true }).click();
  const link = reuse.getByRole("link", { name: /Download research ZIP/ });
  await expect(link).toBeVisible();
  const href = await link.getAttribute("href");
  const original = await (await page.request.get(href!)).body();
  expect(original.subarray(0, 2).toString()).toBe("PK");
  await reuse.getByRole("button", { name: "Save reproduction bundle", exact: true }).click();
  const notice = page.getByRole("dialog");
  await expect(notice).toContainText("every row and column");
  await page.screenshot({ path: testInfo.outputPath("reproduction-notice.png") });
  await notice.getByRole("button", { name: "Save with data", exact: true }).click();
  const bundle = reuse.getByRole("link", { name: /Download reproduction bundle/ });
  await expect(bundle).toBeVisible();
  const held = await page.request.get((await bundle.getAttribute("href"))!);
  expect(held.headers()["content-disposition"]).toContain("reproduction-");
  await reuse.screenshot({ path: testInfo.outputPath("reuse-desktop.png") });
  await page.reload();
  await expect(page.getByRole("button", { name: "Back to quick plot", exact: true })).toBeVisible();
  await expect(page.getByRole("tab", { name: "Outputs", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(page.locator(".MuiDataGrid-root")).toHaveCount(0);
  await expect(link).toBeVisible();
  expect(await (await page.request.get(href!)).body()).toEqual(original);
  await page.setViewportSize({ width: 390, height: 844 });
  await reuse.scrollIntoViewIfNeeded();
  await reuse.screenshot({ path: testInfo.outputPath("reuse-mobile.png") });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
});

test("a figure of two tables says what each new file changed", async ({ page, expectConsoleError }, testInfo) => {
  const fixture = (name: string) => readFileSync(path.resolve(process.cwd(), "../contracts/fixtures/v25", name), "utf8");
  const groups = fixture("R01_two_groups_unpaired.csv");
  const course = fixture("R12_time_course.csv");
  const unlocked = page.waitForResponse((r) => r.url().endsWith("/api/v1/local/session"));
  await page.goto(`/#labviz-access=${process.env.LABVIZ_E2E_LOCAL_ACCESS_KEY}`);
  expect((await unlocked).ok()).toBeTruthy();
  const upload = await (await page.request.post("/api/v1/projects", { multipart: { file: { name: "first.csv", mimeType: "text/csv", buffer: Buffer.from(groups) } } })).json();
  await expect.poll(async () => (await (await page.request.get(`/api/v1/jobs/${upload.job.id}`)).json()).stage).toBe("ready");
  const base = `/api/v1/projects/${upload.projectId}/research`;
  let revision: string | undefined;
  const chart = async (data: string, mapping: Record<string, string>, spec: Record<string, unknown>) => {
    const prepared = await page.request.post(base + "/preview", { multipart: { plan: JSON.stringify({ mapping }),
      ...(revision ? { expectedRevision: revision } : {}), files: { name: "old.csv", mimeType: "text/csv", buffer: Buffer.from(data) } } });
    expect(prepared.ok(), await prepared.text()).toBeTruthy();
    const applied = await page.request.post(base + "/apply", { data: { token: (await prepared.json()).token, ...(revision ? { expectedRevision: revision } : {}) } });
    expect(applied.ok(), await applied.text()).toBeTruthy();
    revision = (await applied.json()).revisionId;
    const made = await page.request.post(base + "/charts", { data: { revisionId: revision, spec } });
    expect(made.ok(), await made.text()).toBeTruthy();
    return (await made.json()).id as string;
  };
  const first = await chart(groups, { sample: "animal", experimentalUnit: "animal", group: "group", value: "value" },
    { title: "Groups", summary: "mean_sd", test: { method: "welch_t" } });
  const second = await chart(course, { sample: "animal", experimentalUnit: "animal", group: "group", x: "time_min", value: "glucose" },
    { title: "Course", kind: "xy", summary: "mean_sem", showPoints: false, test: { method: "repeated_anova" } });
  const board = await page.request.post(base + "/figure-boards", { data: { title: "Two tables", panelChartIds: [first, second] } });
  expect(board.ok(), await board.text()).toBeTruthy();
  const saved = await page.request.post(base + "/templates", { data: { boardId: (await board.json()).id, name: "Two tables" } });
  expect(saved.ok(), await saved.text()).toBeTruthy();

  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(`/workspace/${upload.projectId}`);
  await page.getByRole("button", { name: "Research workspace", exact: true }).click();
  await page.getByRole("tab", { name: "Outputs", exact: true }).click();
  const templates = page.getByTestId("template-workspace");
  await templates.getByRole("combobox", { name: "Template", exact: true }).click();
  await page.getByRole("option", { name: /Two tables/ }).click();
  const compare = templates.getByRole("button", { name: "Compare with new data", exact: true });
  const file = (panel: string, name: string, data: string) => templates.getByRole("group", { name: `Data for ${panel}`, exact: true })
    .getByTestId("replacement-file").setInputFiles({ name, mimeType: "text/csv", buffer: Buffer.from(data) });
  await file("A", "groups-2.csv", groups.replace("animal,group,value", "mouse,group,value"));
  await templates.getByRole("combobox", { name: "Column for animal", exact: true }).click();
  await page.getByRole("option", { name: "mouse", exact: true }).click();
  await expect(compare).toBeDisabled();
  // One reading is missing, so the repeated-measures ANOVA becomes the mixed model.
  await file("B", "course-2.csv", course.split(/\r?\n/).filter((_, line) => line !== 5).join("\n"));
  await compare.click();
  const panels = templates.getByTestId("template-panel");
  await expect(panels).toHaveCount(2);
  await expect(panels.nth(0).getByRole("alert")).toHaveCount(0);
  await expect(panels.nth(1).getByRole("alert")).toContainText("The test changed from");
  await templates.screenshot({ path: testInfo.outputPath("compare-desktop.png") });
  await templates.getByRole("button", { name: "Create figure from new data", exact: true }).click();
  await expect(templates.getByRole("status")).toHaveText("New figure saved. The old one is unchanged.");
  expect((await (await page.request.get(base + "/figure-boards")).json()).boards).toHaveLength(2);

  await page.evaluate(() => window.scrollTo(0, 0));
  await page.getByLabel("Language", { exact: true }).click();
  await page.getByRole("option", { name: "中文", exact: true }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  await templates.getByRole("combobox", { name: "模板", exact: true }).click();
  await page.getByRole("option", { name: /Two tables/ }).click();
  for (const [panel, data] of [["A", groups], ["B", course]] as const) {
    await templates.getByRole("group", { name: `${panel} 的数据`, exact: true }).getByTestId("replacement-file")
      .setInputFiles({ name: `${panel}.csv`, mimeType: "text/csv", buffer: Buffer.from(data) });
  }
  await templates.getByRole("button", { name: "与新数据比较", exact: true }).click();
  await expect(panels).toHaveCount(2);
  await expect(panels.getByRole("alert")).toHaveCount(0);
  await templates.screenshot({ path: testInfo.outputPath("compare-narrow.png") });

  // A template file of version 2.5 is filled from one file, and other files are refused in words.
  const recipe = (name: string, data: string) => templates.getByTestId("template-import").setInputFiles({ name, mimeType: "application/json", buffer: Buffer.from(data) });
  expectConsoleError(/422/);
  await recipe("other.json", "{}");
  await expect(templates.getByRole("alert")).toHaveText("此文件不是本版本能读取的模板。");
  await recipe("v25.json", readFileSync(path.resolve(process.cwd(), "../api/tests/fixtures/template_v25.json"), "utf8"));
  await expect(templates.getByTestId("replacement-file")).toHaveCount(1);
  await templates.getByRole("group", { name: "A, B 的数据", exact: true }).getByTestId("replacement-file")
    .setInputFiles({ name: "new.csv", mimeType: "text/csv", buffer: Buffer.from(groups) });
  await templates.getByRole("button", { name: "与新数据比较", exact: true }).click();
  await expect(panels).toHaveCount(2);
  await expect(templates.getByRole("button", { name: "用新数据生成组合图", exact: true })).toBeEnabled();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
});
