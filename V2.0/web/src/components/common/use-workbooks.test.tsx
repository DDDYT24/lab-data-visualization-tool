// @vitest-environment jsdom
import { act, useEffect } from "react";
import { NextIntlClientProvider } from "next-intl";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { researchApi } from "@/lib/api/research-api";
import messages from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { useWorkbooks } from "./use-workbooks";

let root: Root;
let asTables: ReturnType<typeof useWorkbooks>["asTables"];
let hook: ReturnType<typeof useWorkbooks>;
function Harness({ files = [] }: { files?: File[] }) {
  const workbooks = useWorkbooks("p");
  useEffect(() => { asTables = workbooks.asTables; hook = workbooks; });
  return <>{workbooks.picker}{workbooks.notices(files)}</>;
}
async function click(name: string) {
  const button = [...document.querySelectorAll<HTMLElement>('[role="dialog"] button, [role="dialog"] [role="button"]')].find((item) => item.textContent === name);
  await act(async () => button!.click());
}

beforeEach(async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  root = createRoot(document.body.appendChild(document.createElement("div")));
  await act(async () => root.render(<NextIntlClientProvider locale="en" messages={messages} timeZone="UTC"><Harness /></NextIntlClientProvider>));
});
afterEach(async () => {
  await act(async () => root.unmount());
  document.body.replaceChildren(); vi.unstubAllGlobals(); vi.restoreAllMocks();
});

const csv = new File(["x\n1\n"], "a.csv");
const book = new File(["zip"], "runs.xlsx");

it("reads the only sheet without asking and leaves other files alone", async () => {
  vi.spyOn(researchApi, "workbook").mockResolvedValue({ file: "runs.xlsx", sheets: ["Data"], sheet: "Data", text: "x\r\n1\r\n" });
  const tables = await asTables([csv, book]);
  expect(tables!.map((file) => file.name)).toEqual(["a.csv", "runs.xlsx [Data].tsv"]);
  expect(tables![0]).toBe(csv);
  expect(tables![1].size).toBe(6);
  expect(document.querySelector('[role="dialog"]')).toBeNull();
});

it("asks which of several sheets to read, and reads none when cancelled", async () => {
  const read = vi.spyOn(researchApi, "workbook").mockImplementation(async (_id, _file, sheet) => (
    { file: "runs.xlsx", sheets: ["One", "Two"], sheet: sheet ?? null, text: sheet ? "x\r\n" : "" }));
  let answer = asTables([book]);
  await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).not.toBeNull(), { timeout: 10_000 });
  await click("Two");
  expect((await answer)!.map((file) => file.name)).toEqual(["runs.xlsx [Two].tsv"]);
  expect(read).toHaveBeenLastCalledWith("p", book, "Two");
  answer = asTables([book]);
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
  await click("Cancel");
  expect(await answer).toBeNull();
});

const top = [{ row: 1, cells: ["Plate reader export"] }, { row: 4, cells: ["group", "value"] }, { row: 5, cells: ["WT", "1.5"] }];
const sheet = { file: "runs.xlsx", sheets: ["Data"], sheet: "Data", top };
const show = (files: File[], locale: "en" | "zh" = "en") => act(async () => root.render(
  <NextIntlClientProvider locale={locale} messages={locale === "zh" ? zh : messages} timeZone="UTC"><Harness files={files} /></NextIntlClientProvider>));
const options = () => [...document.querySelectorAll('[role="dialog"] [role="button"]')];

it("asks for the row of the column names and reads the sheet from there", async () => {
  const read = vi.spyOn(researchApi, "workbook").mockImplementation(async (_id, _file, _sheet, row) => (
    { ...sheet, headerRow: row ?? null, text: row ? "\r\n\r\n\r\ngroup\tvalue\r\n" : "" }));
  let answer = asTables([csv, book]);
  await vi.waitFor(() => expect(options()).toHaveLength(3), { timeout: 10_000 });
  expect(document.querySelector('[role="dialog"]')!.textContent).toContain("Which row holds the column names?runs.xlsx [Data]");
  expect(options()[1].getAttribute("aria-label")).toBe("Row 4: group, value");
  await act(async () => (options()[1] as HTMLElement).click());
  const tables = (await answer)!;
  expect(tables.map((file) => file.name)).toEqual(["a.csv", "runs.xlsx [Data].tsv"]);
  expect(tables[1].size).toBe(19);
  expect(read).toHaveBeenLastCalledWith("p", book, "Data", 4);

  // A title over a single column looks like names, so the row can be asked for again.
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });
  expect(hook.readFrom(tables)).toEqual([tables[1]]);
  read.mockClear();
  answer = hook.asTables(tables, true);
  await vi.waitFor(() => expect(options()).toHaveLength(3), { timeout: 10_000 });
  await act(async () => (options()[2] as HTMLElement).click());
  expect((await answer)![0]).toBe(csv);
  expect(read.mock.calls).toEqual([["p", book, "Data", 5]]);
  answer = hook.asTables(tables, true);
  await vi.waitFor(() => expect(options()).toHaveLength(3), { timeout: 10_000 });
  await click("Cancel");
  expect(await answer).toBeNull();
});

it("names merged cells and hidden rows of the files in use, in both languages", async () => {
  vi.spyOn(researchApi, "workbook").mockResolvedValue({ ...sheet, headerRow: 1, text: "x\r\n1\r\n",
    merged: { ranges: ["A2:A3", "A4:A5"], count: 9 }, hidden: { runs: [[2, 4], [7, 7]], count: 4, more: false } });
  const tables = (await asTables([book]))!;
  const said = () => document.querySelector('[data-testid="workbook-notices"]')?.textContent;
  await show([]);
  expect(said()).toBeUndefined();
  await show(tables);
  expect(said()).toBe("9 merged ranges in the table. Only the first cell of a range has the value, the others are empty: A2:A3, A4:A5, …"
    + "4 rows hidden in Excel are in the table: 2–4, 7");
  await show([csv, ...tables]);
  expect(said()).toContain("runs.xlsx [Data]: 9 merged ranges");
  await show(tables, "zh");
  expect(said()).toBe("表格中有 9 处合并单元格，每处只有第一个单元格有内容，其余为空：A2:A3, A4:A5, …表格包含 4 个在 Excel 中隐藏的行：2–4, 7");
});
