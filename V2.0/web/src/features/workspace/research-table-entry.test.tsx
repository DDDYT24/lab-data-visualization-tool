// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, expect, it } from "vitest";

import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { clipboardCells, pasteInto, ResearchTableEntry, tableHasValues, type TableDraft } from "./research-table-entry";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root | undefined;
let container: HTMLDivElement;
let value: TableDraft;

const draft = (cells: string[][], extra: Partial<TableDraft> = {}): TableDraft => ({
  tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
  batchLabel: "Pasted table", cells, ...extra,
});
const template = [["Group A", "Group B"], ...Array.from({ length: 5 }, () => ["", ""])];

async function render(next: TableDraft, locale: "en" | "zh" = "en") {
  value = next;
  if (!root) {
    container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  }
  await act(async () => root!.render(
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <ResearchTableEntry value={value} onChange={(changed) => { value = changed; }} />
    </NextIntlClientProvider>,
  ));
}
const button = (name: string) => Array.from(container.querySelectorAll("button")).find((item) => item.textContent === name)!;
const status = () => container.querySelector('[data-testid="research-table-status"]');

/** Paste on a cell of the grid, as the grid marks it: its row's `data-id`, its own `data-field`. */
async function paste(text: string, at?: { row: number; field: string }) {
  const grid = container.querySelector('[data-testid="research-table-grid"]')!;
  let target: Element = grid.querySelector('[role="grid"]')!;
  if (at) {
    const row = document.createElement("div"); row.setAttribute("data-id", String(at.row));
    const cell = document.createElement("div"); cell.setAttribute("data-field", at.field);
    row.append(cell); grid.append(row); target = cell;
  }
  const event = new Event("paste", { bubbles: true, cancelable: true }) as Event & { clipboardData: unknown };
  event.clipboardData = { getData: (kind: string) => kind === "text/plain" ? text : "" };
  await act(async () => { target.dispatchEvent(event); });
  return event;
}

afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  root = undefined; container?.remove();
});

it("reads a spreadsheet range from the clipboard, quoted cells included", () => {
  expect(clipboardCells("WT\tKO\r\n1\t\r\n")).toEqual([["WT", "KO"], ["1", ""]]);
  expect(clipboardCells('"a\tb"\t"two\nlines"\t"say ""hi"""\n3\t4\t5')).toEqual([["a\tb", "two\nlines", 'say "hi"'], ["3", "4", "5"]]);
  expect(clipboardCells("7")).toEqual([["7"]]);
  expect(pasteInto([["WT"], ["1"]], [["5"], ["6"]], 1, 1)).toEqual([["WT", ""], ["1", "5"], ["", "6"]]);
});

it("writes a paste from the focused cell, and a block can be undone", async () => {
  const before = [["WT", "KO"], ["1", ""], ["", ""]];
  await render(draft(before));
  const event = await paste("5\r\n6\r\n", { row: 1, field: "c1" });
  expect(event.defaultPrevented).toBe(true);
  expect(value.cells).toEqual([["WT", "KO"], ["1", "5"], ["", "6"]]);

  await render(value);
  expect(status()!.textContent).toContain("2 cells pasted");
  await act(async () => button("Undo").click());
  expect(value.cells).toBe(before);

  // One value goes into its cell like a typed one.
  await render(draft(before));
  await paste("7", { row: 2, field: "c0" });
  expect(value.cells).toEqual([["WT", "KO"], ["1", ""], ["7", ""]]);
  await render(value);
  expect(status()).toBeNull();

  // Text pasted into a cell being edited stays in that cell.
  const input = document.createElement("input");
  container.querySelector('[data-testid="research-table-grid"]')!.append(input);
  const inside = new Event("paste", { bubbles: true, cancelable: true }) as Event & { clipboardData: unknown };
  inside.clipboardData = { getData: () => "3" };
  await act(async () => { input.dispatchEvent(inside); });
  expect(inside.defaultPrevented).toBe(false);
  expect(value.cells).toEqual([["WT", "KO"], ["1", ""], ["7", ""]]);
});

it("replaces an untouched template with a paste, and clearing can be undone", async () => {
  await render(draft(template));
  await paste("Time\tWT\r\n0 h\t1\r\n");
  expect(value.cells).toEqual([["Time", "WT"], ["0 h", "1"]]);
  // Pasted on a placeholder cell below the header, the range is still the whole table.
  await render(draft(template));
  await paste("WT\tKO\r\n1\t2\r\n", { row: 2, field: "c1" });
  expect(value.cells).toEqual([["WT", "KO"], ["1", "2"]]);

  const typed = [["WT"], ["1"]];
  await render(draft(typed));
  await act(async () => button("Clear table").click());
  expect(value.cells).toEqual(template);
  await render(value);
  expect(status()!.textContent).toContain("Table cleared");
  await act(async () => button("Undo").click());
  expect(value.cells).toBe(typed);
});

it("lets an untouched grid follow the table type and keeps typed values", async () => {
  await render(draft([["Group A", "Group B"], ["", ""]]));
  await act(async () => button("XY").click());
  expect(value.tableType).toBe("xy");
  expect(value.cells[0]).toEqual(["X", "Group A", "Group B"]);

  await render(draft([["WT", "KO"], ["1", "2"]], { replicates: "repeated_units", tableType: "grouped" }));
  await act(async () => button("Column").click());
  expect(value.cells).toEqual([["WT", "KO"], ["1", "2"]]);
  // The rows of a column table are its units, so one unit across rows is not offered.
  expect(value.replicates).toBe("experimental_units");
});

it("adds rows and columns and names its details for screen readers in Chinese", async () => {
  await render(draft([["WT"], ["1"]]), "zh");
  await act(async () => button("添加列").click());
  expect(value.cells).toEqual([["WT", ""], ["1", ""]]);
  await act(async () => button("添加行").click());
  expect(value.cells).toHaveLength(3);
  const tips = Array.from(container.querySelectorAll("button[aria-label]")).map((item) => item.getAttribute("aria-label"));
  expect(tips).toEqual(expect.arrayContaining(["关于表格类型", "关于重复列"]));
  expect(container.textContent).toContain("分组表");
});

it("knows when a table holds values below its header", () => {
  expect(tableHasValues([["WT", "KO"], ["", " "]])).toBe(false);
  expect(tableHasValues([["WT", "KO"], ["", "2"]])).toBe(true);
});
