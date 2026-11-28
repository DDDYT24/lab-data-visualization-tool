// @vitest-environment jsdom
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, expect, it, vi } from "vitest";

import en from "@/messages/en.json";
import zh from "@/messages/zh.json";
import { ResearchTableEntry, tableHasValues, type TableDraft } from "./research-table-entry";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root | undefined;
let container: HTMLDivElement;
let value: TableDraft;
const onPaste = vi.fn();

const draft = (cells: string[][], extra: Partial<TableDraft> = {}): TableDraft => ({
  tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
  batchLabel: "Pasted table", cells, ...extra,
});

async function render(next: TableDraft, locale: "en" | "zh" = "en") {
  value = next;
  if (!root) {
    container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  }
  await act(async () => root!.render(
    <NextIntlClientProvider locale={locale} messages={locale === "en" ? en : zh} timeZone="UTC">
      <ResearchTableEntry value={value} onChange={(changed) => { value = changed; }} onPaste={onPaste} />
    </NextIntlClientProvider>,
  ));
}
const button = (name: string) => Array.from(container.querySelectorAll("button")).find((item) => item.textContent === name)!;

afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  root = undefined; container?.remove(); onPaste.mockReset();
});

it("hands a paste outside a cell editor to the API reader as text", async () => {
  await render(draft([["Group A", "Group B"], ["", ""]]));
  const grid = container.querySelector('[data-testid="research-table-grid"]')!;
  const paste = new Event("paste", { bubbles: true, cancelable: true }) as Event & { clipboardData: unknown };
  paste.clipboardData = { getData: (kind: string) => kind === "text/plain" ? "WT\tKO\r\n1\t2\r\n" : "" };
  await act(async () => { grid.querySelector('[role="grid"]')!.dispatchEvent(paste); });
  expect(onPaste).toHaveBeenCalledWith("WT\tKO\r\n1\t2\r\n");
  expect(paste.defaultPrevented).toBe(true);

  // Text pasted into a cell being edited stays in that cell.
  const input = document.createElement("input"); grid.append(input);
  const inside = new Event("paste", { bubbles: true, cancelable: true }) as Event & { clipboardData: unknown };
  inside.clipboardData = { getData: () => "3" };
  await act(async () => { input.dispatchEvent(inside); });
  expect(onPaste).toHaveBeenCalledTimes(1);
  expect(inside.defaultPrevented).toBe(false);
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
