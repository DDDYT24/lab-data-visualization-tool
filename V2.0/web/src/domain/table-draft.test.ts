import { expect, it } from "vitest";

import { clipboardCells, clipboardText, renamedGroup, type TableDraft } from "./table-draft";

const table = (header: string[], rows = [["1", "2", "3", "4"]], tableType: TableDraft["tableType"] = "column") => (
  { tableType, cells: [header, ...rows] } as TableDraft);
const renamed = (before: string[], after: string[], type?: TableDraft["tableType"]) => {
  const found = renamedGroup(table(before, undefined, type), table(after, undefined, type));
  return found && [found.from, found.to, found.table.cells[0]];
};

it("copies cells as a spreadsheet does, and reads them back", () => {
  const cells = [["Dose", "1.50"], ["", 'a "b"'], ["two\nlines", "a\tb"]];
  expect(clipboardText(cells)).toBe('Dose\t1.50\n\t"a ""b"""\n"two\nlines"\t"a\tb"');
  expect(clipboardCells(clipboardText(cells))).toEqual(cells);
});

it("finds the group whose header was given another name", () => {
  expect(renamed(["A", "B", "C", "D"], ["A", " KO ", "C", "D"])).toEqual(["B", "KO", ["A", " KO ", "C", "D"]]);
  // The columns without a name of their own are the group's too.
  expect(renamed(["A", "", "", "B"], ["KO", "", "", "B"])).toEqual(["A", "KO", ["KO", "", "", "B"]]);
  // A saved table names them after the group.
  expect(renamed(["A", "A (2)", "A (3)", "B"], ["KO", "A (2)", "A (3)", "B"])).toEqual(["A", "KO", ["KO", "KO (2)", "KO (3)", "B"]]);
  expect(renamed(["Day", "A", "B", "C"], ["Day", "KO", "B", "C"], "grouped")).toEqual(["A", "KO", ["Day", "KO", "B", "C"]]);
  // Its columns, each with its name, can be named in one paste.
  expect(renamed(["A", "A", "B", "C"], ["KO", "KO", "B", "C"])).toEqual(["A", "KO", ["KO", "KO", "B", "C"]]);
  // A line break pasted into a header is a space to the API.
  expect(renamed(["A", "B", "C", "D"], ["KO\nmouse", "B", "C", "D"])).toEqual(["A", "KO mouse", ["KO\nmouse", "B", "C", "D"]]);
  expect(renamed(["KO\r\nmouse", "B", "C", "D"], ["WT", "B", "C", "D"])).toEqual(["KO mouse", "WT", ["WT", "B", "C", "D"]]);
});

it.each<[string, string[], string[], TableDraft["tableType"]?]>([
  ["the name of another group", ["A", "B", "C", "D"], ["B", "B", "C", "D"]],
  ["the name of a group further on", ["A", "B", "C", "D"], ["C", "B", "C", "D"]],
  ["one of two columns with the same name", ["A", "A", "B", "C"], ["KO", "A", "B", "C"]],
  ["a header of a table that has a name twice", ["A", "B", "A", "C"], ["KO", "B", "A", "C"]],
  ["a header that is emptied", ["A", "B", "C", "D"], ["A", "", "C", "D"]],
  ["a header that was empty", ["A", "", "C", "D"], ["A", "B", "C", "D"]],
  ["two headers at once", ["A", "B", "C", "D"], ["X", "Y", "C", "D"]],
  ["the name of the rows", ["Day", "A", "B", "C"], ["Week", "A", "B", "C"], "grouped"],
  ["the columns of two groups", ["A", "A", "B", "C"], ["A", "KO", "KO", "C"]],
  ["a line break in the place of a space", ["KO mouse", "B", "C", "D"], ["KO\nmouse", "B", "C", "D"]],
  ["the same name in other spaces", ["A", "B", "C", "D"], ["A ", "B", "C", "D"]],
])("sees no rename in %s", (_, before, after, type) => { expect(renamed(before, after, type)).toBeNull(); });

it("sees no rename where the values or the shape changed with the header", () => {
  const before = table(["A", "B"], [["1", "2"]]);
  expect(renamedGroup(before, table(["KO", "B"], [["1", "3"]]))).toBeNull();
  expect(renamedGroup(before, table(["KO", "B"], [["1", "2"], ["3", "4"]]))).toBeNull();
  expect(renamedGroup(before, table(["A", "B", "C"], [["1", "2", ""]]))).toBeNull();
  expect(renamedGroup(before, { ...table(["KO", "B"], [["1", "2"]]), tableType: "xy" })).toBeNull();
});
