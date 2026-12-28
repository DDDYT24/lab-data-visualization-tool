import { describe, expect, it } from "vitest";

import cases from "../../../contracts/fixtures/table-reading-cases.json";
import { emptyAmong, clipboardCells, clipboardText, groupColumns, numericFirstRow, renamedGroup, withHeldNumbers, type TableDraft } from "./table-draft";

const table = (header: string[], rows = [["1", "2", "3", "4"]], tableType: TableDraft["tableType"] = "column") => (
  { tableType, cells: [header, ...rows] } as TableDraft);
const renamed = (before: string[], after: string[], type?: TableDraft["tableType"]) => {
  const found = renamedGroup(table(before, undefined, type), table(after, undefined, type));
  return found && [found.from, found.to, found.table.cells[0]];
};

// The same cases as api/tests/test_table_rules.py.
it("reads a table as the API does", () => {
  for (const { text, cells } of cases.cells) expect(clipboardCells(text)).toEqual(cells);
  for (const { row, numeric } of cases.numericFirstRow) expect(numericFirstRow([row]), row.join()).toBe(numeric);
  for (const { tableType, header, groups } of cases.headers) {
    expect(groupColumns({ tableType: tableType as TableDraft["tableType"], cells: [header] })?.map(({ name, columns }) => [name, columns]) ?? null, header.join()).toEqual(groups);
  }
});

it("copies cells as a spreadsheet does, and reads them back", () => {
  const cells = [["Dose", "1.50"], ["", 'a "b"'], ["two\nlines", "a\tb"]];
  expect(clipboardText(cells)).toBe('Dose\t1.50\n\t"a ""b"""\n"two\nlines"\t"a\tb"');
  expect(clipboardCells(clipboardText(cells))).toEqual(cells);
});

// What Excel 16 shows in a cell and what it holds, both as it puts them on the clipboard.
it.each([
  ["4.1", "4.123456", "4.123456"],
  ["7.0", "6.987654", "6.987654"],
  ["0.333333333", "0.33333333333333331", "0.333333333333333"],
  ["1.23457E-05", "1.23456789E-5", "0.0000123456789"],
  ["1.3E+01", "12.5", "12.5"],
  ["1.23457E+13", "12345678901234", "12345678901234"],
  // The button for thousands: spaces around the number, and a dash for zero.
  [" 1,234,567.89 ", "1234567.8910000001", "1234567.891"],
  [" -1,234.57 ", "-1234.567", "-1234.567"],
  [" -   ", "0", "0"],
  ["(1,234.57)", "-1234.567", "-1234.567"],
  ["-$1,234.57", "-1234.567", "-1234.567"],
  // A format that shows no sign.
  ["4.2", "-4.16", "-4.16"],
  // A comma for the decimal sign.
  ["4,1", "4.123456", "4.123456"],
  ["1\u202f234,50 €", "1234.5", "1234.5"],
  ["1.234,5", "1234.5", "1234.5"],
  ["1.234", "1234.4", "1234.4"],
  ["12,34,567", "1234567.2", "1234567.2"],
])("takes from a cell that shows %j and holds %s the number %s", (shown, held, taken) => {
  expect(withHeldNumbers([[shown]], [[0, 0, held]], false)).toEqual([[taken]]);
});

it.each([
  ["the digits it shows already", "7.0", "7"],
  ["a sum in its binary form", "0.3", "0.30000000000000004"],
  ["leading zeros", "007", "7"],
  ["a percentage", "12%", "0.12345"],
  ["a unit", "10 uM", "10"],
  ["millions", "1.2", "1234567"],
  ["thousands", "0.950", "950.4"],
  ["thousands of one digit", "1.2", "12.3"],
  ["millions with six places", "1.234567", "1234567"],
  ["a fraction", "1 1/2", "1.5"],
  ["a hidden zero", "", "0"],
  ["a dash", "-", "0.4"],
  ["another number", "4.1", "4.16"],
  ["no number", "4.1", "x"],
])("leaves a cell with %s as it is shown", (_, shown, held) => {
  expect(withHeldNumbers([[shown]], [[0, 0, held]], false)).toEqual([[shown]]);
});

it("leaves names as they are shown, and asks nothing of cells that are not there", () => {
  const cells = [["0.1", "1,000"], ["4.1", ""]];
  expect(withHeldNumbers(cells, [[0, 0, "0.123"], [0, 1, "1000"], [1, 0, "4.123"], [1, 5, "9"], [7, 0, "9"]], true)).toEqual([["0.1", "1,000"], ["4.123", ""]]);
  expect(withHeldNumbers(cells, [[0, 0, "0.123"], [0, 1, "1000"]], false)).toEqual([["0.123", "1000"], ["4.1", ""]]);
  expect(cells[1]).toEqual(["4.1", ""]);
  // Numbers alone may be data, for which the names are still to come.
  expect(withHeldNumbers([["4.1", "5.2"], ["4.2", "5.3"]], [[0, 0, "4.123"], [0, 1, "5.234"], [1, 0, "4.234"]], true)).toEqual([["4.123", "5.234"], ["4.234", "5.3"]]);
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

describe("empty cells among the values", () => {
  it.each([
    // Groups of different size have no gap at their end.
    ["column", [["A", "B"], ["1", "2"], ["3", ""], ["4", ""]], 0],
    ["column", [["A", "B"], ["1", ""], ["", "2"], ["4", " "]], 2],
    ["grouped", [["", "A", "B"], ["x", "1", ""], ["y", "3", "4"], ["", "", ""]], 1],
    // A column that holds nothing at all is no measurement that went missing.
    ["xy", [["X", "A", "B"], ["1", "2", ""], ["2", "", ""]], 1],
    ["xy", [["X", "A"], ["1", "2"], ["2", ""], ["", ""], ["3", "4"]], 1],
    ["column", [], 0],
  ] as const)("%s %#", (type, cells, count) => {
    expect(emptyAmong(cells.map((row) => [...row]), type)).toBe(count);
  });
});
