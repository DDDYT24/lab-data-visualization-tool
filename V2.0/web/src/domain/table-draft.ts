import type { ExcludedCell, PrismOrigin, TableOptions, TableType, WorkbookOrigin } from "./research-preparation";

/** A table as it is typed, before the server has read it. */
export type TableDraft = Omit<TableOptions, "replicates"> & {
  cells: string[][]; batchLabel: string;
  /** Empty for a table opened from Prism, which does not say, until the user chooses. */
  replicates: TableOptions["replicates"] | "";
  /** Cells struck out in Prism, with the text they hold now. A draft of 2.6 kept the text of the file: an edited one was no longer struck out. */
  struck?: { row: number; column: number; text: string }[];
  struckReason?: string;
  /** Values left out by hand; they stay with their cell, whatever it holds. */
  excluded?: ExcludedCell[];
  origin?: PrismOrigin;
  /** The version of the linked workbook its cells were read from. */
  workbook?: WorkbookOrigin;
  /** Rows that look like units or comments, and that the user has said are data. */
  dataRows?: string[][];
};
/** The words of a new table, in the language of the screen. */
type Words = (key: "templateFactorB" | "templateX" | "templateOutcome" | "templateGroupA" | "templateGroupB" | "defaultBatch") => string;

/** Rows the API reads below the header (its `LIMITS["aggregateRows"]`). */
export const MAX_ROWS = 100_000;
export const letter = (index: number): string =>
  (index >= 26 ? letter(Math.floor(index / 26) - 1) : "") + String.fromCharCode(65 + (index % 26));

/** "B4", as a spreadsheet names a cell; row 0 is the header. */
export const cellName = (row: number, column: number) => `${letter(column)}${row + 1}`;

/** A header row naming the parts of the type, and empty rows to type into. */
export function templateTable(tableType: TableType, t: Words): string[][] {
  const rowColumn = { column: [], grouped: [t("templateFactorB")], xy: [t("templateX")], contingency: [t("templateOutcome")], survival: [] }[tableType];
  const header = tableType === "survival" ? ["time", "event", "group"] : [...rowColumn, t("templateGroupA"), t("templateGroupB")];
  return [header, ...Array.from({ length: 5 }, () => header.map(() => ""))];
}

export function newTableDraft(t: Words): TableDraft & TableOptions {
  return {
    tableType: "column", replicates: "experimental_units", unit: "unspecified", xUnit: "unspecified",
    batchLabel: t("defaultBatch"), cells: templateTable("column", t),
  };
}

/** True when the table holds a value below its header row. */
export const tableHasValues = (cells: string[][]) => cells.slice(1).some((row) => row.some((cell) => cell.trim()));

/**
 * The cells of a range copied from a spreadsheet: tab-separated rows, a cell quoted when it
 * holds a tab, a line break or a quote (Excel, LibreOffice and Google Sheets copy it so).
 */
export function clipboardCells(text: string): string[][] {
  const rows: string[][] = [[]];
  let cell = "";
  let quoted = false;
  for (let at = 0; at < text.length; at += 1) {
    const char = text[at];
    if (quoted) {
      if (char === '"' && text[at + 1] === '"') { cell += '"'; at += 1; }
      else if (char === '"') quoted = false;
      else cell += char;
    } else if (char === '"' && cell === "") quoted = true;
    else if (char === "\t") { rows.at(-1)!.push(cell); cell = ""; }
    else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[at + 1] === "\n") at += 1;
      rows.at(-1)!.push(cell); cell = ""; rows.push([]);
    } else cell += char;
  }
  rows.at(-1)!.push(cell);
  // A copied range ends with a line break.
  if (rows.length > 1 && rows.at(-1)!.join("") === "") rows.pop();
  return rows;
}

/** A range as a spreadsheet copies it, which `clipboardCells` reads back. */
export const clipboardText = (cells: string[][]) =>
  cells.map((row) => row.map((cell) => (/[\t\r\n"]/.test(cell) ? `"${cell.replaceAll('"', '""')}"` : cell)).join("\t")).join("\n");

/** A number of a copied range, by its place in it, with every digit the spreadsheet holds. */
export type HeldNumber = [row: number, column: number, held: string];

/** Digits with their separators, a power of ten, and around them signs, brackets and a currency. */
const SHOWN_NUMBER = /^[\s+\-−(\p{Sc}]*([.,]?\d(?:[.,'’\s]?\d)*[.,]?)(?:E([+-]\d+))?[\s)\-\p{Sc}]*$/iu;
/** A whole number in groups of thousands, or as India writes it: 1,234,567 and 12,34,567. */
const GROUPED = /^[1-9]\d{0,2}(?:\D\d{2,3})*\D\d{3}$/;

/**
 * What a cell holds, where that rounds to the number it shows: 4.123456 for "4.1", 1234.5 for
 * "1,234.5" or "1 234,5". Anything else stays as it is shown, so a paste never says something
 * other than the sheet: a unit, a percentage, thousands shown as "1.2".
 */
function heldCell(shown: string, held: string): string {
  // A spreadsheet counts with 15 digits; those after them only come from the binary form of 0.1.
  const number = Number(Number(held).toPrecision(15));
  if (shown.trim() && Number(shown) === number) return shown;
  const [, digits, power] = SHOWN_NUMBER.exec(shown) ?? [];
  // Accounting formats show zero as a dash.
  if (!digits) return number === 0 && shown.trim() === "-" ? "0" : shown;
  const whole = Number(digits.replace(/\D/g, ""));
  const size = Math.abs(number) / 10 ** Number(power ?? 0);
  // The last separator is a decimal sign, or one of thousands.
  const decimals = /[.,]([^.,]*)$/.exec(digits)?.[1]!.replace(/\D/g, "").length ?? 0;
  return (GROUPED.test(digits) ? [decimals, 0] : [decimals]).some((places) => Math.abs(size * 10 ** places - whole) <= 0.5000001) ? String(number) : shown;
}

/**
 * The cells of a copied range with the numbers its spreadsheet holds. `named`: the first row names
 * the columns and stays as it is shown, unless it is all numbers, which may be data.
 */
export function withHeldNumbers(cells: string[][], numbers: HeldNumber[], named: boolean): string[][] {
  const full = cells.map((row) => [...row]);
  const names = named && !numericFirstRow(cells);
  for (const [row, column, held] of numbers) {
    const shown = full[row]?.[column];
    if (shown !== undefined && (row > 0 || !names)) full[row]![column] = heldCell(shown, held);
  }
  return full;
}

/** The cells with `block` written from (row, column), the grid grown to hold it. */
export function pasteInto(cells: string[][], block: string[][], row: number, column: number): string[][] {
  const width = Math.max(0, ...cells.map((line) => line.length), ...block.map((line) => column + line.length));
  return Array.from({ length: Math.max(cells.length, row + block.length) }, (_, at) =>
    Array.from({ length: width }, (_, field) => block[at - row]?.[field - column] ?? cells[at]?.[field] ?? ""));
}

type Cell = { row: number; column: number };
/** A table without marks has no list, so one whose last mark is gone is as it was before the first. */
export const orNone = <T,>(marks: T[] | undefined) => (marks?.length ? marks : undefined);

/** The marks after a row or column is put in at `at` (`by` 1) or the one there is taken out (`by` -1), with its marks. */
export const moveMarks = <T extends Cell>(marks: T[] | undefined, line: "row" | "column", at: number, by: 1 | -1): T[] | undefined =>
  orNone(marks?.filter((mark) => by === 1 || mark[line] !== at).map((mark) => (mark[line] >= at ? { ...mark, [line]: mark[line] + by } : mark)));

/** What a column is called: a header left blank, or that repeats the one to its left, continues that one, as the API names it. */
function heading([header]: string[][], column: number): string {
  let first = column;
  while (first > 0 && (!header[first]?.trim() || header[first].trim() === header[first - 1]?.trim())) first -= 1;
  const name = header[first]?.trim() ?? "";
  return first === column ? name : `${name} (${column - first + 1})`;
}

/** A header as the API reads it: a line break pasted into a cell is a space. */
const label = (header: string) => header.replace(/\r\n|\r|\n/g, " ").trim();

/** The groups of a header row and their columns, read as the API does (`canonical` in table_rules.py); null where it refuses them. */
export function groupColumns({ tableType, cells: [header] }: Pick<TableDraft, "tableType" | "cells">) {
  const groups: { name: string; columns: number[] }[] = [];
  for (let column = tableType === "column" ? 0 : 1; column < header.length; column += 1) {
    const name = label(header[column]), last = groups.at(-1);
    if (last && ["", last.name, `${last.name} (${last.columns.length + 1})`].includes(name)) last.columns.push(column);
    else if (!name || groups.some((group) => group.name === name)) return null;
    else groups.push({ name, columns: [column] });
  }
  return groups;
}

/** Whether two tables are the same but for their headers. */
export const sameBody = (before: TableDraft, after: TableDraft) => before.tableType === after.tableType && before.cells.length === after.cells.length
  && before.cells.every((row, at) => !at || row === after.cells[at] || row.join("\t") === after.cells[at].join("\t"));

/**
 * The group that an edit gave another name, and the table with it: a saved table names the further
 * columns of a group after it ("WT (2)"), and those go along. Null where anything else changed too,
 * or where it is not certain that the groups are the same as before.
 */
export function renamedGroup(before: TableDraft, after: TableDraft): { from: string; to: string; table: TableDraft } | null {
  if (before.tableType === "contingency" || before.tableType === "survival" || !sameBody(before, after)) return null;
  const [old] = before.cells, [header, ...rest] = after.cells;
  const changed = header.flatMap((text, column) => (text === (old[column] ?? "") ? [] : [column]));
  const groups = groupColumns(before), group = groups?.find(({ columns }) => columns[0] === changed[0]);
  // Several columns are one group's when each of them had its name.
  if (!group || !changed.every((column) => group.columns.includes(column))) return null;
  const to = label(header[changed[0]]);
  if (!to || to === group.name) return null;
  const from = group.name;
  const named = header.map((text, column) => {
    const at = group.columns.indexOf(column);
    return at > 0 && label(text) === `${from} (${at + 1})` ? `${to} (${at + 1})` : text;
  });
  const table = { ...after, cells: [named, ...rest] };
  const same = JSON.stringify(groupColumns(table)) === JSON.stringify(groups!.map((item) => (item === group ? { ...item, name: to } : item)));
  return same ? { from, to, table } : null;
}

/**
 * Whether a cell is certainly the same one after a range was pasted at (row, column). A range
 * copied from a spreadsheet can have rows or columns the table had not, and does not say so:
 * where it covers the cell, only a row and a heading that read as before are the same.
 */
export function sameAfterPaste(before: string[][], after: string[][], block: string[][], row: number, column: number) {
  return (cell: Cell) => block[cell.row - row]?.[cell.column - column] === undefined
    || (heading(before, cell.column) === heading(after, cell.column)
      && after[cell.row].every((text, at) => text === (before[cell.row]?.[at] ?? "")));
}

export const strikes = (cells: string[][], struck: number[][]) =>
  struck.map(([row, column]) => ({ row, column, text: cells[row][column] }));

/** The cells that are struck out: those with the text of their mark. */
export const struckCells = ({ cells, struck }: TableDraft) =>
  // A desktop checkpoint gives back null for a field left out.
  (struck ?? []).filter(({ row, column, text }) => cells[row]?.[column] === text);

/**
 * The cells without the groups and outcomes that have no count left once the struck ones are
 * gone, which the API leaves out as well.
 */
export function countsLeft(cells: string[][], struck: number[][] | undefined): string[][] {
  if (!struck) return cells;
  const out = new Set(struck.map(([row, column]) => `${row}:${column}`));
  const holds = (row: number, column: number) => Boolean(row && column && cells[row][column]?.trim() && !out.has(`${row}:${column}`));
  const columns = cells[0].map((_, column) => column).filter((column) => !column || cells.some((_, row) => holds(row, column)));
  return cells.filter((line, row) => !row || line.some((_, column) => holds(row, column))).map((line) => columns.map((column) => line[column]));
}

/** Whether the counts left make a 2 × 2 table, the only one Fisher's exact test is offered for. */
export function twoByTwo(cells: string[][], struck: number[][] | undefined): boolean {
  const left = countsLeft(cells, struck);
  return left.findLastIndex((row) => row.some((cell) => cell.trim())) === 2
    && left.some((row) => row[2]?.trim())
    && !left.some((row) => row.slice(3).some((cell) => cell.trim()));
}

/** Whether a pasted table seems to have no row of names. */
export const numericFirstRow = (cells: string[][]) => cells[0].every(
  (cell) => /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(cell.trim()));

/**
 * How many cells for values stand empty among filled ones, and are left out of the chart. A column of
 * a column table ends where its group does; in the other tables a row holds one level, so every
 * empty cell of a row in use counts.
 */
export function emptyAmong(cells: string[][], tableType: TableType): number {
  const [header = [], ...rows] = cells;
  const filled = (row: string[], at: number) => Boolean(row[at]?.trim());
  const used = header.map((_, at) => at).slice(tableType === "column" ? 0 : 1).filter((at) => rows.some((row) => filled(row, at)));
  return used.flatMap((at) => {
    const last = rows.findLastIndex((row) => filled(row, at));
    return rows.filter((row, line) => !filled(row, at) && (tableType === "column" ? line < last : row.some((cell) => cell.trim())));
  }).length;
}
