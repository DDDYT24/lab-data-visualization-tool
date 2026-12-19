/** What turns one table into another: the rows that differ, and the other fields that do. */
export type TablePatch = { length: number; rows: [index: number, row: string[]][]; fields: Record<string, unknown> };

const sameRow = (a: string[] | undefined, b: string[]) => a === b || (a?.length === b.length && b.every((cell, at) => cell === a[at]));

export function tablePatch<T extends { cells: string[][] }>(from: T, to: T): TablePatch | null {
  const rows = from.cells === to.cells ? []
    : to.cells.flatMap((row, index): TablePatch["rows"] => (sameRow(from.cells[index], row) ? [] : [[index, row]]));
  const names = new Set([...Object.keys(from), ...Object.keys(to)] as (keyof T)[]);
  names.delete("cells");
  const fields = Object.fromEntries([...names].filter((name) => from[name] !== to[name]).map((name) => [name, to[name]]));
  return rows.length || from.cells.length !== to.cells.length || Object.keys(fields).length
    ? { length: to.cells.length, rows, fields } : null;
}

/** Names the cells of a table in a few characters (cyrb53 and the length): a name is kept for every table previewed. */
export function tableDigest(text: string): string {
  let a = 0xdeadbeef, b = 0x41c6ce57;
  for (let at = 0; at < text.length; at += 1) {
    const code = text.charCodeAt(at);
    a = Math.imul(a ^ code, 2654435761);
    b = Math.imul(b ^ code, 1597334677);
  }
  a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
  b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
  return `${text.length}:${(b >>> 0).toString(16)}${(a >>> 0).toString(16).padStart(8, "0")}`;
}

export function patchTable<T extends { cells: string[][] }>(table: T, patch: TablePatch): T {
  const cells = table.cells.slice(0, patch.length);
  for (const [index, row] of patch.rows) cells[index] = row;
  return { ...table, ...patch.fields, cells };
}
