import { geometryContract } from "@/domain/chart-render-contract";

import { parseLabel } from "./label-markup";

// The rule of `plan_names.py`, with the numbers of the shared contract: an export and a preview with
// the same room for a group write its name alike.
const { angles, latinEm, lineEm, maxLines, maxSlantedEm, scriptEm, share, smallest, wideEm } = geometryContract.layout.names;
const FIRST_WIDE = "\u2e80";
type Run = ReturnType<typeof parseLabel>[number];

const runsEm = (runs: Run[]) => runs.flatMap(({ style, value }) =>
  Array.from(value, (char) => char >= FIRST_WIDE ? wideEm : style === "sub" || style === "sup" ? scriptEm : latinEm),
).reduce((width, em) => width + em, 0);
/** How wide the longest line of a label is, in sizes of its text. */
export const labelEm = (label: string) => Math.max(...label.split("\n").map((line) => runsEm(parseLabel(line))));

/** The parts of a name a line can end after. */
function wordsOf(name: string): Run[][] {
  const runs = parseLabel(name);
  // Not markup as a whole; a part of it might read as some.
  if (runs.length === 1 && runs[0]!.style === "plain" && runs[0]!.value === name && /[*\\{]/.test(name)) return [runs];
  const words: Run[][] = [[]];
  for (const { style, value } of runs) value.split(" ").forEach((piece, index) => {
    if (index) words.push([]);
    if (piece) words.at(-1)!.push({ style, value: piece });
  });
  return words.filter((word) => word.length);
}

const markup = (runs: Run[]) => runs.map(({ style, value }) =>
  style === "plain" ? value : style === "italic" ? `*${value}*` : `${style === "sub" ? "_" : "^"}{${value}}`).join("");

/** The name on lines no wider than `room`, or null where a word would have to break. */
export function flatLines(name: string, room: number): string[] | null {
  const lines: Run[][] = [[]];
  for (const word of wordsOf(name)) {
    const last = lines.at(-1)!;
    const spaced: Run[] = last.length ? [...last, { style: "plain", value: " " }, ...word] : word;
    if (runsEm(spaced) <= room) { lines[lines.length - 1] = spaced; continue; }
    if (last.length) lines.push([]);
    if (runsEm(word) <= room) { lines[lines.length - 1] = word; continue; }
    for (const { style, value } of word) {
      if (Array.from(value).some((char) => char < FIRST_WIDE)) return null;
      for (const char of value) {
        if (lines.at(-1)!.length && runsEm([...lines.at(-1)!, { style, value: char }]) > room) lines.push([]);
        lines.at(-1)!.push({ style, value: char });
      }
    }
  }
  return lines.map(markup);
}

/** A label on one line; a very long name ends in the number of its group. */
function slanted(label: string, index: number) {
  let [name = "", ...counts] = label.split("\n");
  const runs = parseLabel(name);
  if (runsEm(runs) > maxSlantedEm) {
    let text = runs.map(({ value }) => value).join("");
    while (runsEm([{ style: "plain", value: text }]) > maxSlantedEm) text = text.slice(0, -1);
    name = `${text.trimEnd()}… ${index + 1}`;
  }
  counts = counts.length ? [counts.join(" ")] : [];
  return [name, ...counts].filter(Boolean).join(" · ");
}

/** The labels as they are written at `pitch` from tick to tick, both in the unit of `size`. */
export function categoryNames(labels: string[], pitch: number, size: number): { labels: string[]; angle: number; size: number } {
  for (const scale of [1, (1 + smallest) / 2, smallest]) {
    const room = share * pitch / (size * scale);
    const written = labels.map((label) => {
      const [name = "", ...counts] = label.split("\n");
      const lines = flatLines(name, room);
      return !lines || lines.length > maxLines || counts.some((count) => runsEm([{ style: "plain", value: count }]) > room)
        ? null : [...lines, ...counts].join("\n");
    });
    if (written.every((label) => label !== null)) return { labels: written, angle: 0, size: size * scale };
  }
  const [slant, upright] = angles as [number, number];
  const fits = pitch * Math.sin(slant * Math.PI / 180) >= lineEm * size;
  // Upright names closer than their lines are drawn smaller, so that none is left out.
  return { labels: labels.map(slanted), angle: fits ? slant : upright, size: fits ? size : Math.min(size, pitch / lineEm) };
}
