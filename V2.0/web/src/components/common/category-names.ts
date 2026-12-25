import { geometryContract } from "@/domain/chart-render-contract";

import { parseLabel } from "./label-markup";

// The rule of `plan_names.py`, with the numbers of the shared contract: an export and a preview with
// the same room for a group write its name alike.
const { angles, beside, latinEm, lineEm, maxLines, maxSlantedEm, scriptEm, share, smallest, wideEm } = geometryContract.layout.names;
const FIRST_WIDE = "\u2e80";
/** What no line begins with. */
const CLOSING = "，。、；：）》」』】％";
type Run = ReturnType<typeof parseLabel>[number];

const runsEm = (runs: Run[]) => runs.flatMap(({ style, value }) =>
  Array.from(value, (char) => char >= FIRST_WIDE ? wideEm : style === "sub" || style === "sup" ? scriptEm : latinEm),
).reduce((width, em) => width + em, 0);
const plainEm = (value: string) => runsEm([{ style: "plain", value }]);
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

/** The parts of a word a line may end after where it has to: beside every Chinese character. */
function piecesOf(word: Run[]): Run[][] {
  const pieces: Run[][] = [];
  let latin = false;
  for (const { style, value } of word) for (const [part] of value.matchAll(/[\u2e80-\u{10ffff}]|[^\u2e80-\u{10ffff}]+/gu)) {
    const wide = part >= FIRST_WIDE;
    if (pieces.length && (style === "sub" || style === "sup" || CLOSING.includes(part) || (latin && !wide))) pieces.at(-1)!.push({ style, value: part });
    else pieces.push([{ style, value: part }]);
    latin = !wide;
  }
  return pieces;
}

/** The name of the values below a lying plot, on lines no wider than `room`; a longer word has a line of its own. */
export function titleLines(title: string, room: number): string[] {
  return title.split("\n").flatMap((line) => {
    if (runsEm(parseLabel(line)) <= room) return [line];
    const lines: Run[][] = [[]];
    for (const word of wordsOf(line)) piecesOf(word).forEach((piece, index) => {
      const last = lines.at(-1)!, longer: Run[] = [...last, ...(last.length && !index ? [{ style: "plain" as const, value: " " }] : []), ...piece];
      if (last.length && runsEm(longer) > room) lines.push(piece);
      else lines[lines.length - 1] = longer;
    });
    return lines.map(markup);
  });
}

/** A label on one line; a very long name ends in the number of its group. */
function slanted(label: string, index: number, longest = maxSlantedEm) {
  let [name = "", ...counts] = label.split("\n");
  const runs = parseLabel(name);
  if (runsEm(runs) > longest) {
    let text = runs.map(({ value }) => value).join("");
    while (text && plainEm(text) > longest) text = text.slice(0, -1);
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
      return !lines || lines.length > maxLines || counts.some((count) => plainEm(count) > room)
        ? null : [...lines, ...counts].join("\n");
    });
    if (written.every((label) => label !== null)) return { labels: written, angle: 0, size: size * scale };
  }
  const [slant, upright] = angles as [number, number];
  const fits = pitch * Math.sin(slant * Math.PI / 180) >= lineEm * size;
  // Upright names closer than their lines are drawn smaller, so that none is left out.
  return { labels: labels.map((label, index) => slanted(label, index)), angle: fits ? slant : upright, size: fits ? size : Math.min(size, pitch / lineEm) };
}

/** What the names left of a lying plot may take of a drawing this wide. */
export const besideRoom = (width: number) => beside * width;

/** The labels as they are written left of a lying plot, on lines of at most `room`; `pitch` is from group to group. */
export function besideNames(labels: string[], room: number, pitch: number, size: number): { labels: string[]; size: number } {
  for (const scale of [1, (1 + smallest) / 2, smallest]) {
    const wide = room / (size * scale), most = Math.floor(share * pitch / (lineEm * size * scale));
    // The counts stand under the names where every label has the height for it, else behind them.
    for (const behind of [false, true]) {
      const written = labels.map((label) => {
        const [name = "", ...below] = label.split("\n");
        const lines = flatLines(name, wide);
        if (!lines || below.some((count) => plainEm(count) > wide)) return null;
        const counts = behind ? [] : below;
        if (behind && below.length) {
          const last = `${lines.at(-1)} · ${below.join(" ")}`;
          if (labelEm(last) > wide) return null;
          lines[lines.length - 1] = last;
        }
        return lines.length + counts.length > Math.min(most, maxLines + counts.length) ? null : [...lines, ...counts].join("\n");
      });
      if (written.every((label) => label !== null)) return { labels: written, size: size * scale };
    }
  }
  const small = Math.min(smallest * size, pitch / lineEm);
  return { size: small, labels: labels.map((label, index) => {
    const [name = "", ...below] = label.split("\n");
    // The counts and what ends a shortened name, "… 12", take room too.
    const left = room / small - (below.length ? plainEm(` · ${below.join(" ")}`) : 0);
    return slanted(label, index, labelEm(name) > left ? left - plainEm(`… ${index + 1}`) : left);
  }) };
}

/** Which labels of a value axis along the bottom are written: every one, every second, … A letter's width stays between two. */
export function apart(labels: string[], places: number[], size: number): number[] {
  const widths = labels.map((label) => labelEm(label) * size);
  for (let step = 1; step < labels.length; step += 1) {
    const shown = labels.map((_, index) => index).filter((index) => index % step === 0);
    if (shown.slice(1).every((b, index) => {
      const a = shown[index]!;
      return Math.abs(places[b]! - places[a]!) >= (widths[a]! + widths[b]!) / 2 + latinEm * size;
    })) return shown;
  }
  return [0];
}
