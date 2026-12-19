import { Fragment } from "react";

type Style = "plain" | "italic" | "sub" | "sup";
type Run = { style: Style; value: string };
const names = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split(" ");
const greek = new Map<string, string>();
Array.from("αβγδεζηθικλμνξοπρστυφχψω").forEach((char, i) => {
  const name = names[i]!;
  greek.set(name, char);
  greek.set(name[0]!.toUpperCase() + name.slice(1), char.toUpperCase());
});

/** One label line, using the grammar in docs/label-markup.md. */
export function parseLabel(line: string): Run[] {
  const token = /(?<![A-Za-z0-9.:/\\])\\([A-Za-z]+)(?![A-Za-z0-9/\\])|\*([^*$^_\\{}<>\r\n]+)\*|([_^])\{([^*$^_\\{}<>\r\n]+)\}|([^\\*$^_{}<>\r\n]+)|([_^](?!\{))/gy;
  const runs: Run[] = [];
  while (token.lastIndex < line.length) {
    const m = token.exec(line);
    if (!m || (m[1] && !greek.has(m[1]))) return [{ style: "plain", value: line }];
    if (m[1]) runs.push({ style: "plain", value: greek.get(m[1])! });
    else if (m[2]) runs.push({ style: "italic", value: m[2] });
    else if (m[3]) runs.push({ style: m[3] === "_" ? "sub" : "sup", value: m[4]! });
    else runs.push({ style: "plain", value: (m[5] ?? m[6])! });
  }
  return runs;
}

// The canvas does not pass a custom text's font on to its styled runs.
const richStyles = (size: number, fontFamily?: string) => ({
  italic: { fontFamily, fontStyle: "italic" as const },
  sub: { fontFamily, fontSize: size * 0.72, verticalAlign: "bottom" as const },
  sup: { fontFamily, fontSize: size * 0.72, verticalAlign: "top" as const },
});

function canvasLabel(label: string, rich: boolean) {
  // A neutral literal token quotes opening braces for the canvas rich-text grammar.
  return label.split("\n").map(line => parseLabel(line).map(({ style, value }) =>
    style === "plain" ? (rich ? value.replaceAll("{", "{plain|{}") : value) : "{" + style + "|" + value + "}"
  ).join("")).join("\n");
}

export function canvasLabels(labels: string[], size: number, fontFamily?: string) {
  const styled = labels.some(label => label.split("\n").some(line => parseLabel(line).some(run => run.style !== "plain")));
  return { format: (s: string) => canvasLabel(s, styled), style: styled ? { rich: richStyles(size, fontFamily) } : {} };
}

export function labelText(label: string) {
  return label.split("\n").map(line => parseLabel(line).map(run => run.value).join("")).join("\n");
}

export function LabelMarkup({ label }: { label: string }) {
  return label.split("\n").map((line, i) => <Fragment key={i}>{i > 0 && "\n"}{parseLabel(line).map(({ style, value }, j) => {
    const Tag = style === "italic" ? "i" : style === "plain" ? Fragment : style;
    return <Tag key={j}>{value}</Tag>;
  })}</Fragment>);
}
