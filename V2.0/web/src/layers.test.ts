import { readdirSync, readFileSync } from "node:fs";
import { posix } from "node:path";
import { fileURLToPath } from "node:url";

import ts from "typescript";
import { describe, expect, it } from "vitest";

// The layers of the web client: a file imports its own layer or a lower one, one feature does not
// import another, and nothing imports itself through others. An import of a type counts like any
// other, and so do those of tests. `V2.0/api/tests/test_layers.py` holds the same for the API.

// Lowest layer first, each with its folders. A new folder fails here until it stands in the list.
const LAYERS: Record<string, string[]> = {
  // Texts in both languages, and types of packages that bring none.
  messages: ["messages", "types"],
  // What projects, tables, charts and figures are; the shapes the API answers with.
  domain: ["domain"],
  // Calls to the API, the state of the open project, and tools without a look of their own.
  lib: ["lib", "lib/api"],
  theme: ["theme"],
  // What more than one feature shows.
  components: ["components/common", "components/layout"],
  features: [
    "features/about",
    "features/help",
    "features/history",
    "features/home",
    "features/settings",
    "features/share",
    // The screen of a project, which holds the subjects below together.
    "features/workspace",
    "features/workspace/table",
    "features/workspace/chart",
    "features/workspace/figure-board",
    "features/workspace/reuse",
    // The older flow of four steps, from a file to an export.
    "features/workspace/classic",
    // What several of these subjects use, and nobody else.
    "features/workspace/shared",
  ],
  // Routes; the addresses below it are folders too and need no line of their own.
  app: ["app"],
};

// Which folders of features may import another one.
const WORKSPACE = "features/workspace";
const SHARED = `${WORKSPACE}/shared`;
const MAY_IMPORT: Record<string, string[]> = {
  [WORKSPACE]: LAYERS.features!.filter((folder) => folder.startsWith(`${WORKSPACE}/`)),
  [`${WORKSPACE}/table`]: [SHARED],
  [`${WORKSPACE}/chart`]: [SHARED],
  [`${WORKSPACE}/figure-board`]: [SHARED],
  [`${WORKSPACE}/reuse`]: [SHARED],
  [`${WORKSPACE}/classic`]: [SHARED],
};

// Imports that still break the rule, each with its reason. Remove a line with its import; add none.
const REMAINING: Record<string, string> = {
  "features/about/version-line.test.tsx -> features/settings/settings-screen.tsx":
    "one test follows a newer version from the setting to the line that tells of it",
};

type Sources = Record<string, string>;
type Graph = Record<string, string[]>;

const layers = Object.keys(LAYERS);
const layerOf = (folder: string) => layers.findIndex((layer) => LAYERS[layer]!.includes(folder));

/** The listed folder a file stands in, or undefined. */
function folderOf(file: string) {
  return file.startsWith("app/") ? "app" : layerOf(posix.dirname(file)) < 0 ? undefined : posix.dirname(file);
}

/** What a file imports, as it is written there: statically, when it is needed, as a type or in a mock. */
function importsOf(name: string, code: string) {
  const file = ts.createSourceFile(name, code, ts.ScriptTarget.Latest, true);
  const found: string[] = [];
  const visit = (node: ts.Node) => {
    const named = ts.isImportDeclaration(node) || ts.isExportDeclaration(node) ? node.moduleSpecifier
      : ts.isImportTypeNode(node) && ts.isLiteralTypeNode(node.argument) ? node.argument.literal
      : ts.isCallExpression(node) && (node.expression.kind === ts.SyntaxKind.ImportKeyword || /^vi\.\w+$/.test(node.expression.getText(file))) ? node.arguments[0]
      : undefined;
    if (named && ts.isStringLiteralLike(named)) found.push(named.text);
    ts.forEachChild(node, visit);
  };
  visit(file);
  return found;
}

/** The files of `sources` that each of them imports. One that is not found throws: the rule would not see it. */
function importGraph(sources: Sources): Graph {
  return Object.fromEntries(Object.entries(sources).map(([file, code]) => {
    const targets = new Set<string>();
    for (const written of file.endsWith(".json") ? [] : importsOf(file, code)) {
      const path = written.startsWith("@/") ? written.slice(2) : written.startsWith(".") ? posix.join(posix.dirname(file), written) : null;
      // A package, the contracts beside this client, or a style sheet.
      if (path === null || path.startsWith("../") || path.endsWith(".css")) continue;
      const target = [path, `${path}.ts`, `${path}.tsx`].find((name) => name in sources);
      if (!target) throw new Error(`${file} imports ${written}, which is no file of src`);
      targets.add(target);
    }
    return [file, [...targets]];
  }));
}

/** Imports of a higher layer, or of a feature's folder that this one may not use. */
function wrongImports(graph: Graph) {
  return Object.entries(graph).flatMap(([file, targets]) => targets.filter((target) => {
    const from = folderOf(file)!, to = folderOf(target)!;
    const both = [from, to].every((folder) => folder.startsWith("features/"));
    return layerOf(from) < layerOf(to) || (both && from !== to && !MAY_IMPORT[from]?.includes(to));
  }).map((target) => `${file} -> ${target}`));
}

/** The first way found that leads from a file back to itself. */
function circleIn(graph: Graph): string[] {
  const done = new Set<string>();
  const way: string[] = [];
  const follow = (file: string): string[] => {
    if (way.includes(file)) return [...way.slice(way.indexOf(file)), file];
    if (done.has(file)) return [];
    way.push(file);
    for (const target of graph[file]!) {
      const circle = follow(target);
      if (circle.length) return circle;
    }
    way.pop();
    done.add(file);
    return [];
  };
  for (const file of Object.keys(graph)) {
    const circle = follow(file);
    if (circle.length) return circle;
  }
  return [];
}

const root = fileURLToPath(new URL("./", import.meta.url));
const sources: Sources = Object.fromEntries(readdirSync(root, { recursive: true, encoding: "utf8" })
  .map((name) => name.replaceAll("\\", "/"))
  // These two tests stand above the folders: one reads them all, the other what is beside them.
  .filter((name) => /\.(?:tsx?|json)$/.test(name) && !["layers.test.ts", "live-specs.test.ts"].includes(name))
  .map((name) => [name, readFileSync(root + name, "utf8")]));

describe("the layers of the web client", () => {
  it("lists every folder", () => {
    const files = Object.keys(sources);
    expect(files.filter((file) => !folderOf(file)), "Add their folder to LAYERS.").toEqual([]);
    const used = new Set(files.map(folderOf));
    expect(Object.values(LAYERS).flat().filter((folder) => !used.has(folder)), "LAYERS names folders without files.").toEqual([]);
  });

  it("lets a file import its own folder, a lower layer, or what its feature may use", () => {
    const wrong = wrongImports(importGraph(sources));
    expect(wrong.filter((edge) => !(edge in REMAINING)), "Move the shared part down instead.").toEqual([]);
    expect(Object.keys(REMAINING).filter((edge) => !wrong.includes(edge)), "These are gone: remove them from REMAINING.").toEqual([]);
  });

  it("has no file that imports itself through others", () => {
    expect(circleIn(importGraph(sources))).toEqual([]);
  });
});

describe("the rule", () => {
  const wrong = (file: string, code: string, ...others: string[]) =>
    wrongImports(importGraph({ ...Object.fromEntries(others.map((name) => [name, ""])), [file]: code }));

  it.each([
    ["a higher layer", "domain/a.ts", 'import { b } from "@/lib/b";', "lib/b.ts"],
    ["a feature from a component", "components/common/a.tsx", 'export { b } from "@/features/home/b";', "features/home/b.tsx"],
    ["a type of a higher layer", "lib/a.ts", 'import type { B } from "../components/common/b";', "components/common/b.tsx"],
    ["another feature", "features/home/a.tsx", 'const b = import("../workspace/b");', "features/workspace/b.tsx"],
    ["another subject", "features/workspace/table/a.ts", 'type B = import("@/features/workspace/chart/b").B;', "features/workspace/chart/b.ts"],
    ["the screen from a subject", "features/workspace/chart/a.test.ts", 'vi.mock("../b");', "features/workspace/b.ts"],
    ["a subject from what they share", "features/workspace/shared/a.ts", 'import "../table/b";', "features/workspace/table/b.ts"],
    ["the shared part from another feature", "features/home/a.ts", 'import "@/features/workspace/shared/b";', "features/workspace/shared/b.ts"],
  ])("refuses %s", (_, file, code, target) => {
    expect(wrong(file, code, target)).toEqual([`${file} -> ${target}`]);
  });

  it("allows what stands below, beside or in the subjects of the screen", () => {
    expect(wrong("features/workspace/a.tsx", 'import "./chart/b"; import "./c"; import "@/domain/d"; import "react"; import "../../../../contracts/e.json";',
      "features/workspace/chart/b.tsx", "features/workspace/c.ts", "domain/d.ts")).toEqual([]);
    expect(wrong("features/workspace/chart/a.tsx", 'import "@/features/workspace/shared/b";', "features/workspace/shared/b.ts")).toEqual([]);
  });

  it("finds a circle, and an import of a file that does not exist", () => {
    expect(circleIn({ a: ["b", "c"], b: [], c: ["d"], d: ["a"] })).toEqual(["a", "c", "d", "a"]);
    expect(circleIn({ a: ["b", "c"], b: ["c"], c: [] })).toEqual([]);
    expect(() => wrong("domain/a.ts", 'import "./gone";')).toThrow("domain/a.ts imports ./gone");
  });
});
