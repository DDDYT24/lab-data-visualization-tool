import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { expect, it } from "vitest";

const text = readFileSync("../api/labviz_api/example_projects.json", "utf8").replaceAll("\r\n", "\n");

it("shows the drawings of the examples as they are made now", () => {
  const { examplesSha256 } = JSON.parse(readFileSync("public/examples/source.json", "utf8"));
  // When this differs, run V2.0/api/scripts/generate_example_drawings.py and look at the pictures.
  expect(createHash("sha256").update(text).digest("hex")).toBe(examplesSha256);
  for (const slug of Object.keys(JSON.parse(text).examples)) for (const locale of ["en", "zh"]) {
    expect(existsSync(`public/examples/${slug}-${locale}.webp`), `${slug}-${locale}`).toBe(true);
  }
});
