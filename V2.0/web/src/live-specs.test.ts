import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { expect, it } from "vitest";
import { parse } from "yaml";

// The browser specs against the real API run in CI by their name: every e2e/live-*.spec.ts. One that
// skips itself there stands here with its reason; any other fails.
const NOT_IN_CI: Record<string, string> = {
  "live-research-phase5-performance.spec.ts": "Up to 45 minutes, and its times say something only on the computer they are compared on; run by hand before a release.",
};

const read = (path: string) => readFileSync(fileURLToPath(new URL(path, import.meta.url)), "utf-8");
const specs = readdirSync(fileURLToPath(new URL("../e2e", import.meta.url))).filter((name) => /^live-.*\.spec\.ts$/.test(name));
const job = parse(read("../../../.github/workflows/ci.yml")).jobs["live-charts"] as {
  env: Record<string, string>; strategy: { matrix: { part: number[] } }; steps: { run?: string }[];
};
const commands = job.steps.map(({ run }) => run ?? "");
/** What the job gives the specs, by itself or through GITHUB_ENV. */
const given = [...Object.keys(job.env), ...commands.flatMap((run) => [...run.matchAll(/echo "(\w+)=.*GITHUB_ENV/g)].map(([, name]) => name!))];

/** What a spec asks for before it runs: the settings its test.skip at the top names. */
function asksFor(spec: string) {
  const text = read(`../e2e/${spec}`);
  const skips = [...text.matchAll(/^test\.skip\(([^]*?)\);$/gm)].map(([, condition]) => [...condition!.matchAll(/process\.env\.(\w+)/g)].map(([, name]) => name!));
  // Another way to leave a test out, or one that does not say here what it asks for, would not be seen.
  expect(text.match(/\.(skip|fixme)\(/g), spec).toHaveLength(skips.length);
  expect(skips.every((names) => names.length), spec).toBe(true);
  return skips.flat();
}

it("runs every live browser spec in CI, or says here why not", () => {
  const run = commands.filter((command) => command.includes("playwright test"));
  expect(run).toHaveLength(1);
  // By the common start of their names, with nothing left out, and every part of the whole.
  expect(run[0]).toMatch(/^npx playwright test e2e\/live- --project=chromium --workers=1 --shard=\$\{\{ matrix\.part \}\}\/\$\{\{ strategy\.job-total \}\}\n?$/);
  expect(job.strategy.matrix.part).toEqual(job.strategy.matrix.part.map((_, index) => index + 1));

  expect(specs.length).toBeGreaterThan(30);
  expect(specs.filter((spec) => asksFor(spec).some((name) => !given.includes(name)))).toEqual(Object.keys(NOT_IN_CI));
});
