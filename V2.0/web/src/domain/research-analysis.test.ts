import { describe, expect, it } from "vitest";

import { methodsFor, testsOffered } from "./research-analysis";

const methodsIn = (sections: ReturnType<typeof testsOffered>["fitting"]) => [...new Set(sections.flatMap(({ choices }) => choices.map(({ method }) => method)))];

describe("the tests on offer", () => {
  it.each([
    ["one group", "grouped_strip", {}, 1, ["one_sample"]],
    ["two groups", "grouped_strip", {}, 2, ["two_groups"]],
    ["three groups", "bar_points", {}, 3, ["overall", "everyPair", "withControl"]],
    ["factor B", "factor_strip", { factorB: "day" }, 2, ["two_factor", "repeated"]],
    ["numeric X", "xy", { x: "dose" }, 2, ["association", "repeated"]],
    ["readings over x", "grouped_strip", { x: "time" }, 2, ["two_groups", "repeated"]],
    ["pairs", "paired", { pair: "p" }, 2, ["paired_readings"]],
  ] as const)("puts first what fits %s, and leaves every allowed test on offer", (_, kind, mapping, groups, sections) => {
    const { fitting, others } = testsOffered(kind, mapping, groups);
    expect(fitting.map(({ of }) => of)).toEqual(expect.arrayContaining([...sections]));
    expect(fitting).toHaveLength(sections.length);
    expect([...methodsIn(fitting), ...methodsIn(others)].sort()).toEqual([...methodsFor(kind, mapping)].sort());
  });

  it("offers areas under curves the tests of their number of groups", () => {
    expect(testsOffered("xy", { x: "dose" }, 2, true).fitting.map(({ of }) => of)).toEqual(["two_groups"]);
  });
});
