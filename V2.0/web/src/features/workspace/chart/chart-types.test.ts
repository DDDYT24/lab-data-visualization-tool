import { expect, it } from "vitest";

import { layerKinds, layers } from "@/domain/capabilities";
import { chartTypes } from "./chart-types";

/** Each type as `key`, or `key: what is missing`. */
const told = (asked: Parameters<typeof chartTypes>[0]) => chartTypes(asked).map(({ key, lacks }) =>
  !lacks ? key : `${key}: ${"roles" in lacks ? lacks.roles.join("+") : "table" in lacks ? lacks.table : "refused"}`);

it.each([
  ["a column table", { table: "column", mapping: { value: "Value", group: "Group", experimentalUnit: "Unit" } }, [
    "grouped_strip", "violin", "bar_points", "box_points", "frequency",
    "paired: sample+pair+time", "factor_strip: factorB", "factor_bar: factorB", "xy: x", "peaks: x", "heat_grid: factorB", "offset_lines: x", "contingency: contingency", "survival: survival"]],
  ["a grouped table", { table: "grouped", mapping: { value: "Value", group: "Group", factorB: "Time" } }, [
    "factor_strip", "factor_bar", "heat_grid", "grouped_strip", "violin", "bar_points", "box_points", "frequency",
    "paired: sample+pair+time", "xy: x", "peaks: x", "offset_lines: x", "contingency: contingency", "survival: survival"]],
  ["an XY table", { table: "xy", mapping: { value: "Value", group: "Group", x: "Dose", factorB: null } }, [
    "xy", "peaks", "offset_lines", "grouped_strip", "violin", "bar_points", "box_points", "frequency",
    "paired: sample+pair+time", "factor_strip: factorB", "factor_bar: factorB", "heat_grid: factorB", "contingency: contingency", "survival: survival"]],
  ["a counts table", { table: "contingency" }, ["contingency", ...layerKinds.map((key) => `${key}: measured`), "survival: survival"]],
  ["a survival table", { table: "survival" }, ["survival", ...layerKinds.map((key) => `${key}: measured`), "contingency: contingency"]],
] as const)("puts the types that fit %s first and says what the others lack", (_, asked, expected) => {
  expect(told(asked)).toEqual(expected);
});

it("fits no type to files whose measurement is not named", () => {
  const files = (mapping: Record<string, string | null>) => chartTypes({ files: true, mapping }).filter(({ lacks }) => !lacks).map(({ key }) => key);
  expect(files({ group: "Group", x: "Dose" })).toEqual([]);
  expect(files({ value: "Value", x: "Dose" })).toEqual(["xy", "peaks", "offset_lines", "grouped_strip", "violin", "bar_points", "box_points", "frequency"]);
});

it("names what only the registry says a type needs", () => {
  for (const { key, lacks } of chartTypes({})) {
    const roles = layers[key]?.roles ?? [];
    if (roles.length) expect(lacks).toEqual({ roles });
  }
});

it("puts a type the server refused behind those that fit, with its reason", () => {
  const refusal = { code: "chart-density-small" };
  const types = chartTypes({ mapping: { group: "Group" }, refused: { violin: refusal, xy: refusal } });
  expect(types.map(({ key }) => key).slice(0, 5)).toEqual(["grouped_strip", "bar_points", "box_points", "frequency", "violin"]);
  expect(types.find(({ key }) => key === "violin")!.lacks).toEqual({ refusal });
  // A missing column says more than what was refused without it.
  expect(types.find(({ key }) => key === "xy")!.lacks).toEqual({ roles: ["x"] });
});
