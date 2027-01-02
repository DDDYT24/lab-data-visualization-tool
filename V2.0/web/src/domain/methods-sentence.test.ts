import { describe, expect, it } from "vitest";

import { methodKeys, methods } from "./capabilities";
import { formatNumber, formatP, methodsSentence, resultTexts, termName } from "./methods-sentence";
import { analysisSchema, defaultTest, methodsFor, type Analysis } from "./research-analysis";

// As the API stores them (research_tests.run_test), trimmed to what the words read.
function analysis(change: Partial<Analysis> & { method: string }): Analysis {
  return analysisSchema.parse({
    methodVersion: "1", seed: 0, analysisUnit: "experimental_unit", design: null,
    parameters: { alternative: "two-sided", confidence: 0.95, mu: 0, comparisons: "none", control: null, adjustment: "holm", groups: [] },
    groups: [{ group: "Control", n: 8 }, { group: "Treated", n: 8 }],
    independentUnitCount: 16, observationCount: 16, repeats: null,
    result: { statistic: { name: "t", value: -3.61 }, df: 13.6, p: 0.0031, exact: null,
      estimate: { name: "mean difference", value: -3.2, lower: -5.1, upper: -1.3, level: 0.95 } },
    assumptions: null,
    ...change,
  });
}
const spec = { pairTimes: [] };

it("says how strong a correlation is before the test of it", () => {
  const line = (method: string, name: string, statistic: string, language: "en" | "zh") => resultTexts(analysis({ method, result: {
    statistic: { name: statistic, value: 5.02 }, df: name === "r" ? 8 : null, p: 0.001, exact: null, estimate: { name, value: 0.8712, lower: null, upper: null, level: 0.95 },
  } }), { group: "group" }, language)[0]!.text;
  expect(line("pearson", "r", "t", "en")).toBe("r = 0.8712, t(8) = 5.02, p = 0.0010");
  expect(line("spearman", "rho", "S", "zh")).toBe("rho = 0.8712，S = 5.02，p = 0.0010");
  expect(resultTexts(analysis({ method: "welch_t" }), { group: "group" }, "en")[0]!.text).toBe("t(13.6) = −3.61, p = 0.0031");
});

describe("the numbers as text", () => {
  it("keeps four significant digits and names small p-values by their bound", () => {
    expect(formatNumber(-3.612345)).toBe("−3.612");
    expect(formatNumber(13.6)).toBe("13.6");
    expect(formatP(0.003142)).toBe("= 0.0031");
    expect(formatP(0.0699)).toBe("= 0.0699");
    expect(formatP(0.00004)).toBe("< 0.0001");
  });
});

describe("the methods sentence", () => {
  it("names the test, its sides, the groups, the units and n", () => {
    expect(methodsSentence(analysis({ method: "welch_t" }), spec, {}, "en")).toBe(
      "Welch's t-test (two-sided) compared Control with Treated, using one value per independent experimental unit (n = 8 and 8). Intervals are 95% confidence intervals.");
    expect(methodsSentence(analysis({ method: "welch_t" }), spec, {}, "zh")).toBe(
      "采用 Welch t 检验（双侧）比较 Control 与 Treated，每个独立实验单位取一个值（n = 8 和 8）。区间为 95% 置信区间。");
  });

  it("says when technical repeats were counted as n", () => {
    const repeated = analysis({ method: "welch_t", analysisUnit: "observation", repeats: { observations: 40, units: 10 } });
    expect(methodsSentence(repeated, spec, {}, "en")).toContain("counting each observation as n (n = 8 and 8; 40 observations from 10 units).");
  });

  it.each([-5, null])("prints the achieved confidence of an exact rank interval with lower bound %s", (lower) => {
    const base = analysis({ method: "mann_whitney" });
    const exact = analysis({ ...base, result: {
      ...base.result, exact: true, estimate: {
        name: "location shift", value: -3, lower, upper: -1, level: 0.9684,
      },
    } });
    expect(methodsSentence(exact, spec, {}, "en")).toContain("96.8% confidence intervals");
    expect(methodsSentence(exact, spec, {}, "zh")).toContain("96.8% 置信区间");
  });

  it("discloses missing internal time points in AUC comparisons in both languages", () => {
    const missing = { aucMissingInternalTimes: [{ group: "Control", experimentalUnit: "a", missingCount: 1 }] };
    const result = analysis({ method: "welch_t", inputTransform: "signed-trapezoidal-auc", ...missing });
    expect(methodsSentence(result, spec, {}, "en")).toContain(
      "1 experimental unit had missing internal time points. AUC used the observed times.");
    expect(methodsSentence(result, spec, {}, "zh")).toContain(
      "1 个实验单位缺少内部时间点。AUC 按实际观测时间点计算。");
    expect(methodsSentence({ ...result, aucTime: "days" }, spec, {}, "en")).toContain("one trapezoidal AUC, with time in days.");
    const legacy = analysis({ method: "welch_t", inputTransform: "signed-trapezoidal-auc" });
    expect(methodsSentence(legacy, spec, {}, "en")).not.toContain("missing internal time points");
  });

  it("names the follow-up and its adjustment, and the factors by their columns", () => {
    const twoWay = analysis({
      method: "two_way_anova", design: { between: ["group", "factorB"], within: null },
      groups: [{ group: "Knockout", level: "Drug", n: 5 }, { group: "Wild type", level: "Vehicle", n: 6 }],
      parameters: { alternative: "two-sided", confidence: 0.95, mu: 0, comparisons: "within_group", control: null, adjustment: "sidak", groups: [] },
      result: { statistic: null, df: null, p: null, exact: null, estimate: null,
        effects: [{ term: "interaction", statistic: { name: "F", value: 10.9 }, df: [1, 19], p: 0.0037 }],
        comparisons: { method: "within_group", adjustment: "sidak", intervalAdjustment: "sidak",
          rows: [{ groups: ["Drug", "Vehicle"], at: "Knockout", estimate: -16.6, lower: -21.6, upper: -11.6, statistic: -8.09, df: 19, p: 0.0000003, pUnadjusted: 0.0000001 }] } },
    });
    const names = { group: "genotype", factorB: "treatment" };
    expect(methodsSentence(twoWay, spec, names, "en")).toBe(
      "Two-way ANOVA with Type III sums of squares tested genotype, treatment and their interaction, using one value per independent experimental unit (n = 5–6 per combination); the levels of treatment were compared within each genotype on the pooled error, with Šidák adjustment. Intervals are 95% confidence intervals.");
    expect(termName("interaction", twoWay, names, "en")).toBe("genotype × treatment");
  });

  it("follows the units over the repeated factor and puts normalisation first", () => {
    const repeated = analysis({
      method: "repeated_anova", design: { between: ["group"], within: "xValue" }, independentUnitCount: 8,
      groups: [{ group: "Control", n: 8 }, { group: "Diet", n: 8 }, { group: "Diet + drug", n: 8 }],
      result: { statistic: null, df: null, p: null, exact: null, estimate: null, levels: [0, 15, 30, 60, 90, 120], units: 24,
        effects: [{ term: "repeated", statistic: { name: "F", value: 755.8 }, df: [3.6, 75.5], p: 1e-58, epsilon: 0.72 }] },
    });
    expect(methodsSentence(repeated, spec, { group: "group", x: "time_min" }, "en")).toBe(
      "Repeated-measures ANOVA with the Greenhouse-Geisser correction followed 24 units over 6 levels of time_min in 3 groups of group.");
    const mixed = { ...repeated, method: "mixed_model", parameters: { ...repeated.parameters, comparisons: "per_time" }, result: { ...repeated.result, missing: { readings: 14, units: 8, leftEarly: 3, dropOut: false },
      comparisons: { method: "per_time", adjustment: "holm", rows: [] } } };
    expect(methodsSentence(mixed, spec, { group: "group", x: "time_min" }, "en")).toMatch(
      /^Mixed model \(REML\) with a random intercept per unit and Kenward-Roger degrees of freedom followed 24 units over 6 levels of time_min in 3 groups of group, with 14 of 144 readings missing; the groups were compared at each level on the fitted model, with one error for all levels and Holm adjustment\.$/);
    const against0 = { at: "Diet", groups: [15, 0] as [number, number], estimate: 1, lower: null, upper: null, statistic: 2, p: 0.1, pUnadjusted: 0.05 };
    const levels = (entry: typeof mixed | typeof repeated, comparisons: string, language: "en" | "zh" = "en") =>
      methodsSentence({ ...entry, parameters: { ...entry.parameters, comparisons }, result: { ...entry.result, comparisons: { method: comparisons, adjustment: "holm", rows: [against0] } } }, spec, { group: "group" }, language);
    expect(levels(repeated, "levels_first")).toContain("; each level was compared with 0 within each group on each unit's own change, with Holm adjustment");
    expect(levels(mixed, "levels_all")).toContain("; every pair of levels was compared within each group on the fitted model, with Holm adjustment");
    expect(levels(repeated, "levels_first", "zh")).toContain("将各水平与 0 比较，作 Holm 校正");
    expect(methodsSentence(mixed, spec, {}, "zh")).toContain("144 个读数中缺失 14 个");
    const normalised = { pairTimes: [], normalise: { control: "Control", scale: "fold" as const } };
    expect(methodsSentence(analysis({ method: "one_sample_t", groups: [{ group: "Treated", n: 4 }],
      parameters: { alternative: "two-sided", confidence: 0.95, mu: 1, comparisons: "none", control: null, adjustment: "holm", groups: ["Treated"] } }),
    normalised, {}, "en", true)).toMatch(/^Values were normalised to the mean of Control in their batch \(fold change\)\. One-sample t-test \(two-sided\) compared Treated with 1,/);
  });

  it("has a sentence in both languages for every method", () => {
    for (const key of methodKeys) {
      for (const language of ["en", "zh"] as const) {
        const sentence = methodsSentence(analysis({ method: key }), { pairTimes: ["Before", "After"] }, {}, language);
        expect(sentence.startsWith(language === "zh" ? "采用" : methods[key].label.en)).toBe(true);
      }
    }
  });
});

describe("the tests a chart can carry", () => {
  it("offers paired tests on a paired chart only, and designs only when their factor is mapped", () => {
    expect(methodsFor("paired", {}).map((key) => methods[key].family)).toEqual(["paired_readings", "paired_readings"]);
    const plain = methodsFor("grouped_strip", { value: "v", group: "g" });
    expect(plain).not.toContain("two_way_anova");
    expect(plain).not.toContain("pearson");
    expect(plain).toContain("welch_t");
    expect(methodsFor("grouped_strip", { factorB: "b" })).toEqual(expect.arrayContaining(["two_way_anova", "repeated_anova"]));
    expect(methodsFor("grouped_strip", { x: "x" })).toEqual(expect.arrayContaining(["pearson", "spearman", "repeated_anova"]));
    expect(defaultTest("welch_t", { experimentalUnit: "animal" })).toMatchObject({ method: "welch_t", unit: "experimental_unit", adjustment: "holm" });
    expect(defaultTest("welch_t", { sample: "well" }).unit).toBe("sample");
    expect(defaultTest("welch_t", {}).unit).toBe("observation");
    expect(defaultTest("repeated_anova", {}).unit).toBe("experimental_unit");
  });
});
