import { z } from "zod";

import { layers, methodKeys, methods, type Comparisons, type LayerKind, type MethodFamily, type MethodKey } from "./capabilities";

// A chart's statistical test as the API stores it with the result (P13). The browser shows these
// numbers and computes none.

const level = z.union([z.string(), z.number(), z.null()]);
const statistic = z.object({ name: z.string(), value: z.number() });

const comparisonRow = z.object({
  groups: z.tuple([level, level]),
  at: level.optional(),
  estimate: z.number().nullable(),
  lower: z.number().nullable(),
  upper: z.number().nullable(),
  statistic: z.number().nullable(),
  df: z.number().optional(),
  p: z.number(),
  pText: z.string().optional(),
  pUnadjusted: z.number().nullable(),
});

const effect = z.object({
  term: z.string(),
  statistic,
  df: z.array(z.number()),
  p: z.number(),
  pText: z.string().optional(),
  epsilon: z.number().nullable().optional(),
  dfUncorrected: z.array(z.number()).optional(),
  pUncorrected: z.number().optional(),
});

const checked = z.object({ statistic: z.number(), p: z.number() });

/** Why two EC50s cannot be compared by experimental unit. */
const ec50Reason = z.discriminatedUnion("reason", [
  z.object({ reason: z.enum(["units-not-declared", "too-few-units"]) }),
  z.object({
    reason: z.enum(["incomplete-unit-curve", "unit-fit-failed"]),
    group: z.string().nullable(),
    experimentalUnit: z.string(),
  }),
]);

export const analysisSchema = z.object({
  method: z.string(),
  methodVersion: z.string(),
  // Until 2.6 curves that could not be compared by unit were tested on their pooled readings.
  ec50Fallback: ec50Reason.optional(),
  ec50NotCompared: ec50Reason.optional(),
  inputTransform: z.literal("signed-trapezoidal-auc").optional(),
  /** The unit of time of the areas, where X holds dates. */
  aucTime: z.literal("days").optional(),
  aucMissingInternalTimes: z.array(z.object({
    group: z.string().nullable(), experimentalUnit: z.string(), missingCount: z.number(),
  })).optional(),
  parameters: z.object({
    // The test asked for. Repeated measures with readings missing are answered by the mixed model.
    method: z.string().optional(),
    alternative: z.enum(["two-sided", "less", "greater"]),
    confidence: z.number(),
    mu: z.number(),
    comparisons: z.string(),
    control: z.string().nullable(),
    adjustment: z.string(),
    groups: z.array(z.string().nullable()),
  }),
  seed: z.number(),
  analysisUnit: z.enum(["observation", "sample", "experimental_unit"]),
  design: z.object({ between: z.array(z.string()), within: z.string().nullable() }).nullable().optional(),
  groups: z.array(z.object({ group: z.string().nullable(), level: level.optional(), n: z.number() })),
  independentUnitCount: z.number().nullable(),
  observationCount: z.number(),
  repeats: z.object({ observations: z.number(), units: z.number() }).nullable(),
  result: z.object({
    unitEc50s: z.array(z.object({
      group: z.string().nullable(), experimentalUnit: z.string(), ec50: z.number().positive(),
    })).optional(),
    curveEc50s: z.array(z.object({
      group: z.string().nullable(), ec50: z.number().positive(), lower: z.number(), upper: z.number(), level: z.number(),
      undetermined: z.boolean().optional(),
    })).optional(),
    statistic: statistic.nullable(),
    df: z.union([z.number(), z.array(z.number()), z.null()]),
    p: z.number().nullable(),
    // "p = 0.0006", as the brackets on the figure say it. The analysis of a figure's panel comes without.
    pText: z.string().optional(),
    exact: z.boolean().nullable(),
    estimate: z.object({
      name: z.string(), value: z.number(), lower: z.number().nullable(), upper: z.number().nullable(), level: z.number(),
    }).nullable(),
    comparisons: z.object({
      method: z.string(),
      adjustment: z.string().nullable(),
      intervalAdjustment: z.string().optional(),
      rows: z.array(comparisonRow),
    }).nullable().optional(),
    effects: z.array(effect).optional(),
    levels: z.array(level).optional(),
    // Repeated measures: the units followed, each known within its group.
    units: z.number().optional(),
    // The mixed model: the readings units have not, and whether units mostly leave before the last level.
    missing: z.object({ readings: z.number(), units: z.number(), leftEarly: z.number(), dropOut: z.boolean() }).optional(),
  }),
  assumptions: z.object({
    normality: z.array(z.object({
      group: z.string().nullable(), level: level.optional(), n: z.number(), shapiroWilk: checked.nullable(),
    })),
    brownForsythe: checked.extend({ df: z.array(z.number()) }).nullable(),
  }).nullable().optional(),
});

export const normalisationSchema = z.object({
  control: z.string(),
  scale: z.enum(["fold", "percent"]),
  by: z.enum(["batch", "chart"]),
  divisors: z.array(z.object({ batch: z.string().nullable(), value: z.number(), n: z.number() })),
});

export type Analysis = z.infer<typeof analysisSchema>;

/** Until 2.6 the search for Dunnett's intervals could end far from the answer above 95 % confidence. */
export function hasInexactIntervals({ methodVersion, parameters }: Analysis) {
  return parameters.comparisons === "dunnett" && methodVersion === "1" && parameters.confidence > 0.95;
}
export type Normalisation = z.infer<typeof normalisationSchema>;
export type Level = z.infer<typeof level>;

/** What a chart sends to have a test computed with it. */
export type TestSpec = {
  method: MethodKey;
  unit: "observation" | "sample" | "experimental_unit";
  groups: (string | null)[];
  alternative: "two-sided" | "less" | "greater";
  mu: number;
  confidence: number;
  comparisons: Comparisons;
  control: string | null;
  adjustment: "holm" | "sidak" | "bonferroni" | "bh";
};

/**
 * The tests a chart can carry: paired tests on a paired chart, the others on a chart of groups,
 * and those that need a second factor only when the revision maps one (factor B, or x).
 */
export function methodsFor(kind: LayerKind, mapping: Record<string, string | null | undefined> | undefined, auc = false) {
  const paired = layers[kind].xAxis === "pairTimes";
  // Means hold none of the values a test needs.
  if (!layers[kind].tests || mapping?.errorKind) return [];
  return methodKeys.filter((key) => {
    const family = methods[key].family;
    if (auc) return family === "two_groups" || family === "groups";
    if (family === "contingency" || family === "survival") return false;
    if (paired || family === "paired_readings") return paired && family === "paired_readings";
    if (family === "two_factor") return !!mapping?.factorB;
    if (family === "repeated") return !!(mapping?.factorB || mapping?.x);
    if (family === "association") return !!mapping?.x;
    return true;
  });
}

/** The families a design asks for, from its mapping and the number of its groups; every other allowed one stays on offer. */
function fittingFamilies(kind: LayerKind, mapping: Record<string, string | null | undefined> | undefined, groups: number, auc: boolean): MethodFamily[] {
  if (layers[kind].xAxis === "pairTimes") return ["paired_readings"];
  if (!auc && layers[kind].xAxis === "numeric") return ["association", "repeated"];
  if (!auc && mapping?.factorB) return ["two_factor", "repeated"];
  const between: MethodFamily = groups === 1 ? "one_sample" : groups === 2 ? "two_groups" : "groups";
  return !auc && mapping?.x ? [between, "repeated"] : [between];
}

export type TestChoice = { method: MethodKey; comparisons: Comparisons };
/** Choices under the question they answer: a family, or for three or more groups what is compared after the test. */
export type TestSection = { of: MethodFamily | "overall" | "everyPair" | "withControl"; choices: TestChoice[] };

/** The tests on offer, those that fit the design first. */
export function testsOffered(kind: LayerKind, mapping: Record<string, string | null | undefined> | undefined, groups: number, auc = false) {
  const available = methodsFor(kind, mapping, auc);
  const fitting = fittingFamilies(kind, mapping, groups, auc);
  const sections = (keys: MethodKey[]) => {
    const found: TestSection[] = [];
    const add = (of: TestSection["of"], choice: TestChoice) => {
      const section = found.find((item) => item.of === of);
      if (section) section.choices.push(choice); else found.push({ of, choices: [choice] });
    };
    for (const method of keys) {
      const { family, followUps } = methods[method];
      // Which groups to compare is the choice between these; what else a test can add is among its options.
      if (family !== "groups") add(family, { method, comparisons: "none" });
      else for (const comparisons of followUps) add(comparisons === "none" ? "overall" : comparisons === "dunnett" ? "withControl" : "everyPair", { method, comparisons });
    }
    return found;
  };
  return { fitting: sections(available.filter((key) => fitting.includes(methods[key].family))), others: sections(available.filter((key) => !fitting.includes(methods[key].family))) };
}

/** A new test counts the units the revision declares: experimental units, else samples, else observations. */
export function defaultTest(method: MethodKey, mapping?: Record<string, string | null | undefined>): TestSpec {
  const unit = mapping?.experimentalUnit ? "experimental_unit" : mapping?.sample ? "sample" : "observation";
  return {
    method, unit: methods[method].family === "repeated" && unit === "observation" ? "experimental_unit" : unit, groups: [], alternative: "two-sided", mu: 0, confidence: 0.95,
    comparisons: "none", control: null, adjustment: "holm",
  };
}
