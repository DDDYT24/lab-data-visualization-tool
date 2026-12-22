import { z } from "zod";
import specJson from "../../../contracts/scientific-chart-v1.schema.json";
import type { LayerKind, SummaryKey } from "./capabilities";
import { analysisSchema, normalisationSchema, type TestSpec } from "./research-analysis";
import { researchDataSchema } from "./research-preparation";

export const scientificChartSpecSchema = z.fromJSONSchema(specJson as Parameters<typeof z.fromJSONSchema>[0]);
export type FitModel = "four_parameter_logistic" | "michaelis_menten" | "one_phase_decay" | "one_phase_growth";
export const fitModels = specJson.$defs.NonlinearFitSpec.properties.model.enum as FitModel[];

export type Condition = { label: string; groups: string[] };
export type ConditionTable = { groups: string[]; rows: Condition[] };
export type ScientificChartSpec = {
  schemaVersion: 1; kind: LayerKind; title: string; locale: "en" | "zh";
  jitterSeed: string; jitterWidth: number; showPoints: boolean; summary: "none" | SummaryKey;
  summaryUnit: "observation" | "sample" | "experimental_unit"; pairTimes: string[];
  categoryStyles?: { group: string | null; color: string; marker: "o" | "s" | "^" | "D" | "v" }[];
  pointRendering?: "auto" | "vector" | "raster";
  bandwidth: number | null; densityScale: "equal_width" | "common_density";
  test?: TestSpec | null; normalise?: { control: string; scale: "fold" | "percent" } | null;
  fit?: { model: FitModel; confidence?: number; compareEc50?: boolean } | null;
  auc?: { baseline?: "zero" | "first" | "value"; value?: number | null } | null;
  /** Factor B's text levels: natural order, or these first. Charts saved before V2.6 have none. */
  levelOrder?: "natural" | string[];
  /** The groups on the axis and in the legend; charts saved before 2.7 have none and follow the labels. */
  groupOrder?: "table" | string[];
  /** The colours by the order drawn; charts saved before 2.7 have none and colour by name. */
  palette?: "distinct_12";
  /** The groups as they are compared: a difference is the earlier minus the later. The server fills it. */
  comparisonOrder?: (string | null)[];
  /** The "+ / −" table under the axis: the groups it covers, and each condition's among them. */
  conditions?: ConditionTable;
};
/** What a new chart is asked for: the server fills the summary and its unit when they are left out. */
export type NewChartSpec = Omit<ScientificChartSpec, "summary" | "summaryUnit">
  & Partial<Pick<ScientificChartSpec, "summary" | "summaryUnit">>;

// The paged chart response omits these fields. Read them from the frozen JSON
// artifact only when the user opens the results.
export const chartDetailsSchema = z.object({
  result: z.object({
    fits: z.object({
      confidence: z.number(),
      curves: z.array(z.object({
        group: z.string().nullable(),
        parameters: z.array(z.object({
          name: z.string(), estimate: z.number(), se: z.number(), lower: z.number(), upper: z.number(),
        })),
      })),
    }).optional(),
    auc: z.object({
      units: z.array(z.object({
        group: z.string().nullable(), experimentalUnit: z.string(), area: z.number(),
        baseline: z.number(),
        x: z.array(z.number()).min(2).transform((x) => [x[0]!, x[x.length - 1]!] as const),
      })),
      missingInternalTimes: z.array(z.object({
        group: z.string().nullable(), experimentalUnit: z.string(), missingCount: z.number(),
      })).optional(),
    }).optional(),
  }),
});
const chartHeader = z.object({
  id: z.string(), revisionId: z.string(), createdAt: z.string(),
  spec: scientificChartSpecSchema,
});
export const chartHistorySchema = z.object({ charts: z.array(chartHeader) });
const summaryFields = {
  summary: z.number().nullable(), summaryN: z.number().nullable(),
  interval: z.tuple([z.number(), z.number()]).optional(),
};
export const scientificChartSchema = chartHeader.extend({
  resultSha256: z.string(), observations: z.number(), excluded: z.number(), totalRows: z.number(),
  offset: z.number(), pairCount: z.number(), hasPlan: z.boolean(),
  // Charts saved without a test or a normalisation, V2.4's included, have none.
  analysis: analysisSchema.nullable().optional(), normalisation: normalisationSchema.nullable().optional(),
  sources: researchDataSchema.shape.sources,
  rows: researchDataSchema.shape.observations,
  groups: z.array(z.object({
    label: z.string().nullable(), observations: z.number(), knownSamples: z.number(),
    unknownSamples: z.number(), independentUnits: z.number().nullable(),
    ...summaryFields,
    cells: z.array(z.object({ label: z.string(), ...summaryFields })).optional(),
  })),
  pairs: z.array(z.object({
    sampleId: z.string(), sampleLabel: z.string().nullable(), pairKey: z.string(),
    group: z.string().nullable(), firstId: z.string(), secondId: z.string(),
    first: z.number(), second: z.number(), delta: z.number(),
  })),
  densityMethods: z.array(z.object({
    group: z.string().nullable(), bandwidth: z.number(), bandwidthRule: z.string(),
    nObservations: z.number(), scale: z.string(), support: z.array(z.number()),
    gridSize: z.number(), inputUnit: z.string(), boundaryCorrection: z.string(),
  })),
});
export type ScientificChart = z.infer<typeof scientificChartSchema>;
export type ChartHistory = z.infer<typeof chartHistorySchema>;
