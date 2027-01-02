import { z } from "zod";
import specJson from "../../../contracts/scientific-chart-v1.schema.json";
import type { LayerKind, SummaryKey } from "./capabilities";
import { analysisSchema, normalisationSchema, type TestSpec } from "./research-analysis";
import { renderPlanSchema } from "./render-plan";
import { researchDataSchema, researchTableSchema, type PreparationPlan, type TableInput } from "./research-preparation";

export const scientificChartSpecSchema = z.fromJSONSchema(specJson as Parameters<typeof z.fromJSONSchema>[0]);
export const lineModels = ["linear", "quadratic", "cubic", "logarithmic", "power"] as const;
export type FitModel = "four_parameter_logistic" | "michaelis_menten" | "one_phase_decay" | "one_phase_growth" | typeof lineModels[number];
/** What is shaded around a line: where the mean lies, or where one new value does. */
export type FitBand = "mean" | "prediction";
export const isLine = (model: FitModel | null) => (lineModels as readonly (FitModel | null)[]).includes(model);
export const fitModels = specJson.$defs.NonlinearFitSpec.properties.model.enum as FitModel[];

export type PeakShape = "gaussian" | "lorentzian" | "pseudo_voigt";
export type PeakBaseline = "constant" | "line" | "curve";
const peakFields = specJson.$defs.PeakFitSpec.properties;
export const peakShapes = peakFields.shape.enum as PeakShape[];
export const peakBaselines = peakFields.baseline.enum as PeakBaseline[];
/** Without positions the server finds the peaks; without an end of the range the fit goes as far as the data. */
export type PeakFit = { shape: PeakShape; baseline: PeakBaseline; positions?: number[] | null; low?: number | null; high?: number | null };
/** What a chart is asked for: an option that nobody chose is left out. */
export const askedPeakFit = ({ shape, baseline, positions, low, high }: PeakFit): PeakFit =>
  ({ shape, baseline, ...(positions && { positions }), ...(low != null && { low }), ...(high != null && { high }) });
export const defaultPeakFit: PeakFit = { shape: peakFields.shape.default as PeakShape, baseline: peakFields.baseline.default as PeakBaseline, positions: null };

/** The bins of a histogram; without a width the server chooses one. */
export type BarHeight = "count" | "percent";
export type Bins = { width?: number; height: BarHeight };
/** What the colour of a heat map's cell tells: a mean, or how two groups correlate. */
export type CellShow = "mean" | "pearson" | "spearman";
export const cellShows = specJson.$defs.HeatSpec.properties.show.enum as CellShow[];
export const barHeights = specJson.$defs.BinSpec.properties.height.enum as BarHeight[];

export type Condition = { label: string; groups: string[] };
export type ConditionTable = { groups: string[]; rows: Condition[] };
/** `group` is a level of factor B in a chart coloured by levels. */
export type CategoryStyle = { group: string | null; color: string; marker: "o" | "s" | "^" | "D" | "v" };
export type MarksShown = "all" | "control" | "none";
export type SignificanceMarks = { show: MarksShown; label: "p" | "stars"; control: string | null };
export type ScientificChartSpec = {
  schemaVersion: 1; kind: LayerKind; title: string; locale: "en" | "zh";
  jitterSeed: string; jitterWidth: number; showPoints: boolean; summary: "none" | SummaryKey;
  summaryUnit: "observation" | "sample" | "experimental_unit"; pairTimes: string[];
  categoryStyles?: CategoryStyle[];
  pointRendering?: "auto" | "vector" | "raster";
  bandwidth: number | null; densityScale: "equal_width" | "common_density";
  test?: TestSpec | null; normalise?: { control: string; scale: "fold" | "percent" } | null;
  fit?: { model: FitModel; confidence?: number; compareEc50?: boolean; band?: FitBand; equation?: boolean; weights?: "error" } | null;
  /** Absent: the means along x are joined by a line. */
  joinMeans?: boolean;
  auc?: { baseline?: "zero" | "first" | "value"; value?: number | null } | null;
  /** Factor B's text levels: natural order, or these first. Charts saved before V2.6 have none. */
  levelOrder?: "natural" | "table" | string[];
  /** The groups on the axis and in the legend; charts saved before 2.7 have none and follow the labels. */
  groupOrder?: "table" | string[];
  /** The colours by the order drawn; charts saved before 2.7 have none and colour by name. */
  palette?: "distinct_12";
  /** The groups as they are compared: a difference is the earlier minus the later. The server fills it. */
  comparisonOrder?: (string | null)[];
  /** What was measured, the y axis title; charts saved before 2.7 have none and show the unit or the column's name. */
  valueTitle?: string;
  /** Where a composed figure names the error bars, and how a point is placed; charts saved before 2.7 have neither. */
  errorLabel?: "below_axis"; jitterMethod?: "group_position";
  /** The brackets of the test on the figure; charts saved before 2.7 have none. */
  marks?: SignificanceMarks;
  /** The counts under the group names, and the texts of a paper's figure; charts saved before 2.7 have neither. */
  countLabels?: "n" | "none"; wording?: "plain";
  /** The line under the chart tells the test as a whole and what has no bracket; charts saved before 2.9 have none. */
  notes?: "full";
  /** The "+ / −" table under the axis: the groups it covers, and each condition's among them. */
  conditions?: ConditionTable;
  /** Drawn lying, with the groups from the top down; absent in an upright chart. */
  orientation?: "horizontal";
  /** Where the names of the colours stand; absent above the plot. */
  legend?: "right" | "none";
  /** How much thicker the lines and larger the points are drawn; absent as usual. */
  lineScale?: number; markerScale?: number;
  /** How the peaks of a spectrum are fitted; absent in every other chart. */
  peakFit?: PeakFit;
  /** Absent in every chart but a histogram. */
  bins?: Bins;
  /** Absent in every chart but a heat map. */
  heat?: { show: CellShow };
  /** Absent in every chart but curves above each other; without a step the server finds one. */
  offset?: { step?: number | null; peakFit?: PeakFit };
};
type Later = "levelOrder" | "groupOrder" | "palette" | "comparisonOrder" | "valueTitle" | "errorLabel" | "jitterMethod" | "marks" | "countLabels" | "wording" | "notes";
/**
 * What a new chart is asked for: the server gives what is left out today's default. Null keeps
 * what a chart means that was saved before the field existed.
 */
export type NewChartSpec = Omit<ScientificChartSpec, "summary" | "summaryUnit" | "showPoints" | Later>
  & Partial<Pick<ScientificChartSpec, "summary" | "summaryUnit" | "showPoints">> & { [Field in Later]?: ScientificChartSpec[Field] | null };

// The paged chart response omits these fields. Read them from the frozen JSON
// artifact only when the user opens the results.
export const chartDetailsSchema = z.object({
  result: z.object({
    xKind: z.literal("date").optional(),
    fits: z.object({
      confidence: z.number(),
      curves: z.array(z.object({
        group: z.string().nullable(),
        parameters: z.array(z.object({
          name: z.string(), estimate: z.number(), se: z.number(), lower: z.number(), upper: z.number(),
        })),
        /** The parameters the data do not determine; absent where they determine all. */
        undetermined: z.array(z.string()).optional(),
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
/** `later`: how many the project has beside these that only a later version can read. */
export const chartHistorySchema = z.object({ charts: z.array(chartHeader), later: z.number() });
const summaryFields = {
  summary: z.number().nullable(), summaryN: z.number().nullable(),
  interval: z.tuple([z.number(), z.number()]).optional(),
};
const estimate = z.object({ estimate: z.number(), se: z.number(), text: z.string() });
/** The fitted peaks from left to right: `position` is where the fit of one began, `share` its part of the area of all. */
const fittedPeaksSchema = z.object({
  degree: z.number(), residualSd: z.number(), patterned: z.boolean(),
  components: z.array(z.object({ position: z.number(), centre: estimate, width: estimate, height: estimate, area: estimate, mixture: estimate, share: z.number() })),
});
export type FittedPeak = z.infer<typeof fittedPeaksSchema>["components"][number];
export const scientificChartSchema = chartHeader.extend({
  /** The styles somebody chose; the spec names one for every label. */
  chosenStyles: z.array(z.object({ group: z.string().nullable(), color: z.string(), marker: z.enum(["o", "s", "^", "D", "v"]) })),
  resultSha256: z.string(), observations: z.number(), excluded: z.number(), totalRows: z.number(),
  /** What the values of each group count as, from the least to the most of its places; `n` is null where they are no independent units. Charts saved before 2.7 have none. */
  counts: z.array(z.object({ n: z.tuple([z.number(), z.number()]).nullable(), readings: z.tuple([z.number(), z.number()]).nullable() })).optional(),
  /** By source column, how many of its values the chart holds and their mean; null for normalised ones, absent before 2.7. */
  columnNumbers: z.array(z.object({ column: z.string(), n: z.number(), mean: z.number() })).nullish(),
  offset: z.number(), pairCount: z.number(), hasPlan: z.boolean(),
  // Charts saved without a test or a normalisation, V2.4's included, have none.
  analysis: analysisSchema.nullable().optional(), normalisation: normalisationSchema.nullable().optional(),
  /** The most of its comparisons whose brackets leave room for the data; null without any. */
  marksFit: z.enum(["all", "control", "none"]).nullable().optional(),
  peakFit: fittedPeaksSchema.optional(),
  bins: z.object({ width: z.number() }).optional(),
  heat: z.object({ rows: z.array(z.string()) }).optional(),
  offsetCurves: z.object({
    step: z.number(), chosen: z.boolean(),
    /** Where peaks are asked for: those of each curve, or why it has none. */
    peakFit: z.array(z.object({ group: z.string().nullable(), fit: fittedPeaksSchema.optional(), refused: z.string().optional(), without: z.object({ en: z.string(), zh: z.string() }).optional() })).optional(),
  }).optional(),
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

/** The chart data of an unsaved table, with what a save adds to it. */
export type DraftTable = TableInput & {
  tableType: "column" | "grouped" | "xy"; cells: string[][];
  /** The user's own steps, without the one that reads the table. */
  steps?: Record<string, unknown>[]; analysisUnit?: PreparationPlan["analysisUnit"]; batchLabel?: string;
};
/** What a chart that is not saved is drawn from: such a table, the applied revision, or the data of a saved chart. */
export type ChartDraftSource = { table: DraftTable } | { revisionId: string } | { chartId: string };
export type ChartDraftInput = { spec: NewChartSpec } & ChartDraftSource;
const chartDataSchema = z.object({
  mapping: z.record(z.string(), z.string().nullable()), groups: z.array(z.string()), levels: z.array(z.string()), times: z.array(z.string()).optional(),
});
const cell = z.tuple([z.number(), z.number(), z.number()]);
const traced = {
  /** Ids of the plan's marks, `index` the place in them; `bracket:n` is the plan's bracket n. */
  marks: z.array(z.string()), index: z.number().nullable(),
  /** The levels compared, for a comparison within the group `at`. */
  groups: z.array(z.string().nullable()), at: z.union([z.string(), z.number()]).nullable(),
  n: z.array(z.number().nullable()),
  /** The cells behind it: source, column, first and last row. */
  cells: z.array(z.tuple([z.number(), z.number(), z.number(), z.number()])),
};
const ends = { lower: z.number().nullable(), upper: z.number().nullable() };
/** Where a chart's numbers come from. */
export const chartTraceSchema = z.object({
  /** By observation: source, row and column of its value. Row 0 is the header; the column is one of `columns`, those of the grid. */
  columns: z.array(z.string()), cells: z.record(z.string(), cell),
  /** The first of the excluded values, their cells as in `cells`. */
  excludedCells: z.array(z.object({ cell, text: z.string(), reason: z.string() })),
  /** What stands behind each mean, curve and bracket, with the numbers of the stored result. */
  traced: z.array(z.discriminatedUnion("kind", [
    z.object({ kind: z.literal("summary"), ...traced, statistic: z.string(), unit: z.string(), estimate: z.number(), ...ends }),
    z.object({ kind: z.literal("curve"), ...traced, level: z.number(), parameters: z.array(z.object({ name: z.string(), estimate: z.number(), ...ends })) }),
    z.object({ kind: z.literal("comparison"), ...traced, unit: z.string(), statistic: z.string().nullable(), level: z.number().nullish(), estimate: z.number().nullable(), ...ends, p: z.number().nullable(), pText: z.string().nullable() }),
  ])),
});
export type ChartTrace = z.infer<typeof chartTraceSchema>;
export type Traced = ChartTrace["traced"][number];
const drawnChartSchema = chartTraceSchema.extend({
  superseded: z.literal(false), sequence: z.number(),
  /** The comparison is still to come: ask for the results with the same sequence number. */
  pending: z.boolean(),
  plan: renderPlanSchema,
  chart: scientificChartSchema.pick({
    spec: true, chosenStyles: true, resultSha256: true, groups: true, sources: true, observations: true, excluded: true, counts: true, columnNumbers: true,
    analysis: true, normalisation: true, marksFit: true, densityMethods: true, peakFit: true, bins: true, heat: true, offsetCurves: true,
  }).extend(chartDetailsSchema.shape.result.shape),
  notice: researchTableSchema.shape.notice, exclusionNotice: researchTableSchema.shape.exclusionNotice,
  /** Names beside one axis of values that are of quantities with different units. */
  unlike: z.array(z.string()).optional(),
  /** What the settings can name. */
  data: chartDataSchema,
});
export const chartDraftSchema = z.union([
  drawnChartSchema,
  z.object({
    superseded: z.literal(false), sequence: z.number(), refusal: researchTableSchema.shape.refusal.unwrap(),
    /** Null when the table itself could not be read. */
    data: chartDataSchema.nullable(),
  }),
  z.object({ superseded: z.literal(true), sequence: z.number() }),
]);
/** A chart that is not saved. */
export type DrawnChart = z.infer<typeof drawnChartSchema>;
export type ScientificChart = z.infer<typeof scientificChartSchema>;
export type ChartHistory = z.infer<typeof chartHistorySchema>;

/** What a chart was made from, by which it can be made again. */
export type ChartOrigin = { seed: string; sha256: string; revisionId: string };
