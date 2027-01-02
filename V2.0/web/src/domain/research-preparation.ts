import { z } from "zod";
import { layerKinds } from "@/domain/capabilities";
import generatedPlan from "../../../contracts/preparation-plan-v1.schema.json";

const layerKindSchema = z.enum(layerKinds);
export const preparationPlanSchema = z.fromJSONSchema(
  generatedPlan as Parameters<typeof z.fromJSONSchema>[0],
);
/** What a row directly below the names of a table is. */
export const labelRoles = ["unit", "comment", "data"] as const;
const labelRoleSchema = z.enum(labelRoles);
export type LabelRole = z.infer<typeof labelRoleSchema>;
/** The version of a linked workbook that data were read from; a text file has no sheet. */
export const workbookOriginSchema = z.object({
  file: z.string(), sheet: z.string().nullable(), headerRow: z.number(), sha256: z.string(),
  // Cells were changed in LabViz since.
  edited: z.boolean().optional(),
  // Its names and the rows below them, and how the user has said they are read.
  labels: z.object({ rows: z.array(z.array(z.string())), roles: z.array(labelRoleSchema), names: z.array(z.string()) }).optional(),
});
export type WorkbookOrigin = z.infer<typeof workbookOriginSchema>;
export type PreparationPlan = {
  schemaVersion?: 1;
  mapping: Record<string, string | null>;
  steps: Record<string, unknown>[];
  exclusions: { observationId: string; reason: string }[];
  analysisUnit: "experimental_unit" | "sample" | "observation";
  validatePairs: boolean;
  pairTimes: string[];
  workbook?: WorkbookOrigin;
  /** Every observation without a value, or without the X it is mapped to, is left out for this reason. */
  missingReason?: string;
  /** How dates such as 03/04/2026 are read in the files. */
  dateOrder?: DateOrder;
  /** Rows that look like units or comments, and that the user has said are data. */
  dataRows?: string[][];
};
/** The unit the API stores when nobody named one. */
export const unspecifiedUnit = "unspecified";
/** A unit as it is shown: nothing when nobody named one. */
export const shownUnit = (unit: string | null | undefined) => (unit && unit !== unspecifiedUnit ? unit : "");
const source = z.object({ id: z.string(), name: z.string(), sha256: z.string(), bytes: z.number() });
const summary = z.object({
  independentUnits: z.number().nullable(), knownIndependentUnits: z.number(),
  samples: z.number(), observations: z.number(), states: z.record(z.string(), z.number()),
  excluded: z.number(), includedObserved: z.number(), unknownIdentity: z.number(),
  analysisUnit: z.string(), withheldReasons: z.array(z.string()),
  mean: z.number().nullable(), analysisN: z.number().nullable(),
  pairDeltas: z.array(z.number()), pairDirection: z.array(z.string()),
});
const observation = z.object({
  id: z.string(), sampleLabel: z.string().nullable(), experimentalUnit: z.string().nullable(),
  group: z.string().nullable(), time: z.string().nullable(), batch: z.string().nullable(),
  // A revision has them only when it maps factor B or x.
  factorB: z.string().nullable().optional(), xValue: z.number().nullable().optional(),
  technicalRepeat: z.number().nullable(), unit: z.string(), state: z.string(),
  value: z.number().nullable(), limit: z.number().nullable(), reportedText: z.string(), reportedUnit: z.string(),
  role: z.string(), notes: z.string().nullable(), recordLink: z.string().nullable(),
  exclusionReason: z.string().nullable(),
  lineage: z.array(z.object({ sourceId: z.string(), row: z.number(), column: z.string(), sheet: z.string().nullish() })),
});
export const researchDataSchema = z.object({
  schemaVersion: z.literal(1), revisionId: z.string().nullable(), supported: z.literal(true),
  sources: z.array(source), columns: z.array(z.string()), summary,
  plan: preparationPlanSchema,
  samples: z.array(z.object({ id: z.string(), label: z.string(),
    experimentalUnit: z.string().nullable(), parentSample: z.string().nullable(), group: z.string().nullable(),
    factorB: z.string().nullable().optional() })),
  observations: z.array(observation),
  history: z.array(z.object({ inputRows: z.number(), outputRows: z.number(),
    algorithmVersion: z.string(), step: z.record(z.string(), z.unknown()) })),
  // Absent for numbers.
  xKind: z.literal("date").optional(),
  // Every label, not only those of the rows shown; a revision applied by V2.5 has none stored.
  groups: z.array(z.string()).optional(), levels: z.array(z.string()).optional(), times: z.array(z.string()).optional(),
  displayedObservations: z.number(), displayedSamples: z.number(), previewSampled: z.boolean(),
});
export const researchViewSchema = z.object({
  schemaVersion: z.literal(1), supported: z.boolean(), revisionId: z.string().nullable(),
  canUndo: z.boolean(), canRedo: z.boolean(), data: researchDataSchema.nullable(),
  // The counts and the survival table kept beside the measurements. Where one still is the
  // current revision, as 2.6 saved it, the measurements are an earlier one.
  tables: z.array(z.object({ tableType: z.enum(["contingency", "survival"]), revisionId: z.string() })).optional(),
  // The kinds of tables beside them that only a later version can open; absent when none.
  laterTables: z.number().optional(),
  measurementsId: z.string().nullable().optional(),
  // What the project is called since this answer, where it had no name of its own.
  title: z.string().optional(),
});
export const researchPreviewSchema = z.object({
  token: z.string(), expectedRevision: z.string().nullable(), data: researchDataSchema,
});
export const researchSourcesSchema = z.object({
  columns: z.array(z.string()), sources: z.array(source), rows: z.number(),
  // Which columns seem to be what, and the first chart of them; null where nothing says so.
  proposal: z.object({ value: z.string(), kind: layerKindSchema, group: z.string().optional(), x: z.string().optional() }).nullable(),
  // The files with rows below their names that may be units or comments; one alone comes with its cells, to be read as a table.
  labelled: z.array(z.object({ file: z.string(), rows: z.array(z.array(z.string())) })).optional(),
  cells: z.array(z.array(z.string())).optional(),
});
export type ResearchView = z.infer<typeof researchViewSchema>;
export type ResearchPreview = z.infer<typeof researchPreviewSchema>;


export const emptyPlan: PreparationPlan = {
  mapping: { value: "", defaultUnit: "unspecified" }, steps: [], exclusions: [],
  analysisUnit: "observation", validatePairs: false, pairTimes: [],
};
/** Where a table starts: its cells are independent units until the user says otherwise. */
export const tablePlan: PreparationPlan = { ...emptyPlan, analysisUnit: "experimental_unit" };
/** Whether a step reads the grid, which is shown as the table and not as a step. */
export const isGridStep = (step: Record<string, unknown>) => step.kind === "table_to_long" || step.kind === "chart_table";

export const researchPageSchema = z.object({
  kind: z.enum(["observations", "samples"]), offset: z.number(), total: z.number(),
  observations: researchDataSchema.shape.observations,
  samples: researchDataSchema.shape.samples,
});
export type ResearchPage = z.infer<typeof researchPageSchema>;

export const tableTypes = ["column", "grouped", "xy", "contingency", "survival"] as const;
export const tableReplicates = ["experimental_units", "technical_repeats", "repeated_units", "paired_rows", "mean_sd", "mean_sem", "mean_ci95"] as const;
export type TableType = (typeof tableTypes)[number];
export type TableReplicates = (typeof tableReplicates)[number];
/** How a pasted grid seems to be meant, and its first chart; a table of counts or times has its own. */
export const tableProposalSchema = z.object({ tableType: z.enum(tableTypes), kind: layerKindSchema.nullable(), replicates: z.enum(tableReplicates).optional(),
  /** A name and a value in each row and nothing else: parted into its groups, the table loses nothing. */
  long: z.object({ group: z.string(), value: z.string() }).optional(),
  /** The names above the columns where they only number the repeats of a series: one name for each series. */
  header: z.array(z.string()).optional(),
  /**
   * What the rows below the names seem to be, the first row of data last and null where only the user knows it, and the columns of each group under
   * the names in `header`. The user confirms or corrects it. `clear` is false where every column got a name of its own.
   */
  labels: z.object({ roles: z.array(labelRoleSchema.nullable()), groups: z.array(z.object({ label: z.string(), columns: z.array(z.number()) })), clear: z.boolean(),
    // What all columns of values hold, for the title of their axis.
    measure: z.string().optional(), refusal: z.object({ code: z.string(), message: z.string(), params: z.record(z.string(), z.union([z.string(), z.number()])) }).nullable() }).optional(),
  /** One reading in each row, with its subject and time: read as a file, whose columns have roles. */
  records: z.literal(true).optional() });
export type TableProposal = z.infer<typeof tableProposalSchema>;
export type LabelledTable = TableProposal & { header: string[]; labels: NonNullable<TableProposal["labels"]> };
/** A table with rows below its names that may be units or comments, and how the server reads it. */
export type LabelQuestion = { cells: string[][]; found: LabelledTable };
export const VALUE_TITLE_LENGTH = 160;
/** What an error beside a mean can be; also the readings of a table of means. */
export const errorKinds = ["mean_sd", "mean_sem", "mean_ci95"] as const;
export type TableOptions = { tableType: TableType; replicates: TableReplicates; unit: string; xUnit: string };
/** What replicates mean in a table of this type: a column table has no rows to follow a unit over, the others no pairs. */
export const fitsReplicates = (tableType: TableType, replicates: TableReplicates | "") => replicates !== (tableType === "column" ? "repeated_units" : "paired_rows");
/** The name the API gives a pasted table's source. */
export const PASTED_TABLE = "pasted-table.tsv";
/** The Prism file and data table a table came from, while its cells are as they were opened. */
const originSchema = z.object({ file: z.string(), table: z.string() });
export type PrismOrigin = z.infer<typeof originSchema>;
/** A value left out by hand, at the cell of the table it is in; row 0 is the header. */
const excludedCellSchema = z.object({ row: z.number(), column: z.number(), reason: z.string() });
export type ExcludedCell = z.infer<typeof excludedCellSchema>;
/** What the API reads beside the cells of a table. */
export type TableInput = TableOptions & {
  rowHeader: string; struck?: number[][]; struckReason?: string; excluded?: ExcludedCell[]; origin?: PrismOrigin;
  workbook?: WorkbookOrigin;
  /** Rows that look like units or comments, and that the user has said are data. */
  dataRows?: string[][];
  /** Asks for the cells without currency, percent and thousands, their numbers having this decimal sign. */
  decimalSign?: DecimalSign;
  /** Asks for the cells with those that hold a word for "no value" emptied. */
  clearWords?: boolean;
  /** Asks for the dates in X with their year first, read in this order of day and month. */
  dateOrder?: DateOrder;
  /** Why a reading without the other one of its pair is left out, in the user's language. */
  unpairedReason?: string;
  /** Asks for a long table as one column per group: the headers of its groups and its values. */
  long?: LongColumns;
};
export type DecimalSign = "." | ",";
/** Which of day and month comes first where a date ends with its year. */
export type DateOrder = "dmy" | "mdy";
export type LongColumns = { group: string; value: string };

/** A source cell by name. A Prism table names its rows without the header, which is row 1 here. */
export const sourceCell = (cell: { row: number; column: string; sheet?: string | null }, source: string) =>
  cell.sheet ? `${cell.sheet}: ${cell.row - 1}, ${cell.column}` : `${source}: ${cell.row}, ${cell.column}`;
const tableSourceSchema = z.object({ name: z.string(), text: z.string(), plan: preparationPlanSchema });
export const researchTableSchema = z.object({
  cells: z.array(z.array(z.string())),
  // Where the marks of a long table stand once it has a column per group.
  marks: z.object({ excluded: z.array(excludedCellSchema), struck: z.array(z.array(z.number())) }).optional(),
  notice: z.literal("numericHeader").optional(),
  // The units that every value had as a percent sign, once the signs were taken away.
  percent: z.array(z.enum(["unit", "xUnit"])).optional(),
  // The excluded cells that hold no measurement.
  exclusionNotice: z.object({ code: z.literal("exclusions-unplaced"), cells: z.array(z.tuple([z.number(), z.number()])) }).optional(),
  source: tableSourceSchema.optional(),
  table: z.union([
    tableSourceSchema,
    z.object({ groups: z.array(z.string()), outcomes: z.array(z.string()), counts: z.array(z.array(z.number().int())) }),
    z.object({ rows: z.array(z.tuple([z.number().nonnegative(), z.union([z.literal(0), z.literal(1)]), z.string()])) }),
  ]).nullable(),
  refusal: z.object({ code: z.string(), message: z.string(), params: z.record(z.string(), z.union([z.string(), z.number()])) }).nullable(),
});
export const prismFileSchema = z.object({
  file: z.string(),
  tables: z.array(z.object({
    name: z.string(), tableType: z.enum(tableTypes).nullable(), cells: z.array(z.array(z.string())),
    struck: z.array(z.tuple([z.number(), z.number()])), notes: z.array(z.enum(["rowTitles", "xDates", "xError"])),
    refusal: researchTableSchema.shape.refusal,
  })),
});
/**
 * One sheet of an Excel workbook as TSV text; no sheet, or no row of the column names, when the
 * user has to choose. `top` holds the first rows with values to choose that row from.
 */
export const workbookSchema = z.object({
  file: z.string(), sheets: z.array(z.string()), sheet: z.string().nullable(), text: z.string(),
  headerRow: z.number().nullable().optional(),
  top: z.array(z.object({ row: z.number(), cells: z.array(z.string()) })).optional(),
  // The first few merged ranges and runs of hidden rows inside the table, and how many there are.
  merged: z.object({ ranges: z.array(z.string()), count: z.number() }).optional(),
  hidden: z.object({ runs: z.array(z.tuple([z.number(), z.number()])), count: z.number(), more: z.boolean() }).optional(),
});
export type Workbook = z.infer<typeof workbookSchema>;
export type PrismFile = z.infer<typeof prismFileSchema>;
export type PrismTable = PrismFile["tables"][number];
export const savedTableSchema = z.object({
  table: z.object({
    tableType: z.enum(tableTypes), replicates: z.enum(tableReplicates), unit: z.string(), xUnit: z.string(),
    batchLabel: z.string(), cells: z.array(z.array(z.string())), origin: originSchema.optional(),
    workbook: workbookOriginSchema.optional(), dataRows: z.array(z.array(z.string())).optional(),
    struck: z.array(z.tuple([z.number(), z.number()])).optional(), struckReason: z.string().optional(),
    excluded: z.array(excludedCellSchema).optional(),
  }).nullable(),
});
export type ResearchTable = z.infer<typeof researchTableSchema>;

/** The curves a fit draws, counted as the API groups them: observations without a group are one more curve. */
export function fittedGroupCount(observations: readonly { group: string | null; exclusionReason: string | null }[]) {
  return new Set(observations.filter((row) => row.exclusionReason === null).map((row) => row.group)).size;
}
