import { z } from "zod";
import { preflightReportSchema } from "@/domain/preflight-report";
import { renderPlanSchema } from "@/domain/render-plan";
import {
  preparationPlanSchema, prismFileSchema, researchPageSchema, researchPreviewSchema, researchSourcesSchema, researchTableSchema, tableProposalSchema,
  researchViewSchema, savedTableSchema, workbookOriginSchema, workbookSchema, type LabelRole, type PreparationPlan, type TableInput,
} from "@/domain/research-preparation";
import type { NewChartSpec } from "@/domain/research-charts";
import { request, requestBlob } from "./labviz-api";
import { differenceSchema } from "./research-reuse-api";

const path = (id: string) => `/projects/${encodeURIComponent(id)}/research`;
const countChartSchema = z.object({
  plan: renderPlanSchema,
  analysis: z.union([
    z.object({
      method: z.literal("chi_square").optional(),
      statistic: z.object({ value: z.number() }), df: z.number(), p: z.number(), yatesApplied: z.boolean(),
      minExpectedCount: z.number().optional(), lowExpectedCounts: z.boolean().optional(),
    }),
    z.object({
      method: z.literal("fisher_exact"), statistic: z.null(), df: z.null(), p: z.number(), exact: z.literal(true),
    }),
  ]),
});
export const countChartStyles = ["stacked", "percent_stacked"] as const;
export type CountChartStyle = (typeof countChartStyles)[number];
export type CountChartInput = {
  cells: string[][]; style: CountChartStyle;
  /** A bar for each row of the table instead of each column. */
  bars?: "rows";
  locale: "en" | "zh"; method?: "chi_square" | "fisher_exact"; struck?: number[][];
};
export type CountChart = z.infer<typeof countChartSchema>;
const survivalChartSchema = z.object({
  plan: renderPlanSchema,
  analysis: z.object({
    confidence: z.number(),
    curves: z.array(z.object({
      group: z.string(),
      median: z.object({ value: z.number().nullable(), lower: z.number().nullable(), upper: z.number().nullable() }),
    })),
  }).optional(),
  logRank: z.object({ statistic: z.object({ value: z.number() }), df: z.number(), p: z.number(), pText: z.string() }).nullable(),
  logRankRefusal: researchTableSchema.shape.refusal.unwrap().optional(),
});
export type SurvivalChartInput = { cells: string[][]; confidenceBand: boolean; locale: "en" | "zh"; timeUnit?: string; struck?: number[][] };
export type SurvivalChart = z.infer<typeof survivalChartSchema>;
const listed = <T extends z.ZodType>(item: T) => z.object({ total: z.number(), items: z.array(item) });
const refusalSchema = researchTableSchema.shape.refusal;
/** A cell as the user finds it in the workbook, and as the grid counts it. */
const cellSchema = z.object({ row: z.number(), column: z.number(), line: z.number(), name: z.string(), value: z.string() });
const reasonedSchema = cellSchema.extend({ reason: z.string() });
const lineSchema = z.object({ line: z.number(), cells: z.array(z.string()), more: z.boolean() });
const groupsSchema = z.record(z.string(), z.string());
/** What a version of a workbook changes in the data, and what takes their place when it is taken over. */
const workbookComparisonSchema = z.object({
  workbook: workbookOriginSchema, marks: workbookSchema.pick({ merged: true, hidden: true }),
  first: z.boolean(), same: z.boolean(),
  changes: z.object({
    cells: listed(z.object({ line: z.number(), column: z.string(), before: z.string(), after: z.string(), excluded: z.boolean() })),
    added: listed(lineSchema), inserted: listed(lineSchema), removed: listed(lineSchema),
    reordered: z.object({ by: z.string().nullable(), descending: z.boolean() }).nullable(),
    renamed: z.array(z.object({ before: z.string(), after: z.string() })),
    columnsAdded: z.array(z.string()), columnsRemoved: z.array(z.string()), columnsMoved: z.boolean(),
    matchedBy: z.array(z.string()).nullable(), unclear: listed(z.number()),
  }).nullable(),
  exclusions: z.object({ kept: z.number(), placed: z.number(), ended: z.number(), gone: listed(reasonedSchema) }).nullable(),
  questions: z.array(reasonedSchema.extend({ options: z.array(cellSchema) })),
  data: z.object({
    mapping: z.record(z.string(), z.string().nullable()), groups: z.array(z.string()), levels: z.array(z.string()), times: z.array(z.string()).optional(),
  }).nullable(),
  result: z.object({ difference: differenceSchema.nullable(), refusal: refusalSchema }).nullable(),
  next: z.union([
    z.object({
      cells: z.array(z.array(z.string())), excluded: z.array(z.object({ row: z.number(), column: z.number(), reason: z.string() })),
      struck: z.array(z.tuple([z.number(), z.number()])), steps: z.array(z.record(z.string(), z.unknown())), groups: groupsSchema,
    }),
    z.object({ name: z.string(), text: z.string(), plan: preparationPlanSchema, groups: groupsSchema }),
  ]),
});
export type WorkbookComparison = z.infer<typeof workbookComparisonSchema>;
/** Where an excluded value is in the new table; null when it is excluded no longer. */
export type ExclusionAnswer = { row: number; column: number; to: { row: number; column: number } | null };
export type WorkbookQuestion = {
  sheet: string | null; headerRow: number; answers: ExclusionAnswer[]; spec?: NewChartSpec; countMethod?: "fisher_exact";
} & ({ table: object } | { plan: PreparationPlan; revisionId: string | null });

const chartRequest = (input: CountChartInput | (SurvivalChartInput & { tableType: "survival" })) => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input),
});

export const researchApi = {
  page(id: string, kind: "observations" | "samples", offset: number, revision: string | null, token?: string) {
    const query = new URLSearchParams({ kind, offset: String(offset), limit: kind === "samples" ? "200" : "100" });
    if (token) query.set("token", token);
    if (revision) query.set("revision", revision);
    return request(path(id) + "/page?" + query.toString(), researchPageSchema);
  },
  get(id: string) { return request(path(id), researchViewSchema); },
  inspect(id: string, files: File[]) {
    const body = new FormData();
    files.forEach((file) => body.append("files", file));
    return request(path(id) + "/inspect", researchSourcesSchema, { method: "POST", body });
  },
  /** How cells that were just pasted seem to be meant; their first rows show it. */
  proposal(id: string, cells: string[][], said: { roles?: (LabelRole | null)[]; names?: string[]; dataRows?: string[][] } = {}) {
    return request(path(id) + "/table/proposal", tableProposalSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cells: cells.slice(0, 5001), ...said }),
    });
  },
  /** Canonical headers and the plan for the cells of the table grid. */
  table(id: string, options: TableInput, cells: string[][]) {
    return request(path(id) + "/table", researchTableSchema, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...options, cells }),
    });
  },
  prism(id: string, file: File) {
    const body = new FormData();
    body.append("file", file);
    return request(path(id) + "/prism", prismFileSchema, { method: "POST", body });
  },
  workbook(id: string, file: File, sheet?: string, headerRow?: number) {
    const body = new FormData();
    body.append("file", file);
    if (sheet !== undefined) body.append("sheet", sheet);
    if (headerRow !== undefined) body.append("headerRow", String(headerRow));
    return request(path(id) + "/workbook", workbookSchema, { method: "POST", body });
  },
  /** What a version of the linked workbook changes; `files` are those chosen and not applied yet. */
  compareWorkbook(id: string, file: File, question: WorkbookQuestion, files: File[], signal?: AbortSignal) {
    const body = new FormData();
    body.append("file", file);
    body.append("request", new File([JSON.stringify(question)], "request.json", { type: "application/json" }));
    files.forEach((item) => body.append("files", item));
    return request(path(id) + "/workbook/compare", workbookComparisonSchema, { method: "POST", body, signal });
  },
  savedTable(id: string, revision: string) {
    return request(path(id) + "/table?" + new URLSearchParams({ revision }).toString(), savedTableSchema);
  },
  countChart(id: string, input: CountChartInput) {
    return request(path(id) + "/table/chart", countChartSchema, chartRequest(input));
  },
  countChartArtifact(id: string, input: CountChartInput, format: "png" | "svg" | "pdf" | "tiff", dpi = 600) {
    const query = "/table/chart?format=" + format + (format === "tiff" ? `&dpi=${dpi}` : "");
    return requestBlob(path(id) + query, chartRequest(input));
  },
  survivalChart(id: string, input: SurvivalChartInput) {
    return request(path(id) + "/table/chart", survivalChartSchema, chartRequest({ ...input, tableType: "survival" }));
  },
  survivalChartArtifact(id: string, input: SurvivalChartInput, format: "png" | "svg" | "pdf" | "tiff", dpi = 600) {
    const query = "/table/chart?format=" + format + (format === "tiff" ? `&dpi=${dpi}` : "");
    return requestBlob(path(id) + query, chartRequest({ ...input, tableType: "survival" }));
  },
  tableChartPreflight(id: string, input: CountChartInput | (SurvivalChartInput & { tableType: "survival" }), signal?: AbortSignal) {
    return request(path(id) + "/table/chart/preflight", preflightReportSchema, { ...chartRequest(input), signal });
  },
  preview(id: string, plan: PreparationPlan, files: File[], revision: string | null, signal?: AbortSignal, batchLabel?: string) {
    preparationPlanSchema.parse(plan);
    const body = new FormData();
    body.append("plan", JSON.stringify(plan));
    if (revision) body.append("expectedRevision", revision);
    if (batchLabel) body.append("batchLabel", batchLabel);
    files.forEach((file) => body.append("files", file));
    return request(path(id) + "/preview", researchPreviewSchema, { method: "POST", body, signal });
  },
  apply(id: string, token: string, revision: string | null) {
    return request(path(id) + "/apply", researchViewSchema, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token, expectedRevision: revision }),
    });
  },
  history(id: string, direction: "undo" | "redo", revision: string) {
    return request(path(id) + "/history", researchViewSchema, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ direction, expectedRevision: revision }),
    });
  },
};
