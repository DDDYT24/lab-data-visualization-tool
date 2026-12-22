import { z } from "zod";
import { renderPlanSchema } from "@/domain/render-plan";
import {
  preparationPlanSchema, prismFileSchema, researchPageSchema, researchPreviewSchema, researchSourcesSchema, researchTableSchema,
  researchViewSchema, savedTableSchema, workbookSchema, type PreparationPlan, type PrismOrigin, type TableOptions,
} from "@/domain/research-preparation";
import { request, requestBlob } from "./labviz-api";
import { preflightReportSchema } from "./research-figure-api";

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
  cells: string[][]; style: CountChartStyle; locale: "en" | "zh"; method?: "chi_square" | "fisher_exact"; struck?: number[][];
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
  logRank: z.object({ statistic: z.object({ value: z.number() }), df: z.number(), p: z.number() }).nullable(),
  logRankRefusal: researchTableSchema.shape.refusal.unwrap().optional(),
});
export type SurvivalChartInput = { cells: string[][]; confidenceBand: boolean; locale: "en" | "zh"; struck?: number[][] };
export type SurvivalChart = z.infer<typeof survivalChartSchema>;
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
  /** Canonical headers and the plan for the cells of the table grid. */
  table(id: string, options: TableOptions & {
    rowHeader: string; struck?: number[][]; struckReason?: string; origin?: PrismOrigin;
  }, cells: string[][]) {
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
