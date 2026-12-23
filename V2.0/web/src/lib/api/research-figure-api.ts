import { z } from "zod";
import {
  figureDraftSchema, figureInteractionSchema, figureMoveSchema, figureSourceSchema, figureBoardSchema, figureBoardHistorySchema, figureBoardSpecSchema, type Distance, type FigureBoardSpec, type FigurePart,
} from "@/domain/research-figure-board";
import { figureSpecSchema, type FigureSpec } from "@/domain/figure-spec";
import { renderPlanSchema } from "@/domain/render-plan";
import { cancelResponseSchema } from "@/domain/api-contract";
import { request, requestBlob } from "./labviz-api";
import type { CountChartInput, SurvivalChartInput } from "./research-api";

const path = (id: string) => `/projects/${encodeURIComponent(id)}/research/figure-boards`;
export const preflightReportSchema = z.object({
  findings: z.array(z.object({
    code: z.string(),
    severity: z.enum(["warning", "note"]),
    panel: z.string().nullable(),
    measured: z.record(z.string(), z.json()),
    zh: z.string(),
    en: z.string(),
  })),
  warningCount: z.number().int().nonnegative(),
  noteCount: z.number().int().nonnegative(),
  widthMm: z.number(),
  heightMm: z.number(),
  unavailablePanels: z.array(z.string()),
});
export type PreflightReport = z.infer<typeof preflightReportSchema>;

export const researchFigureApi = {
  preflight(id: string, board: string, signal?: AbortSignal) {
    return request(`${path(id)}/${encodeURIComponent(board)}/preflight`, preflightReportSchema, { signal });
  },
  sources(id: string) { return request(`/projects/${encodeURIComponent(id)}/research/figure-sources`, figureSourceSchema); },
  capture(id: string, panel: number, sampleField: string) { return request(`/projects/${encodeURIComponent(id)}/research/figure-sources?panel=${panel}${sampleField ? `&sampleField=${encodeURIComponent(sampleField)}` : ""}`, z.object({ id: z.string() }), { method: "POST" }); },
  captureCounts(id: string, input: CountChartInput) {
    return request(`/projects/${encodeURIComponent(id)}/research/figure-sources/counts`, z.object({ id: z.string() }), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input),
    });
  },
  captureSurvival(id: string, input: SurvivalChartInput) {
    return request(`/projects/${encodeURIComponent(id)}/research/figure-sources/survival`, z.object({ id: z.string() }), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...input, tableType: "survival" }),
    });
  },
  tiff(id: string, board: string, dpi: number) {
    return requestBlob(path(id) + `/${encodeURIComponent(board)}/artifact/tiff?download=true&dpi=${dpi}`);
  },
  artifact(id: string, board: string, format: string, download = false, preview = false) { return `/api/v1${path(id)}/${encodeURIComponent(board)}/artifact/${format}?download=${download}&preview=${preview}`; },
  interaction(id: string, board: string, params: URLSearchParams, signal?: AbortSignal) { return request(`${path(id)}/${encodeURIComponent(board)}/interaction?${params}`, figureInteractionSchema, { signal }); },
  panelPlan(id: string, board: string, panel: string) { return request(`${path(id)}/${encodeURIComponent(board)}/plans/${panel}`, renderPlanSchema); },
  list(id: string) { return request(path(id), figureBoardHistorySchema); },
  get(id: string, boardId: string) {
    return request(path(id) + "/" + encodeURIComponent(boardId), figureBoardSchema);
  },
  retry(id: string, boardId: string) {
    return request(`${path(id)}/${encodeURIComponent(boardId)}/retry`, figureBoardSchema, { method: "POST" });
  },
  cancel(id: string, boardId: string) {
    return request(`${path(id)}/${encodeURIComponent(boardId)}/cancel`, cancelResponseSchema, { method: "POST" });
  },
  /** Draw a figure without saving it; `spec` is its JSON. */
  draft(id: string, session: string, sequence: number, spec: string, signal?: AbortSignal) {
    return request(`/projects/${encodeURIComponent(id)}/research/figure-drafts?session=${session}&sequence=${sequence}`, figureDraftSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: spec, signal,
    });
  },
  /** Moves a part of the draft `spec` and draws it there. */
  move(id: string, session: string, sequence: number, spec: string, { kind, panel, index }: FigurePart, by: Distance, signal?: AbortSignal) {
    return request(`/projects/${encodeURIComponent(id)}/research/figure-moves?session=${session}&sequence=${sequence}`, figureMoveSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, signal,
      body: JSON.stringify({ figure: JSON.parse(spec), kind, panel, index, by }),
    });
  },
  save(id: string, spec: FigureBoardSpec | FigureSpec) {
    if (spec.schemaVersion === 1) figureBoardSpecSchema.parse(spec);
    else figureSpecSchema.parse(spec);
    return request(path(id) + "?deferArtifacts=true", figureBoardSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(spec),
    });
  },
};
