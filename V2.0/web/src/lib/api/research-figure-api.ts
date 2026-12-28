import { z } from "zod";
import { figureBoardSpecSchema, type FigureBoardSpec } from "@/domain/figure-board-spec";
import { preflightReportSchema } from "@/domain/preflight-report";
import {
  figureDraftSchema, figureInteractionSchema, figureMoveSchema, figureSourceSchema, figureBoardSchema, figureBoardHistorySchema, storedSpec, type Distance, type FigurePart,
} from "@/domain/research-figure-board";
import { figureSpecSchema, type FigureSpec } from "@/domain/figure-spec";
import { researchTableSchema } from "@/domain/research-preparation";
import { renderPlanSchema } from "@/domain/render-plan";
import { cancelResponseSchema } from "@/domain/api-contract";
import { request, requestBlob } from "./labviz-api";
import type { CountChartInput, SurvivalChartInput } from "./research-api";

const path = (id: string) => `/projects/${encodeURIComponent(id)}/research/figure-boards`;

const figureRedrawSchema = z.object({
  figure: storedSpec, charts: z.record(z.string(), z.string()), redrawn: z.array(z.string()),
  kept: z.array(z.object({ panels: z.array(z.string()), title: z.string(), refusal: researchTableSchema.shape.refusal, redrawable: z.boolean() })),
});
export type FigureRedraw = z.infer<typeof figureRedrawSchema>;

export const researchFigureApi = {
  preflight(id: string, board: string, signal?: AbortSignal) {
    return request(`${path(id)}/${encodeURIComponent(board)}/preflight`, preflightReportSchema, { signal });
  },
  sources(id: string) { return request(`/projects/${encodeURIComponent(id)}/research/figure-sources`, figureSourceSchema); },
  capture(id: string, panel: number, sampleField: string) { return request(`/projects/${encodeURIComponent(id)}/research/figure-sources?panel=${panel}${sampleField ? `&sampleField=${encodeURIComponent(sampleField)}` : ""}`, z.object({ id: z.string() }), { method: "POST" }); },
  /** Copies a chart of another project into this one, for its figures. */
  bring(id: string, from: string, chartId: string) {
    return request(`/projects/${encodeURIComponent(id)}/research/figure-sources/project`, z.object({ id: z.string() }), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ projectId: from, chartId }),
    });
  },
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
  /** The figure with its charts drawn on the applied data, not saved; `kept` are the panels that stay as they are. */
  redraw(id: string, figure: FigureBoardSpec | FigureSpec, revisionId: string) {
    return request(`/projects/${encodeURIComponent(id)}/research/figure-redraws`, figureRedrawSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ figure, revisionId }),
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
