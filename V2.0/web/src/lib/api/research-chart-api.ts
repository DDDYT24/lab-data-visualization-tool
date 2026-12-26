import { cancelResponseSchema } from "@/domain/api-contract";
import { preflightReportSchema } from "@/domain/preflight-report";
import { chartDetailsSchema, chartDraftSchema, chartHistorySchema, chartTraceSchema, scientificChartSchema, scientificChartSpecSchema, type NewChartSpec } from "@/domain/research-charts";
import { renderPlanSchema } from "@/domain/render-plan";
import { request, requestBlob } from "./labviz-api";

const path = (projectId: string) => `/projects/${encodeURIComponent(projectId)}/research/charts`;
const draftPath = (projectId: string) => `/projects/${encodeURIComponent(projectId)}/research/chart-drafts`;
export const researchChartApi = {
  list(projectId: string) { return request(path(projectId), chartHistorySchema); },
  get(projectId: string, id: string, offset = 0) {
    return request(path(projectId) + `/${encodeURIComponent(id)}?offset=${offset}`, scientificChartSchema);
  },
  /** The page of source rows that holds this observation. */
  getWithObservation(projectId: string, id: string, observationId: string) {
    return request(path(projectId) + `/${encodeURIComponent(id)}?observation=${encodeURIComponent(observationId)}`, scientificChartSchema);
  },
  plan(projectId: string, id: string) {
    return request(path(projectId) + `/${encodeURIComponent(id)}/plan`, renderPlanSchema);
  },
  /** The cells behind its points and results. */
  trace(projectId: string, id: string) {
    return request(path(projectId) + `/${encodeURIComponent(id)}/trace`, chartTraceSchema);
  },
  details(projectId: string, id: string, signal: AbortSignal) {
    return request(path(projectId) + `/${encodeURIComponent(id)}/artifact/json`, chartDetailsSchema, { signal });
  },
  preflight(projectId: string, id: string, signal?: AbortSignal) {
    return request(path(projectId) + `/${encodeURIComponent(id)}/preflight`, preflightReportSchema, { signal });
  },
  create(projectId: string, revisionId: string, spec: NewChartSpec) {
    scientificChartSpecSchema.parse(spec);
    return request(path(projectId), scientificChartSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ revisionId, spec }),
    });
  },
  /**
   * The chart as saving it now would give it, storing nothing. `plan` answers before a slow
   * comparison; while its answer is `pending`, ask for the `results` with the same sequence number.
   * `input` is a `ChartDraftInput` as JSON.
   */
  draft(projectId: string, session: string, sequence: number, part: "plan" | "results", input: string, signal?: AbortSignal) {
    return request(`${draftPath(projectId)}?session=${session}&sequence=${sequence}&part=${part}`, chartDraftSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: input, signal,
    });
  },
  /** The same drawing for a small picture: `superseded` also when any other work runs on the server or comes. */
  idleDraft(projectId: string, session: string, sequence: number, input: string, signal: AbortSignal) {
    return request(`${draftPath(projectId)}?session=${session}&sequence=${sequence}&part=plan&idle=true`, chartDraftSchema, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: input, signal,
    });
  },
  /** Ends the drafts of an editor up to this one on the server; aborting a request does not. */
  cancelDraft(projectId: string, session: string, sequence: number) {
    return request(`${draftPath(projectId)}/cancel?session=${session}&sequence=${sequence}`, cancelResponseSchema, { method: "POST", keepalive: true });
  },
  /** The PNG saving it now would give, at slide size; `input` as for `draft`. Nothing is stored. */
  draftPicture(projectId: string, session: string, sequence: number, input: string) {
    return requestBlob(`${draftPath(projectId)}/png?session=${session}&sequence=${sequence}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: input,
    });
  },
  /** The stored PNG of a saved chart. */
  picture(projectId: string, id: string) {
    return requestBlob(path(projectId) + `/${encodeURIComponent(id)}/artifact/png`);
  },
  tiff(projectId: string, id: string, dpi: number) {
    return requestBlob(path(projectId) + `/${encodeURIComponent(id)}/artifact/tiff?download=true&dpi=${dpi}`);
  },
  artifact(projectId: string, id: string, format: "svg" | "png" | "pdf" | "json", download = false, preview = false, previewWidth = 960) {
    const base = (process.env.NEXT_PUBLIC_LABVIZ_API_URL ?? "/api/v1").replace(/\/$/, "");
    return base + path(projectId) + `/${encodeURIComponent(id)}/artifact/${format}?download=${download}&preview=${preview}&previewWidth=${previewWidth}`;
  },
};
