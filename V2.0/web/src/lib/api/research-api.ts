import {
  preparationPlanSchema, researchPageSchema, researchPreviewSchema, researchSourcesSchema, researchTableSchema,
  researchViewSchema, savedTableSchema, type PreparationPlan, type TableOptions,
} from "@/domain/research-preparation";
import { request } from "./labviz-api";

const path = (id: string) => `/projects/${encodeURIComponent(id)}/research`;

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
  /** Canonical headers and the plan for a pasted (text) or typed (cells) table. */
  table(id: string, options: TableOptions, source: { text: string } | { cells: string[][] }) {
    return request(path(id) + "/table", researchTableSchema, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...options, ...source }),
    });
  },
  savedTable(id: string, revision: string) {
    return request(path(id) + "/table?" + new URLSearchParams({ revision }).toString(), savedTableSchema);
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
