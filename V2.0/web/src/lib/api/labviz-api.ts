import { z, type ZodType } from "zod";

import {
  authStateSchema,
  cancelResponseSchema,
  chartAnalysisSchema,
  cleaningDecisionsResponseSchema,
  dataPreviewSchema,
  exampleProjectListSchema,
  exportJobSchema,
  figureSnapshotListSchema,
  processingJobSchema,
  projectFileLeftOutSchema,
  projectListSchema,
  projectDescriptionResponseSchema,
  projectDescriptionTextSchema,
  projectSessionSchema,
  projectWorkspaceSchema,
  qualityReportSchema,
  requestEmailCodeResponseSchema,
  sampleCatalogSchema,
  savedChartResponseSchema,
  shareLinkSchema,
  sharedChartSchema,
  verifyEmailCodeResponseSchema,
  type ExportJob,
  type CleaningDecision,
  type ProcessingJob,
  type ProjectFileLeftOut,
  type ProjectSession,
  type SampleCatalog,
  type SharedChart,
} from "@/domain/api-contract";
import type { ChartSpec } from "@/domain/chart-spec";
import type { TableInput } from "@/domain/research-preparation";
import { noteProblem, problemSchema } from "@/lib/problem-log";

const API_BASE = (
  process.env.NEXT_PUBLIC_LABVIZ_API_URL ?? "/api/v1"
).replace(/\/$/, "");
const emptyResponseSchema = z.null();
const diagnosticsSchema = z.object({ system: z.string(), problems: z.array(problemSchema) });
let localBootstrap: Promise<void> | null = null;

function ensureLocalSession(): Promise<void> {
  if (typeof window === "undefined") return Promise.resolve();
  const prefix = "#labviz-access=";
  if (window.location.hash.startsWith(prefix)) {
    const key = decodeURIComponent(window.location.hash.slice(prefix.length));
    // The router keeps its own state here: without it the way back to this page shows nothing.
    window.history.replaceState(window.history.state, "", window.location.pathname + window.location.search);
    localBootstrap = fetch(`${API_BASE}/local/session`, {
      method: "POST",
      credentials: "include",
      headers: { "X-LabViz-Local-Key": key },
    }).then(async (response) => {
      // Drain the response so the bootstrap request releases its network resources.
      await response.arrayBuffer();
      if (!response.ok) {
        throw new LabVizApiError("The local launcher could not unlock this session.", response.status, "local-access-denied");
      }
    });
  }
  return localBootstrap ?? Promise.resolve();
}

export class LabVizApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code = "api-error",
    readonly params: Record<string, string | number> = {},
  ) {
    super(message);
    this.name = "LabVizApiError";
  }
}

/** What asking again cannot change: a refusal, answered as one or, for settings no chart can have, as a 422. */
export const isRefusal = (error: unknown) => !(error instanceof Error) || (error instanceof LabVizApiError && error.status === 422);

async function fetchResponse(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;

  try {
    await ensureLocalSession();
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      credentials: "include",
      headers: {
        Accept: "application/json",
        ...init?.headers,
      },
    });
  } catch (error) {
    if (error instanceof LabVizApiError) throw error;
    if (!init?.signal?.aborted) noteProblem("network-unavailable");
    throw new LabVizApiError(
      "The LabViz processing API could not be reached. Your source file was not changed.",
      0,
      "network-unavailable",
    );
  }

  if (!response.ok) {
    const body = await jsonBody(response);
    const message =
      typeof body?.message === "string"
        ? body.message
        : "The LabViz API could not complete this request.";
    const code = typeof body?.code === "string" ? body.code : "api-error";
    throw new LabVizApiError(message, response.status, code, body?.params ?? {});
  }
  return response;
}

function jsonBody(response: Response) {
  return response.headers.get("content-type")?.includes("application/json") ? response.json() : null;
}

export async function requestBlob(path: string, init?: RequestInit): Promise<Blob> {
  return (await fetchResponse(path, init)).blob();
}

export async function request<T>(path: string, schema: ZodType<T>, init?: RequestInit): Promise<T> {
  const response = await fetchResponse(path, init);
  const body = await jsonBody(response);

  const parsed = schema.safeParse(body);
  if (!parsed.success) {
    noteProblem("invalid-contract-response");
    throw new LabVizApiError(
      "The API returned data that does not match the LabViz v1 contract.",
      response.status,
      "invalid-contract-response",
    );
  }

  return parsed.data;
}

function startRequest(body: object, idempotencyKey?: string, signal?: AbortSignal): RequestInit {
  return {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(idempotencyKey ? { "Idempotency-Key": idempotencyKey } : {}),
    },
    body: JSON.stringify(body),
    signal,
  };
}

export const labvizApi = {
  cleanedDataUrl(projectId: string) {
    return `${API_BASE}/projects/${encodeURIComponent(projectId)}/exports/cleaned-data.csv`;
  },
  createProject(
    file: File,
    options?: {
      sheetName?: string | null;
      headerRow?: number | null;
      experimentTitle?: string | null;
      runLabel?: string | null;
      replicateId?: string | null;
      batchId?: string | null;
      experimentRunId?: string | null;
      idempotencyKey?: string;
    },
    signal?: AbortSignal,
  ): Promise<ProjectSession> {
    const body = new FormData();
    body.append("file", file);
    if (options?.sheetName) body.append("sheetName", options.sheetName);
    if (options?.headerRow) body.append("headerRow", String(options.headerRow));
    if (options?.experimentTitle) body.append("experimentTitle", options.experimentTitle);
    if (options?.runLabel) body.append("runLabel", options.runLabel);
    if (options?.replicateId) body.append("replicateId", options.replicateId);
    if (options?.batchId) body.append("batchId", options.batchId);
    if (options?.experimentRunId) body.append("experimentRunId", options.experimentRunId);
    return request("/projects", projectSessionSchema, {
      method: "POST",
      body,
      headers: options?.idempotencyKey
        ? { "Idempotency-Key": options.idempotencyKey }
        : undefined,
      signal,
    });
  },

  createSampleProject(signal?: AbortSignal): Promise<ProjectSession> {
    return request("/samples/thermal-response/projects", projectSessionSchema, {
      method: "POST",
      signal,
    });
  },

  listSamples(signal?: AbortSignal): Promise<SampleCatalog> {
    return request("/samples", sampleCatalogSchema, { signal });
  },

  createCatalogSampleProject(slug: string, signal?: AbortSignal): Promise<ProjectSession> {
    return request(`/samples/${encodeURIComponent(slug)}/projects`, projectSessionSchema, {
      method: "POST",
      signal,
    });
  },

  /** A project without a file: the table as typed or pasted, or an empty one to type into. */
  createTableProject(
    input: {
      title?: string;
      locale: "en" | "zh";
      table: (TableInput & { cells: string[][] }) | null;
      batchLabel?: string;
      /** The file the new project opens. */
      fileName?: string;
    },
    idempotencyKey?: string,
    signal?: AbortSignal,
  ): Promise<ProjectSession> {
    return request("/projects/table", projectSessionSchema, startRequest(input, idempotencyKey, signal));
  },

  listExamples(signal?: AbortSignal) {
    return request("/examples", exampleProjectListSchema, { signal });
  },

  createExampleProject(
    slug: string,
    locale: "en" | "zh",
    idempotencyKey?: string,
    signal?: AbortSignal,
  ): Promise<ProjectSession> {
    return request(
      `/examples/${encodeURIComponent(slug)}/projects`,
      projectSessionSchema,
      startRequest({ locale }, idempotencyKey, signal),
    );
  },

  projectFile(projectId: string): Promise<Blob> {
    return requestBlob(`/projects/${encodeURIComponent(projectId)}/file`);
  },

  projectFileLeftOut(projectId: string): Promise<ProjectFileLeftOut> {
    return request(`/projects/${encodeURIComponent(projectId)}/file/left-out`, projectFileLeftOutSchema);
  },

  openProjectFile(file: File, signal?: AbortSignal): Promise<ProjectSession> {
    const body = new FormData();
    body.append("file", file, file.name);
    return request("/projects/file", projectSessionSchema, { method: "POST", body, signal });
  },

  getProject(projectId: string, signal?: AbortSignal): Promise<ProjectSession> {
    return request(`/projects/${encodeURIComponent(projectId)}`, projectSessionSchema, {
      signal,
    });
  },

  getProjectWorkspace(projectId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/workspace`,
      projectWorkspaceSchema,
      { signal },
    );
  },

  getJob(jobId: string, signal?: AbortSignal): Promise<ProcessingJob> {
    return request(`/jobs/${encodeURIComponent(jobId)}`, processingJobSchema, {
      signal,
    });
  },

  getPreview(projectId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/preview`,
      dataPreviewSchema,
      { signal },
    );
  },

  getQuality(projectId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/quality`,
      qualityReportSchema,
      { signal },
    );
  },

  applyQualityRules(
    projectId: string,
    ranges: Array<{ field: string; minimum: number | null; maximum: number | null }>,
    signal?: AbortSignal,
  ) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/quality-rules`,
      qualityReportSchema,
      {
        method: "PUT",
        body: JSON.stringify({ ranges }),
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  listProjects(signal?: AbortSignal) {
    return request("/projects", projectListSchema, { signal });
  },

  getSharedChart(token: string, signal?: AbortSignal): Promise<SharedChart> {
    return request(`/shares/${encodeURIComponent(token)}`, sharedChartSchema, {
      signal,
    });
  },

  requestEmailCode(email: string, signal?: AbortSignal) {
    return request("/auth/email-code", requestEmailCodeResponseSchema, {
      method: "POST",
      body: JSON.stringify({ email }),
      headers: { "Content-Type": "application/json" },
      signal,
    });
  },

  verifyEmailCode(
    challengeId: string,
    code: string,
    signal?: AbortSignal,
  ) {
    return request("/auth/email-code/verify", verifyEmailCodeResponseSchema, {
      method: "POST",
      body: JSON.stringify({ challengeId, code }),
      headers: { "Content-Type": "application/json" },
      signal,
    });
  },

  getAuthState(signal?: AbortSignal) {
    return request("/auth/me", authStateSchema, { signal });
  },

  /** For a problem report: the version of Windows, and the codes and places of the last failures. */
  getDiagnostics(signal?: AbortSignal) {
    return request("/diagnostics", diagnosticsSchema, { signal });
  },

  logout(signal?: AbortSignal) {
    return request("/auth/logout", authStateSchema, {
      method: "POST",
      signal,
    });
  },

  saveProject(projectId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/save`,
      projectSessionSchema,
      { method: "POST", signal },
    );
  },

  /** Only a project without a file has a name of its own. */
  renameProject(projectId: string, title: string): Promise<ProjectSession> {
    return request(`/projects/${encodeURIComponent(projectId)}/title`, projectSessionSchema, {
      method: "PATCH",
      body: JSON.stringify({ title }),
      headers: { "Content-Type": "application/json" },
    });
  },

  updateProjectDescription(
    projectId: string,
    description: string,
    expectedRevisionId: string,
    signal?: AbortSignal,
  ) {
    const validatedDescription = projectDescriptionTextSchema.parse(description);
    return request(
      `/projects/${encodeURIComponent(projectId)}/description`,
      projectDescriptionResponseSchema,
      {
        method: "PATCH",
        body: JSON.stringify({
          description: validatedDescription,
          expectedRevisionId,
        }),
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  duplicateProject(projectId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/duplicate`,
      projectSessionSchema,
      { method: "POST", signal },
    );
  },

  listDeletedProjects(signal?: AbortSignal) {
    return request("/recovery/projects", projectListSchema, { signal });
  },

  restoreProject(projectId: string) {
    return request(`/projects/${encodeURIComponent(projectId)}/restore`, projectSessionSchema, { method: "POST" });
  },

  /** Removes a deleted project for good. */
  purgeProject(projectId: string) {
    return request(`/recovery/projects/${encodeURIComponent(projectId)}`, emptyResponseSchema, { method: "DELETE" });
  },

  deleteProject(projectId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}`,
      emptyResponseSchema,
      { method: "DELETE", signal },
    );
  },

  listFigureSnapshots(projectId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/figures`,
      figureSnapshotListSchema,
      { signal },
    );
  },

  deleteFigureSnapshot(projectId: string, snapshotId: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/figures/${encodeURIComponent(snapshotId)}`,
      emptyResponseSchema,
      { method: "DELETE", signal },
    );
  },

  analyzeChart(projectId: string, chart: ChartSpec, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/chart-analysis`,
      chartAnalysisSchema,
      {
        method: "POST",
        body: JSON.stringify({ chart }),
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  cancelExport(projectId: string, operationId: string) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/exports/operations/${encodeURIComponent(operationId)}/cancel`,
      cancelResponseSchema,
      { method: "POST" },
    );
  },

  requestTiff(projectId: string, chart: ChartSpec, dpi: number, operationId?: string) {
    return requestBlob(`/projects/${encodeURIComponent(projectId)}/exports/tiff?dpi=${dpi}`, {
      method: "POST", body: JSON.stringify({ chart }),
      headers: {
        "Content-Type": "application/json",
        ...(operationId && { "X-Export-Operation": operationId }),
      },
    });
  },

  requestExport(
    projectId: string,
    chart: ChartSpec,
    signal?: AbortSignal,
    operationId?: string,
  ): Promise<ExportJob> {
    return request(
      `/projects/${encodeURIComponent(projectId)}/exports`,
      exportJobSchema,
      {
        method: "POST",
        body: JSON.stringify({ chart }),
        headers: {
          "Content-Type": "application/json",
          ...(operationId && { "X-Export-Operation": operationId }),
        },
        signal,
      },
    );
  },

  saveCleaningDecisions(
    projectId: string,
    decisions: CleaningDecision[],
    signal?: AbortSignal,
  ) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/cleaning-decisions`,
      cleaningDecisionsResponseSchema,
      {
        method: "PATCH",
        body: JSON.stringify({ decisions }),
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  saveChart(projectId: string, chart: ChartSpec, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/chart`,
      savedChartResponseSchema,
      {
        method: "PUT",
        body: JSON.stringify({ chart }),
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  createShareLink(
    projectId: string,
    downloadsEnabled: boolean,
    signal?: AbortSignal,
  ) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/shares`,
      shareLinkSchema,
      {
        method: "POST",
        body: JSON.stringify({ downloadsEnabled }),
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  updateShareLink(
    projectId: string,
    token: string,
    downloadsEnabled: boolean,
    signal?: AbortSignal,
  ) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/shares/${encodeURIComponent(token)}`,
      shareLinkSchema,
      {
        method: "PATCH",
        body: JSON.stringify({ downloadsEnabled }),
        headers: { "Content-Type": "application/json" },
        signal,
      },
    );
  },

  revokeShareLink(projectId: string, token: string, signal?: AbortSignal) {
    return request(
      `/projects/${encodeURIComponent(projectId)}/shares/${encodeURIComponent(token)}`,
      emptyResponseSchema,
      { method: "DELETE", signal },
    );
  },
};
