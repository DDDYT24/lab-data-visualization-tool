import { afterEach, describe, expect, it, vi } from "vitest";

import { labvizApi } from "./labviz-api";
import { researchApi } from "./research-api";

const readySession = {
  apiVersion: "v1",
  projectId: "project-regression",
  storageMode: "temporary-cloud",
  description: "",
  currentRevisionId: "00000000-0000-4000-8000-000000000001",
  source: {
    name: "experiment.csv",
    size: 1_960_000,
    mediaType: "text/csv",
    sheetName: null,
    headerRow: 1,
  },
  job: {
    apiVersion: "v1",
    id: "job-regression",
    projectId: "project-regression",
    stage: "ready",
    progress: 100,
    message: "Your data is ready to inspect.",
    errorCode: null,
  },
  expiresAt: "2030-01-02T05:04:05Z",
};

function apiResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    headers: { "Content-Type": "application/json" },
    status,
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("LabViz API client contract", () => {
  it("starts a project from a table, from nothing and from an example", async () => {
    const session = (kind: string) => ({
      ...readySession, storageMode: "saved-local",
      source: { ...readySession.source, kind, size: 0, headerRow: null },
    });
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(apiResponse(session("table"), 201))
      .mockResolvedValueOnce(apiResponse(session("table"), 201))
      .mockResolvedValueOnce(apiResponse(session("example"), 201))
      .mockResolvedValueOnce(apiResponse({ code: "table-invalid-number", message: "Row 2" }, 422));
    vi.stubGlobal("fetch", fetchMock);
    const table = {
      tableType: "column", replicates: "experimental_units", unit: "mV", xUnit: "nM", rowHeader: "Row",
      cells: [["A", "B"], ["1", "2"]],
    } as const;
    const input = { ...table, cells: table.cells.map((row) => [...row]) };
    const made = await labvizApi.createTableProject({ title: "Mine", locale: "zh", table: input }, "key-1");
    expect(made.source.kind).toBe("table");
    await labvizApi.createTableProject({ locale: "en", table: null });
    expect((await labvizApi.createExampleProject("six-panels", "en")).source.kind).toBe("example");
    await expect(labvizApi.createTableProject({ locale: "en", table: input }))
      .rejects.toMatchObject({ code: "table-invalid-number", status: 422 });

    const calls = fetchMock.mock.calls.map(([url, init]) => [url, init.method, JSON.parse(init.body)]);
    expect(calls.slice(0, 3)).toEqual([
      ["/api/v1/projects/table", "POST", { title: "Mine", locale: "zh", table: input }],
      ["/api/v1/projects/table", "POST", { locale: "en", table: null }],
      ["/api/v1/examples/six-panels/projects", "POST", { locale: "en" }],
    ]);
    expect(fetchMock.mock.calls[0][1].headers).toMatchObject({ "Idempotency-Key": "key-1" });
    expect(fetchMock.mock.calls[1][1].headers).not.toHaveProperty("Idempotency-Key");
  });

  it("lists the examples and reads projects of both kinds", async () => {
    const example = { slug: "groups", title: { en: "Groups", zh: "分组" }, synthetic: true, view: "analysis" };
    const project = {
      id: "p1", title: "Old", sourceName: "a.csv", chartType: "line", updatedAt: "2026-12-22T00:00:00Z",
      storageMode: "saved-local", thumbnailUrl: null,
    };
    const table = { ...project, id: "p2", sourceKind: "table", chartType: null };
    vi.stubGlobal("fetch", vi.fn()
      .mockResolvedValueOnce(apiResponse({ apiVersion: "v1", examples: [example] }))
      .mockResolvedValueOnce(apiResponse({ apiVersion: "v1", projects: [project, table] }))
      .mockResolvedValueOnce(apiResponse({
        apiVersion: "v1", session: readySession, preview: null, quality: null, decisions: [],
        chart: null, shares: [],
      })));
    expect((await labvizApi.listExamples()).examples).toEqual([example]);
    const { projects } = await labvizApi.listProjects();
    // A project the API sends without a kind has a file.
    expect(projects.map((item) => [item.sourceKind, item.chartType])).toEqual([["file", "line"], ["table", null]]);
    expect((await labvizApi.getProjectWorkspace("p2")).preview).toBeNull();
  });

  it("accepts expected-count diagnostics and Fisher results with no chi-square statistic", async () => {
    const plan = {
      schemaVersion: 1, contract: "render-plan-v1", planHash: "a".repeat(64), panels: [], disclosures: [],
      source: { kind: "contingency", resultSha256: "b".repeat(64), algorithmVersion: "1" },
      geometry: { contract: "chart-render-v2", axis: "nice-1-2-5-v1", jitter: null, density: null,
        histogram: null, quantile: null, decimation: null },
      rendering: { pointRendering: "vector", rasterizePoints: false },
    };
    const input = {
      cells: [["Outcome", "A", "B"], ["Yes", "1", "2"], ["No", "3", "4"]],
      style: "stacked", locale: "en",
    } as const;
    const counts = { ...input, cells: input.cells.map((row) => [...row]) };
    const chi = { method: "chi_square", statistic: { value: 2 }, df: 1, p: 0.157, yatesApplied: true,
      minExpectedCount: 1.2, lowExpectedCounts: true };
    const fisher = { method: "fisher_exact", statistic: null, df: null, p: 1, exact: true };
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(apiResponse({ plan, analysis: chi }))
      .mockResolvedValueOnce(apiResponse({ plan, analysis: fisher }));
    vi.stubGlobal("fetch", fetchMock);
    expect((await researchApi.countChart("project-regression", counts)).analysis).toEqual(chi);
    expect((await researchApi.countChart("project-regression", { ...counts, method: "fisher_exact" })).analysis).toEqual(fisher);
  });

  it("finishes reading the local bootstrap response before requesting project data", async () => {
    vi.resetModules();
    const bootstrap = apiResponse({ unlocked: true });
    const drained = vi.spyOn(bootstrap, "arrayBuffer");
    const location = { hash: "#labviz-access=test-only-key", pathname: "/", search: "" };
    vi.stubGlobal("window", {
      location,
      history: { replaceState: vi.fn(() => { location.hash = ""; }) },
    });
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(bootstrap)
      .mockImplementationOnce(async () => {
        expect(bootstrap.bodyUsed).toBe(true);
        return apiResponse(readySession);
      });
    vi.stubGlobal("fetch", fetchMock);
    const { labvizApi: isolatedApi } = await import("./labviz-api");
    await isolatedApi.getProject("project-regression");
    expect(drained).toHaveBeenCalledOnce();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("parses a ready processing job and keeps cookie credentials enabled", async () => {
    const fetchMock = vi.fn().mockResolvedValue(apiResponse(readySession));
    vi.stubGlobal("fetch", fetchMock);

    const session = await labvizApi.getProject("project-regression");

    expect(session.job).toMatchObject({ stage: "ready", progress: 100 });
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/projects/project-regression",
      expect.objectContaining({ credentials: "include" }),
    );
  });

  it("places a 1.87 MB file in multipart form data without truncation", async () => {
    const fetchMock = vi.fn().mockResolvedValue(apiResponse(readySession));
    vi.stubGlobal("fetch", fetchMock);
    const bytes = new Uint8Array(1_960_000);
    const file = new File([bytes], "experiment.csv", { type: "text/csv" });

    await labvizApi.createProject(file);

    const init = fetchMock.mock.calls[0]?.[1] as RequestInit;
    const uploaded = (init.body as FormData).get("file");
    expect(uploaded).toBeInstanceOf(File);
    expect((uploaded as File).size).toBe(bytes.byteLength);
    expect(init.headers).not.toHaveProperty("Content-Type");
  });

  it("sends an Excel sheet and one-based header row when re-reading a workbook", async () => {
    const fetchMock = vi.fn().mockResolvedValue(apiResponse(readySession));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File([new Uint8Array(512)], "experiment.xlsx");

    await labvizApi.createProject(file, { sheetName: "Measurements", headerRow: 3 });

    const body = fetchMock.mock.calls[0]?.[1]?.body as FormData;
    expect(body.get("sheetName")).toBe("Measurements");
    expect(body.get("headerRow")).toBe("3");
  });

  it("sends physical acquisition metadata with the uploaded file", async () => {
    const fetchMock = vi.fn().mockResolvedValue(apiResponse(readySession));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["time,response\n0,1"], "replicate-1.csv", {
      type: "text/csv",
    });

    await labvizApi.createProject(file, {
      experimentTitle: "Dose response study",
      runLabel: "Acquisition 1",
      replicateId: "R1",
      batchId: "B-2026-09",
      experimentRunId: "00000000-0000-4000-8000-000000000010",
    });

    const body = fetchMock.mock.calls[0]?.[1]?.body as FormData;
    expect(body.get("experimentTitle")).toBe("Dose response study");
    expect(body.get("runLabel")).toBe("Acquisition 1");
    expect(body.get("replicateId")).toBe("R1");
    expect(body.get("batchId")).toBe("B-2026-09");
    expect(body.get("experimentRunId")).toBe(
      "00000000-0000-4000-8000-000000000010",
    );
  });

  it("sends the upload idempotency key without taking over multipart headers", async () => {
    const fetchMock = vi.fn().mockResolvedValue(apiResponse(readySession));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File([new Uint8Array(512)], "experiment.csv", {
      type: "text/csv",
    });

    await labvizApi.createProject(file, { idempotencyKey: "upload-key-1" });

    const init = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect(init.headers).toMatchObject({ "Idempotency-Key": "upload-key-1" });
    expect(init.headers).not.toHaveProperty("Content-Type");
  });

  it("updates a project description with optimistic revision concurrency", async () => {
    const response = {
      apiVersion: "v1",
      projectId: "project-regression",
      description: "A plain-text project description.",
      revisionId: "00000000-0000-4000-8000-000000000002",
      revisionNumber: 2,
      updatedAt: "2030-01-02T05:04:06Z",
    };
    const fetchMock = vi.fn().mockResolvedValue(apiResponse(response));
    vi.stubGlobal("fetch", fetchMock);

    const result = await labvizApi.updateProjectDescription(
      "project-regression",
      response.description,
      readySession.currentRevisionId,
    );

    expect(result).toEqual(response);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/projects/project-regression/description",
      expect.objectContaining({
        body: JSON.stringify({
          description: response.description,
          expectedRevisionId: readySession.currentRevisionId,
        }),
        credentials: "include",
        method: "PATCH",
      }),
    );
  });

  it("reports malformed successful responses as a Contract error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(apiResponse({ projectId: "missing-fields" })),
    );

    await expect(labvizApi.getProject("missing-fields")).rejects.toMatchObject({
      code: "invalid-contract-response",
      status: 200,
    });
  });
});
