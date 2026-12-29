import type { Page, Route } from "@playwright/test";

const UPDATED_AT = "2030-01-02T03:04:05Z";
const PROJECT_ID = "project-e2e";
const JOB_ID = "job-e2e";
const REVISION_1 = "00000000-0000-4000-8000-000000000001";
const REVISION_2 = "00000000-0000-4000-8000-000000000002";
const PNG_DATA_URL =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M/wHwAF/gL+XfW2AAAAAElFTkSuQmCC";
const SVG_DATA_URL =
  "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='1' height='1'/%3E";

const localized = (en: string, zh: string) => ({ en, zh });
const sampleField = (
  name: string,
  kind: "number" | "text",
  role: "x" | "y" | "z" | "series" | "group" | "label" | "error",
) => ({
  name,
  kind,
  role,
  titleEn: name,
  titleZh: name,
});

const projectExamples = [
  ["groups", "analysis", "Three groups and a control test (synthetic example)", "三组比较与对照检验（合成示例）"],
  ["dose-response", "analysis", "Dose-response with EC50 (synthetic example)", "剂量反应与 EC50（合成示例）"],
  ["time-course", "analysis", "Time course of two groups (synthetic example)", "两组时间过程（合成示例）"],
  ["counts", "figures", "Response counts (synthetic example)", "缓解情况计数（合成示例）"],
  ["survival", "figures", "Survival of three groups (synthetic example)", "三组生存曲线（合成示例）"],
  ["six-panels", "figures", "Six panels for a journal page (synthetic example)", "期刊版面的六联图（合成示例）"],
].map(([slug, view, en, zh]) => ({ slug, view, title: { en, zh }, synthetic: true }));

const sampleCatalog = {
  apiVersion: "v1",
  catalogVersion: "v1",
  release: "V2.2",
  syntheticOnly: true,
  examples: [
    {
      apiVersion: "v1",
      slug: "time-series",
      filename: "01_time_series.csv",
      byteSize: 418,
      mediaType: "text/csv",
      format: "csv",
      sheetName: null,
      availableSheets: [],
      headerRow: 1,
      title: localized("Time-series response", "时间响应曲线"),
      purpose: localized("Follow a response over time.", "观察响应随时间的变化。"),
      learningGoal: localized("Choose a line chart and inspect quality flags.", "选择折线图并检查质量标记。"),
      recommendedChart: "line",
      difficulty: "beginner",
      fields: [sampleField("time_min", "number", "x"), sampleField("response_mV", "number", "y")],
      rowCount: 24,
      qualityIssues: [localized("One missing and one unusual value are intentional.", "故意包含一个缺失值和一个异常值。")],
      expectedQualityKinds: ["missing", "extreme-value"],
      synthetic: true,
    },
    {
      apiVersion: "v1",
      slug: "repeated-runs",
      filename: "02_repeated_runs.xlsx",
      byteSize: 1_000,
      mediaType: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
      format: "xlsx",
      sheetName: "Measurements",
      availableSheets: ["Measurements", "Metadata"],
      headerRow: 1,
      title: localized("Repeated experiment runs", "重复实验运行"),
      purpose: localized("Compare groups and replicates.", "比较分组和重复测量。"),
      learningGoal: localized("Use long-format data with grouped lines.", "使用长表格式绘制分组折线。"),
      recommendedChart: "line",
      difficulty: "intermediate",
      fields: [
        sampleField("time_min", "number", "x"),
        sampleField("response_mV", "number", "y"),
        sampleField("condition", "text", "group"),
      ],
      rowCount: 24,
      qualityIssues: [],
      expectedQualityKinds: [],
      synthetic: true,
    },
    {
      apiVersion: "v1",
      slug: "scatter-fit",
      filename: "03_dose_response.tsv",
      byteSize: 500,
      mediaType: "text/tab-separated-values",
      format: "tsv",
      sheetName: null,
      availableSheets: [],
      headerRow: 1,
      title: localized("Dose-response scatter", "剂量-响应散点"),
      purpose: localized("Relate dose to response.", "观察剂量和响应的关系。"),
      learningGoal: localized("Association is not causality.", "理解关联不等于因果。"),
      recommendedChart: "scatter",
      difficulty: "intermediate",
      fields: [
        sampleField("dose_uM", "number", "x"),
        sampleField("response_mV", "number", "y"),
        sampleField("batch", "text", "group"),
      ],
      rowCount: 18,
      qualityIssues: [],
      expectedQualityKinds: [],
      synthetic: true,
    },
    {
      apiVersion: "v1",
      slug: "categorical-comparison",
      filename: "04_group_comparison.txt",
      byteSize: 500,
      mediaType: "text/plain",
      format: "txt",
      sheetName: null,
      availableSheets: [],
      headerRow: 1,
      title: localized("Categorical group comparison", "分类分组比较"),
      purpose: localized("Compare named groups.", "比较不同命名分组。"),
      learningGoal: localized("Use a box plot for categorical values.", "理解分类数据适合箱线图。"),
      recommendedChart: "box",
      difficulty: "beginner",
      fields: [sampleField("group", "text", "group"), sampleField("measurement", "number", "y")],
      rowCount: 18,
      qualityIssues: [],
      expectedQualityKinds: [],
      synthetic: true,
    },
    {
      apiVersion: "v1",
      slug: "distribution",
      filename: "05_distribution.json",
      byteSize: 500,
      mediaType: "application/json",
      format: "json",
      sheetName: null,
      availableSheets: [],
      headerRow: 1,
      title: localized("Measurement distributions", "测量值分布"),
      purpose: localized("Inspect spread and overlap.", "观察离散程度和重叠。"),
      learningGoal: localized("Use a histogram for distributions.", "理解直方图适合展示分布。"),
      recommendedChart: "histogram",
      difficulty: "beginner",
      fields: [sampleField("sample_id", "text", "label"), sampleField("measurement", "number", "y")],
      rowCount: 48,
      qualityIssues: [],
      expectedQualityKinds: [],
      synthetic: true,
    },
    {
      apiVersion: "v1",
      slug: "correlation-heatmap",
      filename: "06_correlation.json",
      byteSize: 500,
      mediaType: "application/json",
      format: "json",
      sheetName: null,
      availableSheets: [],
      headerRow: 1,
      title: localized("Multi-variable correlation", "多变量相关性"),
      purpose: localized("Compare numeric relationships.", "比较数值变量之间的关系。"),
      learningGoal: localized("A heatmap summarizes association, not causality.", "热力图概括关联而不是因果。"),
      recommendedChart: "heatmap",
      difficulty: "intermediate",
      fields: [sampleField("temperature_C", "number", "series"), sampleField("signal_mV", "number", "series")],
      rowCount: 30,
      qualityIssues: [],
      expectedQualityKinds: [],
      synthetic: true,
    },
    {
      apiVersion: "v1",
      slug: "surface-3d",
      filename: "07_surface3d.csv",
      byteSize: 1_000,
      mediaType: "text/csv",
      format: "csv",
      sheetName: null,
      availableSheets: [],
      headerRow: 1,
      title: localized("Regular X/Y/Z surface", "规则 X/Y/Z 3D 曲面"),
      purpose: localized("Visualize a complete rectangular grid.", "可视化完整矩形网格。"),
      learningGoal: localized("Distinguish a surface from an irregular point cloud.", "区分结构化曲面和不规则散点云。"),
      recommendedChart: "surface3d",
      difficulty: "intermediate",
      fields: [
        sampleField("x_mm", "number", "x"),
        sampleField("y_mm", "number", "y"),
        sampleField("response_mV", "number", "z"),
      ],
      rowCount: 441,
      qualityIssues: [],
      expectedQualityKinds: [],
      synthetic: true,
    },
  ],
} as const;

const chart = {
  schemaVersion: 1,
  type: "line",
  title: "Thermal response",
  xAxis: { field: "time", title: "Time", unit: "min" },
  yAxis: { field: "response", title: "Response", unit: "mV" },
  series: [
    {
      field: "response",
      label: "Sample A",
      color: "#2563EB",
    },
  ],
  panelCount: 1,
  export: {
    format: "png",
    dpi: 300,
    sizePreset: "double-column",
    grayscalePreview: false,
  },
};

const preview = {
  apiVersion: "v1",
  projectId: PROJECT_ID,
  columns: [
    {
      field: "time",
      label: "Time",
      kind: "number",
      unit: "min",
      nullable: false,
    },
    {
      field: "response",
      label: "Response",
      kind: "number",
      unit: "mV",
      nullable: true,
    },
  ],
  rows: [
    { rowId: 1, time: 0, response: 1.2 },
    { rowId: 2, time: 1, response: 2.1 },
    { rowId: 3, time: 2, response: 5.8 },
    { rowId: 4, time: 3, response: 4.4 },
  ],
  totalRows: 100_000,
  sampled: true,
  sampleStrategy: "evenly-distributed",
};

const quality = {
  apiVersion: "v1",
  projectId: PROJECT_ID,
  totalRows: 100_000,
  validRows: 99_998,
  missingValues: 1,
  duplicateRows: 0,
  suspiciousPoints: 1,
  findings: [
    {
      id: "finding-e2e",
      kind: "extreme-value",
      severity: "warning",
      column: "response",
      rowIds: [3],
      summary: "Possible extreme value",
      reason: "The value is outside the interquartile-range threshold.",
      affectedCount: 1,
      rowIdsTruncated: false,
    },
    {
      id: "finding-missing-e2e",
      kind: "missing",
      severity: "warning",
      column: "response",
      rowIds: [4],
      summary: "Missing measurement",
      reason: "This row has no response value.",
      affectedCount: 1,
      rowIdsTruncated: false,
    },
  ],
};

const MOCK_SERIES_POINTS = [
  { x: 0, y: 1 },
  { x: 1, y: 2.2 },
  { x: 2, y: 3.1 },
  { x: 3, y: 4.3 },
];

const createSurfacePoints = (side: number) => Array.from({ length: side * side }, (_, index) => {
  const x = -5 + (index % side) * 0.5;
  const y = -5 + Math.floor(index / side) * 0.5;
  return { panel: 1, x, y, z: x ** 2 + y ** 2 };
});

const surfacePoints = createSurfacePoints(21);

// The browser draws only RenderPlans, so the mock API answers with small plans of the same
// shape the real API sends. The values are made up for the tests, not computed statistics.
type MockPoint = { x: number; y: number };
type MockFit = { points: Array<{ x: number; y: number; lower: number | null; upper: number | null }> } | null;
const MOCK_PALETTES = {
  correlation: ["#3b4cc0", "#dddddd", "#b40426"],
  surface: ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
};

function mockAxis(values: number[], title = "") {
  const low = Math.min(...values);
  const high = Math.max(...values);
  const pad = (high - low || 1) * 0.05;
  const [start, end] = [low - pad, high + pad];
  // Round ticks like the real plans, so mock charts look like real ones in screenshots.
  const unit = 10 ** Math.floor(Math.log10((end - start) / 6));
  const step = [1, 2, 5, 10].map((m) => m * unit).find((s) => (end - start) / s <= 6) ?? 10 * unit;
  const first = Math.ceil(start / step);
  const count = Math.floor(end / step) - first + 1;
  return {
    scale: "linear", domain: [start, end], title, niceRule: "nice-1-2-5-v1", grid: true,
    ticks: Array.from({ length: count }, (_, i) => {
      const value = Number(((first + i) * step).toPrecision(12));
      return { value, label: String(value) };
    }),
  };
}

function mockCategoryAxis(labels: string[], domain: [number, number]) {
  return {
    scale: "category", domain, title: "", niceRule: null, grid: false,
    ticks: labels.map((label, index) => ({ value: index, label })),
  };
}

export function mockPlan(
  chart: ObservedChartSpec,
  points: MockPoint[],
  fit: MockFit,
  surface: Array<{ x: number; y: number; z: number }> = [],
) {
  const color = (chart.series[0]?.color ?? "#2563EB").toLowerCase();
  const group = "Sample A";
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const base = { id: `${chart.type}:0`, group, color };
  let marks: Array<Record<string, unknown>> = [];
  const titled = (axis: { title?: string; unit?: string } | undefined) =>
    axis?.unit ? `${axis.title} (${axis.unit})` : axis?.title ?? "";
  const xTitle = titled(chart.xAxis);
  const yTitle = titled(chart.yAxis);
  let axes: Record<string, unknown> = { x: mockAxis(xs, xTitle), y: mockAxis([0, ...ys], yTitle), y2: null, z: null };
  let symbol = "marker";
  if (chart.type === "surface3d") {
    const gridX = [...new Set(surface.map((point) => point.x))].sort((a, b) => a - b);
    const gridY = [...new Set(surface.map((point) => point.y))].sort((a, b) => a - b);
    const cells = new Map(surface.map((point) => [`${point.x}:${point.y}`, point.z]));
    const heights = surface.map((point) => point.z);
    marks = [{
      kind: "mesh", id: "surface:1", group: "Z", shape: "surface", x: gridX, y: gridY,
      values: gridY.map((y) => gridX.map((x) => cells.get(`${x}:${y}`) ?? null)),
      colorDomain: [Math.min(...heights), Math.max(...heights)], palette: MOCK_PALETTES.surface,
      colorTitle: "", decimation: null,
    }];
    axes = { x: mockAxis(gridX, "X"), y: mockAxis(gridY, "Y"), y2: null, z: mockAxis(heights, "Z") };
  } else if (chart.type === "heatmap") {
    const labels = [group, "Sample B"];
    marks = [{
      kind: "mesh", id: "heatmap:1", group: "Correlation", shape: "cells", x: [0, 1], y: [0, 1],
      values: [[1, 0.98], [0.98, 1]], colorDomain: [-1, 1], palette: MOCK_PALETTES.correlation,
      colorTitle: "Correlation", decimation: null,
    }];
    axes = { x: mockCategoryAxis(labels, [-0.5, 1.5]), y: mockCategoryAxis(labels, [1.5, -0.5]), y2: null, z: null };
  } else if (chart.type === "box") {
    marks = [{ ...base, color: "#000000", kind: "box", medianColor: "#ff7f0e", width: 1, position: 1, halfWidth: 0.25, low: 1, q1: 2.2, median: 2.65, q3: 3.1, high: 4.3, outliers: [] }];
    axes = { x: mockCategoryAxis(["", group], [0.5, 1.5]), y: mockAxis(ys, yTitle), y2: null, z: null };
  } else if (chart.type === "histogram") {
    marks = [{ ...base, kind: "rects", opacity: 0.55, width: 1.5, shape: "stairs", axis: "y", x0: [1, 2, 3], x1: [2, 3, 4.3], y0: [0, 0, 0], y1: [1, 2, 1], decimation: null }];
    axes = { x: mockAxis([1, 4.3], yTitle), y: mockAxis([0, 2], "Frequency"), y2: null, z: null };
  } else if (chart.type === "bar") {
    marks = [{ ...base, kind: "rects", opacity: 0.85, width: 1.5, shape: "bars", axis: "y", x0: xs.map((x) => x - 0.4), x1: xs.map((x) => x + 0.4), y0: xs.map(() => 0), y1: ys, decimation: null }];
  } else if (chart.type === "scatter") {
    marks = [{ ...base, kind: "points", marker: "o", size: 4, opacity: 0.8, axis: "y", x: xs, y: ys, sourceRefs: [], decimation: null }];
  } else {
    symbol = "line";
    marks = [{ ...base, kind: "polyline", width: 1.5, lineStyle: "solid", markerSize: 4, axis: "y", x: xs, y: ys, decimation: null }];
  }
  const legend = ["surface3d", "heatmap", "box"].includes(chart.type) ? [] : [{ label: group, color, symbol }];
  if (fit && legend.length) {
    marks.push({ ...base, id: "fit:0", group: `${group} fit`, kind: "polyline", width: 1.5, lineStyle: "dashed", markerSize: 0, axis: "y", x: fit.points.map((p) => p.x), y: fit.points.map((p) => p.y), decimation: null });
    legend.push({ label: `${group} fit`, color, symbol: "dashed" });
    if (chart.fitting?.confidenceBand) {
      const banded = fit.points.filter((p) => p.lower !== null && p.upper !== null);
      marks.push({ ...base, id: "band:0", kind: "band", opacity: 0.15, axis: "y", x: banded.map((p) => p.x), lower: banded.map((p) => p.lower), upper: banded.map((p) => p.upper) });
    }
  }
  return {
    schemaVersion: 1, contract: "render-plan-v1", planHash: "0".repeat(64),
    source: { kind: chart.type, resultSha256: "1".repeat(64), algorithmVersion: "classic-charts-v1" },
    geometry: { contract: "chart-render-v2", axis: "nice-1-2-5-v1", jitter: null, density: null, histogram: null, quantile: null, decimation: null },
    rendering: { pointRendering: "auto", rasterizePoints: false },
    panels: [{ id: "1", title: "Chart", axes, marks, legend }],
    disclosures: [],
  };
}

const surfaceChart = {
  ...chart,
  title: "Surface response",
  xAxis: { field: "x", title: "X", unit: "" },
  yAxis: { field: "y", title: "Y", unit: "" },
  series: [{ field: "y", label: "Y", color: "#2563EB" }],
};

const surfacePreview = {
  apiVersion: "v1",
  projectId: PROJECT_ID,
  columns: [
    { field: "x", label: "X", kind: "number", unit: null, nullable: false },
    { field: "y", label: "Y", kind: "number", unit: null, nullable: false },
    { field: "z", label: "Z", kind: "number", unit: null, nullable: false },
  ],
  rows: surfacePoints.slice(0, 200).map(({ x, y, z }, index) => ({
    rowId: index + 1,
    x,
    y,
    z,
  })),
  totalRows: surfacePoints.length,
  sampled: true,
  sampleStrategy: "evenly-distributed",
};

const surfaceQuality = {
  apiVersion: "v1",
  projectId: PROJECT_ID,
  totalRows: surfacePoints.length,
  validRows: surfacePoints.length,
  missingValues: 0,
  duplicateRows: 0,
  suspiciousPoints: 0,
  findings: [],
};

export type ObservedChartSpec = {
  type: string;
  xAxis: { field: string; title?: string; unit?: string };
  yAxis?: { field: string; title?: string; unit?: string };
  series: Array<{ field: string; color?: string }>;
  fitting?: {
    model?: string;
    fitMethod?: string;
    confidenceBand?: boolean;
    confidenceMethod?: string;
    intervalKind?: string;
  };
  export: { format: "png" | "svg" | "pdf" };
};

export type MockApiObservations = {
  analysisCharts: ObservedChartSpec[];
  analysisModels: string[];
  cleaningActions: string[];
  deletedProjects: string[];
  deletedFigureSnapshots: string[];
  descriptionUpdates: string[];
  duplicatedProjects: string[];
  exportRequests: number;
  exportFormats: string[];
  exportCharts: ObservedChartSpec[];
  sampleSlugs: string[];
  requests: string[];
  requestedEmail: string | null;
  savedCharts: ObservedChartSpec[];
  uploadedBytes: number[];
  uploadBodies: string[];
  verifiedCode: string | null;
};

type MockApiOptions = {
  dataset?: "default" | "surface";
  dataDelayMs?: number;
  lowPerformance?: boolean;
  surfaceCase?: "regular" | "duplicate" | "missing" | "large";
  deliveryMode?: "console" | "email";
  history?: "empty" | "saved";
  shareExpired?: boolean;
  authenticated?: boolean;
  descriptionFailure?: "conflict" | "unauthorized" | "deleted" | "server";
  descriptionLoading?: boolean;
};

function json(route: Route, body: unknown, status = 200) {
  return route.fulfill({
    body: JSON.stringify(body),
    contentType: "application/json",
    status,
  });
}

function processingJob(stage: "queued" | "ready") {
  return {
    apiVersion: "v1",
    id: JOB_ID,
    projectId: PROJECT_ID,
    stage,
    progress: stage === "ready" ? 100 : 5,
    message: stage === "ready" ? "Your data is ready to inspect." : "Upload accepted.",
    errorCode: null,
  };
}

export async function installMockApi(
  page: Page,
  options: MockApiOptions = {},
): Promise<MockApiObservations> {
  const observations: MockApiObservations = {
    analysisCharts: [],
    analysisModels: [],
    cleaningActions: [],
    deletedProjects: [],
    deletedFigureSnapshots: [],
    descriptionUpdates: [],
    duplicatedProjects: [],
    exportRequests: 0,
    exportFormats: [],
    exportCharts: [],
    sampleSlugs: [],
    requests: [],
    requestedEmail: null,
    savedCharts: [],
    uploadedBytes: [],
    uploadBodies: [],
    verifiedCode: null,
  };
  let historyProjectVisible = options.history !== "empty";
  let figureSnapshots = [
    {
      id: "figure-png-e2e",
      projectId: PROJECT_ID,
      title: "Thermal response figure",
      format: "png" as const,
      sha256: "a".repeat(64),
      byteSize: 1_024,
      createdAt: UPDATED_AT,
      thumbnailUrl: "http://127.0.0.1:3000/api/v1/projects/project-e2e/figures/figure-png-e2e/preview?thumbnail=true",
      previewUrl: "http://127.0.0.1:3000/api/v1/projects/project-e2e/figures/figure-png-e2e/preview",
      downloadUrl: "http://127.0.0.1:3000/api/v1/projects/project-e2e/figures/figure-png-e2e/download",
    },
    {
      id: "figure-pdf-e2e",
      projectId: PROJECT_ID,
      title: "Thermal response paper figure",
      format: "pdf" as const,
      sha256: "b".repeat(64),
      byteSize: 2_048,
      createdAt: UPDATED_AT,
      thumbnailUrl: null,
      previewUrl: null,
      downloadUrl: "http://127.0.0.1:3000/api/v1/projects/project-e2e/figures/figure-pdf-e2e/download",
    },
  ];
  let projectDescription = "";
  let currentRevisionId = REVISION_1;
  if (options.lowPerformance) {
    await page.addInitScript(() => {
      Object.defineProperty(navigator, "hardwareConcurrency", { configurable: true, value: 2 });
      Object.defineProperty(navigator, "deviceMemory", { configurable: true, value: 2 });
    });
  }
  const surfaceCase = options.surfaceCase ?? "regular";
  const surfaceSide = surfaceCase === "large" ? 101 : 21;
  const completeSurfacePoints = createSurfacePoints(surfaceSide);
  const activeSurfacePoints =
    surfaceCase === "duplicate"
      ? [...completeSurfacePoints, completeSurfacePoints[0]]
      : surfaceCase === "missing"
        ? completeSurfacePoints.slice(0, -1)
        : completeSurfacePoints;
  const activeSurfaceDiagnostic = {
    panel: 1,
    xField: "x",
    yField: "y",
    zField: "z",
    xCount: surfaceSide,
    yCount: surfaceSide,
    expectedPoints: surfaceSide * surfaceSide,
    usablePoints: activeSurfacePoints.length,
    duplicateCoordinatePairs: surfaceCase === "duplicate" ? 1 : 0,
    duplicateCoordinateRows: surfaceCase === "duplicate" ? 2 : 0,
    missingGridCells: surfaceCase === "missing" ? 1 : 0,
    nonFinitePoints: 0,
    uniformXSpacing: true,
    uniformYSpacing: true,
    collinear: false,
    status:
      surfaceCase === "duplicate"
        ? "duplicate-coordinates"
        : surfaceCase === "missing"
          ? "missing-grid"
          : "valid",
  };
  const activeChart = options.dataset === "surface" ? surfaceChart : chart;
  const activePreview =
    options.dataset === "surface"
      ? {
          ...surfacePreview,
          rows: activeSurfacePoints.slice(0, 200).map(({ x, y, z }, index) => ({
            rowId: index + 1,
            x,
            y,
            z,
          })),
          totalRows: activeSurfacePoints.length,
        }
      : preview;
  const activeQuality =
    options.dataset === "surface"
      ? {
          ...surfaceQuality,
          totalRows: activeSurfacePoints.length,
          validRows: activeSurfacePoints.length,
        }
      : quality;

  await page.context().route("**/api/v1/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname.replace(/^\/api\/v1/, "");
    const method = request.method();
    observations.requests.push(`${method} ${path}`);

    if (method === "POST" && path === "/projects") {
      const body = request.postDataBuffer();
      observations.uploadedBytes.push(body?.byteLength ?? 0);
      observations.uploadBodies.push(body?.toString("utf8") ?? "");
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        storageMode: "temporary-cloud",
        description: "",
        currentRevisionId: null,
        source: {
          name: options.dataset === "surface" ? "07_surface3d.csv" : "experiment-1.87mb.csv",
          size: options.dataset === "surface" ? 8_192 : 1_960_000,
          mediaType: "text/csv",
          sheetName: null,
          headerRow: 1,
        },
        job: processingJob("queued"),
        expiresAt: "2030-01-02T05:04:05Z",
      });
    }

    if (method === "POST" && path === "/samples/thermal-response/projects") {
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        storageMode: "temporary-cloud",
        description: "",
        currentRevisionId: null,
        source: {
          name: "labviz-sample.csv",
          size: 18_432,
          mediaType: "text/csv",
          sheetName: null,
          headerRow: 1,
        },
        job: processingJob("queued"),
        expiresAt: "2030-01-02T05:04:05Z",
      });
    }

    if (method === "GET" && path === "/examples") {
      return json(route, { apiVersion: "v1", examples: projectExamples });
    }

    if (method === "GET" && path === "/samples") {
      return json(route, sampleCatalog);
    }

    const catalogSampleMatch = path.match(/^\/samples\/([^/]+)\/projects$/);
    if (method === "POST" && catalogSampleMatch) {
      const slug = decodeURIComponent(catalogSampleMatch[1]);
      const sample = sampleCatalog.examples.find((item) => item.slug === slug);
      if (!sample) return json(route, { code: "sample-not-found", message: "Not found" }, 404);
      observations.sampleSlugs.push(slug);
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        storageMode: "temporary-cloud",
        description: "",
        currentRevisionId: null,
        source: {
          name: sample.filename,
          size: sample.byteSize,
          mediaType: sample.mediaType,
          sheetName: sample.sheetName,
          availableSheets: sample.availableSheets,
          headerRow: sample.headerRow,
        },
        job: processingJob("queued"),
        expiresAt: "2030-01-02T05:04:05Z",
      });
    }

    if (method === "GET" && path === `/jobs/${JOB_ID}`) {
      return json(route, processingJob("ready"));
    }

    if (method === "GET" && path === `/projects/${PROJECT_ID}/workspace`) {
      return json(route, {
        apiVersion: "v1",
        session: {
          apiVersion: "v1",
          projectId: PROJECT_ID,
          storageMode: "saved-cloud",
          description: projectDescription,
          currentRevisionId: options.descriptionLoading ? null : currentRevisionId,
          source: {
            name: options.dataset === "surface" ? "07_surface3d.csv" : "experiment-1.87mb.csv",
            size: options.dataset === "surface" ? activeSurfacePoints.length * 24 : 1_960_000,
            mediaType: "text/csv",
            sheetName: null,
            availableSheets: [],
            headerRow: 1,
          },
          job: processingJob("ready"),
          expiresAt: null,
        },
        preview: activePreview,
        quality: activeQuality,
        decisions: options.dataset === "surface"
          ? []
          : [
              { findingId: "finding-e2e", action: "ignore" },
              { findingId: "finding-missing-e2e", action: "exclude" },
            ],
        chart: activeChart,
        shares: [],
      });
    }

    if (method === "GET" && path === `/projects/${PROJECT_ID}/preview`) {
      if (options.dataDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, options.dataDelayMs));
      }
      return json(route, activePreview);
    }

    if (method === "GET" && path === `/projects/${PROJECT_ID}/exports/cleaned-data.csv`) {
      return route.fulfill({
        body: "time,response\n0,1.2\n1,2.1\n",
        contentType: "text/csv; charset=utf-8",
        headers: { "Content-Disposition": 'attachment; filename="cleaned-data.csv"' },
      });
    }

    if (method === "GET" && path === `/projects/${PROJECT_ID}/figures`) {
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        snapshots: figureSnapshots,
        totalBytes: figureSnapshots.reduce((total, snapshot) => total + snapshot.byteSize, 0),
      });
    }

    const figureSegments = path.split("/");
    if (
      figureSegments[1] === "projects" &&
      figureSegments[2] === PROJECT_ID &&
      figureSegments[3] === "figures" &&
      figureSegments[4]
    ) {
      const figureId = figureSegments[4];
      const action = figureSegments[5];
      if (method === "DELETE" && !action) {
        observations.deletedFigureSnapshots.push(figureId);
        figureSnapshots = figureSnapshots.filter((snapshot) => snapshot.id !== figureId);
        return route.fulfill({ status: 204 });
      }
      if (method === "GET" && action === "preview") {
        return route.fulfill({
          body: Buffer.from(PNG_DATA_URL.split(",")[1], "base64"),
          contentType: "image/png",
          headers: { "Cache-Control": "private, no-store" },
        });
      }
      if (method === "GET" && action === "download") {
        const snapshot = figureSnapshots.find((item) => item.id === figureId);
        return route.fulfill({
          body: Buffer.from("deterministic-history-figure"),
          contentType: snapshot?.format === "pdf" ? "application/pdf" : "image/png",
          headers: {
            "Content-Disposition": `attachment; filename="${snapshot?.format ?? "png"}-history-file.${snapshot?.format ?? "png"}"`,
          },
        });
      }
    }

    if (method === "GET" && path === `/projects/${PROJECT_ID}/quality`) {
      if (options.dataDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, options.dataDelayMs));
      }
      return json(route, activeQuality);
    }

    if (method === "GET" && path === `/projects/${PROJECT_ID}`) {
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        storageMode: "saved-cloud",
        description: projectDescription,
        currentRevisionId: options.descriptionLoading ? null : currentRevisionId,
        source: {
          name: "experiment-1.87mb.csv",
          size: 1_960_000,
          mediaType: "text/csv",
          sheetName: null,
          availableSheets: [],
          headerRow: 1,
        },
        job: processingJob("ready"),
        expiresAt: null,
      });
    }

    if (method === "PATCH" && path === `/projects/${PROJECT_ID}/description`) {
      if (options.descriptionFailure === "conflict") {
        return json(
          route,
          {
            code: "project-revision-conflict",
            message: "The project description changed in another session.",
          },
          409,
        );
      }
      if (options.descriptionFailure === "unauthorized") {
        return json(
          route,
          { code: "project-access-denied", message: "Access denied." },
          403,
        );
      }
      if (options.descriptionFailure === "deleted") {
        return json(
          route,
          { code: "project-not-found", message: "Project not found." },
          404,
        );
      }
      if (options.descriptionFailure === "server") {
        return json(
          route,
          { code: "description-unavailable", message: "Temporary failure." },
          500,
        );
      }
      const body = request.postDataJSON() as {
        description: string;
        expectedRevisionId: string;
      };
      if (body.expectedRevisionId !== currentRevisionId) {
        return json(
          route,
          {
            code: "project-revision-conflict",
            message: "The project description changed in another session.",
          },
          409,
        );
      }
      projectDescription = body.description;
      currentRevisionId = REVISION_2;
      observations.descriptionUpdates.push(body.description);
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        description: projectDescription,
        revisionId: currentRevisionId,
        revisionNumber: 2,
        updatedAt: UPDATED_AT,
      });
    }

    if (
      method === "PATCH" &&
      path === `/projects/${PROJECT_ID}/cleaning-decisions`
    ) {
      const body = request.postDataJSON() as {
        decisions: Array<{ action: string; findingId: string }>;
      };
      observations.cleaningActions.splice(
        0,
        observations.cleaningActions.length,
        ...body.decisions.map((decision) => decision.action),
      );
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        decisions: body.decisions,
        updatedAt: UPDATED_AT,
      });
    }

    if (method === "PUT" && path === `/projects/${PROJECT_ID}/chart`) {
      const body = request.postDataJSON() as { chart: ObservedChartSpec };
      observations.savedCharts.push(body.chart);
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        chart: body.chart,
        updatedAt: UPDATED_AT,
      });
    }

    if (
      method === "POST" &&
      path === `/projects/${PROJECT_ID}/chart-analysis`
    ) {
      const body = request.postDataJSON() as { chart: ObservedChartSpec };
      const model = body.chart.fitting?.model ?? "none";
      const fitMethod = body.chart.fitting?.fitMethod ?? "ordinary-least-squares";
      const confidenceBand = body.chart.fitting?.confidenceBand ?? false;
      const intervalKind = confidenceBand
        ? body.chart.fitting?.intervalKind ?? "pointwise-mean"
        : "none";
      const confidenceMethod =
        intervalKind === "simultaneous"
          ? "working-hotelling"
          : body.chart.fitting?.confidenceMethod ?? "none";
      observations.analysisCharts.push(body.chart);
      observations.analysisModels.push(model);
      if (options.dataset === "surface" && body.chart.type === "surface3d") {
        return json(route, {
          apiVersion: "v1",
          projectId: PROJECT_ID,
          series: [],
          preview: {
            histograms: [],
            boxes: [],
            heatmaps: [],
            surfaceDiagnostics: [activeSurfaceDiagnostic],
            surfacePoints: activeSurfacePoints,
          },
          recommendations: [],
          plan: activeSurfaceDiagnostic.status === "valid" ? mockPlan(body.chart, [], null, activeSurfacePoints) : null,
        });
      }
      const mockFit: MockFit = model === "none" ? null : {
        points: [
          { x: 0, y: 1, lower: 0.8, upper: 1.2 },
          { x: 3, y: 4.3, lower: 4.1, upper: 4.5 },
        ],
      };
      return json(route, {
        apiVersion: "v1",
        projectId: PROJECT_ID,
        series: [
          {
            field: "response",
            label: "Sample A",
            panel: 1,
            points: MOCK_SERIES_POINTS,
            fit:
              model === "none"
                ? null
                : {
                    model,
                    equation: "y = 1.1x + 1.0",
                    rSquared: 0.98,
                    sampleSize: 4,
                    excludedCount: 0,
                    fitMethod,
                    confidenceMethod,
                    intervalKind,
                    points: [
                      { x: 0, y: 1, lower: 0.8, upper: 1.2 },
                      { x: 3, y: 4.3, lower: 4.1, upper: 4.5 },
                    ],
                  },
            uncertainty: null,
            residualDiagnostic:
              model === "none"
                ? null
                : {
                    status: "supported",
                    sampleSize: 4,
                    meanResidual: 0.02,
                    rmse: 0.15,
                    mae: 0.11,
                    maxAbsResidual: 0.24,
                    residualTrend: "none",
                    assumptions: ["Residual summaries are descriptive checks."],
                    limitations: [],
                  },
            disclosures:
              model === "none"
                ? []
                : [
                    {
                      method: "fit",
                      status: "supported",
                      sampleSize: 4,
                      excludedCount: 0,
                      assumptions: ["The selected model form is appropriate."],
                      limitations: ["R² does not establish causality."],
                    },
                    {
                      method: "prediction-band",
                      status: intervalKind === "prediction" ? "supported" : "not-requested",
                      sampleSize: 4,
                      excludedCount: 0,
                      limitations: [],
                    },
                    {
                      method: "simultaneous-band",
                      status: intervalKind === "simultaneous" ? "supported" : "not-requested",
                      sampleSize: 4,
                      excludedCount: 0,
                      limitations: [],
                    },
                    {
                      method: "robust-fitting",
                      status: fitMethod === "robust-huber" ? "supported" : "not-requested",
                      sampleSize: 4,
                      excludedCount: 0,
                      limitations: [],
                    },
                    {
                      method: "multiple-comparison",
                      status: "deferred",
                      sampleSize: 4,
                      excludedCount: 0,
                      limitations: ["No multiplicity correction is applied across series or groups."],
                    },
                  ],
            warnings: [],
          },
        ],
        preview: {
          histograms: [],
          boxes: [],
          heatmaps: [],
          surfaceDiagnostics: [],
          surfacePoints: [],
        },
        plan: body.chart.type === "surface3d"
          ? null
          : mockPlan(body.chart, MOCK_SERIES_POINTS, mockFit),
        recommendations: options.dataset === "surface"
          ? [
              {
                chartType: "surface3d",
                source: "regular-grid",
                xField: "x",
                yField: "y",
                zField: "z",
                reason: "Detected a complete 21 x 21 grid.",
                reasonCode: "chart.recommendation.surface-grid-line",
                reasonParams: {
                  pointCount: 441,
                  xCount: 21,
                  yCount: 21,
                  xField: "x",
                  yField: "y",
                  zField: "z",
                },
              },
            ]
          : [],
      });
    }

    if (method === "POST" && path === `/projects/${PROJECT_ID}/exports`) {
      const body = request.postDataJSON() as {
        chart: ObservedChartSpec;
      };
      const format = body.chart.export.format;
      observations.exportRequests += 1;
      observations.exportFormats.push(format);
      observations.exportCharts.push(body.chart);
      return json(route, {
        apiVersion: "v1",
        id: "export-e2e",
        projectId: PROJECT_ID,
        status: "ready",
        downloadUrl: format === "svg" ? SVG_DATA_URL : PNG_DATA_URL,
        expiresAt: "2030-01-02T05:04:05Z",
        message: `${format.toUpperCase()} export is ready.`,
      });
    }

    if (method === "GET" && path === "/exports/export-e2e/download") {
      return route.fulfill({
        body: Buffer.from("deterministic-e2e-export"),
        contentType: "image/png",
        headers: {
          "Content-Disposition": 'attachment; filename="thermal-response.png"',
        },
      });
    }

    if (method === "POST" && path === "/auth/email-code") {
      const body = request.postDataJSON() as { email: string };
      observations.requestedEmail = body.email;
      return json(route, {
        apiVersion: "v1",
        challengeId: "challenge-e2e",
        expiresInSeconds: 600,
        resendAfterSeconds: 0,
        deliveryMode: options.deliveryMode ?? "console",
      });
    }

    if (method === "POST" && path === "/auth/email-code/verify") {
      const body = request.postDataJSON() as { code: string };
      observations.verifiedCode = body.code;
      if (body.code !== "123456") {
        return json(
          route,
          { code: "invalid-code", message: "The verification code is invalid." },
          400,
        );
      }
      return json(route, {
        apiVersion: "v1",
        authenticated: true,
        user: { id: "user-e2e", email: "researcher@example.com" },
      });
    }

    if (method === "GET" && path === "/diagnostics") {
      return json(route, {
        system: "Windows 11 (26300)",
        problems: [{ time: UPDATED_AT, code: "project-not-found", status: 404, place: "GET /api/v1/projects/{project_id}/workspace", count: 2 }],
      });
    }

    if (method === "GET" && path === "/auth/me") {
      return json(route, {
        apiVersion: "v1",
        authenticated: options.authenticated ?? false,
        user: options.authenticated
          ? { id: "user-e2e", email: "researcher@example.com" }
          : null,
      });
    }

    if (method === "GET" && (path === "/projects" || path === "/recovery/projects")) {
      const deleted = path === "/recovery/projects";
      const projects =
        (deleted ? historyProjectVisible || !observations.deletedProjects.length : !historyProjectVisible)
          ? []
          : [
              {
                id: PROJECT_ID,
                title: "Thermal response",
                sourceName: "experiment.csv",
                chartType: "line",
                updatedAt: UPDATED_AT,
                purgeAfter: deleted ? new Date(Date.now() + 30 * 86_400_000).toISOString() : null,
                storageMode: "saved-cloud",
                // This fixture uses a 1×1 sentinel PNG for byte-level routes; do not stretch it
                // into a misleading full-card chart thumbnail in visual regression captures.
                thumbnailUrl: null,
                figureSnapshotCount: figureSnapshots.length,
                figureStorageBytes: figureSnapshots.reduce((total, snapshot) => total + snapshot.byteSize, 0),
                experiment: {
                  experimentId: "experiment-e2e",
                  experimentRunId: "experiment-run-e2e",
                  title: "Dose response study",
                  runLabel: "Acquisition 2",
                  replicateId: "R2",
                  batchId: "B-2026-09",
                },
              },
            ];
      return json(route, { apiVersion: "v1", projects });
    }

    if (method === "POST" && path === `/projects/${PROJECT_ID}/duplicate`) {
      observations.duplicatedProjects.push(PROJECT_ID);
      return json(route, {
        apiVersion: "v1",
        projectId: "project-copy-e2e",
        storageMode: "saved-cloud",
        description: projectDescription,
        currentRevisionId,
        source: {
          name: "experiment.csv",
          size: 18_432,
          mediaType: "text/csv",
          sheetName: null,
          headerRow: 1,
        },
        job: processingJob("ready"),
        expiresAt: null,
      });
    }

    if (method === "DELETE" && path === `/projects/${PROJECT_ID}`) {
      observations.deletedProjects.push(PROJECT_ID);
      historyProjectVisible = false;
      return route.fulfill({ status: 204 });
    }

    if (method === "GET" && path === "/shares/share-e2e") {
      if (options.shareExpired) {
        return json(
          route,
          { code: "share-expired", message: "This shared link has expired." },
          410,
        );
      }
      return json(route, {
        apiVersion: "v1",
        token: "share-e2e",
        title: "Thermal response",
        description: "A deterministic read-only E2E figure.",
        updatedAt: UPDATED_AT,
        chart,
        preview,
        analysis: {
          apiVersion: "v1",
          projectId: PROJECT_ID,
          series: [],
          preview: { histograms: [], boxes: [], heatmaps: [], surfaceDiagnostics: [], surfacePoints: [] },
          recommendations: [],
          plan: mockPlan(chart as ObservedChartSpec, MOCK_SERIES_POINTS, null),
        },
        downloads: {
          png: PNG_DATA_URL,
          svg: null,
          pdf: null,
        },
      });
    }

    return json(
      route,
      { code: "unmocked-endpoint", message: `${method} ${path} was not mocked.` },
      501,
    );
  });

  return observations;
}

export function createCsvNearSize(targetBytes = 1_960_000) {
  const rows = ["time,response,error\n"];
  let bytes = Buffer.byteLength(rows[0]);
  let index = 0;

  while (bytes < targetBytes) {
    const row = `${index},${(index / 10).toFixed(1)},0.2\n`;
    rows.push(row);
    bytes += Buffer.byteLength(row);
    index += 1;
  }

  return Buffer.from(rows.join(""));
}

export function createSurfaceCsv() {
  return Buffer.from([
    "x,y,z",
    ...surfacePoints.map(({ x, y, z }) => `${x},${y},${z}`),
  ].join("\n"));
}
