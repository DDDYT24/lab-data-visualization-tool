import { beforeEach, describe, expect, it, vi } from "vitest";
import answers from "../../../../contracts/fixtures/v25-store/answers.json";
import { chartChoices, settingsOfChart } from "@/domain/chart-settings";
import type { ScientificChartSpec } from "@/domain/research-charts";
import { labvizApi } from "./labviz-api";
import { researchApi } from "./research-api";
import { researchChartApi } from "./research-chart-api";
import { researchFigureApi } from "./research-figure-api";
import { researchReuseApi } from "./research-reuse-api";

/**
 * Work that LabViz 2.5.0 saved, as today's API answers for it (`api/scripts/saved_work.py`), read
 * by the client of the workbench. A field that a schema requires and older work has not fails here:
 * a user's saved chart would not open.
 */
const given = answers as Record<string, unknown>;
const projects = (given["/api/v1/projects"] as { projects: { id: string; title: string }[] }).projects;
const signal = new AbortController().signal;

beforeEach(() => {
  vi.stubGlobal("fetch", async (url: string) => {
    if (!(url in given)) throw new Error(`No recorded answer to ${url}`);
    return Response.json(given[url]);
  });
  return () => vi.unstubAllGlobals();
});

it("lists the projects", async () => {
  expect((await labvizApi.listProjects()).projects).toHaveLength(projects.length);
});

describe.each(projects)("$title", ({ id }) => {
  it("opens", async () => {
    await labvizApi.getProject(id);
    await labvizApi.getProjectWorkspace(id);
    await labvizApi.getPreview(id);
    await labvizApi.getQuality(id);
    const view = await researchApi.get(id);
    const kept = view.tables?.map(({ revisionId }) => revisionId) ?? [];
    for (const revision of [view.revisionId!, ...kept]) await researchApi.savedTable(id, revision);
    await researchApi.page(id, "samples", 0, view.revisionId);
    await researchApi.page(id, "observations", 0, view.revisionId);
    // None of it is taken for work of a later version, which a list leaves out.
    expect((await researchFigureApi.sources(id)).later).toBe(0);
    expect((await researchReuseApi.templates(id)).later).toBe(0);
    const { boards, later } = await researchFigureApi.list(id);
    expect(later).toBe(0);
    for (const board of boards) await researchFigureApi.get(id, board.id);
  });
});

it("opens every chart, and goes on from it with all that was chosen", async () => {
  const specs: Record<string, unknown> = {};
  for (const { id } of projects) {
    const { data } = await researchApi.get(id);
    const { mapping } = data!.plan as { mapping: Record<string, string | null> };
    const { charts, later } = await researchChartApi.list(id);
    expect(later).toBe(0);
    for (const { id: chartId } of charts) {
      const chart = await researchChartApi.get(id, chartId);
      if ((chart.spec as ScientificChartSpec).kind === "xy") await researchChartApi.details(id, chartId, signal);
      const groups = chart.groups.flatMap(({ label }) => label ?? []);
      const { spec } = chartChoices({ ...settingsOfChart(chart), title: "Changed" }, { mapping, groups, levels: data!.levels ?? [], fitGroupCount: groups.length }, "en");
      specs[`/api/v1/projects/${id}/research/charts/${chartId}`] = spec;
    }
  }
  // The API saves these anew and finds the same charts (`api/tests/test_saved_work.py`).
  await expect(`${JSON.stringify(specs, null, 1)}\n`).toMatchFileSnapshot("../../../../contracts/fixtures/v25-store/goes-on.json");
});
