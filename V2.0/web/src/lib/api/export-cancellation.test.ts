import { afterEach, expect, it, vi } from "vitest";
import { defaultChartSpec } from "@/domain/chart-spec";
import { labvizApi } from "./labviz-api";
import { researchFigureApi } from "./research-figure-api";

afterEach(() => vi.unstubAllGlobals());

it("sends both cancellation requests with encoded IDs", async () => {
  const fetch = vi.fn(async () => Response.json({ status: "cancelling" }));
  vi.stubGlobal("fetch", fetch);
  await expect(researchFigureApi.cancel("p/a", "b/c")).resolves.toEqual({ status: "cancelling" });
  await expect(labvizApi.cancelExport("p/a", "op-1")).resolves.toEqual({ status: "cancelling" });
  expect(fetch).toHaveBeenNthCalledWith(1, "/api/v1/projects/p%2Fa/research/figure-boards/b%2Fc/cancel",
    expect.objectContaining({ method: "POST", credentials: "include" }));
  expect(fetch).toHaveBeenNthCalledWith(2, "/api/v1/projects/p%2Fa/exports/operations/op-1/cancel",
    expect.objectContaining({ method: "POST", credentials: "include" }));
});

it("sends the operation header for classic and TIFF exports and preserves the cancelled response", async () => {
  const fetch = vi.fn(async () => Response.json({ code: "export-cancelled", message: "Export cancelled." }, { status: 409 }));
  vi.stubGlobal("fetch", fetch);
  await expect(labvizApi.requestExport("p", defaultChartSpec, undefined, "classic")).rejects.toMatchObject({
    status: 409, code: "export-cancelled",
  });
  await expect(labvizApi.requestTiff("p", defaultChartSpec, 300, "tiff")).rejects.toMatchObject({
    status: 409, code: "export-cancelled",
  });
  expect(fetch).toHaveBeenNthCalledWith(1, "/api/v1/projects/p/exports",
    expect.objectContaining({ headers: expect.objectContaining({ "X-Export-Operation": "classic" }) }));
  expect(fetch).toHaveBeenNthCalledWith(2, "/api/v1/projects/p/exports/tiff?dpi=300",
    expect.objectContaining({ headers: expect.objectContaining({ "X-Export-Operation": "tiff" }) }));
});
