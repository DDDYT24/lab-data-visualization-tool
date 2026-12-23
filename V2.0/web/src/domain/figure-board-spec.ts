import { z } from "zod";
import generatedSpec from "../../../contracts/figure-board-v1.schema.json";

/** What a figure of the first version holds; `figure-spec.ts` has the second. */
export type FigureBoardSpec = {
  schemaVersion: 1; title: string; axisMode: "independent" | "shared_x" | "shared_y" | "shared_xy"; palette?: "blue_teal" | "grayscale"; fontSize?: number; gridVisible?: boolean; pointRendering?: "auto" | "vector" | "raster"; panelTitles?: string[]; panelChartIds: string[];
};
export const figureBoardSpecSchema = z.fromJSONSchema(
  generatedSpec as Parameters<typeof z.fromJSONSchema>[0],
).refine((value) => [1, 2, 4].includes((value as FigureBoardSpec).panelChartIds.length),
  "Choose one, two or four panels");
