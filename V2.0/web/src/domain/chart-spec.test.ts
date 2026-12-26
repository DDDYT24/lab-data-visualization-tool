import { describe, expect, it } from "vitest";

import { chartSpecSchema, defaultChartSpec, updateDefaultChartTitle } from "./chart-spec";

it("updates the default title when the plotted fields change and keeps a custom title", () => {
  expect(updateDefaultChartTitle(defaultChartSpec, "Dose", "Voltage")).toBe("Voltage vs Dose");
  // A title an earlier version made is still the default one.
  const stored = { ...defaultChartSpec, title: "Response over time" };
  expect(updateDefaultChartTitle(stored, "Dose", "Voltage")).toBe("Voltage vs Dose");
  const titled = { ...defaultChartSpec, title: "Run 02" };
  expect(updateDefaultChartTitle(titled, "Dose", "Voltage")).toBe("Run 02");
});

describe("chartSpecSchema", () => {
  it("accepts the default serializable chart contract", () => {
    expect(chartSpecSchema.parse(defaultChartSpec)).toEqual(defaultChartSpec);
  });

  it("keeps the core V2.0 panel limit at four", () => {
    const result = chartSpecSchema.safeParse({
      ...defaultChartSpec,
      panelCount: 5,
    });
    expect(result.success).toBe(false);
  });

  it("rejects library-specific or malformed colors", () => {
    const result = chartSpecSchema.safeParse({
      ...defaultChartSpec,
      series: [{ ...defaultChartSpec.series[0], color: "blue" }],
    });
    expect(result.success).toBe(false);
  });

  it("keeps long-format grouping optional and serializable", () => {
    expect(
      chartSpecSchema.parse({ ...defaultChartSpec, groupField: "sample" }).groupField,
    ).toBe("sample");
    expect(chartSpecSchema.parse(defaultChartSpec).groupField).toBeNull();
  });
});
