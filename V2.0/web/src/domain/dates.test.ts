import { describe, expect, it } from "vitest";

import { dateText, typedDate } from "./dates";

describe("dates on an axis", () => {
  it.each([["2026-03-04", 20516], ["1970-01-01", 0], ["1899-12-31", -25568], ["2024-02-29", 19782], ["2026-03-04 14:05", 20516 + 845 / 1440],
    // As a note that was dragged, and as a workbook has it.
    ["2026-03-04 17:37:40.8", 20516.7345], ["2026-03-04 00:00:01", 20516 + 1 / 86400]])(
    "reads and writes %s", (text, days) => {
      expect(typedDate(text)).toBeCloseTo(days, 9);
      expect(dateText(days)).toBe(text);
    });

  it("writes seconds only where there are some", () => {
    expect(dateText(20516 + 1 / 86400)).toBe("2026-03-04 00:00:01");
  });

  it.each(["2026-02-30", "2023-02-29", "04/03/2026", "20516", "", "2026-03-04 25:00", "2026-03-04 14:05:60", "0050-01-01"])("takes %s for no date", (text) => {
    expect(typedDate(text)).toBeNull();
  });
});
