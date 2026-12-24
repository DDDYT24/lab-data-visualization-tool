import { z } from "zod";

/** What the check before publication found on a drawing. */
export const preflightReportSchema = z.object({
  findings: z.array(z.object({
    code: z.string(),
    severity: z.enum(["warning", "note"]),
    panel: z.string().nullable(),
    measured: z.record(z.string(), z.json()),
    zh: z.string(),
    en: z.string(),
  })),
  warningCount: z.number().int().nonnegative(),
  noteCount: z.number().int().nonnegative(),
  widthMm: z.number(),
  heightMm: z.number(),
  unavailablePanels: z.array(z.string()),
});
export type PreflightReport = z.infer<typeof preflightReportSchema>;
