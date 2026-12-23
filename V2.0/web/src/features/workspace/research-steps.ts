import { storedChartSettings, type ChartSettings } from "@/domain/chart-settings";
import { sameValue } from "@/domain/edit-history";
import type { PreparationPlan } from "@/domain/research-preparation";
import type { TableDraft } from "@/domain/table-draft";
import { patchTable, tablePatch, type TablePatch } from "@/domain/table-patch";

/** What a table is prepared with, beside its cells. */
export type Around = {
  entry: "files" | "table"; parked: { plan: PreparationPlan; files: File[] } | null;
  files: File[]; plan: PreparationPlan;
};
/** The table and the settings of its chart, which one history holds. */
export type WorkState = { table: TableDraft; around: Around; settings: ChartSettings };
/** Null for what the step leaves; the steps of a desktop draft of 2.6 or before have no `settings`. */
export type WorkStep = { cells: TablePatch | null; around: Around | null; settings?: ChartSettings | null };

/** What leads from one state of the work to another; null when they are the same. */
export function stepBetween(from: WorkState, to: WorkState): WorkStep | null {
  const cells = tablePatch(from.table, to.table);
  const around = (Object.keys(to.around) as (keyof Around)[]).some((key) => from.around[key] !== to.around[key]) ? to.around : null;
  const settings = sameValue(from.settings, to.settings) ? null : to.settings;
  return cells || around || settings ? { cells, around, settings } : null;
}

export const takeStep = (from: WorkState, step: WorkStep): WorkState => ({
  table: step.cells ? patchTable(from.table, step.cells) : from.table, around: step.around ?? from.around,
  // A step from a desktop draft can hold the settings of an older version.
  settings: step.settings ? storedChartSettings(step.settings) : from.settings,
});
