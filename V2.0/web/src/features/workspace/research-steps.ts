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
/** Which values are independent, of the table or of the files: each of the two has its own. */
type UnitChoice = { entry: Around["entry"]; is: PreparationPlan["analysisUnit"] };
/** Null for what the step leaves; the steps of a desktop draft of 2.6 or before have no `settings`, and only some a `unit`. */
export type WorkStep = { cells: TablePatch | null; around: Around | null; settings?: ChartSettings | null; unit?: UnitChoice };

/** What leads from one state of the work to another; null when they are the same. */
export function stepBetween(from: WorkState, to: WorkState): WorkStep | null {
  const cells = tablePatch(from.table, to.table);
  const { entry, plan } = to.around;
  // Alone, it is told apart from the plan it stands in, whose steps no edit of the history takes back.
  const unit = from.around.plan.analysisUnit !== plan.analysisUnit
    && sameAround({ ...from.around, plan }, to.around) && sameValue({ ...from.around.plan, analysisUnit: plan.analysisUnit }, plan) ? { entry, is: plan.analysisUnit } : undefined;
  const around = unit || sameAround(from.around, to.around) ? null : to.around;
  const settings = sameValue(from.settings, to.settings) ? null : to.settings;
  return cells || around || settings || unit ? { cells, around, settings, ...(unit && { unit }) } : null;
}
const sameAround = (from: Around, to: Around) => (Object.keys(to) as (keyof Around)[]).every((key) => from[key] === to[key]);

export const takeStep = (from: WorkState, step: WorkStep): WorkState => ({
  table: step.cells ? patchTable(from.table, step.cells) : from.table,
  around: step.around ?? (step.unit ? { ...from.around, plan: { ...from.around.plan, analysisUnit: step.unit.is } } : from.around),
  // A step from a desktop draft can hold the settings of an older version.
  settings: step.settings ? storedChartSettings(step.settings) : from.settings,
});

/**
 * Whether a step can be taken from what is shown. The files entry shows no table, so of its steps
 * only the opening of a Prism file leads to or from it; and a unit is that of its own entry.
 */
export const stepReaches = (step: WorkStep, entry: Around["entry"]) => (entry === "table" || step.around !== null || step.cells === null)
  && (!step.unit || step.unit.entry === entry);
