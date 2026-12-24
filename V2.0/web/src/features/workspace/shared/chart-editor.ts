import { chartSettingsEdit, type ChartSettings } from "@/domain/chart-settings";
import { edit, joinEdits, type EditStack } from "@/domain/edit-history";
import type { useEditHistory } from "./use-edit-history";

/** The part of a step that is the chart's: the settings it leads to. */
type SettingsStep = { settings?: ChartSettings | null };

/**
 * The settings of the chart on the screen. Their steps stand in the history of what the chart is
 * shown with (`state`), in the order they were made; `step` gives one that changes nothing else.
 */
export function chartEditor<T extends { settings: ChartSettings }, P extends SettingsStep>({ state, setSettings, edits, step }: {
  state: T; setSettings: (next: ChartSettings) => void; step: (settings: ChartSettings) => P;
  edits: Pick<ReturnType<typeof useEditHistory<T, P>>, "stack" | "record" | "load">;
}) {
  const { settings } = state;
  return {
    settings, setSettings,
    /** Whether a step that can be undone is theirs. */
    touched: edits.stack.undo.some(({ patch }) => patch.settings),
    change(part: Partial<ChartSettings>, picked = false) {
      const next = { ...settings, ...part };
      edits.record({ ...state, settings: next }, chartSettingsEdit(settings, next), picked); setSettings(next);
    },
    /** Takes over the steps of a desktop draft of 2.6 or before, which kept them apart from the table's. */
    takeOver(older: EditStack<ChartSettings>) {
      const own = (steps: EditStack<ChartSettings>["undo"]) => steps.map(({ label, patch }) => edit(label, step(patch)));
      edits.load((now) => joinEdits(now, { undo: own(older.undo), redo: own(older.redo) }));
    },
  };
}
export type ChartEditor = ReturnType<typeof chartEditor>;
