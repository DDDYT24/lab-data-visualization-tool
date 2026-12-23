import { useState } from "react";

import { chartSettingsEdit, newChartSettings, storedChartSettings, type ChartSettings } from "@/domain/chart-settings";
import { sameValue, type EditLabel } from "@/domain/edit-history";
import { useEditHistory } from "./use-edit-history";

/** The settings of the chart on the screen, beside the table it is drawn from, and their undo steps. */
export function useChartSettings({ revisionId, active, answersPage }: { revisionId: string | null; active: boolean; answersPage: boolean }) {
  const [settings, setSettings] = useState<ChartSettings>(newChartSettings);
  const edits = useEditHistory({
    // A step from a desktop draft can hold the settings of an older version.
    value: settings, restore: setSettings, active, answersPage, apply: (_, to: ChartSettings) => storedChartSettings(to),
    diff: (from: ChartSettings, to) => (sameValue(from, to) ? null : to),
  });
  // The steps name groups, levels and tests of the revision they were made on.
  const [editedRevision, setEditedRevision] = useState(revisionId);
  if (editedRevision !== revisionId) { setEditedRevision(revisionId); edits.restart(true); }
  function replace(next: ChartSettings, label: EditLabel, picked = false) {
    edits.record(next, label, picked); setSettings(next);
  }
  return {
    settings, setSettings, edits, replace,
    change(part: Partial<ChartSettings>, picked = false) {
      const next = { ...settings, ...part };
      replace(next, chartSettingsEdit(settings, next), picked);
    },
  };
}
export type ChartEditor = ReturnType<typeof useChartSettings>;
