import { useState, type ReactNode } from "react";

import { newChartSettings, storedChartSettings, type ChartSettings } from "@/domain/chart-settings";
import { sameValue } from "@/domain/edit-history";
import { chartEditor, type ChartEditor } from "./chart-editor";
import { EditHistoryButtons, useEditHistory } from "./use-edit-history";

/** For tests of the chart without its table: an editor with a history of the settings alone. */
export function WithChartEditor({ children }: { children: (editor: ChartEditor) => ReactNode }) {
  const [settings, setSettings] = useState(newChartSettings);
  type State = { settings: ChartSettings };
  const edits = useEditHistory({
    value: { settings }, restore: (next: State) => setSettings(next.settings), active: true,
    diff: (from: State, to: State): State | null => (sameValue(from, to) ? null : to),
    apply: (_, to: State) => ({ settings: storedChartSettings(to.settings) }),
  });
  return <div onKeyDown={edits.onKeyDown}>
    <EditHistoryButtons compact history={edits} disabled={false} />
    {children(chartEditor({ state: { settings }, setSettings, edits, step: (next) => ({ settings: next }) }))}
  </div>;
}
