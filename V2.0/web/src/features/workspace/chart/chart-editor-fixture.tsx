import { useEffect, useState, type ReactNode } from "react";

import { newChartSettings, storedChartSettings, type ChartSettings } from "@/domain/chart-settings";
import { sameValue } from "@/domain/edit-history";
import { chartEditor, type ChartEditor } from "@/features/workspace/shared/chart-editor";
import { EditHistoryButtons, useEditHistory } from "@/features/workspace/shared/use-edit-history";

/** For tests of the chart without its table: an editor with a history of the settings alone. */
export function WithChartEditor({ children, onEditor }: { children: (editor: ChartEditor) => ReactNode; onEditor?: (editor: ChartEditor) => void }) {
  const [settings, setSettings] = useState(newChartSettings);
  type State = { settings: ChartSettings };
  const edits = useEditHistory({
    value: { settings }, restore: (next: State) => setSettings(next.settings), active: true,
    diff: (from: State, to: State): State | null => (sameValue(from, to) ? null : to),
    apply: (_, to: State) => ({ settings: storedChartSettings(to.settings) }),
  });
  const editor = chartEditor({ state: { settings }, setSettings, edits, step: (next) => ({ settings: next }) });
  useEffect(() => onEditor?.(editor));
  return <div onKeyDown={edits.onKeyDown}>
    <EditHistoryButtons compact history={edits} disabled={false} />
    {children(editor)}
  </div>;
}
