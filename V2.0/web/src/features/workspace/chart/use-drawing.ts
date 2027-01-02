import { useEffect, useEffectEvent } from "react";

/**
 * Draws the chart of a table when it opens, and again when what it is drawn from has changed: a
 * cell, a setting, or the table that was just saved. `due` is false once the present input was
 * tried, so an unfinished table is asked about once and not again and again.
 */
export function useDrawing(due: boolean, draw: () => void) {
  const drawn = useEffectEvent(draw);
  useEffect(() => { if (due) drawn(); }, [due]);
}
