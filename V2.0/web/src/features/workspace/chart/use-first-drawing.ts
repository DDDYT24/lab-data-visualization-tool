import { useEffect, useRef } from "react";

/**
 * Draws a table that already holds something when its chart opens, as a pasted one does. After
 * that, and for a table that is typed here, its button draws.
 */
export function useFirstDrawing(ready: boolean, filled: boolean, draw: () => void) {
  const opened = useRef(false);
  useEffect(() => {
    if (opened.current || !ready) return;
    opened.current = true;
    if (filled) draw();
  }, [ready, filled, draw]);
}
