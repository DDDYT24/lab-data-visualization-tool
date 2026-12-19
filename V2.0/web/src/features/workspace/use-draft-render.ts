import { useEffect, useRef, useState } from "react";

import type { DrawnFigure } from "@/domain/research-figure-board";
import { researchFigureApi } from "@/lib/api/research-figure-api";

/** How long the draft must rest before it is drawn, so typing asks once. */
const REST = 200;

/**
 * The draft `spec` (its JSON; null while it cannot be drawn) as the server draws it, storing
 * nothing. Only the newest draft's answer is shown: an older request ends here, and its render on
 * the server ends when the newer one arrives. A draft that fails leaves the last image.
 */
export function useDraftRender(projectId: string, spec: string | null) {
  const [session] = useState(() => crypto.randomUUID());
  const sequence = useRef(0);
  const [drawn, setDrawn] = useState<DrawnFigure | null>(null);
  const [settled, setSettled] = useState<{ spec: string; error: unknown } | null>(null);
  useEffect(() => {
    if (spec === null) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      researchFigureApi.draft(projectId, session, ++sequence.current, spec, controller.signal).then((result) => {
        if (controller.signal.aborted || result.superseded) return;
        setDrawn(result); setSettled({ spec, error: null });
      }, (error: unknown) => { if (!controller.signal.aborted) setSettled({ spec, error }); });
    }, REST);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [projectId, session, spec]);
  return { drawn, drawing: spec !== null && settled?.spec !== spec, error: settled?.spec === spec ? settled.error : null };
}
