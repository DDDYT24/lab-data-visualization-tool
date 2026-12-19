import { useCallback, useEffect, useRef, useState } from "react";

import type { Distance, DrawnFigure, FigurePart } from "@/domain/research-figure-board";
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
  const [image, setImage] = useState<{ spec: string; drawn: DrawnFigure } | null>(null);
  const [failure, setFailure] = useState<{ spec: string; error: unknown } | null>(null);
  // The image may already show this draft, as after saving it or taking back one that failed.
  const shown = image?.spec === spec;
  const failed = !shown && failure?.spec === spec;
  useEffect(() => {
    if (spec === null || shown || failed) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      researchFigureApi.draft(projectId, session, ++sequence.current, spec, controller.signal).then((result) => {
        if (controller.signal.aborted || result.superseded) return;
        setImage({ spec, drawn: result }); setFailure(null);
      }, (error: unknown) => { if (!controller.signal.aborted) setFailure({ spec, error }); });
    }, REST);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [projectId, session, spec, shown, failed]);
  /** Draws `from` (the draft shown) with a part moved; null once a newer draft was asked for. */
  const move = useCallback(async (from: string, part: FigurePart, by: Distance) => {
    const result = await researchFigureApi.move(projectId, session, ++sequence.current, from, part, by);
    return result.superseded ? null : result;
  }, [projectId, session]);
  /** Shows the image a move answered with, as that of the draft it led to. */
  const show = useCallback((next: string, drawn: DrawnFigure) => { setImage({ spec: next, drawn }); setFailure(null); }, []);
  const retry = useCallback(() => setFailure(null), []);
  /** Drops the image: the next draft is of another layout. */
  const clear = useCallback(() => { setImage(null); setFailure(null); }, []);
  return { drawn: image?.drawn ?? null, drawing: spec !== null && !shown && !failed, error: failed ? failure.error : null, move, show, retry, clear };
}
