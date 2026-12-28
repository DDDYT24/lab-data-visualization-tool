import { useCallback, useEffect, useRef, useState } from "react";

import type { DrawnChart } from "@/domain/research-charts";
import { researchChartApi } from "@/lib/api/research-chart-api";

/** Changes closer together than this are one, so that typing a title asks once more when it rests. */
const REST = 150;

type Answer = { input: string | null; view: DrawnChart };

/**
 * What saving `input` (a `ChartDraftInput` as JSON; null while there is nothing to draw) would
 * give, asked for after each change: first the drawing, then a comparison that takes longer. Only
 * the newest input's answer is taken; until it comes, and when it is a refusal, the last drawing
 * stays. Without `live`, an input is drawn when `redraw` asks for it, or where it is `first`: no
 * chart is there yet, and none was drawn. `onData` (always the same
 * function) is told what the settings can name in the data, also when the chart is refused. The
 * input that the settings then come to is asked for in the place of the first, so that one that is
 * `current` was always written with the names of its own data.
 */
export function useChartDraft(projectId: string, input: string | null, live: boolean, onData: (data: DrawnChart["data"]) => void, first = false) {
  const [session] = useState(() => crypto.randomUUID());
  const sequence = useRef(0);
  const changed = useRef(-Infinity);
  /** The number of the draft that is not answered yet, for the server to stop it. */
  const waiting = useRef<number | null>(null);
  /** What the last whole answer was to: it is not asked for again after an editor was away. */
  const answered = useRef<string | null>(null);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [failure, setFailure] = useState<{ input: string; error: unknown } | null>(null);
  const [compared, setCompared] = useState<DrawnChart | null>(null);
  const [asked, setAsked] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  /** The input whose answer has just told what its data hold. */
  const [told, setTold] = useState<string | null>(null);
  if (told !== null) {
    setTold(null);
    if (asked === told) setAsked(input);
  }
  // The first drawing comes to its end: its comparison is still wanted when it is there.
  if (first && !live && answer === null && input !== null && asked !== input) setAsked(input);
  const wanted = live || asked === input ? input : null;

  useEffect(() => {
    if (wanted === null || wanted === answered.current) return;
    const now = performance.now();
    const typing = now - changed.current < REST;
    changed.current = now;
    answered.current = null;
    const stop = new AbortController();
    const ask = async () => {
      const number = waiting.current = ++sequence.current;
      try {
        for (const part of ["plan", "results"] as const) {
          const view = await researchChartApi.draft(projectId, session, number, part, wanted, stop.signal);
          if (stop.signal.aborted || view.superseded) return;
          if (view.data) { onData(view.data); setTold(wanted); }
          if ("refusal" in view) {
            setFailure({ input: wanted, error: view.refusal });
            // The settings are now read with these data: a drawing of others is none of theirs any more.
            if (view.data) setAnswer((old) => old && old.input !== wanted ? { ...old, input: null } : old);
            break;
          }
          setFailure(null); setAnswer({ input: wanted, view });
          if (!view.pending) { setCompared(view); answered.current = wanted; break; }
        }
      } catch (error) {
        if (stop.signal.aborted) return;
        setFailure({ input: wanted, error });
      }
      if (waiting.current === number) waiting.current = null;
    };
    const timer = setTimeout(() => void ask(), typing ? REST : 0);
    return () => { clearTimeout(timer); stop.abort(); };
  }, [projectId, session, wanted, attempt, onData]);

  // A newer draft ends the one before it on the server. One that nothing follows has to be ended.
  useEffect(() => {
    const end = () => {
      if (waiting.current === null) return;
      void researchChartApi.cancelDraft(projectId, session, waiting.current).catch(() => { /* It ends by itself, only later. */ });
      waiting.current = null;
    };
    if (wanted === null) end();
    window.addEventListener("pagehide", end);
    return () => window.removeEventListener("pagehide", end);
  }, [projectId, session, wanted]);
  useEffect(() => () => {
    if (waiting.current !== null) void researchChartApi.cancelDraft(projectId, session, waiting.current).catch(() => {});
    waiting.current = null;
  }, [projectId, session]);

  const redraw = useCallback(() => { answered.current = null; setAsked(input); setAttempt((count) => count + 1); }, [input]);
  /** Drops the drawing: what is shown next is not drawn from it. */
  const clear = useCallback(() => { answered.current = null; setAnswer(null); setFailure(null); setCompared(null); }, []);
  const failed = input !== null && failure?.input === input;
  // A drawing whose comparison is not asked for any more is to be asked for as a whole.
  const current = input !== null && answer?.input === input && (wanted !== null || failed || !answer.view.pending);
  return {
    /** The last drawing, whether or not it is of this input. */
    view: answer?.view ?? null, current,
    /** The last one with its comparison. */
    compared,
    /** The drawing is this input's; its comparison is still to come. */
    pending: current && !failed && answer.view.pending,
    drawing: wanted !== null && !current && !failed,
    error: failed ? failure.error : null,
    redraw, clear,
  };
}
