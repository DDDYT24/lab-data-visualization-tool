import { useEffect, useRef, useState } from "react";

import type { LayerKind } from "@/domain/capabilities";
import type { RenderPlan } from "@/domain/render-plan";
import { researchChartApi } from "@/lib/api/research-chart-api";

/** How long everything rests before the first picture is asked for; the next follow at once. */
const REST = 250;
/** How long after the server was busy it is asked again. */
const AGAIN = 1000;

/** What the server drew, or refused to draw, of the input `of`; neither after a failure, which is not asked again. */
export type TypeAnswer = { of: string; plan: RenderPlan | null; refusal?: unknown };
export type TypeAnswers = Partial<Record<LayerKind, TypeAnswer>>;

/**
 * The drawing of each type for what is `wanted` (a `ChartDraftInput` as JSON), asked for one after
 * the other in `order` and only while `idle`. A change, or anything the user waits for, ends the
 * one on its way. `drawn` is one that is there already: the figure on the screen.
 */
export function useTypePictures({ projectId, wanted, order, idle, drawn }: {
  projectId: string; wanted: Partial<Record<LayerKind, string>>; order: LayerKind[]; idle: boolean;
  drawn: { kind: LayerKind; plan: RenderPlan } | null;
}): TypeAnswers {
  // A session of its own: these and the drafts of the editor do not count each other's numbers.
  const [session] = useState(() => crypto.randomUUID());
  const sequence = useRef(0);
  const rested = useRef(false);
  const [answers, setAnswers] = useState<TypeAnswers>({});
  const of = drawn && wanted[drawn.kind];
  if (drawn && of && (answers[drawn.kind]?.of !== of || answers[drawn.kind]?.plan !== drawn.plan)) {
    setAnswers({ ...answers, [drawn.kind]: { of, plan: drawn.plan } });
  }
  const next = idle ? order.find((kind) => wanted[kind] && answers[kind]?.of !== wanted[kind]) : undefined;
  const input = next && wanted[next];

  useEffect(() => {
    if (!next || !input) return;
    const stop = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let waiting: number | null = null, done = false;
    const answered = (answer: Omit<TypeAnswer, "of">) => {
      done = rested.current = true;
      setAnswers((old) => ({ ...old, [next]: { of: input, ...answer } }));
    };
    const ask = async () => {
      const number = waiting = ++sequence.current;
      try {
        const view = await researchChartApi.idleDraft(projectId, session, number, input, stop.signal);
        if (stop.signal.aborted) return;
        if (view.superseded) timer = setTimeout(() => void ask(), AGAIN);
        else answered("refusal" in view ? { plan: null, refusal: view.refusal } : { plan: view.plan });
      } catch {
        if (!stop.signal.aborted) answered({ plan: null });
      }
      waiting = null;
    };
    timer = setTimeout(() => void ask(), rested.current ? 0 : REST);
    return () => {
      clearTimeout(timer); stop.abort();
      if (!done) rested.current = false;
      if (waiting !== null) void researchChartApi.cancelDraft(projectId, session, waiting).catch(() => { /* It ends by itself, only later. */ });
    };
  }, [projectId, session, next, input]);
  // Once all are there, a change waits again.
  useEffect(() => { if (!next) rested.current = false; }, [next]);
  return answers;
}
