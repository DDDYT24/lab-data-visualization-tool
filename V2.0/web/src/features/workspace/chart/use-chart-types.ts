import { useMemo, useState } from "react";

import { layerKinds, type LayerKind } from "@/domain/capabilities";
import { chartChoices, type ChartData, type ChartSettings } from "@/domain/chart-settings";
import type { RenderPlan } from "@/domain/render-plan";
import type { ChartDraftInput, DraftTable } from "@/domain/research-charts";
import { chartTypes, isOwnChart, type ChartTypeKey } from "./chart-types";
import { useTypePictures } from "./use-type-pictures";

/**
 * The types of chart with a small drawing of each from the table, the one that is pointed at, and
 * its plan to show in the place of the figure. Pointing changes nothing; `onTake` takes one.
 */
export function useChartTypes({ projectId, source, data: { mapping, groups, levels, fitGroupCount }, settings, language, known, live, idle, shown, kept, settled, onTake }: {
  projectId: string; source: DraftTable | string | null; data: ChartData; settings: ChartSettings; language: "en" | "zh";
  /** Whether the columns of the table are known. */
  known: boolean;
  /** Whether a table of this size is drawn without being asked. */
  live: boolean;
  /** Nothing else is computed or waited for. */
  idle: boolean;
  /** The figure on the screen when it is of these settings; `kept` when it is a saved one, which can be of an older look. */
  shown: RenderPlan | null; kept: boolean;
  /** The figure is that of the settings, or there will be none. */
  settled: boolean;
  onTake: (kind: LayerKind) => void;
}) {
  const [pointed, setPointed] = useState<ChartTypeKey | null>(null);
  const [taken, setTaken] = useState<LayerKind | null>(null);
  // Under the pointer the types keep their places.
  const [held, setHeld] = useState<ChartTypeKey[] | null>(null);
  const { kind } = settings;
  const body = useMemo(() => source && JSON.stringify(typeof source === "string" ? { revisionId: source } : { table: source } satisfies Omit<ChartDraftInput, "spec">), [source]);
  const wanted = useMemo(() => {
    const inputs: Partial<Record<LayerKind, string>> = {};
    if (body && known && live) for (const each of layerKinds) {
      const { spec, missingRoles } = chartChoices({ ...settings, kind: each }, { mapping, groups, levels, fitGroupCount }, language);
      if (spec && !missingRoles) inputs[each] = `{"spec":${JSON.stringify(spec)},${body.slice(1)}`;
    }
    return inputs;
  }, [body, known, live, settings, mapping, groups, levels, fitGroupCount, language]);

  const savedPlan = live && kept ? shown : null;
  const order = [...layerKinds].filter((each) => !savedPlan || each !== kind);
  if (pointed && !isOwnChart(pointed)) order.unshift(pointed);
  const answers = useTypePictures({ projectId, wanted, order, idle: idle && known, drawn: shown && !kept ? { kind, plan: shown } : null });
  const planOf = (each: LayerKind) => (each === kind && savedPlan) || (live ? answers[each]?.plan ?? null : null);
  const isCurrent = (each: LayerKind) => (each === kind && savedPlan !== null) || answers[each]?.of === wanted[each];

  // One that was taken stays until the figure is drawn, so that the old one does not come back between.
  if (taken && (settled || taken !== kind)) setTaken(null);
  const large = pointed ?? taken;
  const preview = large && !isOwnChart(large) && !(large === kind && settled) && isCurrent(large) ? planOf(large) : null;

  const types = chartTypes({ mapping, refused: live ? Object.fromEntries(layerKinds.flatMap((each) => answers[each]?.refusal ? [[each, answers[each].refusal]] : [])) : {} })
    .map((type) => ({ ...type, plan: isOwnChart(type.key) || type.lacks ? null : planOf(type.key), current: isOwnChart(type.key) || isCurrent(type.key) }));
  return {
    preview: preview && !isOwnChart(large) ? { kind: large!, plan: preview } : null,
    strip: {
      types: held ? held.map((key) => types.find((type) => type.key === key)!) : types, chosen: kind, ready: known,
      onPoint: setPointed, onInside: (inside: boolean) => setHeld(inside ? (old) => old ?? types.map(({ key }) => key) : null),
      onTake: (key: ChartTypeKey) => { if (isOwnChart(key) || key === kind) return; setTaken(key); onTake(key); },
    },
  };
}
