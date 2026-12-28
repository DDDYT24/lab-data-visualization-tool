import { useMemo, useState } from "react";

import { layerKinds, type LayerKind } from "@/domain/capabilities";
import { changedKind, chartChoices, type ChartData, type ChartSettings } from "@/domain/chart-settings";
import type { RenderPlan } from "@/domain/render-plan";
import type { ChartDraftSource, DrawnChart } from "@/domain/research-charts";
import { chartTypes, isOwnChart, type ChartTypeKey, type DataPlace } from "./chart-types";
import { useTypePictures } from "./use-type-pictures";

/**
 * The types of chart with a small drawing of each from the table, the one that is pointed at, and
 * its plan to show in the place of the figure. Pointing changes nothing; `onTake` takes one.
 */
export function useChartTypes({ projectId, source, place, data: { mapping, groups, levels, times, fitGroupCount }, onData, settings, language, known, live, idle, shown, kept, settled, onTake }: {
  projectId: string; source: ChartDraftSource | null; place: DataPlace; data: ChartData; onData: (data: DrawnChart["data"]) => void; settings: ChartSettings; language: "en" | "zh";
  /** Whether the columns of the data are known. Those of a saved chart are asked for here, with a drawing of its own type whatever its size. */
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
  const body = useMemo(() => source && JSON.stringify(source), [source]);
  const ofChart = !!source && "chartId" in source;
  const wanted = useMemo(() => {
    const inputs: Partial<Record<LayerKind, string>> = {};
    if (body && (known ? live : ofChart)) for (const each of known ? layerKinds : [kind]) {
      const { spec, missingRoles } = chartChoices({ ...settings, ...changedKind(settings, each) }, { mapping, groups, levels, times, fitGroupCount }, language);
      if (spec && !(known && missingRoles)) inputs[each] = `{"spec":${JSON.stringify(spec)},${body.slice(1)}`;
    }
    return inputs;
  }, [body, known, ofChart, live, kind, settings, mapping, groups, levels, times, fitGroupCount, language]);

  const savedPlan = live && kept ? shown : null;
  const order = [...layerKinds].filter((each) => !savedPlan || !known || each !== kind);
  if (pointed && !isOwnChart(pointed)) order.unshift(pointed);
  const answers = useTypePictures({ projectId, wanted, order, idle, onData: known ? undefined : onData, drawn: shown && !kept ? { kind, plan: shown } : null });
  const planOf = (each: LayerKind) => (each === kind && savedPlan) || (live ? answers[each]?.plan ?? null : null);
  const isCurrent = (each: LayerKind) => (each === kind && savedPlan !== null) || answers[each]?.of === wanted[each];

  // One that was taken stays until the figure is drawn, so that the old one does not come back between.
  if (taken && (settled || taken !== kind)) setTaken(null);
  const large = pointed ?? taken;
  const preview = large && !isOwnChart(large) && !(large === kind && settled) && isCurrent(large) ? planOf(large) : null;

  const types = chartTypes({ mapping, files: place === "files", refused: live ? Object.fromEntries(layerKinds.flatMap((each) => answers[each]?.refusal && !(savedPlan && each === kind) ? [[each, answers[each].refusal]] : [])) : {} })
    .map((type) => ({ ...type, plan: isOwnChart(type.key) || type.lacks ? null : planOf(type.key), current: isOwnChart(type.key) || isCurrent(type.key) }));
  return {
    preview: preview && !isOwnChart(large) ? { kind: large!, plan: preview } : null,
    strip: {
      types: held ? held.map((key) => types.find((type) => type.key === key)!) : types, chosen: kind, place,
      // The columns of an edited table are read again; those of its revision stand until then.
      ready: known || mapping !== null,
      onPoint: setPointed, onInside: (inside: boolean) => setHeld(inside ? (old) => old ?? types.map(({ key }) => key) : null),
      onTake: (key: ChartTypeKey) => { if (isOwnChart(key)) return; if (key !== kind) setTaken(key); onTake(key); },
    },
  };
}
