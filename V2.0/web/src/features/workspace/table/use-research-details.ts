"use client";

import { useState } from "react";

import type { ResearchPage, ResearchView } from "@/domain/research-preparation";
import { researchApi } from "@/lib/api/research-api";

import type { ResearchProject, Run } from "./use-research-project";

type Kind = "samples" | "observations";
const untouched = {
  expandedSections: {} as Record<string, boolean>, rawValues: false, rowSearch: "",
  kind: "filter", field: "", values: "", nameField: "measurement", valueField: "reading", targetUnit: "V",
  selected: "", reason: "", pageOffsets: {} as Partial<Record<Kind, number>>,
};
export type DetailsForm = typeof untouched;

/** What the user has chosen and typed around the data, and the pages of them that were turned to. */
export function useResearchDetails(projectId: string) {
  const [form, setForm] = useState<DetailsForm>(untouched);
  const [pages, setPages] = useState<Partial<Record<Kind, ResearchPage & { key: string }>>>({});
  const [wanted, setWanted] = useState<string | null>(null);
  const change = (next: Partial<DetailsForm>) => setForm((old) => ({ ...old, ...next }));
  return {
    form, change, pages,
    /** The role whose field is to get the focus, once it is there. */
    wanted, lookFor: setWanted,
    /** The rows and what was chosen among them belong to the revision before. */
    reset() { setPages({}); change({ selected: "", pageOffsets: {} }); },
    restore(draft: DetailsForm, view: ResearchView | null, run: Run) {
      const offsets = draft.pageOffsets ?? {};
      setPages({}); // Old preview capabilities are never restored.
      setForm(Object.fromEntries(Object.entries(untouched).map(([key, value]) => [key, draft[key as keyof DetailsForm] ?? value])) as DetailsForm);
      const revision = view?.revisionId;
      const kinds = (["samples", "observations"] as const).filter((kind) => Number.isInteger(offsets[kind]) && offsets[kind]! > 0 && offsets[kind]! < 100000);
      if (revision && kinds.length) void run(async () => setPages(Object.fromEntries(await Promise.all(kinds.map(async (kind) =>
        [kind, { ...await researchApi.page(projectId, kind, offsets[kind]!, revision), key: revision }] as const)))));
    },
    turn: (project: ResearchProject, kind: Kind, offset: number) => project.run(async () => {
      const { view, preview } = project;
      const result = await researchApi.page(projectId, kind, offset, view?.revisionId ?? null, preview?.token);
      setPages((old) => ({ ...old, [kind]: { ...result, key: preview?.token ?? view?.revisionId ?? "" } }));
      setForm((old) => ({ ...old, selected: "", ...(!preview && { pageOffsets: { ...old.pageOffsets, [kind]: offset } }) }));
    }),
  };
}
export type ResearchDetails = ReturnType<typeof useResearchDetails>;
