"use client";

import { useLocale } from "next-intl";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useWorkbooks } from "@/components/common/use-workbooks";
import { chartChoices } from "@/domain/chart-settings";
import { researchApi, type ExclusionAnswer, type WorkbookComparison } from "@/lib/api/research-api";
import { useWorkbookLinks, workbookFile, workbookTaken, type WorkbookLink } from "@/lib/workbook-links";

import type { ResearchProject } from "./use-research-project";

/** Where the table of a workbook is. */
type Place = { link: string; sheet: string | null; headerRow: number };
type Target = ExclusionAnswer["to"];
/** Which excluded value a question is about. */
export const questionKey = ({ row, column }: { row: number; column: number }) => `${row}:${column}`;
const NO_ANSWERS: ExclusionAnswer[] = [];
/** While somebody types, the workbook is compared again only when they pause. */
const PAUSE = 400;

/**
 * The workbook a project follows: what its last save changes in the data on the screen, and the
 * way to take that over. Only the desktop program can follow a file; elsewhere nothing is asked.
 */
export function useLinkedWorkbook(project: ResearchProject, fisher = false) {
  const { projectId, comparable: { origin, question, files }, entry, table } = project;
  // The test chosen for a count chart; the API uses it where the chart can, on either table.
  const counting = fisher && entry === "table" && table.tableType === "contingency" ? "fisher_exact" as const : undefined;
  const { settings } = project.editor;
  const language = useLocale().startsWith("zh") ? "zh" : "en";
  const { available, links, problem, choose, unlink } = useWorkbookLinks(projectId);
  const workbooks = useWorkbooks(projectId);
  const [chosen, setChosen] = useState<Place | null>(null);
  const [reading, setReading] = useState(false);
  const [failure, setFailure] = useState<unknown>(null);
  // The version whose notice the user has closed.
  const [closed, setClosed] = useState<string | null>(null);
  // What the user said of the excluded values, for one version and the data as they were then.
  const [replies, setReplies] = useState<{ of: object; version: string; questions: WorkbookComparison["questions"]; to: Record<string, Target> } | null>(null);
  const [found, setFound] = useState<{ for: object; answer?: WorkbookComparison; counting?: boolean; refusal?: unknown } | null>(null);

  const link = links.find(({ name }) => name === origin?.file) ?? links.at(-1);
  const id = link?.id, version = link?.copy?.sha256;
  const place = chosen?.link === id ? chosen : null;
  const sheet = (place ?? origin)?.sheet ?? null, headerRow = (place ?? origin)?.headerRow;
  const waits = !!version && headerRow !== undefined
    && (origin?.sha256 !== version || origin.sheet !== sheet || origin.headerRow !== headerRow);

  const said = replies && replies.of === question && replies.version === version ? replies : null;
  const answers = useMemo(() => said && said.questions.every((item) => questionKey(item) in said.to)
    ? said.questions.map((item) => ({ row: item.row, column: item.column, to: said.to[questionKey(item)]! })) : NO_ANSWERS, [said]);
  const asked = useMemo(() => waits && id && version && headerRow !== undefined
    ? { id, version, sheet, headerRow, question, files, settings, answers, counting, units: entry === "files" || !!table.replicates } : null,
  [waits, id, version, sheet, headerRow, question, files, settings, answers, counting, entry, table.replicates]);

  const latest = useRef({ project, link });
  useEffect(() => { latest.current = { project, link }; });
  const copy = useRef<{ version: string; file: File } | null>(null);
  // The user has just asked for this workbook: what replaces nothing is put in without a question.
  const direct = useRef(false);

  const take = useCallback((answer: WorkbookComparison, of: string) => {
    const { sha256, sheet: takenSheet, headerRow: takenRow } = answer.workbook;
    latest.current.project.takeWorkbook(answer);
    setChosen({ link: of, sheet: takenSheet, headerRow: takenRow });
    // Only the program's own note: the data say themselves which version they hold.
    void workbookTaken(of, sha256).catch(() => undefined);
  }, []);

  const shownBefore = useRef(false);
  useEffect(() => {
    if (!asked) { shownBefore.current = false; return; }
    const stop = new AbortController();
    const { signal } = stop;
    async function compare({ units, id: of, version: wanted, files: chosenFiles, settings: chart, counting: method, ...at }: NonNullable<typeof asked>) {
      try {
        if (copy.current?.version !== wanted) copy.current = { version: wanted, file: await workbookFile(latest.current.link!, signal) };
        const ask = { ...at.question, sheet: at.sheet, headerRow: at.headerRow, answers: at.answers, ...(method && { countMethod: method }) };
        const { file } = copy.current;
        const answer = await researchApi.compareWorkbook(projectId, file, ask, chosenFiles, signal);
        if (signal.aborted) return;
        const now = direct.current && !latest.current.project.busy;
        direct.current = false;
        if (now && (answer.first || answer.same)) { take(answer, of); return; }
        // The names in the data say what the chart is asked for; then its result comes as well.
        const choices = units && answer.data && !answer.same && !answer.questions.length && !answer.result?.refusal
          ? chartChoices(chart, { ...answer.data, fitGroupCount: answer.data.groups.length || 1 }, language) : null;
        const spec = choices && !choices.missingRoles ? choices.spec : null;
        setFound({ for: asked!, answer, counting: !!spec });
        if (!spec) return;
        const counted = await researchApi.compareWorkbook(projectId, file, { ...ask, spec }, chosenFiles, signal);
        if (!signal.aborted) setFound({ for: asked!, answer: counted });
      } catch (refusal) {
        if (signal.aborted) return;
        direct.current = false;
        setFound({ for: asked!, refusal });
      }
    }
    const timer = setTimeout(() => void compare(asked), shownBefore.current ? PAUSE : 0);
    shownBefore.current = true;
    return () => { clearTimeout(timer); stop.abort(); };
  }, [asked, projectId, language, take]);

  /** Look at the workbook as the user asked, first asking for the sheet and row it does not say. */
  async function open(of: WorkbookLink, again = false) {
    setReading(true); setFailure(null); setClosed(null);
    try {
      const file = await workbookFile(of);
      const at = await workbooks.placeIn(file, again);
      if (!at) return;
      direct.current = true;
      setChosen({ link: of.id, ...at });
    } catch (cause) { setFailure(cause); }
    finally { setReading(false); }
  }
  function choosing(locate?: WorkbookLink) {
    setFailure(null);
    choose.mutate(locate, {
      // A file found again goes on from the sheet and row the data were read from.
      onSuccess: (next) => { if (next && !(locate && (origin || place))) void open(next); },
      onError: setFailure,
    });
  }

  const current = asked && found?.for === asked;
  // What was found stays on the screen while it is counted anew.
  const answer = asked ? found?.answer : undefined;
  const refusal = current ? found.refusal : undefined;
  const questions = said?.questions ?? answer?.questions ?? [];
  const news = !!answer && !answer.same;
  return {
    available, link, sheet, origin, picker: workbooks.picker, marks: answer ? workbooks.marksOf(answer.marks) : [],
    problem, failure, choosing: choose.isPending, reading, refusal,
    /** Linked, and not yet looked at for these data. */
    idle: !!link && !!version && headerRow === undefined,
    news, closed: news && closed === version, answer, questions, replies: said?.to ?? {},
    counting: !current || !!found?.counting,
    ready: !!current && !!answer && !answer.questions.length && !project.busy,
    choose: () => choosing(), locate: () => link && choosing(link),
    open: (again?: boolean) => { if (link) void open(link, again); },
    unlink: () => { if (link) { setFailure(null); setChosen(null); unlink.mutate(link, { onError: setFailure }); } },
    close: () => setClosed(version ?? null), show: () => setClosed(null),
    reply: (of: { row: number; column: number }, to: Target) => {
      if (version) setReplies({ of: question, version, questions, to: { ...said?.to, [questionKey(of)]: to && { row: to.row, column: to.column } } });
    },
    take: () => { if (answer && id) take(answer, id); },
  };
}
export type LinkedWorkbook = ReturnType<typeof useLinkedWorkbook>;
