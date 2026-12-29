"use client";

import { Alert, Box, Button, LinearProgress, Paper, Typography } from "@mui/material";
import { useQueryClient } from "@tanstack/react-query";
import { useLocale, useTranslations } from "next-intl";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import type { ExampleProject, ProcessingJob } from "@/domain/api-contract";
import { refusals } from "@/domain/capabilities";
import type { ResearchTable } from "@/domain/research-preparation";
import { PROJECT_FILE, PROJECT_FILE_LIMIT_BYTES, WEB_FILE_LIMIT_BYTES } from "@/lib/file-policy";
import { forgetDesktopDraft, useDesktopDraft } from "@/components/layout/desktop-session";
import { handOver, keepStartCells, markPasted, useStartCells } from "@/lib/handoff";
import { pastedCells } from "@/lib/pasted-cells";
import { projectHref, researchHref } from "@/lib/research-navigation";
import { MAX_ROWS, newTableDraft, numericFirstRow, pasteInto, tableHasValues } from "@/domain/table-draft";
import { useRefusalText } from "@/lib/use-refusal-text";
import { RESEARCH_FILES } from "@/components/common/use-workbooks";
import { LabVizApiError, labvizApi } from "@/lib/api/labviz-api";

import { type Drawn, ExampleCards } from "./example-cards";
import { focusRing, moves, still, unseen } from "@/components/common/styles";
import { RecentProjects, useRecentProjects } from "./recent-projects";
import { emptyStart, StartTable, usedCells } from "./start-table";

const TABLE_FILES = /\.(csv|tsv|txt|xlsx|xlsm|xls)$/i;
const PRISM_FILES = /\.(pzfx|pzf|prism)$/i;
const CHOSEN = `${RESEARCH_FILES},.pzfx,${PROJECT_FILE}`;
const MOST_FILES = 5;
/** A project's title is shorter than the longest name Windows gives a file. */
const LONGEST_TITLE = 200;
const DRAFT = "home:table";

/** The home screen: every way of having data leads to the same workspace. */
export function HomeScreen() {
  const t = useTranslations("frontDoor");
  const tt = useTranslations("researchTable");
  const locale = useLocale().startsWith("zh") ? "zh" : "en";
  const refusalText = useRefusalText();
  const router = useRouter();
  const queryClient = useQueryClient();
  const projects = useRecentProjects();
  const chooser = useRef<HTMLInputElement>(null);
  const gone = useRef<AbortController>(null);
  const kept = useStartCells((state) => state.cells);
  // The cells a project is opened with stay on screen until it is.
  const [leaving, setLeaving] = useState<string[][] | null>(null);
  const cells = leaving ?? kept ?? emptyStart();
  const [dragging, setDragging] = useState(false);
  const [opening, setOpening] = useState(false);
  const [drawn, setDrawn] = useState<Drawn | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  // An opened project that is not all as in its file.
  const [differs, setDiffers] = useState<{ project: Parameters<typeof projectHref>[0]; params: Record<string, string | number> } | null>(null);
  const [error, setError] = useState<{ of: "table" | "examples"; text: string } | null>(null);
  const busy = opening || drawn !== null;
  const typed = cells.some((row) => row.some((cell) => cell.trim()));
  const alone = !projects.loading && !projects.failed && !projects.recent.length;

  useDesktopDraft(DRAFT, null, {}, { cells: kept }, (draft) => keepStartCells(draft.cells), true, busy);

  useEffect(() => {
    const unmounted = new AbortController();
    gone.current = unmounted;
    if (window.matchMedia("(pointer: fine)").matches) document.querySelector<HTMLInputElement>('[data-cell="0-0"]')?.focus({ preventScroll: true });
    return () => unmounted.abort();
  }, []);

  const open = (projectId: string, task: "data" | "analysis" | "figures") => go(researchHref(projectId, task));

  function go(href: string) {
    // Asked for again on the next visit: a list that comes now would push the table aside as it opens.
    void queryClient.invalidateQueries({ queryKey: ["projects"], refetchType: "none" });
    if (!gone.current?.signal.aborted) router.push(href);
  }

  async function start(work: () => Promise<void>) {
    if (busy) return;
    setError(null);
    setOpening(true);
    try {
      await work();
    } catch (cause) {
      setError({ of: "table", text: refusalText(cause) });
      setOpening(false);
    }
  }

  function openFiles(files: File[]) {
    if (!files.length || busy) return;
    const refuse = (code: string, params = {}) => setError({ of: "table", text: refusalText({ code, params, message: code }) });
    const [first] = files;
    if (files.length === 1 && first.name.toLowerCase().endsWith(PROJECT_FILE)) {
      if (first.size > PROJECT_FILE_LIMIT_BYTES) return refuse("project-file-size");
      return void start(() => openProjectFile(first));
    }
    const empty = files.find((file) => !file.size);
    const large = files.find((file) => file.size > WEB_FILE_LIMIT_BYTES);
    if (files.length > MOST_FILES) return refuse("file-count-limit");
    if (!(files.length === 1 && PRISM_FILES.test(first.name)) && !files.every((file) => TABLE_FILES.test(file.name))) return refuse("unsupported-research-format");
    if (empty) return setError({ of: "table", text: t("emptyFile", { file: empty.name }) });
    if (large) return refuse("single-file-limit", { file: large.name });
    void start(async () => {
      const { projectId } = await labvizApi.createTableProject({
        locale, table: null, title: [...(first.name.replace(/\.[^.]+$/, "") || first.name)].slice(0, LONGEST_TITLE).join(""), fileName: first.name,
      });
      handOver(projectId, { files });
      open(projectId, "data");
    });
  }

  /** Follows the job that fills a new project to its end. */
  async function filled(queued: ProcessingJob | null | undefined, tell: (progress: number) => void, signal?: AbortSignal) {
    let job = queued;
    while (job && job.stage !== "ready") {
      if (job.stage === "failed") throw { code: job.errorCode ?? "", message: job.message, params: job.errorParams };
      await new Promise((resolve) => setTimeout(resolve, 300));
      job = await labvizApi.getJob(job.id, signal);
      tell(job.progress);
    }
    return job;
  }

  async function openProjectFile(file: File) {
    const signal = gone.current?.signal;
    setDiffers(null);
    try {
      const { projectId, job: queued } = await labvizApi.openProjectFile(file, signal);
      const job = await filled(queued, setProgress, signal);
      // Asked anew: the list on screen may be from before the project.
      const project = (await labvizApi.listProjects(signal)).projects.find(({ id }) => id === projectId) ?? { id: projectId, view: "data" as const };
      if (job?.errorCode) {
        void queryClient.invalidateQueries({ queryKey: ["projects"] });
        setDiffers({ project, params: job.errorParams ?? {} });
        setOpening(false);
      } else go(projectHref(project));
    } catch (cause) {
      if (!signal?.aborted) throw cause;
    } finally {
      setProgress(null);
    }
  }

  function openTable(table: string[][] | Promise<string[][]>) {
    // The project has the cells now: they are not offered here again.
    const used = () => {
      setLeaving(cells);
      // Unless the person left, came back and typed something else meanwhile.
      if (useStartCells.getState().cells !== kept) return;
      keepStartCells(null);
      forgetDesktopDraft(DRAFT);
    };
    void start(async () => {
      const given = await table;
      if (given.length > MAX_ROWS + 1) throw { code: "row-limit", params: {}, message: "" };
      const draft = newTableDraft(tt);
      let refusal: ResearchTable["refusal"] = null;
      // Names and values are saved at once; anything else goes along as typed, to be put right there.
      if (tableHasValues(given) && !numericFirstRow(given)) {
        const { tableType, replicates, unit, xUnit, batchLabel } = draft;
        try {
          const { projectId } = await labvizApi.createTableProject({ locale, table: { tableType, replicates, unit, xUnit, cells: given, rowHeader: tt("templateFactorB") }, batchLabel });
          markPasted(projectId);
          used();
          return open(projectId, "data");
        } catch (cause) {
          if (!(cause instanceof LabVizApiError && cause.status === 422 && cause.code in refusals)) throw cause;
          refusal = { code: cause.code, message: cause.message, params: cause.params };
        }
      }
      const { projectId } = await labvizApi.createTableProject({ locale, table: null });
      if (given.length) handOver(projectId, { table: { ...draft, cells: given }, refusal, pasted: true });
      used();
      open(projectId, "data");
    });
  }

  async function openExample({ slug, view }: ExampleProject) {
    const signal = gone.current?.signal;
    setError(null);
    setDrawn({ slug, progress: 0 });
    try {
      const { projectId, job: queued } = await labvizApi.createExampleProject(slug, locale, undefined, signal);
      await filled(queued, (progress) => setDrawn({ slug, progress }), signal);
      open(projectId, view);
    } catch (cause) {
      if (signal?.aborted) return;
      setError({ of: "examples", text: refusalText(cause) });
      setDrawn(null);
    }
  }

  const notTable = () => setError({ of: "table", text: t("notTable") });

  const given = useRef({ openFiles, openTable, notTable, cells, busy });
  useEffect(() => { given.current = { openFiles, openTable, notTable, cells, busy }; });

  // A paste and a drop are taken anywhere on the screen.
  useEffect(() => {
    const files = (event: DragEvent) => event.dataTransfer?.types.includes("Files");
    const paste = (event: ClipboardEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      const cell = target?.closest<HTMLElement>("[data-cell]")?.dataset.cell;
      if (!event.clipboardData || (!cell && target?.closest("input, textarea, [contenteditable=true]")) || document.querySelector('[role="dialog"]')) return;
      const copied = [...event.clipboardData.files];
      const text = event.clipboardData.getData("text/plain");
      const block = /[\t\n\r]/.test(text.replace(/[\r\n]+$/, ""));
      // A word belongs in a cell; outside the grid it would go nowhere unsaid.
      if (!block && text.trim() && !cell && !given.current.busy) return given.current.notTable();
      if (!block && (text || !copied.length)) return;
      event.preventDefault();
      if (given.current.busy) return;
      if (!block) return given.current.openFiles(copied);
      const [row, column] = (cell ?? "0-0").split("-").map(Number);
      const before = usedCells(given.current.cells);
      const pasted = pastedCells(text, !before.length || row === 0);
      given.current.openTable(before.length ? pasted.then((block) => usedCells(pasteInto(before, block, row, column))) : pasted);
    };
    const over = (event: DragEvent) => {
      if (!files(event)) return;
      event.preventDefault();
      event.dataTransfer!.dropEffect = given.current.busy ? "none" : "copy";
      setDragging(!given.current.busy);
    };
    const leave = (event: DragEvent) => { if (!event.relatedTarget) setDragging(false); };
    const drop = (event: DragEvent) => {
      if (!files(event)) return;
      event.preventDefault();
      setDragging(false);
      given.current.openFiles([...event.dataTransfer!.files]);
    };
    window.addEventListener("paste", paste);
    window.addEventListener("dragover", over);
    window.addEventListener("dragleave", leave);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("paste", paste);
      window.removeEventListener("dragover", over);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("drop", drop);
    };
  }, []);

  const main = { bgcolor: "text.primary", color: "background.paper", borderColor: "text.primary", "&:hover": { bgcolor: "text.primary", borderColor: "text.primary", transform: "scale(1.03)" } };
  const button = {
    minHeight: 38, px: 1.75, borderRadius: "8px", whiteSpace: "nowrap", transition: moves,
    "&:hover": { transform: "scale(1.03)", bgcolor: "action.hover", borderColor: "text.secondary" }, "&:active": { transform: "scale(.97)" }, "&.Mui-focusVisible": focusRing,
  };
  const plain = { ...button, color: "text.primary", borderColor: "divider", ...still };
  const strong = { ...button, ...main, "&.Mui-disabled": { bgcolor: "text.primary", color: "background.paper", opacity: 0.5 }, ...still };

  return <Box sx={{
    display: "grid", maxWidth: 1320, mx: "auto", px: { xs: 2, sm: 3 }, py: { xs: 2, sm: 3 }, columnGap: 3.5, rowGap: 2.75, alignItems: "start",
    gridTemplateColumns: { xs: "minmax(0, 1fr)", md: alone ? "minmax(0, 1fr)" : "minmax(0, 1.65fr) minmax(300px, 1fr)" },
  }}>
    <Typography component="h1" sx={unseen}>{t("heading")}</Typography>
    <Box sx={{ minWidth: 0 }}>
      <Paper id="import" component="section" aria-label={t("grid")} data-testid="home-dropzone" elevation={0} sx={{
        position: "relative", overflow: "hidden", border: 1, borderColor: dragging ? "text.primary" : "divider", borderRadius: "14px",
        transition: moves, transform: dragging ? "scale(1.012)" : "none", ...still,
      }}>
        <StartTable cells={cells} onChange={keepStartCells} disabled={busy} />
        {opening && <LinearProgress aria-label={t("opening")} {...(progress !== null && { variant: "determinate", value: progress })} sx={{ position: "absolute", inset: "0 0 auto", height: 3 }} />}
        <Box sx={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 1.25, p: 1.5 }}>
          <Button variant="outlined" disabled={busy} sx={typed ? plain : strong} onClick={() => chooser.current?.click()}>{t("openFile")}</Button>
          <Button variant="outlined" disabled={busy} sx={typed ? strong : plain} onClick={() => openTable(usedCells(cells))}>{t(typed ? "useTable" : "emptyTable")}</Button>
          <Typography component="span" sx={{ color: "text.secondary", display: { xs: "none", sm: "inline" }, fontSize: 13, wordSpacing: 6 }}>.xlsx .csv .tsv .txt .pzfx {PROJECT_FILE}</Typography>
          <input ref={chooser} type="file" hidden multiple accept={CHOSEN} aria-label={t("fileInput")} onChange={(event) => {
            const files = [...(event.currentTarget.files ?? [])];
            event.currentTarget.value = "";
            openFiles(files);
          }} />
        </Box>
      </Paper>
      <Box role="status" sx={unseen}>{opening ? t("opening") : ""}</Box>
      {error?.of === "table" && <Alert severity="error" sx={{ mt: 1.5 }} onClose={() => setError(null)}>{error.text}</Alert>}
      {differs && <Alert severity="warning" sx={{ mt: 1.5 }} onClose={() => setDiffers(null)}
        action={<Button color="inherit" size="small" onClick={() => router.push(projectHref(differs.project))}>{t("openProject")}</Button>}>
        {!!differs.params.changed && <div>{t("fileChanged", differs.params)}</div>}
        {!!differs.params.missing && <div>{t("fileMissing", differs.params)}</div>}
      </Alert>}
    </Box>
    {!alone && <RecentProjects {...projects} />}
    <ExampleCards drawn={drawn} disabled={busy} error={error?.of === "examples" ? error.text : null} onOpen={(example) => void openExample(example)} />
  </Box>;
}
