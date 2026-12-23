"use client";

import { useEffect, useRef, useState } from "react";
import { useTranslations } from "next-intl";
import { Alert, Box, Button, CircularProgress } from "@mui/material";
import CheckRoundedIcon from "@mui/icons-material/CheckRounded";
import ContentCopyRoundedIcon from "@mui/icons-material/ContentCopyRounded";

import { copyImage } from "@/lib/copy-image";
import { unseen } from "@/components/common/styles";
import { saveBlob } from "@/features/workspace/shared/tiff-download";
import { researchChartApi } from "@/lib/api/research-chart-api";
import { useRefusalText } from "@/lib/use-refusal-text";

/** How long the tick stands. */
const DONE_MS = 2000;

type State = { phase: "idle" | "copying" | "done" } | { phase: "refused"; picture: Blob } | { phase: "failed"; cause: unknown };

/** A saved chart, or the draft on the screen (a `ChartDraftInput` as JSON). */
export type FigureSource = { chart: string } | { draft: string };

/**
 * Copies the figure as the server draws it for a slide, saving nothing. What went wrong is said
 * below the bar the button stands in. `away`: another part of the screen is shown, without the
 * button; a copy that was begun is finished all the same, and told when it fails.
 */
export function CopyFigure({ projectId, source, away = false }: { projectId: string; source: FigureSource | null; away?: boolean }) {
  const t = useTranslations("researchChart");
  const refusalText = useRefusalText();
  const [state, setState] = useState<State>({ phase: "idle" });
  const { phase } = state;
  // A session of its own: a copy and the drafts of the editor do not end each other.
  const [session] = useState(() => crypto.randomUUID());
  const sequence = useRef(0);
  /** The number of the draft the server is drawing. */
  const drawing = useRef<number | null>(null);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (drawing.current !== null) void researchChartApi.cancelDraft(projectId, session, drawing.current).catch(() => { /* It ends by itself, only later. */ });
    };
  }, [projectId, session]);
  useEffect(() => {
    if (phase !== "done") return;
    const timer = setTimeout(() => setState({ phase: "idle" }), DONE_MS);
    return () => clearTimeout(timer);
  }, [phase]);

  async function copy() {
    if (phase === "copying" || !source) return;
    setState({ phase: "copying" });
    if ("draft" in source) drawing.current = ++sequence.current;
    const picture = "chart" in source ? researchChartApi.picture(projectId, source.chart)
      : researchChartApi.draftPicture(projectId, session, sequence.current, source.draft);
    const next: State = await copyImage(picture).then(async (copied) => copied ? { phase: "done" } as const : { phase: "refused", picture: await picture } as const,
      (cause: unknown) => ({ phase: "failed", cause }) as const);
    drawing.current = null;
    if (mounted.current) setState(next);
  }

  return <>
    {!away && <Button size="small" variant="outlined" disabled={!source} aria-busy={phase === "copying"} onClick={() => void copy()}
      startIcon={phase === "copying" ? <CircularProgress size={18} color="inherit" aria-hidden />
        : phase === "done" ? <CheckRoundedIcon sx={{ "@keyframes labviz-tick": { from: { opacity: 0, transform: "scale(0.5)" } },
          animation: "labviz-tick 220ms cubic-bezier(0.34, 1.56, 0.64, 1)", "@media (prefers-reduced-motion: reduce)": { animation: "none" } }} />
          : <ContentCopyRoundedIcon />}>{t("copyFigure")}</Button>}
    <Box component="span" role="status" sx={unseen}>{phase === "copying" ? t("copying") : phase === "done" ? t("copied") : ""}</Box>
    {/* Under the bar the button stands in, at its end: the bar keeps its height. */}
    {(state.phase === "refused" || state.phase === "failed") && <Box sx={{ position: "absolute", top: "100%", right: 16, mt: 0.5, width: "min(440px, calc(100vw - 32px))", borderRadius: "10px", bgcolor: "background.paper", boxShadow: 6 }}>
    {state.phase === "refused" && <Alert severity="warning" onClose={() => setState({ phase: "idle" })}
      action={<Button color="inherit" size="small" onClick={() => { saveBlob(state.picture, "figure.png"); setState({ phase: "idle" }); }}>{t("downloadFigure")}</Button>}>
      {t("copyRefused")}</Alert>}
    {state.phase === "failed" && <Alert severity="error" onClose={() => setState({ phase: "idle" })}>
      {t("notCopied", { reason: refusalText(state.cause) })}</Alert>}
    </Box>}
  </>;
}
