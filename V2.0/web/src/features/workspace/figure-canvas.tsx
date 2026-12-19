"use client";

import { Alert, Box, Button, ButtonBase, LinearProgress } from "@mui/material";
import { useTranslations } from "next-intl";

import type { DrawnFigure, FigurePart } from "@/domain/research-figure-board";
import { LabVizApiError } from "@/lib/api/labviz-api";
import { useRefusalText } from "./use-refusal-text";

/** A part thinner than this on the screen is still easy to point at. */
const MIN_TARGET = 24;
const percent = (share: number) => `${share * 100}%`;
export const samePart = (a: FigurePart | null, b: FigurePart) => !!a && a.kind === b.kind && a.panel === b.panel && a.note === b.note;

/** The draft as it will be saved. Its parts are buttons that open the field which sets them. */
export function FigureCanvas({ drawn, drawing, error, selected, onSelect, onRetry, onUndo }: {
  drawn: DrawnFigure | null; drawing: boolean; error: unknown;
  selected: FigurePart | null; onSelect: (part: FigurePart) => void; onRetry: () => void; onUndo?: () => void;
}) {
  const t = useTranslations("figureCanvas");
  const refusalText = useRefusalText();
  // The service refuses a draft it cannot draw; anything else may work the next time.
  const refused = error instanceof LabVizApiError && error.status === 422;
  const area = (part: FigurePart) => part.box[2] * part.box[3];
  return <Box data-testid="figure-canvas">
    {error !== null && <Alert severity="error" sx={{ mb: 1 }} action={refused ? onUndo && <Button color="inherit" onClick={onUndo}>{t("undo")}</Button>
      : <Button color="inherit" onClick={onRetry}>{t("retry")}</Button>}>
      {refused ? `${t(drawn ? "failedKept" : "failed")} ` : ""}{refusalText(error)}
    </Alert>}
    <Box aria-busy={drawing} sx={{ position: "relative", bgcolor: "white", border: "1px solid", borderColor: "divider", overflow: "hidden",
      aspectRatio: drawn ? `${drawn.width} / ${drawn.height}` : undefined, minHeight: drawn ? undefined : 160 }}>
      {drawing && <LinearProgress aria-label={t("drawing")} sx={{ position: "absolute", top: 0, left: 0, right: 0, height: 2, zIndex: 100 }} />}
      {drawn && <Box component="img" src={`data:image/png;base64,${drawn.image}`} alt={t("image")}
        sx={{ display: "block", width: "100%", height: "100%" }} />}
      {drawn && <Box role="group" aria-label={t("parts")}>
        {drawn.elements.map((part) => {
          const [left, top, width, height] = part.box;
          const chosen = samePart(selected, part);
          return <ButtonBase key={`${part.kind}:${part.panel}:${part.note}`} aria-pressed={chosen} onClick={() => onSelect(part)}
            aria-label={t(part.kind, { panel: part.panel ?? "", number: (part.note ?? 0) + 1 })}
            // A part that lies on a larger one takes the pointer.
            sx={{ position: "absolute", left: percent(left + width / 2), top: percent(top + height / 2), transform: "translate(-50%, -50%)",
              width: percent(width), height: percent(height), minWidth: MIN_TARGET, minHeight: MIN_TARGET, borderRadius: 0.5,
              zIndex: drawn.elements.filter((other) => area(other) > area(part)).length + 1,
              outline: "2px solid transparent", outlineOffset: -1, transition: "outline-color 120ms, background-color 120ms",
              "@media (prefers-reduced-motion: reduce)": { transition: "none" },
              "&:hover": { outlineColor: "rgba(21, 101, 192, 0.45)", bgcolor: "rgba(21, 101, 192, 0.05)" },
              // The image is white in both themes.
              "&.Mui-focusVisible, &[aria-pressed=true]": { outlineColor: "#1565c0" } }} />;
        })}
      </Box>}
    </Box>
  </Box>;
}
