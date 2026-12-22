"use client";

import { Alert, Box, ButtonBase, LinearProgress, Stack, Typography } from "@mui/material";
import { useQuery } from "@tanstack/react-query";
import { useLocale, useTranslations } from "next-intl";

import type { ExampleProject } from "@/domain/api-contract";
import { labvizApi } from "@/lib/api/labviz-api";

import { focusRing, moves, still } from "./styles";
import { Drawing, paper } from "./recent-projects";

export type Drawn = { slug: string; progress: number };

/** The examples as the figures they open as. */
export function ExampleCards({ drawn, disabled, error, onOpen }: {
  drawn: Drawn | null; disabled: boolean; error: string | null; onOpen: (example: ExampleProject) => void;
}) {
  const t = useTranslations("frontDoor");
  const locale = useLocale().startsWith("zh") ? "zh" : "en";
  const examples = useQuery({ queryKey: ["examples"], queryFn: ({ signal }) => labvizApi.listExamples(signal), staleTime: Infinity });
  const shown = examples.data?.examples ?? [];
  if (!shown.length) return null;

  return <Box component="section" aria-labelledby="examples-title" data-testid="examples" sx={{ gridColumn: "1 / -1", minWidth: 0 }}>
    <Stack direction="row" sx={{ alignItems: "baseline", gap: 1.25, mb: 1.25 }}>
      <Typography component="h2" id="examples-title" sx={{ fontSize: 15, fontWeight: 650 }}>{t("examples")}</Typography>
      <Typography sx={{ color: "text.secondary", fontSize: 13 }}>{t("synthetic")}</Typography>
    </Stack>
    {error && <Alert severity="error" sx={{ mb: 1.5 }}>{error}</Alert>}
    <Box sx={{
      display: "grid", alignItems: "start", gap: { xs: 1.5, sm: 2 }, gridTemplateColumns: { xs: "repeat(2, minmax(0, 1fr))", sm: "repeat(3, minmax(0, 1fr))", lg: "repeat(5, minmax(0, 1fr))" },
      "& > :last-child": { gridColumn: { xs: "span 2", sm: "auto" } },
      ...(!disabled && { "@media (hover: hover)": { "&:hover > :not(:hover)": { opacity: 0.55 } } }),
    }}>
      {shown.map((example) => {
        const title = example.title[locale];
        const drawing = drawn?.slug === example.slug ? drawn : null;
        return <ButtonBase key={example.slug} aria-label={title} aria-busy={Boolean(drawing)} disabled={disabled} onClick={() => onOpen(example)} sx={{
          display: "block", textAlign: "left", borderRadius: "10px", transition: moves, minWidth: 0,
          "&:hover": { transform: "scale(1.045)" }, "&:active": { transform: "scale(1.01)" }, "&.Mui-focusVisible": focusRing,
          ...(disabled && !drawing && { opacity: 0.55 }), ...still,
        }}>
          <Box sx={{ ...paper, position: "relative" }}>
            <Drawing src={`/examples/${encodeURIComponent(example.slug)}-${locale}.webp`} whole={example.view === "figures"} height={{ xs: 112, sm: 132, lg: 150 }} />
            {drawing && <LinearProgress aria-label={t("drawing", { title })} value={drawing.progress} variant={drawing.progress ? "determinate" : "indeterminate"}
              sx={{ position: "absolute", inset: "auto 0 0", height: 5 }} />}
          </Box>
          {/* The server's title says "(synthetic data)" for each; the heading says it once here. */}
          <Typography component="span" sx={{ display: "block", mt: 0.875, fontSize: 13.5, overflowWrap: "anywhere" }}>{title.replace(/\s*[（(][^（）()]*[）)]$/, "")}</Typography>
        </ButtonBase>;
      })}
    </Box>
  </Box>;
}
