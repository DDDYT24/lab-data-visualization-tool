"use client";

import { Alert, InputBase, Typography } from "@mui/material";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslations } from "next-intl";
import { useState } from "react";

import { labvizApi } from "@/lib/api/labviz-api";
import { useRefusalText } from "@/lib/use-refusal-text";
import { useWorkspaceStore } from "@/lib/workspace-store";

/** The project's name. One without a file is renamed in place; another is named by its quick plot. */
export function ProjectTitle({ fallback }: { fallback: string }) {
  const t = useTranslations("workspace");
  const refusalText = useRefusalText();
  const queryClient = useQueryClient();
  const projectId = useWorkspaceStore((state) => state.projectId);
  const title = useWorkspaceStore((state) => state.title);
  const renamed = useWorkspaceStore((state) => state.sourceKind) !== "file" && title !== null;
  const [typed, setTyped] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const font = { fontWeight: 650, fontSize: 15 };

  async function rename() {
    const next = typed?.trim();
    setTyped(null);
    if (!next || next === title || !projectId) return;
    setError(null);
    useWorkspaceStore.setState({ title: next });
    try {
      await labvizApi.renameProject(projectId, next);
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
    } catch (cause) {
      if (useWorkspaceStore.getState().projectId === projectId) useWorkspaceStore.setState({ title });
      setError(cause);
    }
  }

  return <>
    <Typography component="h1" noWrap sx={{ ...font, lineHeight: 1.6 }}>
      {renamed ? <InputBase value={typed ?? title}
        onChange={(event) => setTyped(event.target.value)}
        onBlur={() => void rename()}
        onKeyDown={(event) => {
          if (event.nativeEvent.isComposing) return;
          if (event.key === "Enter") (event.target as HTMLInputElement).blur();
          if (event.key === "Escape") setTyped(null);
        }}
        inputProps={{ "aria-label": t("projectName"), maxLength: 200 }}
        sx={{
          ...font, maxWidth: "100%", borderRadius: 1.5,
          transition: "background-color 150ms", "&:hover, &.Mui-focused": { bgcolor: "action.hover" },
          "& input": { fieldSizing: "content", minWidth: 40, maxWidth: 260, height: "auto", px: 1, py: 0.25, textOverflow: "ellipsis" },
          "&.Mui-focused": { outline: "2px solid", outlineColor: "primary.main" },
        }} /> : title ?? fallback}
    </Typography>
    {error !== null && <Alert severity="error" sx={{ position: "absolute", top: "100%", left: 16, zIndex: 11 }} onClose={() => setError(null)}>{refusalText(error)}</Alert>}
  </>;
}
