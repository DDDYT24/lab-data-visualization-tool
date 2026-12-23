"use client";

import TableRowsOutlinedIcon from "@mui/icons-material/TableRowsOutlined";
import { Alert, Box, Button, ButtonBase, Skeleton, Stack, Typography } from "@mui/material";
import type { Theme } from "@mui/material/styles";
import { useQuery } from "@tanstack/react-query";
import { useLocale, useTranslations } from "next-intl";
import Link from "next/link";

import type { ProjectSummary } from "@/domain/api-contract";
import { projectHref } from "@/lib/research-navigation";
import { labvizApi } from "@/lib/api/labviz-api";

import { focusRing, moves, still } from "@/components/common/styles";

const SHOWN = 4;

export function useRecentProjects() {
  const auth = useQuery({ queryKey: ["auth-state"], queryFn: () => labvizApi.getAuthState() });
  const allowed = auth.data?.authenticated === true;
  const projects = useQuery({
    queryKey: ["projects"], queryFn: ({ signal }) => labvizApi.listProjects(signal), enabled: allowed, retry: false,
    // Work in a project changes its picture and its place here.
    refetchOnMount: "always",
  });
  return {
    recent: [...(projects.data?.projects ?? [])].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)).slice(0, SHOWN),
    loading: auth.isPending || (allowed && projects.isPending),
    failed: Boolean(auth.error || projects.error),
    retry: () => void (allowed ? projects.refetch() : auth.refetch()),
  };
}

function useMoment() {
  const locale = useLocale();
  return (value: string) => {
    const date = new Date(value);
    const now = new Date();
    const days = Math.round((new Date(now).setHours(0, 0, 0, 0) - new Date(date).setHours(0, 0, 0, 0)) / 86_400_000);
    if (days === 0 || days === 1) {
      const day = new Intl.RelativeTimeFormat(locale, { numeric: "auto" }).format(-days, "day");
      return `${day} ${date.toLocaleTimeString(locale, { hour: "2-digit", minute: "2-digit", hour12: false })}`;
    }
    return date.toLocaleDateString(locale, { month: "short", day: "numeric", ...(date.getFullYear() !== now.getFullYear() && { year: "numeric" }) });
  };
}

/** A drawing the server stored, on its own white paper in both themes. */
export function Drawing({ src, whole, height }: { src: string; whole: boolean; height?: number }) {
  return <Box component="img" src={src} alt="" loading="lazy" decoding="async" sx={{
    // A single chart carries its table and notes below: the card shows the plot, at the top.
    display: "block", width: "100%", ...(height ? { height } : { aspectRatio: "1.6" }), objectFit: whole ? "contain" : "cover", objectPosition: whole ? "center" : "top",
  }} />;
}

// The paper is dimmed with its drawing, so that nothing flashes in the dark while the drawing loads.
export const paper = { bgcolor: "#fff", border: 1, borderColor: "divider", borderRadius: "8px", overflow: "hidden", filter: (theme: Theme) => theme.palette.mode === "dark" ? "brightness(.92)" : "none" };

export function RecentProjects({ recent, loading, failed, retry }: ReturnType<typeof useRecentProjects>) {
  const t = useTranslations("frontDoor");
  const moment = useMoment();
  return <Box component="section" aria-labelledby="recent-title" data-testid="recent-projects" sx={{ minWidth: 0 }}>
    <Stack direction="row" sx={{ alignItems: "center", justifyContent: "space-between", minHeight: 36, mb: 1 }}>
      <Typography component="h2" id="recent-title" sx={{ fontSize: 15, fontWeight: 650 }}>{t("recent")}</Typography>
      <Button component={Link} href="/history" prefetch={false} size="small" sx={{ color: "text.secondary" }}>{t("allProjects")}</Button>
    </Stack>
    {failed
      ? <Alert severity="warning" action={<Button color="inherit" size="small" onClick={retry}>{t("retry")}</Button>}>{t("recentError")}</Alert>
      : <Box component="ul" aria-busy={loading} sx={{ display: "grid", gap: 0.5, listStyle: "none", m: 0, p: 0 }}>
        {loading ? Array.from({ length: SHOWN }, (_, at) => <Stack key={at} component="li" direction="row" sx={{ gap: 1.75, p: 1, alignItems: "center" }}>
          <Skeleton variant="rounded" width={128} height={86} /><Skeleton width="45%" />
        </Stack>) : recent.map((project) => <li key={project.id}><RecentProject project={project} when={moment(project.updatedAt)} /></li>)}
      </Box>}
  </Box>;
}

function RecentProject({ project, when }: { project: ProjectSummary; when: string }) {
  return <ButtonBase component={Link} href={projectHref(project)} prefetch={false} data-testid="recent-project" sx={{
    display: "grid", gridTemplateColumns: "128px minmax(0, 1fr)", gap: 1.75, alignItems: "center", width: "100%", textAlign: "left",
    p: 1, borderRadius: "12px", transition: moves, "&:hover": { bgcolor: "action.hover", transform: "scale(1.02)" }, "&:active": { transform: "scale(.99)" },
    "&.Mui-focusVisible": focusRing, ...still,
  }}>
    {project.thumbnailUrl
      ? <Box sx={paper}><Drawing src={project.thumbnailUrl} whole={project.view !== "analysis"} height={84} /></Box>
      : <Box aria-hidden="true" sx={{ ...paper, bgcolor: "action.hover", filter: "none", height: 86, display: "grid", placeItems: "center", color: "text.secondary" }}><TableRowsOutlinedIcon /></Box>}
    <Box sx={{ minWidth: 0 }}>
      <Typography component="span" sx={{ display: "-webkit-box", WebkitLineClamp: 2, WebkitBoxOrient: "vertical", overflow: "hidden", overflowWrap: "anywhere", fontSize: 14, fontWeight: 600 }}>{project.title}</Typography>
      <Typography component="time" dateTime={project.updatedAt} sx={{ color: "text.secondary", display: "block", fontSize: 13, mt: 0.25 }}>{when}</Typography>
    </Box>
  </ButtonBase>;
}
