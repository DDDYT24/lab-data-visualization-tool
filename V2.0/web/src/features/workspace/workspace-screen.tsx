"use client";

import ArrowBackRoundedIcon from "@mui/icons-material/ArrowBackRounded";
import {
  Box,
  Button,
  Chip,
  Container,
  LinearProgress,
  Paper,
  Stack,
  Typography,
} from "@mui/material";
import { useLocale, useTranslations } from "next-intl";
import Link from "next/link";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useRef, useState } from "react";
import { useInterfaceMode } from "@/components/layout/interface-mode";

import { ApiStatePanel } from "@/components/common/api-state-panel";
import { WorkflowStepper } from "@/components/common/workflow-stepper";

import { ProjectTitle } from "./project-title";
import { FigureStatus } from "./figure-status";
import type { FigureWorkspaceState } from "./figure-workspace-state";
import { rememberResearchNavigation, researchTaskFromQuery, workspaceModeEvent, type ResearchTask } from "@/lib/research-navigation";
import { useRefusalText } from "./use-refusal-text";
import { useWorkspaceProject } from "./use-workspace-project";
import { getWorkspaceLoadingCopy } from "./workspace-loading-state";
import { type WorkflowStep, useWorkspaceStore } from "./workspace-store";
import { useDesktopDraft } from "./desktop-session";

const ImportStep = dynamic(() => import("./import-step").then((module) => module.ImportStep));
const InspectStep = dynamic(() => import("./inspect-step").then((module) => module.InspectStep));
const ResearchWorkspace = dynamic(() => import("./research-workspace").then((module) => module.ResearchWorkspace));
const ChartStep = dynamic(() => import("./chart-step").then((module) => module.ChartStep));
const ExportStep = dynamic(() => import("./export-step").then((module) => module.ExportStep));

export function WorkspaceScreen({
  initialProjectId,
  initialStep,
  initialResearchMode = false,
  initialResearchTask = "data",
}: {
  initialProjectId?: string;
  initialStep?: WorkflowStep;
  initialResearchMode?: boolean;
  initialResearchTask?: ResearchTask;
}) {
  const t = useTranslations("workspace");
  const refusalText = useRefusalText();
  const locale = useLocale();
  const overview = useInterfaceMode().mode === "overview";
  const [figureState, setFigureState] = useState<FigureWorkspaceState | null>(null);
  const [researchTask, setResearchTask] = useState(initialResearchTask);
  const [researchChosen, setResearchMode] = useState(initialResearchMode);
  const [researchOpened, setResearchOpened] = useState(initialResearchMode);
  const [quickPlotOpened, setQuickPlotOpened] = useState(!initialResearchMode);
  const projectId = useWorkspaceStore((state) => state.projectId);
  const file = useWorkspaceStore((state) => state.selectedFile);
  const currentStep = useWorkspaceStore((state) => state.currentStep);
  const storageMode = useWorkspaceStore((state) => state.storageMode);
  const goToStep = useWorkspaceStore((state) => state.goToStep);
  const { job, loadError, loadStatus, preview, quality, reimport, retry, uploading } =
    useWorkspaceProject(initialProjectId);
  // A project that began with a table has nothing to quick plot, only the research workspace.
  const withoutFile = loadStatus === "ready" && !preview;
  const researchMode = researchChosen || withoutFile;
  const loadingCopy = getWorkspaceLoadingCopy(uploading, job);
  const desktopStore = useWorkspaceStore();
  useDesktopDraft(`workspace:${projectId ?? "new"}`, projectId, { project: desktopStore.currentRevisionId }, {
    selectedFile: desktopStore.selectedFile, currentStep, chartSpec: desktopStore.chartSpec,
    issueActions: desktopStore.issueActions, issueActionPast: desktopStore.issueActionPast,
    issueActionFuture: desktopStore.issueActionFuture,
    taskReferences: desktopStore.job ? [{kind:'import',id:desktopStore.job.id,stage:desktopStore.job.stage}] : [],
  }, draft => useWorkspaceStore.setState({selectedFile:draft.selectedFile,currentStep:draft.currentStep,chartSpec:draft.chartSpec,issueActions:draft.issueActions,issueActionPast:draft.issueActionPast,issueActionFuture:draft.issueActionFuture}), loadStatus === "ready", uploading || loadStatus === "processing");
  useDesktopDraft(`navigation:${projectId ?? "new"}`, projectId, {}, {
    researchTask, researchMode, researchOpened, quickPlotOpened,
  }, draft => {
    setResearchTask(researchTaskFromQuery(draft.researchTask)); setResearchMode(draft.researchMode);
    // Mount the selected mode first. DesktopSession retains the other mode's
    // drafts until it is opened, including across another idle checkpoint.
    setResearchOpened(draft.researchMode); setQuickPlotOpened(!draft.researchMode);
  }, loadStatus === "ready");
  const initialStepApplied = useRef(false);
  const switchWorkspace = useCallback((next: boolean) => {
    if (next) setResearchOpened(true);
    else setQuickPlotOpened(true);
    setResearchMode(next);
    rememberResearchNavigation(next);
  }, []);
  useEffect(() => {
    const navigate = (event: Event) => {
      if (event instanceof CustomEvent && typeof event.detail === "boolean") switchWorkspace(event.detail);
    };
    window.addEventListener(workspaceModeEvent, navigate);
    return () => window.removeEventListener(workspaceModeEvent, navigate);
  }, [switchWorkspace]);
  const loadingText = uploading && job?.stage !== "ready"
    ? {
        title: t("loadingUploadTitle"),
        description: t("loadingUploadDescription"),
      }
    : job?.stage === "queued"
      ? {
          title: t("loadingQueueTitle"),
          description: t("loadingQueueDescription"),
        }
      : job?.stage === "parsing"
        ? {
            title: t("loadingParseTitle"),
            description: t("loadingParseDescription"),
          }
        : job?.stage === "profiling"
          ? {
              title: t("loadingProfileTitle"),
              description: t("loadingProfileDescription"),
            }
          : {
              title: t("loadingDefaultTitle"),
              description: t("loadingDefaultDescription"),
            };

  useEffect(() => {
    if (
      initialStep &&
      !initialStepApplied.current &&
      loadStatus === "ready" &&
      preview &&
      quality
    ) {
      initialStepApplied.current = true;
      goToStep(initialStep);
    }
  }, [goToStep, initialStep, loadStatus, preview, quality]);

  if (!file && !initialProjectId) {
    return (
      <Container maxWidth="sm" sx={{ py: 12 }}>
        <Paper sx={{ border: 1, borderColor: "divider", p: 5, textAlign: "center" }}>
          <Stack spacing={2} sx={{ alignItems: "center" }}>
            <Typography component="h1" variant="h2">
              {t("startFileTitle")}
            </Typography>
            <Typography color="text.secondary">
              {t("startFileDescription")}
            </Typography>
            <Button component={Link} href="/" startIcon={<ArrowBackRoundedIcon />} variant="contained">
              {t("returnToUpload")}
            </Button>
          </Stack>
        </Paper>
      </Container>
    );
  }

  const workspaceContent =
    loadStatus === "error" ? (
      <ApiStatePanel
        actionLabel={t("retry")}
        description={
          job?.stage === "failed"
            ? refusalText({ code: job.errorCode ?? "", message: job.message })
            : loadError ?? t("loadFailed")
        }
        kind="error"
        onAction={retry}
        secondaryAction={
          <Button component={Link} href="/?workspace=quick" variant="text">
            {t("chooseAnotherFile")}
          </Button>
        }
        title={t("unavailableTitle")}
      />
    ) : !preview || !quality ? (
      <Stack spacing={2}>
        <ApiStatePanel
          description={loadingText.description}
          kind="loading"
          title={loadingText.title}
        />
        <LinearProgress
          aria-label={t("processingProgress")}
          value={loadingCopy.progress}
          variant="determinate"
        />
      </Stack>
    ) : currentStep === "import" ? (
      <ImportStep
        key={projectId ?? "new"}
        active={!researchMode}
        onContinue={() => goToStep("inspect")}
        onReimport={reimport}
      />
    ) : currentStep === "inspect" ? (
      <InspectStep
        active={!researchMode}
        onBack={() => goToStep("import")}
        onContinue={() => goToStep("chart")}
      />
    ) : currentStep === "chart" ? (
      <ChartStep
        active={!researchMode}
        onBack={() => goToStep("inspect")}
        onContinue={() => goToStep("export")}
      />
    ) : (
      <ExportStep active={!researchMode} onBack={() => goToStep("chart")} />
    );

  return (
    <Container disableGutters maxWidth={false}>
      <Paper
        square
        sx={{
          border: 0,
          minHeight: "calc(100vh - 64px)",
          // Not "hidden", which would hold the sticky columns.
          overflow: "clip",
        }}
      >
        <Stack
          direction={{ xs: "column", sm: "row" }}
          spacing={1.5}
          sx={{
            alignItems: { xs: "flex-start", sm: "center" },
            borderBottom: 1,
            borderColor: "divider",
            justifyContent: "space-between",
            px: { xs: 2, md: researchMode ? 2 : 3 },
            py: researchMode ? 1 : 2,
          }}
        >
          <Box sx={{ minWidth: 0 }}>
            <Typography color="text.secondary" variant="caption" sx={overview ? { display: "none" } : undefined}>
              {t("project")}
            </Typography>
            <ProjectTitle heading={overview} fallback={file?.name ?? initialProjectId ?? ""} />
          </Box>
          <Stack direction="row" spacing={1} sx={{ alignItems: "center", flexWrap: "wrap", gap: 1, maxWidth: "100%" }}>
            {loadStatus === "ready" && projectId && !withoutFile && <Button variant="outlined"
              onClick={() => switchWorkspace(!researchMode)}>
              {researchMode ? (locale.startsWith("zh") ? "返回快速出图" : "Back to quick plot")
                : (locale.startsWith("zh") ? "研究工作台" : "Research workspace")}
            </Button>}
            <Chip
              color="secondary"
              label={
                storageMode === "saved-cloud"
                  ? t("storageSavedCloud")
                  : storageMode === "local" || storageMode === "saved-local"
                    ? t("storageLocal")
                    : t("storageTemporary")
              }
              size="small"
              variant="outlined"
            />
            {overview && researchMode && researchTask === "figures" ? (figureState ? <FigureStatus state={figureState} compact /> : <Chip size="small" label={locale.startsWith("zh") ? "正在加载组合图…" : "Loading figure…"} />) : <Chip
              color={loadStatus === "ready" ? "success" : "default"}
              label={loadStatus === "ready" ? t("ready") : t("processing")}
              size="small"
              variant={loadStatus === "ready" ? "outlined" : "filled"}
            />}
          </Stack>
        </Stack>

        <Box
          sx={{
            display: "grid",
            gridTemplateColumns: researchMode ? "minmax(0, 1fr)" : {
              xs: "minmax(0, 1fr)",
              md: "188px minmax(0, 1fr)",
            },
          }}
        >
          <Box
            hidden={researchMode}
            sx={{
              bgcolor: "background.paper",
              borderRight: { md: 1 },
              borderColor: "divider",
              minWidth: 0,
            }}
          >
            <WorkflowStepper activeStep={currentStep} onChange={goToStep} />
          </Box>

          <Box
            sx={{
              bgcolor: "background.default",
              minWidth: 0,
              p: { xs: 2, md: overview || researchMode ? 2 : 3 },
            }}
          >
            {quickPlotOpened && !withoutFile && <Box hidden={researchMode}>{workspaceContent}</Box>}
            {/* Research routes answer 409 until the upload job ends; mount after it. */}
            {(researchOpened || withoutFile) && projectId && (!job || ["ready", "failed"].includes(job.stage)) && <Box hidden={!researchMode}>
              <ResearchWorkspace onFigureStateChange={setFigureState} onTaskChange={setResearchTask} active={researchMode} initialTask={initialResearchTask} key={projectId} projectId={projectId} />
            </Box>}
          </Box>
        </Box>
      </Paper>
    </Container>
  );
}
