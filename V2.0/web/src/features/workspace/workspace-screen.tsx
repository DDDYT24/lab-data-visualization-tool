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
import { useTranslations } from "next-intl";
import Link from "next/link";
import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";

import { ApiStatePanel } from "@/components/common/api-state-panel";
import { AppHeader, BAR_HEIGHT } from "@/components/layout/app-header";
import { useSaveProjectFile } from "@/components/common/save-project-file";
import { hasUnsavedDrafts, useDesktopDraft } from "@/components/layout/desktop-session";
import { handedOver } from "@/lib/handoff";
import { rememberResearchNavigation, researchTaskFromQuery, type ResearchTask } from "@/lib/research-navigation";
import { useRefusalText } from "@/lib/use-refusal-text";
import { type WorkflowStep, useWorkspaceStore } from "@/lib/workspace-store";

import { FileDifferences } from "./file-differences";
import { BarPlaces } from "./shared/bar-places";
import { ProjectTitle } from "./project-title";
import { useWorkspaceProject } from "./use-workspace-project";
import { WorkflowStepper } from "./classic/workflow-stepper";
import { getWorkspaceLoadingCopy } from "./workspace-loading-state";

const ImportStep = dynamic(() => import("./classic/import-step").then((module) => module.ImportStep));
const InspectStep = dynamic(() => import("./classic/inspect-step").then((module) => module.InspectStep));
const ResearchWorkspace = dynamic(() => import("./research-workspace").then((module) => module.ResearchWorkspace));
const ChartStep = dynamic(() => import("./classic/chart-step").then((module) => module.ChartStep));
const ExportStep = dynamic(() => import("./classic/export-step").then((module) => module.ExportStep));

export function WorkspaceScreen({
  initialProjectId,
  initialStep,
  initialResearchMode = false,
  initialResearchTask = "data",
  initialResearchDetails = false,
}: {
  initialProjectId?: string;
  initialStep?: WorkflowStep;
  initialResearchMode?: boolean;
  initialResearchTask?: ResearchTask;
  initialResearchDetails?: boolean;
}) {
  const t = useTranslations("workspace");
  const refusalText = useRefusalText();
  const projectFile = useSaveProjectFile();
  const [researchTask, setResearchTask] = useState(initialResearchTask);
  const [researchChosen, setResearchMode] = useState(initialResearchMode);
  const [researchOpened, setResearchOpened] = useState(initialResearchMode);
  const [quickPlotOpened, setQuickPlotOpened] = useState(!initialResearchMode);
  /** What came back in the draft of the quick plot may not be saved, also while nobody has opened it again. */
  const [quickPlotKept, setQuickPlotKept] = useState(false);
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
    // The quick plot does not say whether it is saved.
    unsaved: (quickPlotOpened || quickPlotKept) && !withoutFile,
    taskReferences: desktopStore.job ? [{kind:'import',id:desktopStore.job.id,stage:desktopStore.job.stage}] : [],
  }, draft => {
    // A draft from before 2.7 does not say so.
    setQuickPlotKept(draft.unsaved !== false);
    useWorkspaceStore.setState({selectedFile:draft.selectedFile,currentStep:draft.currentStep,chartSpec:draft.chartSpec,issueActions:draft.issueActions,issueActionPast:draft.issueActionPast,issueActionFuture:draft.issueActionFuture});
  }, loadStatus === "ready", uploading || loadStatus === "processing");
  useDesktopDraft(`navigation:${projectId ?? "new"}`, projectId, {}, {
    researchTask, researchMode, researchOpened, quickPlotOpened, unsaved: false,
  }, draft => {
    setResearchTask(researchTaskFromQuery(draft.researchTask)); setResearchMode(draft.researchMode);
    // Mount the selected mode first. DesktopSession retains the other mode's
    // drafts until it is opened, including across another idle checkpoint.
    setResearchOpened(draft.researchMode); setQuickPlotOpened(!draft.researchMode);
  }, loadStatus === "ready");
  const initialStepApplied = useRef(false);
  function switchWorkspace(next: boolean) {
    if (next) setResearchOpened(true);
    else setQuickPlotOpened(true);
    setResearchMode(next);
    rememberResearchNavigation(next);
  }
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
    return <>
      <AppHeader />
      <Container component="main" maxWidth="sm" sx={{ py: 12 }}>
        <Paper sx={{ border: 1, borderColor: "divider", p: 5, textAlign: "center" }}>
          <Stack spacing={2} sx={{ alignItems: "center" }}>
            <Typography component="h1" variant="h2">
              {t("startFileTitle")}
            </Typography>
            <Typography color="text.secondary">
              {t("startFileDescription")}
            </Typography>
            <Button component={Link} href="/?workspace=quick" startIcon={<ArrowBackRoundedIcon />} variant="contained">
              {t("returnToUpload")}
            </Button>
          </Stack>
        </Paper>
      </Container>
    </>;
  }

  const workspaceContent =
    loadStatus === "error" ? (
      <ApiStatePanel
        actionLabel={t("retry")}
        description={
          job?.stage === "failed"
            ? refusalText({ code: job.errorCode ?? "", message: job.message, params: job.errorParams })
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

  // A project that began with a file has both; the others open in the research workspace only.
  const both = loadStatus === "ready" && !!projectId && !withoutFile;
  const saveFile = (id: string) => projectFile.save({
    id, title: useWorkspaceStore.getState().title ?? file?.name ?? "project", unsaved: Boolean(handedOver(id)) || hasUnsavedDrafts(id),
  });
  return <BarPlaces bar={({ tabs, state, actions }) => <AppHeader
    menu={[
      ...(both ? [{ label: t(researchMode ? "backToQuickPlot" : "researchWorkspace"), onClick: () => switchWorkspace(!researchMode) }] : []),
      ...(loadStatus === "ready" && projectId ? [{ label: t("saveAsFile"), onClick: () => saveFile(projectId) }] : []),
    ]}>
    <Box sx={{ order: 1, flex: "1 1 60px", minWidth: 0, maxWidth: "max-content" }}><ProjectTitle fallback={file?.name ?? initialProjectId ?? ""} /></Box>
    <Box ref={tabs} sx={{ order: { xs: 4, lg: 2 }, display: "flex", alignItems: "center", gap: 1.5, minWidth: 0, flex: { xs: "1 1 auto", lg: "0 10 auto" }, "&:empty": { display: "none" } }} />
    {/* Takes the free room of the row, so that what follows stands at its end. */}
    <Box ref={state} sx={{ order: 2, ml: "auto", display: "flex", alignItems: "center", gap: 0.5, minWidth: 0, flex: "0 1 auto" }} />
    <Box ref={actions} sx={{ order: { xs: 5, lg: 3 }, display: "flex", alignItems: "center", gap: 1, flex: "none" }}>
      {!researchMode && <Chip label={t(storageMode === "saved-cloud" ? "storageSavedCloud" : storageMode === "local" || storageMode === "saved-local" ? "storageLocal" : "storageTemporary")} size="small" variant="outlined" />}
      {!researchMode && both && <Button variant="outlined" size="small" onClick={() => switchWorkspace(true)}>{t("researchWorkspace")}</Button>}
    </Box>
  </AppHeader>}>
    {/* Clipped: a figure keeps its width for a few frames after the window gets narrower. */}
    <Box component="main" sx={{ minHeight: `calc(100vh - ${BAR_HEIGHT}px)`, overflowX: "clip", ...(!researchMode && { display: "grid", gridTemplateColumns: { xs: "minmax(0, 1fr)", md: "188px minmax(0, 1fr)" }, borderTop: 1, borderColor: "divider" }) }}>
      <Box hidden={researchMode} sx={{ bgcolor: "background.paper", borderRight: { md: 1 }, borderColor: "divider", minWidth: 0 }}>
        <WorkflowStepper activeStep={currentStep} onChange={goToStep} />
      </Box>
      <Box sx={{ minWidth: 0, ...(researchMode ? { px: { xs: 1.5, sm: 2 }, pt: 0.5, pb: 1.5 } : { p: { xs: 2, md: 3 } }) }}>
        {loadStatus === "ready" && job && <FileDifferences key={job.id} job={job} />}
        {quickPlotOpened && !withoutFile && <Box hidden={researchMode}>{workspaceContent}</Box>}
        {/* Research routes answer 409 until the upload job ends; mount after it. */}
        {(researchOpened || withoutFile) && projectId && (!job || ["ready", "failed"].includes(job.stage)) && <Box hidden={!researchMode}>
          <ResearchWorkspace onTaskChange={setResearchTask} active={researchMode} initialTask={initialResearchTask} initialDetails={initialResearchDetails} key={projectId} projectId={projectId} />
        </Box>}
      </Box>
    </Box>
    {projectFile.dialog}
  </BarPlaces>;
}
