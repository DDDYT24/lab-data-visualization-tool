"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslations } from "next-intl";
import { useCallback, useEffect, useRef } from "react";

import { LabVizApiError, labvizApi } from "@/lib/api/labviz-api";
import { useRefusalText } from "@/lib/use-refusal-text";
import { useWorkspaceStore } from "@/lib/workspace-store";

import {
  getUploadIdempotencyState,
  uploadRequestSignature,
  type UploadIdempotencyState,
} from "./upload-idempotency";

export function useWorkspaceProject(initialProjectId?: string) {
  const queryClient = useQueryClient();
  const t = useTranslations("workspace");
  const refusalText = useRefusalText();
  const errorMessage = useCallback(
    (error: unknown) => (error instanceof LabVizApiError ? refusalText(error) : t("loadFailed")),
    [refusalText, t],
  );
  const startedRef = useRef(false);
  const createUploadStateRef = useRef<UploadIdempotencyState | null>(null);
  const reimportUploadStateRef = useRef<UploadIdempotencyState | null>(null);
  const selectedFile = useWorkspaceStore((state) => state.selectedFile);
  const projectId = useWorkspaceStore((state) => state.projectId);
  const job = useWorkspaceStore((state) => state.job);
  const preview = useWorkspaceStore((state) => state.preview);
  const quality = useWorkspaceStore((state) => state.quality);
  const loadStatus = useWorkspaceStore((state) => state.loadStatus);
  const loadError = useWorkspaceStore((state) => state.loadError);
  const openProject = useWorkspaceStore((state) => state.openProject);
  const setSession = useWorkspaceStore((state) => state.setSession);
  const markProjectSaved = useWorkspaceStore((state) => state.markProjectSaved);
  const hydrateWorkspace = useWorkspaceStore((state) => state.hydrateWorkspace);
  const setJob = useWorkspaceStore((state) => state.setJob);
  const setWorkspaceData = useWorkspaceStore(
    (state) => state.setWorkspaceData,
  );
  const setLoadError = useWorkspaceStore((state) => state.setLoadError);
  const selectFile = useWorkspaceStore((state) => state.selectFile);

  useEffect(() => {
    if (initialProjectId && projectId !== initialProjectId) {
      openProject(initialProjectId);
    }
  }, [initialProjectId, openProject, projectId]);

  const projectQuery = useQuery({
    queryKey: ["project", initialProjectId],
    queryFn: ({ signal }) =>
      labvizApi.getProjectWorkspace(initialProjectId!, signal),
    enabled: Boolean(initialProjectId),
    // The workspace is edited after this answer, so a copy of it would open the project as it was.
    gcTime: 0,
  });

  useEffect(() => {
    if (projectQuery.data) hydrateWorkspace(projectQuery.data);
  }, [hydrateWorkspace, projectQuery.data]);

  const createMutation = useMutation({
    mutationFn: async () => {
      if (!selectedFile) throw new Error("No file selected");
      if (selectedFile.isSample) {
        return selectedFile.sampleSlug
          ? labvizApi.createCatalogSampleProject(selectedFile.sampleSlug)
          : labvizApi.createSampleProject();
      }
      if (!selectedFile.sourceFile) {
        throw new Error("The selected file is no longer available.");
      }
      const options = {
        sheetName: selectedFile.sheetName,
        headerRow: selectedFile.headerRow,
        experimentTitle: selectedFile.experimentTitle,
        runLabel: selectedFile.runLabel,
        replicateId: selectedFile.replicateId,
        batchId: selectedFile.batchId,
        experimentRunId: selectedFile.experimentRunId,
      };
      const signature = uploadRequestSignature(selectedFile.sourceFile, options);
      const state = getUploadIdempotencyState(
        createUploadStateRef.current,
        signature,
      );
      createUploadStateRef.current = state;
      return labvizApi.createProject(selectedFile.sourceFile, {
        ...options,
        idempotencyKey: state.key,
      });
    },
    onSuccess: (session) => {
      createUploadStateRef.current = null;
      setSession(session);
      window.history.replaceState(
        window.history.state,
        "",
        `/workspace/${encodeURIComponent(session.projectId)}${window.location.search}`,
      );
    },
    onError: (error) => setLoadError(errorMessage(error)),
  });

  useEffect(() => {
    if (
      !initialProjectId &&
      selectedFile &&
      !projectId &&
      !startedRef.current
    ) {
      startedRef.current = true;
      createMutation.mutate();
    }
  }, [createMutation, initialProjectId, projectId, selectedFile]);

  const jobQuery = useQuery({
    queryKey: ["processing-job", job?.id],
    queryFn: ({ signal }) => labvizApi.getJob(job!.id, signal),
    enabled: Boolean(job && !["ready", "failed"].includes(job.stage)),
    refetchInterval: (query) => {
      const stage = query.state.data?.stage;
      return stage && ["ready", "failed"].includes(stage) ? false : 1_000;
    },
  });

  useEffect(() => {
    if (jobQuery.data) setJob(jobQuery.data);
  }, [jobQuery.data, setJob]);

  const dataReady = Boolean(
    projectId && (!job || ["ready"].includes(job.stage)),
  );
  const workspaceDataQuery = useQuery({
    queryKey: ["project-data", projectId],
    queryFn: async ({ signal }) => {
      const [nextPreview, nextQuality, nextSession] = await Promise.all([
        labvizApi.getPreview(projectId!, signal),
        labvizApi.getQuality(projectId!, signal),
        labvizApi.getProject(projectId!, signal),
      ]);
      return { preview: nextPreview, quality: nextQuality, session: nextSession };
    },
    enabled: dataReady && !initialProjectId,
    retry: (failureCount, error) =>
      error instanceof LabVizApiError && error.code === "processing-not-ready"
        ? failureCount < 8
        : failureCount < 2,
    retryDelay: (attempt) => Math.min(500 * 2 ** attempt, 4_000),
  });

  useEffect(() => {
    if (workspaceDataQuery.data) {
      markProjectSaved(workspaceDataQuery.data.session);
      setWorkspaceData(
        workspaceDataQuery.data.preview,
        workspaceDataQuery.data.quality,
      );
    }
  }, [markProjectSaved, setWorkspaceData, workspaceDataQuery.data]);

  useEffect(() => {
    const error =
      projectQuery.error ??
      jobQuery.error ??
      workspaceDataQuery.error;
    if (error) setLoadError(errorMessage(error));
  }, [
    errorMessage,
    jobQuery.error,
    projectQuery.error,
    setLoadError,
    workspaceDataQuery.error,
  ]);

  const reimportMutation = useMutation({
    mutationFn: ({
      file,
      headerRow,
      sheetName,
    }: {
      file: File;
      headerRow: number;
      sheetName: string | null;
    }) => {
      const options = {
        headerRow,
        sheetName,
        experimentTitle: selectedFile?.experimentTitle,
        runLabel: selectedFile?.runLabel,
        replicateId: selectedFile?.replicateId,
        batchId: selectedFile?.batchId,
        experimentRunId: selectedFile?.experimentRunId,
      };
      const signature = uploadRequestSignature(file, options);
      const state = getUploadIdempotencyState(
        reimportUploadStateRef.current,
        signature,
      );
      reimportUploadStateRef.current = state;
      return labvizApi.createProject(file, {
        ...options,
        idempotencyKey: state.key,
      });
    },
    onSuccess: (session) => {
      reimportUploadStateRef.current = null;
      setSession(session);
      window.history.replaceState(
        window.history.state,
        "",
        `/workspace/${encodeURIComponent(session.projectId)}${window.location.search}`,
      );
    },
    onError: (error) => setLoadError(errorMessage(error)),
  });

  const reimport = (sheetName: string | null, headerRow: number) => {
    if (!selectedFile?.sourceFile) return;
    const sourceFile = selectedFile.sourceFile;
    selectFile({ ...selectedFile, headerRow, sheetName });
    reimportMutation.mutate({ file: sourceFile, headerRow, sheetName });
  };

  const retry = () => {
    startedRef.current = false;
    void queryClient.invalidateQueries();
    if (initialProjectId) {
      openProject(initialProjectId);
    } else if (selectedFile) {
      selectFile(selectedFile);
    }
  };

  return {
    job,
    loadError,
    loadStatus,
    preview,
    quality,
    reimport,
    retry,
    uploading: createMutation.isPending || reimportMutation.isPending,
  };
}
