"use client";

import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";
import { Accordion, AccordionDetails, AccordionSummary, Autocomplete, Box, Button, Chip, MenuItem, Stack, TextField, Typography } from "@mui/material";
import { useTranslations } from "next-intl";
import { useEffect, useRef, useState } from "react";

import { InfoTip } from "@/components/common/info-tip";
import { RESEARCH_FILES } from "@/components/common/use-workbooks";
import { errorKinds, shownUnit, unspecifiedUnit } from "@/domain/research-preparation";
import { useWorkspaceStore } from "@/lib/workspace-store";

import { firstRoles, newRoles, roles, useWording } from "./research-words";
import type { ResearchDetails } from "./use-research-details";
import type { ResearchProject } from "./use-research-project";

/** The files of a project and what their columns hold. */
export function ResearchFiles({ project, details: { form, change, wanted, lookFor } }: { project: ResearchProject; details: ResearchDetails }) {
  const text = useWording();
  const tt = useTranslations("researchTable");
  const importedFile = useWorkspaceStore((state) => state.selectedFile?.sourceFile);
  const { busy, data, plan, columns, files, openedFiles, sourceRows, workbooks, edit, inspectSources, sourceName } = project;
  const read = files.length ? files : openedFiles;
  const allColumns = [...new Set([...columns, ...(data?.columns ?? []), ...plan.steps.flatMap((step) =>
    step.kind === "wide_to_long" ? [String(step.nameField), String(step.valueField)] : [])])];
  const fields = useRef<HTMLDivElement>(null);
  const named = [...roles, ...newRoles].filter(([key]) => !firstRoles.has(key) && plan.mapping[key]).length;
  const open = form.expandedSections.metadata ?? false;
  // A field in the fold takes the focus when the fold has opened.
  const [unfolded, setUnfolded] = useState(open);
  useEffect(() => {
    const field = wanted && (unfolded || firstRoles.has(wanted)) && fields.current?.querySelector<HTMLInputElement>(`[data-role="${wanted}"] input`);
    if (!field) return;
    field.focus(); lookFor(null);
  }, [wanted, unfolded, lookFor]);
  const roleInput = ([key, en, cn]: readonly [string, string, string]) => (
    <Autocomplete key={key} data-role={key} freeSolo options={allColumns}
      inputValue={plan.mapping[key] ?? ""}
      // Another column may write day and month in the other order.
      onInputChange={(_, value) => edit({ ...plan, mapping: { ...plan.mapping, [key]: value || null, ...(key === "error" && !value && { errorKind: null, n: null }) }, ...(key === "x" && { dateOrder: undefined }) })}
      renderInput={(params) => <TextField {...params} label={text(en, cn)} size="small" />}
    />
  );

  return <Stack ref={fields} spacing={2}>
      {importedFile && /\.(csv|tsv|txt|xlsx|xlsm)$/i.test(importedFile.name) && <Button variant="outlined" disabled={busy} onClick={() => inspectSources([importedFile])}>
        {text("Use the file just imported", "使用刚导入的文件")}: {importedFile.name}
      </Button>}
      <Stack direction="row" spacing={0.5} sx={{ alignItems: "center" }}>
        <Button component="label" variant="outlined" fullWidth>
          {text("Choose research files", "选择研究数据文件")}
          <input hidden multiple type="file" accept={RESEARCH_FILES}
            aria-label={text("Research source files", "研究数据文件")}
            onChange={(event) => {
              const chosen = Array.from(event.target.files ?? []);
              event.target.value = "";
              if (!chosen.length) return;
              inspectSources(chosen);
            }} />
        </Button>
        <InfoTip label={text("What files can hold", "文件要求")}>{text(
        "Choose 1–5 Excel (.xlsx) or UTF-8 CSV/TSV/TXT files with identical headers. Maximum: 50 MiB each, 100 MiB and 100,000 rows combined. Blank identity fields remain unknown.",
        "选择 1–5 个表头一致的 Excel (.xlsx) 或 UTF-8 CSV/TSV/TXT 文件；单文件不超过 50 MiB，总计不超过 100 MiB、10 万行。未指定的样本身份保持未知。")}</InfoTip>
      </Stack>
      {workbooks.picker}
      {workbooks.readFrom(read).length > 0 && <Button disabled={busy} sx={{ alignSelf: "flex-start" }} onClick={() => inspectSources(read, true)}>
        {tt("workbookOtherRow")}
      </Button>}
      <Typography variant="body2" sx={{ overflowWrap: "anywhere" }}>
        {files.length ? files.map((file) => sourceName(file.name)).join(" + ")
          : data?.sources.map((source) => sourceName(source.name)).join(" + ") ?? (busy ? "" : text("No research files yet.", "尚未选择研究文件。"))}
        {sourceRows !== null && ` · ${sourceRows} ${text("source rows", "原始行")}`}
      </Typography>
      {workbooks.notices(read)}
      <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,180px),1fr))", gap: 2 }}>
        {roles.filter(([key]) => firstRoles.has(key)).map(roleInput)}
        {newRoles.filter(([key]) => firstRoles.has(key)).map(([key, label]) => roleInput([key, tt(label), tt(label)]))}
      </Box>
      <Accordion expanded={open} slotProps={{ transition: { onEntered: () => setUnfolded(true), onExit: () => setUnfolded(false) } }} onChange={(_, value) => change({ expandedSections: { ...form.expandedSections, metadata: value } })}>
        <AccordionSummary expandIcon={<ExpandMoreRoundedIcon />}>{named ? tt("moreColumnsNamed", { count: named }) : tt("moreColumns")}</AccordionSummary>
        <AccordionDetails>
          <Box sx={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,180px),1fr))", gap: 2 }}>
            {roles.filter(([key]) => !firstRoles.has(key)).map(roleInput)}
            {plan.mapping.error && <TextField select required size="small" label={tt("errorKind")} value={plan.mapping.errorKind ?? ""} error={!plan.mapping.errorKind}
              onChange={(event) => edit({ ...plan, mapping: { ...plan.mapping, errorKind: event.target.value } })}>
              {errorKinds.map((kind) => <MenuItem key={kind} value={kind}>{tt(`errorKinds.${kind}`)}</MenuItem>)}
            </TextField>}
            {newRoles.filter(([key]) => !firstRoles.has(key)).map(([key, label]) => roleInput([key, tt(label), tt(label)]))}
            {plan.dateOrder && <Chip label={tt(`dateOrder.${plan.dateOrder}`)} disabled={busy} sx={{ alignSelf: "flex-start" }}
              onDelete={() => edit({ ...plan, dateOrder: undefined })} />}
            <TextField label={text("Unit when no unit column is mapped", "未映射单位列时使用的单位")}
              value={shownUnit(plan.mapping.defaultUnit)}
              onChange={(event) => edit({ ...plan, mapping: { ...plan.mapping, defaultUnit: event.target.value.trim() ? event.target.value : unspecifiedUnit } })} />
            <TextField label={tt("roleXUnit")} value={shownUnit(plan.mapping.xUnit)}
              onChange={(event) => edit({ ...plan, mapping: { ...plan.mapping, xUnit: event.target.value.trim() ? event.target.value : unspecifiedUnit } })} />
          </Box>
        </AccordionDetails>
      </Accordion>
  </Stack>;
}
