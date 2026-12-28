"use client";

import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";
import { Accordion, AccordionDetails, AccordionSummary, Button, MenuItem, Stack, TextField, Typography } from "@mui/material";
import { useTranslations } from "next-intl";

import { isGridStep } from "@/domain/research-preparation";
import { tableHasValues } from "@/domain/table-draft";

import { useWording } from "./research-words";
import type { ResearchDetails } from "./use-research-details";
import type { ResearchProject } from "./use-research-project";

const splitLines = (value: string) => value.split("\n").map((part) => part.trim()).filter(Boolean);

/** The steps between the table or the files and the values that are analysed. */
export function ResearchPreparationSteps({ project: { entry, plan, edit }, details: { form, change } }: { project: ResearchProject; details: ResearchDetails }) {
  const text = useWording();
  const tt = useTranslations("researchTable");
  const { kind, field, values, nameField, valueField, targetUnit } = form;
  const preparationSteps = plan.steps.filter((step) => entry === "files" || !isGridStep(step));
  function addStep() {
    let step: Record<string, unknown>;
    if (kind === "filter") step = { kind, field, values: splitLines(values), keep: true };
    else if (kind === "convert_unit") step = {
      kind, valueField: plan.mapping.value, unitField: plan.mapping.unit, toUnit: targetUnit,
      limitField: plan.mapping.limit ?? null,
    };
    else if (kind === "wide_to_long") step = { kind, fields: splitLines(values), nameField, valueField };
    else step = { kind, indexFields: splitLines(values), nameField, valueField };
    edit({ ...plan, steps: [...plan.steps, step] });
  }

  return <Accordion expanded={form.expandedSections.preparation ?? false} onChange={(_, value) => change({ expandedSections: { ...form.expandedSections, preparation: value } })}>
    <AccordionSummary expandIcon={<ExpandMoreRoundedIcon />}>{text("Preparation steps and explicit pairing", "数据准备步骤与显式配对")}</AccordionSummary>
    <AccordionDetails>
      <Stack spacing={2}>
        {/* In table mode the table's own step is the grid above. */}
        {!preparationSteps.length && <Typography variant="body2" role="status">{tt("emptyPreparationSteps")}</Typography>}
        {preparationSteps.map((step, index) => <Stack key={index} direction="row" spacing={2} sx={{ alignItems: "center" }}>
          <Typography>{index + 1}. {String(step.kind)} {String(step.field ?? step.toUnit ?? "")}</Typography>
          <Button onClick={() => edit({ ...plan, steps: plan.steps.filter((item) => item !== step) })}>{text("Remove", "移除")}</Button>
        </Stack>)}
        <TextField select label={text("Operation", "处理操作")} value={kind} onChange={(event) => change({ kind: event.target.value })}>
          <MenuItem value="filter">{text("Keep selected field values", "保留指定字段值")}</MenuItem>
          <MenuItem value="convert_unit">{text("Convert mapped value, unit and limit", "换算已映射的测量值、单位及检出限")}</MenuItem>
          <MenuItem value="wide_to_long">{text("Wide to long", "宽表转长表")}</MenuItem>
          <MenuItem value="long_to_wide">{text("Long to wide", "长表转宽表")}</MenuItem>
        </TextField>
        {kind === "filter" && <TextField label={text("Filter field", "筛选字段")} value={field} onChange={(e) => change({ field: e.target.value })} />}
        {kind !== "convert_unit" && <TextField multiline minRows={2}
          label={kind === "filter" ? text("Values to keep — one per line", "保留的值：每行一个")
            : kind === "wide_to_long" ? text("Measurement columns — one per line", "测量列名：每行一个")
            : text("Identifier columns — one per line", "标识列名：每行一个")}
          value={values} onChange={(e) => change({ values: e.target.value })} />}
        {(kind === "wide_to_long" || kind === "long_to_wide") && <>
          <TextField label={text("Measurement-name field", "测量名称字段")} value={nameField} onChange={(e) => change({ nameField: e.target.value })} />
          <TextField label={text("Measurement-value field", "测量数值字段")} value={valueField} onChange={(e) => change({ valueField: e.target.value })} />
        </>}
        {kind === "convert_unit" && <TextField select label={text("Target unit", "目标单位")} value={targetUnit} onChange={(e) => change({ targetUnit: e.target.value })}>
          {["V", "mV", "uV", "s", "min", "h", "g", "mg", "ug", "L", "mL", "uL", "mol/L", "mmol/L", "umol/L"]
            .map((unit) => <MenuItem key={unit} value={unit}>{unit}</MenuItem>)}
        </TextField>}
        <Button variant="outlined" onClick={addStep}>{text("Add preparation step", "添加准备步骤")}</Button>
        {/* Pairing reads mapped pair and time columns, which a table has not. */}
        {entry === "files" && <TextField select label={text("Pair validation", "配对校验")} value={plan.validatePairs ? "yes" : "no"}
          onChange={(e) => edit({ ...plan, validatePairs: e.target.value === "yes" })}>
          <MenuItem value="no">{text("No paired calculation", "不进行配对计算")}</MenuItem>
          <MenuItem value="yes">{text("Explicit sample + pair + time keys", "使用显式样本、配对键和时间点")}</MenuItem>
        </TextField>}
        {entry === "files" && plan.validatePairs && [0, 1].map((index) => <TextField key={index}
          label={index === 0 ? text("First time label", "起始时间标签") : text("Second time label (second minus first)", "结束时间标签（结束减起始）")}
          value={plan.pairTimes[index] ?? ""} onChange={(e) => {
            const times = [...plan.pairTimes]; times[index] = e.target.value;
            edit({ ...plan, pairTimes: times });
          }} />)}
      </Stack>
    </AccordionDetails>
  </Accordion>;
}

/** Prepares the values with the steps and shows them; nothing is saved until the preview is applied. */
export function PreviewPreparation({ project: { entry, table, plan, files, view, busy, previewPreparation }, variant }: { project: ResearchProject; variant: "contained" | "outlined" }) {
  const text = useWording();
  return <Button variant={variant} onClick={() => previewPreparation()}
    disabled={busy || (entry === "table" ? !tableHasValues(table.cells) || !table.replicates : !plan.mapping.value || (!!plan.mapping.error && !plan.mapping.errorKind) || (!files.length && !view?.data))}>
    {text("Preview preparation", "预览数据准备")}</Button>;
}
