"use client";

import ExpandMoreRoundedIcon from "@mui/icons-material/ExpandMoreRounded";
import {
  Accordion, AccordionDetails, AccordionSummary, Alert, Box, Button, Chip, FormControlLabel, Paper,
  Stack, Switch, Table, TableBody, TableCell, TableContainer, TableHead, TableRow, TextField, Typography,
} from "@mui/material";
import { useLocale, useTranslations } from "next-intl";

import { dateText } from "@/domain/dates";
import { shownUnit, sourceCell, type PreparationPlan } from "@/domain/research-preparation";

import { newRoles, roles, states, useWording } from "./research-words";
import type { ResearchDetails } from "./use-research-details";
import type { ResearchProject } from "./use-research-project";

export function ExclusionsDropped({ count }: { count: number }) {
  const tt = useTranslations("researchTable");
  return count > 0 && <Alert severity="warning" data-testid="research-exclusions-dropped">{tt("exclusionsDropped", { count })}</Alert>;
}

/** The samples and observations as they were prepared, and the values left out by hand. */
export function ResearchQuality({ project, details }: { project: ResearchProject; details: ResearchDetails }) {
  const zh = useLocale().startsWith("zh");
  const text = useWording();
  const tt = useTranslations("researchTable");
  const { view, preview, data, busy, exclusionsDropped, excludeRefused, tableNotice, exclude, leaveOutMissing, entry, plan, sourceName } = project;
  const { form, change, pages, turn } = details;
  const { rawValues, rowSearch, selected, reason } = form;
  const pageKey = preview?.token ?? view?.revisionId ?? "";
  const observationPage = pages.observations?.key === pageKey ? pages.observations : null;
  const samplePage = pages.samples?.key === pageKey ? pages.samples : null;
  const pageObservations = observationPage?.observations ?? data?.observations ?? [];
  const visibleObservations = pageObservations.filter((row) => !rowSearch || JSON.stringify(row).toLocaleLowerCase().includes(rowSearch.toLocaleLowerCase()));
  const visibleSamples = samplePage?.samples ?? data?.samples ?? [];
  const factorBMapped = Boolean((data?.plan as PreparationPlan | undefined)?.mapping.factorB);
  const xMapped = Boolean((data?.plan as PreparationPlan | undefined)?.mapping.x);
  const chosen = pageObservations.find((row) => row.id === selected);
  function pageControls(kind: "samples" | "observations", total: number) {
    const current = kind === "samples" ? samplePage : observationPage;
    const offset = current?.offset ?? 0;
    const size = kind === "samples" ? 200 : 100;
    const move = (next: number) => void turn(project, kind, next);
    return <Stack direction="row" spacing={1} sx={{ alignItems: "center" }}>
      <Button disabled={busy || offset === 0} onClick={() => move(Math.max(0, offset - size))}>{text("Previous page", "上一页")}</Button>
      <Typography variant="body2">{total ? offset + 1 : 0}–{Math.min(offset + size, total)} / {total}</Typography>
      <Button disabled={busy || offset + size >= total} onClick={() => move(offset + size)}>{text("Next page", "下一页")}</Button>
    </Stack>;
  }

  return <Stack spacing={2} sx={{ minWidth: 0 }}>
    {!data && <Alert severity="info">{text("Preview or save data to inspect their quality.", "请先预览或保存数据，再检查质量。")}</Alert>}
    {preview && <ExclusionsDropped count={exclusionsDropped} />}
    {preview && tableNotice && <Alert severity="info" role="status">{tt(tableNotice)}</Alert>}
    {data && <>
      <Paper variant="outlined" sx={{ p: 2 }}>
        <Stack spacing={1}>
          <Typography component="h3" variant="h6">{text("Samples, observations and QC", "样本、观测与 QC")}</Typography>
          <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
            {/* A table's batch is its label, not a column (`__labviz_batch`). */}
            {roles.filter(([key]) => (data.plan as PreparationPlan).mapping[key] && !(data.plan as PreparationPlan).mapping[key]!.startsWith("__labviz_")).map(([key,en,cn]) => <Chip key={key} label={`${text(en,cn)}: ${(data.plan as PreparationPlan).mapping[key]}`} />)}
            {newRoles.filter(([key]) => (data.plan as PreparationPlan).mapping[key]).map(([key, label]) => <Chip key={key} label={`${tt(label)}: ${(data.plan as PreparationPlan).mapping[key]}`} />)}
          </Stack>
          <Typography data-testid="research-counts">
            {text("Independent units", "独立实验单位")}: {data.summary.independentUnits ?? text("unknown", "未知")}
            {" · "}{text("Samples", "样本")}: {data.summary.samples}
            {" · "}{text("Observations", "观测值")}: {data.summary.observations}
            {" · "}{text("Excluded", "已排除")}: {data.summary.excluded}
          </Typography>
          <Typography variant="body2">
            {text("Known units / unknown identities", "已知独立单位／身份未知观测")}: {data.summary.knownIndependentUnits} / {data.summary.unknownIdentity}
            {" · "}{text("Included observed readings", "纳入的已测得读数")}: {data.summary.includedObserved}
          </Typography>
          <Stack direction="row" sx={{ flexWrap: "wrap", gap: 1 }}>
            {Object.entries(data.summary.states).map(([state, count]) => <Chip key={state}
              label={`${states[state]?.[zh ? 1 : 0] ?? state}: ${count}`} />)}
          </Stack>
          {entry === "files" && !!(data.summary.states.missing || plan.missingReason) && <FormControlLabel
            control={<Switch checked={Boolean(plan.missingReason)} disabled={busy} onChange={(_, on) => leaveOutMissing(on)} />}
            label={tt("missingLeaveOut", { count: data.summary.states.missing ?? 0 })} />}
          {data.summary.withheldReasons.length ? <Alert severity="warning">
            {text("Summary withheld: ", "暂不计算汇总：")}{data.summary.withheldReasons.join(" ")}
          </Alert> : <Typography data-testid="research-mean">
            {text("Descriptive mean", "描述性均值")}: {data.summary.mean === null ? "—" : Number(data.summary.mean.toPrecision(8))}
            {" · "}{text("Analysis n", "分析 n")}: {data.summary.analysisN ?? "—"}
          </Typography>}
          {data.history.map((entry, index) => <Typography key={index} variant="body2">
            {index + 1}. {String(entry.step.kind)}: {entry.inputRows} → {entry.outputRows} {text("rows", "行")}
          </Typography>)}
        </Stack>
      </Paper>
      <Accordion expanded={form.expandedSections.samples ?? false} onChange={(_, value) => change({ expandedSections: { ...form.expandedSections, samples: value } })}>
        <AccordionSummary expandIcon={<ExpandMoreRoundedIcon />}>{text("Sample inventory", "样本清单")} ({visibleSamples.length}/{data.summary.samples})</AccordionSummary>
        <AccordionDetails>
          {pageControls("samples", data.summary.samples)}
          <TableContainer><Table size="small" sx={{ minWidth: 600 }}>
            <TableHead><TableRow>
              {[text("Sample", "样本"), text("Independent unit", "独立单位"), text("Parent", "母样本"), text("Group", "分组"),
                ...(factorBMapped ? [tt("factorB")] : [])]
                .map((label) => <TableCell key={label}>{label}</TableCell>)}
            </TableRow></TableHead>
            <TableBody>{visibleSamples.map((sample) => <TableRow key={sample.id}>
              <TableCell>{sample.label}</TableCell><TableCell>{sample.experimentalUnit ?? "—"}</TableCell>
              <TableCell>{sample.parentSample ?? "—"}</TableCell><TableCell>{sample.group ?? "—"}</TableCell>
              {factorBMapped && <TableCell>{sample.factorB ?? "—"}</TableCell>}
            </TableRow>)}</TableBody>
          </Table></TableContainer>
        </AccordionDetails>
      </Accordion>
      <Typography variant="body2">
        {text("Displayed observations / total", "显示观测／总数")}: {visibleObservations.length}/{data.summary.observations}.
        {" "}{text("Summaries use the full prepared input, not only these displayed rows.", "汇总使用完整准备数据，而不是只使用显示行。")}
      </Typography>
      {pageControls("observations", data.summary.observations)}
      <TextField label={text("Search displayed rows", "搜索当前页数据行")} value={rowSearch} onChange={(e) => change({ rowSearch: e.target.value })} />
      <Button aria-pressed={rawValues} onClick={() => change({ rawValues: !rawValues })}>{rawValues ? text("Show derived values", "显示处理后值") : text("Show reported values", "显示原始报告值")}</Button>
      <TableContainer component={Paper} variant="outlined" sx={{ maxHeight: 560, "& th:first-of-type, & td:first-of-type": { position: "sticky", left: 0, width: 120, minWidth: 120, maxWidth: 120, bgcolor: "background.paper", zIndex: 1 }, "& th:nth-of-type(2), & td:nth-of-type(2)": { position: "sticky", left: 120, bgcolor: "background.paper", zIndex: 1 } }}>
        <Table stickyHeader size="small" sx={{ minWidth: 900, tableLayout: "fixed", "& td": { overflowWrap: "anywhere" } }} aria-label={text("Research observations", "研究观测表")}>
          <colgroup><col style={{ width: 120 }} /><col style={{ width: 200 }} /><col /><col /><col /><col /></colgroup>
          <TableHead><TableRow>
            {[text("Select", "选择"), text("Sample / unit", "样本／独立单位"), text("Batch / time / repeat", "批次／时间／重复"),
              text("Value / state", "数值／状态"), text("Source cell", "来源单元格"), text("Notes / exclusion", "备注／排除原因")]
              .map((label) => <TableCell key={label}>{label}</TableCell>)}
          </TableRow></TableHead>
          <TableBody>{visibleObservations.map((observation) => <TableRow key={observation.id} selected={selected === observation.id}>
            <TableCell><Button size="small" aria-pressed={selected === observation.id}
              onClick={() => change({ selected: selected === observation.id ? "" : observation.id })}>{text("Select", "选择")}</Button></TableCell>
            <TableCell>{observation.sampleLabel ?? "—"} / {observation.experimentalUnit ?? "—"}</TableCell>
            <TableCell>{observation.batch ?? "—"} / {observation.time ?? "—"} / {observation.technicalRepeat ?? "—"}
              {factorBMapped && <><br />{tt("factorB")}: {observation.factorB ?? "—"}</>}
              {xMapped && <><br />X: {observation.xValue == null ? "—" : data.xKind ? dateText(observation.xValue) : observation.xValue}</>}</TableCell>
            <TableCell>{rawValues ? observation.reportedText || "—" : observation.value ?? "—"} {shownUnit(rawValues ? observation.reportedUnit : observation.unit)}<br />
              {text("Reported", "原始报告")}: {observation.reportedText || "—"} {shownUnit(observation.reportedUnit)}<br />
              {states[observation.state]?.[zh ? 1 : 0] ?? observation.state}
              {observation.limit !== null && ` (limit ${observation.limit})`}
            </TableCell>
            <TableCell>{observation.lineage.map((cell, index) => <Box key={index}>
              {sourceCell(cell, sourceName(data.sources.find((source) => source.id === cell.sourceId)?.name ?? ""))}
            </Box>)}</TableCell>
            <TableCell>{observation.notes} {observation.recordLink} {observation.exclusionReason}</TableCell>
          </TableRow>)}</TableBody>
        </Table>
      </TableContainer>
      <Stack direction={{ xs: "column", md: "row" }} spacing={1}>
        <TextField fullWidth label={text("Exclusion reason", "排除原因")} value={reason} onChange={(e) => change({ reason: e.target.value })} />
        <Button disabled={busy || !selected || !reason.trim()} onClick={() => exclude(chosen, reason.trim())}>{text("Exclude selected observation", "排除选中观测")}</Button>
        <Button disabled={busy || !selected} onClick={() => exclude(chosen, null)}>{text("Remove exclusion", "撤销排除")}</Button>
      </Stack>
      {excludeRefused && <Alert severity="warning" data-testid="research-exclude-refused">{tt("excludeNotInGrid")}</Alert>}
    </>}
  </Stack>;
}
