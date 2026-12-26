"use client";

import { useEffect, useState } from "react";
import { useLocale, useTranslations } from "next-intl";
import { Alert, Box, Button, Checkbox, FormControlLabel, MenuItem, Paper, Stack, TextField, Typography } from "@mui/material";
import { useDesktopDraft } from "@/components/layout/desktop-session";
import type { FigureBoardSpec } from "@/domain/figure-board-spec";
import type { FigureBoardHistory } from "@/domain/research-figure-board";
import { LaterWork } from "@/features/workspace/shared/later-work";
import { defaultTiffDpi, TiffDpiField, validTiffDpi } from "@/features/workspace/shared/tiff-download";
import { researchFigureApi } from "@/lib/api/research-figure-api";
import { ReproductionBundle } from "./reproduction-bundle";
import { ResearchTemplates } from "./research-templates";
import { researchReuseApi as api, type OutputPreview, type OutputNotes, type SavedOutput } from "@/lib/api/research-reuse-api";
import { useRefusalText } from "@/lib/use-refusal-text";

export function ResearchReuseWorkspace({ projectId, revision, pending, refreshKey, onApplied }: {
  projectId: string; revision: string | null; pending: boolean; refreshKey: number; onApplied: () => Promise<void>;
}) {
  const zh = useLocale().startsWith("zh");
  const t = (en: string, cn: string) => zh ? cn : en;
  const [{ boards, later }, setHistory] = useState<FigureBoardHistory>({ boards: [], later: 0 });
  const [outputs, setOutputs] = useState<SavedOutput[]>([]);
  const [chosen, setBoard] = useState("");
  // A draft can name one that a later version saved.
  const board = boards.some(({ id }) => id === chosen) ? chosen : "";
  const [dpi, setDpi] = useState(defaultTiffDpi);
  const [outputCheck, setOutputCheck] = useState<OutputPreview | null>(null);
  const [notes, setNotes] = useState<OutputNotes | null>(null);
  const [reviewed, setReviewed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const bundleText = useTranslations("reproductionBundle");
  const refusalText = useRefusalText();
  const [message, setMessage] = useState("");
  useDesktopDraft(`reuse:${projectId}`, projectId, { research: revision }, {
    board: chosen, notes, unsaved: notes !== null,
  }, draft => {
    setBoard(draft.board); setNotes(draft.notes); setOutputCheck(null); setReviewed(false);
  }, !busy, busy);
  useEffect(() => {
    let active = true;
    Promise.all([researchFigureApi.list(projectId), api.outputs(projectId)]).then(([b, o]) => {
      if (!active) return;
      setHistory(b); setOutputs(o.outputs);
    }).catch((e: unknown) => { if (active) setError(e); });
    return () => { active = false; };
  }, [projectId, refreshKey]);
  async function run(action: () => Promise<void>) {
    setBusy(true); setError(null); setMessage("");
    try { await action(); } catch (e) { setError(e); }
    finally { setBusy(false); }
  }
  return <Paper variant="outlined" sx={{ p: 2 }} data-testid="reuse-workspace"><Stack spacing={2}>
    <Typography component="h2" variant="h5">{t("Templates and research outputs", "模板与研究输出")}</Typography>
    {!!error && <Alert severity="error">{refusalText(error)}</Alert>}
    <Typography role="status">{busy ? t("Working…", "处理中…") : message}</Typography>
    <TextField select label={t("Saved figure for template / output", "用于模板／输出的已保存组合图")} value={board} disabled={busy}
      onChange={(e) => { setBoard(e.target.value); setOutputCheck(null); setNotes(null); setReviewed(false); }}>
      <MenuItem value="">{t("Choose a saved figure", "选择已保存组合图")}</MenuItem>
      {boards.map((b) => <MenuItem key={b.id} value={b.id}>{(b.spec as FigureBoardSpec).title || t("Untitled", "未命名")} · {b.id.slice(0, 8)}</MenuItem>)}
    </TextField>
    <LaterWork of="figures" count={later} />
    <ResearchTemplates projectId={projectId} board={board} revision={revision} pending={pending} onApplied={async () => {
      await onApplied(); setHistory(await researchFigureApi.list(projectId));
    }} />
    <Typography component="h3" variant="h6">{t("Freeze research output", "冻结研究输出")}</Typography>
    <TiffDpiField disabled={busy} value={dpi} onChange={value => { setDpi(value); setOutputCheck(null); setReviewed(false); }} />
    <Button variant="outlined" sx={{ alignSelf: "flex-start" }} disabled={busy || !board || !validTiffDpi(dpi)} onClick={() => void run(async () => {
      setOutputCheck(null); setReviewed(false); const result = await api.previewOutput(projectId, board, Number(dpi)); setOutputCheck(result); setNotes(previous => previous ?? result.notes);
    })}>{t("Preview included output files", "预览输出内容")}</Button>
    {outputCheck && notes && <Stack spacing={2} data-testid="output-preview">
      <Alert severity="info">{t("This ZIP is a research output, not a restorable project backup. It includes identifiers, sample labels, groups, source references, exclusion reasons and your notes. Original uploads are not included.", "ZIP 是研究输出，不是可恢复项目的备份。包含标识符、样本标签、分组、来源引用、排除理由及你的说明，不包含原始上传文件。")}</Alert>
      <Typography>{t("Scientific CSV separates reported text/unit from derived values and includes exclusions. Legacy CSV contains captured chart inputs after prior exclusions. Panel counts can overlap.", "科学图表 CSV 区分原始报告文本／单位与处理后数值，保留排除记录。旧图表 CSV 包含此前排除后的冻结输入。各面板计数可能重叠。")}</Typography>
      {outputCheck.manifest.panels.map((p) => <Typography key={p.label}>{p.label}: {p.sourceCsvRows} {t("source rows", "来源行")} · {p.revisionId.slice(0, 12)}</Typography>)}
      {outputCheck.files.map((f) => <Typography variant="body2" key={f.name}>{f.name} · {f.bytes ?? t("set at freeze", "冻结时确定")}</Typography>)}
      {([["legendEn", "Figure legend (English)", "图注（英文）"], ["legendZh", "Figure legend (Chinese)", "图注（中文）"], ["methodsEn", "Methods (English)", "方法（英文）"], ["methodsZh", "Methods (Chinese)", "方法（中文）"]] as const).map(([key, en, cn]) => <TextField key={key} multiline minRows={2} label={t(en, cn)} value={notes[key]} disabled={busy} slotProps={{ htmlInput: { maxLength: 20000 } }} onChange={(e) => { setNotes({ ...notes, [key]: e.target.value }); setReviewed(false); }} />)}
      <FormControlLabel control={<Checkbox checked={reviewed} disabled={busy} onChange={(e) => setReviewed(e.target.checked)} />} label={t("I reviewed the included data, identifiers and notes", "我已核对包含的数据、标识符及说明")} />
      <Button variant="contained" disabled={busy || !reviewed} onClick={() => void run(async () => {
        const saved = await api.freeze(projectId, outputCheck.token, notes); setOutputs((items) => [saved, ...items]); setOutputCheck(null); setNotes(null); setReviewed(false);
        setMessage(t("Output frozen locally. Later edits will not overwrite it.", "输出已冻结到本地，后续编辑不会覆盖此版本。"));
      })}>{t("Save frozen output", "保存冻结输出")}</Button>
    </Stack>}
    <ReproductionBundle projectId={projectId} board={board} disabled={busy} onSaved={(saved) => setOutputs((items) => [saved, ...items])} />
    <Typography component="h3" variant="h6">{t("Saved output versions", "已保存输出版本")}</Typography>
    {outputs.map((o) => <Box key={o.id} sx={{ overflowWrap: "anywhere" }}><Button component="a" href={api.download(projectId, o.id)} download>{o.kind === "reproduction" ? bundleText("download") : t("Download research ZIP", "下载研究 ZIP")} · {o.id.slice(0, 8)}</Button><Typography variant="caption" sx={{ display: "block" }}>{o.createdAt} · SHA-256: {o.sha256}</Typography></Box>)}
  </Stack></Paper>;
}
