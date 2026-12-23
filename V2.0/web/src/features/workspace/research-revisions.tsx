"use client";

import { Alert, Button, Stack, Typography } from "@mui/material";
import { useTranslations } from "next-intl";
import dynamic from "next/dynamic";

import { InfoTip } from "@/components/common/info-tip";

import { useWording } from "./research-words";
import { useRefusalText } from "./use-refusal-text";
import type { ResearchProject } from "./use-research-project";

const SourceDataTools = dynamic(() => import("./source-data-tools").then((module) => module.SourceDataTools));

/** What a chart was made from, by which it can be made again. */
export type ChartOrigin = { seed: string; sha256: string; revisionId: string };

/** The saved revisions of the data, the way back to them, and where they are kept. */
export function ResearchRevisions({ project: { view, preview, dirty, busy, error, stepRevision, reload }, chart, onDiscard }: {
  project: ResearchProject;
  /** The saved chart on the screen. */
  chart: ChartOrigin | null;
  onDiscard: () => void;
}) {
  const tt = useTranslations("researchTable");
  const text = useWording();
  const refusalText = useRefusalText();
  return <Stack spacing={1.5} sx={{ overflowWrap: "anywhere" }}>
    <Typography component="h3" variant="h6">{text("Revisions and storage", "版本与存储")}</Typography>
    <Typography>{text("Applied revision", "已应用版本")}: {view?.revisionId ?? text("None", "暂无")}</Typography>
    <Typography component="div">{text("Draft", "草稿")}: {preview ? text("Preview only; apply to save", "仅预览，应用后保存") : dirty ? text("Needs preview", "需要重新预览") : text("No pending preparation changes", "没有待应用的数据准备修改")}
      <InfoTip label={text("About cancelling a preview", "关于取消预览")}>{text("Preview cancellation prevents applying its result. Server work may finish. Saved charts, figures and outputs retain their own revisions.", "取消预览会阻止应用其结果，服务端可能继续计算。已保存图表、组合图和输出保留各自的版本。")}</InfoTip></Typography>
    <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
      <Button disabled={busy || !view?.canUndo || dirty} onClick={() => void stepRevision("undo")}>
        {text("Undo research change", "撤销研究修改")}
      </Button>
      <Button disabled={busy || !view?.canRedo || dirty} onClick={() => void stepRevision("redo")}>
        {text("Redo", "重做")}
      </Button>
      {(dirty || preview) && <Button color="error" disabled={busy || !view} onClick={onDiscard}>{tt("discardDraftButton")}</Button>}
    </Stack>
    {!!error && <Alert severity="error" action={<Button color="inherit" size="small" onClick={() => void reload()}>{text("Reload saved status", "刷新已保存状态")}</Button>}>{refusalText(error)}</Alert>}
    {chart && <Typography variant="body2" data-testid="chart-origin">{text("Saved chart", "已保存图表")}: {text("Seed", "种子")} {chart.seed} · SHA256 {chart.sha256.slice(0, 12)} · {text("Revision", "版本")} {chart.revisionId.slice(0, 8)}</Typography>}
    <SourceDataTools />
  </Stack>;
}
