"use client";

import { Alert, Button, Stack, Typography } from "@mui/material";
import dynamic from "next/dynamic";

import { useWording } from "./research-words";
import { useRefusalText } from "./use-refusal-text";
import type { ResearchProject } from "./use-research-project";

const SourceDataTools = dynamic(() => import("./source-data-tools").then((module) => module.SourceDataTools));

/** The saved revisions of the data, the way back to them, and where they are kept. */
export function ResearchRevisions({ project: { view, preview, dirty, busy, error, stepRevision } }: { project: ResearchProject }) {
  const text = useWording();
  const refusalText = useRefusalText();
  return <>
    <Typography component="h2" variant="h6">{text("Save and computation details", "保存与计算详情")}</Typography>
    <Typography>{text("Applied revision", "已应用版本")}: {view?.revisionId ?? text("None", "暂无")}</Typography>
    <Typography>{text("Draft", "草稿")}: {preview ? text("Preview only; apply to save", "仅预览，应用后保存") : dirty ? text("Needs preview", "需要重新预览") : text("No pending preparation changes", "没有待应用的数据准备修改")}</Typography>
    <Typography>{text("Preview cancellation prevents applying its result. Server work may finish. Saved charts, figures and outputs retain their own revisions.", "取消预览会阻止应用其结果，服务端可能继续计算。已保存图表、组合图和输出保留各自的版本。")}</Typography>
    <Stack direction="row" useFlexGap sx={{ flexWrap: "wrap", gap: 1 }}>
      <Button disabled={busy || !view?.canUndo || dirty} onClick={() => void stepRevision("undo")}>
        {text("Undo research change", "撤销研究修改")}
      </Button>
      <Button disabled={busy || !view?.canRedo || dirty} onClick={() => void stepRevision("redo")}>
        {text("Redo", "重做")}
      </Button>
    </Stack>
    {!!error && <Alert severity="error">{refusalText(error)}</Alert>}
    <SourceDataTools />
  </>;
}
