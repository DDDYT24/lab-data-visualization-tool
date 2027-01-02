"use client";
import { Alert, Button, MenuItem, Stack, TextField, Typography } from "@mui/material";
import { useEffect, useState } from "react";
import { useLocale } from "next-intl";
type Operation = { state: string; action: string; message?: string; code?: string; backupId?: string; backupDirectory?: string; copyId?: string };
type Profiles = { activeCopyId: string | null; nextCopyId: string | null; copies: { copyId: string; profileId: string; createdUtcSeconds?: number | null }[]; unavailableCopies: number };
type Status = { operation: Operation | null; backups: { backupId: string; createdUtcSeconds: number }[]; canChoose?: boolean; profiles?: Profiles };
/** A dialog of the window stays open for as long as the user likes: then `timeout` is null. */
async function call(route: string, value?: object, timeout: number | null = 30000) {
  const bridge = window.labvizDesktopTransport!;
  const response = await fetch(new URL(route, bridge.url), { method: value ? "POST" : "GET",
    headers: { "Content-Type": "application/json", "X-LabViz-Desktop": bridge.token },
    body: value ? JSON.stringify(value) : undefined, signal: timeout ? AbortSignal.timeout(timeout) : undefined });
  const result = await response.json();
  if (!response.ok) throw Object.assign(new Error(result.message || "The data operation could not start."), { code: result.code });
  return result;
}
export function DesktopDataTools() {
  const zh = useLocale().startsWith("zh");
  const t = (en: string, cn: string) => zh ? cn : en;
  // fetch rejects with a TypeError, and the 30 s timeout with a TimeoutError, when the host does not answer.
  const failure = (reason: unknown) => reason instanceof TypeError || (reason instanceof DOMException && reason.name === "TimeoutError")
    ? t("LabViz did not answer the data tools. Try again.", "LabViz 没有响应数据工具，请重试。")
    : told((reason as { code?: string }).code, reason instanceof Error ? reason.message : String(reason));
  const refusals: Record<string, string> = {
    "storage-full": t("There is no room left on the disk. Nothing was changed. Free some space and try again.", "磁盘空间已满，未做任何更改。请腾出空间后重试。"),
    "interrupted": t("LabViz ended before this operation was finished. Your data is unchanged; start it again.", "LabViz 在操作完成前已退出，数据没有改变，请重新开始。"),
    "folder-unusable": t("This folder cannot be used. Choose one outside the data of LabViz that you may write to.", "这个文件夹不能用。请选一个你有写入权限、且不在 LabViz 数据里的文件夹。"),
    "backup-not-found": t("There is no LabViz backup in this folder. Choose the folder it was saved in.", "这个文件夹里没有 LabViz 备份。请选择当时保存备份的文件夹。"),
    "backups-in-folder": t("There are several backups in this folder. Open it and choose one of them by its date.", "这个文件夹里有多份备份。请进入该文件夹，按日期选择其中一份。"),
    "backup-damaged": t("This backup is damaged or incomplete. Nothing was changed. Choose another one.", "这份备份已损坏或不完整，未做任何更改。请选择另一份。"),
    "backup-newer": t("This backup was made by a newer LabViz. Update LabViz to restore it.", "这份备份由更新版本的 LabViz 创建。请先更新 LabViz 再恢复。"),
  };
  const told = (code?: string, message?: string) => refusals[code ?? ""] ?? message;
  const [status, setStatus] = useState<Status>({ operation: null, backups: [] });
  const [chosen, setChosen] = useState<string | null>(null);
  const [copyId, setCopyId] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    let mounted = true;
    const refresh = async () => {
      try { const value = await call("/maintenance/status") as Status; if (mounted) { setStatus(value); setError(null); } }
      catch (reason) { if (mounted) setError(reason); }
    };
    void refresh(); const timer = setInterval(() => void refresh(), 1500);
    return () => { mounted = false; clearInterval(timer); };
  }, []);
  // The page opens anew after each operation; the backup it was about stays chosen.
  const backupId = chosen ?? status.backups.find(item => item.backupId === status.operation?.backupId)?.backupId ?? "";
  async function submit(action: string, outside = false) {
    setBusy(true); setError(null); setMessage("");
    try {
      const operation = await (outside ? call("/maintenance/submit-outside", { action }, null)
        : call("/maintenance/submit", { action, ...(action !== "backup" && backupId ? { backupId } : {}) }));
      setStatus(previous => ({ ...previous, operation }));
    }
    catch (reason) { setError(reason); } finally { setBusy(false); }
  }
  async function selectCopy(value: string | null) {
    setBusy(true); setError(null); setMessage("");
    try {
      await call("/maintenance/select-copy", { copyId: value });
      setStatus(await call("/maintenance/status") as Status);
      setMessage(t("Exit LabViz and reopen it to use the selected profile. Your current profile is retained.", "退出并重新打开 LabViz 后将使用所选资料，当前资料会保留。"));
    } catch (reason) { setError(reason); }
    finally { setBusy(false); }
  }
  const waiting = status.operation?.state === "waiting";
  const disabled = busy || waiting;
  const time = (seconds: number) => new Date(seconds * 1000).toLocaleString();
  const copyLabel = (value: string | null) => {
    if (!value) return t("Original profile", "原资料");
    const made = status.profiles?.copies.find(item => item.copyId === value)?.createdUtcSeconds;
    return `${t("Restored copy", "恢复副本")} ${made ? `${time(made)} · ` : ""}${value.slice(0, 8)}`;
  };
  const done = (operation: Operation) => operation.action === "backup" && operation.backupDirectory ? `${t("Backed up to", "已备份到")} ${operation.backupDirectory}`
    : operation.action === "verify" ? t("The backup is complete and undamaged.", "备份完整，没有损坏。")
      : operation.action === "restore" ? t("The backup is restored as a copy.", "备份已恢复为一份副本。")
        + (operation.copyId === status.profiles?.nextCopyId ? t(" Exit LabViz and open it again to work with it. Your current data is kept.", "退出并重新打开 LabViz 后，打开的就是它；当前资料会保留。") : "")
        : t("Data operation completed.", "数据操作已完成。");
  return <Stack spacing={2} data-testid="desktop-data-tools">
    <Typography component="h3" variant="subtitle1">{t("Desktop data and drafts", "桌面数据与草稿")}</Typography>
    <Typography>{t("Backup saves the database, object files, preferences, draft sources, and the links to your workbooks with their file locations, but not the workbooks. The app saves your edits and briefly restarts local services. Finish uploads, calculations and downloads first.", "备份包含数据库、对象文件、偏好、草稿来源，以及工作簿链接及其文件位置，但不包含工作簿本身。应用会保存编辑内容并短暂重启本地服务，请先完成上传、计算和下载。")}</Typography>
    <Stack direction={{ xs: "column", sm: "row" }} spacing={1}>
      <Button disabled={disabled} variant="outlined" onClick={() => void submit("backup")}>{t("Back up data and drafts", "备份数据与草稿")}</Button>
      {status.canChoose && <Button disabled={disabled} variant="outlined" onClick={() => void submit("backup", true)}>{t("Back up to a folder…", "备份到文件夹…")}</Button>}
    </Stack>
    <TextField select label={t("Desktop backup", "桌面备份")} value={backupId} onChange={event => setChosen(event.target.value)}>
      <MenuItem value="">{t("Choose a backup", "选择备份")}</MenuItem>
      {status.backups.map(item => <MenuItem key={item.backupId} value={item.backupId}>{time(item.createdUtcSeconds)} · {item.backupId.slice(0, 8)}</MenuItem>)}
    </TextField>
    <Stack direction={{ xs: "column", sm: "row" }} spacing={1}>
      <Button disabled={disabled || !backupId} onClick={() => void submit("verify")}>{t("Verify backup", "校验备份")}</Button>
      <Button disabled={disabled || !backupId} onClick={() => void submit("restore")}>{t("Restore an independent copy", "恢复为独立副本")}</Button>
      {status.canChoose && <Button disabled={disabled} onClick={() => void submit("restore", true)}>{t("Restore from a folder…", "从文件夹恢复…")}</Button>}
    </Stack>
    <Typography>{t("Clear the calculation cache to rebuild it on next use. Saved data, exports, drafts, backups and browser storage are kept. Local services briefly restart.", "清理计算缓存后，下次使用时会重新生成。已保存数据、导出、草稿、备份和浏览器存储均保留，本地服务会短暂重启。")}</Typography>
    <Button disabled={disabled} onClick={() => void submit("clear-cache")}>{t("Clear calculation cache", "清理计算缓存")}</Button>
    {waiting && <Alert severity="info">{t("Waiting for current work to finish, then saving your workspace before maintenance…", "等待当前任务结束，保存工作区后执行维护……")}</Alert>}
    {status.operation?.state === "completed" && <Alert severity="success" sx={{ overflowWrap: "anywhere" }}>{done(status.operation)}</Alert>}
    {status.operation?.state === "failed" && <Alert severity="warning">{told(status.operation.code, status.operation.message)}</Alert>}
    {status.profiles && <>
      <Typography data-testid="desktop-active-profile">{t("Current profile", "当前资料")}: {copyLabel(status.profiles.activeCopyId)}</Typography>
      <Typography role="status" data-testid="desktop-next-profile">{t("Next launch", "下次启动")}: {copyLabel(status.profiles.nextCopyId)}</Typography>
      <TextField select label={t("Restored profile", "恢复资料副本")} value={copyId} onChange={event => setCopyId(event.target.value)} disabled={disabled}>
        <MenuItem value="">{t("Choose a restored copy", "选择恢复副本")}</MenuItem>
        {status.profiles.copies.map(item => <MenuItem key={item.copyId} value={item.copyId}>{copyLabel(item.copyId)}</MenuItem>)}
      </TextField>
      <Button disabled={disabled || !copyId} onClick={() => void selectCopy(copyId)}>{t("Use selected copy on next launch", "下次启动使用所选副本")}</Button>
      {status.profiles.unavailableCopies > 0 && <Alert severity="warning">{t("Some restored copies could not be verified and cannot be selected. Their files are retained.", "部分恢复副本未通过校验，暂不可选择，其文件已保留。")}</Alert>}
    </>}
    <Button disabled={disabled} onClick={() => void selectCopy(null)}>{t("Use original profile on next launch", "下次启动使用原资料")}</Button>
    {error != null && <Alert severity="error">{failure(error)}</Alert>}{message && <Typography role="status">{message}</Typography>}
  </Stack>;
}
