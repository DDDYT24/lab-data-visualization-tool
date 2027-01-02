"use client";

import { useLocale } from "next-intl";

/** Picks between two wordings that stand beside each other. */
export function useWording() {
  const zh = useLocale().startsWith("zh");
  return (en: string, cn: string) => zh ? cn : en;
}

/** The roles a column of a file can have. */
export const roles = [
  ["value", "Measurement value", "测量值"], ["sample", "Sample ID", "样本编号"],
  ["experimentalUnit", "Independent experimental unit", "独立实验单位"],
  ["technicalRepeat", "Technical repeat", "技术重复编号"], ["unit", "Unit column", "单位列"],
  ["state", "Measurement state", "测量状态"], ["group", "Group", "分组"],
  ["parentSample", "Parent sample", "母样本编号"], ["time", "Time point", "时间点"],
  ["batch", "Batch", "批次"], ["pair", "Pair key", "配对键"], ["limit", "Limit value", "检出／定量限"],
  ["error", "Error of a mean", "均值的误差"], ["n", "n of a mean", "均值的 n"],
  ["reported", "Reported text", "原始报告文本"], ["measurementType", "Measurement type", "测量类型"],
  ["role", "Sample / blank / standard / control", "样本／空白／标准／对照"],
  ["notes", "Notes", "实验备注"], ["recordLink", "Local record reference", "本地实验记录引用"],
] as const;
/** What a first chart needs. The other roles are folded away. */
export const firstRoles: ReadonlySet<string> = new Set(["value", "group", "factorB"]);
// Roles added in V2.5, worded from the messages.
export const newRoles = [["factorB", "roleFactorB"], ["x", "roleX"]] as const;
export const states: Record<string, [string, string]> = {
  observed: ["Observed", "已测得"], missing: ["Missing", "缺失"],
  not_measured: ["Not measured", "未测量"], failed: ["Failed", "测量失败"],
  below_detection: ["Below detection", "低于检出限"],
  below_quantification: ["Below quantification", "低于定量限"],
  out_of_range: ["Out of range", "超量程"], saturated: ["Saturated", "饱和"],
};
