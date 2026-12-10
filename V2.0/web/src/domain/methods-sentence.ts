import { methods } from "./capabilities";
import type { Analysis, Level } from "./research-analysis";

// The words around a stored analysis: its numbers as text, and the methods sentence a paper takes.
// Every number comes from the API; these only format it.

export type Language = "en" | "zh";
/** The column names the revision mapped, so the sentence says "genotype" rather than "group". */
export type FactorNames = { group?: string | null; factorB?: string | null; x?: string | null };
type Spec = { pairTimes: string[]; normalise?: { control: string; scale: "fold" | "percent" } | null };

/** Four significant digits, without an exponent for the values tests give, and a true minus sign. */
export function formatNumber(value: number) {
  return String(Number(value.toPrecision(4))).replace("-", "−");
}

/** A p-value in a table cell: two significant digits, trailing zeros kept; below 0.0001 its bound. */
export function formatPValue(p: number) {
  return p < 0.0001 ? "< 0.0001" : p.toPrecision(2);
}

/** A p-value in running text: "= 0.070" or "< 0.0001". */
export function formatP(p: number) {
  return p < 0.0001 ? "< 0.0001" : `= ${formatPValue(p)}`;
}

/** A space between Chinese and Latin text or digits, as Chinese typesetting puts it. */
function spaced(text: string) {
  return text.replace(/([一-鿿])([A-Za-z0-9(])/g, "$1 $2").replace(/([A-Za-z0-9)%])([一-鿿])/g, "$1 $2");
}

export function formatLevel(level: Level | undefined, language: Language) {
  if (level === null || level === undefined) return language === "zh" ? "未声明分组" : "Undeclared group";
  return typeof level === "number" ? formatNumber(level) : level;
}

const estimates: Record<string, Record<Language, string>> = {
  "mean difference": { en: "Mean difference", zh: "均值差" },
  mean: { en: "Mean", zh: "均值" },
  "location shift": { en: "Location shift", zh: "位置偏移" },
  pseudomedian: { en: "Pseudomedian", zh: "伪中位数" },
  ec50_difference: { en: "EC50 difference", zh: "EC50 差值" },
  r: { en: "Pearson r", zh: "Pearson r" },
  rho: { en: "Spearman rho", zh: "Spearman rho" },
};

export function estimateName(name: string, language: Language) {
  return estimates[name]?.[language] ?? name;
}

const adjustments: Record<string, Record<Language, string>> = {
  holm: { en: "Holm", zh: "Holm" },
  sidak: { en: "Šidák", zh: "Šidák" },
  bonferroni: { en: "Bonferroni", zh: "Bonferroni" },
  bh: { en: "Benjamini-Hochberg", zh: "Benjamini-Hochberg" },
};

export function adjustmentName(key: string, language: Language) {
  return adjustments[key]?.[language] ?? key;
}

const comparisonNames: Record<string, Record<Language, string>> = {
  tukey: { en: "Tukey-Kramer", zh: "Tukey-Kramer" },
  dunnett: { en: "Dunnett", zh: "Dunnett" },
  games_howell: { en: "Games-Howell", zh: "Games-Howell" },
  dunn: { en: "Dunn", zh: "Dunn" },
  within_group: { en: "Within each group", zh: "组内比较" },
  per_time: { en: "At each level", zh: "按水平比较" },
};

export function comparisonName(key: string, language: Language) {
  return comparisonNames[key]?.[language] ?? key;
}

/** The repeated factor's column: factor B when the analysis read it, otherwise x. */
function withinName(analysis: Analysis, names: FactorNames, language: Language) {
  const name = analysis.design?.within === "factorB" ? names.factorB : names.x;
  return name || (language === "zh" ? "重复因素" : "the repeated factor");
}

export function termName(term: string, analysis: Analysis, names: FactorNames, language: Language) {
  const group = names.group || (language === "zh" ? "分组" : "Group");
  const second = analysis.design?.within ? withinName(analysis, names, language) : names.factorB || (language === "zh" ? "因素 B" : "Factor B");
  if (term === "group") return group;
  if (term === "interaction") return `${group} × ${second}`;
  return second;
}

function counts(values: number[], language: Language) {
  if (values.length === 2) return language === "zh" ? `${values[0]} 和 ${values[1]}` : `${values[0]} and ${values[1]}`;
  return values.join(language === "zh" ? "、" : ", ");
}

function unitPhrase(analysis: Analysis, language: Language) {
  const zh = language === "zh";
  if (analysis.analysisUnit === "experimental_unit") return zh ? "每个独立实验单位取一个值" : "using one value per independent experimental unit";
  if (analysis.analysisUnit === "sample") return zh ? "每个样本取一个值" : "using one value per sample";
  return zh ? "每个观测值计为 n" : "counting each observation as n";
}

/** "n = 8 and 8", with the units behind the observations when technical repeats were counted. */
function nText(analysis: Analysis, values: string, language: Language) {
  const repeats = analysis.repeats;
  if (!repeats) return `n = ${values}`;
  return language === "zh" ? `n = ${values}，${repeats.observations} 个观测来自 ${repeats.units} 个单位`
    : `n = ${values}; ${repeats.observations} observations from ${repeats.units} units`;
}

function sides(analysis: Analysis, language: Language) {
  const alternative = analysis.parameters.alternative;
  if (language === "zh") return alternative === "two-sided" ? "双侧" : alternative === "less" ? "单侧，小于" : "单侧，大于";
  return alternative === "two-sided" ? "two-sided" : `one-sided, ${alternative}`;
}

function followUp(analysis: Analysis, names: FactorNames, language: Language) {
  const zh = language === "zh";
  const chosen = analysis.parameters.comparisons;
  const adjustment = adjustmentName(analysis.parameters.adjustment, language);
  const group = names.group || (zh ? "分组" : "group");
  switch (chosen) {
    case "tukey": return zh ? "，随后用 Tukey-Kramer 法两两比较" : ", followed by Tukey-Kramer comparisons of every pair";
    case "games_howell": return zh ? "，随后用 Games-Howell 法两两比较" : ", followed by Games-Howell comparisons of every pair";
    case "dunnett": {
      const control = analysis.parameters.control ?? formatLevel(analysis.groups[0]?.group, language);
      return zh ? `，随后用 Dunnett 法与${control}比较` : `, followed by Dunnett's comparisons with ${control}`;
    }
    case "dunn": return zh ? `，随后用 Dunn 检验两两比较，作 ${adjustment} 校正` : `, followed by Dunn's comparisons of every pair with ${adjustment} adjustment`;
    case "within_group": {
      const b = names.factorB || (zh ? "因素 B" : "factor B");
      return zh ? `；在每个${group}水平内用合并误差比较${b}各水平，作 ${adjustment} 校正`
        : `; the levels of ${b} were compared within each ${group} on the pooled error, with ${adjustment} adjustment`;
    }
    case "per_time": return zh ? `；在每个水平用该水平自身的误差比较各组，作 ${adjustment} 校正`
      : `; the groups were compared at each level on that level's own error, with ${adjustment} adjustment`;
    default: return "";
  }
}

function normalised(spec: Spec, byBatch: boolean, language: Language) {
  const normalise = spec.normalise;
  if (!normalise) return "";
  if (language === "zh") {
    const scale = normalise.scale === "fold" ? "倍数" : "对照百分比";
    return byBatch ? `数值按同批次${normalise.control}的均值归一化（${scale}）。` : `数值按${normalise.control}的均值归一化（${scale}）。`;
  }
  const scale = normalise.scale === "fold" ? "fold change" : "percent of control";
  return byBatch ? `Values were normalised to the mean of ${normalise.control} in their batch (${scale}). `
    : `Values were normalised to the mean of ${normalise.control} (${scale}). `;
}

/** One sentence for a paper's methods: the test, its units and n, and what followed it. */
export function analysisMethodLabel(analysis: Analysis, language: Language) {
  if (analysis.method === "ec50_extra_sum_of_squares") {
    return language === "zh" ? "EC50 额外平方和 F 检验" : "EC50 extra sum-of-squares F test";
  }
  return methods[analysis.method]?.label[language] ?? analysis.method;
}

export function methodsSentence(
  analysis: Analysis, spec: Spec, names: FactorNames, language: Language, byBatch = false,
) {
  const zh = language === "zh";
  const method = methods[analysis.method];
  const label = analysisMethodLabel(analysis, language);
  const family = method?.family;
  const n = analysis.groups.map((group) => group.n);
  const groupNames = analysis.groups.map((group) => formatLevel(group.group, language));
  const unit = unitPhrase(analysis, language);
  const side = sides(analysis, language);
  let core: string;
  if (analysis.method === "ec50_extra_sum_of_squares") {
    core = zh ? `用${label}比较${groupNames.join("和")}的共享与独立 EC50 模型。`
      : `An ${label} compared the shared and separate EC50 models for ${groupNames.join(" and ")}.`;
  } else if (family === "one_sample") {
    const mu = formatNumber(analysis.parameters.mu);
    const count = nText(analysis, String(n[0]), language);
    core = zh ? `采用${label}（${side}）将${groupNames[0]}与 ${mu} 比较，${unit}（${count}）。`
      : `${label} (${side}) compared ${groupNames[0]} with ${mu}, ${unit} (${count}).`;
  } else if (family === "two_groups") {
    const count = nText(analysis, counts(n, language), language);
    core = zh ? `采用${label}（${side}）比较${groupNames[0]}与${groupNames[1]}，${unit}（${count}）。`
      : `${label} (${side}) compared ${groupNames[0]} with ${groupNames[1]}, ${unit} (${count}).`;
  } else if (family === "paired_readings") {
    const [first, second] = spec.pairTimes;
    core = zh ? `采用${label}（${side}）在 ${n[0]} 对样本内比较${second}与${first}。`
      : `${label} (${side}) compared ${second} with ${first} within each of ${n[0]} pairs.`;
  } else if (family === "groups") {
    const count = nText(analysis, counts(n, language), language);
    core = zh ? `采用${label}比较 ${n.length} 组，${unit}（${count}）${followUp(analysis, names, language)}。`
      : `${label} compared ${n.length} groups, ${unit} (${count})${followUp(analysis, names, language)}.`;
  } else if (family === "two_factor") {
    const a = names.group || (zh ? "分组" : "group");
    const b = names.factorB || (zh ? "因素 B" : "factor B");
    const range = `${Math.min(...n)}–${Math.max(...n)}`;
    const count = nText(analysis, zh ? range : `${range} per combination`, language);
    core = zh ? `采用${label}（III 型平方和）检验${a}、${b}及其交互作用，${unit}（每个组合 ${count}）${followUp(analysis, names, language)}。`
      : `${label} with Type III sums of squares tested ${a}, ${b} and their interaction, ${unit} (${count})${followUp(analysis, names, language)}.`;
  } else if (family === "repeated") {
    const within = withinName(analysis, names, language);
    const levels = analysis.result.levels?.length ?? 0;
    const units = analysis.result.units ?? "?";
    const a = names.group || (zh ? "分组" : "group");
    const between = n.length > 1 ? (zh ? `，分为${a}的 ${n.length} 组` : ` in ${n.length} groups of ${a}`) : "";
    core = zh ? `采用${label}（Greenhouse-Geisser 校正）跟踪 ${units} 个单位在${within}的 ${levels} 个水平上的读数${between}${followUp(analysis, names, language)}。`
      : `${label} with the Greenhouse-Geisser correction followed ${units} units over ${levels} levels of ${within}${between}${followUp(analysis, names, language)}.`;
  } else {
    const x = names.x || "x";
    const count = nText(analysis, zh ? `${n[0]} 对` : `${n[0]} pairs`, language);
    core = zh ? `采用${label}（${side}）分析${x}与测量值的关系，${unit}（${count}）。`
      : `${label} (${side}) related ${x} to the value, ${unit} (${count}).`;
  }
  const estimate = analysis.result.estimate;
  const estimateInterval = estimate !== null && (estimate.lower !== null || estimate.upper !== null);
  const intervals = estimateInterval
    || analysis.result.comparisons?.rows.some((row) => row.lower !== null || row.upper !== null);
  const confidenceLevel = estimateInterval ? estimate.level : analysis.parameters.confidence;
  const digits = estimateInterval && analysis.result.exact ? 3 : 4;
  const level = Number((confidenceLevel * 100).toPrecision(digits));
  const confidence = intervals ? (zh ? `区间为 ${level}% 置信区间。` : ` Intervals are ${level}% confidence intervals.`) : "";
  const spread = !!analysis.assumptions?.brownForsythe;
  const checks = !analysis.assumptions ? "" : zh
    ? `报告 Shapiro-Wilk${spread ? " 与 Brown-Forsythe" : ""} 检验结果，不用于选择检验方法。`
    : ` ${spread ? "Shapiro-Wilk and Brown-Forsythe tests are" : "The Shapiro-Wilk test is"} reported, not used to choose the test.`;
  let auc = "";
  if (analysis.inputTransform) {
    auc = zh ? "每个实验单位贡献一个梯形 AUC。" : "Each experimental unit contributed one trapezoidal AUC. ";
    const missing = analysis.aucMissingInternalTimes?.length;
    if (missing) {
      auc += zh ? `${missing} 个实验单位缺少内部时间点。AUC 按实际观测时间点计算。`
        : `${missing} experimental ${missing === 1 ? "unit" : "units"} had missing internal time points. AUC used the observed times. `;
    }
  }
  const sentence = `${normalised(spec, byBatch, language)}${auc}${core}${confidence}${checks}`;
  return zh ? spaced(sentence) : sentence;
}
