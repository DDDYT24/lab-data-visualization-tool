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

/** "p = 0.0006" as the server words it, or worded here where it sent the number alone. */
export const pWords = ({ p, pText }: { p: number; pText?: string }) => pText ?? `p ${formatP(p)}`;

/** "2, 21": the degrees of freedom of a statistic. */
export function formatDf(df: number | number[] | null | undefined) {
  if (df === null || df === undefined) return "—";
  return (Array.isArray(df) ? df : [df]).map(formatNumber).join(", ");
}

/** "(95% CI 71.7 to 259.3)", an open side as infinite; empty without an interval. */
export function formatInterval(lower: number | null, upper: number | null, level: number, language: Language) {
  if (lower === null && upper === null) return "";
  const to = language === "zh" ? " 至 " : " to ";
  const confidence = `${Number((level * 100).toPrecision(4))}% CI`;
  return `(${confidence} ${lower === null ? "−∞" : formatNumber(lower)}${to}${upper === null ? "∞" : formatNumber(upper)})`;
}

/** What an analysis found, for a line of text: "F(2, 21) = 90.8, p < 0.0001", one for each effect it tested. */
export function resultTexts(analysis: Analysis, names: FactorNames, language: Language): { term: string | null; text: string }[] {
  const { statistic, p, pText, df, effects, estimate } = analysis.result;
  // How strong a correlation is stands before the test of it, as in the exported text.
  const strength = estimate && ["r", "rho"].includes(estimate.name) ? `${estimate.name} = ${formatNumber(estimate.value)}${language === "zh" ? "，" : ", "}` : "";
  const text = (of: { name: string; value: number }, freedom: typeof df, found: { p: number; pText?: string }) =>
    `${of.name}${freedom === null ? "" : `(${formatDf(freedom)})`} = ${formatNumber(of.value)}${language === "zh" ? "，" : ", "}${pWords(found)}`;
  if (statistic && p !== null) return [{ term: null, text: strength + text(statistic, df, { p, pText }) }];
  return (effects ?? []).map((effect) => ({ term: termName(effect.term, analysis, names, language), text: text(effect.statistic, effect.df, effect) }));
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
  ec50_ratio: { en: "Geometric mean EC50 ratio", zh: "EC50 几何均值比" },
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
  levels_first: { en: "Each level with the first", zh: "各水平与第一个水平比较" },
  levels_all: { en: "Every pair of levels", zh: "各水平两两比较" },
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
    case "per_time":
      if (analysis.method === "mixed_model") return zh ? `；在每个水平基于拟合的模型比较各组，所有水平共用一个误差，作 ${adjustment} 校正`
        : `; the groups were compared at each level on the fitted model, with one error for all levels and ${adjustment} adjustment`;
      return zh ? `；在每个水平用该水平自身的误差比较各组，作 ${adjustment} 校正`
      : `; the groups were compared at each level on that level's own error, with ${adjustment} adjustment`;
    case "levels_first":
    case "levels_all": {
      const fitted = analysis.method === "mixed_model";
      const several = analysis.groups.length > 1;
      const first = formatLevel(analysis.result.comparisons?.rows[0]?.groups[1], language);
      const adjusted = zh ? `，作 ${adjustment} 校正` : `, with ${adjustment} adjustment`;
      if (zh) return `；${several ? `在每个${group}水平内` : ""}${fitted ? "基于拟合的模型" : "用每个单位自身的变化量"}${chosen === "levels_first" ? `将各水平与${first}比较` : "两两比较各水平"}${adjusted}`;
      return `; ${chosen === "levels_first" ? `each level was compared with ${first}` : "every pair of levels was compared"}${several ? ` within each ${group}` : ""} on ${fitted ? "the fitted model" : "each unit's own change"}${adjusted}`;
    }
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
export function methodLabel(method: string, language: Language) {
  if (method === "ec50_per_unit_welch") {
    return language === "zh" ? "按实验单位的 log10 EC50 进行 Welch t 检验" : "Welch t-test on per-unit log10 EC50";
  }
  if (method === "ec50_extra_sum_of_squares") {
    return language === "zh" ? "EC50 额外平方和 F 检验" : "EC50 extra sum-of-squares F test";
  }
  if (method === "ec50_intervals") {
    return language === "zh" ? "各曲线的 EC50，未作比较" : "EC50 of each curve, not compared";
  }
  return methods[method]?.label[language] ?? method;
}

export function analysisMethodLabel(analysis: Analysis, language: Language) {
  return methodLabel(analysis.method, language);
}

function ec50Reason(fallback: NonNullable<Analysis["ec50Fallback"]>, language: Language) {
  const zh = language === "zh";
  let reason: string;
  switch (fallback.reason) {
    case "units-not-declared":
      reason = zh ? "部分或全部观测未声明实验单位" : "some or all observations lack experimental unit IDs";
      break;
    case "too-few-units":
      reason = zh ? "每组至少需要两个实验单位" : "each group needs at least two experimental units";
      break;
    case "incomplete-unit-curve":
      reason = zh ? `实验单位 ${fallback.experimentalUnit} 的不同剂量少于五个`
        : `unit ${fallback.experimentalUnit} has fewer than five distinct doses`;
      break;
    case "unit-fit-failed":
      reason = zh ? `实验单位 ${fallback.experimentalUnit} 的 4PL 拟合失败`
        : `the 4PL fit failed for unit ${fallback.experimentalUnit}`;
      break;
  }
  if ("group" in fallback && fallback.group !== null) reason += ` (${fallback.group})`;
  return reason;
}

function poolingNotice(fallback: NonNullable<Analysis["ec50Fallback"]>, language: Language) {
  const reason = ec50Reason(fallback, language);
  return language === "zh" ? `使用合并曲线检验，原因是${reason}。` : ` The test used pooled curves because ${reason}.`;
}

/** Why the EC50s were not compared, and what a comparison needs. */
export function notComparedText(reason: NonNullable<Analysis["ec50NotCompared"]>, language: Language) {
  return language === "zh"
    ? `未比较 EC50：${ec50Reason(reason, language)}。比较需要每个值都声明实验单位，且每组至少两个单位。每个单位需要五个剂量，并能拟合出曲线。`
    : `The EC50s were not compared: ${ec50Reason(reason, language)}. A comparison needs an experimental unit on every value and at least two units per group. Each unit needs five doses and a curve that fits.`;
}

/** An EC50, and whether the data of its curve determine it. */
export function curveEc50(curve: { ec50: number; undetermined?: boolean }, language: Language) {
  return formatNumber(curve.ec50) + (!curve.undetermined ? "" : language === "zh" ? "（未确定）" : " (not determined)");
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
  if (analysis.method === "ec50_per_unit_welch") {
    const count = counts(n, language);
    core = zh ? `对${groupNames.join("和")}的每个实验单位分别拟合 4PL 曲线，用双侧 Welch t 检验比较 log10 EC50（实验单位数 n = ${count}）。将估计差值和置信区间反变换为 EC50 几何均值比及其区间。`
      : `A 4PL curve was fitted to each experimental unit in ${groupNames.join(" and ")} (n = ${count} units). A two-sided Welch t-test compared log10 EC50, and the difference and its confidence interval were back-transformed to a geometric mean EC50 ratio and interval.`;
  } else if (analysis.method === "ec50_intervals") {
    const curves = (analysis.result.curveEc50s ?? []).map((curve) =>
      `${formatLevel(curve.group, language)} ${curveEc50(curve, language)} (${formatNumber(curve.level * 100)}% ${zh ? "置信区间" : "CI"} [${formatNumber(curve.lower)}, ${formatNumber(curve.upper)}])`);
    core = zh ? `对每组拟合一条 4PL 曲线，EC50 为：${curves.join("；")}。区间只描述一次拟合，不代表实验之间的一致程度；未比较两者。`
      : `One 4PL curve was fitted to each group, with EC50: ${curves.join("; ")}. The intervals describe one fit, not the agreement between experiments, and the EC50s were not compared.`;
  } else if (analysis.method === "ec50_extra_sum_of_squares") {
    core = zh ? `用${label}比较${groupNames.join("和")}的共享与独立 EC50 模型。`
      : `An ${label} compared the shared and separate EC50 models for ${groupNames.join(" and ")}.`;
    if (analysis.ec50Fallback) core += poolingNotice(analysis.ec50Fallback, language);
    if (analysis.repeats) {
      const { observations, units } = analysis.repeats;
      core += zh ? `检验计入来自 ${units} 个实验单位的 ${observations} 个观测。`
        : ` The test counted ${observations} observations from ${units} experimental units.`;
    }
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
    if (analysis.method === "mixed_model") {
      const missing = analysis.result.missing?.readings ?? 0;
      const possible = levels * (analysis.result.units ?? 0);
      const gaps = !missing ? "" : zh ? `，${possible} 个读数中缺失 ${missing} 个` : `, with ${missing} of ${possible} readings missing`;
      core = zh ? `采用${label}（每个单位一个随机截距，Kenward-Roger 自由度）跟踪 ${units} 个单位在${within}的 ${levels} 个水平上的读数${between}${gaps}${followUp(analysis, names, language)}。`
        : `${label} with a random intercept per unit and Kenward-Roger degrees of freedom followed ${units} units over ${levels} levels of ${within}${between}${gaps}${followUp(analysis, names, language)}.`;
    } else core = zh ? `采用${label}（Greenhouse-Geisser 校正）跟踪 ${units} 个单位在${within}的 ${levels} 个水平上的读数${between}${followUp(analysis, names, language)}。`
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
    auc = zh ? `每个实验单位贡献一个梯形 AUC${analysis.aucTime ? "，时间以天计" : ""}。`
      : `Each experimental unit contributed one trapezoidal AUC${analysis.aucTime ? ", with time in days" : ""}. `;
    const missing = analysis.aucMissingInternalTimes?.length;
    if (missing) {
      auc += zh ? `${missing} 个实验单位缺少内部时间点。AUC 按实际观测时间点计算。`
        : `${missing} experimental ${missing === 1 ? "unit" : "units"} had missing internal time points. AUC used the observed times. `;
    }
  }
  const sentence = `${normalised(spec, byBatch, language)}${auc}${core}${confidence}${checks}`;
  return zh ? spaced(sentence) : sentence;
}
