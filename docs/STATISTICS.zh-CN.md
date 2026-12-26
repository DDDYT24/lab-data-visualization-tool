# LabViz 如何计算统计结果

[English](STATISTICS.md) · [简体中文](STATISTICS.zh-CN.md)

本页说明 LabViz 显示的每个数字是怎么算出来的：用什么方法、有哪些选项和默认值、缺失值和排除的值如何处理、结果拿什么核对。
代码在 [`V2.0/api/labviz_api/engine`](../V2.0/api/labviz_api/engine)。LabViz 会在检验旁边写出它的前提；前提是否成立、
实验设计是否合理，由你判断。

- [哪些值参与计算](#哪些值参与计算)
- [汇总与误差线](#汇总与误差线)
- [检验](#检验)
- [检验之后的比较](#检验之后的比较)
- [前提检查](#前提检查)
- [计数](#计数)
- [生存](#生存)
- [曲线拟合](#曲线拟合)
- [比较两个 EC50](#比较两个-ec50)
- [曲线下面积与归一化](#曲线下面积与归一化)
- [由导入文件制作的图](#由导入文件制作的图)
- [答案键的来源](#答案键的来源)
- [与 GraphPad Prism 结果不同之处](#与-graphpad-prism-结果不同之处)

## 哪些值参与计算

**统计单位。** 检验默认每个实验单位取一个值，也可以选样本或单个读数。同一单位的多个读数先取平均，但只有在它们被声明为
同一样本、同一时间的技术重复时才这样做；否则 LabViz 会拒绝计算，不作猜测。新图的汇总：每个值都写明实验单位时按实验单位，
否则每个值都写明样本时按样本，再否则按读数。

**排除的值。** 不进入任何汇总、检验或拟合，并连同理由列在保存的结果里。

**缺失值。** 不做任何填补。只要还有未观测到的值（缺失、失败、低于检出限等）没有排除，就不能作图；请排除它并写明理由。
配对检验要求每个样本的两个读数都在。重复测量中，在某些水平没有读数的单位会保留，改为拟合混合模型。计数表和生存表见各自章节。

**单侧与双侧。** t 检验、Wilcoxon 和 Mann-Whitney 检验、相关以及 Dunnett 比较默认双侧，可以选单侧。其余只有双侧。

**置信水平。** 默认 95%；检验、拟合和生存可取 50% 到 99.9%。

**效应量。** LabViz 给出数据原尺度上的估计值和置信区间，见各节。不计算 Cohen's d、η² 等标准化效应量。

## 汇总与误差线

*n* 是参与汇总的单位数。误差线至少需要两个。

| 选项 | 中心 | 误差线 |
| --- | --- | --- |
| 均值、中位数 | 均值或中位数 | 无 |
| 均值 ± 标准差 | 均值 | 样本标准差，除数为 *n* − 1 |
| 均值 ± 标准误 | 均值 | 标准差 / √*n* |
| 均值及 95% 置信区间 | 均值 | *t*(0.975, *n* − 1) × 标准误 |
| 中位数及四分位区间 | 中位数 | 第 25 到第 75 百分位数 |

新建的散点、柱状和小提琴图显示均值 ± 标准差；有一组少于三个值时只显示均值。箱线图除非你选择，否则箱旁不另加汇总。

- **四分位数**在秩 1 + (*n* − 1)*p* 处插值（R 的类型 7），箱线图也一样。须线到 1.5 倍四分位距内最远的读数。
- **小提琴**是读数的高斯核密度。带宽为标准差 × *n*^(−1/5)，也可以自己设定；轮廓在最低和最高读数之外各延伸三个带宽。
  至少需要三个读数。

## 检验

差值为第一组减第二组；配对读数为第二个减第一个。数值没有变化时拒绝计算。

| 检验 | 计算内容 | 估计值与区间 | 最少数值 |
| --- | --- | --- | --- |
| 单样本 t | 与给定值（默认 0）比较的 *t* | 均值，*t* 区间 | 2 |
| Welch t | 两组方差分开的 *t*，Welch 自由度 | 均值差，*t* 区间 | 每组 2 |
| Student t | 合并方差的 *t* | 均值差，*t* 区间 | 每组 2 |
| 配对 t | 对差值做单样本 *t* | 平均差，*t* 区间 | 2 对 |
| Wilcoxon 符号秩（配对，或与给定值比较） | 正差值的秩和 *V* | Hodges-Lehmann 估计与区间 | 1 |
| Mann-Whitney | *W*，即第一组的 *U* | Hodges-Lehmann 位置偏移与区间 | 每组 1 |
| 单因素方差分析 | 合并方差的 *F* | 见比较 | 每组 2 |
| Welch 方差分析 | 方差分开的 *F* | 见比较 | 每组 2 |
| Kruskal-Wallis | 经结校正的 *H*，自由度为组数 − 1 | 见比较 | 每组 1 |
| 双因素方差分析 | 分组、因素 B 及交互作用的 *F*；III 型平方和，误差跨单元格合并 | 见比较 | 每格 1，且数值多于格数 |
| 重复测量方差分析 | 重复因素的 *F*，多组时还有分组与交互作用；III 型 | 见比较 | 每组 2 个单位 |
| 混合模型 | 有读数缺失时的同样几项 | 见比较 | 每组 2 个单位 |
| Pearson | *t* = *r*√(*n* − 2)/√(1 − *r*²) | *r*，4 对起给出 Fisher *z* 区间 | 3 对 |
| Spearman | 秩的 Pearson *r* | ρ，无区间 | 3 对 |

**秩检验。** 少于 50 个值（Mann-Whitney 指每组）时 p 值是精确的，有结时也是。50 个起用正态近似，并做结校正和连续性校正。
精确的符号秩检验把零差值与其他差值一起排秩，然后不计入秩和；近似时先去掉零差值。精确区间达不到任意置信水平，
所以会同时给出它实际达到的水平。

**重复测量。** 映射了因素 B 时以它为重复因素，否则用 x。它和交互作用的 *F* 对两个自由度都做 Greenhouse-Geisser 校正。
分组效应按每个单位的平均读数检验。

**混合模型。** 有单位在某个水平没有读数时由 LabViz 选用，并在结果中写明。每个分组与水平的组合有自己的均值，每个单位有一个
随机截距；方差用 REML 估计。检验为 III 型，协方差和自由度按 Kenward 与 Roger（1997），采用 Halekoh 与 Højsgaard（2014）
给出的形式。它假设读数随机缺失、同一单位内的读数相关性相等（球形性）；不做 Greenhouse-Geisser 校正。

**Spearman。** 不超过 9 对且无结时，p 值由全部排列算出；否则由 *t* = ρ/√((1 − ρ²)/(*n* − 2)) 得到。

横轴为 x 的图上，如果组间比较会把多个 x 值混在一起，LabViz 会拒绝。请筛选到一个 x，或比较曲线下面积。

## 检验之后的比较

除非你选择，否则不做。

| 比较 | 接在 | 比较什么 | p 值与区间 |
| --- | --- | --- | --- |
| Tukey-Kramer | 单因素方差分析 | 每两组 | 学生化极差，合并方差 |
| Dunnett | 单因素方差分析 | 各组减对照组（未指定时为第一组） | 多元 *t*，积分不用随机数 |
| Games-Howell | Welch 方差分析 | 每两组 | 学生化极差，方差分开，每对各有 Welch 自由度 |
| Dunn | Kruskal-Wallis | 每两组 | 平均秩的 *z*，含结校正；无区间 |
| 组内各水平 | 双因素方差分析 | 因素 B 的每两个水平 | 用方差分析误差的 *t* |
| 各水平上的组间 | 重复测量 | 每两组 | 只用该水平误差的 *t*，自由度为单位数 − 组数 |
| 组内各水平（每两个，或与第一个比） | 重复测量 | 同一批单位的两个水平 | 用单位自身变化量的 *t*，其方差跨组合并；只有一组时即配对 t 检验 |

混合模型之后，最后两种比较基于拟合的模型：所有水平共用一个误差，每个比较各有 Kenward-Roger 自由度。

**LabViz 2.6 及更早版本保存的 Dunnett 图。** p 值正确；95% 置信区间的误差不到其宽度的 1%，但部分 99% 区间过宽很多倍。
已保存的图不会自动改变，打开后重新保存即可得到准确区间。

**多重校正。** Tukey、Dunnett 和 Games-Howell 由各自的分布完成校正。Dunn 比较以及双因素方差分析、重复测量之后的比较一起校正，
可选 Holm（默认）、Šidák、Bonferroni 或 Benjamini-Hochberg。Holm 和 Benjamini-Hochberg 只校正 p 值，所以区间取 Bonferroni
水平。未校正的 p 值也会保存。

## 前提检查

显示在检验旁边，从不用来选择检验。

- **Shapiro-Wilk**（Royston 算法）：对每组、双因素方差分析的每个单元格或配对差值计算，需要 3 到 5000 个不全相等的值。
- **Brown-Forsythe**，即以中位数为中心的 Levene 检验：用于各有至少两个值的独立组或单元格。

重复测量和相关没有这两项。

## 计数

表中每列是一组，每行是一种结果。每格都要填整数，零也要写；空格会被拒绝，合计为零的组或结果也会被拒绝。

- **Pearson 卡方**是默认方法。2 × 2 表带 Yates 连续性校正。有期望频数小于 1，或超过 20% 的期望频数小于 5 时，结果会标明。
- **Fisher 精确检验**为双侧：2 × 2 表用超几何分布，总计数上限 1024；更大的表用全部置换，总计数上限 7。超出时 LabViz 会拒绝，
  并提示改用卡方检验。

在 Prism 文件里被划去的计数没有数值，所以整张表会被拒绝；如果整组或整种结果都被划去，则只去掉它。LabViz 不计算比值比或相对危险度。

## 生存

每行一个个体：时间、事件（1）或删失（0）、分组。有值被划去的个体从一开始就不计入。

- **Kaplan-Meier。** 给出每个时间之后的生存率；在事件发生的同一时间删失的个体仍算在风险集内。置信带为非对称的 log-log 区间；
  生存率到 0 时该区间没有定义，置信带到此为止。
- **中位生存时间**是生存率首次降到 50% 或以下的时间。曲线恰好在 50% 处持平时，取这一段的中点。它的区间用同样的方法从置信带读出。
- **对数秩检验**一次比较所有组（2 到 100 组）：卡方，自由度为组数 − 1，同时发生的事件用超几何方差。LabViz 不计算风险比。

## 曲线拟合

在测量值的原尺度上做最小二乘，每个点权重相同。

| 模型 | 方程 | 报告的参数 |
| --- | --- | --- |
| 剂量反应，4PL | y = Bottom + (Top − Bottom) / (1 + (x/EC50)^Hill)，Top 高于 Bottom | Bottom、Top、EC50、Hill |
| Michaelis-Menten | y = Vmax·x / (Km + x) | Vmax、Km |
| 单相衰减 | y = Plateau + Span·e^(−kx) | Plateau、Span、k、t½ = ln 2 / k |
| 单相增长 | y = Plateau − Span·e^(−kx) | Plateau、Span、k、t½ |

- 曲线下降时 Hill 为正，上升时为负。
- 同一 x 上声明过的技术重复先取平均；其他读数各算一个点。
- 标准误由解处的雅可比矩阵和残差方差 RSS/(*n* − *p*) 得到。区间为估计值 ± *t* × 标准误，因此是对称的；t½ 的误差由 k 的误差推出。
- AIC 把残差方差也算作一个参数。
- 点数必须多于参数个数，不同的 x 值不能少于参数个数。4PL 要求所有剂量大于零，其他模型不允许负的 x。
- 拟合不收敛、数据无法区分各参数、或参数停在允许范围的边界时，LabViz 会拒绝。

Pearson 相关图上的线是普通最小二乘直线。

## 比较两个 EC50

先对每个实验单位各拟合一条 4PL 曲线，再对各单位的 log10 EC50 做双侧 Welch t 检验。估计值是几何均值之比，第一组比第二组。

这需要两组、每个值都写明实验单位、每组至少两个单位、每个单位至少五个不同剂量。缺少任何一项，或有单位的曲线拟合不出来，就没有 p 值：
LabViz 给出每组曲线的 EC50 和区间，并说明为什么没有比较。V2.6 及更早版本保存的结果里可能有对合并读数做的额外平方和 F 检验；
它们按保存时的样子显示，不再新做。

## 曲线下面积与归一化

**曲线下面积。** 在每个单位的测量时间之间用梯形法，基线可取零（默认）、该单位的第一个读数或你给的值。基线以下的面积为负，会被减去。
每个单位得到一个面积，再进入两组或多组检验。参与比较的单位必须有相同的首末时间。中间缺少的时间用直线连接，并在结果中说明。

**归一化到对照。** 声明了批次时，每个值除以本批对照的均值，否则除以全部对照值的均值；以倍数或百分比表示。

## 由导入文件制作的图

这类图有拟合和误差线，没有检验。所需的列中有缺失值的行不计入；拟合会报告去掉了多少行。

- **拟合：** 线性和多项式（1 到 3 次）用最小二乘。对数拟合使用 ln x；指数和幂函数是对 ln y 的直线拟合，因此非正值不计入，并报告个数。
  R² 按测量值的原尺度计算。
- **加权拟合：** 权重为 1/误差²，取自误差列；误差不大于零的行不计入。
- **稳健拟合（仅线性）：** Huber 方法，迭代重加权，调节常数 1.345，尺度取自绝对中位差，最多 50 轮。没有置信带。
- **区间带：** 90%、95%（默认）或 99%。可以是每个 x 处均值的区间，用 Student *t* 或 400 次残差重抽样（固定种子）；
  线性和多项式拟合还可以是单个未来值的预测区间，或覆盖整条线的 Working-Hotelling 带。
- **误差线：** 同一 x 上至少两个值的标准差、标准误或 *t* 区间，或你自己的误差列。
- **热图：** 每两列之间的 Pearson 相关，使用两列都有值的行。
- **直方图：** 按 NumPy 的 `auto` 规则分组。

区间带和稳健拟合的更多说明见 [V2.2 统计约定](../V2.0/docs/STATISTICS_CONTRACT_V2.2.md)（英文）。

## 答案键的来源

测试把 LabViz 与 R 4.6.2 对合成数据算出的数字逐一比较。R 脚本在
[`V2.0/api/scripts/answer_keys`](../V2.0/api/scripts/answer_keys)，输出在
[`V2.0/api/tests/fixtures/answer_keys`](../V2.0/api/tests/fixtures/answer_keys)。

| 结果 | R 函数（包） | 测试要求的一致程度（除注明外为相对误差） |
| --- | --- | --- |
| t 检验 | `t.test` | 1e-8 |
| Wilcoxon、Mann-Whitney | `wilcox.test` | 1e-8；近似法的区间和估计值为绝对误差 1e-4 |
| 单因素方差分析、Tukey | `aov`、`TukeyHSD` | 1e-8；Tukey 区间为绝对误差 1e-5 |
| Dunnett | `glht`（multcomp 1.4-32） | p 值绝对误差 1e-3，区间为其宽度的 0.5%，因为 R 的积分是随机化的；临界值另与 Dunnett（1964）发表的表一致 |
| Welch 方差分析、Games-Howell | `oneway.test`、`games_howell_test`（rstatix 1.1.0） | 1e-8；区间为绝对误差 1e-5 |
| Kruskal-Wallis、Dunn | `kruskal.test`、`dunnTest`（FSA 0.10.1） | 1e-8 |
| 多重校正 | `p.adjust`；Šidák 按公式 | 1e-12 |
| 双因素方差分析及比较 | `Anova`（car 3.1-5）、emmeans 2.0.5 | 1e-8 |
| 重复测量及比较 | `aov_car`（afex 1.5-1）、emmeans 2.0.5 | 1e-8 |
| 混合模型及比较 | `mixed`（afex 1.5-1）、pbkrtest 0.5.5、lme4 2.1-0、emmeans 2.0.5 | 1e-5 或更严 |
| Pearson、Spearman | `cor.test`；10 对起或有结时用 `exact = FALSE` | 1e-8 |
| Shapiro-Wilk、Brown-Forsythe | `shapiro.test`、`leveneTest`（car 3.1-5） | 1e-8 |
| Fisher、卡方 | `fisher.test`、`chisq.test` | 1e-12 |
| Kaplan-Meier、对数秩 | `survfit`、`survdiff`（survival 3.8-12） | 1e-9 |
| 4PL、按单位的 EC50 比 | `drm`（drc 4.0-0）、`t.test` | 2e-3；比值的 p 值 5e-3 |
| Michaelis-Menten、单相模型 | `nls` | 2e-3 |
| 曲线下面积 | 在 R 中写出的梯形法 | 1e-12 |

有两部分没有 R 的答案键。误差线与手工算出的数值核对。由导入文件制作的图，其拟合与
[合成案例](../V2.0/api/samples/v22/statistics_answer_keys.json)核对的是系数和 R² 的已知范围，不是逐位比较。

## 与 GraphPad Prism 结果不同之处

这里只列出能由代码和 GraphPad 自己的网页共同证实的差异，网页内容以 2026 年 12 月 23 日为准。如果你发现这里没有的差异，欢迎
[报告](https://github.com/DDDYT24/lab-data-visualization-tool/issues)。

| | LabViz | Prism |
| --- | --- | --- |
| 四分位数 | 秩 1 + (*n* − 1)*p* | 秩 (*n* + 1)*p*（[百分位数](https://www.graphpad.com/guides/prism/latest/statistics/stat_percentiles_and_the_median.htm)） |
| 小提琴轮廓 | 在数据之外延伸三个带宽 | 止于最低和最高值（[小提琴图](https://www.graphpad.com/guides/prism/latest/user-guide/graphing-box-and-whisker-and-v.htm)） |
| Mann-Whitney | 两组都少于 50 个值时精确 | 较小的一组不超过 100 个值时精确（[Mann-Whitney](https://www.graphpad.com/guides/prism/latest/statistics/how_the_mann-whitney_test_works.htm)） |
| Wilcoxon 符号秩 | 少于 50 对时精确；零差值按上文处理 | 少于 200 对时精确；零差值的处理方法由你选择（[Wilcoxon](https://www.graphpad.com/guides/prism/latest/statistics/how_the_wilcoxon_matched_pairs_test_works.htm)） |
| Dunn | 默认 Holm | p 值乘以比较次数（[Dunn](https://www.graphpad.com/guides/prism/latest/statistics/stat_how_the_dunn_method_for_nonpar.htm)）；在 LabViz 中选 Bonferroni 即相同 |
| Spearman | 不超过 9 对且无结时精确；无区间 | 不超过 17 对时精确，含有结的情况；超过 10 对时给出近似区间（[相关](https://www.graphpad.com/guides/prism/latest/statistics/stat_interpreting_results_correlati.htm)） |
| 有读数缺失的重复测量 | Kenward-Roger 自由度 | 11.2.0 起提供同一方法；更早版本用另一种，GraphPad 称它只在数据平衡且完整时可靠（[发布说明](https://www.graphpad.com/updates/prism-11-2-0-release-notes)、[自由度](https://www.graphpad.com/guides/prism/latest/statistics/stat_denominator-df-mixed-model.htm)） |
| 生存置信带 | log-log | 推荐 log-log；为旧文件保留的对称区间与之不同（[生存选项](https://www.graphpad.com/guides/prism/latest/statistics/stat_analysis_choices_for_survival.htm)） |
| Hill 斜率的符号 | 曲线下降时为正 | 曲线下降时为负（[方程](https://www.graphpad.com/guides/prism/latest/curve-fitting/reg_dr_inhibit_variable.htm)） |
| EC50 的区间 | 对称 | 对称，或用剖面似然得到的非对称区间；对 EC50，GraphPad 推荐后者（[EC50 区间](https://www.graphpad.com/guides/prism/latest/curve-fitting/reg_why_prism_fits_the_logec50_rat.htm)） |
| 比较两个 EC50 | 每个实验单位一条曲线，再做 Welch t 检验 | GraphPad 的示例用额外平方和 F 检验比较对全部数据的两种拟合（[示例](https://www.graphpad.com/guides/prism/latest/curve-fitting/reg_example_global_nonlin.htm)） |
| 曲线下面积 | 每个单位一个面积；基线以下的部分会被减去 | 除非你更改，否则忽略基线以下的峰和低于 Y 范围 10% 的峰；重复读数合成一个带误差的面积（[曲线下面积](https://www.graphpad.com/guides/prism/latest/statistics/stat_area_under_the_curve.htm)） |

各单元格样本量不同的双因素方差分析并无方法上的差别：输入单个数值时，Prism 报告的也是
[III 型平方和](https://www.graphpad.com/guides/prism/latest/statistics/how_prism_computes_two-way_anova.htm)。
