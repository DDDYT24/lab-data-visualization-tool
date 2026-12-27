<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="V2.0/assets/labviz-logo-dark.svg">
  <img src="V2.0/assets/labviz-logo.svg" alt="LabViz 标志" width="320">
</picture>

# LabViz

**乱糟糟的实验表格进来，能投稿的图出去。全程在你自己的电脑上。**

[![CI](https://github.com/DDDYT24/lab-data-visualization-tool/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DDDYT24/lab-data-visualization-tool/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DDDYT24/lab-data-visualization-tool?label=stable&color=0f766e)](https://github.com/DDDYT24/lab-data-visualization-tool/releases/latest)
[![Windows](https://img.shields.io/badge/Windows-desktop-2563eb)](https://github.com/DDDYT24/lab-data-visualization-tool/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748b)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md) · [使用指南](docs/GUIDE.zh-CN.md) · [更新记录](CHANGELOG.md) · [V2.8 发布说明](V2.0/RELEASE_NOTES_V2.8.md)

</div>

你好，我是 LabViz。从 Excel 粘贴一张表，图马上就出来，每个数值都是一个点。选好检验，括号标在图上，数字写在图下。然后我把它整理成能放进论文的图，图上每个点来自哪一行，我都能指给你看。

<p align="center">
  <img src="docs/readme/paste-to-test.zh.webp" alt="录屏：粘贴两组数据的表格，出现带均值和 SD 的原始点，选择 Welch t 检验后，图上出现写着 p = 0.0004 的括号" width="900">
</p>

## 一张图是怎么来的

<table>
  <tr>
    <td width="50%"><img src="docs/readme/replicates.zh.png" alt="三组数据，组名下写着 n = 5 和 15 个读数，括号是与对照的 Dunnett 比较"></td>
    <td width="50%"><img src="docs/readme/workbook.zh.png" alt="链接的工作簿有改动：一个单元格改了，新增一行，并列出前后的 n、均值差和 p"></td>
  </tr>
  <tr>
    <td><b>1. 告诉我重复是什么意思。</b>同一只小鼠测三次还是一只小鼠。我先取平均，你的 n 不会被悄悄放大。</td>
    <td><b>2. 继续在 Excel 里录数据。</b>把工作簿链接过来，你一保存，我就列出改了什么、结果会怎么变。什么时候采用，由你决定。</td>
  </tr>
</table>

<b>3. 拼图、检查、导出。</b>把几张图拼成期刊宽度的组合图。窗口里的预览和导出的 PNG、SVG、PDF 画的是同一份作图计划，连刻度都对得上。

[使用指南](docs/GUIDE.zh-CN.md)里有六个例子，表格可以直接复制：两组比较、重复读数、剂量反应、链接工作簿、用新数据重做一张组合图，以及光谱里的峰。

## 三个小实验，拿我试试

<p align="center">
  <img src="docs/readme/fix-a-typo.zh.webp" alt="录屏：指向一个特别高的点，它的单元格 74 被标出；改成 7.4 后图立即重画，p 从 0.2588 变为小于 0.0001" width="900">
</p>

<b>1. 找出打错的数。</b>有一个点远远高出其他点。指一下它，我就标出它的单元格：74，其实该是 7.4。改过来，p 就当着你的面从 0.2588 降到 0.0001 以下。

<details>
<summary>复制这张表试一试</summary>

在开始页面粘贴，然后选择 **Welch t 检验**。

```text
对照	处理
5.1	6.8
4.8	7.1
5.4	6.5
5.0	74
4.6	6.9
5.3	7.6
4.9	6.6
5.2	7.2
```

</details>

<table>
  <tr>
    <td width="50%"><img src="docs/readme/hidden-shape.zh.webp" alt="录屏：111 个点的一团散点，选择 XY 图后变成一只烧瓶的轮廓"></td>
    <td width="50%"><img src="docs/readme/find-peaks.zh.webp" alt="录屏：一条有五个峰的曲线，其中两对互相重叠；选择寻峰后，每个峰都被拟合、上色，并列出中心、宽度和面积"></td>
  </tr>
  <tr>
    <td><b>2. 先看图，再做检验。</b>111 行数据，相关系数只有 0.0001。什么都没有？画成 XY 图看看。</td>
    <td><b>3. 数一数有几个峰。</b>这条曲线的峰做在 2.1、3、4.7、5.5 和 7.4 分钟。点一下，我告诉你我找到的位置。</td>
  </tr>
</table>

<details>
<summary>复制这 111 行</summary>

在开始页面粘贴，点表格上方的那一行，选择 **XY 表**，再点图表类型里的 **XY 图**。想看相关系数，选择 **Pearson 相关**。

```text
X	Y
32	8
61	67
62.6	55.3
34.3	49.9
21.7	28.1
23	8
37.2	92
68	34
70.4	41.7
61	58
81.4	22.7
52	34
75.1	33.6
63.5	90
36	34
39	70
66	92
16	16.5
47	8
44	34
56	34
77	8
61	76
72	34
36.5	90
72	39
61	73
56.4	92
34	92
59.6	92
56	8
37.4	55.3
53.2	92
20.1	25.4
39	61
39	58
32	34
84	16.5
24.9	33.6
29	8
44	8
50	26
38	8
20	8
32.7	47.1
68	8
61	82
40.4	92
46.5	54
40	34
61	70
83	20
41	8
39	85
79.9	25.4
50	92
28	34
26	8
61	79
64.1	52.6
78.3	28.1
54	54
46.8	92
80	8
50	8
23.3	30.9
61	85
61	61
28	39
65.7	49.9
17.5	10.5
62.8	92
50	45
59	8
61	64
56	20
62	8
71	8
74	8
29.6	41.7
53	8
39	76
73.6	36.3
60	34
39	88
48	34
35	8
39	67
65	8
39	82
43.6	92
31.1	44.4
82.5	10.5
76.7	30.9
61	88
62	14.5
85	13
44	20
39	73
39	79
18.6	22.7
38	14.5
68.9	44.4
67.3	47.1
39	64
26.4	36.3
50	66
17	20
64	34
35.9	52.6
15	13
```

</details>

想试寻峰，使用指南里有[一份可以复制的光谱](docs/GUIDE.zh-CN.md#6-光谱里的峰)。

## 我画过的图

下面每一张都是 LabViz 用合成数据真实导出的。

<p align="center">
  <img src="docs/readme/figure-six-panels.png" alt="六面板组合图：三种处理的原始点和显著性括号、带每个数据点的小提琴图、两条标出 EC50 的剂量反应曲线、时间过程、带数据点的分组柱状图、反应计数的堆叠图" width="900">
</p>
<p align="center"><sub>这张图就在开始页面的<b>示例</b>里，打开就能改。</sub></p>

<table>
  <tr>
    <td><img src="docs/readme/chart-fit.png" alt="带线性拟合、方程和 R² 的散点图"></td>
    <td><img src="docs/readme/chart-surface.png" alt="3D 响应曲面"></td>
    <td><img src="docs/readme/chart-heatmap.png" alt="相关性热图"></td>
  </tr>
  <tr>
    <td align="center">拟合方程直接写在图上</td>
    <td align="center">3D 曲面</td>
    <td align="center">相关矩阵</td>
  </tr>
</table>

上面三张小图来自**快速出图**，那是从文件直接到图的简单流程。

## 我能做什么

- **读取**粘贴或键入的表格、CSV、TSV、TXT、XLSX 文件和 Prism `.pzfx` 文件里的数据表；快速出图还能读 JSON。链接的工作簿仍留在 Excel 里。
- **检查**单元格：该填数字却不是数字的，会指出在哪一行哪一列。快速出图还会标出缺失、重复、类型冲突和异常值。每一次排除都记下理由，也都能撤销。
- **作图**：折线、散点、柱状、直方、箱线、热图和 3D 曲面；研究数据还有分组原始点、配对变化、小提琴图、带数据点的柱状图和箱线图、带拟合的 XY 图、带峰拟合的谱图和色谱图、Kaplan-Meier 曲线和计数图。
- **检验**：在网格里粘贴或键入数据，选检验方法，结果就在图旁边。统计按实验单元计算并与 R 核对，图上的显著性括号绑定到保存的结果。[每个数字怎么算](docs/STATISTICS.zh-CN.md)、哪里与 Prism 不同，都写明了。
- **拼组图**：最多六个面板，网格或自由拼版，支持对数坐标、手动范围和刻度、标注；图例、文字、括号和面板边缘可以直接在图上拖动。
- **重做**：把上周的图存成模板，换上这周的数据，并看到哪些 n、估计值和 p 值变了。
- **导出** PNG、SVG、PDF 和 TIFF，文字保持为文字、字体可选，按期刊尺寸预检，并生成 Source Data 工作簿；还能把图和各面板的源数据、参数、修订记录一起冻结，或保存成复现包，别人用 Python 和这份源码就能重新算一遍。

所有处理都在本机完成，不需要账号、数据库服务器或在线服务。

## 安装（Windows）

从 [Releases](https://github.com/DDDYT24/lab-data-visualization-tool/releases) 下载安装程序和 `SHA256SUMS.txt`，先核对哈希：

```powershell
Get-FileHash .\LabViz-2.8.0-Setup.exe -Algorithm SHA256
```

我自带 Python、Node.js、科研依赖和字体，在自己的窗口里运行。从开始菜单打开 **LabViz**。关闭窗口时我会保存检查点，下次打开回到同一个工作区。卸载时默认保留你的资料。

覆盖 V2.7.0 或 V2.5.0 安装时会保留旧版程序和升级前的资料快照，退回步骤见 [V2.8 发布说明](V2.0/RELEASE_NOTES_V2.8.md)。

详见[安装、备份与恢复](V2.0/docs/INSTALL_V2.3.md)。

## 从源码运行

需要 Git、Python 3.12 或 3.13，以及 Node.js 22.22.2 以上（打包使用 24.22.0）。

```powershell
git clone https://github.com/DDDYT24/lab-data-visualization-tool.git
Set-Location -LiteralPath .\lab-data-visualization-tool
git checkout v2.8.0
.\start-labviz.cmd
```

源码模式使用 3001／8001 端口，数据存放在 `V2.0/api/.labviz/v23-development`。

## 我还没做到的

- 代码签名。Windows 会提示风险；请保留安全防护，不要绕过。
- 完整物理断网的工作流，以及用读屏软件把每个界面完整走一遍。
- `picomatch` 有一项公开告警，目前还没有修复版本。它只涉及一个生产依赖里没用到的部分，以及不随安装包发布的开发工具，详见[依赖审查](V2.0/docs/DEPENDENCY_SECURITY_REVIEW.md)。

我导出的图能否投稿，取决于你是否核对过尺寸、字体、统计假设和图注。实验设计是否成立，我不替你下结论。

## 反馈与许可

问题请提到 [Issues](https://github.com/DDDYT24/lab-data-visualization-tool/issues)，附件请使用合成数据并去掉个人信息；安全问题按[安全说明](SECURITY.zh-CN.md)报告。想改代码，请先看[贡献指南](CONTRIBUTING.zh-CN.md)。我的源码采用 MIT 许可，随包的第三方组件保留各自许可，见[第三方声明](THIRD_PARTY_NOTICES.md)。
