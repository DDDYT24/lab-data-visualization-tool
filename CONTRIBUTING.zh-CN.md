# 贡献指南

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

本文面向希望修改 LabViz 源代码、文档或测试的贡献者。普通用户只需要阅读根目录 README
和 `V2.0/docs/` 下的本地部署文档。

项目状态规则：开发待办（`V2.0/TODO.md`）和版本计划（`V2.0/V<版本>_PLAN.md`）由维护者保存在本地，
已列入 `.gitignore`，不进入仓库。版本交付范围记录在 [`VERSION_BASELINE.md`](VERSION_BASELINE.md)。
仓库内的说明文件只描述稳定契约、用户操作或历史证据，不写待办列表。

## 开发环境

- Python 3.12 或 3.13
- Node.js 22.22.2 或更新版本
- 现代浏览器
- Docker 仅在运行 PostgreSQL/MinIO 集成测试时需要

先运行根目录启动脚本，或分别安装 `V2.0/api/requirements-dev.txt` 和
`V2.0/web/package-lock.json` 对应的依赖。

## 提交前验证

前端：

```powershell
Set-Location .\V2.0\web
$env:NEXT_TELEMETRY_DISABLED = "1"
npm ci
npm run verify
npm run test:e2e
```

API：

```powershell
Set-Location .\V2.0\api
python -m pip install -r requirements-dev.lock.txt
ruff check labviz_api tests migrations scripts
ruff format --check labviz_api tests migrations scripts
mypy labviz_api tests migrations scripts
python -m pytest
```

在 Windows 上，源数据恢复测试（`tests/test_v23_phase6_recovery.py`）调用
`V2.0/api/.venv/Scripts/python.exe`，所以依赖要装进这个虚拟环境（`python -m venv .venv` 后用它安装和运行）。

需要 PostgreSQL/MinIO 的测试必须按 `V2.0/api/README.md` 启动测试服务，并在结束后清理
临时卷。不要把 `.labviz/`、`outputs/`、测试结果、真实实验数据或密钥加入提交。

安装包使用 Python 3.13，CI 的 `v2-windows` 任务在 Windows 上用 3.13 运行 API 测试和桌面测试。桌面测试在仓库根目录运行
（需要 Python 3.12 或 3.13）：

```powershell
python -m unittest discover -s desktop/tests -p "test_*.py"
```

依赖审计（CI 的 `frontend` 任务也会运行，需要联网；只放行已审查的问题）：

```powershell
python -m unittest discover -s .github/scripts -p "test_*.py"
python .github/scripts/npm_audit_gate.py
```

## 新增图表类型、汇总方法或拒绝代码

引擎在 `V2.0/api/labviz_api/engine/`：只做计算和登记，不导入路由、存储或绘图代码
（`tests/test_architecture_boundaries.py` 会检查）。

- **研究图表类型**：在 `engine/layers/` 新建一个条目模块，并列入该目录的 `__init__.py`。条目包含名称（中英文）、
  适用的规格字段、计算函数和绘图计划函数。计划只能使用 RenderPlan 已有的标记；新增标记是契约变更，需单独评审。
  其他文件不得写出类型名（`tests/test_capabilities.py` 会检查）。同时补上一致性样本和答案键测试；如需新的规格字段，
  还要改 `ScientificChartSpec` 和图表工作区的控件。
- **汇总方法**：在 `engine/stats/` 新增条目，并列入该目录的 `__init__.py`。
- **改变任何数字的算法**：同时更新 `docs/STATISTICS.md` 和 `docs/STATISTICS.zh-CN.md`，并写明答案键的来源。
- **拒绝代码**：列入 `labviz_api/refusals.py`，需要带入文案的值写进 `PARAMS`；同时在
  `V2.0/web/src/messages/zh.json` 和 `en.json` 的 `refusals` 中各写一条，缺一条测试就会失败。
  单个文件的导入、清洗、拟合和导出用 `ProcessingError(英文说明, 代码, 值=…)`，规则相同；
  一个代码有几种原因时，用 `reason` 选择句子。
- **用到 exp、log、pow 或 SciPy 的数值**：在算出的地方用 `engine/precision.py` 的 `canonical` 取整，
  这样不同处理器得到的哈希才一致。数据本身不取整，对数轴起点和标注位置等绘图位置也不取整。

改完后在 `V2.0/api` 中重新生成契约，再运行上面的验证；加 `--check` 只检查、不写入：

```powershell
python -m scripts.export_capabilities
python -m scripts.export_render_plan_schema
```

## 研究表格（粘贴或输入）

- **默认**：研究工作台“数据”里选“表格”。类型有列表、分组表、XY 表（测量表），以及计数表和生存表；
  测量表的重复列默认是各自独立的实验单位，分析单位默认是独立实验单位。
- **粘贴**：在网格里按 Ctrl+V，从选中的单元格开始写入，网格按需加行加列；
  粘贴在未改动的模板上时整体替换模板（从 A1 开始）。多个单元格的粘贴和“清空表格”之后可以撤销。
- **读表**：预览时网格的单元格交给 API（`POST /api/v1/projects/{id}/research/table`）。它按类型给出规范表头
  （空白或与左侧相同的组名接在左侧那组之后：`WT`、`WT (2)`），并返回读表的准备方案（步骤 `table_to_long`）；
  用户自己加的步骤接在后面；表格没有配对键和时间列，表格模式不提供配对。单元格里的换行变成空格。
- **保存**：表格作为 `pasted-table.tsv` 走原有的预览和应用，批次标签写进每个观测；应用后和文件一样冻结在
  数据集版本里，重新打开时 `GET .../research/table` 把表格还给网格。撤销、重做和放弃草稿时网格跟着回到
  对应版本的表格。排除记录只在单元格和表格类型都没变时保留，否则预览时移除并提示。
- **计数表和生存表**：同样走预览和应用，存成研究版本。`POST .../research/table` 返回的 `source` 里，
  准备方案只有一个 `chart_table` 步骤，记下表格类型、表头和重复列设置；单元格按位置列
  （`column_1`、`column_2`…）存进数据集。这类版本不生成测量观测，`chart_table` 不能和其他准备步骤、
  排除或配对同用。重开时 `GET .../research/table` 用方案里的表头和数据集里的单元格还原网格。
  有未保存的改动时，放弃草稿先确认。
- **失败**：表头读不了时，网格保留内容并显示原因；单元格不是数字时，拒绝信息给出行和列，
  行号与网格左侧的行号一致（表头是第 1 行）。
- **验证**：在 `V2.0/api` 运行 `python -m pytest tests/test_research_tables.py`；在 `V2.0/web` 运行
  `npx vitest run src/features/workspace/research-workspace.test.tsx table-charts`。实时 e2e 是
  `e2e/live-research-tables.spec.ts` 和 `e2e/live-research-statistics.spec.ts`（CI 的 `live-charts`）。改了准备方案、研究契约或拒绝代码后，在 `V2.0/api`
  重新生成：

```powershell
python -m scripts.export_preparation_schema
python -m scripts.export_research_schema
python -m scripts.export_capabilities
```

## 桌面候选包验收

先按 `desktop/README.md` 构建并冻结候选包，再从同一检出的根目录运行下面的驱动。`<候选>` 是含
`bundle/` 和 `build/` 的文件夹，必须在该检出的 `outputs/desktop-d06` 下，名字要短。`<标签>` 每次用新
名字，只有 `installer` 沿用已通过的 `session` 的标签。运行驱动的 Python 需要装有 `psutil`；
`V2.0/web` 需要装好依赖和 Playwright 的 Chromium。失败后换一个新标签重跑。
全程不打开原生窗口，也不能代替原生窗口验收。

```powershell
python -B -X utf8 desktop/scripts/release_acceptance.py session --candidate <候选> --label <标签>
# session 通过后写出 <候选>/background-evidence.json，编译安装包时用 --evidence 传入
python -B -X utf8 desktop/scripts/release_acceptance.py installer --candidate <候选> --label <标签>
python -B -X utf8 desktop/scripts/release_acceptance.py large --candidate <候选> --label <另一标签>
python -B -X utf8 desktop/scripts/release_upgrade.py --old-build <旧候选>/build --new-build <候选>/build --old-package <旧包编号> --old-setup-sha <旧安装包 SHA-256> --output <新文件夹>
```

## 代码和文档约定

- 面向用户的文档使用产品名称、功能名称和公开的部署说明。
- 不在公开文档、截图、测试数据或提交消息中写入本地编辑工具、个人路径、内部会话信息、
  访问令牌或未公开的服务地址。
- 文件内容和路径、提交消息、提交作者、分支名、PR 标题和正文中，都不出现代码生成工具或对话助手的名称，
  也不为这类工具添加联合作者署名。受限词表不放进仓库：CI（`.github/workflows/public-text.yml`）
  从仓库 secret `RESTRICTED_TERMS` 读取；本地从 `.git/info/restricted-terms` 读取，每行一个词，
  词表请向仓库所有者索取。运行一次 `pre-commit install` 后，每次提交都会用
  `.github/scripts/check_public_text.py` 检查暂存的改动、提交消息和分支名；命中时只报告位置和词的编号。
- 新增功能必须说明默认行为、数据保存位置、失败处理和验证命令。
- 保持本地部署路径简单；远程数据库、对象存储和多主机方案应明确标记为维护者扩展。
- 保留与真实兼容性问题对应的回归测试，不要通过放宽断言来绕过失败。
