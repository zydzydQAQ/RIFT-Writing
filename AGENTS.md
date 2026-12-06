# 系统顶会论文写作、排版、图表与数据完整性规范（`AGENTS.md`）

> **文档语言与适用范围说明**：本规范文档采用**中文撰写**（关键技术术语、命令与黑名单保留英文），所规范的论文正文、图表文字、表格内容、公式与参考文献均采用**英文撰写**。**Part 1--4** 为可跨系统方向顶会（OSDI / SOSP / NSDI / EuroSys / ASPLOS / USENIX ATC / SC 等）直接复用的**通用系统论文写作总纲**；末尾**附录**为当前项目（**RiftServe / OSDI '27**）的具体配置与专属口径。对 `.tex` 正文、SSOT 指标与绘图脚本、表格、公式及 `ref.bib` 的每一次修改，均须无例外遵循本规范。

---

## Part 1：会议模板、篇幅规划与 SSOT 数据完整性规范（通用）

### 1.1 目标会议 CFP 与模板零篡改

- **以官方 CFP 与官方模板为唯一准绳**：动笔前核对目标会议当年（若尚未发布则参照最近一届）官方 Call for Papers (CFP) 与官方 `.sty`/`.cls` 模板，严格锁定纸张尺寸、页边距、版心宽度、正文字体、行距、正文页数上限及 BibTeX 样式。
- **严禁篡改版式参数**：
  - 禁止覆盖页边距与版心尺寸（`\geometry`、`\textwidth`、`\textheight`、`\topmargin`）；
  - 禁止调整行距（`\baselinestretch`、`\linespread`）、正文字体族（`\familydefault`、`\rmdefault` 或外挂 `helvet` 等替换宏包）以及浮动体默认间距（`\textfloatsep`、`\dbltextfloatsep`、`\abovecaptionskip`、`\belowcaptionskip`）；
  - 严禁在正文、标题、图表或表格中使用任何负 `\vspace`（含 `\vspace*{-...}`）压行挤版。
- **零告警编译门禁**：最终编译输出与日志必须严格满足：
  - `0` 个 `\todo{}` 及正文残留 `TODO`；
  - `0` 个 `Overfull \hbox` 与 `Overfull \vbox`；
  - `0` 个 `Underfull \hbox/\vbox (badness 10000)`；
  - `0` 个未定义交叉引用/文献引用（undefined reference/citation）及 `0` 个 `hyperref` / `BibTeX` 警告。

### 1.2 双盲匿名与 AI 辅助披露

- **全链路双盲匿名**：正文、图表标注、代码片段、表格及编译产出的 PDF 元数据（`Author` / `Title` / `Subject` / `Keywords`）须做到零泄露——禁止出现任何作者姓名、所属机构、基金编号、本机绝对路径（如 `/root/`、`/data/`）、代码托管 URL（如 `github.com`、`gitlab.com`）或内部 git commit hash。
- **可开关的 AI 辅助披露机制**：通过布尔宏（如 `\newif\ifshowaidisclosure`）在实现章节末尾提供可开关的 AI 编码/写作助手披露段落，依据目标会议当年政策决定默认开启或关闭；当开启时，披露段落必须计入正文总页数上限，并明确界定 AI 辅助范围与作者对设计、实验及结论的独立审核责任。

### 1.3 通用章节篇幅占比参考

以下按**正文总页数（不含参考文献与附录）的百分比**给出系统顶会论文的通用篇幅预算（不写死具体页数，按不同会议的 10 / 12 / 14 页上限等比折算）：

| 章节模块 | 推荐正文占比 | 叙事与视觉锚点定位 |
| --- | :---: | --- |
| **Title + Abstract** | **~4%** | 单段紧凑摘要：问题痛点 $\to$ 核心机制 $\to$ 实机关键定量收益（与投稿系统摘要 100% 同步） |
| **Introduction** | **~10%**（与摘要合计 **~14%**） | Page 1 右上角核心视觉钩子（如前沿实测图）+ 机理动机浓缩 + 约 3 条研究创新点 |
| **Background + Motivation** | **~18%** | 领域背景与术语锚定 + 非正交物理/机制耦合实测剖析 + 凝练的 Insight 结论框 |
| **Design + Implementation** | **~26%** | 系统架构总览 + 形式化模型/关键算法/符号表 + 工程实现要点与 AI 披露（若开启） |
| **Evaluation** | **~32%** | 实机主实验 + 大规模扫描/扩展性 + 消融与动态工况 + 控制面/微基准开销（图文互补） |
| **Discussion + Related Work + Conclusion** | **~10%** | 诚实披露负结果（Negative Findings）与适用边界 + 主题式相关工作对比 + 精炼收束 |
| **正文总计（不含参考文献）** | **100%（严格 $\le$ 会议上限）** | 正文结束后通过 `\clearpage` 独立起页排版 References |

### 1.4 数据完整性与克制数字密度规范

1. **数据可追溯核对与直白文本表达**：正文直接书写精确、平实、可读的关键数字（不再强制通过 LaTeX 宏文件注入），但每一个正文与表格数字必须可追溯至只读原始实验产物、`origin_data/` CSV 或本地校验参考表（如 `dist/metrics_reference.txt`），严禁凭感觉估算或杜撰。
2. **克制数字密度（图看细节，文讲因果与锚点）**：正文切忌堆砌密集的括号数据串或复述图表已展示的逐模型/逐曲线细分，全篇各章正文数字密度原则上控制在 **~10--12 个数字/百词**；正文仅保留端到端主结果、核心机理锚点与诚实边界量级，把篇幅留给直白的因果解释与物理洞见（Why it happens / Takeaway）。
3. **异常与不可行哨兵显式守卫**：对 `NaN`、`inf` 及不可行哨兵值（如 `-1.0`）必须执行显式合法性过滤（`np.isfinite(x) & (x > 0)`，禁止仅用 `x <= 0` 或静默丢弃），严禁隐式吞掉失败数据制造幸存者偏差，必须显式分类并汇报成功、失败与不可行工况。
4. **干扰与污染口径显式隔离**：干净实测数据与受并发干扰或特定配置额外开销影响的数据必须物理隔离建档、严禁混算，并在正文中透明披露排除规则及额外开销来源。
5. **来源可追溯与防冒充**：脚本须自动核验原始数据、profile 参数与验证产物的时间及版本同步性；严禁将仿真预览或占位数据冒充实机硬件实测结果（过渡期如存在预览数据须在图内与图注显式标注，终稿发布前必须清零）。

### 1.5 清晰目录分层与 Overleaf 纯净打包规范（通用）

- **职责分离的清晰四目录分层**：论文仓库顶层仅保留 **4 个受追踪目录**（`body/`、`figure/`、`origin_data/`、`scripts/`）与 **1 个统一本地输出目录**（`.gitignore` 忽略的 `dist/`），彻底不建多余的 `generated/` 与顶层 `qa_pages/`，杜绝源码、图表、脚本与临时产物混放：
  - **论文 LaTeX 源码层（`body/`）**：根目录仅保留主入口（如 `main.tex`）、官方会议样式（`.sty`/`.cls`）、参考文献库（`ref.bib`）及构建/规范文档；分章 `.tex` 集中于 `body/`；
  - **纯净图表目录层（`figure/`）**：仅存放按章节组织的 `.pdf` 成图及同目录同名并排的 `.opju`/`.vsdx` 原图，**严禁**混入绘图脚本、字体文件、数据导出目录、过期遗留目录或空子目录；
  - **独立 Origin 数据交接层（`origin_data/`）**：供 Windows Origin 建模使用的结构化 `.csv` 数据表、`MANIFEST.md` 与 `checksums.json` 置于顶层独立目录 `origin_data/`，与 `figure/` 物理分离；
  - **脚本与字体隔离层（`scripts/`）**：所有 SSOT 数据处理、示意图生成、自动化 Linter 与打包脚本收归 `scripts/`，绘图所需字体统一隔离于 `scripts/fonts/`；
  - **统一本地临时产物目录（`dist/`）**：将全部本地生成但无需纳入版本控制的临时产物（Overleaf 纯净交付包 `dist/*_overleaf.zip`、Visual QA 逐页渲染图 `dist/qa_pages/`、本地数字校验参考表 `dist/metrics_reference.txt`）统一收归唯一的 `.gitignore` 目录 `dist/`。
- **Overleaf 纯净源码打包与洁净室验证（`make overleaf`）**：
  - 提供自动化 `make overleaf` 目标，仅打包编译绝对必需的纯净源码（主 `.tex`、官方样式、参考文献库 `ref.bib`、全部被 `\input` 的 `.tex` 以及正文实际引用的图形 `.pdf`），**严格排除** `.bbl`/`.aux`/`.log` 与本地输出 `.pdf`、脚本、字体、`.opju`/`.vsdx` 原图、`origin_data/`、过程文档、`dist/` 本地产物及 `.git`；
  - **全量双盲匿名扫描**：打包前对每一份待打包文件（含 `.tex` 注释与图形 PDF 元数据）执行强制匿名扫描，硬拦截任何本机路径（如 `/root/`、`/data/`、`/home/`）、作者/机构信息或内部 git commit hash；
  - **洁净室（Clean-Room）隔离编译门禁**：脚本自动将生成的 `.zip` 解压至全新隔离临时目录并完整执行 `pdflatex -> bibtex -> pdflatex -> pdflatex`，确认零错误独立编译通过后方可宣告源码包就绪。

---

## Part 2：图表、字体统一与表格规范（通用）

### 2.1 源文件工具分工、可编辑性红线与矢量 PDF 导出

- **工具分工与一图一源码并排留档**：
  - 所有**数据图（Data Plots）**必须以 **Origin（`.opju`，Unicode 格式）**为可编辑原图，由 Origin 导出矢量 `.pdf`；
  - 所有**流程图、架构图与原理示意图（Flowcharts / Schematics）**必须以 **Microsoft Visio（`.vsdx`）**为可编辑原图，由 Visio 导出矢量 `.pdf`；
  - 严格执行**一图一源码、同目录同名并排存放**（如 `figX.opju` + `figX.pdf`，`figY.vsdx` + `figY.pdf`），随论文仓库一同纳入 Git 版本管理。
- **“可编辑”硬定义（零作弊红线）**：
  - **Origin（`.opju`）**：所有作图数值必须完整保存在 Origin Workbook 工作表中并与 Graph 图层动态数据绑定（支持直接改数、配色与坐标轴重绘）；**严禁**将 Matplotlib / Excel 等导出的 PNG/PDF/SVG/EMF 作为静态图片粘贴进 Origin 后再重新导出。
  - **Visio（`.vsdx`）**：所有框体、节点、箭头、连接线与文字必须采用 Visio 原生形状（Shapes）、连接符（Connectors）与可编辑文本框；**严禁**将外部截图、SVG 或 PDF 整张贴图、光栅化，或打散转曲为不可编辑轮廓路径。
- **PDF 导出、矢量零位图、1:1 栏宽与双盲元数据清零**：
  - **规范导出路径**：Origin 必须经 `File -> Export Graphs (Advanced) -> PDF` 导出（矢量模式 + 嵌入字体 + `Tight` 紧裁白边）；Visio 必须经 `File -> Export / Save As PDF` 导出（页面先执行 `Fit to Drawing` 去白边，严禁勾选“位图化不可嵌入字体”或使用虚拟打印机光栅化）。
  - **纯矢量与零位图底线**：导出 PDF 必须保持纯矢量、全嵌 TrueType 字体（`0` 个 Type-3 字体），默认 **`0` 张光栅位图**（仅显式白名单内的真实硬件照片或特殊热图允许位图，且有效分辨率须 $\ge 300\text{ DPI}$）。
  - **1:1 物理栏宽**：绘图画布宽度严格 1:1 对齐目标会议模板的单栏宽度（`\columnwidth`）或通栏宽度（`\textwidth`），LaTeX 导入时仅绑定 `width=\columnwidth` 或 `width=\textwidth`，**严禁使用 `height=...` 强制拉伸变形**；Linter 对单/双栏 PDF 物理页宽执行合理容差校验。
  - **双盲元数据清零**：导出前及提交前必须清空 `.opju`、`.vsdx` 与导出 `.pdf` 中的 Windows `Author` / 用户名 / 公司 / 本机路径元数据（由 Linter 硬拦截非空 `Author`）。
- **跨平台双阶段工作流（Linux SSOT + Windows Origin/Visio）**：
  - **迭代草稿期**：允许 Linux 端 SSOT 脚本生成草稿预览 PDF，并同步在独立顶层目录 `origin_data/`（与纯净的 `figure/` 目录物理分离）中为每张数据图导出结构化 UTF-8 `.csv` 数据表、内容哈希清单（`checksums.json`）与绘图规格卡（`MANIFEST.md`）。
  - **终稿锁定与防覆盖**：在 Windows Origin / Visio 完成可编辑原图并导出 `.pdf` 放回同目录后，**脚本检测到同名 `.opju`/`.vsdx` 即自动锁定该图跳过覆盖**（仅显式 `--force-draft` 可覆盖草稿）；后续实验数据变更时通过 CSV 内容 SHA256 追踪漂移并提示重新从 Origin 导出（文件系统 `mtime` 仅作提醒，防止 `git clone` 误报）。
  - **双档门禁**：日常 `make check` 对已锁定图执行硬校验、对尚未迁移的草稿图打印汇总清单；投稿终稿前必须执行 `make check-final`（`--strict-figures`），缺任一 `.opju`/`.vsdx` 或 PDF 仍非真实 Origin / Visio 导出即硬拦截失败。

### 2.2 CFP 优先的字体与字号统一规则（最高优先级）

- **CFP 优先原则**：在动笔排版、配置 Origin / Visio 绘图模板与编写草稿脚本前，必须先查阅目标会议当年（或往年）官方 Call for Papers (CFP) 对正文及图内字体、字号的明确规定；若官方 CFP 存在具体要求，严格按 CFP 统一全文与所有图形的字体及字号体系。
- **无特殊指定时的默认图内规范**：推荐采用无衬线体 **Arial**，Origin / Visio 导出全嵌 TrueType 字体，草稿脚本同步强制开启 `pdf.fonttype = 42`（及 `ps.fonttype = 42`）以 **Type-42 TrueType** 嵌入字体，彻底杜绝 Type-3 位图字体拒稿风险；图内字号统一控制在 **`6.0--8.5 pt`**（确保缩印清晰易读，且严格小于 `10 pt` 正文字号，避免喧宾夺主）。

### 2.3 标题位置与五要素卫生

- **标题位置铁律**：图注 `\caption{...}` 以及 `(a)`/`(b)`/`(c)` 子图注必须**严格置底**（位于图形下方）；表注 `\caption{...}` 必须**严格置顶**（位于表格上方）。
- **数据图五要素完备**：每一张数据图必须同时齐备以下五要素：
  1. 底部主图注及清晰的子图注；
  2. 无遮挡的图例（legend），不压盖任何柱条、曲线或数值标签；
  3. 坐标轴范围完整覆盖全部数据点、误差棒与标注文字（零裁切、零撞线）；
  4. 明确的 X 轴物理量与单位；
  5. 明确的 Y 轴物理量与单位。

### 2.4 色盲与灰度安全

- 全篇跨图必须为每个对比系统或方法固定绑定唯一的 **`color + hatch + marker`** 三元组（折线图同步绑定固定线型 `linestyle`），确保色觉异常读者以及黑白打印件均可零歧义区分所有曲线与柱状系列。

### 2.5 图表互斥、`booktabs` 表格与浮动顺序

- **图表互斥**：凡已在数据图中展示的实验指标，不得在表格中重复罗列；表格仅用于呈现精确参数配置、符号定义、跨硬件微基准开销等更适合查表的数据。
- **`booktabs` 专业制表**：统一采用 `booktabs` 三线表规范（`\toprule`、`\midrule`、`\bottomrule`），**零竖线**，禁止覆写 `\arraystretch`；文本列左对齐，数值列右对齐且同列保持一致小数精度。
- **浮动体位置与编号**：图表浮动体统一优先使用 `[t]`，确保落于其**首次正文引用所在页**或**紧邻下一页顶部**，且图号、表号严格按出现顺序递增。

### 2.6 强制目检门禁（Visual QA）

- 每次新增或修改图表，或进行任何版式/文字大幅改版后，必须将编译生成的 PDF 导出为高分辨率 PNG（如 `pdftoppm -png -r 150` 或更高 DPI），逐图、逐页执行人工/视觉目检，确认**零文字重叠、零坐标轴标签裁切、零图例遮挡数据、零异常留白或错栏**后方可视为通过。

---

## Part 3：顶会英文行文、去 AI 味、硬性结构上限、数学排版与叙事立意（通用）

### 3.1 叙事立意与去工程化原则

- **Motivation 反“工程拼接”**：严禁罗列若干彼此割裂的行业常识或工程痛点清单；必须从实测数据出发，揭示底层物理特性、资源维度或控制回路间的**非正交耦合**、**控制悖论**，或正面打破领域内的隐含共识。
- **术语与分解数据严格自洽（零 Overclaim）**：核心方法命名与主线叙事必须与量化归因分解（ablation / breakdown）正面吻合；严禁用收益占比极低的次要机制命名核心范式，严禁夸大边界外结论。
- **研究创新点与工程实现严格分层**：
  - Introduction 中的 **Contributions** 须收敛为**约 3 条**可跨系统迁移的方法论、机理刻画或控制原理创新；**严禁在 Contributions 中罗列内部类名、脚本模块或工程补丁**；
  - 所有系统适配、线程模型、通信优化与工程细节归入 Implementation 章节；
  - 诚实披露经实证被否决的设计方案（**Negative Findings**）以及硬件、模型与场景适用边界。
- **首页视觉钩子与双目标表达**：若系统在核心多目标权衡（如 SLO Coverage vs. Energy）上显著推进帕累托前沿，应优先在 Page 1 右上角放置实机测量的前沿对比图，并正面阐明系统在稳态、大集群或极端工况下可无损收敛至理论最优特例的性质。

### 3.2 平实因果链文风

- 统一采用 **`failure mechanism -> design mechanism -> quantitative measurement -> honest trade-off`** 的直白系统论文英文，以具体名词和主动动词直述因果链。
- 坚持短句优先、表达平实清晰，**禁止使用计算机体系结构与系统领域之外的生僻词、文学修辞或炫技冷门词**。
- 避免机械堆砌 `First / Second / Third` 模板化段首以及千篇一律的对称三段式排比。

### 3.3 最严去 AI 味与绝对词零容忍黑名单

以下词汇与短语由自动化检查工具（`make check` / `scripts/lint_paper.py`）执行大小写不敏感全词（含常见词形变体）机械硬拦截，**正文与摘要均须严格清零**：

- **AI 模板套话黑名单**：
  `not only ... but also`（含 `not only`）、`delve`（`delves`/`delved`/`delving`）、`crucial`（`crucially`）、`pivotal`、`vital`（`vitally`）、`paramount`、`comprehensive`（`comprehensively`）、`robust`（`robustness`/`robustly`）、`seamless`（`seamlessly`）、`holistic`（`holistically`）、`leverage`（`leverages`/`leveraged`/`leveraging`）、`foster`（`fosters`/`fostered`/`fostering`）、`underscore`（`underscores`/`underscored`/`underscoring`）、`unlocks`（`unlock`/`unlocked`/`unlocking`）、`flagship`、`taken together`、`in summary`、`landscape`、`paradigm shift`、`game-changer`（`game changer`）、`synergy`、`moreover`、`furthermore`、`meanwhile`、`conversely`。
- **主观 / 情绪 / 填充词黑名单**：
  `obviously`、`clearly`、`naturally`、`easily`、`simply`、`hardly`、`evidently`、`undoubtedly`、`proud`（`proudly`）、`happy`、`unfortunately`、`fortunately`、`luckily`、`sadly`、`interestingly`、`surprisingly`、`amazingly`、`shockingly`、`remarkably`、`actually`、`in fact`、`as a matter of fact`、`to be exact`、`notably`、`this means that`、`it is worth noting`、`needless to say`。
- **绝对词零容忍黑名单**：
  `must`、`never`、`always`、`completely`、`totally`、`definitely`、`absolutely`。禁止以绝对化断言替代定量条件与具体机制表述（例如用 `requires`、`enforces`、`remains` 或具体阈值条件替代）。

### 3.4 硬性结构量化上限

为保证双栏排版下的高信息密度与可读性，以下量化上限作为刚性门禁（由 `lint_paper.py` 与排版审查共同把关）：

- **单段行数上限**：每个正文段落严格 **$\le 15$ 编译行**；
- **短句与从句上限**：尽量拆分为短句，**单句严格 $\le 5$ 编译行**，且**单句至多包含 $\le 1$ 个从句**；
- **转折连接词上限**：**单句中转折连接词 $\le 1$ 个**，**单段中转折连接词 $\le 2$ 个**。受控转折词集合包括：`however`、`yet`、`but`、`whereas`、`although`、`though`、`still`、`nevertheless`、`nonetheless`、`in contrast`、`on the other hand`。

### 3.5 数字、单位、算法与公式排版

- **精度与千分位**：同组对比数值保持一致的小数位数；所有 $\ge 4$ 位整数加千分位逗号（如 `1,004`、`2,048`、`31,597`，年份如 `2027` 除外）；在 LaTeX 数学模式内必须写作 `{,}`（如 `$2{,}520$`），防止 TeX 在逗号后插入多余数学间距。
- **单位间距与禁用口语缩写**：数字与单位之间统一使用窄空格 `\,`（如 `48\,\mathrm{GB}`、`2{,}520\,\mathrm{MHz}`、`150\,\mathrm{ms}`、`31.1\,\mathrm{W}`）；**严禁使用 `2G`/`4G`/`8G`/`16G`/`32G`/`64G`/`128G` 等口语化 GPU 数量缩写**，统一写作 `8~GPUs`、`16~GPUs`、`64~GPUs`、`128~GPUs`。
- **算法与公式规范**：每个 `algorithm` 环境必须包含明确的 **Input**、**Output** 及连续行号；所有编号公式应保持单行展示（宽度 $\le 0.90\columnwidth$）；全文数学符号保持**全局唯一语义、先定义后使用**。

---

## Part 4：参考文献 `ref.bib` 规范（通用）

1. **五要素完备**：每条已正式发表的文献条目必须齐备五要素——完整作者列表、完整论文标题、完整会议或期刊名称、发表年份、起止页码或文章号（article number）。
2. **会议格式与样式统一**：所有 `@inproceedings` 的 `booktitle` 统一采用 `"Proceedings of the <Full Venue Name> (<ACRONYM>)"` 格式；BibTeX 样式严格遵从目标会议 CFP，编译必须保持 `0` 条 BibTeX 警告。
3. **大小写与大括号保护**：标题中所有专有名词、系统名与缩略词均须用 `{...}` 保护以防 BibTeX 降为小写（如 `{LLM}`、`{GPU}`、`{DVFS}`、`{KV}`、`{NVLink}`），并保持统一的 Title Case。
4. **完整作者与行内引用规范**：`author` 字段必须列出完整作者名单，**严禁使用 `and others`**；正文行内引用严格区分单作者（`Smith~\cite{...}`）、双作者（`Smith and Doe~\cite{...}`）与三作者及以上（`Smith et al.~\cite{...}`）。
5. **禁止 `arXiv` 预印本**：所有系统与学术工作仅引用正式同行评审会议或期刊版本，**严禁引用 `arXiv` 预印本**；无正式会议版本的开源模型以官方 `@misc` Technical Report 规范标注。

---

## 附录：当前项目配置（RiftServe / OSDI '27）

本附录记录当前仓库（`/root/RIFT-Writing`）面向 **OSDI '27** 投稿的具体模板参数、论文结构映射、专属 SSOT 数据守卫与跨图视觉配置。

### A.1 目标会议、官方模板、Origin/Visio 图表与自动化门禁

- **目标会议**：21st USENIX Symposium on Operating Systems Design and Implementation (**OSDI '27**, Double-Blind Research Track)。
- **LaTeX 模板配置**：官方 `usenix-2020-09.sty` 配合 `\documentclass[letterpaper,twocolumn,10pt]{article}`，零篡改采用默认版式（`10pt` body / `12pt` leading Times Roman via `mathptmx` + `pslatex`，US Letter `8.5in x 11.0in`，版心 `7.0in x 9.0in`，左右边距 `0.75in`，上下边距 `1.0in`，栏间距 `0.33in`，单栏 `\columnwidth = 3.335in = 240.12pt`，双栏 `\textwidth = 7.000in = 504.0pt`）。
- **页数上限与参考文献**：正文严格 **$\le 12.00$ 页**；正文末页后经 `\clearpage` 独立起页，采用 `\bibliographystyle{plain}` 与 `\bibliography{ref}` 始于第 13 页（或更早）。
- **匿名与 AI 披露配置**：`\author{Anonymous OSDI '27 Submission}`；`main.tex` 中定义 `\newif\ifshowaidisclosure\showaidisclosuretrue` 并在 `body/05-implementation.tex` 末尾渲染披露段，默认开启且计入 12 页正文页限。
- **仓库四目录纯净分层**：根目录仅保留 `main.tex`、`usenix-2020-09.sty`、`ref.bib`、`Makefile`、`AGENTS.md`、`HOTCRP_ABSTRACT.md` 与 `.gitignore`；顶层仅保留 **4 个受追踪目录**——分章源码置于 `body/`，纯净图表与并排 `.opju`/`.vsdx` 原图置于 `figure/`，Origin 交接数据包独立置于 `origin_data/`，全部脚本与字体隔离于 `scripts/`（字体位于 `scripts/fonts/`）；全部本地临时产物统一收归唯一的 `.gitignore` 目录 `dist/`（含 `dist/riftserve_overleaf.zip`、`dist/qa_pages/`、`dist/metrics_reference.txt`），彻底不建多余的 `generated/` 与顶层 `qa_pages/`。
- **Origin / Visio 源文件与数据交接包**：
  - 全篇 10 组图（11 个矢量 PDF）实行**一图一源码同目录并排存放**：7 张数据图（`Fig. 1(b), 3, 4, 7, 8, 9, 10`）须配备同名 Origin 原图（`.opju`），4 张架构/原理示意图（`Fig. 1(a), 2, 5, 6`）须配备同名 Visio 原图（`.vsdx`）；`figure/` 下仅保留各章节 `.pdf` 及并排 `.opju`/`.vsdx`，零脚本与零过期子目录；
  - `scripts/build_ssot.py` 同步为每张数据图导出结构化 UTF-8 数据表至独立目录 `origin_data/<fig_stem>/*.csv`，并生成绘图规格卡 `origin_data/MANIFEST.md` 与 SHA256 内容哈希清单 `origin_data/checksums.json`，用于 Windows 端 Origin 建模及数据漂移追踪；
  - 绘图字体统一采用 **Arial**（Origin / Visio 导出全嵌 TrueType；Linux 草稿脚本加载 `scripts/fonts/arial.ttf` / `scripts/fonts/arialbd.ttf`，强制 `pdf.fonttype = 42`、`ps.fonttype = 42`），常规字号 `7.0--8.0pt`（紧凑刻度低至 `6.6pt`，均严格 `< 10pt`）。
- **OSDI PDF 物理栏宽容差与光栅白名单**：
  - 单栏图目标宽 **`240.12 pt`**（合法容差 **`210--265 pt`**），双栏通栏图目标宽 **`504.0 pt`**（合法容差 **`460--530 pt`**）；
  - 全部图形默认须满足 **`0` 张光栅位图**、**`0` 个 Type-3 字体**且 PDF `Author` 元数据为空；仅光栅白名单中的 `fig4_crossover_apc.pdf` 允许在热图面板光栅化时包含位图，且有效分辨率须 **$\ge 300\text{ DPI}$**。
- **标准构建与校验流水线（`Makefile`）**：
  - `make ssot`：运行 `scripts/build_ssot.py` 生成本地校验参考表 `dist/metrics_reference.txt`（已纳入 `.gitignore`，供人工核对正文与表格数值，不用于 LaTeX `\input`）、更新 `origin_data/` 数据包及草稿数据图，并运行 `scripts/generate_schematics.py` 生成草稿示意图；**自动锁定保护**：一旦检测到同目录已存在同名 `.opju`/`.vsdx`，脚本自动跳过覆盖该 `.pdf`（仅传入 `--force-draft` 或运行 `make ssot-force-draft` 时才强制覆盖草稿）；
  - `make pdf`：执行 `pdflatex -> bibtex -> pdflatex -> pdflatex` 完整构建 `main.pdf`；
  - `make check`：运行 `scripts/lint_paper.py`（日常草稿兼容档），对全篇图形强制执行 PDF 字体嵌入、矢量/光栅白名单、单/双栏物理页宽容差与双盲元数据校验，对已存在 `.opju`/`.vsdx` 的锁定图执行来源与哈希硬校验，对尚未迁移的草稿图打印汇总清单；同时机械拦截禁用词、绝对词、段落转折数、GPU 缩写、数学模式未护逗号、负 `\vspace`、竖线/行距覆盖、匿名泄露、编译/BibTeX/`hyperref` 警告、12 页上限及 HotCRP 纯文本摘要一致率；
  - `make check-final`：运行 `scripts/lint_paper.py --strict-figures`（**投稿终稿强制门禁**），要求 7 张 `.opju` 与 4 张 `.vsdx` 原图齐备、全部导出 `.pdf` 为真实 Origin / Visio 矢量产物且无数据哈希漂移，否则硬拦截失败；
  - `make overleaf`：运行 `scripts/package_overleaf.py` 生成纯净 Overleaf 源码包 `dist/riftserve_overleaf.zip`（共 **24 个纯净源码文件**：`main.tex`、`usenix-2020-09.sty`、`ref.bib`、10 个 `body/*.tex` 与 11 个引用图 `.pdf`，对应全篇 10 组图），并自动执行全量文件匿名泄露扫描与临时目录洁净室 `pdflatex -> bibtex -> pdflatex -> pdflatex` 编译验证；
  - `make qa`：调用 `pdftoppm -png -r 150 main.pdf dist/qa_pages/page` 导出逐页 PNG 至 `dist/qa_pages/` 执行 Visual QA。

### A.2 论文标题、9 节结构与图表锚点映射

- **论文标题**：*RiftServe: Energy-Efficient LLM Serving on Commodity GPU Clusters with Power-Aware Selective Disaggregation*（`\sysname` 定义为 `RiftServe`）。
- **HotCRP 摘要强同步**：`HOTCRP_ABSTRACT.md` 正文必须与剥离 LaTeX 标记后的纯文本 `body/00-abstract.tex` 保持 **100% 字符一致**（无需宏文件展开，由 `scripts/lint_paper.py` 自动执行 `HOTCRP-PARITY` 校验）。
- **10 组图（11 个 PDF）源文件工具分工总览**：
  - **7 张 Origin 数据图（`.opju`）**：**Fig. 1(b)** (`fig1b_intro_pareto`)、**Fig. 3** (`fig3_clock_coupling_power`)、**Fig. 4** (`fig4_crossover_apc`)、**Fig. 7** (`fig7_eval_live_main`)、**Fig. 8** (`fig8_eval_des_ratesweep`)、**Fig. 9** (`fig9_eval_scaleout`)、**Fig. 10** (`fig10_eval_ablation_diurnal`)；
  - **4 张 Visio 架构/流程图（`.vsdx`）**：**Fig. 1(a)** (`fig1a_paradigms`)、**Fig. 2** (`fig2_llm_dvfs_background`)、**Fig. 5** (`fig5_rift_architecture`)、**Fig. 6** (`fig6_supervisor_shield`)。
- **各节文件、创新点与图表/表格锚点**：

| 章节与源码文件 | Label | 视觉锚点与核心内容 |
| --- | --- | --- |
| **Abstract** (`body/00-abstract.tex`) | — | 与 `HOTCRP_ABSTRACT.md` 100% 纯文本同步 |
| **§1 Introduction** (`body/01-introduction.tex`) | `sec:intro` | Page 1 右上角紧凑单栏 **Fig. 1**（上 **Fig. 1(a)** `fig1a_paradigms.pdf` `[Visio .vsdx]` NoDG/FuDG/SeDG 拓扑 + 下 **Fig. 1(b)** `fig1b_intro_pareto.pdf` `[Origin .opju]` Live $8\times$L20 81-cell Energy--SAR 2D Pareto 前沿与分类文献，`fig:intro_pareto`）；3 条纯研究创新：**C1** Coupling Characterization & Power-Aware SeDG（§3）、**C2** Arrival-Realizable Gating & Unified Planning（§4.2）、**C3** Margin-Separated Multi-Timescale Control（§4.3--§4.4） |
| **§2 Background** (`body/02-background.tex`) | `sec:bg` | **Fig. 2** (`fig2_llm_dvfs_background.pdf` `[Visio .vsdx]`, `fig:bg_workflow`，单栏一体化无子图：左单层放大框精准指向 `Layer 1`，统一 `Self-Attn (GQA/MLA)` + 侧连 `KV R/W` 与 `Dense Full FFN` / `MoE Router (Top-k) -> E1..E4`；右 `Prefill` + 2 步 `Decoding Stage`、逐层 `KV(L)`/`KV(L+1)` 增长及严格对齐工作流的 `TTFT`/`TBT`/`E2E = TTFT + (K-1)·TPOT` 标尺) |
| **§3 Motivation** (`body/03-motivation.tex`) | `sec:mot` | 三联耦合剖析（Power-State Coupling、Topology Coupling、Efficiency--Resilience Timescale Paradox）；3-panel **Fig. 3** (`fig3_clock_coupling_power.pdf` `[Origin .opju]`, `fig:mot_coupling`) + **Fig. 4** (`fig4_crossover_apc.pdf` `[Origin .opju]`, `fig:mot_crossover`) |
| **§4 Design** (`body/04-design.tex`) | `sec:design` | **Fig. 5** (`fig5_rift_architecture.pdf` `[Visio .vsdx]`, `fig:design_arch`)、**Fig. 6** (`fig6_supervisor_shield.pdf` `[Visio .vsdx]`, `fig:design_safety`)、**Table 1** (`tab:design_notations`，全局符号表)、**Algorithm 1** (`alg:plan_sup`，Slow-Loop Planning and 3-Gate Supervision) |
| **§5 Implementation** (`body/05-implementation.tex`) | `sec:impl` | **Table 2** (`tab:eval_profiles`，硬件标定模型 profile 与 9 档时钟 holdout MAPE)；C++17 core + Python runtime + vLLM V1 overlay；Owner-Thread V1 Control / Hardened P2P KV Plane / Mesh Warmup / NVML Coalescing；末尾 `\ifshowaidisclosure` |
| **§6 Evaluation** (`body/06-evaluation.tex`) | `sec:eval` | **Fig. 7** (`fig7_eval_live_main.pdf` `[Origin .opju]`, `fig:eval_live_main`)、**Fig. 8** (`fig8_eval_des_ratesweep.pdf` `[Origin .opju]`, `fig:eval_des_sweep`)、**Fig. 9** (`fig9_eval_scaleout.pdf` `[Origin .opju]`, `fig:eval_scaleout`)、**Fig. 10** (`fig10_eval_ablation_diurnal.pdf` `[Origin .opju]`, `fig:eval_ablation`)；**Table 3** (`tab:eval_workloads`，工作负载与 SLO/SAR 基准) 与 **Table 4** (`tab:eval_microbench`，双硬件 $N{=}1{,}000$ 规划与 Warm-Standby `\texttt{W}` 唤醒开销) |
| **§7 Discussion & Limitations** (`body/07-discussion.tex`) | `sec:disc` | 3 项已退役的实证负结果（Mixed-Pool Temporal Windowing、Tier-2 CuMem TP Scaling `L2`、Dynamic Mixed Chunk Co-Control）、5-knob 参数敏感度、$\pm 20\%$ profile 误差与 $+25\%$ 漂移、可选 shedding (`N2`) 与硬件/模拟边界 |
| **§8 Related Work** (`body/08-relatedwork.tex`) | `sec:related` | 按 LLM 推理服务、PD 分离与 GPU 能效管理主题对比（覆盖 OSDI 文献 `Orca`、`AlpaServe`、`DistServe`、`Sarathi-Serve`、`Llumnix`，以及 `EcoServe (OSDI '26)`、`GreenLLM (DAC '26)`、`VoltanaLLM (ISC '26)`、`TaiChi (SC '26)`、`Libra (NSDI '26)` 等） |
| **§9 Conclusion** (`body/09-conclusion.tex`) | `sec:conc` | 精炼收束核心洞见与端到端实机收益 |

### A.3 本项目专属 SSOT 数据守卫（`C1`--`C4`）

所有实验产物位于只读目录 `/root/RIFT/artifacts`（`l20/`、`a800/`、`motivation/`），`scripts/build_ssot.py` 强制执行四项数据完整性守卫：

- **`C1` 干净 TP=1 RAPL 匹配口径与污染隔离**：排除被并发 64-worker CPU DES 污染的 `gate_live_3pt.csv` 整机 RAPL；`exp2_aligned_rate_scale.csv` 全部 `486/486` 行均具备真实 Intel RAPL（`host_cpu_dram_kj > 0`，`host_w <= 405.0 W`，其中 `399.1--405.0 W` 的 4 行属高 RPS `azure_code` PD 正常主机内存 DMA 功耗），6 套系统强制使用完全匹配的 `81/81` 分母（严禁按系统做非对称 `<= 395 W` 截断）；在正文中单独透明披露 TP=2 Diurnal 下 Ray/NCCL 轮询引入的 `+40--57 W` 额外主机功耗；$8\times$A800 全部 `268/268` 行均采用 100% 实测 Intel RAPL。
- **`C2` 交叉表 `-1.0` / `NaN` 四分划断言**：`exp1_crossover_*` 与 `exp1b_interconnect_*` 中 SLO 不可行单元同时兼容旧版 `-1.0` 哨兵与 IEEE-754 `NaN`，强制以 `np.isfinite(x) & (x > 0)` 判定可行性，并对每个交叉矩阵执行完备四分划守恒断言（`Mixed Wins`、`PD Energy`、`PD M-Infeas.`、`Both Infeas.`）。
- **`C3` 零 `des_preview` 回退**：Stage 1--7 全部实测图表（Figs. 4, 7, 9b, 10a, 10b）均直接绑定定稿双硬件实测产物，彻底移除占位预览回退路径。
- **`C4` Profile 与 Validation 时间戳同步守卫**：对全部 L20 与 A800 硬件 profile 强制校验 `|mtime(profile) - mtime(validation)| <= 3600s`，防止跨版本参数与验证结果失配。

### A.4 8 系统统一配色、纹理与标记映射（`SYS_STYLE`）

跨全篇所有数据图统一锁定以下色盲与灰度安全视觉映射（定义于 `scripts/build_ssot.py`）：

| 内部键 | 图例名称 | Hex 颜色 | 填充纹理 (`hatch`) | 散点标记 (`marker`) | 线型 (`ls`) | 线宽 (`lw`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `rift` | **RiftServe** | `#1B4F72` | `""`（实心） | `o` | `-` | `1.85` |
| `vllm` | **vLLM** | `#5D6D7E` | `..` | `s` | `--` | `1.25` |
| `distserve` | **DistServe** | `#5499C7` | `//` | `^` | `:` | `1.25` |
| `dynamollm` | **DynamoLLM** | `#D68910` | `\\` | `D` | `-.` | `1.25` |
| `ecoserve` | **EcoServe** | `#16A085` | `xx` | `v` | `--` | `1.25` |
| `greenllm` | **GreenLLM** | `#7D9B4E` | `++` | `P` | `-.` | `1.25` |
| `nodg_dvfs` | **NoDG+DVFS** | `#8E44AD` | `--` | `X` | `:` | `1.25` |
| `fudg_dvfs` | **FuDG+DVFS** | `#C0392B` | `oo` | `*` | `--` | `1.25` |
