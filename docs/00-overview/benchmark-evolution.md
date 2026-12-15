# 评测口径的演进：各家自报数字能不能比

**一句话：** 尺子换了几代，同一模型名下的分数，先对齐题目版本、思考预算、pass@1 还是 maj@k、有没有工具，再决定能不能并排。

**白话类比：** 像用不同年份的高考卷比分。卷子从四选一改成十选一，再改成进机房改仓库、开浏览器找冷门事实。有人开草稿本、有人带计算器、有人投 64 票取众数。分写在同一张成绩单上，不等于考的是同一场。

## 演进图

```mermaid
timeline
    title 评测尺子换代
    2020至2023 : MMLU HellaSwag GSM8K
    2024 : MMLU-Pro GPQA MATH-500 HumanEval 饱和
    2025 : AIME LiveCodeBench SWE-Verified IFEval
    2025至2026 : HLE ARC-AGI-2 OSWorld tau-bench Terminal-bench BrowseComp SWE-Pro
    2026 : ARC-AGI-3 GDPval HLE-Rolling Terminal-bench 新版
```

```mermaid
flowchart LR
    A["静态多选题"] --> B["竞赛数学与代码"]
    B --> C["仓库补丁与指令约束"]
    C --> D["环境交互 Agent"]
    D --> E["职业交付物与交互游戏"]
```

静态题便宜、可复现，但会背题、会撞天花板。Agent 环境贵、难复现，但更接近生产失败模式。2026 年工程读数，默认以后者为准，前几代只当历史水位。

## 正文

### 2020–2023：四选一与小学应用题

做了什么：用现成考卷测「会不会续写之后答题」。代表是 [MMLU](https://arxiv.org/abs/2009.03300)（Hendrycks 等，2020/2021，57 科四选一）、[HellaSwag](https://arxiv.org/abs/1905.07830)（Zellers 等，2019，常识续写）、[GSM8K](https://arxiv.org/abs/2110.14168)（Cobbe 等，2021，小学应用题）。

为什么：预训练刚开始像人，需要一张便宜、覆盖面广的卷。四选一和短数字答案能自动批。

带来什么：2023 年底 GPT-4 一类模型把 MMLU 推到高 80%。[MMLU-Pro 论文](https://arxiv.org/html/2406.01574v5) 写：GPT-4 约 86.4% 之后，2024 年中旗舰挤在 86%–87%，人类专家上限约 89.8%。题面大量来自网页，污染把绝对分抬高。2026 年旗舰发布稿几乎不再拿这三张当卖点。

### 2024：换更难的卷，代码卷也顶到头

做了什么：TIGER-Lab 发 [MMLU-Pro](https://arxiv.org/html/2406.01574v5)（约 1.2 万题、最多十选一）。Rein 等发 [GPQA](https://arxiv.org/abs/2311.12022)（2023-11，Google-Proof 研究生科学题；工程常用 Diamond 198 题）。竞赛数学改报 [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)（Hendrycks MATH 的 500 题子集，来自 OpenAI PRM800K 划分）。代码继续用 [HumanEval](https://arxiv.org/abs/2107.03374)（Chen 等 / OpenAI，164 道 Python）。

为什么：四选一随机猜 25%，十选一掉到 10%；GPQA 按设计不该被搜索秒杀。MATH 全集和 GSM8K 已经被刷穿，500 题子集成了发布稿默认格。

带来什么：2024 年还能拉开代际。2026-09 截稿：MMLU-Pro 旗舰挤在约 85%–91%（DeepSeek-V4-Pro Max 官方自报 87.5 EM）。GPQA Diamond 多家官方与第三方过 90%，接近或超过专家校验基线 81.2%。MATH-500 思考模型 pass@1 常报 95%+。HumanEval 顶级过 90%，LiveCodeBench 论文把它和 MBPP 一并标为过拟合对象。这四张 2026 年仍出现在表里，但区分旗舰的能力已经差。

### 2025：竞赛卷、活代码、仓库补丁、可验证指令

做了什么：数学改报 AIME（美国数学邀请赛，每年新卷）。代码改报 [LiveCodeBench](https://livecodebench.github.io/)（LeetCode / AtCoder / Codeforces 按发布时间切片）。仓库改报 [SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/)（Princeton SWE-bench 的 500 题人审子集，2024-08-13 与 OpenAI Preparedness 合作放出）。指令跟随用 [IFEval](https://arxiv.org/abs/2311.07911)（Google，约 541 条可程序检查的约束）。

为什么：静态旧题会被训练进权重。AIME 按年换；LiveCodeBench 按比赛日期切，能抓「训练截止日期之后的题」。SWE-bench 要真改仓库、过隐藏单测。IFEval 不靠 LLM 当裁判。

带来什么：思考模型把 AIME 2024/2025 从「很难」推到接近满分；发布稿开始写 maj@k、64 票共识，和 pass@1 差一截。[OpenAI o1 博文](https://openai.com/index/learning-to-reason-with-llms/) 同一套 AIME 2024：pass@1 74.4%，cons@64 83.3%。SWE-bench Verified 2025 年成为编码 Agent 默认格；2026-02-23 [OpenAI 宣布停报](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)，理由是约 59.4% 任务的测试会拒掉功能正确的补丁，且受测前沿模型都能复述 gold patch。IFEval 2026 年旗舰挤在很窄的带宽，Allen AI 另做 [IFBench](https://arxiv.org/abs/2507.02833) 测训练分布外约束。

### 2025–2026：知识卷换成 HLE，任务换成环境

做了什么：知识侧换成 [Humanity's Last Exam](https://lastexam.ai/)（CAIS + Scale AI，2500 题，2025-01 公开，2025-04-03 定稿，2026-01-28 登 Nature）。抽象推理用 [ARC-AGI-2](https://arcprize.org/)。计算机使用用 [OSWorld](https://arxiv.org/abs/2404.07972)（Xie 等 / XLANG，2024-04-11，369 题真实桌面）。客服工具用 [τ²-bench](https://sierra.ai/blog/benchmarking-agents-in-collaborative-real-world-scenarios)（Sierra，2025-06-10，双控：用户和 Agent 都能改环境）。终端用 [Terminal-Bench](https://www.tbench.ai/)（Laude / Stanford 等，引用常写 2025-04）。浏览用 [BrowseComp](https://openai.com/index/browsecomp)（OpenAI，2025-04-10，1266 题冷门检索）。编码加长地平线用 [SWE-bench Pro](https://scale.com/blog/swe-bench-pro)（Scale AI，公开 731 / 共 1865 题）。

为什么：多选题和短答案不再能挡住思考模型。生产失败发生在 GUI、仓库、浏览器、终端里，不发生在四选一答题卡上。

带来什么：HLE 无工具仍在 30%–50% 量级，带工具跳一截，但远不到 90%。ARC-AGI-2 2026 年仍有独立竞赛轨。OSWorld-Verified 闭源计算机使用线官方自报可到 80% 以上，开源公开数字少，与 [选型指南](selection-guide.md) 一致；[OSWorld 2.0](https://osworld-v2.xlang.ai/) 把长程工作流的二值完成率打回约 20%。SWE-bench Pro 发布时旗舰约 23%；2026 年中官方自报已到 50%–80%，随后 OpenAI 又写约 30% 任务损坏，建议不要把它当成下一张「干净尺子」。

### 2026 新尺子

| 尺子 | 测什么 | 核实 |
| --- | --- | --- |
| [ARC-AGI-3](https://arcprize.org/blog/arc-agi-3-launch) | 无说明书的交互游戏：探索、推断目标、建世界模型 | 存在。ARC Prize 2026 主轨。技术报告写人类 100%，2026-03 前沿低于 1% |
| [HLE-Rolling](https://huggingface.co/datasets/cais/hle-rolling) | 在原 HLE 上替换被反馈打穿的题 | 存在。CAIS 2025-10-08 发布，给原版撞天花板后迁 |
| [GDPval](https://openai.com/index/gdpval/) | 44 个职业、1320 项经济任务；公开 gold 220 题 | 存在。OpenAI 2025-09。一次性交付物，不是多轮改稿 |
| [GDPval-AA v2](https://artificialanalysis.ai/evaluations/gdpval-aa) | 同一数据集的 Agent 实现：给 shell 和浏览，盲测两两打 Elo | 存在。Artificial Analysis 的实现，和 OpenAI 原版不是同一口径 |
| Terminal-Bench 4.0 | 终端 Agent | [tbench.ai 4.0 公告](https://www.tbench.ai/news/terminal-bench-4-0) 与 [Harbor 数据集 `terminal-bench@4.0.0`](https://www.tbench.ai/news/terminal-bench-4-0)：相对 3.0 删 8 题、修 19 题，全任务 8 小时超时。题量 **66**（3.0 的 74 去掉 8），[Snorkel](https://snorkel.ai/leaderboard/terminal-bench-4-0/) 与 [Artificial Analysis](https://artificialanalysis.ai/evaluations/terminalbench-4-0) 一致。官方饱和定义：最新一代各家族全部 5/5 通过才删题。榜面分数是任务通过率；AA 报 pass@1、每题 3 次平均。4.0 与 3.0 / 2.x 不能直接比 |
| OSWorld 2.0 | 中位约 1.6 小时的长程桌面工作流 | 存在。论文 [arXiv:2606.29537](https://arxiv.org/html/2606.29537)。原版 80%+ 不能外推到 2.0 |

## 代表基准表

饱和：按「顶级模型稳定 >90%，或贴近该基准自己公布的人类上限」。未到的写「未饱和」。2026 还在用 = 本仓旗舰 README 或第三方榜是否仍列。

| 基准 | 测什么 | 谁出的 | 何时饱和 | 已知污染 / 口径坑 | 2026 还在用吗 |
| --- | --- | --- | --- | --- | --- |
| MMLU | 57 科四选一 | Hendrycks 等，2020/2021 | 约 2023–2024，GPT-4 高 80% 后旗舰挤在一起 | 网页题、提示敏感 | 小模型对照还用；旗舰发布稿少用 |
| HellaSwag | 常识续写四选一 | Zellers 等，2019 | 2023 前后旗舰高 90% | 互联网来源，污染常见 | 小模型 / 老基线；旗舰不用 |
| GSM8K | 小学应用题 | Cobbe 等 / OpenAI，2021 | 2023–2024 | ITD 等研究称污染可抬十几个点；有 GSM1K 对照 | 小模型还用；旗舰改 AIME |
| MMLU-Pro | 十选一、更偏推理 | TIGER-Lab，2024 | 2026 旗舰约 85%–91%，区分度差 | 比 MMLU 抗提示，仍是多选题上限 | 还在表里，当地板不是天花板 |
| GPQA Diamond | 研究生科学，设计上抗搜索 | Rein 等，2023-11 | 2025–2026，多家 >90%，超专家 81.2% | Epoch AI 2025-05 抽查最难项，估约 8% 题有质量问题 | 还报，当「没过 90% 才是红灯」 |
| MATH-500 | 竞赛数学 500 题 | Hendrycks MATH 2021；OpenAI PRM800K 子集 | 思考模型 2024 末–2025 过 90% | 子集固定，比 MATH 全集更常被针对性刷 | 逐渐让位给 AIME / HMMT |
| HumanEval | 164 道 Python 函数 | Chen 等 / OpenAI，2021 | 2024，顶级 >90% pass@1 | LiveCodeBench 论文点名过拟合 | 小模型还用；旗舰改 LCB / SWE |
| AIME | 每年 30 道奥数填整数 | MAA 出题；AI 评测按年切 | AIME 2025 多家官方或聚合站报到 100%；AIME 2026 仍在用 | pass@1 vs cons@k；是否用代码工具 | 还用，必须写年份 |
| LiveCodeBench | 按日期切片的竞赛代码 | LiveCodeBench 团队，2024 | 未饱和；旗舰 pass@1 可到 90% 级，但版本窗不同 | 必须写 v5/v6 和日期窗 | 还用 |
| SWE-bench Verified | 500 个可解 GitHub issue | Princeton + OpenAI，2024-08 | 未到稳定 90%；OpenAI 写 6 个月从 74.9% 到 80.9% 后停报 | 测试过严 + gold patch 泄漏 | OpenAI 2026-02 停报；DeepSeek-V4 仍报 |
| IFEval | 可程序检查的格式指令 | Google，2023-11 | 2026 旗舰挤在很窄带宽 | 25 类约束可被专项训练 | 当地板；难题改 IFBench |
| HLE | 跨学科专家题，多模态 | CAIS + Scale AI，2025 | 未饱和。无工具约 30%–50%，带工具更高，不到 90% | 必须写是否带工具、judge 是谁、Full 还是文本子集 | 旗舰主尺子之一；另有 Rolling / Verified 分叉 |
| ARC-AGI-2 | 抽象网格推理 | ARC Prize | 未饱和 | 与 ARC-AGI-1 不是同一套题 | 2026 仍设公开竞赛轨 |
| OSWorld | 真实桌面 369 题 | Xie 等 / XLANG，2024-04 | 原版闭源线官方自报 80%+；开源少。2.0 未饱和 | 步数上限、harness、Verified 修补都会改分 | 原版还报；长程看 2.0 |
| τ²-bench | 双控客服 / 电信排障 | Sierra，2025-06-10 | 部分域接近满分的第三方表存在，本仓四家 README 未报，**是否全域饱和未核实** | pass^k；solo vs interactive | 工具 Agent 常用 |
| Terminal-Bench | 容器里的终端任务 | Terminal-Bench 团队 / Harbor，2025 起 | 2.1 旗舰官方自报高 80%；3.0 仍在 20%–35% | 必须写 2.0/2.1/3.0 和 Claude Code / Terminus 等 harness | 还用；官网已出现 4.0 标题 |
| BrowseComp | 冷门多跳网页事实 | OpenAI，2025-04-10 | 未饱和。带浏览的旗舰官方自报可过 80% | 无浏览接近 0；直播网页不可复现 | 还用 |
| SWE-bench Pro | 更长、更多文件的企业级补丁 | Scale AI，2025 | 未饱和。发布时 <25%；2026 官方自报升高，同时出现「约 30% 任务坏了」 | 公开 / held-out / 商业三分割；harness 决定分 | 还用，但不能当干净黄金集 |
| ARC-AGI-3 | 无说明书交互环境 | ARC Prize，2026 | 未饱和。官方称 2026-03 前沿 <1% | 效率分按人类步数封顶 100% | 2026 主竞赛尺子 |
| GDPval / GDPval-AA | 职业交付物 | OpenAI 2025-09；AA 做 Agent 版 | 未饱和 | 原版一次性；AA 版 Elo 与原版赢率不是同一个数 | 还用，本仓 GLM-5.3 / V4 已报 AA 版 |

## 为什么饱和

训练集污染。MMLU、GSM8K、HellaSwag、HumanEval、SWE-bench Verified 都有公开污染证据。污染通常抬绝对分，不一定改排名；但 gold patch 能被复述时，排名也脏。

多选题上限。四选一猜 25%，十选一猜 10%，再强也走不到「开放生成」的失败模式。题干一旦进语料，模型是在认题而不是在推理。

评分方式不一致，同一格可以差出一档模型：

| 旋钮 | 白话 | 典型差法 |
| --- | --- | --- |
| pass@1 vs pass@k | 交一次 vs 交 k 次碰对一次 | 代码卷常见；k=10 能把「偶尔会」写成「会」 |
| majority vote / cons@k | 采样 k 次投票 | o1 的 AIME cons@64 明显高于 pass@1 |
| thinking budget | 思考开关、max / high / 输出 token 上限 | V4-Pro HLE：Non-think 7.7，Max 37.7 |
| 工具 | 代码解释器、检索、浏览器 | HLE、BrowseComp、AIME 有无工具是两场考试 |
| 子集 | Verified / Diamond / Full / 文本-only | SWE Verified ≠ SWE Pro；HLE ≠ HLE-Full ≠ HLE w/ tools |
| 日期版本 | AIME 年份、LCB 窗口、Terminal-Bench 2.0/2.1/3.0 | 不写版本等于没报 |
| 裁判 | 规则批 vs LLM judge | GLM-5.3 写明 HLE 用 GPT-5.6-luna medium 当 judge |

## Agent 时代的尺子

从答题卡到环境。OSWorld 要驱动真 OS；τ-bench / τ²-bench 要改后端状态，τ² 还要指挥用户动手；SWE 系列要出能过单测的补丁；Terminal-Bench 要在容器里把活干完。分数是轨迹的结果，不是一次前向。

评测成本。一条 OSWorld 或 SWE 任务可能跑几十分钟到数小时，还要 Docker / 云沙箱。Terminal-Bench 2.1 本仓官方脚注常见 5–6 小时超时；GLM-5.3 对 3.0 写 10 小时、avg@3。工程上这是「季度对一次」的尺子，不是 CI 每 commit 的尺子。

可复现性。直播网页（BrowseComp）、桌面主题和弹窗（OSWorld）、依赖版本漂移（SWE Docker）、harness（mini-SWE-agent vs Claude Code vs Terminus）都会改分。厂商脚注里「修了坏任务再测」等于换了一张卷。第三方要看轨迹是否公开、是否同一 harness。

人类偏好榜。LMArena / Chatbot Arena 测的是匿名对战投票，不是正确率。公开讨论至少三块：

1. 风格偏置。LMSYS 自己写过：[控制长度和 Markdown 后排名会动](https://www.lmsys.org/blog/2024-08-28-style-control/)，长回复、列表格式更容易赢。
2. 投票操纵。ICML 2025 有两篇：约几百到约 1000 票量级即可在模拟里推动排名（[Min 等](https://proceedings.mlr.press/v267/min25a.html)、[Huang 等](https://proceedings.mlr.press/v267/huang25z.html)）。Arena 侧随后加了 bot 防护、限流、reCAPTCHA、登录。
3. 结构偏置。[The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) 指未披露的私有变体试跑、只公布最好分、闭源采样率更高。论文点名 Llama 4 发布前 Meta 测过大量私有变体。这是公开争议，不是法庭判决。

偏好榜能反映「聊起来舒不舒服」，不能替代可验证任务。Gemma 官方 Arena 名次在谱系里已标未核实独立协议，见 [Gemma](../20-lineages/gemma.md)。

## 怎么读各家自报分数

给工程团队的 6 条检查项。任一没对齐，就不要把两列数字并排写进选型表。

1. **思考预算是否同一档。** 看 `reasoning_effort` / Think Max / 最大输出 token。V4-Pro 的 HLE 从 Non-think 7.7 到 Max 37.7；GLM-5.3 写明复现榜要用默认 max。
2. **pass@1 还是 maj@k / avg@n。** 代码和数学最爱在这里注水。Terminal-Bench 常见 avg@3 或 avg@10。
3. **有没有工具。** HLE、BrowseComp、AIME、GPQA 都可能「带代码解释器 / 带检索」。K3 把 HLE-Full 写成「无工具 / 有工具」一对。
4. **是不是 Verified / Diamond / 公开子集。** SWE-bench ≠ Verified ≠ Pro ≠ Multilingual。HLE ≠ HLE-Full ≠ HLE-Verified。
5. **日期和版本。** AIME 写 2025 还是 2026。LiveCodeBench 写 v6 和窗口。Terminal-Bench 写 2.0、2.1 还是 3.0。
6. **第三方是否同向。** 先对 [Artificial Analysis](https://artificialanalysis.ai/evaluations) 和 [Epoch AI](https://epoch.ai/benchmarks)。方向相反就停，先查 harness，再信厂商表。本仓 GLM-5.3 的 GDPval-AA v2 写明由 Artificial Analysis 测。

对照：[选型指南](selection-guide.md) 写「SWE-bench 高不等于可无人值守」。下面四行官方自报，正好说明「高」本身也不可比。

### 官方自报示例

数字从 `data/raw/<slug>/README.md` 抄，标「官方自报」。空格是 README 没写，不是第三方测过零分。Qwen 开源仓 README 的表头是 **Qwen3.8-Max**，与纯文本开源权重不是同一产品，见 [Qwen](../20-lineages/qwen.md)。

| 模型 | SWE-bench Verified | HLE | AIME | 同表里可对齐的编码 / 数学格 |
| --- | --- | --- | --- | --- |
| DeepSeek-V4-Pro Max | 官方自报 Resolved **80.6** | 官方自报 Pass@1 **37.7**；w/ tools **48.2** | README 未报 | HMMT 2026 Feb Pass@1 **95.2**；SWE Pro **55.4** |
| Qwen3.8-Max（开源仓 README 表） | README 未报 | 官方自报 **43.6**；w/ tools **56.2** | README 未报 | SWE-bench Pro **67.7** |
| Kimi K3 max | README 未报 | 官方自报 HLE-Full **43.5 / 56.0**（无工具 / 有工具） | README 未报 | Terminal-Bench 2.1 **88.3** |
| GLM-5.3 | README 未报 | 官方自报 HLE w/ Tools **62.5** | README 未报 | Terminal-Bench 2.1 **88.2**；3.0 **28.3** |

读这张表时至少再看三处脚注：V4 分 Non-think / High / Max；K3 全表 reasoning max、temperature 1.0；GLM-5.3 的 HLE 用 GPT-5.6-luna medium 当 judge、最大生成 163,840 token。把 80.6、67.7、88.3 写成「编码能力排序」是错的。

## 和别人比

- 知识卷：MMLU → MMLU-Pro → GPQA → HLE。2026 年还在比 MMLU 的，多半是小模型或老基线。
- 数学卷：GSM8K → MATH-500 → AIME → HMMT / 当年新卷。maj@k 必须单独列。
- 代码卷：HumanEval → LiveCodeBench → SWE Verified → SWE Pro / DeepSWE / Terminal-Bench。OpenAI 2026-02 停 Verified，2026 年中又对 Pro 的任务质量提出警告。
- 偏好榜 vs 可验证榜：Arena 测风格和人手感；HLE / SWE / Terminal-Bench 测能不能交卷。选型两套都看，不互相替代。
- 开源 vs 闭源：OSWorld、BrowseComp 的最高分多在闭源计算机使用 / Deep Research 线上。开源公开 OSWorld 数字少，不要用闭源 80% 去推开源桌面 Agent 已能上生产。

## 工程上怎么用

- 内部回归集用自己的题。公开榜只用来判断「有没有到地板」，不到就换模型，到了就看延迟和钱。
- 编码 Agent 验收：同一 harness、同一超时、同一思考档，跑 Verified 已经不够，至少再加一截内部仓库。SWE 高分仍要人审收尾。
- 报表模板强制六列：基准版本、thinking、pass@k、工具、子集、第三方是否同向。缺一列标「不可比」。
- 小模型不要用 MMLU 做主尺子，区分度差。见 [小模型与端侧线](../10-routes/small-edge-models.md)。
- 季度对一次 Agent 榜（Terminal-Bench、HLE w/ tools、内部仓库），周更只跑抽取 / 指令 / 延迟。

## 术语表

| 术语 | 白话 |
| --- | --- |
| 饱和 | 顶尖模型都贴天花板，分差变成噪声 |
| 污染 | 测试题或标准答案进了训练集 |
| pass@k | k 次独立提交里至少对一次 |
| maj@k / cons@k | k 次采样投票 |
| thinking budget | 允许花多少思考 token |
| Verified 子集 | 人审过「题面清楚、测得动、人能解」的那一截 |
| harness | 包在模型外面的 Agent 循环和工具 |
| Elo / Arena | 人对战投票，不是正确率 |

## 来源

- [MMLU](https://arxiv.org/abs/2009.03300)
- [HellaSwag](https://arxiv.org/abs/1905.07830)
- [GSM8K](https://arxiv.org/abs/2110.14168)
- [MMLU-Pro](https://arxiv.org/html/2406.01574v5)
- [GPQA](https://arxiv.org/abs/2311.12022)
- [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
- [HumanEval](https://arxiv.org/abs/2107.03374)
- [LiveCodeBench](https://livecodebench.github.io/)
- [IFEval](https://arxiv.org/abs/2311.07911)
- [SWE-bench Verified 介绍](https://openai.com/index/introducing-swe-bench-verified/)
- [OpenAI：为何停报 SWE-bench Verified（2026-02-23）](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
- [OpenAI：编码评测里的信号与噪声](https://openai.com/index/separating-signal-from-noise-coding-evaluations/)
- [SWE-Bench Pro（Scale AI）](https://scale.com/blog/swe-bench-pro)
- [Humanity's Last Exam](https://lastexam.ai/)
- [HLE-Rolling](https://huggingface.co/datasets/cais/hle-rolling)
- [ARC-AGI-3 发布](https://arcprize.org/blog/arc-agi-3-launch)
- [OSWorld 论文 arXiv:2404.07972](https://arxiv.org/abs/2404.07972)
- [OSWorld 2.0](https://osworld-v2.xlang.ai/)
- [τ²-bench（Sierra，2025-06-10）](https://sierra.ai/blog/benchmarking-agents-in-collaborative-real-world-scenarios)
- [BrowseComp（OpenAI，2025-04-10）](https://openai.com/index/browsecomp)
- [Terminal-Bench](https://www.tbench.ai/)
- [Terminal-Bench 4.0 公告](https://www.tbench.ai/news/terminal-bench-4-0)
- [Terminal-Bench 4.0（Snorkel）](https://snorkel.ai/leaderboard/terminal-bench-4-0/)
- [Terminal-Bench 4.0（Artificial Analysis）](https://artificialanalysis.ai/evaluations/terminalbench-4-0)
- [GDPval（OpenAI）](https://openai.com/index/gdpval/)
- [GDPval-AA v2（Artificial Analysis）](https://artificialanalysis.ai/evaluations/gdpval-aa)
- [Epoch AI Benchmarking Hub](https://epoch.ai/benchmarks)
- [LMSYS 风格控制](https://www.lmsys.org/blog/2024-08-28-style-control/)
- [Chatbot Arena 投票操纵（Min 等，ICML 2025）](https://proceedings.mlr.press/v267/min25a.html)
- [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879)
- [DeepSeek-V4-Pro README](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
- [Qwen3.8-2.4T-A95B README](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)
- [Kimi K3 README](https://huggingface.co/moonshotai/Kimi-K3)
- [GLM-5.3 README](https://huggingface.co/zai-org/GLM-5.3)
- [选型指南](selection-guide.md)
- [训练范式](../10-routes/training-paradigm.md)
