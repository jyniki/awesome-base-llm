# 代码专用模型：最早走向 Agent 的一支

代码专用线先解决补全和填空，再把仓库、单测、真实 GitHub 工单收进训练；2025 年起多数旗舰自己会写代码，专用线还活着的只剩几家。

## 白话类比

先开一家只修发动机的铺子，活很精、客人很准。后来整车厂把修发动机写进出厂检查单。铺子没关门，但客人变成「我只要一台会修车的车」——专用铺只在 IDE 补全、笔记本部署、Apache 小模型这几档还好卖。

## 演进图

```mermaid
timeline
    title 代码专用模型线
    2023 : StarCoder 与 CodeLlama : DeepSeek-Coder 从零训代码
    2024 : Coder-V2 与 Codestral : Qwen2.5-Coder 铺齐尺寸
    2025 : Devstral 打 SWE-bench : Qwen3-Coder 四千八百亿 MoE
    2026 : Coder-Next 小激活续命 : 旗舰把编码收进同一套权重
```

```mermaid
flowchart LR
    A["FIM 补中间"] --> B["仓库级上下文"]
    B --> C["单测当奖励"]
    C --> D["SWE-bench 轨迹"]
    D --> E["两万路并行环境"]
```

## 正文：每一代在解上一代的什么题

### 2023：补全要会填中间，上下文要够一个文件

填充中间（Fill-in-the-Middle，FIM，白话：给你前后文，让模型补中间那截）：补全不是从文件头往后写，光会「续写」不够。

[StarCoder](https://huggingface.co/blog/starcoder) 约 2023-05 放出 15.5B，上下文 8K，在 The Stack 上训约 1T token，再用 35B Python token 微调出 StarCoder；FIM 训练比例官方写 0.5。许可证是 [BigCode OpenRAIL-M v1](https://huggingface.co/bigcode/starcoder)，不是 Apache。

[Code Llama](https://ai.meta.com/blog/code-llama-large-language-model-coding/) 2023-08-24 基于 Llama 2。7B / 13B / 34B 各约 500B 代码相关 token；[70B](https://huggingface.co/meta-llama/CodeLlama-70b-hf) 约 1T，发布时间更晚。训练序列 16K，推理可到 100K。7B / 13B / 70B 带 infilling；34B 官方写不支持 FIM。许可证是 Llama 2 Community License。

[DeepSeek-Coder](https://github.com/deepseek-ai/DeepSeek-Coder) 约 2023-11-02：1.3B 到 33B 从零训约 2T token，官方写 87% 代码、13% 中英自然语言，仓库级语料，窗口 16K，带 fill-in-the-blank。权重要走 DeepSeek License，代码 MIT。

这一代解决 IDE 补全。没解决的是：HumanEval 这种函数级题很快被刷满，真实仓库改不动。

### 2024：仓库级上下文，专用线开始长成产品

[DeepSeek-Coder-V2](https://github.com/deepseek-ai/DeepSeek-Coder-V2) 仓库 2024-06-14。从 DeepSeek-V2 中间检查点再续训约 6T token。规格：Lite 16B / 2.4B，旗舰 236B / 21B，上下文 128K，语言从 86 扩到 338。Base 支持 FIM；Instruct 档不要默认当补全引擎。权重仍是 DeepSeek License。这是这条线最后一次独立发版。

[Codestral](https://mistral.ai/news/codestral/) 2024-05-29：22B，上下文 32K，FIM 可直接用。许可证是 Mistral AI Non-Production License，研究能下，生产自部署另谈。

[Qwen2.5-Coder 全家](https://qwenlm.github.io/blog/qwen2.5-coder-family/) 2024-11-12 补齐 0.5B–32B。32B-Instruct 32.5B 参数，7B / 14B / 32B 上下文 128K；0.5B / 1.5B / 3B 为 32K。技术报告写预训练进到约 5.5T，并加 `<|fim_prefix|>` 与 `<|repo_name|>` 等仓库级特殊符号。0.5B / 1.5B / 7B / 14B / 32B 为 Apache 2.0；**3B 是 Qwen Research 许可**。

FIM 解决「光标在函数中间」。仓库级上下文解决「改一处要看见隔壁文件」。下一步是：生成的补丁能不能过测试。

### 2025：尺子换成 SWE-bench，训练改成 Agent 轨迹

HumanEval 饱和之后，活的竞赛题（LiveCodeBench）和真实 GitHub 工单（SWE-bench Verified）变成默认尺子。再往后是终端任务（Terminal-bench）和更难的 SWE-bench Pro。

[Devstral](https://mistral.ai/news/devstral/) 2025-05-21：24B，Apache 2.0，和 All Hands AI 一起在 OpenHands 上跑工单。官方 SWE-Bench Verified **46.8%**。产品定义改了：不是补全模型，是会在仓库里读文件、改代码、跑测试的 Agent。

[Qwen3-Coder-480B-A35B-Instruct](https://qwenlm.github.io/blog/qwen3-coder/) 2025-07-22。480B 总参、激活 35B，160 专家选 8，原生 256K、YaRN 到 1M。[模型卡](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct) Apache 2.0。预训练官方称 **7.5T token，约 70% 代码**。后训练两步：

1. Code RL：用可执行单测当奖励，扩大「难做、好判」的题。
2. 长程 Agent RL：官方称在阿里云上并行跑 **20,000** 个独立环境，多轮用工具。官方写 SWE-Bench Verified 开源 SOTA、**不用 test-time scaling**。博客正文没有写出阿拉伯数字的百分数，本稿不填第三方转述。

[Devstral 2](https://mistral.ai/news/devstral-2-vibe-cli/) 2025-12-09：123B、256K、Modified MIT，官方 SWE-bench Verified **72.2%**；Devstral Small 2 为 24B、Apache 2.0、**68.0%**。同期带 Mistral Vibe CLI。

### 2025–2026：旗舰把编码焊进同一套权重

专用线的对手不再是另一家 Coder，而是自家旗舰：

- [DeepSeek-V3](./deepseek.md) 之后没有 Coder-V3。编码进 V3 / V3.2 / V4。
- [Kimi K2](https://www.kimi.ai/blog/kimi-k2) 官方：大规模 **agentic data synthesis**（合成智能体数据，白话：用工具轨迹批量造「会干活」的示范），SWE-bench Verified 单次 **65.8%**，多次采样 **71.6%**。K3 再把百万 token 级 Agentic RL 做成基础设施，见 [Kimi](./kimi.md)。
- [GLM-4.5](https://z.ai/blog/glm-4.5) 官方 SWE-bench Verified **64.2%**，Terminal Bench **37.5%**。GLM-5 口号改成 Agentic Engineering，见 [GLM](./glm.md)。

专用线 2026 年还在发的：

- [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next)：基于 Qwen3-Next-80B-A3B，**80B / 3B**，256K。技术报告 arXiv:2603.00729。官方 SWE-Bench Verified：SWE-Agent **70.6%**、MiniSWE-Agent **71.1%**、OpenHands **71.3%**；SWE-Bench Pro **44.3%**。引用里写 Accessed 2026-02-03。许可证以卡面为准，Qwen3 系常见 Apache 2.0。
- Devstral 2 权重仍可下。[Mistral Small 4](./mistral.md) 2026-03-16 把 Devstral 的编码 Agent 收进通用 Small，专用线不再是唯一入口。

结论按 2026-09-16：**还活着的专用线是 Qwen3-Coder 与 Devstral；DeepSeek-Coder 停在 V2。** 新项目若已经在跑 V4 / K3 / GLM-5 / Qwen3.8，不必再为「没有 Coder 后缀」补一套模型。IDE 补全、FIM、笔记本 24B，专用线仍有位置。

## 关键数字表

| 模型 | 总参 / 激活 | 上下文 | 代码 token | FIM | 许可证 | 日期 |
| --- | --- | --- | --- | --- | --- | --- |
| [StarCoder](https://huggingface.co/bigcode/starcoder) | 15.5B / 15.5B | 8K | 约 1T，另 35B Python | 是，FIM-rate 0.5 | BigCode OpenRAIL-M v1 | 约 2023-05 |
| [Code Llama 7/13/34B](https://ai.meta.com/blog/code-llama-large-language-model-coding/) | 稠密 | 训 16K / 推 100K | 约 500B | 7B/13B 是；34B 否 | Llama 2 Community License | 2023-08-24 |
| [Code Llama 70B](https://huggingface.co/meta-llama/CodeLlama-70b-hf) | 70B / 70B | 同上 | 约 1T | 是 | 同上 | 约 2024-01 |
| [DeepSeek-Coder 33B](https://github.com/deepseek-ai/DeepSeek-Coder) | 33B / 33B | 16K | 约 2T，87% 代码 | 是 | DeepSeek License | 约 2023-11-02 |
| [DeepSeek-Coder-V2](https://github.com/deepseek-ai/DeepSeek-Coder-V2) | 236B / 21B | 128K | V2 中间点再加约 6T | Base 是 | DeepSeek License | 2024-06-14 |
| [Codestral 22B](https://mistral.ai/news/codestral/) | 22B / 22B | 32K | 官方写 80+ 语言，总量未写 | 是 | Mistral Non-Production License | 2024-05-29 |
| [Qwen2.5-Coder-32B](https://qwenlm.github.io/blog/qwen2.5-coder-family/) | 32.5B / 32.5B | 128K | 系列进约 5.5T | 是 | Apache 2.0 | 2024-11-12 |
| [Devstral 24B](https://mistral.ai/news/devstral/) | 24B / 24B | 以卡为准 | 未单独公布 | **未核实** | Apache 2.0 | 2025-05-21 |
| [Qwen3-Coder-480B-A35B](https://qwenlm.github.io/blog/qwen3-coder/) | 480B / 35B | 256K 原生 / YaRN 1M | 7.5T，约 70% 代码 | Instruct 档 **未核实** | Apache 2.0 | 2025-07-22 |
| [Devstral 2](https://mistral.ai/news/devstral-2-vibe-cli/) | 123B 稠密 | 256K | 未单独公布 | **未核实** | Modified MIT | 2025-12-09 |
| [Devstral Small 2](https://mistral.ai/news/devstral-2-vibe-cli/) | 24B / 24B | 256K | 未单独公布 | **未核实** | Apache 2.0 | 2025-12-09 |
| [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next) | 80B / 3B | 256K | 报告写可执行任务合成，总量 **未核实** | **未核实** | 卡面常见 Apache 2.0 | 约 2026-02-03 |

Qwen2.5-Coder-3B 不是 Apache，不要和 32B 写成一家许可。

## 官方自报评测

只填厂商自己的博客 / 论文 / 模型卡。第三方榜不进表。

| 模型 | 尺子 | 官方分数 | 来源 |
| --- | --- | --- | --- |
| Code Llama | HumanEval / MBPP | 早期论文最高约 53% / 55%；70B 论文最高约 67% / 65% | [arXiv:2308.12950](https://arxiv.org/abs/2308.12950) |
| Qwen2.5-Coder-32B-Instruct | Aider | 73.7 | [家族博客](https://qwenlm.github.io/blog/qwen2.5-coder-family/) |
| Devstral 24B | SWE-Bench Verified | 46.8% | [Devstral 博客](https://mistral.ai/news/devstral/) |
| Qwen3-Coder-480B-A35B | SWE-Bench Verified | 正文只写开源 SOTA、无 test-time scaling，**百分数未核实** | [Qwen 博客](https://qwenlm.github.io/blog/qwen3-coder/) |
| Devstral 2 / Small 2 | SWE-bench Verified | 72.2% / 68.0% | [Devstral 2 博客](https://mistral.ai/news/devstral-2-vibe-cli/) |
| Kimi K2 Instruct | SWE-bench Verified | 65.8% 单次；71.6% 多次 | [K2 论文](https://arxiv.org/html/2507.20534) |
| GLM-4.5 | SWE-bench Verified / Terminal Bench | 64.2% / 37.5% | [GLM-4.5 博客](https://z.ai/blog/glm-4.5) |
| Qwen3-Coder-Next | SWE-Bench Verified | 70.6 / 71.1 / 71.3，三个 scaffold | [arXiv:2603.00729](https://arxiv.org/html/2603.00729) |
| Qwen3-Coder-Next | SWE-Bench Pro | 44.3% | 同上 |

LiveCodeBench、Terminal-bench 2.x、SWE-bench Pro 在 2025 年后才成为旗舰默认；2023 的 HumanEval 只用来讲「尺子换了」，不要拿它给 2026 年选型。

## 和别人比

- 相对 [DeepSeek](./deepseek.md)：Coder 线停在 V2。新编码看 V4-Flash / V4-Pro，不要等 Coder-V3。
- 相对 [Qwen](./qwen.md)：通用线和 Coder 线并行最久。3.8 是文本旗舰；仓库 Agent 仍可单独看 Qwen3-Coder / Coder-Next。
- 相对 [Mistral](./mistral.md)：Codestral 许可劝退生产；Devstral 才是能进私有化的编码 Agent。Small 4 把编码并进通用档。
- 相对 K2 / GLM-5：这两家几乎没发「Coder」后缀，直接用旗舰打 SWE-bench。专用线不是唯一能改仓库的模型。
- 相对闭源 Claude：开源专用线 2025 年中才摸到 SWE-bench 第一梯队；分数随 scaffold 和步数变，合同里不要只写一个百分数。

## 工程上怎么用

1. IDE 补全、FIM：Qwen2.5-Coder 7B–32B 或 DeepSeek-Coder-V2-Base。不要用 Instruct 聊天模板去做中间填空。
2. 仓库级 Agent、要 Apache：Devstral Small 2 或 Qwen3-Coder-Next 80B-A3B。480B-A35B 按激活 35B 备集群。
3. 已经在跑 DeepSeek-V4 / K3 / GLM-5 的，编码任务先复用旗舰，再决定要不要再部署一条 Coder。
4. SWE-bench 分数绑定 scaffold。换 OpenHands / SWE-Agent / Claude Code，名次会动。对账时锁工具和步数上限。
5. Codestral、Llama Community、DeepSeek License、Modified MIT 四套合同不要写成「都开源」。法务按行审。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 填充中间 | Fill-in-the-Middle, FIM | 给前后文，补中间，给光标用 |
| 仓库级 | repo-level | 一次看多个文件，不只看当前缓冲区 |
| 可验证奖励 | execution / unit-test reward | 测试过了给糖，不过就零分 |
| 智能体强化学习 | Agent RL | 多轮读文件、改代码、看报错再改 |
| 测试时扩展 | test-time scaling | 同一题采样很多次再挑最好的 |
| SWE-bench Verified | SWE-bench Verified | 人工筛过的真实 GitHub 工单 |
| SWE-bench Pro | SWE-bench Pro | 更长、更难的仓库级工单 |
| Terminal-bench | Terminal-bench | 在终端里把任务做完 |

## 来源

- [StarCoder 博客](https://huggingface.co/blog/starcoder)
- [StarCoder 论文 arXiv:2305.06161](https://arxiv.org/abs/2305.06161)
- [Code Llama 博客](https://ai.meta.com/blog/code-llama-large-language-model-coding/)
- [Code Llama 论文 arXiv:2308.12950](https://arxiv.org/abs/2308.12950)
- [DeepSeek-Coder GitHub](https://github.com/deepseek-ai/DeepSeek-Coder)
- [DeepSeek-Coder-V2 GitHub](https://github.com/deepseek-ai/DeepSeek-Coder-V2)
- [Codestral](https://mistral.ai/news/codestral/)
- [Qwen2.5-Coder 家族博客](https://qwenlm.github.io/blog/qwen2.5-coder-family/)
- [Qwen2.5-Coder 技术报告](https://arxiv.org/abs/2409.12186)
- [Devstral](https://mistral.ai/news/devstral/)
- [Qwen3-Coder 博客](https://qwenlm.github.io/blog/qwen3-coder/)
- [Qwen3-Coder-480B-A35B 模型卡](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct)
- [Devstral 2](https://mistral.ai/news/devstral-2-vibe-cli/)
- [Kimi K2 论文](https://arxiv.org/html/2507.20534)
- [GLM-4.5 博客](https://z.ai/blog/glm-4.5)
- [Qwen3-Coder-Next 模型卡](https://huggingface.co/Qwen/Qwen3-Coder-Next)
- [Qwen3-Coder-Next 技术报告](https://arxiv.org/html/2603.00729)
