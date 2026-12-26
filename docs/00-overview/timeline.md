# 开源模型时间线：从可下载权重到 2T 级 MoE

时间线按公开权重与技术资料整理。线上产品的首发时间可能早于相应权重的公开时间。2026 年第四季度的变化集中在跨层状态共享、稀疏检索和循环计算，见[六款模型的部署差异](trends.md)。

## 演进图

```mermaid
timeline
    title 开源模型发布总图
    2023 : LLaMA 1 研究基座 : Llama 2 可商用 : StarCoder 代码基座 : Qwen-7B 开源 : Mixtral 稀疏 MoE 可上线 : Mistral 7B Apache
    2024 : Llama 3.1 开出 405B : InternLM2 改 Apache : DeepSeek-V2 引入 MLA : DeepSeek-V3 放大到 671B : Qwen2 多数改 Apache : Gemma 2 蒸馏小模型 : Hunyuan-Large 社区许可 MoE
    2025上半年 : DeepSeek-R1 开源 : Gemma 3 多模态 : Llama 4 MoE : Qwen3 全尺寸 : MiniMax-M1 推理 RL
    2025下半年 : Kimi K2 1T : GLM-4.5 混合思考 : Intern-S1 科学多模态 : Step-3 开源 MFA : Qwen3-Coder 480B : gpt-oss Apache : MiniMax M2 小激活 : DeepSeek-V3.2 稀疏注意力 : Mistral Large 3 开源
    2026上半年 : Qwen3.5 原生多模态 : GLM-5 代理工程 : Intern-S1-Pro 万亿档 : Mistral Small 4 合一 : Gemma 4 改 Apache : DeepSeek-V4 开源
    2026第三季度 : MiniMax M3 原生多模态 : Kimi K3 开源 2.8T : Qwen3.8 开源 2.4T : Intern-S2 Preview : Hy4 preview 770B : Muse Glimmer 30B
    2026第四季度 : MiniMax M3.1 Flash : Mistral Large 4 : Kimi K3.1 Pro : Qwen4 35B-A3B : DeepSeek V4.1 Flash 1214 : GLM-5.4
```

```mermaid
flowchart TB
    A["架构"]
    B["注意力"]
    C["训练范式"]
    D["效率"]
    E["多模态"]

    A --> A23["2023 Mixtral 稀疏 MoE 可上线"]
    A --> A24["2024 DeepSeek 细粒度 MoE"]
    A --> A25["2025 Llama 4 与 K2 万亿"]
    A --> A26["2026 K3 超稀疏与 V4 mHC"]

    B --> B23["2023 GQA 成为开源标配"]
    B --> B24["2024 MLA 把 KV 压成潜向量"]
    B --> B25["2025 DSA 先查目录再精读"]
    B --> B26["2026 CSA 加线性注意力 1M 默认"]

    C --> C23["2023 DPO 降低对齐成本"]
    C --> C25["2025 R1 可验证奖励与思考开关"]
    C --> C26["2026 百万 token 级 Agentic RL"]

    D --> D24["2024 FP8 训练与 MTP"]
    D --> D25["2025 蒸馏到 8B 至 32B"]
    D --> D26["2026 专家 FP4 与分离式 serving"]

    E --> E23["2023 LLaVA 外挂视觉编码器"]
    E --> E25["2025 Llama 4 早期融合"]
    E --> E26["2026 Qwen3.5 K3 M3 原生视觉"]
```

## 正文

### 2023：能进产品的权重

2 月 Meta 放出 LLaMA 1，规格约 7B 到 65B，非商用研究许可，权重按申请分发。

约 5 月 BigCode 放出 [StarCoder](../20-lineages/code-models.md) 15.5B，许可证 BigCode OpenRAIL-M v1。代码专用线从此有可下载的补全基座。

7 月 Llama 2 改成 Llama 2 Community License，7B / 13B / 70B，月活超过 7 亿的公司要另向 Meta 申请。中小团队通常碰不到这条。

8 月阿里开源 Qwen-7B，随后补 14B、72B。国内大厂第一次把权重量到桌上，早期走通义千问许可证，不是 Apache 2.0。同月 24 日 Meta 放出 [Code Llama](../20-lineages/code-models.md) 7B–34B 稠密，Llama 2 Community License。

9 月 Mistral 7B 用 Apache 2.0 打品牌，并带分组查询注意力（Grouped-Query Attention, GQA，白话：几个人合看一本笔记，少占显存）。12 月 Mixtral 8x7B 证明稀疏混合专家（Mixture of Experts, MoE，白话：花名册很长，每个字只叫几位专家）可以上线。官方称总参 46.7B、激活 12.9B（激活：每个 token 真正算到的那一部分）。

约 11 月 2 日 DeepSeek 放出 [DeepSeek-Coder 33B](../20-lineages/code-models.md)，权重走 DeepSeek License。从零训代码，不是 Llama 续训。

ChatGLM 小模型占住国内消费卡上的中英对话。格局是：Llama 当默认基座，欧洲用 Apache 引流，中国刚进场。

### 2024：堆稠密旗舰，同时改结构

1 月 17 日上海 AI Lab 放出 [InternLM2](../20-lineages/internlm.md) 7B / 20B，权重改 Apache 2.0。

4 月 Llama 3 出 8B / 70B。7 月 Llama 3.1 开出 405B 稠密，上下文 128K。官方叙事是开源可以跟当时的 GPT-4 级闭源打。405B 推理太贵，生态把力气花在蒸馏（distillation，白话：让小模型学大模型的答题方式）、量化、投机解码上。

5 月 DeepSeek-V2 把多头潜在注意力（Multi-head Latent Attention, MLA，白话：笔记压成一张卡片再展开）和细粒度 MoE 做成主线：236B 总 / 21B 激活，128K。5 月 29 日 Mistral 放出 [Codestral 22B](../20-lineages/code-models.md)，Mistral Non-Production License，研究能下、生产自部署另谈。年底 V3 放大到 671B 总 / 37B 激活，用 FP8（8 位浮点，白话：每参数从 2 字节压到 1 字节）训练，并带多 token 预测（Multi-Token Prediction, MTP，白话：一次试着猜后面好几个字）。

6 月 Qwen2 把 0.5B / 1.5B / 7B / 57B-A14B 改 Apache 2.0，72B 仍走通义千问许可证。私有化可以「中小模型先落地，旗舰再单独审」。同月 14 日 [DeepSeek-Coder-V2](../20-lineages/code-models.md) 开出 236B-A21B，仍走 DeepSeek License；这是 DeepSeek 代码专用线最后一次独立发版。

7 月 3 日 [InternLM2.5-7B-Chat-1M](../20-lineages/internlm.md) 开出 1M 聊天档，Apache 2.0。

Gemma 2 用 Gemini 教师蒸馏 9B / 27B，许可是 Gemma Terms of Use，不是 Apache。11 月腾讯 Hunyuan-Large 开出 389B 总 / 52B 激活，许可证是 Tencent Hunyuan Community License。同月 12 日 [Qwen2.5-Coder-32B](../20-lineages/code-models.md) 放出 32.5B，Apache 2.0；同系列 3B 是 Qwen Research 许可，不要和 32B 写成一家。

格局：海外继续比总参；中国实验室开始用「总参很大、激活很小」比账单。

### 2025：思考变成开关，中国 MoE 拿走话语权

1 月 DeepSeek-R1 用可验证奖励强化学习（Reinforcement Learning with Verifiable Rewards, RLVR，白话：能自动批改的卷子发给模型刷）在 V3-Base 上练出长思考，权重 MIT，并可蒸馏到小 Dense。R1 是独立的「推理专用模型」，但这条线后来没有延续：R2 始终未发布，长思考能力在 2025-08 的 V3.1 起变成同一个模型里的开关（thinking / non-thinking），到 V4 亦然。所以今天选 DeepSeek 不必再找「R 系列」，直接看 V 系列的思考模式，详见 [DeepSeek 谱系](../20-lineages/deepseek.md)。同月 15 日 [InternLM3-8B-Instruct](../20-lineages/internlm.md) 开出思考开关，Apache 2.0；书生语言开源线停在 8B。

3 月 Gemma 3 把看图做到 4B–27B，上下文 128K，许可仍是 Gemma Terms of Use。

4 月 Llama 4 第一次开源 MoE 和早期融合多模态：Maverick 400B / 17B、1M；Scout 109B / 17B，规格 10M 是否有效**未核实**。Behemoth 教师未放权重。

同月 Qwen3 开齐稠密 0.6B–32B 与 MoE 235B-A22B / 30B-A3B，全部 Apache 2.0，思考和非思考写进同一套权重。

5 月 21 日 Mistral 放出 [Devstral 24B](../20-lineages/code-models.md)，Apache 2.0，产品定义改成仓库 Agent，不再只是补全。

7 月 Kimi K2 开源 1T / 32B，Modified MIT，月活或月收入超阈值须展示品牌。同月 GLM-4.5 开出 355B / 32B，MIT，混合思考。7 月 22 日 [Qwen3-Coder-480B-A35B](../20-lineages/code-models.md) 开出 480B / 35B，Apache 2.0，原生 256K、YaRN 到 1M。7 月 26 日 [Intern-S1](../20-lineages/internlm.md) 开出 241B-A28B 科学多模态，Apache 2.0。7 月 31 日 [Step-3](../20-lineages/step.md) 开出 321B-A38B，Apache 2.0，卖点是多矩阵分解注意力（Multi-Matrix Factorization Attention, MFA）和注意力-前馈拆分（Attention-FFN Disaggregation, AFD）。

8–12 月：gpt-oss-120b 约 117B / 5.1B、Apache 2.0，无后续谱系；M2 把激活砍到 10B；DeepSeek-V3.2 上稀疏注意力；Mistral Large 3 以 675B / 41B 开在 Apache 2.0。12 月 9 日 [Devstral 2](../20-lineages/code-models.md) 开出 123B，256K，Modified MIT。

Llama 4 没有保住「开源最强」口碑。编码和性价比的默认底座，更多人改看 DeepSeek / Qwen / Kimi。

### 2026：2T–3T 开源，1M 成默认门票

1M 上下文（约一百万 token，白话：能把整本材料摊在桌上的窗口规格）成为开源旗舰默认。规格窗口不等于有效窗口。

2 月 Qwen3.5-397B-A17B 做原生多模态，门控 Delta 网络（Gated DeltaNet，一种线性注意力，白话：用一组会衰减的状态记住过去）与全注意力混合，Apache 2.0；开源卡写 256K，云上 Plus 默认 1M。同月 GLM-5：744B / 40B，接入 DeepSeek 稀疏注意力，转向代理工程。5 / 5.1 / 5.2 权重 MIT；本仓旗舰 5.3 为 [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)。约 2 月 3 日 [Qwen3-Coder-Next](../20-lineages/code-models.md) 开出 80B-A3B，许可以卡为准。约 2 月 [Step 3.5 Flash](../20-lineages/step.md) 开出 196B-A11B，Apache 2.0。

3–4 月 Mistral Small 4 把推理、编码、多模态收进 119B / 6B 激活，Apache 2.0。Gemma 4 改 Apache 2.0，尺寸仍停在约 30B。3 月 26 日 [Intern-S1-Pro](../20-lineages/internlm.md) 论文档：官方 1T-A22B，HF 计参 917B，许可证未核实。

4 月 DeepSeek-V4 Preview：Pro 1.6T / 49B，Flash 284B / 13B，默认 1M，MIT。注意力换成压缩稀疏注意力（Compressed Sparse Attention, CSA）加重度压缩注意力（Heavily Compressed Attention, HCA，白话：先把笔记缩成目录，再只精读几页）。Meta 把旗舰收进闭源 Muse Spark。Llama 5 时间表**未核实**。

约 5 月 [Intern-S2-Preview 35B](../20-lineages/internlm.md) 放出，规格以卡为准。约 5 月 28 日 [Step 3.7 Flash](../20-lineages/step.md) 开出 196B 语言骨干 + 1.8B ViT，激活 11B，256K，Apache 2.0。

6 月 MiniMax M3 约 428B / 约 23B，1M，图与视频，MiniMax Community License。7 月 Kimi K3 产品上线、权重 2026-07-27 放出：2.8T / 104B，Kimi K3 License，并把百万 token 级 Agentic RL（智能体强化学习，白话：把模型关进沙箱改代码、跑测试，对了给糖）做成基础设施。

8 月 Qwen3.8 开源 2.4T / 95B，许可证换成 Qwen3.8-Max License；开源卡写明纯文本，上下文 262K 原生 / YaRN（位置编码外推）扩到 1.01M。同月 Hy4 preview 770B / 49B，Apache 2.0，1M。Meta 蒸馏放出 Muse Glimmer 30B，Apache 2.0，不带 Llama 名字。约 8 月 [Intern-S2-Preview-397B](../20-lineages/internlm.md) 开出官方 397B（HF 404B），Apache 2.0。

闭源仍不公开权重。开源这边 3T 级模型和 1M 窗口已是门票，差异在许可证、有效上下文、推理引擎认不认新注意力。

## 年度关键词

| 年份 | 关键词 | 代表模型 | 详见 |
| --- | --- | --- | --- |
| 2023 | 可商用权重、稀疏 MoE 可上线 | Llama 2、Mixtral 8x7B、Qwen-7B | [Llama](../20-lineages/llama.md)、[Mistral](../20-lineages/mistral.md)、[架构路线](../10-routes/architecture.md) |
| 2024 | 405B 稠密、MLA、细粒度 MoE | Llama 3.1、DeepSeek-V2/V3、Qwen2 | [DeepSeek](../20-lineages/deepseek.md)、[注意力](../10-routes/attention-long-context.md) |
| 2025 | 思考开关、中国 MoE 主导 | DeepSeek-R1、Qwen3、Llama 4、Kimi K2 | [训练范式](../10-routes/training-paradigm.md)、[Qwen](../20-lineages/qwen.md)、[Kimi](../20-lineages/kimi.md) |
| 2026 | 2T–3T 开源、1M 默认、许可分叉 | V4、K3、Qwen3.8、Hy4 preview、M3 | [效率](../10-routes/efficiency-inference.md)、[多模态](../10-routes/multimodal-native.md)、[混元](../20-lineages/hunyuan.md) |

## 和别人比

- 相对闭源：开源 2026 年在 1M 规格上对齐，差距更多在用满 1M 时是否还稳，以及计算机使用、实时语音。
- 相对 2023 的 Llama 中心：2025 年后新项目若仍把「等 Meta 下一发」当策略，会选错底座。
- 相对「开源=Apache」：2026 年旗舰许可分叉，K3 / Qwen3.8-Max / MiniMax 社区协议 / Llama 社区许可都要单独审。
- 相对单点分数：同年既有 2.8T 的 K3，也有 30B 的 Glimmer 和 Gemma 4。尺寸墙和旗舰墙不是同一张表。

## 工程上怎么用

- 先定当前年份的默认底座，再查对照表的许可证和激活量。
- 2025 年以前的 Mixtral / Llama 3.3 仍能跑存量，新底座不要从那里起。
- 1M 和 10M 都是规格。合同、财报、全仓代码要强制引用，不要按窗口下单。
- 不要等 Llama 5，也不要等 DeepSeek R2：R2 没有单独落地，思考收进 V3.1 / V4 双模。

## 来源

- [架构路线：Dense → MoE → 混合](../10-routes/architecture.md)
- [注意力与长上下文](../10-routes/attention-long-context.md)
- [训练范式](../10-routes/training-paradigm.md)
- [效率与推理](../10-routes/efficiency-inference.md)
- [多模态原生](../10-routes/multimodal-native.md)
- [DeepSeek](../20-lineages/deepseek.md)
- [Qwen](../20-lineages/qwen.md)
- [Kimi](../20-lineages/kimi.md)
- [GLM](../20-lineages/glm.md)
- [MiniMax](../20-lineages/minimax.md)
- [混元](../20-lineages/hunyuan.md)
- [Llama](../20-lineages/llama.md)
- [Mistral](../20-lineages/mistral.md)
- [Gemma](../20-lineages/gemma.md)
- [其他：Phi / Nemotron / OLMo / gpt-oss](../20-lineages/others.md)
- [InternLM](../20-lineages/internlm.md)
- [Step](../20-lineages/step.md)
- [代码专用线](../20-lineages/code-models.md)
- [趋势线](trends.md)
- [评测口径演进](benchmark-evolution.md)
