# 其他海外开源系列

Llama / Mistral / Gemma 之外，还有六条常被拿来做底座或对照的线。它们很少争「开源最大」，各赌一个缺口：小模型数据、可复现训练、企业合规、一次性 Apache 姿态。

白话类比：像六家不卖旗舰轿车的厂——有的做摩托车，有的公开全部零件图，有的只做能过安检的商务车。

```mermaid
timeline
    title 其他海外开源线
    2023 : Falcon 40B 与 180B : Phi-1 与 Phi-2 合成数据
    2024 : Phi-3 端侧 : Nemotron-4 340B : OLMo 与 Granite 3 企业向
    2025 : gpt-oss Apache : OLMo 3 全流程 : Llama-Nemotron Nano Super Ultra : Falcon-H1 混合头
    2026 : Nemotron 3 Nano 混合 MoE : Granite 4.1 稠密企业档 : Phi-4 视觉推理续作
```

## Phi（微软）：合成数据把小模型练聪明

Phi 的论点：过滤网页 + 合成「教科书」数据，3B–15B 可以在数学、代码、推理上打过同尺寸爬虫模型。

Phi-3 于 2024-04-23 发布。mini 3.8B、small 7B、medium 14B，MIT License。官方称 mini 训 3.3T token，质量接近当时 Mixtral 8x7B / GPT-3.5 档的部分榜。随后 Phi-3.5（2024-08）补多语言、视觉和 16×3.8B 的 MoE。

Phi-4 于 2024-12-12 发布，14B 稠密，上下文 16K，MIT，官方称约 9.8T token。2025-02 补 Phi-4-mini 3.8B 与多模态；2025-04/05 补 reasoning / reasoning-plus，教师含官方所述的 o3-mini 轨迹。2026-03 前后有 Phi-4-reasoning-vision-15B 技术报告，开权重、偏视觉推理，许可证以当时 Hugging Face 卡为准，本稿按系列惯例记 MIT，若卡面不同以卡为准。

没有公开的 Phi-5 旗舰规格，**未核实**。2026 年 Phi 仍是端侧和「小参数推理」线，不是微软的闭源 Copilot 旗舰。

| 版本 | 参数 / 激活 | 上下文 | 许可证 | 发布日期 | 特点 |
| --- | --- | --- | --- | --- | --- |
| Phi-3 mini / small / medium | 3.8B / 7B / 14B | 4K–128K | MIT License | 2024-04-23 | 过滤网数 + 合成数据 |
| Phi-3.5-MoE | 约 16×3.8B，激活约 6.6B | 按卡 | MIT License | 2024-08-22 | 小 MoE |
| Phi-4 | 14B 稠密 | 16K | MIT License | 2024-12-12 | 推理向稠密 |
| Phi-4-mini | 3.8B | 128K | MIT License | 约 2025-02 | 端侧 + 工具调用 |
| Phi-4-reasoning | 14B | 按卡 | MIT License | 约 2025-04 | 可验证推理蒸馏 |
| Phi-4-reasoning-vision | 15B | 按报告 | 以模型卡为准 | 约 2026-03 | 多模态推理 |

坑：合成数据在数学、代码上有效，开放域事实会过时。不要当知识库，要配检索。16K 的 Phi-4 正文模型不适合长合同。

## Nemotron（NVIDIA）：开放权重 + 尽量开放数据 + 推自家栈

Nemotron 不是单一架构族，是 NVIDIA 把「可商用的开权重 + 合成数据配方 + 推理优化」打成的产品伞。

**Nemotron-4 340B**（论文 2024-06）：稠密 340B，上下文 4K，预训练约 9T token。许可证 [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)。官方称对齐阶段超过 98% 为合成数据。定位偏「生成训练数据的教师」，不是聊天旗舰。

**Llama-Nemotron**（2025）：从 Llama 3.1 / 3.3 用神经架构搜索改结构。Nano 约 8B，Super 约 49B，Ultra 约 253B，上下文 128K。推理开关可用系统提示在快答/深想间切。许可证是 NVIDIA Open Model License **外加** Llama Community License。改结构所以 Super/Ultra 常要 `trust_remote_code`。Ultra 官方称从 405B 压到 253B，单节点 8×H100。

**Nemotron 3**：官方页写混合 Mamba-Transformer MoE。Nano 家族页约 31.6B 总 / 约 3.2B 激活（含嵌入约 3.6B）；本仓模型卡写 30B / 3.5B，两处并列。许可证是 [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)。并发布 Nemotron-CC 等可再分发预训练数据。2026 年 Foundry 上出现 Nemotron 3 Nano Omni 多模态推理档。同族 Super / Ultra 是否已放齐权重，截稿 **未核实**。

| 版本 | 参数 / 激活 | 上下文 | 许可证 | 发布日期 | 特点 |
| --- | --- | --- | --- | --- | --- |
| Nemotron-4 340B | 340B 稠密 | 4K | NVIDIA Open Model License | 约 2024-06 | 合成对齐；数据生成教师 |
| LN-Nano | 约 8B | 128K | NVIDIA Open Model + Llama 3.1 社区许可 | 2025 | Llama 衍生 |
| LN-Super | 约 49B | 128K | NVIDIA Open Model + Llama 3.3 社区许可 | 2025-07-25 v1.5 | NAS 异构 |
| LN-Ultra | 253B | 128K | NVIDIA Open Model + Llama 3.1 社区许可 | 约 2025-04 | 从 405B 压到单节点 |
| Nemotron 3 Nano | 家族页约 31.6B / 3.2B；本卡 30B / 3.5B | 256K 原生，正文称可到 1M | [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/) | 2025-12-15 | Mamba-Transformer MoE；开放部分数据 |

从 Llama 衍生的档要同时满足两份许可。Nemotron-4 340B 的 4K 上下文不能直接做长文档。开放数据是「NVIDIA 有权再分发的那些」，不是互联网全集。

## OLMo（AI2）：权重 + 代码 + 数据都给

Allen Institute for AI 的目标是可复现，不是刷总参。

OLMo 2（2024 末）：7B / 13B，后补 32B。预训练分两段，数据叫 OLMo-Mix 与 Dolmino-Mix，token 量到数 T。权重与代码 Apache 2.0。

OLMo 3（约 2025-11）：7B 与 32B，Base / Instruct / Think / RL-Zero。上下文 65,536。32B 预训练量以 **5.50T** 为准。Dolma 3 Mix 约 5.9T–6T 是数据池，不是 32B 实际吃掉的量；7B 才是 5.93T。另有 mid-training 与长上下文 mix。权重和代码 Apache 2.0；Dolma 3 数据主体是 ODC-By，不是 Apache。后训练 Dolci 多数 ODC-By，个别子集许可证要以数据集卡为准，不完全整齐。

| 版本 | 参数 | 上下文 | 许可证 | 日期 | 开放范围 |
| --- | --- | --- | --- | --- | --- |
| OLMo 2 | 7B / 13B / 32B | 按卡 | Apache 2.0 权重与代码 | 2024–2025 | 数据 mix 公开 |
| OLMo 3 7B | 7B，训约 5.93T | 65,536 | Apache 2.0 | 卡名 1025 | Dolma 3 + 中间 checkpoint |
| OLMo 3 32B | 32B，训约 5.50T | 65,536 | Apache 2.0 | [2025-11-20](https://allenai.org/blog/olmo3) | Think / Instruct 变体 |

英语学术与推理强，中文产品语料不是设计目标。65K 不是 1M。选 OLMo 是为了审计训练过程：能指出哪份 mix、哪次 checkpoint 改变了行为。这是 2026 年海外开源里最接近「全流程开放」的样本，也因此不会按周发 2T 旗舰。

## gpt-oss（OpenAI）：2025-08 一次性 Apache，2026 无继任基座

2025-08-05，OpenAI 发 [gpt-oss](https://openai.com/index/introducing-gpt-oss/)，自称 GPT-2 之后首次开源语言模型权重。

- gpt-oss-120b：约 117B 总 / 5.1B 激活，MXFP4，官方称单卡 80GB 可跑。
- gpt-oss-20b：约 21B 总 / 3.6B 激活，约 16GB。
- 原生上下文 128K。MoE + 分组注意力。Apache 2.0。
- 官方称后训练吸收了 o3 等内部前沿技术。训练数据不放。

2025-10-29 的 gpt-oss-safeguard 是安全分类微调，同样 Apache，不是新基座。截至 2026-09-16，未见 gpt-oss-2 或更大开源基座，**未核实到继任**。闭源线是 GPT-5.6 / GPT-6 Astra，与开源权重无关。

| 版本 | 参数 / 激活 | 上下文 | 许可证 | 发布日期 | 特点 |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 约 21B / 3.6B | 128K | Apache 2.0 | 2025-08-05 | 笔记本级推理 MoE |
| gpt-oss-120b | 约 117B / 5.1B | 128K | Apache 2.0 | 2025-08-05 | 单 80GB 卡 |
| gpt-oss-safeguard | 同 20b / 120b | 同基座 | Apache 2.0 | 2025-10-29 | 自带策略的安全分类 |

坑：Apache 很干净，但没有数据、没有持续版本。当推理小 MoE 用，不要当「OpenAI 会月更开源旗舰」。

## Falcon（TII）：从大稠密走到混合头小模型

阿布扎比 Technology Innovation Institute。2023 年 Falcon-40B（后转 Apache 2.0）和 Falcon-180B（TII 定制许可，托管服务可能要另授权）证明中东实验室能训大稠密。数据侧有 RefinedWeb。

Falcon 2 11B 于 2024-05-24 发布，TII Falcon License 2.0（Apache 2.0 底 + 可接受使用政策），并给 11B VLM。Falcon 3（2024-12）收成 1B–10B 档，Falcon-LLM License。

Falcon-H1 于 2025-05-21 发布：0.5B 到 34B，注意力与状态空间（SSM / Mamba）混合头，Falcon-LLM License。官方称小到中尺寸可打同档 Llama / Qwen。2026 年未见对标 2T 的开源旗舰，谱系停在高效混合小模型。

| 版本 | 参数 | 许可证 | 发布日期 | 特点 |
| --- | --- | --- | --- | --- |
| Falcon-40B | 40B | 后为 Apache 2.0 | 2023 | 早期开源大稠密 |
| Falcon-180B | 180B | Falcon 180B TII License | 2023-09 | 托管或需另议 |
| Falcon 2 11B | 11B | TII Falcon License 2.0 | 2024-05-24 | 含 VLM |
| Falcon 3 | 1B–10B | Falcon-LLM License | 2024-12 | 小尺寸全家桶 |
| Falcon-H1 | 0.5B–34B | Falcon-LLM License | 2025-05-21 | Transformer + SSM 混合头 |

坑：许可名字像 Apache，正文有 AUP 和托管条款。180B 不要按 Apache 理解。

## Granite（IBM）：企业合规向的可下载模型

Granite 卖的是可审计、可签名、可 ISO 叙事的中小模型，Apache 2.0。

Granite 3.x（2024 起）是企业工具调用与 RAG 向稠密模型。Granite 4.0（约 2025-10）改混合 Mamba-2 / Transformer，官方写约 9:1 的 Mamba 层比，长上下文内存显著下降；H-Tiny / H-Small 带细粒度 MoE。IBM 文称 H-Small 约 32B 总 / 9B 激活。另有 ISO 42001 与权重签名叙事。

Granite 4.1 于 2026-04-29 发布：回到 3B / 8B / 30B **稠密**，强调工具调用、指令、代码，故意不做长思维链。官方说要可预期延迟。同发 Guardian / Vision / Speech。许可仍 Apache 2.0。

| 版本 | 参数 / 激活 | 许可证 | 发布日期 | 特点 |
| --- | --- | --- | --- | --- |
| Granite 3.x | 数 B 至 8B 级稠密 | Apache 2.0 | 2024–2025 | 企业指令与工具 |
| Granite 4.0-H | 混合；H-Small 约 32B / 9B | Apache 2.0 | 约 2025-10 | Mamba-2 + 注意力 |
| Granite 4.1 | 3B / 8B / 30B 稠密 | Apache 2.0 | 2026-04-29 | 非 thinking；签名 + ISO 叙事 |

坑：4.1 放弃混合架构，是产品选择不是评测笔误。要长上下文省 KV 用 4.0-H；要法务最省心、工具调用稳，用 4.1。不要用 Granite 追 HLE / 长程计算机使用。

## 开放程度对照

只比较「你能否复现训练」而不是营销上的「开源」。

| 系列 | 权重 | 训练/推理代码 | 预训练数据 | 备注 |
| --- | --- | --- | --- | --- |
| gpt-oss | 有，Apache 2.0 | 有推理代码 | 无 | 一次性发布 |
| Phi | 有，MIT | 论文级配方 | 无完整 dump | 合成数据路线 |
| Falcon 近年 | 有 | 部分 | 早期 RefinedWeb；H1 不全 | 许可含 AUP |
| Granite | 有，Apache 2.0 | 推理生态 | 无完整 dump | 合规披露代替数据 |
| Llama | 有，社区协议 | 推理代码 | 无 | 7 亿月活 + 冠名 |
| Gemma 1–3n | 有 | 部分 | 无 | Gemma Terms of Use |
| Gemma 4 | 有，Apache 2.0 | 部分 | 无 | 许可放松，数据仍闭 |
| Mistral Apache 档 | 有 | 推理代码 | 无 | Large 2 曾是 MRL |
| Nemotron | 有 | 配方与部分代码 | 部分公开（Nemotron-CC 等） | Llama 衍生档还要 Llama 许可 |
| OLMo | 有 | 有，含中间 checkpoint | 有（Dolma / ODC-By） | 最接近全流程开放 |

三档记法：

- **只放权重**：gpt-oss、Phi、Gemma、Llama、多数 Falcon / Granite / Mistral。
- **权重 + 代码**：上表多数「部分代码」都在这档；够部署，不够复现。
- **权重 + 代码 + 数据**：OLMo 是完整样本；Nemotron 是「有权再分发的子集」。

## 和别人比

- 要复现论文：OLMo。
- 要端侧数学/视觉推理：Phi-4 系或 Gemma 4 E 档。
- 要 NVIDIA 栈和合成数据管道：Nemotron。
- 要企业法务默认通过：Granite 4.1 Apache + 签名叙事；仍要自己做等保和数据驻留。
- 要「写着 OpenAI」的 Apache 权重：只有 gpt-oss，不要期待月更。

## 工程上怎么用

- 默认新底座不要从这份名单里挑总参最大的，先挑许可证能否过会。
- Llama 衍生的 Nemotron 要双许可审查。
- Falcon-180B、Mistral Large 2、Gemma 3 旧权重都还在网上，生产只取当前许可文本。
- 开放数据不等于可商用爬虫。Dolma / Nemotron-CC 各有条款，二次预训练先读数据集卡。

## 来源

- [Phi-3 Technical Report](https://arxiv.org/abs/2404.14219)
- [microsoft/phi-4 模型卡](https://huggingface.co/microsoft/phi-4)
- [One year of Phi（Azure，2025-05）](https://azure.microsoft.com/en-us/blog/one-year-of-phi-small-language-models-making-big-leaps-in-ai/)
- [Phi-4-reasoning-vision-15B 报告](https://arxiv.org/html/2603.03975v1)
- [Nemotron-4 340B 论文](https://arxiv.org/abs/2406.11704)
- [NVIDIA Nemotron 3 家族页](https://research.nvidia.com/labs/nemotron/Nemotron-3/)
- [Llama-Nemotron 论文](https://arxiv.org/html/2505.00949v5)
- [OLMo 2 博客](https://allenai.org/blog/olmo2)
- [Olmo 3 博客](https://allenai.org/blog/olmo3)
- [allenai/Olmo-3-1125-32B](https://huggingface.co/allenai/Olmo-3-1125-32B)
- [Introducing gpt-oss（2025-08-05）](https://openai.com/index/introducing-gpt-oss/)
- [openai/gpt-oss](https://github.com/openai/gpt-oss)
- [Introducing gpt-oss-safeguard（2025-10-29）](https://openai.com/index/introducing-gpt-oss-safeguard/)
- [Falcon 2 11B（Hugging Face 博客，2024-05-24）](https://huggingface.co/blog/falcon2-11b)
- [Falcon-H1 博客](https://falcon-lm.github.io/blog/falcon-h1/)
- [TII Falcon-H1 新闻（2025-05-21）](https://www.tii.ae/news/middle-easts-leading-ai-powerhouse-tii-launches-two-new-ai-models-falcon-arabic-first-arabic)
- [IBM Granite 4.0 公告](https://www.ibm.com/new/announcements/ibm-granite-4-0-hyper-efficient-high-performance-hybrid-models)
- [Introducing Granite 4.1（2026-04-29）](https://research.ibm.com/blog/granite-4-1-ai-foundation-models)
