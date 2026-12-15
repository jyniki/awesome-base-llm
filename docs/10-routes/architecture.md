# 架构路线：Dense → MoE → 混合

**一句话：** 开源旗舰从「每一层都算完全部参数」改成「总参很大、每次只叫醒一小撮专家」，再用共享专家、潜在空间 MoE 和多残差流把稀疏度继续往上推。

**白话类比：** Dense 像全员到岗的公司：每个人每个任务都动手。MoE 像大集团：花名册很长（总参），但每个 token 只叫几位专家开会（激活参数）。超稀疏则是花名册上有近千个工位，一次只喊十几个人，还加两个永远在岗的前台。

## 演进图

```mermaid
timeline
    title 开源模型架构主线
    2017 : Transformer 全量 Dense
    2023 : Mixtral 稀疏 MoE 可上线
    2024 : DeepSeek-V2 细粒度 MoE 加 MLA
    2025 : Llama 4 Qwen3 K2 GLM-4.5
    2026 : K3 超稀疏与 V4 mHC
```

```mermaid
flowchart LR
    A["输入 token"] --> B["路由器打分"]
    B --> C["选中若干路由专家"]
    B --> D["共享专家始终在岗"]
    C --> E["加权求和"]
    D --> E
    E --> F["写出下一层"]
```

## 正文

### Dense Transformer：人人都干活

2017 年 Transformer（注意力机制网络）把前馈层做成稠密矩阵：每个 token、每一层都走同一套参数。Llama 2/3、Qwen2.5 稠密档、Gemma 仍走这条路。

做了什么：把「算力」和「容量」绑在一起。参数越多，一次前向要乘的矩阵越大。

为什么：实现简单，通信少，小模型部署友好。

带来什么：70B 级还能单机多卡；到千亿以上，训练和推理都会被「每一层全算」拖死。2026 年开源旗舰已几乎不再用纯 Dense 做最大号。

### Mixtral：证明稀疏可以上线

[Mistral 于 2023-12-11 发布 Mixtral 8x7B](https://mistral.ai/news/mixtral-of-experts/)：每层 8 个专家，每个 token 选 2 个。官方称总参 46.7B，激活 12.9B。许可证 [Apache 2.0](https://mistral.ai/news/mixtral-of-experts/)。[8x22B 于 2024-04-17 发布](https://mistral.ai/news/mixtral-8x22b/)：141B 总 / 39B 激活，同样 Apache 2.0。

做了什么：只把前馈层换成专家混合（Mixture of Experts, MoE，白话：一个开关把 token 分给不同小网络）。注意力仍是普通 Transformer。

为什么：想要 70B 级能力，又不想付 70B 的每 token 算力。

带来什么：开源第一次把稀疏 MoE 做成可部署产品。没有共享专家，专家粒度粗，负载不均要靠辅助损失。它是后续中国实验室路线的对照原点，不是终点。

### DeepSeek-V2 / V3：细粒度专家 + 共享专家

[DeepSeek-V2（2024-05-06）](https://github.com/deepseek-ai/DeepSeek-V2)：236B 总 / 21B 激活，128K 上下文。论文写明每层 2 个共享专家 + 160 个路由专家，每 token 激活 6 个路由专家。[V3（约 2024-12-26）](https://github.com/deepseek-ai/DeepSeek-V3) 扩到 671B 总 / 37B 激活，256 个路由专家、1 个共享专家、每 token 8 个路由专家。代码仓库 MIT；**V3 权重要走 DeepSeek Model License，不是 MIT。** [V4 权重才标 MIT](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)。

共享专家（shared expert）：每个 token 都经过的「公共工位」。路由专家才由开关挑选。白话：前台永远在，专科医生按需叫。

做了什么：把专家切细，用无辅助损失的负载均衡，并把多 token 预测（MTP）做成训练目标。

为什么：粗专家容易「几个专家包办大多数 token」。细专家 + 共享专家把通用计算和专项计算拆开。

带来什么：总参可以堆到 671B，激活仍约 37B。显存要按 671B 备；算力账单更接近 37B Dense。

### 2025 年开源 MoE 成为默认旗舰

| 模型 | 做了什么 | 为什么 | 带来什么 |
| --- | --- | --- | --- |
| [Llama 4 Scout / Maverick（2025-04-05）](https://ai.meta.com/blog/Llama-4-multimodal-intelligence/) | 首个 Meta 开源 MoE；交替 Dense/MoE 层；Maverick 128 路由专家 + 1 共享，每 token 再选 1 个路由专家 | 原生多模态，同时压推理成本 | Scout 17B 激活 / 109B 总，规格 10M 上下文；Maverick 17B / 400B，1M 上下文。Scout 10M 是否在真实任务上有效，**未核实**。许可证 [Llama 4 Community License](https://llama.com/llama4/license) |
| [Qwen3-235B-A22B（2025-04-29）](https://qwenlm.github.io/blog/qwen3/) | 开源 MoE 235B 总 / 22B 激活，另有 30B-A3B 与多档 Dense | 同一系列覆盖云和专有云 | Apache 2.0。思考/非思考收进同一权重。[模型卡](https://huggingface.co/Qwen/Qwen3-235B-A22B)：32K 原生 / 128K YaRN（Yet another RoPE extensioN，位置编码外推） |
| [Kimi K2（约 2025-07）](https://github.com/moonshotai/Kimi-K2) | 1T 总 / 32B 激活，384 专家选 8，1 个共享专家，MLA | 把 DeepSeek 式 MoE 推到万亿 | [Modified MIT](https://github.com/moonshotai/Kimi-K2/blob/main/LICENSE)：月活或月收入超阈值须展示品牌 |
| [GLM-4.5（2025-07-28）](https://z.ai/blog/glm-4.5) | 355B 总 / 32B 激活，160 选 8 + 1 共享，更深更窄 | 官方称更深有利于推理 | MIT。内置 1 层 MTP |

Llama 4 Scout 卡上写 10M 上下文。有效「能用来做题」的长度应自己测，不要按规格下单。

### 2026：超稀疏、潜在 MoE、多残差流

**Kimi K3（产品约 2026-07-16，权重 2026-07-27）。** [官方卡](https://huggingface.co/moonshotai/Kimi-K3)：2.8T 总 / 104B 激活，93 层，**896 个路由专家中选 16 个，另加 2 个共享专家**。许可证是自定义 [Kimi K3 License](https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE)，不是 Apache/MIT。MaaS 连续 12 个月收入超 2000 万美元须另签协议。

Stable LatentMoE（稳定潜在专家混合）：先把 hidden 从 7168 压到 3584，再送进专家，专家中间维 3072。白话：专家不在大厅办公，而在一间更小的会议室里干活，会议室租金更低，才能养 896 个工位。官方称相对 K2 整体缩放效率约 2.5×。这是厂商自报。

**DeepSeek-V4 Preview（2026-04-24）。** [论文](https://arxiv.org/html/2606.19348)：V4-Pro 1.6T-A49B，V4-Flash 284B-A13B，默认 1M 上下文。[Flash 的 config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)：256 路由专家、1 共享、每 token 6 个、1 层 MTP。残差从普通加法换成 mHC（Manifold-Constrained Hyper-Connections，流形约束超连接）：残差映射被约束到双随机矩阵，官方称用来稳住超深 MoE。白话：以前一层只把「自己」交给下一层；现在允许几条残差河并行流，但每条河的水量守恒，避免冲垮训练。

**Hy4 preview（2026-08-28）。** [腾讯公告](https://www.tencent.com/tencent-releases-and-open-sources-tencent-hy4-preview/) 与 [HF 卡](https://huggingface.co/tencent/Hy4-preview)：770B 总 / 49B 激活，78 层，256 路由专家选 8 + 1 共享。Apache 2.0。残差用 iHC（identity Hyper-Connections），4 条残差流。内置 MTP 层 10B 总 / 0.7B 激活。

**Qwen3.5 / 3.8。** [3.5-397B-A17B（2026-02-16）](https://qwen.ai/blog?id=qwen3.5) 是稀疏 MoE + 线性注意力混合，Apache 2.0。[3.8-2.4T-A95B（权重 2026-08-12）](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) 把总参推到 2.4T 级，许可证是 [Qwen3.8-Max License](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE)，不是 Apache。同系列 27B 仍 Apache 2.0。开源卡把任务标成文本生成（`text-generation`），并写明纯文本、不支持多模态输入、思考不可关；云版 Qwen3.8-Max 才带视觉、可关思考、默认 1M。开源权重上下文：原生 262,144 / YaRN（位置编码外推）扩到 1,010,000。

**GLM-5（HF 初始化 2026-02-11）。** [官方](https://z.ai/blog/glm-5)：744B 总 / 40B 激活，MIT，引入 DSA。HF 文件体积记约 754B params，与「744B」并存，按官方博客写 744B-A40B。

### 总参 vs 激活：显存和算力不是一回事

- **显存（存权重）：** 大致跟总参 × 每参数字节数走。2.8T 的 FP8 权重，光参数就约 2.8 TB，还没算 KV cache 和激活。专家再稀疏，没用到的专家也得放在某张卡或某级存储里。
- **算力（每次前向）：** 大致跟激活参数走。K3 激活 104B，一次 token 的矩阵乘更像「一个 104B Dense」，不是 2.8T Dense。
- **通信：** 专家并行要把 token 送到持有该专家的卡。专家数从 8 涨到 896，路由和 all-to-all 变成一等公民。激活低不等于集群简单。

类比：总参是仓库面积，激活是当天上班人数。租金按仓库付，工资按上班人数付。私有化先问「仓库租得起吗」，再问「电费按上班人数算划不划算」。

## 关键数字表

| 模型 | 发布 | 总参 / 激活 | 专家结构 | 上下文 | 许可证 |
| --- | --- | --- | --- | --- | --- |
| Mixtral 8x7B | 2023-12-11 | 46.7B / 12.9B | 8 选 2，无共享 | 32K | Apache 2.0 |
| DeepSeek-V2 | 2024-05-06 | 236B / 21B | 160 路由选 6 + 2 共享 | 128K | DeepSeek Model License |
| DeepSeek-V3 | 约 2024-12-26 | 671B / 37B | 256 路由选 8 + 1 共享 | 128K | DeepSeek Model License |
| Llama 4 Scout | 2025-04-05 | 109B / 17B | 16 专家 | 规格 10M | Llama 4 Community License |
| Llama 4 Maverick | 2025-04-05 | 400B / 17B | 128 路由选 1 + 1 共享 | 1M | 同上 |
| Qwen3-235B-A22B | 2025-04-29 | 235B / 22B | 128 专家选 8 | 32K 原生 / 128K YaRN | Apache 2.0 |
| Kimi K2 | 约 2025-07 | 1T / 32B | 384 选 8 + 1 共享 | 128K | Modified MIT |
| GLM-4.5 | 2025-07-28 | 355B / 32B | 160 选 8 + 1 共享 | 官方卡见仓库 | MIT |
| Qwen3.5-397B-A17B | 2026-02-16 | 397B / 17B | 稀疏 MoE + Gated DeltaNet | 云上默认 1M | Apache 2.0 |
| GLM-5 | 2026-02-11 | 744B / 40B | 256 选 8 + 1 共享 | 官方称保长上下文 | MIT |
| DeepSeek-V4-Flash | 2026-04-24 Preview | 284B / 13B | 256 选 6 + 1 共享 | 1M | MIT |
| DeepSeek-V4-Pro | 2026-04-24 Preview | 1.6T / 49B | DeepSeekMoE | 1M | MIT |
| MiniMax-M3 | 2026-06-01 | ~428B / ~23B | 官方写约数 | 1M | MiniMax Community License |
| Kimi K3 | 权重 2026-07-27 | 2.8T / 104B | 896 选 16 + 2 共享 | 1M | Kimi K3 License |
| Qwen3.8-2.4T-A95B | 2026-08-12 | 2.4T / 95B | 3.5 架构放大 | 262K 原生 / YaRN 扩到 1.01M | Qwen3.8-Max License |
| Hy4 preview | 2026-08-28 | 770B / 49B | 256 选 8 + 1 共享 | 1M | Apache 2.0 |

## 和别人比

- 相对 Mixtral：2026 年旗舰把专家从「8 选 2」改成「数百到近千选十来个」，并加上共享专家。稀疏度本身已成为卖点。
- 相对 Llama 4：Meta 开源停在 400B 级 MoE，Scout/Maverick 激活只有 17B。中国侧把总参推到 1.6T–2.8T，激活 49B–104B。闭源前沿（GPT / Claude / Gemini）仍不公开权重，这里只作对照。
- 相对 Qwen：Qwen 同时保留 Dense 小模型和 MoE 旗舰；Kimi/DeepSeek 旗舰几乎只走 MoE。
- 相对 GLM：智谱把层数做深、宽度做窄；DeepSeek/Kimi 更宽、专家更多。
- 相对 Hy4：混元用 Apache 2.0 直接给 770B-A49B，许可证摩擦小于 K3 / Qwen3.8-Max / MiniMax 社区协议。

## 工程上怎么用

- 私有化先按**总参 × 精度**估权重显存，再按**激活**估吞吐。只看「几万亿」会高估智能、低估机柜。
- 要宽松许可证：优先 DeepSeek-V4（MIT）、Hy4 / Qwen3.5（Apache 2.0）、GLM-4.5/5（MIT）。K3、Qwen3.8-Max、MiniMax M3、Llama 4 都有收入或品牌条款，法务先读原文。
- 专家并行是标配。896 专家的 K3 需要推理引擎认 LatentMoE 和量化感知权重，不是「下个 HF 就能跑」。
- 2T 级适合研究集群或云 API。专有云默认更合理的是 V4-Flash（13B 激活）、Qwen 小 MoE / Dense、GLM-4.5-Air。
- 超稀疏的路由一旦崩，表现会「偶发变笨」。评估时看负载均衡和长尾专家，不只看平均分。

## 来源

- [Mixtral of experts（Mistral，2023-12-11）](https://mistral.ai/news/mixtral-of-experts/)
- [Mixtral 8x22B（2024-04-17）](https://mistral.ai/news/mixtral-8x22b/)
- [DeepSeek-V2 GitHub](https://github.com/deepseek-ai/DeepSeek-V2)
- [DeepSeek-V2 论文 arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V3 GitHub](https://github.com/deepseek-ai/DeepSeek-V3)
- [The Llama 4 herd（Meta，2025-04-05）](https://ai.meta.com/blog/Llama-4-multimodal-intelligence/)
- [Llama 4 MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Llama 4 Community License](https://llama.com/llama4/license)
- [Qwen3 发布博客（2025-04-29）](https://qwenlm.github.io/blog/qwen3/)
- [Qwen/Qwen3-235B-A22B 模型卡](https://huggingface.co/Qwen/Qwen3-235B-A22B)
- [Kimi K2 GitHub](https://github.com/moonshotai/Kimi-K2)
- [moonshotai/Kimi-K2-Instruct 模型卡](https://huggingface.co/moonshotai/Kimi-K2-Instruct)
- [GLM-4.5 博客（2025-07-28）](https://z.ai/blog/glm-4.5)
- [GLM-4.5 论文 arXiv:2508.06471](https://arxiv.org/html/2508.06471)
- [Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5)
- [GLM-5 博客](https://z.ai/blog/glm-5)
- [DeepSeek-V4 论文](https://arxiv.org/html/2606.19348)
- [DeepSeek-V4-Pro Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
- [Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3)
- [Kimi K3 论文](https://arxiv.org/html/2607.24653v1)
- [Qwen3.8 GitHub](https://github.com/QwenLM/Qwen3.8)
- [Qwen/Qwen3.8-2.4T-A95B 模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)
- [腾讯 Hy4 preview（2026-08-28）](https://www.tencent.com/tencent-releases-and-open-sources-tencent-hy4-preview/)
- [tencent/Hy4-preview](https://huggingface.co/tencent/Hy4-preview)
- [MiniMax-M3 Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-M3)
