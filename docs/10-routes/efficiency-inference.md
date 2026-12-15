# 效率与推理：量化、蒸馏、MTP、分离式 serving

**一句话：** 开源旗舰能私有化，靠的不是把 2T 模型原样塞进一张卡，而是 FP8/FP4 减权重、蒸馏减激活、MTP/投机解码减逐步生成、前缀缓存和 prefill/decode 分离减重复预填充。

**白话类比：** 训练像用高精度模具浇出一座大楼。推理像把图纸缩印、雇个小工按图预砌下一块砖、把工地拆成「备料车间」和「砌墙车间」，相同图纸不砌第二次。

## 演进图

```mermaid
flowchart LR
    A["BF16 训练"] --> B["FP8 训练与权重量化"]
    B --> C["专家 FP4 或 MXFP4 QAT"]
    C --> D["MTP 草稿加投机解码"]
    D --> E["前缀缓存"]
    E --> F["Prefill 与 Decode 分集群"]
```

```mermaid
flowchart TB
    subgraph train[训练侧]
        T1["大 MoE 教师"] --> T2["RLVR 与 Agentic RL"]
    end
    subgraph infer[推理侧]
        I1["云上 FP4 或 FP8 旗舰"]
        I2["本地 8B 到 32B 蒸馏"]
        I3["MTP 层加速 decode"]
    end
    T2 --> I1
    T2 --> I2
    I1 --> I3
```

## 正文

### FP8 训练：旗舰默认精度

FP8（8 位浮点）：把训练/推理从 BF16 的 2 字节压到 1 字节。DeepSeek-V3 起开源旗舰普遍发 FP8 权重。GLM-4.5、Hy4 都提供 FP8 档。

做了什么：同样总参，权重显存约减半，张量核吞吐上升。

为什么：HBM 比 FLOP 更紧。MoE 总参的第一约束是「能不能放下」。

带来什么：671B 级从「实验室」变成「多机可上」。对不支持 FP8 的国产卡，要确认内核，不要假设卡名等于能跑。权重显存只是下限：还要加 KV cache、激活、专家并行的通信缓冲。1M 上下文时，后者常常比权重更先把卡撑满。

### FP4 / MXFP4：专家用更狠的压缩

[DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) 官方表：Base 为 FP8 Mixed；Chat/Instruct 为 **FP4 + FP8 Mixed**——MoE 专家 FP4，其余多为 FP8。专家占参数绝对大头，所以这一刀砍在仓库面积上。

[Kimi K3](https://huggingface.co/moonshotai/Kimi-K3)：专家权重 MXFP4，激活 MXFP8，且从 SFT 起做量化感知训练（QAT，Quantization-Aware Training，白话：训练时就假装自己已经是脏精度，避免上线再崩）。非专家（注意力、潜在投影、共享专家、路由器）保持更高精度。RL 的 rollout 与训练用同一套量化，减少训推不一致。

做了什么：把「几乎不被单个 token 用到、但必须常驻」的专家存成 4 bit 级。

为什么：2.8T 即使用 FP8 也要约 2.8 TB 权重。MXFP4 把专家盘再砍近一半。

带来什么：旗舰可以按「激活 104B 的算力、接近半精度一半的专家存储」来规划。质量是否掉点，官方称 QAT 能补；第三方全面复现 **未核实**。

### 蒸馏与小模型：云上旗舰，边上小 Dense

R1-Distill 把推理轨迹交给 Qwen2.5 / Llama 3 的 1.5B–70B。[Qwen3](https://qwenlm.github.io/blog/qwen3/) 开源 0.6B 到 32B Dense，以及 30B-A3B 小 MoE；官方称 4B 可接近前代 72B 的部分任务。Qwen3.5 继续 0.8B–27B Dense。[Gemma 3（2025-03-12）](https://developers.googleblog.com/introducing-gemma3/)：1B/4B/12B/27B，Gemma Terms of Use，不是 Apache。[Phi-4](https://huggingface.co/microsoft/phi-4) 等微软小模型走合成数据 + 蒸馏路线，体积小、许可相对宽松，旗舰智能不够。

做了什么：用教师的思维链当数据，而不是在边缘跑 2T。

为什么：内部分类不需要 104B 激活。

带来什么：经验规则——抽取/分类 8B–30B 激活通常够；仓库级编码和多跳研报不够。小模型许可证往往更好用（Apache / MIT），但 Llama 蒸馏要遵守 Llama 协议。

### MTP：模型自己当草稿模型

多 token 预测（Multi-Token Prediction, MTP）：训练时一次预测未来若干 token；推理时把 MTP 模块当投机解码的草稿头。

DeepSeek-V3 起把 MTP 做进主干。官方注：HF 上 V3 体积 685B = 671B 主模型 + 14B MTP。[V4 config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) `num_nextn_predict_layers: 1`。[Hy4](https://huggingface.co/tencent/Hy4-preview) 写明 **1 层原生 MTP，10B 总 / 0.7B 激活**。GLM-4.5/5 同样带 MTP，vLLM 用 `--speculative-config.method mtp`。

投机解码（speculative decoding）：小草稿先猜 n 个 token，大模型一次验证。对了就「跳步」，错了回退。MTP 把草稿内置，省掉第二套模型。接受率高时，decode 吞吐可以接近「一次验多个」；接受率低时，等于白做草稿前向，延迟可能更差。编码、补全类任务通常比开放写作更划算。

做了什么：decode 从「一步一 token」变成「一步可能接受多个」。

为什么：生成受限于逐步采样，不在矩阵算力。

带来什么：Hy4 官方配方 `num_speculative_tokens: 3`。接受率随任务变，编码通常高于开放写作。没有 MTP 内核就退回普通逐步解码，功能仍在，只是慢。

### 前缀缓存与分离式 prefill/decode：Mooncake

Prefill：把整段提示一次算成 KV。Decode：每次只吃一个新 token，反复读 KV。两者的算力/显存形状不同，绑在同一张卡会互相拖死。

[Mooncake](https://kvcache-ai.github.io/Mooncake/) 是月之暗面的 KV 中心架构：prefill 集群与 decode 集群分开，CPU/DRAM/SSD 组成解耦 KV 池。论文 [arXiv:2407.00079](https://arxiv.org/html/2407.00079v1) 称真实负载下 Kimi 可多处理 75% 请求。Transfer Engine 2024-11 开源，Mooncake Store 2025-03 开源。

前缀缓存（prefix cache）：相同系统提示、相同仓库上下文，KV 直接复用。vLLM × Mooncake Store 博客（2026-05-06）在 Codex 轨迹上称命中率从 1.7% 升到 **92.2%**，吞吐 3.8×。这是 vLLM 公开实验，**不是** Kimi 生产集群的官方百分比。K3 还要把 KDA 固定状态和 MLA KV 存在同一套分页池里，否则前缀命中会残缺。

做了什么：别把「已经算过的提示」再算一遍；别让 1M prefill 堵住短 decode。

为什么：Agent 多轮里，上下文 95% 以上可能重复。账单差一个数量级。

带来什么：真实单价 = 官方 token 价 ×（1 − 有效缓存命中）× 思考开关。只看模型标价会算错。

## 关键数字表

同一模型、不同精度的**权重显存估算**（只计参数，不含 KV、激活、碎片；batch=1）。公式：总参 × 每参数字节。标为估算。

| 精度 | 每参数 | Mixtral 46.7B | V3 671B | V4-Pro 1.6T | K3 2.8T |
| --- | --- | --- | --- | --- | --- |
| BF16 | 2 B | 约 94 GB | 约 1.34 TB | 约 3.2 TB | 约 5.6 TB |
| FP8 | 1 B | 约 47 GB | 约 0.67 TB | 约 1.6 TB | 约 2.8 TB |
| 专家 FP4 + 其余 FP8 | 混合 | 视专家占比 | V3 非官方默认 | 官方采用；精确 GB **未核实** | K3 官方 MXFP4 专家；精确 GB **未核实** |

对照激活：V4-Flash 13B、V4-Pro 49B、K3 104B。算力按激活走，仓库按总参走。Hy4 MTP 额外 10B/0.7B，相对 770B 主干可忽略存储、不可忽略 decode 加速。

| 技术 | 代表 | 日期 | 许可证 |
| --- | --- | --- | --- |
| FP8 权重 | DeepSeek-V3、GLM-4.5-FP8、Hy4-FP8 | 2024–2026 | 随模型 |
| FP4 专家 | DeepSeek-V4 Instruct | 2026-04 Preview | MIT |
| MXFP4 QAT | Kimi K3 | 2026-07 | Kimi K3 License |
| MTP 14B | DeepSeek-V3 | 2024-12 | DeepSeek Model License |
| MTP 10B/0.7B | Hy4 preview | 2026-08-28 | Apache 2.0 |
| R1-Distill | 1.5B–70B Dense | 2025-01-20 | 随 Qwen/Llama 基座 |
| Gemma 3 | 1B–27B | 2025-03-12 | Gemma Terms of Use |
| Mooncake Store | 开源 KV 池 | 2025-03-07 | 见仓库 |

## 和别人比

- DeepSeek：架构降 KV + 专家 FP4，MIT 权重，推理栈相对公开。
- Kimi：MXFP4 QAT + Mooncake 分离式 serving，缓存命中决定 K3 API 是否划算。
- Qwen：用小尺寸 Dense/小 MoE 覆盖专有云，旗舰走云和 2.4T 自定义许可。
- 混元 Hy4：Apache 2.0 + 内置 MTP，许可证和投机解码都对工程友好。
- 闭源同样用量化与投机解码，但不给权重；开源的差异在「能否把上述栈搬进自有机房」。

## 工程上怎么用

- 能上云且可脱敏：API + 前缀缓存。自建 2T 级只为数据主权。
- 专有云第一层：Qwen 8B–32B 或 R1-Distill，FP8/INT4。第二层：V4-Flash 或 GLM-4.5-Air。
- 启用 MTP 时核对引擎版本（vLLM/SGLang 的 hy4 / deepseek / glm 配方），错误配置会静默退化成逐步解码。
- 多轮 Agent 必开前缀缓存；系统提示和仓库树放在缓存友好的前缀位置，不要每轮重排。
- 量化后做自己的抽检集。不要假设 FP4 专家与 BF16 逐 token 一致。

## 来源

- [DeepSeek-V3 GitHub（含 MTP 14B 说明）](https://github.com/deepseek-ai/DeepSeek-V3)
- [DeepSeek-V4-Pro 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
- [Kimi K3 模型卡](https://huggingface.co/moonshotai/Kimi-K3)
- [Kimi K3 论文 QAT 节](https://arxiv.org/html/2607.24653v1)
- [Hy4-preview 模型卡](https://huggingface.co/tencent/Hy4-preview)
- [DeepSeek-R1 Distill 表](https://github.com/deepseek-ai/DeepSeek-R1/)
- [Qwen3 博客](https://qwenlm.github.io/blog/qwen3/)
- [Gemma 3 开发者博文（2025-03-12）](https://developers.googleblog.com/introducing-gemma3/)
- [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
- [Mooncake 文档](https://kvcache-ai.github.io/Mooncake/)
- [Mooncake 论文 arXiv:2407.00079](https://arxiv.org/html/2407.00079v1)
- [vLLM × Mooncake Store（2026-05-06）](https://vllm.ai/blog/2026-05-06-mooncake-store)
- [GLM-4.5 Hugging Face](https://huggingface.co/zai-org/GLM-4.5)
