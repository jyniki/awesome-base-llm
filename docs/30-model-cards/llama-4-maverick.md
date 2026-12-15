# Llama 4 Maverick（meta-llama/Llama-4-Maverick-17B-128E-Instruct）

Llama 4 Maverick 的总参数约 400B，每个 token 激活约 17B。48 层文本骨干交替使用稠密前馈网络与混合专家层。每个混合专家层从 128 个路由专家中选择 1 个，并计算共享专家的输出。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [meta-llama/Llama-4-Maverick-17B-128E-Instruct](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)（gated，用户授权后下载 config；无 token 时 raw 仍 401） |
| 变体 | Instruct BF16：本仓；官方还发 FP8。同 herd 有 Scout / Behemoth（Behemoth 无公开权重） |
| 许可证 | [Llama 4 Community License](https://www.llama.com/llama4/license/)（生效 2025-04-05；7 亿月活、Built with Llama、衍生模型冠名） |
| 发布日期 | 2025-04-05 |
| `model_type` | `llama4`（文本子配置 `llama4_text`） |
| 推理依赖 | 官方卡：transformers ≥ 4.51.0，`Llama4ForConditionalGeneration`，无 `trust_remote_code`。vLLM / SGLang 有 Llama 4 架构实现，最低版本本卡未写。config 来自官方 `meta-llama/Llama-4-Maverick-17B-128E-Instruct` 仓（gated，用户授权后下载；`data/raw/llama-4-maverick/config.mirror.unsloth.json` 保留镜像版供对照）；参数与许可证仍引 Meta |

## 模块结构

```mermaid
flowchart TB
    IMG["图像"] --> VIT["视觉编码器 34 层"]
    VIT --> PROJ["多模态投影"]
    TOK["文本 token"] --> EMB["词嵌入"]
    PROJ --> FUSE["早期融合进骨干"]
    EMB --> FUSE
    FUSE --> L["48 层 稠密与 MoE 交替"]
    subgraph BLOCK["层排布"]
        DENSE["偶数层 稠密 SwiGLU"]
        MOE["奇数层 128 专家选 1 加共享专家"]
        NOPE["每 4 层里 1 层 NoPE"]
    end
    L --> NORM["最终 RMSNorm"] --> HEAD["输出头"]
```

早期融合（early fusion，白话：图和文从第一层起走同一条骨干，不是后挂视觉头）。`text_config.interleave_moe_layer_step=2`，`moe_layers` 为 1,3,…,47，共 24 层 MoE、24 层稠密 FFN。MoE 层：128 个路由专家每次选 1 个，外加 1 个共享专家（config 无 `n_shared_experts` 字段，Meta 博客与 transformers `Llama4TextMoe` 写死 `shared_expert`）。`no_rope_layers` 每 4 项一个 `0`，即第 3,7,…,47 层去掉位置编码（NoPE，白话：这层不看「字在第几位」）。其余层用 RoPE。视觉编码器 34 层，投影后再进文本骨干。无 MTP 层。

## 关键超参（引 config.json 字段名）

config 来自官方 `meta-llama/Llama-4-Maverick-17B-128E-Instruct` 仓（gated，用户授权后下载；`data/raw/llama-4-maverick/config.mirror.unsloth.json` 保留镜像版供对照）。无 token 时 raw 仍 401。嵌套字段写 `text_config.xxx` / `vision_config.xxx`。

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 48 | 文本骨干 |
| 隐藏维 | `text_config.hidden_size` | 5120 | 每层通道 |
| 注意力头 | `text_config.num_attention_heads` | 40 | 查询头 |
| KV 头 | `text_config.num_key_value_heads` | 8 | GQA |
| 头维 | `text_config.head_dim` | 128 | 单头宽度 |
| 注意力类型 | `text_config.no_rope_layers` / `attn_temperature_tuning` | 每 4 层 1 个 NoPE；温度为 true | iRoPE：交错 RoPE/NoPE，推理时缩放注意力温度 |
| 分块注意力 | `text_config.attention_chunk_size` | 8192 | 局部块大小 |
| 专家数 | `text_config.num_local_experts` | 128 | 每层路由专家 |
| 每 token 激活专家 | `text_config.num_experts_per_tok` | 1 | 另加共享专家 |
| 共享专家 | 无独立字段 | 架构固定 1 | 见 Meta 博客与 `Llama4TextMoe` |
| MoE 层间隔 | `text_config.interleave_moe_layer_step` | 2 | 隔层 MoE |
| 专家中间维 | `text_config.intermediate_size` | 8192 | MoE 专家 SwiGLU |
| 稠密 FFN 中间维 | `text_config.intermediate_size_mlp` | 16384 | 偶数层稠密 FFN |
| 词表 | `text_config.vocab_size` | 202048 | 未绑嵌入与输出头 |
| 上下文 | `text_config.max_position_embeddings` | 1048576 | 官方 1M |
| 位置编码 | `text_config.rope_theta` / `rope_scaling` | 500000.0 / `null` | 本仓未再套 YaRN |
| QK 归一化 | `text_config.use_qk_norm` | false | 与 Scout 不同 |
| 激活函数 | `text_config.hidden_act` | `silu` | SwiGLU |
| 归一化 | `text_config.rms_norm_eps` | 1e-05 | RMSNorm |
| 视觉层数 / 宽 | `vision_config.num_hidden_layers` / `hidden_size` | 34 / 1408 | 基于 MetaCLIP 的编码器 |
| 视觉 patch | `vision_config.patch_size` / `image_size` | 14 / 336 | 图像切块 |
| 精度 | `torch_dtype` | `bfloat16` | 本仓 BF16 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 400B | 官方模型卡 / [Llama 4 herd 博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) |
| 每 token 激活 | 17B | 官方；含共享专家 + 1 个路由专家 + 注意力与嵌入口径未拆 |
| 输入嵌入 | 1.034B | 估算：`202048 × 5120`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 1.034B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.0629B | 估算：`hidden×(heads+2×kv_heads)×head_dim + heads×head_dim×hidden` |
| 48 层注意力 | 3.02B | 估算：上式 × 48 |
| 单个路由专家 | 0.126B | 估算：`3 × 5120 × 8192` |
| 全部路由专家 | 387B | 估算：`24 × 128 × 3 × 5120 × 8192` |
| 共享专家 | 3.02B | 估算：`24 × 3 × 5120 × 8192` |
| 稠密 FFN | 6.04B | 估算：`24 × 3 × 5120 × 16384` |
| 视觉编码器 | 约 0.8B | 估算：34 层 ×（4×1408² + 2×1408×5632）；官方 400B 未单列 |

文本骨干估算约 401B（含路由器约 0.016B），与官方 400B 差约 1B，来自取整、归一化、视觉是否计入。官方 17B 激活未给模块表。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 55（官方 API，文件列表公开） |
| 总体积 | 803.2 GB |
| 精度变体 | 本仓 BF16；官方称另发 FP8，单机 H100 DGX host 可部署 |
| 加载显存（估算） | BF16 权重约 800 GB 级，需多机；官方称 FP8 可放进单台 H100 主机。另加 1M 上下文的 KV cache |

## 技术细节

1. 首次开源 MoE 的 Llama：奇数层 128 路由专家 top-1，每个 token 还走共享专家；偶数层改稠密 SwiGLU，为的是推理时少做专家通信。[Llama 4 herd 博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)；字段 `interleave_moe_layer_step`、`num_experts_per_tok`。
2. iRoPE（interleaved RoPE，白话：多数层仍用旋转位置编码，隔几层故意不用，推理时再拧注意力温度）：`no_rope_layers` 周期 4，`attn_temperature_tuning=true`，`floor_scale=8192`，`attn_scale=0.1`。[博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)；config `text_config`。
3. 原生多模态早期融合，视觉塔基于 MetaCLIP、与冻结 Llama 联训后再并进骨干；不是 Llama 3.2 那种后挂视觉头。[博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)；`architectures=Llama4ForConditionalGeneration`。
4. 从仍在训练的教师 Llama 4 Behemoth（288B 激活 / 约 2T 总）共蒸馏；Maverick 预训练约 22T token，知识截止 2024-08。[GitHub MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)。
5. 后训练流水线是轻量 SFT → 在线 RL → 轻量 DPO，并丢掉一半以上被判「太容易」的 SFT 数据，避免把 RL 探索空间掐死。[博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)。
6. 本仓 gated。无 token 时 raw 仍 401（`_status.json` 的 `config_json_raw_fetch`）。本文超参读自用户授权后下载的官方 `config.json`，并与 GitHub `llama-models` 模型卡交叉。镜像展开字段（`moe_layers` / `no_rope_layers` 等）见 `data/raw/llama-4-maverick/config.mirror.unsloth.json`。

## 和同类比

- 相对 Scout：同为 17B 激活、48 层、GQA 40/8；Maverick 128 专家且隔层稠密，上下文 1M；Scout 16 专家、层全是 MoE，规格 10M。
- 相对 Mixtral 8x7B：Mixtral 是 8 选 2 的纯文本 Apache MoE；Maverick 是 128 选 1 + 共享、早期融合视觉、社区许可。
- 相对 DeepSeek V3 级 MoE：两边都是大总参小激活；Maverick 激活更小（17B），许可更紧，且官方评测口径曾被社区质疑，独立复现标未核实。
- 相对 Muse Glimmer：Glimmer 是 2026 年 Apache 2.0 的 30B 稠密蒸馏小模型；Maverick 仍是 2025 年 Llama 开源旗舰终点。

## 来源

- [官方仓库（gated）](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)
- [config.json 官方仓（gated）](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct/blob/main/config.json)
- config.mirror.unsloth.json 镜像对照（`data/raw/llama-4-maverick/config.mirror.unsloth.json`）
- [The Llama 4 herd（Meta，2025-04-05）](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [llama-models MODEL_CARD.md](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Llama 4 Community License](https://www.llama.com/llama4/license/)
- [transformers Llama4 文档](https://huggingface.co/docs/transformers/model_doc/llama4)
- [transformers Llama4TextMoe](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/modeling_llama4.py)
