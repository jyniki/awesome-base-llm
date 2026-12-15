# Llama 4 Scout（meta-llama/Llama-4-Scout-17B-16E-Instruct）

Llama 4 Scout 与 Maverick 同为 48 层，但 Scout 的每层都使用混合专家。模型总参数约 109B，每个 token 激活约 17B。配置允许的位置上限为 10,485,760 个 token，具体任务在该长度下的准确率仍需实测。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [meta-llama/Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)（gated，用户授权后下载 config；无 token 时 raw 仍 401） |
| 变体 | Instruct BF16：本仓。官方称 Int4 动态量化可塞进单卡 H100 |
| 许可证 | [Llama 4 Community License](https://www.llama.com/llama4/license/) |
| 发布日期 | 2025-04-05 |
| `model_type` | `llama4` |
| 推理依赖 | 与 Maverick 相同：transformers ≥ 4.51.0，原生 `Llama4ForConditionalGeneration`，无 `trust_remote_code`。vLLM / SGLang 有 Llama 4 架构实现，最低版本本卡未写。config 来自官方 `meta-llama/Llama-4-Scout-17B-16E-Instruct` 仓（gated，用户授权后下载；`data/raw/llama-4-scout/config.mirror.unsloth.json` 保留镜像版供对照） |

## 模块结构

```mermaid
flowchart TB
    IMG["图像"] --> VIT["视觉编码器 34 层"]
    VIT --> PROJ["多模态投影"]
    TOK["文本 token"] --> EMB["词嵌入"]
    PROJ --> FUSE["早期融合进骨干"]
    EMB --> FUSE
    FUSE --> L["48 层全部 MoE"]
    subgraph BLOCK["每层"]
        ATT["GQA 注意力"] --> MOE["16 专家选 1 加共享专家"]
        NOPE["每 4 层里 1 层 NoPE"]
    end
    L --> NORM["最终 RMSNorm"] --> HEAD["输出头"]
```

`text_config.interleave_moe_layer_step=1`，`moe_layers` 为 0–47，**48 层全是 MoE**，没有 Maverick 那种隔层稠密 FFN。16 个路由专家每次选 1 个 + 共享专家（同样无独立字段）。`no_rope_layers` 与 Maverick 同周期：每 4 层 1 层 NoPE。视觉编码器规格与 Maverick 相同。

**10M 上下文写在哪个字段：** `text_config.max_position_embeddings = 10485760`（10 × 1024 × 1024）。`rope_scaling` 只是 Llama3 型 `factor=16`、`original_max_position_embeddings=8192`（对应 128K），拉到 10M 靠 iRoPE 的 NoPE 层和推理时注意力温度缩放，不是把 RoPE 因子乘到 10M。官方称预训练与后训练先按 256K 做，再扩到 10M；有效上下文按任务测，第三方系统复现标未核实。

## 关键超参（引 config.json 字段名）

config 来自官方 `meta-llama/Llama-4-Scout-17B-16E-Instruct` 仓（gated，用户授权后下载；`data/raw/llama-4-scout/config.mirror.unsloth.json` 保留镜像版供对照）。无 token 时 raw 仍 401。

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 48 | 全 MoE |
| 隐藏维 | `text_config.hidden_size` | 5120 | 与 Maverick 相同 |
| 注意力头 | `text_config.num_attention_heads` | 40 | 查询头 |
| KV 头 | `text_config.num_key_value_heads` | 8 | GQA |
| 头维 | `text_config.head_dim` | 128 | |
| 注意力类型 | `text_config.no_rope_layers` / `attn_temperature_tuning` | 周期 4 的 NoPE；true | iRoPE |
| 分块注意力 | `text_config.attention_chunk_size` | 8192 | |
| 专家数 | `text_config.num_local_experts` | 16 | 路由专家 |
| 每 token 激活专家 | `text_config.num_experts_per_tok` | 1 | 另加共享专家 |
| MoE 层间隔 | `text_config.interleave_moe_layer_step` | 1 | 每层都是 MoE |
| 专家中间维 | `text_config.intermediate_size` | 8192 | |
| 稠密 FFN 中间维 | `text_config.intermediate_size_mlp` | 16384 | 本仓无稠密 FFN 层，字段仍在 |
| 词表 | `text_config.vocab_size` | 202048 | |
| 上下文 | `text_config.max_position_embeddings` | **10485760** | 10M 规格写在这里 |
| 位置编码 | `text_config.rope_theta` / `rope_scaling` | 500000.0 / Llama3 `factor=16`，原长 8192 | 只覆盖到 128K 量级 |
| QK 归一化 | `text_config.use_qk_norm` | **true** | Maverick 为 false |
| 激活函数 | `text_config.hidden_act` | `silu` | |
| 归一化 | `text_config.rms_norm_eps` | 1e-05 | RMSNorm |
| 视觉 | `vision_config.num_hidden_layers` / `hidden_size` | 34 / 1408 | 与 Maverick 同构 |
| 精度 | `torch_dtype` | `bfloat16` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 109B | 官方模型卡 |
| 每 token 激活 | 17B | 官方 |
| 输入嵌入 | 1.034B | 估算：`202048 × 5120`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 1.034B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.0629B | 估算：与 Maverick 同公式 |
| 48 层注意力 | 3.02B | 估算 |
| 单个路由专家 | 0.126B | 估算：`3 × 5120 × 8192` |
| 全部路由专家 | 96.6B | 估算：`48 × 16 × 3 × 5120 × 8192` |
| 共享专家 | 6.04B | 估算：`48 × 3 × 5120 × 8192` |
| 视觉编码器 | 约 0.8B | 估算：同 Maverick 视觉塔 |

文本骨干估算约 108B，官方 109B，差约 1B。猜测：视觉塔、路由器、归一化是否计入官方口径。不要把 `intermediate_size_mlp` 再乘一遍——Scout 没有稠密 FFN 层。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 50（官方 API） |
| 总体积 | 217.3 GB |
| 精度变体 | 本仓 BF16；官方提供运行时 Int4 量化以塞进单卡 H100 |
| 加载显存（估算） | BF16 权重约 217 GB，远超单卡；Int4 后官方称单 H100。10M KV cache 会再占数量级更大的显存，不要按 10M 写 SLA |

## 技术细节

1. 10M 规格的配置字段是 `text_config.max_position_embeddings=10485760`，不是 `rope_scaling.factor`。RoPE 缩放只到 128K；更长靠 NoPE 交错层 + `attn_temperature_tuning`。[博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)；官方 config。`attn_temperature_tuning` 等展开字段见镜像对照。
2. 预训练与后训练先按 256K，再做长上下文扩展。官方展示过 10M 的针检索和代码 NLL，第三方按任务复现标未核实。[博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)。
3. 层全是 MoE（16 专家），没有 Maverick 的隔层稠密；QK 归一化打开（`use_qk_norm=true`）。官方 config 的 `interleave_moe_layer_step=1`；展开的 `moe_layers` 见镜像对照。
4. 预训练约 40T token（Maverick 约 22T），知识截止同为 2024-08。训练能耗官方称 Scout 5.0M GPU 小时。[GitHub MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)。
5. 官方强调图像 grounding（把用户话钉到图上的区域）；预训练最多 48 张图，后训练测到 8 张。[博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)。
6. gated 处理同 Maverick：无 token 时 401 保留在 `_status.json` 的 `config_json_raw_fetch`；config 来自官方仓（用户授权后下载）。

## 和同类比

- 相对 Maverick：同激活、同层数；Scout 更瘦（16 vs 128 专家）、更长规格上下文、QK Norm 打开。单卡故事靠 Int4，不是靠 BF16。
- 相对 Llama 3.1 405B：Scout 总参约四分之一、激活小一个数量级，但带原生视觉和 10M 规格；许可仍是社区协议。
- 相对 Mistral Large 3：Large 3 是 Apache、675B-A41B、256K；Scout 是社区许可、109B-A17B、10M 规格未核实有效长度。
- 相对 Muse Glimmer：Glimmer 上下文卡上写 131K、Apache、单机 24–32GB；Scout 要为 109B 总参备显存。

## 来源

- [官方仓库（gated）](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)
- [config.json 官方仓（gated）](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct/blob/main/config.json)
- config.mirror.unsloth.json 镜像对照（`data/raw/llama-4-scout/config.mirror.unsloth.json`）
- [The Llama 4 herd（Meta，2025-04-05）](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [llama-models MODEL_CARD.md](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Llama 4 Community License](https://www.llama.com/llama4/license/)
- [transformers Llama4 文档](https://huggingface.co/docs/transformers/model_doc/llama4)
