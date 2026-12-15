# OLMo 3 32B（allenai/Olmo-3-1125-32B）

AI2 的 OLMo 3 32B 是稠密基座模型。预训练数据 Dolma 3 Mix 约含 5.50 万亿个 token，原生上下文长度为 65,536。模型交替使用局部和全局注意力，估算长会话缓存时需要分别计算两类层。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [allenai/Olmo-3-1125-32B](https://huggingface.co/allenai/Olmo-3-1125-32B)（Base；`gated: false`） |
| 变体 | Base 本仓；Think / Instruct 及 SFT、DPO、RLVR 检查点见模型卡表。同系列还有 7B |
| 许可证 | Apache 2.0（权重与代码；本仓无 LICENSE 文件，404）。Dolma 3 主体是 ODC-By，不是 Apache |
| 发布日期 | [2025-11-20，Ai2 发布 Olmo 3](https://allenai.org/blog/olmo3)。HF `createdAt` 2025-11-04 记录仓库创建日，12 月更新另发 3.1 检查点 |
| `model_type` | `olmo3` |
| 推理依赖 | 官方：transformers ≥ 4.57.0，`Olmo3ForCausalLM`，无 `auto_map`，无 `trust_remote_code`。vLLM / SGLang / llama.cpp 本卡未写 |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> L["64 层稠密 Transformer"]
    subgraph PAT["每 4 层"]
        SWA["3 层滑动窗口注意力"] --> FULL["1 层全注意力"]
    end
    L --> NORM["RMSNorm"] --> HEAD["输出头"]
```

标准稠密解码器，没有 MoE、没有视觉、没有 MTP。`layer_types` 长度 64：`sliding_attention` ×3 + `full_attention` ×1 重复 16 次，共 48 层滑动窗口 + 16 层全注意。滑动窗口 4096。位置编码 YaRN，从 8192 扩到 65536。GQA 40 查询头 / 8 KV 头。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 白话 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 64 | 与模型卡表一致 |
| 隐藏维 | `hidden_size` | 5120 | |
| 注意力头 | `num_attention_heads` | 40 | |
| KV 头 | `num_key_value_heads` | 8 | GQA |
| 注意力类型 | `layer_types` | 48 滑动 + 16 全注意 | 每 4 层一次全局 |
| 滑动窗口 | `sliding_window` | 4096 | 局部层 |
| 专家数 | 无 | 无 | 稠密 |
| 稠密 FFN 中间维 | `intermediate_size` | 27648 | SwiGLU |
| 词表 | `vocab_size` | 100278 | 未绑定 |
| 上下文 | `max_position_embeddings` | 65536 | 原生 65K |
| 位置编码 | `rope_theta` / `rope_scaling` | 500000 / YaRN `factor=8`，原长 8192 | `attention_factor≈1.208` |
| 激活函数 | `hidden_act` | `silu` | |
| 归一化 | `rms_norm_eps` | 1e-06 | RMSNorm |
| 精度 | `dtype` | `bfloat16` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 32B | 官方模型卡 |
| 每 token 激活 | 32B | 稠密 |
| 输入嵌入 | 0.513B | 估算：`100278 × 5120`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.513B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.0629B | 估算：GQA 40/8，`head_dim=128` |
| 64 层注意力 | 4.03B | 估算 |
| 单层 FFN | 0.425B | 估算：`3 × 5120 × 27648` |
| 全部 FFN | 27.18B | 估算 |
| 视觉 / 专家 / MTP | 无 | |

合计约 32.23B，与官方 32B 差约 0.23B，来自取整和归一化。模型卡表：训练 5.50T token。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 14 |
| 总体积 | 64.5 GB |
| 精度变体 | 本仓 BF16；中间 checkpoint 以 revision 名 `stage1-stepXXX` / `stage2-ingredientY-stepXXX` / `stage3-stepXXX` 提供 |
| 加载显存（估算） | BF16 权重约 65 GB，另计 KV、运行时和工作区。官方示例还提到 8bit bitsandbytes |

### 65K 上下文的 KV 要留多少显存

按 [官方配置](https://huggingface.co/allenai/Olmo-3-1125-32B/blob/main/config.json)（2026-12-14 核对），每层有 8 个 KV 头，每头 128 维。单条序列用 BF16，每层每个 token 的 K 和 V 共占 `2 × 8 × 128 × 2 = 4096` 字节。

| 引擎如何保存 KV | 缓存位置数（跨层求和） | 单条序列的 KV |
| --- | ---: | ---: |
| 16 层保存全长，48 层仅保留窗口 | `16 × 65536 + 48 × 4096` | 4.75 GiB |
| 64 层均按全长分配 | `64 × 65536` | 16 GiB |

选型时先确认推理引擎是否按层回收滑动窗口外的 KV。表中按满长单序列估算，尚未计入页对齐、预留块和并发。表内 GiB 按 2 的 30 次方字节计，权重文件的 GB 按十进制计。

## 技术细节

1. 设计目标是可复现，不是刷总参。权重、训练代码（OLMo-core）、评估、以及 Dolma 3 数据一起放。[模型卡](https://huggingface.co/allenai/Olmo-3-1125-32B)；[Olmo 3 博客](https://allenai.org/blog/olmo3)。
2. 预训练分阶段：stage1 主体、stage2 mid-training、stage3 长上下文。32B 在 100B mix 上有 2 个版本合并后再跑长上下文，终稿再合并 4 个 checkpoint。[模型卡](https://huggingface.co/allenai/Olmo-3-1125-32B)。
3. 数据：Dolma 3 Mix `dolma3_mix-5.5T-1125`，约 5.50T，覆盖预训练预算 94.83%+。数据许可主体 ODC-By，二次预训练先读数据集卡。[模型卡](https://huggingface.co/allenai/Olmo-3-1125-32B)；[数据集](https://huggingface.co/datasets/allenai/dolma3_mix-5.5T-1125)。
4. 注意力混排是滑动窗口 + 周期全注意，不是全层 65K 全注意。窗口 4096，全注意层承担长程。[config `layer_types`](https://huggingface.co/allenai/Olmo-3-1125-32B/blob/main/config.json)。
5. 日期截止 Dec 2024。英语学术与推理是设计中心，中文产品语料不是目标。[模型卡 Model Description](https://huggingface.co/allenai/Olmo-3-1125-32B)。
6. 后训练线 Think / Instruct 走 SFT → DPO → RLVR，检查点全部可下。本仓是 Base。[模型卡表](https://huggingface.co/allenai/Olmo-3-1125-32B)。

## 和同类比

- 相对 Llama 3.3 70B：OLMo 更小，但训练过程可审计；Llama 无预训练 dump、社区许可。
- 相对 Nemotron 3 Nano：两边都谈开放数据；OLMo 是完整 Dolma + 中间 ckpt，Nemotron 是「有权再分发的子集」+ 混合 MoE。
- 相对 Phi-4：Phi 合成数据、配方级论文、无完整 dump；OLMo 把 mix 和代码一并公开。
- 相对 gpt-oss：gpt-oss 是一次性 Apache 权重；OLMo 是持续可复现谱系。

## 来源

- [config.json](https://huggingface.co/allenai/Olmo-3-1125-32B/blob/main/config.json)
- [模型卡 README](https://huggingface.co/allenai/Olmo-3-1125-32B)
- [Olmo 3 博客](https://allenai.org/blog/olmo3)
- [论文页](https://allenai.org/papers/olmo3)
- [Dolma 3 Mix 5.5T](https://huggingface.co/datasets/allenai/dolma3_mix-5.5T-1125)
- [OLMo-core](https://github.com/allenai/OLMo-core)
