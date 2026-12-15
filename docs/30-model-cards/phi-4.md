# Phi-4（microsoft/phi-4）

Phi-4 是微软的稠密解码器，标称参数量为 14B，原生上下文长度为 16,384 个 token。下表对应 `microsoft/phi-4`。核算部署资源时，应区分标称参数量和实际权重文件体积。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [microsoft/phi-4](https://huggingface.co/microsoft/phi-4)（`gated: false`） |
| 变体 | 本仓 14B Instruct 向聊天模型。同系列另有 mini / 多模态 / reasoning，不在本仓 |
| 许可证 | [MIT](https://huggingface.co/microsoft/phi-4/blob/main/LICENSE) |
| 发布日期 | 2024-12-12（训练 2024-10–2024-11） |
| `model_type` | `phi3`（`architectures`：`Phi3ForCausalLM`） |
| 推理依赖 | 原生 transformers `Phi3ForCausalLM`，config `transformers_version` 4.47.0，无 `auto_map`，无 `trust_remote_code`。模型卡只给 `transformers.pipeline` 示例；vLLM / SGLang / llama.cpp 本卡未写最低版本 |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> L["40 层稠密 Transformer"]
    subgraph BLOCK["每层"]
        ATT["GQA 注意力"] --> FFN["SwiGLU FFN"]
    end
    L --> NORM["RMSNorm"] --> HEAD["输出头"]
```

40 层全是稠密 Transformer，没有 MoE、没有滑动窗口（`sliding_window=null`）、没有视觉、没有 MTP。分组查询注意力 40/10。RoPE θ=250000，`rope_scaling=null`，上下文与 `original_max_position_embeddings` 同为 16384。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 白话 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 40 | |
| 隐藏维 | `hidden_size` | 5120 | |
| 注意力头 | `num_attention_heads` | 40 | `head_dim=128` |
| KV 头 | `num_key_value_heads` | 10 | GQA 4:1 |
| 注意力类型 | GQA；`sliding_window` | `null` | 全层全注意 |
| 专家数 | 无 | 无 | 稠密 |
| 稠密 FFN 中间维 | `intermediate_size` | 17920 | SwiGLU |
| 词表 | `vocab_size` | 100352 | 未绑定 |
| 上下文 | `max_position_embeddings` | 16384 | 与 `original_max_position_embeddings` 相同 |
| 位置编码 | `rope_theta` / `rope_scaling` | 250000 / `null` | 无额外缩放 |
| 激活函数 | `hidden_act` | `silu` | |
| 归一化 | `rms_norm_eps` | 1e-05 | RMSNorm |
| dropout | `attention_dropout` / `embd_pdrop` / `resid_pdrop` | 0.0 | 推理关掉 |
| 精度 | `torch_dtype` | `bfloat16` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 14B | 官方模型卡 |
| 每 token 激活 | 14B | 稠密 |
| 输入嵌入 | 0.514B | 估算：`100352 × 5120`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.514B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.0655B | 估算：GQA 40/10 |
| 40 层注意力 | 2.62B | 估算 |
| 单层 FFN | 0.275B | 估算：`3 × 5120 × 17920` |
| 全部 FFN | 11.01B | 估算 |
| 视觉 / 专家 / MTP | 无 | |

按上述模块相加约为 14.66B，乘以 BF16 的 2 字节得到约 29.32 GB，与分片体积相符。模型卡标称 14B，未提供逐模块计数。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 6 |
| 总体积 | 29.3 GB |
| 精度变体 | 本仓 BF16 |
| 加载显存（估算） | 权重约 29 GB + 16K KV。单卡 40–48GB 可跑 BF16；更小卡需量化（本卡未给官方量化仓） |

## 技术细节

1. 数据路线：过滤公共网页 + 新造「教科书」合成数据 + 购入教材与问答 + 高质量聊天 SFT。多语言约占 8%。官方称约 9.8T token。[模型卡](https://huggingface.co/microsoft/phi-4)；[技术报告](https://arxiv.org/pdf/2412.08905)。
2. 后训练：SFT + 迭代 DPO，安全对齐同一套。不是 RLVR 长思维链模型；reasoning 变体是后续另发。[模型卡 Safety](https://huggingface.co/microsoft/phi-4)。
3. 聊天模板用 `im_start` / `im_sep` / `im_end` 角色标记。模型卡强调用 chat 格式，不要裸补全。[模型卡 Usage](https://huggingface.co/microsoft/phi-4)。
4. `model_type` 仍是 `phi3`，架构类名 `Phi3ForCausalLM`。加载时按 Phi-3 族，不要找独立的 `phi4` modeling 文件。config。
5. 训练在 1920 张 H100-80G 上 21 天。静态权重，公开网页截止约 2024-06。[模型卡 Summary](https://huggingface.co/microsoft/phi-4)。
6. 16K 上下文。长合同、长仓库不适合本仓；要更长上下文看后续 mini / 其他变体，以当时卡为准。

## 和同类比

- 相对 Phi-3 medium：同为约 14B 稠密 MIT；Phi-4 数据与对齐更偏推理，MMLU / GPQA / MATH 官方自报高于 Phi-3 14B。
- 相对 Llama 3.1 8B / 70B：Phi-4 更小、许可更干净（MIT），开放域事实会过时，要配检索。
- 相对 OLMo 3 32B：Phi 不放预训练 dump；OLMo 可复现但中文不是目标。
- 相对 Muse Glimmer：Glimmer 是 2026 年多模态本地 Agent；Phi-4 是 2024 年末文本推理小模型。

## 来源

- [config.json](https://huggingface.co/microsoft/phi-4/blob/main/config.json)
- [模型卡 README](https://huggingface.co/microsoft/phi-4)
- [LICENSE](https://huggingface.co/microsoft/phi-4/blob/main/LICENSE)
- [Phi-4 Technical Report](https://arxiv.org/pdf/2412.08905)
- [One year of Phi（Azure，2025-05）](https://azure.microsoft.com/en-us/blog/one-year-of-phi-small-language-models-making-big-leaps-in-ai/)
