# <模型名>（<HF org/repo>）

注明具体模型变体、发布时间和原始来源。选一项影响实际部署的架构差异，说明它怎样改变计算量、缓存或硬件需求。正文中分别标注官方值与估算值。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [org/repo](https://huggingface.co/org/repo) |
| 变体 | Base / Instruct / FP8 / GGUF … |
| 许可证 | [具体名字](https://huggingface.co/org/repo/blob/main/LICENSE) |
| 发布日期 | YYYY-MM-DD |
| `model_type` | config.json 里的值 |
| 推理依赖 | transformers ≥ x.y / vLLM ≥ / SGLang / 自定义代码（`trust_remote_code`） |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> L["N 层 Transformer 块"]
    subgraph BLOCK["每层"]
        ATT["注意力"] --> FFN["MoE / FFN"]
    end
    L --> NORM["最终归一化"] --> HEAD["输出头"]
```

一段话说明层是怎么排的：哪些层是稀疏/线性注意力，哪些是全注意力；MoE 从第几层开始；有没有 MTP 层、视觉编码器、投影层。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | | |
| 隐藏维 | `hidden_size` | | |
| 注意力头 | `num_attention_heads` | | |
| KV 头 | `num_key_value_heads` | | GQA 时比注意力头少 |
| 注意力类型 | | MLA / GQA / KDA / DSA … | |
| 专家数 | `n_routed_experts` 等 | | |
| 每 token 激活专家 | `num_experts_per_tok` | | |
| 共享专家 | `n_shared_experts` | | |
| 专家中间维 | `moe_intermediate_size` | | |
| 稠密 FFN 中间维 | `intermediate_size` | | |
| 词表 | `vocab_size` | | |
| 上下文 | `max_position_embeddings` | | 原生 / 扩展 |
| 位置编码 | `rope_theta` / `rope_scaling` | | |
| 激活函数 | `hidden_act` | | |
| 归一化 | | RMSNorm … | |
| 精度 | `torch_dtype` / `quantization_config` | | |

## 参数量拆分

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | | 官方 / 估算 |
| 每 token 激活 | | |
| 输入嵌入 | | 估算：`vocab_size × hidden_size` |
| 输出头（共享 / 不共享） | | 共享为 0；不共享再计一份 `vocab × hidden` |
| 单层注意力 | | 估算公式 |
| 单个专家 | | 估算：`3 × hidden_size × moe_intermediate_size` |
| 全部专家 | | |
| 视觉编码器 | | |
| MTP 层 | | |

估算值标「估算」，写公式；与官方数字对不上时保留两者。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | |
| 总体积 | |
| 精度变体 | BF16 / FP8 / FP4 / MXFP4 / GGUF |
| 加载显存（估算） | 权重体积 + KV cache，说明前提 |

## 技术细节

3–6 条这个模型独有的东西：训练优化器、量化感知训练、注意力残差、路由平衡策略、tokenizer 特点等。每条给来源。

## 和同类比

2–4 条，与文档集里同档模型比。

## 来源

- [config.json](https://huggingface.co/org/repo/blob/main/config.json)
- [模型卡 README](https://huggingface.co/org/repo)
- [技术报告 / 论文](https://arxiv.org/abs/xxxx.xxxxx)
