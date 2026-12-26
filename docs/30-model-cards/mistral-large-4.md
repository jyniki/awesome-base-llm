# Mistral Large 4：量化权重、共享 KV 与索引复用

本卡分析 [mistralai/Mistral-Large-4-1T-A52B-NVFP4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4)，[权重于 2026-10-29 发布](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/commits/main)。[Mistral Ecosystem Open-Weight License](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/blob/main/LICENSE) 对经营模型即服务业务有单独许可要求，不能沿用 [Large 3](mistral-large-3.md) 的授权结论。

[原始模型卡](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) 给出的总参数约为 1T。不含嵌入和输出层时，每个 token 激活约 49B，计入后约为 52B。输入和输出各有 `204800 × 6144 ≈ 1.258B` 个参数，不共享权重。比较不同模型的激活规模时，需要先确认这两项是否纳入。

## 两种复用关系

该仓库使用 [params.json](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/blob/b8897f6fc5e86fadd6ebd0bddf08fe99591790db/params.json)。`kv_sharing.source_layers_str` 记录每层读取哪组历史 KV，`dsa.sharing` 则指定哪些层需要独立计算稀疏索引。前者控制持久化多少组表示，后者影响筛选候选位置的工作量。

```mermaid
flowchart TB
    A[第 35 层 KV] --> B[第 39 层]
    A --> C[第 43 层]
    A --> D[后续每隔四层直至第 71 层]
    E[其他层独立 KV] --> F[各自对应的层]
```

层号从 0 开始。39、43、47，依此到 71，共 9 层指向第 35 层，因此 72 层只需 63 组独立 KV。索引配置另有 44 个 `full` 与 28 个 `shared`。把 44 当成 KV 组数会低估历史存储；把它当成全注意力层数也不成立。

| 项 | 原始字段 | 值 | 含义 |
|---|---|---|---|
| 层数 | `n_layers` | 72 | 首层稠密前馈，随后 71 层 MoE |
| 隐藏维 | `dim` | 6144 | 另有 30 层视觉编码器 |
| 上下文 | `max_position_embeddings` | 1048576 | 原始配置上限 |
| 潜在注意力 | `kv_lora_rank`、`qk_rope_head_dim` | 512、64 | 不能按 64 个展开头分别存储来计算 |
| 稀疏索引 | `dsa.topk`、`dsa.head_dim` | 2048、128 | 筛选历史位置 |
| 专家 | `moe.num_experts`、`moe.num_experts_per_tok` | 128 选 4 | 另有 1 个共享专家 |

## 如何估算容量

主 KV 统一按 BF16 预留，每组计入 64 维位置分量；独立索引键按 FP8 估算。单序列每个位置约 `63 × (512 + 64) × 2 + 44 × 128 = 78208` 字节，128K 约 10.25 GB。实际部署还要检查 `dsa.fp8_kv_cache`、无位置编码层以及量化缩放的处理方式，这个对照值不代表原生内核实测。

[量化版本说明](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/blob/b8897f6fc5e86fadd6ebd0bddf08fe99591790db/README.md) 指出，专家用 NVFP4，线性层含 FP8。32 片共约 610.0 GB，高于按 1T 全部乘半字节得到的 500 GB。官方将此版本定位于 Blackwell GPU；容量表里的 H100、H200 数量只表示等值显存，不能证明相应设备支持目标内核。
