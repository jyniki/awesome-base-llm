# MiniMax-M3.1-Flash：全层稀疏注意力与推测解码

[MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) 的[首批权重提交](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/commits/main)日期为 2026-10-23，采用 [MiniMax Community License](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/LICENSE)。[模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/README.md) 披露约 428B 总参数、23B 激活参数，支持文本、图像和视频输入。

## 前三层到底是稠密还是稀疏

从 [MiniMax M3](minimax-m3.md) 升级到 M3.1 Flash，前三层的全注意力换成了稀疏注意力，但前三层的前馈网络仍是稠密的。一个设置决定当前 token 读取哪些历史位置，另一个决定它经过哪些前馈权重。两者在[配置](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/config.json) 中由不同的逐层数组控制。

```mermaid
flowchart LR
    T[当前表示] --> I[按块评分]
    I --> S[读取所选块和局部信息]
    S --> F{层编号}
    F -->|0 至 2| D[稠密前馈]
    F -->|3 至 59| M[4 个路由专家加共享专家]
```

| 项 | `text_config` 字段 | 值 | 含义 |
|---|---|---|---|
| 层数 | `num_hidden_layers` | 60 | `sparse_attention_freq` 全为 1，`moe_layer_freq` 前三项为 0 |
| 隐藏维 | `hidden_size` | 6144 | 词表 200064，输入嵌入约 1.229B |
| 上下文 | `max_position_embeddings` | 1048576 | 位置上限 |
| 主注意力 | `num_attention_heads`、`num_key_value_heads`、`head_dim` | 64、4、128 | 每 16 个查询头共享一组 KV |
| 选块 | `sparse_topk_blocks`、`sparse_block_size` | 16、128 | 单次选择预算 2048 个位置；另有局部块配置 |
| 路由 | `num_local_experts`、`num_experts_per_tok` | 128 选 4 | 另有共享专家，中间维 3072 |

## 选块读取量和历史存储量

主 KV 按 BF16 计算，每个历史位置占 `60 × 2 × 4 × 128 × 2 = 122880` 字节。单序列 128K 的主 KV 约 16.11 GB。若只统计每层本轮选中的 16 块，等效数据量约为 `122880 × 2048 = 0.252 GB`，不计局部块、索引与重叠。

下一步的查询可能选中其他块。若设备上只保留本轮命中的部分，服务端需要另一处保存历史，或在缺失时重算。因此 0.252 GB 不能作为独立部署的显存预算。

## 单独衡量 DSpark 的收益

该版本使用 DSpark 草稿头替代先前的预测方案。量化配置对专家使用 NVFP4，其他模块含 MXFP8；包含 `dspark/` 在内的 49 个权重分片共约 252.4 GB。测试时固定精度、批量和采样参数，分别启用与关闭草稿头。记录每次主模型验证后接受的 token 数、验证耗时和草稿耗时。若额外的草稿与验证成本超过省下的解码步骤，单步接受数增加也未必提高吞吐。
