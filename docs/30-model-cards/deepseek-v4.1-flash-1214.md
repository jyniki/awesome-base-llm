# DeepSeek-V4.1-Flash-1214：跨层共享长序列缓存

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) 于 [2026-12-14 发布权重](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/commits/main)，采用 [MIT 许可](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/LICENSE)。[系列模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 给出的骨干参数为 552B，另有约 196B 的 Engram 条件记忆。预填充每个 token 激活约 8B，解码约 16B。两种开销不同，原因在于解码器读取历史的方式。

## 解码器从哪里读取历史

普通自回归模型在预填充时需要逐层计算历史输入，才能得到各层的键和值。这里的因果编码器和解码器各有 20 层。解码器直接从编码器末层的表示生成全局 KV，无需为了建立长程缓存而让完整前缀通过每一层解码器。局部滑窗仍需要自己的状态；切换到解码时，模型通过有界重放补齐缺失的近邻信息。

```mermaid
flowchart TB
    T[输入前缀] --> E[20 层因果编码器]
    E --> G[投影解码器全局 KV]
    E --> W[重放近端片段]
    W --> L[逐层局部窗口]
    G --> D[20 层解码器]
    L --> D
    D --> O[下一个 token]
```

[1214 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) 的 `text_config` 将三个决策分开：哪些层写全局缓存、哪些层重新选位置、哪些层直接沿用选出的下标。

| 项 | 原始字段 | 值 | 读法 |
|---|---|---|---|
| 层数 | `num_hidden_layers` | 40 | 另有 3 个预测层配置槽 |
| 隐藏维 | `hidden_size` | 5120 | 词表 129280，输入嵌入约 0.662B |
| 上下文 | `max_position_embeddings` | 1048576 | 每层另有 128 token 局部窗口 |
| 全局 KV 来源 | `kv_source_layer_ids` | 2、8、14、20 | 从 0 编号，压缩比分别为 2、2、2、1 |
| 索引计算层 | `index_source_layer_ids` | 8 层 | 后四层 24、28、32、36 重算位置，复用已有键 |
| 候选与精排 | `candidate_topk_blocks`、`candidate_block_size`、`index_topk` | 2048、8、512 | 深层在至多 16384 个候选位置中筛选 |
| 专家 | `n_routed_experts`、`num_experts_per_tok` | 384 选 6 | 另有 1 个共享专家 |

## 缓存按写入者计算

[参考推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py) 中，只有 `is_kv_source` 层持有全局潜向量，索引器的 `owns_k` 也由这组层决定。重新计算查询与历史位置的相关性无需复制历史键。沿用 [V4 Flash](deepseek-v4-flash.md) 的逐层压缩公式会重复计数。

以单序列 131072 token 为例，将主向量、索引键和近端窗口都折成 BF16。全局来源的等效份数为 `3/2 + 1 = 2.5`，每个位置保存 512 维潜向量和 128 维索引键。窗口只保留最近 128 个位置。

```text
全局缓存 = 2.5 × (512 + 128) × 2 = 3200 B/token
滑窗摊销 = 40 × 128 × 512 × 2 / 131072 = 40 B/token
主干合计 = 3240 × 131072 ≈ 0.425 GB
```

这是跨模型对照值。官方压缩实现还可把主 KV 量化成 FP4；实际分配需另计缩放因子、未完成的压缩组和推测解码状态。权重的 48 个分片共约 510.3 GB，专家 FP4、其余部分含 FP8，不能按 552B 全部乘半字节估算。

## 1214 版如何影响 Agent 延迟

[本版说明](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md) 报告，与 1017 版相比，总输出长度相近时，并行调用减少了工具往返。对独立调用，同轮等待时间接近最慢调用的耗时；有依赖的调用仍需分轮。复测时应固定工具延迟、执行器并发和任务集，分别记录首 token 延迟、生成耗时、工具等待和成功率。仅看解码速度无法归因任务加速。
