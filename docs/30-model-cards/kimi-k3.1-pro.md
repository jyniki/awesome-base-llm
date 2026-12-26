# Kimi K3.1 Pro：保留 69 层递推，改变 24 层历史读取

[moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) 于 [2026-11-02 首次提交权重](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/commits/main)，采用 [Kimi K3.1-Pro License](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE)。[官方模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/README.md) 给出 2.8T 总参数、104B 激活参数以及 401M 的 MoonViT-V2 视觉编码器。相比 [Kimi K3](kimi-k3.md)，长序列处理方式的变化集中在 24 层：门控多头潜在注意力（Gated MLA）改为门控稀疏注意力（Gated DSA）。

## 先找位置，再读取历史

```mermaid
flowchart TB
    X[当前表示] --> Q[索引查询]
    H[历史索引键] --> Q
    Q --> P[选择最多 2048 个位置]
    P --> V[读取对应历史潜向量]
    R[完整可寻址历史] --> V
    V --> O[门控注意力输出]
```

`linear_attn_config.full_attn_layers` 沿用了原来的字段名。将它与 [配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/config.json) 中的 `dsa_config.dsa_layers` 对照，可以看到相同的 24 个编号：4、8、12，依次到 92，最后还有 93。只读第一个字段会误判为全注意力。

| 项 | `text_config` 字段 | 值 | 含义 |
|---|---|---|---|
| 层数 | `num_hidden_layers` | 93 | 69 层 Kimi Delta Attention（KDA）和 24 层 Gated DSA |
| 隐藏维 | `hidden_size` | 7168 | 词表 163840，嵌入与输出头各约 1.174B |
| 上下文 | `max_position_embeddings` | 1048576 | 索引预算与可寻址长度不同 |
| 索引器 | `index_num_heads`、`index_head_dim`、`index_topk` | 32、128、2048 | 多个查询头共享历史索引键 |
| 路由 | `num_experts`、`num_experts_per_token` | 896 选 16 | 另有 2 个共享专家，路由专家输入宽度为 3584 |

## 为什么稀疏读取可能增加缓存

计算当前 token 时，模型只需对选出的位置做主注意力。下一步的查询会变化，不能永久丢弃本轮落选的历史。按保留完整历史的容量假设，索引本身会增加一份存储：

| 单序列 128K | 计算口径 | 估算容量 |
|---|---|---:|
| 潜向量与位置分量 | `24 × (512 + 64) × 2 × 131072` | 3.624 GB |
| FP8 索引键 | `24 × 128 × 131072` | 0.403 GB |
| KDA 状态 | FP32 递推矩阵与短卷积，独立于历史长度 | 0.461 GB |

前两项合计约 4.027 GB。这里沿用 MLA 预留位置分量的对照口径；若具体内核按 `mla_use_nope` 省略位置分量，需扣除对应部分。索引键精度、缩放元数据和页对齐也会影响实占。测量收益时要同时记录索引计算时间、所选历史的读取带宽和任务准确率。

官方仓库使用 MXFP4 权重、MXFP8 激活，96 个分片约 1561.3 GB。激活精度不能直接套给历史缓存。部署参数可参考 [SGLang](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3.1-Pro) 与 [vLLM](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro)。
