# Qwen4-35B-A3B：混合注意力与额外权重

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的[首批权重提交](https://huggingface.co/Qwen/Qwen4-35B-A3B/commits/main)在 2026-12-03，采用 [Apache 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)。[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md) 把 35B 主体、约 20B 的 N-gram 嵌入和约 2B 的多 token 预测模块（MTP）分开计数。单个 token 激活约 3B 主体参数，但部署完整 BF16 权重需要容纳约 113.6 GB 的 33 个分片。

## 40 层中的两种历史表示

每四层为一组，前三层用门控增量网络（Gated DeltaNet）将历史压进可更新的状态矩阵。第四层用 Qwen 稀疏注意力（QSA）按块找回历史位置。两类层后面都有混合专家网络（MoE）。

```mermaid
flowchart LR
    X[输入] --> G[三层 Gated DeltaNet 与 MoE]
    G --> Q[一层 QSA 与 MoE]
    Q --> Y[下一组]
    G <--> S[递推状态与短卷积]
    Q --> I[按块选历史位置]
    I --> H[读取所选 KV]
    H --> Q
```

[配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) 的 `layer_types` 将 QSA 所在槽位记作 `full_attention`。计算读取量还必须结合索引器和模型卡：4 个查询头共享 1 个索引键头，每 4 个位置组成一个块，预算为 512 块，即 2048 个位置。下一轮查询可能取到另一组位置，仍需保留可寻址的历史。

| 项 | `text_config` 字段 | 值 | 对应计算 |
|---|---|---|---|
| 层数 | `num_hidden_layers` | 40 | 30 层递推，10 层稀疏读取 |
| 隐藏维 | `hidden_size` | 2048 | `248320 × 2048`，普通词嵌入约 0.509B，输出头另计 |
| 上下文 | `max_position_embeddings` | 1048576 | 模型配置上限 |
| QSA | `num_attention_heads`、`num_key_value_heads`、`head_dim` | 16、2、256 | 索引头维度另为 128 |
| 递推层 | `linear_num_key_heads`、`linear_num_value_heads` | 16、32 | K、V 头维均为 128 |
| 路由 | `num_experts`、`num_experts_per_tok` | 256 选 8 | 另有 1 个共享专家，专家中间维 512 |

## 128K 时缓存多大

按单序列、BF16 键值、每块一个 BF16 索引键估算：

```text
主 KV：10 × 2 份 K/V × 2 头 × 256 维 × 2 字节 = 20480 B/token
索引键：10 × 128 维 × 2 字节 / 4 = 640 B/token
128K 合计：21120 × 131072 ≈ 2.768 GB
```

递推矩阵按 FP32 计，`30 × 32 × 128 × 128 × 4` 约为 62.9 MB。再按估算器的短卷积缓冲假设，固定状态约 65.9 MB。序列增加一倍时，历史缓存近似翻倍，固定状态只随并发序列数增加。测量不同长度下的显存增量，能将这两项与常驻权重分开。

## N-gram 嵌入为何影响容量

`ple_layer_ids=[2]` 指定注入位置，模型卡说明这里使用二元与三元词组。查表只读取本次命中的行，但整张表都要有存储位置。仅按 35B 乘两字节会得到 70 GB，比完整分片少约 43.6 GB。若把部分表放到主机内存，应另外测试传输和查表延迟。官方提供 [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) 与 [SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) 的部署入口。
