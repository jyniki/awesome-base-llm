# GLM-5.4：78 组层参数，106 次层计算

[zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) 的 MXFP8 [权重提交](https://huggingface.co/zai-org/GLM-5.4/commits/main)日期为 2026-12-23，采用 [GLM-5.4 License](https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE)。[官方型号表](https://github.com/zai-org/GLM-5) 把它和 [GLM-5.3](glm-5.3.md) 都列为 744B-A40B。两者的文本主干均有 78 层，但 5.4 会在中间段复用同一组参数再算一次。

完整计算图及缓存正确性验证见[循环深度与参数复用](../10-routes/loop-transformer.md)。

## 如何从配置还原计算图

[模型配置](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json) 把视觉模块和文本骨干分开。以下数字均取自 `text_config`。

| 项 | 字段 | 值 | 含义 |
|---|---|---|---|
| 层数 | `num_hidden_layers` | 78 | `26 + 28 + 24` 组参数 |
| 隐藏维 | `hidden_size` | 6144 | 词表 154880，单份嵌入约 0.952B |
| 上下文 | `max_position_embeddings` | 1048576 | 序列长度上限，与循环次数独立 |
| 中段 | `loop_layers`、`loop_cycles` | 28、2 | 前段和末段各执行一次 |
| 注意力 | `kv_lora_rank`、`qk_rope_head_dim` | 512、64 | 压缩 KV 与位置分量的维度 |
| 索引 | `indexer_types`、`index_topk` | 21 full、57 shared；2048 | full 指独立索引器，并非全注意力 |
| 前馈网络 | `first_k_dense_replace`、`n_routed_experts` | 3、256 | 前 3 层稠密，后续每次路由 8 个并加 1 个共享专家 |

若把前段、中段和末段分别记为 P、F 和 C，省略状态和归一化，计算顺序可写成 `C(F(F(P(x))))`。展开后是 `26 + 28 × 2 + 24 = 106` 次主干层调用，另有一个预测层配置。这个循环发生在一次模型前向计算内部，应用无需向模型发起第二次请求。

## 复用参数为何不能直接折算成显存或延迟

第二轮 F 收到的表示已经经过第一轮更新。即使投影矩阵相同，每个位置算出的键值与专家路由也可能不同。按 78 层直接预留可能漏掉额外状态，按 106 层全部保留又可能高估。一条 `loop_swa_window=128` 配置无法交代每轮保留哪些状态、保留多久。

容量表只列 MXFP8 权重的 282 个分片、合计约 780.2 GB。配置中的 `transformers_version` 描述生成配置的版本，不能据此认定最低兼容版本。部署时先按[官方支持列表](https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/README.md) 选用支持循环结构的实现，再分别检查：

1. 记录中段同一层两次调用的缓存槽和写入范围，确认哪些对象共享。
2. 固定批量、精度和输出长度，改变前缀长度，记录已用缓存块数，避开启动时整池显存预分配的干扰。
3. 分别比较预填充耗时和每步解码耗时。`106/78` 描述层调用数量之比，无法直接预测延迟比。
