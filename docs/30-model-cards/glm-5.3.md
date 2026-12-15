# GLM-5.3（zai-org/GLM-5.3）

GLM-5.3 的文本骨干有 78 层，前 3 层使用稠密前馈网络，后续使用混合专家。模型总参数约 744B，每个 token 激活约 40B。本卡对应 FP8 权重，长序列计算还需考虑 MLA 的压缩缓存与 DSA 索引的跨层复用。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| 变体 | 本仓库 FP8；[GLM-5.3-BF16](https://huggingface.co/zai-org/GLM-5.3-BF16) 同尺寸 BF16。[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) 是另一套 320B-A18B 基座，不要混 |
| 许可证 | [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)（不是 MIT） |
| 发布日期 | 2026-08-25（HF `createdAt`；[博客](https://z.ai/blog/glm-5.3) 2026-08-14） |
| `model_type` | `glm_moe_dsa` |
| 推理依赖 | 模型卡列 SGLang、vLLM、TokenSpeed、transformers（[glm_moe_dsa 文档](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/glm_moe_dsa.md)）、KTransformers、Unsloth。config `transformers_version` 为 5.15.0。加载示例未使用 `trust_remote_code` |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> DENSE["前 3 层 稠密 FFN 加 MLA-DSA"]
    DENSE --> MOE["后 75 层 MoE 加 MLA-DSA"]
    subgraph SHARE["IndexShare"]
        IDX["每 4 层共用一份索引器"]
        ATT["稀疏注意力读 topk 位置"]
        IDX --> ATT
    end
    MOE --> MTP["MTP 一层"]
    MTP --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头"]
```

`mlp_layer_types`：3 个 `dense` + 75 个 `sparse`，与 `first_k_dense_replace`=3 一致。注意力全层是潜在注意力（Multi-head Latent Attention，MLA，白话：把 KV 压进一条短向量再展开，省缓存）再叠加 DeepSeek 稀疏注意力（DeepSeek Sparse Attention，DSA，白话：先用索引器挑出最相关的位置，再只在这些位置上算注意力）。`indexer_types`：21 个 `full`、57 个 `shared`——前 3 层各有完整索引器，之后按 `index_topk_freq`=4 共用，即 IndexShare（索引共享，白话：几层合看同一份 top-k 目录，少算几遍索引）。`num_nextn_predict_layers`=1；量化排除列表里出现 `model.layers.78`，主栈是 0–77。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 78 | 另加 1 层 MTP |
| 隐藏维 | `hidden_size` | 6144 | |
| 注意力头 | `num_attention_heads` | 64 | MLA 展开后的头数 |
| KV 头 | `num_key_value_heads` | 64 | 与 Q 头相同；实际 KV 走低秩 |
| 注意力类型 | `model_type` / `kv_lora_rank` / `q_lora_rank` | MLA + DSA；KV LoRA 512，Q LoRA 2048 | `qk_nope_head_dim` 192 + `qk_rope_head_dim` 64 = `qk_head_dim` 256；`v_head_dim` 256 |
| 索引器 | `index_n_heads` / `index_head_dim` / `index_topk` | 32 / 128 / 2048 | 每层最多看 2048 个位置；indexer key 每 token 缓存 `index_head_dim`×1 B（FP8） |
| IndexShare | `index_topk_freq` / `indexer_types` | 4；21 full + 57 shared | `index_skip_topk_offset`=3 |
| 专家数 | `n_routed_experts` | 256 | |
| 每 token 激活专家 | `num_experts_per_tok` | 8 | |
| 共享专家 | `n_shared_experts` | 1 | |
| 专家中间维 | `moe_intermediate_size` | 2048 | |
| 稠密 FFN 中间维 | `intermediate_size` | 12288 | 只前 3 层 |
| 词表 | `vocab_size` | 154880 | |
| 上下文 | `max_position_embeddings` | 1048576 | 1M；与 5.2「扎实 1M」同一基座 |
| 位置编码 | `rope_parameters.rope_theta` / `rope_type` | 8000000 / `default` | `rope_interleave` true |
| 激活函数 | `hidden_act` | `silu` | |
| 归一化 | `rms_norm_eps` | 1e-05 | RMSNorm |
| 精度 | `dtype` / `quantization_config.quant_method` | `bfloat16` / `fp8` | `fmt` e4m3，块大小 128×128；大量 norm/gate 在 `modules_to_not_convert` |
| 路由 | `scoring_func` / `topk_method` / `routed_scaling_factor` | `sigmoid` / `noaux_tc` / 2.5 | 无辅助损失的 token-choice 路由 |
| 架构名 | `architectures` | `GlmMoeDsaForCausalLM` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 744B | 官方：[GLM-5 GitHub 表](https://github.com/zai-org/GLM-5) 与 [GLM-5 论文](https://arxiv.org/abs/2602.15763)。本模型卡未再写一遍，写「与 5.2 同一基座」 |
| 每 token 激活 | 40B | 同上，744B-A40B |
| 输入嵌入 | 0.952B | 估算：`154880 × 6144`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.952B | 估算：同宽，`tie_word_embeddings=false` |
| 单个专家 | 37.75M | 估算：`3 × 6144 × 2048` |
| 全部路由专家 | 725B | 估算：`75 × 256 × 37.75M` |
| 全部共享专家 | 2.83B | 估算：`75 × 1 × 37.75M` |
| 前 3 层稠密 FFN | 0.68B | 估算：`3 × 3 × 6144 × 12288` |
| 单层 MLA | 165M | 估算：`q_a` 6144×2048 + `q_b` 2048×64×256 + `kv_a` 6144×(512+64) + `kv_b` 512×64×(192+256) + `o` 64×256×6144。78 层约 12.9B |
| 视觉编码器 | 无 | 纯文本 |
| MTP 层 | ≈9.9B（估算，见 tools/estimate_mtp.py） | index 为 model.layers.78，含 eh_proj / enorm / hnorm 与一整层 MoE；按 MLA + 256+1 专家估算 |

估算把专家和 MLA 对上后落在 740B 量级，与官方 744B 一致。余下是索引器、门控、MTP。激活 40B 以官方为准。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 141 |
| 总体积 | 755.6 GB（FP8，`_status.json`） |
| 精度变体 | 本仓库 FP8；BF16 在 `zai-org/GLM-5.3-BF16`（282 分片、1506.7 GB，另仓） |
| 加载显存（估算） | FP8 权重约 756 GB，需多机。DSA 的 KV 按 `index_topk`=2048 稀疏取，1M 窗口不必存满所有层的全量 KV；具体显存仍取决于实现 |

## 技术细节

1. 与 GLM-5.2 同一基座，增益全部来自后训练。来源：[模型卡](https://huggingface.co/zai-org/GLM-5.3)、[GLM-5 GitHub](https://github.com/zai-org/GLM-5)。
2. IndexShare 在 5.2 引入：每四层稀疏注意力共用索引器，官方称 1M 上每 token FLOPs 降约 2.9×。来源：[GLM-5 GitHub](https://github.com/zai-org/GLM-5)、[IndexShare 论文](https://arxiv.org/abs/2603.12201)。
3. DSA 从 GLM-5 起接入。来源：[GLM-5 论文](https://arxiv.org/abs/2602.15763)。
4. `reasoning_effort` 为 `low` / `high` / `max`，默认 `max`。聊天场景需显式 `clear_thinking=true`。来源：模型卡。
5. 许可证：连续 12 个月集团收入超 100 亿美元且经营 MaaS，商用前须通过 Z.AI 安全审查。来源：[LICENSE](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)。
6. 预训练规模以 GLM-5 论文为准：28.5T token。5.3 未单列新的预训练 token 数。来源：GLM-5 论文 / GitHub。

## 并行工具返回的排列

模板将同一批工具返回的 ID 与原消息位置分别记录，区分大小写检查 ID 唯一性，按 ID 匹配后再按原调用顺序输出。若 ID 缺失、重复或无法对应到调用，则按收到的消息顺序处理。

旧版已有按调用顺序排列的路径。这次改动重写了匹配过程。兼容性检查可覆盖两次调用逆序返回、列表内多个结果、重复 ID 和未知 ID，分别比较模板输出。

2026 年 12 月 14 日依据官方提交 `ba32f8c19c` 的[chat_template.jinja](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/chat_template.jinja) 核对。

## 和同类比

- 相对 Qwen3.8：总参更小（744B vs 2.4T），激活 40B vs 95B。GLM 用 DSA 稀疏选位置，Qwen 用线性注意力；两边都打编码代理。
- 相对 GLM-5.3-Flash：Flash 是新基座、混合线性注意力、320B-A18B，不是本卡。
- 相对 gpt-oss-120b：gpt-oss Apache、单卡；GLM-5.3 是集群 MoE + 自定义许可。
- 早期 GLM-5 / 5.1 / 5.2 权重大多标 MIT。5.3 的 LICENSE 文件已经换成 GLM-5.3 License，不要沿用 MIT 结论。

## 来源

- [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)
- [模型卡 README](https://huggingface.co/zai-org/GLM-5.3)
- [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)
- [zai-org/GLM-5](https://github.com/zai-org/GLM-5)
- [GLM-5.3 博客](https://z.ai/blog/glm-5.3)
- [GLM-5 论文 arXiv:2602.15763](https://arxiv.org/abs/2602.15763)
- [IndexShare arXiv:2603.12201](https://arxiv.org/abs/2603.12201)
- [vLLM GLM-5.3 recipe](https://recipes.vllm.ai/zai-org/GLM-5.3)
