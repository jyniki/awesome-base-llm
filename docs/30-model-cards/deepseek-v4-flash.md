# DeepSeek-V4-Flash（deepseek-ai/DeepSeek-V4-Flash）

DeepSeek-V4-Flash 与 Pro 采用相同的 CSA 和 HCA 混合注意力。Flash 有 43 层、256 个路由专家，总参数 284B，每个 token 激活 13B。比较两档模型时，权重容量取决于总参数和存储精度，计算量还要看激活参数和上下文长度。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [deepseek-ai/DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) |
| 变体 | Instruct：本仓 FP4+FP8 混合；[Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) FP8 Mixed |
| 许可证 | [MIT](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/LICENSE) |
| 发布日期 | 2026-04-24 |
| `model_type` | `deepseek_v4` |
| 推理依赖 | config 写入 `transformers_version` 4.57.1；原生 `DeepseekV4ForCausalLM`，无 `auto_map`。vLLM ≥ 0.20、SGLang cookbook 支持。vLLM 示例常带 `--trust-remote-code` |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> HC["mHC 展开为 4 条残差流"]
    HC --> BOOT["第 0–1 层 滑动窗口注意力 + Hash-MoE"]
    BOOT --> FIRST["第 2 层 CSA + Hash-MoE"]
    FIRST --> MIX["第 3–42 层 HCA 与 CSA 交替 + Top-k MoE"]
    MIX --> NORM["mHC 收束加 RMSNorm"]
    NORM --> HEAD["输出头"]
    MIX --> MTP["MTP 层 滑动窗口注意力加 MoE"]
```

`compress_ratios` 有 44 项。按 `num_hidden_layers=43` 取前 43 项统计主干，层号从 0 开始。第 0、1 层取 `0`，只看近端窗口。第 2–42 层取 `4`、`128` 交替，分别对应 21 层压缩稀疏注意力（CSA）和 20 层重度压缩注意力（HCA）。末项 `0` 属于单独的多 token 预测（MTP）层。

主干合计 **2 层纯滑动窗口、21 层 CSA 和 20 层 HCA**。所有层都保留 128 个 token 的近端窗口。前 3 层采用 Hash-MoE，因此第 2 层已使用 CSA，仍由哈希决定专家。后续主干层改用 top-k 路由。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 43 | 主干；不含 MTP |
| MTP 层 | `num_nextn_predict_layers` | 1 | 投机解码 |
| 隐藏维 | `hidden_size` | 4096 | 比 Pro 的 7168 窄 |
| 注意力头 | `num_attention_heads` | 64 | Pro 是 128 |
| KV 头 | `num_key_value_heads` | 1 | 多查询注意力 |
| 头维 | `head_dim` | 512 | 与 Pro 相同 |
| 注意力类型 | `compress_ratios` | 2×`0` + 21×`4` + 20×`128` + 末项 `0` | 滑动窗口 / CSA / HCA / MTP |
| 查询低秩 | `q_lora_rank` | 1024 | Pro 是 1536 |
| 分组输出 | `o_groups` / `o_lora_rank` | 8 / 1024 | Pro 是 16 / 1024 |
| 索引器 | `index_n_heads` / `index_head_dim` / `index_topk` | 64 / 128 / 512 | CSA top-k 比 Pro 的 1024 更小；indexer key 每 token 缓存 `index_head_dim`×1 B（FP8） |
| 滑动窗口 | `sliding_window` | 128 | 近端分支 |
| Hash-MoE 层 | `num_hash_layers` | 3 | 前 3 层查表路由 |
| 专家数 | `n_routed_experts` | 256 | 每层路由专家 |
| 每 token 激活专家 | `num_experts_per_tok` | 6 | 另加 1 个共享 |
| 共享专家 | `n_shared_experts` | 1 | 每个 token 都走 |
| 专家中间维 | `moe_intermediate_size` | 2048 | Pro 是 3072 |
| 稠密 FFN 中间维 | 无此字段 | 无 | 全部 MoE |
| 词表 | `vocab_size` | 129280 | 与 Pro 相同 |
| 上下文 | `max_position_embeddings` | 1048576 | 原生 1M |
| 位置编码 | `rope_theta` / `rope_scaling` | 10000 / YaRN `factor=16`，原长 65536 | `compress_rope_theta=160000` |
| 激活函数 | `hidden_act` | `silu` | `swiglu_limit=10.0` |
| 归一化 | `rms_norm_eps` | 1e-06 | RMSNorm |
| 残差流 | `hc_mult` | 4 | mHC |
| 路由 | `scoring_func` / `routed_scaling_factor` / `topk_method` | `sqrtsoftplus` / 1.5 / `noaux_tc` | Pro 的 routed 缩放是 2.5 |
| 精度 | `expert_dtype` / `quantization_config` / `torch_dtype` | `fp4` / FP8 `e4m3` / `bfloat16` | 专家 FP4，其余多 FP8 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 284B | 官方模型卡（骨干口径） |
| HF 计参 | 290.9B | `api.json` `safetensors.total`，含 MTP |
| 每 token 激活 | 13B | 官方模型卡 |
| 输入嵌入 | 0.529B | 估算：`129280 × 4096`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.529B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 CSA | 0.126B | 估算：与 Pro 同公式，宽度按 Flash 字段 |
| 单层注意力 HCA | 0.111B | 估算：无索引器 |
| 单层滑动窗口注意力 | 0.107B | 估算：无压缩器 |
| 单个专家 | 0.0252B | 估算：`3 × 4096 × 2048` |
| 全部路由专家 | 277B | 估算：`43 × 256 × 3 × 4096 × 2048` |
| 共享专家 | 1.08B | 估算：`43 × 3 × 4096 × 2048` |
| 视觉编码器 | 无 | 纯文本 |
| MTP 层 | ≈6.53B（估算，见 tools/estimate_mtp.py） | index 末片 model-00046 整片为 mtp.0.*，按混合精度 0.55 B/参折算 |

骨干估算约 284.3B，对齐官方 284B。HF 290.9B 多出约 6.9B，与 MTP 分片估算 6.53B 同量级。这是 V3「671B 官方 / 685B 含 MTP」同一口径：官方 Flash 写骨干，仓库计参含 MTP。激活粗算「全部注意力 + 每层 7 个专家」约 13.2B，对齐 13B。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 46 |
| 总体积 | 159.6 GB |
| 精度变体 | 本仓 FP4+FP8 混合；[Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) FP8 Mixed |
| 加载显存（估算） | 至少约 160 GB 权重；另加 KV cache。1M 下官方称单 token FLOP / KV 约为 V3.2 的 10% / 7%，未给绝对 GB。SGLang 写单机 B200 TP=4 或 H100 TP=8 |

## 技术细节

1. 与 Pro 共用 CSA/HCA + mHC + Muon + Hash-MoE 设计；差异在宽度、层数、专家数，以及引导层用滑动窗口而不是 HCA。[config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)；[transformers 文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4) 默认值就是 Flash 档。
2. CSA 的 `index_topk=512`（Pro 为 1024），长上下文索引更省。[config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)。
3. `routed_scaling_factor=1.5`（Pro 为 2.5），专家输出缩放更小。[config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)。
4. 官方称 1M 下 Flash 单 token FLOP 约为 V3.2 的 10%、KV 约 7%；数字来自厂商。[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)、[论文](https://arxiv.org/abs/2606.19348)。
5. 同样三档思考模式。模型卡写 Flash-Max 加大思考预算后推理可接近 Pro，知识与最难 Agent 仍落后。[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)。
6. 预训练官方称 32T token；后训练同为分域 GRPO + 蒸馏。[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)；[DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)。

## 和同类比

- 相对 V4-Pro：同许可证、同 1M、同混排注意力；Flash 是默认推理引擎档，Pro 是知识/难推理档。
- 相对 MiniMax-M3：激活同量级（13B vs 约 23B），Flash 纯文本 MIT，M3 多模态且社区许可。
- 相对 Hy4：Hy4 激活 49B，更接近 Pro；Flash 更便宜。
- 相对 Kimi K3：K3 激活 104B，不是这个部署档位。

## 来源

- [官方 config.json，修订 60d8d707](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json)，2026-12-16 核对 `num_hidden_layers`、`num_nextn_predict_layers`、`compress_ratios` 与 `num_hash_layers`。
- [模型卡 README](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- [LICENSE](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/LICENSE)
- [技术报告 arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- [官方 Preview 新闻](https://www.deepseek.com/en/news/v4-preview/)
- [transformers DeepSeek-V4 文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
- [vLLM DeepSeek-V4 博客](https://vllm.ai/blog/2026-04-24-deepseek-v4)
- [SGLang DeepSeek-V4 cookbook](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4)
