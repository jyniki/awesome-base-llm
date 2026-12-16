# DeepSeek-V4-Pro（deepseek-ai/DeepSeek-V4-Pro）

DeepSeek-V4-Pro 是 61 层的混合专家语言模型。总参数为 1.6T，每个 token 从 384 个路由专家中选择 6 个，激活参数约 49B。处理长输入时，CSA 和 HCA 层采用不同的历史压缩方式，缓存需要分层估算。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) |
| 变体 | Instruct：本仓 FP4+FP8 混合；[Pro-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-Base) FP8 Mixed。同系列还有 Flash / Flash-Base |
| 许可证 | [MIT](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/LICENSE) |
| 发布日期 | 2026-04-24 |
| `model_type` | `deepseek_v4` |
| 推理依赖 | config 写入 `transformers_version` 4.57.1；原生 `DeepseekV4ForCausalLM`，无 `auto_map`。vLLM ≥ 0.20 与 [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4) 均支持。vLLM 示例常带 `--trust-remote-code`（tokenizer / 工具解析），权重本身不依赖自定义 modeling 文件 |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> HC["mHC 展开为 4 条残差流"]
    HC --> BOOT["第 0–1 层 HCA + Hash-MoE"]
    BOOT --> FIRST["第 2 层 CSA + Hash-MoE"]
    FIRST --> MIX["第 3–60 层 HCA 与 CSA 交替 + Top-k MoE"]
    MIX --> NORM["mHC 收束加 RMSNorm"]
    NORM --> HEAD["输出头"]
    MIX --> MTP["MTP 层 滑动窗口注意力加 MoE"]
```

`compress_ratios` 有 62 项。按 `num_hidden_layers=61` 划分主干与多 token 预测（MTP）层，层号从 0 开始。

- 第 0、1 层取 `128`，采用重度压缩注意力（HCA），对压缩后的历史做稠密注意力计算。
- 第 2–60 层共 59 层，按 `4`、`128` 交替。取 `4` 的 30 层采用压缩稀疏注意力（CSA），用索引器筛选压缩后的历史。另有 29 层 HCA。
- 最后一项 `0` 对应一层 MTP，只看近端窗口，单独计数。

主干合计 **30 层 CSA 和 31 层 HCA**。这 31 层已包含最初的两层。每层都保留 128 个 token 的近端窗口。专家路由有另一条分界线，前三层使用 Hash-MoE，后续主干层使用 top-k 路由。第 2 层同时采用 CSA 和哈希路由。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 61 | 主干层；不含 MTP |
| MTP 层 | `num_nextn_predict_layers` | 1 | 投机解码草稿层 |
| 隐藏维 | `hidden_size` | 7168 | 每层通道数 |
| 注意力头 | `num_attention_heads` | 128 | 查询头 |
| KV 头 | `num_key_value_heads` | 1 | 共享 KV 的多查询注意力 |
| 头维 | `head_dim` | 512 | 单头宽度 |
| 注意力类型 | `compress_ratios` | 31×`128` + 30×`4` + 末项 `0` | HCA / CSA / MTP 滑动窗口 |
| 查询低秩 | `q_lora_rank` | 1536 | Q 先压再展开 |
| 分组输出 | `o_groups` / `o_lora_rank` | 16 / 1024 | 输出也分组低秩 |
| 索引器 | `index_n_heads` / `index_head_dim` / `index_topk` | 64 / 128 / 1024 | 只在 CSA 层用；indexer key 每 token 缓存 `index_head_dim`×1 B（FP8） |
| 滑动窗口 | `sliding_window` | 128 | 近端精细分支 |
| Hash-MoE 层 | `num_hash_layers` | 3 | 前 3 层查表路由 |
| 专家数 | `n_routed_experts` | 384 | 每层路由专家 |
| 每 token 激活专家 | `num_experts_per_tok` | 6 | 另加共享专家 |
| 共享专家 | `n_shared_experts` | 1 | 每个 token 都走 |
| 专家中间维 | `moe_intermediate_size` | 3072 | SwiGLU 中间宽 |
| 稠密 FFN 中间维 | 无此字段 | 无 | 全部 MoE |
| 词表 | `vocab_size` | 129280 | 未绑嵌入与输出头 |
| 上下文 | `max_position_embeddings` | 1048576 | 原生 1M |
| 位置编码 | `rope_theta` / `rope_scaling` | 10000 / YaRN `factor=16`，`original_max_position_embeddings=65536` | 压缩支路另用 `compress_rope_theta=160000` |
| 激活函数 | `hidden_act` | `silu` | 专家里是截断 SwiGLU，`swiglu_limit=10.0` |
| 归一化 | `rms_norm_eps` | 1e-06 | RMSNorm |
| 残差流 | `hc_mult` | 4 | mHC 四条流 |
| 路由打分 | `scoring_func` / `topk_method` | `sqrtsoftplus` / `noaux_tc` | 无辅损负载均衡 |
| 精度 | `expert_dtype` / `quantization_config` / `torch_dtype` | `fp4` / FP8 `e4m3` 动态 / `bfloat16` | 专家 FP4，其余多 FP8；config 的 dtype 字段仍写 bf16 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 1.6T | 官方模型卡 |
| HF 计参 | 1.5988T | `api.json` `safetensors.total` |
| 每 token 激活 | 49B | 官方模型卡 |
| 输入嵌入 | 0.927B | 估算：`vocab_size × hidden_size`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.927B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 CSA | 0.331B | 估算：低秩 Q `hidden×q_lora + q_lora×heads×head_dim` + 分组 O `heads×head_dim×o_lora + o_groups×o_lora×hidden` + 重叠压缩器 + Lightning 索引器 |
| 单层注意力 HCA | 0.307B | 估算：同上，压缩器无重叠、无索引器 |
| 单个专家 | 0.0661B | 估算：`3 × hidden_size × moe_intermediate_size` |
| 全部路由专家 | 1547B | 估算：`61 × 384 × 3 × 7168 × 3072` |
| 共享专家 | 4.03B | 估算：`61 × 1 × 3 × 7168 × 3072` |
| 视觉编码器 | 无 | 纯文本 |
| MTP 层 | ≈25.38B（估算，见 tools/estimate_mtp.py） | index 末片 model-00064 整片为 mtp.0.*，按混合精度 0.55 B/参折算 |

估算把 MTP 算进去后约 1598.8B，与 HF 计参一致，和官方 1.6T 差约 1B，来自取整、归一化、mHC 混合矩阵和路由器。官方 49B 激活未拆模块；用「全部注意力 + 每层 6+1 个专家」粗算约 50B，多出的部分来自注意力与嵌入是否计入激活口径。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 64 |
| 总体积 | 864.7 GB |
| 精度变体 | 本仓 FP4+FP8 混合；[Pro-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-Base) FP8 Mixed。模型卡未列 BF16 独立仓 |
| 加载显存（估算） | 至少约 865 GB 权重；另加 KV cache。1M 下官方称 KV 约为 V3.2 的 10%，未给绝对 GB。vLLM 文档示例按 8×B200/B300 |

## 技术细节

1. CSA 先按 m=4 压缩 KV，再用闪电索引器每查询保留 `index_topk=1024` 条压缩项；HCA 按 m′=128 压缩后做稠密注意，不跑索引器。两者都保留窗口 128 的未压缩近端支路。[技术报告](https://arxiv.org/abs/2606.19348) §2.3；[transformers 文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)。
2. 注意力骨架是共享 KV 的多查询注意力，加上分组低秩输出投影（`o_groups=16`，`o_lora_rank=1024`），不再用 V3 的 MLA 潜在 KV。[推理实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py)。
3. 流形约束超连接（Manifold-Constrained Hyper-Connections，mHC，白话：几条残差河并行流，水量用双随机矩阵卡住）：`hc_mult=4`，Sinkhorn 20 步。[论文](https://arxiv.org/abs/2606.19348) §2.2。
4. 前 3 层 Hash-MoE：冻结 `tid2eid[input_ids]` 查表选专家，门控仍打分；路由激活从 V3 的 Sigmoid 改成 Sqrt(Softplus)。[论文](https://arxiv.org/abs/2606.19348) §2.1；字段 `num_hash_layers`、`scoring_func`。
5. 训练主体用 Muon，嵌入、预测头、部分归一化仍用 AdamW；预训练官方称 33T token。后训练是分域专家（SFT + GRPO）再 on-policy 蒸馏收成一套权重。[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)、[论文](https://arxiv.org/abs/2606.19348)。
6. 专家权重 FP4，其余多用 FP8 块量化（`weight_block_size=[128,128]`，`scale_fmt=ue8m0`）。思考分 Non-think / Think High / Think Max 三档，无 Jinja chat template，编码脚本在仓库 `encoding/`。[模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)。

## 和同类比

- 相对 V4-Flash：同骨架，Pro 更宽更深（7168/61 层/384 专家 vs 4096/43 层/256 专家），激活 49B vs 13B。Flash 前两层是滑动窗口，Pro 前两层直接 HCA。
- 相对 Kimi K3：K3 总参 2.8T、激活 104B，走 KDA+门控 MLA 和自定义许可证；Pro 是 MIT、纯文本、激活更小。
- 相对 Hy4 preview：两边激活都约 49B，Hy4 用 Gated DSA + Apache；Pro 已从 DSA 走到 CSA/HCA。
- 相对 MiniMax-M3：M3 是多模态 + 社区许可 + 约 23B 激活；Pro 是纯文本旗舰。

## 来源

- [官方 config.json，修订 b5968e91](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json)，2026-12-16 核对 `num_hidden_layers`、`num_nextn_predict_layers`、`compress_ratios` 与 `num_hash_layers`。
- [模型卡 README](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)
- [LICENSE](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/LICENSE)
- [技术报告 arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- [官方 Preview 新闻](https://www.deepseek.com/en/news/v4-preview/)
- [transformers DeepSeek-V4 文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
- [仓库 inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py)
- [vLLM DeepSeek-V4 博客](https://vllm.ai/blog/2026-04-24-deepseek-v4)
- [SGLang DeepSeek-V4 cookbook](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4)
