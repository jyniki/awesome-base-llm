# Hy4-preview（tencent/Hy4-preview）

腾讯混元 Hy4-preview 是文本混合专家模型，总参数 770B，每个 token 激活约 49B。首层使用稠密前馈网络，后续 77 层采用专家路由。模型使用门控 DSA、4 条 iHC 残差流和 1 层多 token 预测模块。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [tencent/Hy4-preview](https://huggingface.co/tencent/Hy4-preview) |
| 变体 | 本仓 BF16；[Hy4-preview-FP8](https://huggingface.co/tencent/Hy4-preview-FP8) FP8。名字带 preview |
| 许可证 | [Apache 2.0](https://huggingface.co/tencent/Hy4-preview/blob/main/LICENSE) |
| 发布日期 | 2026-08-28 |
| `model_type` | `hy_v4` |
| 推理依赖 | config 写入 `transformers_version` 5.16.2；`architectures=HYV4ForCausalLM`，无 `auto_map`。官方生产路径是镜像 `vllm/vllm-openai:hy4-preview` 与 `lmsysorg/sglang:hy4-preview`，后端 `FLASHMLA_SPARSE`，打开 MTP。未要求 `trust_remote_code` |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> IHC["iHC 展开为 4 条残差流"]
    IHC --> D["第 0 层 稠密 FFN 加 Gated DSA"]
    D --> MOE["第 1-77 层 MoE 加 Gated DSA"]
    MOE --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头"]
    MOE --> MTP["MTP 层 约 10B 总参"]
    subgraph IDX["IndexCache"]
        F["21 层 full 索引"]
        S["57 层 shared 复用索引"]
    end
    D --> IDX
    MOE --> IDX
```

`num_hidden_layers=78`。`mlp_layer_types`：第 0 层 `dense`，其余 77 层 `sparse`。每层注意力都是 `deepseek_sparse_attention`。`indexer_types` 为 2 层 full 起手，之后「3 层 shared + 1 层 full」循环，合计 21 full / 57 shared：这就是 IndexCache（跨层稀疏索引复用，白话：索引算一次，后面几层接着用）。`enable_ihc=true`、`hc_mult=4` 为 4 条残差流。`num_nextn_predict_layers=1` 为 MTP。无视觉编码器。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 78 | 骨干；MTP 另计 |
| FFN 排布 | `mlp_layer_types` | 1×`dense` + 77×`sparse` | 第 0 层稠密 |
| 隐藏维 | `hidden_size` | 6144 | 通道数 |
| 注意力头 | `num_attention_heads` | 64 | MLA 查询头 |
| KV 头 | `num_key_value_heads` | 8 | 与 MLA 潜在 KV 并存 |
| 注意力类型 | `layer_types` / `use_dsa` / `gated_mla` / `use_mla` | 全部 `deepseek_sparse_attention` / true / true / true | 门控 DeepSeek 稀疏注意力 |
| 查询压缩 | `q_lora_rank` | 2048 | MLA Q 低秩 |
| KV 压缩 | `kv_lora_rank` | 512 | MLA KV 低秩 |
| 头维 | `qk_head_dim` / `qk_nope_head_dim` / `qk_rope_head_dim` / `v_head_dim` | 256 / 192 / 64 / 256 | 部分 RoPE |
| 索引器 | `index_n_heads` / `index_head_dim` / `index_topk` | 32 / 128 / 2048 | DSA top-k；indexer key 每 token 缓存 `index_head_dim`×1 B（FP8） |
| 索引复用 | `indexer_types` | 21 `full` + 57 `shared` | IndexCache |
| 残差流 | `enable_ihc` / `hc_mult` | true / 4 | iHC |
| 专家数 | `n_routed_experts` | 256 | 每层 |
| 每 token 激活专家 | `num_experts_per_tok` | 8 | 另加共享 |
| 共享专家 | `n_shared_experts` | 1 | 每个 token 都走 |
| 专家中间维 | `moe_intermediate_size` | 2048 | MoE SwiGLU |
| 稠密 FFN 中间维 | `intermediate_size` | 18432 | 仅第 0 层 |
| MTP | `num_nextn_predict_layers` / `mtp_loss_factor` | 1 / 0.1 | 官方 10B 总 / 0.7B 激活 |
| 词表 | `vocab_size` | 120832 | 官方表同此 |
| 上下文 | `max_position_embeddings` | 1048576 | 原生 1M |
| 位置编码 | `rope_parameters.rope_theta` / `rope_type` | 10000000 / `default` | 无 YaRN 字段 |
| 激活函数 | `hidden_act` | `silu` | `swiglu_limit=10.0` |
| 归一化 | `rms_norm_eps` | 1e-05 | RMSNorm |
| 路由 | `routed_scaling_factor` / `norm_topk_prob` | 2.827 / true | 单组 `n_group=1` |
| 精度 | `torch_dtype` / `dtype` | `bfloat16` | 本仓 BF16；FP8 在独立仓 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 770B | 官方模型卡，**不含 MTP** |
| HF 计参 | 780.0B | `safetensors.total=779.96B`，含 MTP |
| 每 token 激活 | 49B | 官方，骨干 |
| 输入嵌入 | 0.742B | 估算：`120832 × 6144`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.742B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.266B | 估算：MLA `q/kv/o` 约 0.165B + 门控 `hidden×heads×v_dim` 约 0.101B；索引器另计 |
| 单个专家 | 0.0377B | 估算：`3 × 6144 × 2048` |
| 全部路由专家 | 744B | 估算：`77 × 256 × 3 × 6144 × 2048` |
| 共享专家 | 2.91B | 估算：`77 × 3 × 6144 × 2048` |
| 稠密 FFN | 0.340B | 估算：`3 × 6144 × 18432` |
| 视觉编码器 | 无 | 纯文本 |
| MTP 层 | 10B 总 / 0.7B 激活 | 官方模型卡 |

骨干估算约 770.1B，与官方 770B 对齐。HF 780B − 770B = 10B，对齐官方 MTP。激活 49B 未提供拆分公式。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 131 |
| 总体积 | 1560.0 GB |
| 精度变体 | 本仓 BF16；[Hy4-preview-FP8](https://huggingface.co/tencent/Hy4-preview-FP8) |
| 加载显存（估算） | BF16 权重约 1560 GB；FP8 变体约为半。另加 1M KV。官方 docker 示例 `--tensor-parallel-size 8` 跑 FP8 仓 |

## 技术细节

1. 门控 DeepSeek 稀疏注意力（Gated DSA）：在 DSA 上加输出门，config `gated_mla=true`、`gating_type=elementwise`。[模型卡](https://huggingface.co/tencent/Hy4-preview)；DSA 原文 [arXiv:2512.02556](https://arxiv.org/abs/2512.02556)。
2. IndexCache 跨层复用稀疏索引，对应 `indexer_types` 的 full/shared 周期。[模型卡](https://huggingface.co/tencent/Hy4-preview)；[arXiv:2603.12201](https://arxiv.org/abs/2603.12201)。
3. iHC（identity Hyper-Connections）：4 条残差流，`enable_ihc=true`、`hc_mult=4`、`hc_magnitude=2.0`。[模型卡](https://huggingface.co/tencent/Hy4-preview)。
4. 原生 1 层 MTP，训练损失系数 `mtp_loss_factor=0.1`；官方 serving 用 3 个投机 token。[config.json](https://huggingface.co/tencent/Hy4-preview/blob/main/config.json)；[vLLM recipe](https://recipes.vllm.ai/tencent/Hy4-preview)。
5. 名字带 preview。按 Hy3 先例，正式版还要再收产品反馈，规格不保证不变。内部盲测自称略高于 GLM-5.3、Kimi K3，厂商评测，未核实。[模型卡](https://huggingface.co/tencent/Hy4-preview)；[腾讯新闻](https://www.tencent.com/tencent-releases-and-open-sources-tencent-hy4-preview/)。
6. 默认思考 `high`；要直出需 `reasoning_effort=no_think`。推荐 `temperature=0.9`、`top_p=1.0`。[模型卡](https://huggingface.co/tencent/Hy4-preview)。

## 和同类比

- 相对 DeepSeek-V4-Pro：激活同为 49B；Hy4 仍停在 Gated DSA，V4 已是 CSA/HCA。Hy4 许可证 Apache，V4 是 MIT。
- 相对 Kimi K3：K3 更大且多模态，许可证更严；Hy4 是可商用摩擦更小的文本旗舰 preview。
- 相对 MiniMax-M3：M3 多模态 + 社区许可；Hy4 纯文本 Apache。
- 相对 Hy3：从 256K 快慢思考 MoE 扩到 1M + DSA + 内置 MTP。

## 来源

- [config.json](https://huggingface.co/tencent/Hy4-preview/blob/main/config.json)
- [模型卡 README](https://huggingface.co/tencent/Hy4-preview)
- [LICENSE](https://huggingface.co/tencent/Hy4-preview/blob/main/LICENSE)
- [GitHub Hy4-preview](https://github.com/Tencent-Hunyuan/Hy4-preview)
- [腾讯开源新闻 2026-08-28](https://www.tencent.com/tencent-releases-and-open-sources-tencent-hy4-preview/)
- [DSA 论文 arXiv:2512.02556](https://arxiv.org/abs/2512.02556)
- [IndexCache arXiv:2603.12201](https://arxiv.org/abs/2603.12201)
- [vLLM Hy4 recipe](https://recipes.vllm.ai/tencent/Hy4-preview)
- [SGLang Hy4 cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Tencent/Hy4-Preview)
