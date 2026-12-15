# Qwen3.5-397B-A17B（Qwen/Qwen3.5-397B-A17B）

Qwen3.5-397B-A17B 支持视觉与文本输入。60 层文本骨干按 3 比 1 交替使用 Gated DeltaNet 与门控注意力。模型总参数 397B，每个 token 激活 17B。估算多轮会话显存时还要计入 DeltaNet 的固定状态。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [Qwen/Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |
| 变体 | 本仓库 BF16；另有 [FP8](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8)、[GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-GPTQ-Int4)。云上对应档是 Qwen3.5-Plus（默认 1M、官方工具），不是同一份权重 |
| 许可证 | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/LICENSE) |
| 发布日期 | 2026-02-16（HF `createdAt`；与 [Qwen3.8 GitHub 日志](https://github.com/QwenLM/Qwen3.8) 一致） |
| `model_type` | `qwen3_5_moe`（文本子配置 `text_config.model_type` = `qwen3_5_moe_text`） |
| 推理依赖 | 模型卡要求最新 transformers（示例指向 [huggingface/transformers main](https://github.com/huggingface/transformers)）；SGLang / vLLM 要用当时主分支。config `transformers_version` 为 4.57.0.dev0。加载示例未使用 `trust_remote_code` |

## 模块结构

```mermaid
flowchart TB
    IMG["图像或视频"] --> VE["视觉编码器 27 层"]
    VE --> MER["空间合并再投影到 4096"]
    TXT["文本 token"] --> EMB["词嵌入"]
    MER --> FUSE["早期融合"]
    EMB --> FUSE
    FUSE --> STK["60 层文本 共 15 个循环"]
    subgraph CYCLE["一个循环"]
        D1["Gated DeltaNet 加 MoE"] --> D2["Gated DeltaNet 加 MoE"]
        D2 --> D3["Gated DeltaNet 加 MoE"]
        D3 --> FA["门控注意力加 MoE"]
    end
    STK --> MTP["MTP 一层"]
    MTP --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头"]
```

文本 `text_config.layer_types`：45 层 `linear_attention`、15 层 `full_attention`，`full_attention_interval`=4。视觉是独立 ViT，`vision_config.depth`=27，经 `spatial_merge_size`=2 合并后投到 `out_hidden_size`=4096，与文本隐藏维对齐。`mlp_only_layers` 为空，每层都有注意力加 MoE。可关思考；模型卡写默认思考开。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 60 | 15 个四层循环 |
| 隐藏维 | `text_config.hidden_size` | 4096 | 文本残差流 |
| 注意力头 | `text_config.num_attention_heads` | 32 | 全注意力 Q 头 |
| KV 头 | `text_config.num_key_value_heads` | 2 | GQA |
| 注意力类型 | `text_config.layer_types` | 45×线性 + 15×全注意力 | Gated DeltaNet + 门控注意力 |
| 线性注意力头 | `text_config.linear_num_value_heads` / `linear_num_key_heads` | 64 / 16 | 模型卡：V 64、QK 16 |
| 线性头维 | `text_config.linear_value_head_dim` / `linear_key_head_dim` | 128 / 128 | 卷积核 `linear_conv_kernel_dim`=4 |
| 全注意力头维 | `text_config.head_dim` | 256 | RoPE 维 64 = 0.25 × 256 |
| 输出门 | `text_config.attn_output_gate` | true | 全注意力输出门 |
| 专家数 | `text_config.num_experts` | 512 | 每层 |
| 每 token 激活专家 | `text_config.num_experts_per_tok` | 10 | 模型卡另加 1 共享 |
| 共享专家 | `text_config.shared_expert_intermediate_size` | 1024 | 无 `n_shared_experts` 字段 |
| 专家中间维 | `text_config.moe_intermediate_size` | 1024 | 比 3.8 的 2048 窄一半 |
| 稠密 FFN 中间维 | 无 | 未公开 | 文本层走 MoE |
| 词表 | `text_config.vocab_size` | 248320 | 与 3.8 同词表规模 |
| 上下文 | `text_config.max_position_embeddings` | 262144 | 模型卡：原生 262,144，YaRN 可扩到 1,010,000 |
| 位置编码 | `text_config.rope_parameters` | `rope_theta` 1e7；`mrope_interleaved` true；`mrope_section` [11,11,10]；`partial_rotary_factor` 0.25 | 多模态 RoPE（mRoPE，白话：把旋转位置拆给时间/高/宽，图和文才能对齐） |
| 激活函数 | `text_config.hidden_act` | `silu` | 文本 MoE |
| 归一化 | `text_config.rms_norm_eps` | 1e-06 | RMSNorm |
| 精度 | `text_config.dtype` | `bfloat16` | 顶层无 `quantization_config` |
| MTP | `text_config.mtp_num_hidden_layers` | 1 | `mtp_use_dedicated_embeddings` false |
| 视觉层数 | `vision_config.depth` | 27 | ViT |
| 视觉隐藏维 | `vision_config.hidden_size` | 1152 | 16 头 |
| 视觉 FFN | `vision_config.intermediate_size` | 4304 | 激活 `gelu_pytorch_tanh` |
| 视觉输出 | `vision_config.out_hidden_size` | 4096 | 投到文本隐藏维 |
| 图像 patch | `vision_config.patch_size` / `temporal_patch_size` | 16 / 2 | 视频按 2 帧一块 |
| 空间合并 | `vision_config.spatial_merge_size` | 2 | 2×2 patch 合成一个视觉 token |
| 位置嵌入数 | `vision_config.num_position_embeddings` | 2304 | 视觉绝对位置表 |
| 特殊 token | `image_token_id` / `video_token_id` / `vision_start_token_id` / `vision_end_token_id` | 248056 / 248057 / 248053 / 248054 | 多模态占位 |
| 架构名 | `architectures` | `Qwen3_5MoeForConditionalGeneration` | 条件生成，含视觉 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 397B | 官方，模型卡（含视觉） |
| 每 token 激活 | 17B | 官方，模型卡 |
| 输入嵌入 | 1.02B | 估算：`248320 × 4096`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 1.02B | 估算：同宽，顶层 `tie_word_embeddings=false` |
| 单个专家 | 12.58M | 估算：`3 × 4096 × 1024` |
| 全部路由专家 | 386.5B | 估算：`60 × 512 × 12.58M` |
| 全部共享专家 | 0.75B | 估算：每层 1 个，`60 × 12.58M` |
| 单层全注意力 | 约 71.3M，若计入输出门约 105M | 估算：Q/O = 4096×32×256，K/V = 4096×2×256 |
| 视觉编码器 | 约 0.43B | 估算：27 ×（`4 × 1152²` + `2 × 1152 × 4304`）+ patch + 位置表 + `4 × 1152 × 4096` 合并层。官方未单列 |
| MTP 层 | ≈6.53B（估算，见 tools/estimate_mtp.py） | index 有 `mtp.layers.0` 共 1553 个张量；按 1 层 GQA + 512+1 专家 SwiGLU + eh_proj |

路由专家 + 共享 + 嵌入 ≈ 389B，加上注意力、视觉、MTP 后与 397B 同量级。激活 17B 以官方为准。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 94 |
| 总体积 | 806.8 GB（`_status.json`） |
| 精度变体 | 本仓库 BF16；另有 FP8、GPTQ-Int4 仓库 |
| 加载显存（估算） | 权重约 807 GB。模型卡允许 vLLM 以文本-only 跳过视觉编码器，把显存腾给 KV。原生 256K 的全注意力 KV 在 15 层、2 个 KV 头 |

## 技术细节

1. 官方定位原生视觉—语言模型，早期融合，不再外挂 Qwen3-VL 适配器。来源：[模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)、[Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5)。
2. 语言覆盖官方称扩到 201 种。来源：模型卡 Highlights。
3. 思考默认可关：`enable_thinking` false 即非思考。与 3.8 开源卡相反。来源：模型卡。
4. 长上下文用 YaRN（Yet another RoPE extensioN，位置编码外推）：`factor` 4.0、`original_max_position_embeddings` 262144，扩到 1,010,000。静态 YaRN 可能伤短文。来源：模型卡 YaRN 节。
5. 视觉 `deepstack_visual_indexes` 为空，没有 DeepStack 多层注入。来源：`vision_config`。
6. 生产推理模型卡点名 SGLang、vLLM、KTransformers；transformers 走 git main。来源：模型卡 Serving。

## 和同类比

- 相对 Qwen3.8：骨架相同，3.5 有视觉、Apache 2.0、思考可关；3.8 总参大约 6 倍，许可证更严，纯文本。
- 相对 Gemma 4 31B：两边都是原生多模态；Gemma 停在约 30B 稠密 / 26B MoE，3.5 是 397B 稀疏旗舰。
- 相对 GLM-5.3：3.5 赢在视觉和 Apache；GLM 赢在 1M 原生窗口和编码代理后训练，无视觉。

## 来源

- [config.json](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)
- [模型卡 README](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- [Apache 2.0 LICENSE](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/LICENSE)
- [Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5)
- [vLLM Qwen3.5 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)
