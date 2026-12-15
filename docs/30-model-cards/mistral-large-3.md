# Mistral Large 3（mistralai/Mistral-Large-3-675B-Instruct-2512）

本卡对应 Mistral Large 3 的 Instruct FP8 版本。该多模态模型总参数 675B，每个 token 激活约 41B。文本侧使用 MLA 和细粒度混合专家。原始配置来自 `params.json`，与其他模型比较时需统一字段名称。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [mistralai/Mistral-Large-3-675B-Instruct-2512](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)（`gated: false`；HF API 与 README 均可匿名拉取） |
| 变体 | Instruct FP8 本仓；[Base](https://huggingface.co/mistralai/Mistral-Large-3-675B-Base-2512)；[BF16](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-BF16)；[NVFP4](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4)；[Eagle 草稿](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-Eagle) |
| 许可证 | Apache 2.0（README front matter；本仓无独立 `LICENSE` 文件，404） |
| 发布日期 | 2025-12-02（[Mistral 3 博客](https://mistral.ai/news/mistral-3/)；HF `createdAt` 2025-11-28） |
| `model_type` | 无 HF `config.json`（404）。架构由 `params.json` 描述，推理走 `config_format mistral` |
| 推理依赖 | 官方：尚未进 transformers，欢迎社区 PR。vLLM ≥ 1.12.0，且 `mistral_common ≥ 1.8.6`；启动需 `--tokenizer_mode mistral --config_format mistral --load_format mistral`。SGLang 本卡未写 |

## 模块结构

```mermaid
flowchart TB
    IMG["图像"] --> VIT["视觉编码器 48 层"]
    VIT --> ADJ["视觉语言适配"]
    TOK["文本 token"] --> EMB["词嵌入"]
    ADJ --> L["61 层 MLA"]
    EMB --> L
    subgraph FFN["前馈"]
        D["前 3 层稠密 FFN"]
        M["其余 58 层细粒度 MoE"]
    end
    L --> NORM["RMSNorm"] --> HEAD["输出头"]
```

细粒度混合专家（granular MoE，白话：专家很多、每个很瘦，每次叫醒一小撮）。`moe.first_k_dense_replace=3`：前 3 层稠密 FFN（`hidden_dim=16384`），之后 58 层每层 128 个路由专家选 4 个 + 1 个共享专家。注意力是多头潜在注意力（Multi-head Latent Attention，MLA，白话：先把 Q/KV 压到低维再展开，省 KV 缓存），字段 `q_lora_rank` / `kv_lora_rank` / `qk_nope_head_dim` / `qk_rope_head_dim`。视觉编码器 48 层、宽 1664，经 `patch_merge` 适配进语言模型。无 MTP；投机解码用独立 Eagle 仓。

官方拆分：语言模型 673B 总 / 39B 激活，视觉编码器 2.5B；对外常说 675B / 41B。

## 关键超参（引 params.json 字段名）

本仓没有 Hugging Face `config.json`。下列全部来自 `params.json`。

| 项 | params.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `n_layers` | 61 | |
| 隐藏维 | `dim` | 7168 | |
| 注意力头 | `n_heads` | 128 | |
| KV 头 | `n_kv_heads` | 128 | 与 MLA 低秩 KV 一起用 |
| 头维 | `head_dim` / `v_head_dim` | 192 / 128 | 总头维 vs V 维 |
| 注意力类型 | `q_lora_rank` / `kv_lora_rank` | 1536 / 512 | MLA |
| NoPE/RoPE 头维 | `qk_nope_head_dim` / `qk_rope_head_dim` | 128 / 64 | 部分头不旋位置 |
| 专家数 | `moe.num_experts` | 128 | 路由专家 |
| 每 token 激活专家 | `moe.num_experts_per_tok` | 4 | |
| 共享专家 | `moe.num_shared_experts` | 1 | |
| 专家中间维 | `moe.expert_hidden_dim` | 4096 | |
| 稠密起始层 | `moe.first_k_dense_replace` | 3 | 前 3 层稠密 |
| 稠密 FFN 中间维 | `hidden_dim` | 16384 | 仅稠密层 |
| 词表 | `vocab_size` | 131072 | `tied_embeddings=false` |
| 上下文 | `max_position_embeddings` | 294912 | YaRN `8192×36`；**模型卡写 256K**；vLLM 示例 `--max-model-len 262144` |
| 位置编码 | `rope_theta` / `yarn` / `llama_4_scaling` | 10000.0 / factor 36 / beta 0.1 | 同时带 YaRN 与 Llama4 式温度项 |
| 归一化 | `norm_eps` | 1e-06 | |
| 激活 | 无 `hidden_act`；vLLM 默认 `silu` | silu | params.json 未写；Large 3 继承 DeepSeek V3 MLP，vLLM `activation` 缺省 silu |
| 视觉层 / 宽 | `vision_encoder.num_hidden_layers` / `hidden_size` | 48 / 1664 | |
| 视觉 FFN / patch | `vision_encoder.intermediate_size` / `patch_size` | 8192 / 14 | 图尺寸 1540 |
| 精度 | `quantization_config` | FP8 块量化 compressed-tensors | 忽略 embed / 视觉 / 门控 / lm_head |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 675B | 官方模型卡（含视觉） |
| 语言模型 | 673B 总 / 39B 激活 | 官方模型卡拆分 |
| 每 token 激活 | 41B | 官方对外口径；与「39B 语言 + 视觉」对齐 |
| 输入嵌入 | 0.940B | 估算：`131072 × 7168`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.940B | 估算：同宽，`params.json` `tied_embeddings=false` |
| 单层 MLA | 0.187B | 估算：`dim×q_lora + q_lora×heads×192 + dim×(kv_lora+64) + kv_lora×heads×256 + heads×v_dim×dim` |
| 61 层 MLA | 11.4B | 估算 |
| 单个专家 | 0.0881B | 估算：`3 × 7168 × 4096` |
| 全部路由专家 | 654B | 估算：`58 × 128 × 3 × 7168 × 4096` |
| 共享专家 | 5.11B | 估算：`58 × 3 × 7168 × 4096` |
| 前 3 层稠密 FFN | 1.06B | 估算：`3 × 3 × 7168 × 16384` |
| 视觉编码器 | 2.5B | 官方 |

语言骨干估算约 673.4B，与官方 673B 差约 0.4B（归一化、路由器、适配器）。激活官方 39B 语言侧未给公式；粗算「61 层 MLA + 每层 4+1 专家 + 嵌入」量级接近。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 272（`consolidated-00001-of-00272` 起） |
| 总体积 | 681.5 GB |
| 精度变体 | 本仓 FP8；另有 BF16、NVFP4、Eagle |
| 加载显存（估算） | FP8 权重约 682 GB，官方按单节点 8×H200/B200；NVFP4 目标 8×H100/A100。默认 `max-model-len` 262144 很大，生产应按任务下调 |

## 技术细节

1. 2025-12-02 随 Mistral 3 发布，训练用 3000 张 H200。通用语言模型回到 Apache，OCR / 部分语音 / 机器人仍走另一轨。[Mistral 3 博客](https://mistral.ai/news/mistral-3/)；[模型卡](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)。预训练 token 量、优化器、训练精度官方未给。
2. 权重是 Mistral 原生格式：`params.json` + `consolidated-*.safetensors` + `tekken.json` 分词，没有 transformers `config.json`。官方明确没赶上进 transformers。[模型卡 Usage](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)。
3. MLA + 细粒度 MoE：128 专家、4 激活、1 共享、前 3 层稠密。这与 Mixtral「8 选 2」不是同一档稀疏度。`params.json` `moe` 段。
4. 上下文口径分裂：卡面/博客 256K；`params.json` `max_position_embeddings=294912`（YaRN factor 36 × 8192）；vLLM 示例 262144。落地以任务实测为准，不要混用三个数字。
5. FP8 用 compressed-tensors 块量化，视觉、嵌入、门控、`lm_head` 在 ignore 列表里。NVFP4 是 post-training 激活量化，和 vLLM / Red Hat 合作。[模型卡](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)；[NVFP4 仓](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4)。
6. 官方自承：不是专用推理模型；纯视觉任务可能落后视觉优先模型；部署复杂。投机解码用 Eagle，不是 MTP。[模型卡 Known Issues](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)。

## 助手输出的生成范围与解析

模板将 `developer` 消息按 `system` 处理，允许由助手消息开头，并用 `generation` 标记助手内容、工具调用和结束标记。默认系统提示还会根据运行日期生成日期文本。

`tokenizer_config.json` 新增 `response_template`，按 `[THINK]`、`[TOOL_CALLS]` 和 `[ARGS]` 等标记区分推理内容、工具调用与正文。重放历史请求时，保留日期和完整系统提示，并检查引擎对这些解析规则的支持。

2026 年 12 月 14 日依据官方提交 `51330c9da6` 的[chat_template.jinja](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/51330c9da67945183568346369a07be224e5e1b0/chat_template.jinja)、[tokenizer_config.json](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/51330c9da67945183568346369a07be224e5e1b0/tokenizer_config.json) 核对。

## 和同类比

- 相对 Mixtral 8x7B / 8x22B：从 8 专家粗粒度改到 128 专家细粒度，并补上视觉和 MLA。
- 相对 DeepSeek V3 级：同量级 MoE + MLA 思路；Large 3 是 Apache、多模态、欧洲实验室训练叙事。
- 相对 Llama 4 Maverick：Maverick 17B 激活 / 社区许可 / 1M；Large 3 41B 激活 / Apache / 256K 口径。
- 相对 Small 4：Small 4 是 119B-A6B 的产品「小档」；Large 3 才是 675B 开源旗舰。

## 来源

- [params.json](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/main/params.json)
- [模型卡 README](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)
- [Mistral 3 / Large 3 博客（2025-12-02）](https://mistral.ai/news/mistral-3/)
- [NVFP4 变体](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4)
- [BF16 变体](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-BF16)
- [Eagle 草稿](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-Eagle)
