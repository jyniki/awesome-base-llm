# Gemma 4 31B（google/gemma-4-31B）

Gemma 4 31B 是支持文本与图像的稠密模型，官方标称 30.7B 参数。60 层文本骨干以 5 比 1 交替使用滑动窗口和全局注意力。估算 256K 上下文的缓存时，只有 10 层需要保留全长历史。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B)（HF 大小写不敏感，`google/gemma-4-31b` 指向同一仓） |
| 变体 | 本仓库为预训练 BF16；指令档 [gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it)；另有 QAT GGUF / w4a16 等 it 量化仓 |
| 许可证 | [Apache 2.0](https://ai.google.dev/gemma/docs/gemma_4_license)（仓库根目录无 LICENSE 文件，以模型卡 `license_link` 为准） |
| 发布日期 | 2026-04-02（[Gemma 4 博客](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)；HF `createdAt` 2026-03-12） |
| `model_type` | `gemma4`（`text_config.model_type` = `gemma4_text`） |
| 推理依赖 | 模型卡：`pip install -U transformers torch accelerate`，`AutoModelForMultimodalLM`。config `transformers_version` 为 5.5.0.dev0。未写最低小版本。示例未使用 `trust_remote_code`。模型卡另提 llama.cpp 处理聊天模板。vLLM / SGLang 已支持，见 [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html) |

## 模块结构

```mermaid
flowchart TB
    IMG["图像"] --> VE["视觉编码器 27 层"]
    VE --> POOL["池化到约 280 个软 token"]
    TXT["文本 token"] --> EMB["词嵌入 权重共享到输出头"]
    POOL --> FUSE["拼进文本序列"]
    EMB --> FUSE
    FUSE --> STK["60 层 每 6 层一组"]
    subgraph GRP["五局部加一全局"]
        S["滑动窗口 1024 共 50 层"] --> G["全局注意力 共 10 层"]
    end
    STK --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头 与嵌入共享"]
```

`text_config.layer_types`：50 层 `sliding_attention`、10 层 `full_attention`，每 6 层的最后一层是全局，最后一层也是全局。`enable_moe_block` 为 false，稠密 FFN。`audio_config` 为 null，31B 不听音频。视觉 `vision_soft_tokens_per_image`=280。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 60 | 官方表 60 |
| 隐藏维 | `text_config.hidden_size` | 5376 | |
| 注意力头 | `text_config.num_attention_heads` | 32 | 局部头维 `head_dim`=256 |
| KV 头 | `text_config.num_key_value_heads` | 16 | 局部 GQA |
| 全局 KV | `text_config.num_global_key_value_heads` / `global_head_dim` | 4 / 512 | 全局层统一 KV（unified Keys and Values，白话：K 和 V 共用一套，少存一份缓存） |
| 注意力类型 | `text_config.layer_types` / `sliding_window` | 50 局部 + 10 全局；窗口 1024 | 5 比 1 交替 |
| K=V | `text_config.attention_k_eq_v` | true | 与统一 KV 一致 |
| 专家数 | `text_config.num_experts` | null | 稠密，无专家 |
| 每 token 激活专家 | `text_config.top_k_experts` | null | |
| 共享专家 | 无 | 无 | |
| 专家中间维 | `text_config.expert_intermediate_size` | null | |
| 稠密 FFN 中间维 | `text_config.intermediate_size` | 21504 | GeGLU 宽 |
| 词表 | `text_config.vocab_size` | 262144 | 官方写 262K |
| 上下文 | `text_config.max_position_embeddings` | 262144 | 256K |
| 位置编码 | `text_config.rope_parameters` | 全局：`proportional`，`rope_theta` 1e6，`partial_rotary_factor` 0.25；局部：`default`，`rope_theta` 1e4 | 比例 RoPE（Proportional RoPE / p-RoPE，白话：按窗口比例改旋转频率，方便拉长上下文） |
| 激活函数 | `text_config.hidden_activation` | `gelu_pytorch_tanh` | 不是 `silu` |
| 归一化 | `text_config.rms_norm_eps` | 1e-06 | RMSNorm |
| 精度 | `dtype` / `text_config.dtype` | `bfloat16` | 无量化配置 |
| logits 软封顶 | `text_config.final_logit_softcapping` | 30.0 | 输出 logits 压缩 |
| 嵌入绑定 | `tie_word_embeddings` | true | 嵌入与输出头共享 |
| 视觉层数 | `vision_config.num_hidden_layers` | 27 | 隐藏维 1152，中间 4304，16 头 |
| 视觉 patch | `vision_config.patch_size` / `pooling_kernel_size` | 16 / 3 | 输出约 280 token |
| 双向注意力 | `text_config.use_bidirectional_attention` | `vision` | 视觉侧双向 |
| 架构名 | `architectures` | `Gemma4ForConditionalGeneration` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 30.7B | 官方模型卡表（Dense 31B） |
| 每 token 激活 | 30.7B | 稠密，等于总参 |
| 输入嵌入 | 1.409B | 估算：`262144 × 5376`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（共享） | 0 | `tie_word_embeddings=true`，不另计 |
| 单层 FFN | 347M | 估算：`3 × 5376 × 21504`（按 GeGLU 三矩阵）。60 层约 20.8B |
| 单层局部注意力 | 132M | 估算：Q/O = 5376×32×256，K/V = 5376×16×256。若 `attention_k_eq_v` 省掉 V，会更小 |
| 单层全局注意力 | 约 99M | 估算：Q/O 同上 + 统一 KV `5376 × 4 × 512` |
| 视觉编码器 | 官方约 550M；估算约 411M | 官方 [模型卡](https://huggingface.co/google/gemma-4-31B) 写 ~550M。估算：27 ×（`4 × 1152²` + `2 × 1152 × 4304`）未含池化/投影，差额约 0.14B，猜测在池化、投影和未写入的层 |
| MTP 层 | 无 | |

估算 嵌入 1.41 + FFN 20.8 + 注意力约 50×0.13 + 10×0.10 ≈ 7.5 + 视觉 0.55 ≈ 30.3B，与 30.7B 接近。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 2 |
| 总体积 | 62.5 GB（`_status.json`） |
| 精度变体 | 本仓库 BF16；it / QAT-GGUF / w4a16 在独立仓库 |
| 加载显存（估算） | 权重约 63 GB，单卡 80GB 可装权重。256K 时 10 层全局 KV 仍按全序列增长，局部层窗口 1024 |

## 技术细节

1. Gemma 4 是该家族第一次 Apache 2.0；1–3n 仍走 Gemma Terms of Use，不追溯。来源：[Gemma 4 博客](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)、[Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)。
2. 全局层用统一 KV 和 p-RoPE，为 256K 省缓存。来源：HF 模型卡 Models Overview。
3. 31B 只文+图，无音频；音频在 E2B / E4B / 12B。来源：同上。
4. 视觉官方约 550M 参，每图约 280 个软 token，可变长宽比。来源：模型卡 + `vision_soft_tokens_per_image`。
5. 支持 `system` 角色和思考模式。来源：模型卡。
6. 官方称与 Gemini 3 同源技术、知识蒸馏路线。训练数据不公开。来源：Gemma 4 博客 / 技术报告 [arXiv:2607.02770](https://arxiv.org/abs/2607.02770)。

## 和同类比

- 相对 Gemma 4 26B-A4B：31B 稠密打质量和微调；26B 激活 3.8B 打延迟。同视觉编码器量级、同 256K、同 Apache。
- 相对 Qwen3.5-397B：两边原生多模态；Gemma 刻意停在约 30B 单卡，不追总参。
- 相对 gpt-oss-120b：gpt-oss 无视觉、MoE+MXFP4；Gemma 31B 稠密多模态。

## 来源

- [config.json](https://huggingface.co/google/gemma-4-31B/blob/main/config.json)
- [模型卡 README](https://huggingface.co/google/gemma-4-31B)
- [Gemma 4 许可证 Apache 2.0](https://ai.google.dev/gemma/docs/gemma_4_license)
- [Gemma 4 博客 2026-04-02](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Gemma 4 Technical Report arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)
