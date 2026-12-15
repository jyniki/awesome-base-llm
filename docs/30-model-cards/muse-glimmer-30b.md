# Muse Glimmer 30B（meta-models/Muse-Glimmer-30B）

Muse Glimmer 30B 是从 Muse Spark 蒸馏得到的多模态模型，使用稠密文本骨干和 ViT-G/14 视觉编码器。部署时应分别核算基础权重、视觉输入和可选 DFlash 草稿模型的开销。24 GB 显卡的示例需要量化，不能直接套用于 BF16 权重。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) |
| 变体 | BF16 本仓；[GGUF](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF)；[DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant)；[ExecuTorch PTE](https://huggingface.co/meta-models/Muse-Glimmer-30B-ExecuTorch-PTE) |
| 许可证 | [Apache 2.0](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/LICENSE) |
| 发布日期 | 2026-08（模型卡只写到月；HF `createdAt` 2026-08-09） |
| `model_type` | `muse_glimmer`（文本 `muse_glimmer_text`，视觉 `muse_glimmer_vision`） |
| 推理依赖 | 官方文档：transformers ≥ 5.15，原生 `MuseGlimmerForConditionalGeneration`，更早版本会要 `trust_remote_code`。vLLM / SGLang 有架构实现；llama.cpp 走 GGUF；ExecuTorch 走 PTE。config 写入 `transformers_version` `5.15.0.dev0` |

## 模块结构

```mermaid
flowchart TB
    IMG["图像"] --> VIT["ViT-G/14 感知编码器 50 层"]
    VIT --> PROJ["投影 4096 到 6144"]
    TOK["文本 token"] --> EMB["词嵌入"]
    PROJ --> LLM["52 层稠密 Transformer"]
    EMB --> LLM
    subgraph LAY["文本层循环"]
        SWA["3 层滑动窗口注意力"] --> FULL["1 层全局注意力且无 RoPE"]
    end
    LLM --> NORM["最终 RMSNorm"] --> HEAD["输出头"]
    LLM -.-> DRAFT["DFlash 草稿头 5 层"]
```

稠密因果 Transformer + 独立感知编码器（perception encoder，白话：专门看图的 ViT，不跟语言模型抢同一套权重）。文本 52 层按 `[sliding, sliding, sliding, full]` 循环：`text_config.layer_types` 与 `layer_rope_theta` 对齐，全局层 `rope_theta=0`（NoPE）。滑动窗口 2048。门控注意力（gated attention，白话：每个头多一道阀门，决定这次看多少）。视觉 50 层，窗口/全注意也按 4 拍循环，最后一层是全注意。DFlash 草稿头在独立仓库：5 层、块长 16，从目标模型第 1/13/25/37/49 层抽隐状态。

官方口径：总参约 29.6B **含** 视觉编码器，不是 30B 再加 1.8B。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 52 | 文本骨干 |
| 隐藏维 | `text_config.hidden_size` | 6656 | |
| 注意力头 | `text_config.num_attention_heads` | 32 | |
| KV 头 | `text_config.num_key_value_heads` | 2 | GQA 16:1 |
| 头维 | `text_config.head_dim` | 128 | |
| 注意力类型 | `text_config.layer_types` | 39 滑动 + 13 全局 | 每 4 层 1 次全注意 |
| 滑动窗口 | `text_config.sliding_window` | 2048 | 局部层 |
| 位置编码 | `text_config.layer_rope_theta` / `rope_parameters` | 全局层为 0；其余 500000 | 只给局部层 RoPE |
| 专家数 | 无 | 无 | 稠密，非 MoE |
| 稠密 FFN 中间维 | `text_config.intermediate_size` | 19968 | SwiGLU |
| 词表 | `text_config.vocab_size` | 202048 | 20 万 BPE + 2048 特殊符号 |
| 上下文 | `text_config.max_position_embeddings` | 131072 | 卡上写 131072+ |
| 激活函数 | `text_config.hidden_activation` | `silu` | |
| 归一化 | `text_config.rms_norm_eps` / `post_norm_eps` | 1e-05 / 1e-08 | RMSNorm |
| QK 缩放 | `text_config.qk_scale_factor` | 3.87 | 门控注意力相关 |
| logit 软封顶 | `text_config.final_logit_softcapping` | 20.0 | 输出logits 压缩 |
| 投影 | `projector_hidden_size` / `out_hidden_size` | 4096 / 6144 | 视觉→文本 |
| 视觉层 / 宽 | `vision_config.num_hidden_layers` / `hidden_size` | 50 / 1536 | ViT-G/14 |
| 视觉 FFN | `vision_config.intermediate_size` | 8960 | |
| 视觉 patch | `vision_config.patch_size` / `patch_temporal` | 14 / 2 | 空间 14，时间 2 帧 |
| 草稿头层数 | assistant `num_hidden_layers` / `block_size` | 5 / 16 | DFlash 块扩散 |
| 精度 | `dtype` | `bfloat16` | 本仓 BF16 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 约 29.6B | 官方模型卡，**含**视觉编码器 |
| 每 token 激活 | 约 29.6B | 稠密，全激活 |
| 输入嵌入 | 1.345B | 估算：`202048 × 6656`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 1.345B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.0579B | 估算：GQA Q/K/V/O；未含门控额外矩阵 |
| 52 层注意力 | 3.01B | 估算 |
| 单层 FFN | 0.399B | 估算：`3 × 6656 × 19968` |
| 52 层 FFN | 20.73B | 估算 |
| 门控注意力附加 | 约 1.42B | 估算：每层再加一组与 Q 同尺寸的门；加上后 LLM≈27.85B |
| 视觉编码器 | 约 1.8B | 官方 ViT-G/14；估算 50×（4×1536² + 2×1536×8960）≈1.85B |
| DFlash 草稿头 | 未公开单独数字 | assistant 仓 1 个 5.1 GB BF16 分片，约 2.5B 量级估算 |

LLM 无门控约 26.4B，加门控约 27.9B，再加视觉 1.8B ≈ 29.7B，与官方 29.6B 差约 0.1B。谱系文档若把「30B 稠密 + 1.8B 视觉」相加会重复计算。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 2（本仓 BF16） |
| 总体积 | 59.6 GB |
| 精度变体 | BF16 本仓；GGUF `Q4_K_M` 16.76 GB + `Q4_K_XL` 19.65 GB + mmproj 1.40 GB + dflash 1.63 GB；assistant BF16 5.1 GB；ExecuTorch 16 套 Metal/CUDA PTE |
| 加载显存（估算） | BF16 权重约 60 GB，官方对标 64GB 卡微调；K-Quant-17GB 目标 24GB，K-Quant-Dynamic 目标 32GB，需同时给 KV、视觉、草稿头留余量 |

## 技术细节

1. Meta 第一次用 Apache 2.0 放权重，且不带 Llama 冠名。从闭源 Muse Spark 蒸馏，面向本地 Agent。[模型卡](https://huggingface.co/meta-models/Muse-Glimmer-30B)；[研究博客](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)。
2. 感知编码器是冻结的 ViT-G/14，约 1.8B、50 层、宽 1536、patch 14；最大每图 4096 视觉 token。视频按逐帧处理，未针对视频优化。[模型卡](https://huggingface.co/meta-models/Muse-Glimmer-30B)。
3. DFlash（块扩散投机解码，白话：实习生一次猜 16 个字，正模并行核对）：草稿 5 层、滑动窗口、GQA 32/8，对齐目标层 `{1,13,25,37,49}`。[模型卡](https://huggingface.co/meta-models/Muse-Glimmer-30B)；[assistant config](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant/blob/main/config.json)。
4. 文本层循环与 Llama 4 的 NoPE 思路类似，但这里是稠密模型：全局层关掉 RoPE（`layer_rope_theta=0`），局部层窗口 2048。另有门控注意力与 `final_logit_softcapping=20`。config `layer_types` / `layer_rope_theta`。
5. 推理强度写在系统提示 `Reasoning strength: low/medium/high/xhigh`。采样官方建议 temperature 1.0、top_p 0.95、top_k 64。[模型卡](https://huggingface.co/meta-models/Muse-Glimmer-30B)。
6. 知识截止 2026-01-04。官方文档要求 transformers ≥ 5.15，否则会提示 `trust_remote_code`。[Get the model](https://ai.developer.meta.com/docs/muse-glimmer/get-the-model)。

## 结构化输出与系统提示

该版本的模型说明新增了技术报告的引用。新增的 `render_response_format` 在 `response_format.type` 为 `json_schema` 时，把用户要求的 Schema 放进系统提示。模板同时处理默认系统提示和显式系统消息。

如果服务层本来就向系统提示附加 Schema，升级时应核对是否重复拼接。比较两种系统消息下的请求前缀，再对返回结果做独立的 JSON 校验。

2026 年 12 月 14 日依据官方提交 `1297fd7dfe` 的[README.md](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1297fd7dfeac4598948a5d15886968435c81c2b7/README.md)、[chat_template.jinja](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1297fd7dfeac4598948a5d15886968435c81c2b7/chat_template.jinja) 核对。

## 和同类比

- 相对 Llama 4：Glimmer 是 Apache 小稠密，可 24–32GB 本地跑；Llama 4 是社区许可 MoE，旗舰线已转到闭源 Spark。
- 相对 Gemma 4 31B / Qwen 3.6 27B：官方卡把 Glimmer 当同档 Agent 对照，强调工具调用和失败恢复，不是拼总参。
- 相对 Phi-4：Phi-4 是 14B 文本推理、MIT、16K；Glimmer 是多模态 Agent、128K、带草稿头。
- 不要把 Spark 当可下载基座。能私有化的是这一档 30B。

## 来源

- [config.json](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/config.json)
- [模型卡 README](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- [LICENSE](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/LICENSE)
- [Introducing Muse Glimmer](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)
- [Get the model（transformers ≥ 5.15）](https://ai.developer.meta.com/docs/muse-glimmer/get-the-model)
- [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF)
- [assistant / DFlash](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant)
- [ExecuTorch PTE](https://huggingface.co/meta-models/Muse-Glimmer-30B-ExecuTorch-PTE)
- [DFlash 论文 arXiv:2602.06036](https://arxiv.org/abs/2602.06036)
