# Gemma 4 26B-A4B（google/gemma-4-26B-A4B）

Google 公布的 Gemma 4 26B-A4B 总参数为 25.2B，每个 token 激活 3.8B。路由器从 128 个专家中选择 8 个，另有一个共享专家。与 31B 稠密版相比，计算量的差距大于常驻权重的差距。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [google/gemma-4-26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B)（`google/gemma-4-26b-a4b` 指向同一仓） |
| 变体 | 本仓库预训练 BF16；指令档 [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)；另有 it 的 QAT GGUF |
| 许可证 | [Apache 2.0](https://ai.google.dev/gemma/docs/gemma_4_license)（根目录无 LICENSE 文件） |
| 发布日期 | 2026-04-02（[Gemma 4 博客](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)；HF `createdAt` 2026-03-12） |
| `model_type` | `gemma4`（`text_config.model_type` = `gemma4_text`） |
| 推理依赖 | 与 31B 相同：最新 transformers + `AutoModelForMultimodalLM`。config `transformers_version` 5.5.0.dev0。未使用 `trust_remote_code`。vLLM / SGLang 已支持，见 [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html) |

## 模块结构

```mermaid
flowchart TB
    IMG["图像"] --> VE["视觉编码器 27 层"]
    VE --> POOL["池化到约 280 个软 token"]
    TXT["文本 token"] --> EMB["词嵌入 权重共享到输出头"]
    POOL --> FUSE["拼进文本序列"]
    EMB --> FUSE
    FUSE --> STK["30 层 每 6 层一组"]
    subgraph GRP["五局部加一全局"]
        S["滑动窗口 1024 共 25 层"] --> MOE["每层 MoE 128 选 8 加 1 共享"]
        G["全局注意力 共 5 层"] --> MOE
    end
    STK --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头 与嵌入共享"]
```

`text_config.layer_types`：25 层滑动 + 5 层全注意力，仍是 5 比 1，最后一层全局。`enable_moe_block` 为 true。视觉块与 31B 同结构（27 层、1152 维、每图 280 token）。`audio_config` 为 null。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 30 | 官方表 30；31B 的一半 |
| 隐藏维 | `text_config.hidden_size` | 2816 | 窄于 31B 的 5376 |
| 注意力头 | `text_config.num_attention_heads` | 16 | `head_dim` 256 |
| KV 头 | `text_config.num_key_value_heads` | 8 | 局部 GQA |
| 全局 KV | `text_config.num_global_key_value_heads` / `global_head_dim` | 2 / 512 | 统一 KV |
| 注意力类型 | `text_config.layer_types` / `sliding_window` | 25 局部 + 5 全局；窗口 1024 | 与 31B 同比例 |
| MoE 开关 | `text_config.enable_moe_block` | true | 31B 为 false |
| 专家数 | `text_config.num_experts` | 128 | |
| 每 token 激活专家 | `text_config.top_k_experts` | 8 | 模型卡写 8 active / 128 total |
| 共享专家 | 模型卡写 1；config 无 `n_shared_experts` | 1（官方） | `intermediate_size`=2112，约为 `moe_intermediate_size` 的 3 倍，是否即共享专家宽：**估算/未核实字段对应** |
| 专家中间维 | `text_config.moe_intermediate_size` | 704 | |
| 稠密/共享中间维 | `text_config.intermediate_size` | 2112 | 见上 |
| 词表 | `text_config.vocab_size` | 262144 | 与 31B 相同 |
| 上下文 | `text_config.max_position_embeddings` | 262144 | 256K |
| 位置编码 | `text_config.rope_parameters` | 全局 p-RoPE θ=1e6、`partial_rotary_factor` 0.25；局部 θ=1e4 | 同 31B |
| 激活函数 | `text_config.hidden_activation` | `gelu_pytorch_tanh` | |
| 归一化 | `text_config.rms_norm_eps` | 1e-06 | RMSNorm |
| 精度 | `dtype` | `bfloat16` | |
| logits 软封顶 | `text_config.final_logit_softcapping` | 30.0 | |
| 嵌入绑定 | `tie_word_embeddings` | true | |
| 视觉 | `vision_config.*` | 与 31B 同：27 层、1152、4304、patch 16 | 官方视觉约 550M |
| 架构名 | `architectures` | `Gemma4ForConditionalGeneration` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 25.2B | 官方模型卡 |
| 每 token 激活 | 3.8B | 官方；「A4B」指激活约 4B |
| 输入嵌入 | 0.738B | 估算：`262144 × 2816`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（共享） | 0 | `tie_word_embeddings=true`，不另计 |
| 单个路由专家 | 5.95M | 估算：`3 × 2816 × 704` |
| 全部路由专家 | 22.84B | 估算：`30 × 128 × 5.95M` |
| 共享专家 | 0.54B 或 0.18B | 估算：若共享走 `intermediate_size` 2112，则 `30 × 3 × 2816 × 2112`=0.54B；若与路由专家同宽则为 0.18B。官方只写存在 1 个共享，未给中间维 |
| 视觉编码器 | 官方约 550M | 与 31B 同行 |
| MTP 层 | 无 | |

路由专家 22.84 + 嵌入 0.74 + 视觉 0.55 + 注意力/共享 ≈ 25B，与 25.2B 对齐。激活：8 个路由专家 ×30 层 = 1.43B，再加共享、注意力、绑定嵌入是否计入激活，官方未拆；保留 3.8B。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 2 |
| 总体积 | 51.6 GB（`_status.json`） |
| 精度变体 | 本仓库 BF16；it / QAT-GGUF 在独立仓库 |
| 加载显存（估算） | 权重约 52 GB。推理激活 3.8B，官方称延迟接近 4B 稠密，比 31B 快。KV 形态与 31B 相同，只是层数减半、头更少 |

## 技术细节

1. Gemma 家族第一个开源 MoE。来源：[Gemma 4 博客](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)、HF 模型卡。
2. 「A」= active parameters。来源：模型卡 MoE 表。
3. 注意力布局与 31B 相同的 5 比 1 局部/全局，不是「MoE 就改注意力」。来源：`layer_types`。
4. 文+图、无音频，与 31B 相同。来源：模型卡 Supported Modalities。
5. 与 31B 共用同一套视觉编码器规格。来源：`vision_config` 与官方 ~550M。
6. Apache 2.0，和 Gemma 1–3n 的 Terms of Use 不是同一份合同。来源：[许可证页](https://ai.google.dev/gemma/docs/gemma_4_license)。

## 和同类比

- 相对 31B：同许可、同 256K、同视觉；26B 用稀疏换速度，31B 用稠密换微调底子。官方 Arena 名次是厂商引用，独立协议复现未核实。
- 相对 gpt-oss-120b：激活同在数 B 级；Gemma 有视觉和 256K，gpt-oss 有 MXFP4 和 Harmony 工具链。
- 相对 Qwen3.5：Qwen 512 专家、397B 总参；Gemma 26B 是单卡 MoE，不是云旗舰替代。

## 来源

- [config.json](https://huggingface.co/google/gemma-4-26B-A4B/blob/main/config.json)
- [模型卡 README](https://huggingface.co/google/gemma-4-26B-A4B)
- [Gemma 4 许可证 Apache 2.0](https://ai.google.dev/gemma/docs/gemma_4_license)
- [Gemma 4 博客 2026-04-02](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Gemma 4 Technical Report arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)
