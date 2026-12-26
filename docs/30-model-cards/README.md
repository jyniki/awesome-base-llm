# 30 模型架构

本层按模型拆架构（模块、超参、参数量、权重、推理依赖），数据来自 Hugging Face 一手 config；横向的架构演进路线见 [架构路线](../10-routes/architecture.md)。

原始配置来自各仓库的 `config.json`，Mistral Large 3 和 Large 4 使用 `params.json`。仓库内的 `api.json` 记录采集时的版本和模型卡元数据。

`data/models.yaml` 由 `python3 tools/build_models_yaml.py` 从 `data/models/*.yaml` 按厂商、slug 排序生成。选型脚本、对照表、单卡核对都读这一份，不要手改合并文件。下表由同一脚本 `--markdown-table` 产出，与 yaml 一致。

## 核对范围

2026-12-26 新增六个变体。日期区分发布公告与官方仓库的权重提交，不能用仓库创建时间代替。各卡列出配置、权重和许可来源；新结构的推理差异见[技术趋势](../00-overview/trends.md)。

2026 年 12 月 14 日核对了 18 个官方仓库的公开元数据。本地配置逐字节计算出的 Git blob 对象 ID 与官方仓库文件树中的 ID 全部一致。两份 Llama 4 配置的匿名下载返回 401，Muse Glimmer 此次请求返回 403。这三项通过公开的对象 ID 核对。配置一致不能代表同仓库其他文件没有更新。发布日期依据厂商资料，许可证名称需结合专用名称或许可原文确认。

运行 `python3 tools/check_models.py` 可离线复核以下项目。

- 从配置快照读取文本骨干层数、隐藏维、注意力头与 KV 头、词表、位置上限，以及 MoE 专家数与每 token 选择数。
- 核对各篇模型卡中的层数、隐藏维、位置上限和仓库、日期信息，检查汇总 YAML、索引主表及站点导航。
- 从本地上游元数据复核仓库标识、访问状态与许可证名称，再用 `tools/estimate.py` 重算每个模型的权重、缓存、固定状态和卡数，核对[显存表](../50-inference/memory-kv-cache.md)。
- 口径差异仍需人工核对。例如配置中的位置上限、厂商声明的支持窗口与实际任务的有效长度要分别看。许可证条款和实测吞吐不由此脚本判断。

## 主表

| 模型 | 厂商 | 层数 | 隐藏维 | 注意力类型 | 专家数 → 每 token 激活 | 总参 → 激活 | 上下文（原生） | 权重精度 | 分片数·体积 | 许可证 | gated | 详见 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 32B | Ai2 | 64 | 5120 | GQA + sliding/full | 稠密 | 32B → 32B | 65,536 | BF16 | 14 · 64.5 GB | Apache 2.0 | 否 | [OLMo 3 32B](./olmo-3-32b.md) |
| DeepSeek-V4-Flash | DeepSeek | 43 | 4096 | CSA + HCA | 256 → 6 | 284B → 13B | 1M | FP4 experts + FP8 mixed | 46 · 159.6 GB | MIT | 否 | [DeepSeek-V4-Flash](./deepseek-v4-flash.md) |
| DeepSeek-V4-Pro | DeepSeek | 61 | 7168 | CSA + HCA | 384 → 6 | 1.6T → 49B | 1M | FP4 experts + FP8 mixed | 64 · 864.7 GB | MIT | 否 | [DeepSeek-V4-Pro](./deepseek-v4-pro.md) |
| DeepSeek-V4.1-Flash-1214 | DeepSeek | 40 | 5120 | CSA2 + SWA | 384 → 6 | 552B → 16B | 1M | FP4 experts + FP8 mixed | 48 · 510.3 GB | MIT | 否 | [DeepSeek-V4.1-Flash-1214](./deepseek-v4.1-flash-1214.md) |
| Gemma 4 26B-A4B | Google DeepMind | 30 | 2816 | local sliding + global GQA unified-KV | 128 → 8 | 25.2B → 3.8B | 262,144 | BF16 | 2 · 51.6 GB | Apache 2.0 | 否 | [Gemma 4 26B-A4B](./gemma-4-26b-a4b.md) |
| Gemma 4 31B | Google DeepMind | 60 | 5376 | local sliding + global GQA unified-KV | 稠密 | 30.7B → 30.7B | 262,144 | BF16 | 2 · 62.5 GB | Apache 2.0 | 否 | [Gemma 4 31B](./gemma-4-31b.md) |
| Llama 4 Maverick | Meta | 48 | 5120 | GQA + iRoPE | 128 → 1 | 400B → 17B | 1M | BF16 | 55 · 803.2 GB | Llama 4 Community License | 是 | [Llama 4 Maverick](./llama-4-maverick.md) |
| Llama 4 Scout | Meta | 48 | 5120 | GQA + iRoPE | 16 → 1 | 109B → 17B | 10M | BF16 | 50 · 217.3 GB | Llama 4 Community License | 是 | [Llama 4 Scout](./llama-4-scout.md) |
| Muse Glimmer 30B | Meta | 52 | 6656 | GQA + sliding/full + gated attention | 稠密 | 29.6B → 29.6B | 131,072 | BF16 | 2 · 59.6 GB | Apache 2.0 | 否 | [Muse Glimmer 30B](./muse-glimmer-30b.md) |
| Phi-4 | Microsoft | 40 | 5120 | GQA | 稠密 | 14B → 14B | 16,384 | BF16 | 6 · 29.3 GB | MIT | 否 | [Phi-4](./phi-4.md) |
| MiniMax-M3 | MiniMax | 60 | 6144 | GQA + MSA | 128 → 4 | 428B → 23B | 1M | BF16 | 59 · 854.2 GB | MiniMax Community License | 否 | [MiniMax-M3](./minimax-m3.md) |
| MiniMax-M3.1-Flash | MiniMax | 60 | 6144 | GQA + MSA | 128 → 4 | 428B → 23B | 1M | NVFP4 experts + MXFP8 | 49 · 252.4 GB | MiniMax Community License | 否 | [MiniMax-M3.1-Flash](./minimax-m3.1-flash.md) |
| Mistral Large 3 | Mistral | 61 | 7168 | MLA | 128 → 4 | 675B → 41B | 294,912 | FP8 | 272 · 681.5 GB | Apache 2.0 | 否 | [Mistral Large 3](./mistral-large-3.md) |
| Mistral-Large-4 (NVFP4) | Mistral | 72 | 6144 | MLA + DSA + KV sharing | 128 → 4 | 1T → 52B | 1M | NVFP4 experts + FP8 | 32 · 610.0 GB | Mistral Ecosystem Open-Weight License | 否 | [Mistral-Large-4 (NVFP4)](./mistral-large-4.md) |
| Kimi-K3 | Moonshot | 93 | 7168 | KDA + Gated MLA | 896 → 16 | 2.8T → 104B | 1M | MXFP4 weights / MXFP8 activations | 96 · 1560.9 GB | Kimi K3 License | 否 | [Kimi-K3](./kimi-k3.md) |
| Kimi-K3.1-Pro | Moonshot | 93 | 7168 | KDA + Gated DSA | 896 → 16 | 2.8T → 104B | 1M | MXFP4 weights / MXFP8 activations | 96 · 1561.3 GB | Kimi K3.1-Pro License | 否 | [Kimi-K3.1-Pro](./kimi-k3.1-pro.md) |
| Nemotron 3 Nano | NVIDIA | 52 | 2688 | Mamba-2 + GQA + MoE | 128 → 6 | 31.6B → 3.2B | 262,144 | BF16 | 13 · 63.2 GB | NVIDIA Nemotron Open Model License | 否 | [Nemotron 3 Nano](./nemotron-3-nano.md) |
| gpt-oss-120b | OpenAI | 36 | 2880 | GQA + sliding/full + attention sink | 128 → 4 | 116.83B → 5.13B | 131,072 | MXFP4 | 22 · 130.5 GB | Apache 2.0 | 否 | [gpt-oss-120b](./gpt-oss-120b.md) |
| Qwen3.5-397B-A17B | Qwen | 60 | 4096 | Gated DeltaNet + Gated Attention GQA | 512 → 10 | 397B → 17B | 262,144 | BF16 | 94 · 806.8 GB | Apache 2.0 | 否 | [Qwen3.5-397B-A17B](./qwen3.5-397b-a17b.md) |
| Qwen3.8-2.4T-A95B | Qwen | 92 | 8192 | Gated DeltaNet + Gated Attention GQA | 512 → 10 | 2.4T → 95B | 262,144 | BF16 | 213 · 4892.4 GB | Qwen3.8-Max License | 否 | [Qwen3.8-2.4T-A95B](./qwen3.8-2.4t-a95b.md) |
| Qwen4-35B-A3B | Qwen | 40 | 2048 | Gated DeltaNet + QSA | 256 → 8 | 35B → 3B | 1M | BF16 | 33 · 113.6 GB | Apache 2.0 | 否 | [Qwen4-35B-A3B](./qwen4-35b-a3b.md) |
| Hy4-preview | Tencent Hunyuan | 78 | 6144 | Gated DSA | 256 → 8 | 770B → 49B | 1M | BF16 | 131 · 1560.0 GB | Apache-2.0 | 否 | [Hy4-preview](./hy4-preview.md) |
| GLM-5.3 | Zhipu / Z.AI | 78 | 6144 | MLA + DSA | 256 → 8 | 744B → 40B | 1M | FP8 | 141 · 755.6 GB | GLM-5.3 License | 否 | [GLM-5.3](./glm-5.3.md) |
| GLM-5.4 | Zhipu / Z.AI | 78 | 6144 | Loop + Indexed MLA | 256 → 8 | 744B → 40B | 1M | MXFP8 | 282 · 780.2 GB | GLM-5.4 License | 否 | [GLM-5.4](./glm-5.4.md) |

总参 → 激活取官方骨干口径（Nemotron 取家族页 31.6B / 3.2B，本卡另写 30B / 3.5B）。上下文（原生）取 `max_position_embeddings`。Muse 卡面写 131,072+。Mistral 卡面写 256K，本列是 `params.json` 的 294,912。

## 注意力层排布

横向比「稀疏 / 线性层数 对 全注意力层数」。K3 是 69 层 KDA 对 24 层门控 MLA；Qwen3.8 是 69 对 23；gpt-oss 18 对 18；Gemma 4 31B 是 50 滑动对 10 全局；Muse 按 3 滑动 + 1 全注意循环；Nemotron 是 23 层 Mamba-2 对 6 层 GQA。

```mermaid
flowchart LR
    subgraph mix["稀疏或线性 对 全注意"]
        K3["K3 69 对 24"]
        Q38["Qwen3.8 69 对 23"]
        OSS["gpt-oss 18 对 18"]
        G4["Gemma 4 50 对 10"]
        MU["Muse 3 对 1 循环"]
        N3["Nemotron Mamba 23 对 GQA 6"]
    end
```

同图未画、但同属混合排布的还有：Qwen3.5 45 对 15、MiniMax-M3 57 MSA 对 3 GQA、OLMo 3 48 对 16、Gemma 4 26B-A4B 25 对 5。V4 / GLM-5.3 / Hy4 / Large 3 是全层 CSA-HCA、MLA-DSA 或 MLA，没有「每隔几层插一块全注意」的比例。

## 读法提示

1. **HF 计参 vs 官方骨干。** `safetensors.total` 常把 MTP 层、视觉编码器算进去，官方总参常常只报文本骨干。V4-Flash 是 290.9B 对 284B；Hy4 是 780B 对 770B，多的是 MTP。Muse 官方约 29.6B **含** 约 1.8B 视觉编码器，不要再加一次。
2. **`max_position_embeddings` ≠ 有效上下文。** 这是位置表长度。Scout 写成 10M，有效长度未核实。Qwen 用 YaRN 扩到 1,010,000 要在推理时覆盖 `rope_parameters`。Mistral Large 3 卡面 256K，`params.json` 为 294912。
3. **Llama 4 官方仓 gated，config 由用户授权后下载；差异见 config.mirror.unsloth.json。** 无 token 时 raw 仍 401（`config_json_raw_fetch`）。参数口径与许可证仍引 Meta 官方卡。

## 参数量拆分方法

各篇「参数量拆分」表引用本节。估算标「估算」；与官方对不上时两者都留。

| 模块 | 公式 | 说明 |
| --- | --- | --- |
| 输入嵌入 | `vocab_size × hidden_size` | yaml `params.embedding_b` |
| 输出头 | `vocab_size × hidden_size` 或 `0` | 不共享时与输入嵌入同宽；`tie_word_embeddings=true` 时为 0，yaml `params.output_head_b` |
| 单个专家 | `3 × hidden_size × moe_intermediate_size` | SwiGLU / 门控：up、gate、down 三矩阵 |
| 单个专家 `relu2` | `2 × hidden_size × moe_intermediate_size` | Nemotron 3 Nano 用两矩阵才能对上家族页 31.6B |
| 全部路由专家 | `moe层数 × routed_experts × 单专家` | 稠密 FFN 层不计入 |
| 共享专家 | `moe层数 × shared_experts × 单专家` | 共享专家中间维若不同，换成它自己的宽 |
| GQA 单层注意力 | `hidden × (heads + 2 × kv_heads) × head_dim + heads × head_dim × hidden` | Q、K、V、O；`head_dim` 取 config，缺省 `hidden / heads` |
| MLA 单层注意力 | `hidden×q_lora + q_lora×heads×qk_dim + hidden×(kv_lora+rope) + kv_lora×heads×(nope+v) + heads×v_dim×hidden` | 对应 `q_a` / `q_b` / `kv_a` / `kv_b` / `o_proj`；门控、索引器另加 |

KDA、Gated DeltaNet、Mamba-2、视觉编码器没有统一短公式，拆分写在各卡。GPT-oss 官方 Table 1 已给模块数，估算只用来交叉验证。
