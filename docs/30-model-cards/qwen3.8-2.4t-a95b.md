# Qwen3.8-2.4T-A95B（Qwen/Qwen3.8-2.4T-A95B）

Qwen3.8-2.4T-A95B 是纯文本混合专家模型，总参数约 2.4T，每个 token 激活约 95B。92 层分为 23 组，每组前三层采用 Gated DeltaNet，第四层采用门控注意力。缓存预算由每条序列的固定状态与随历史长度增长的 KV 两部分组成。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) |
| 变体 | 本仓库 BF16；另有 [Qwen3.8-2.4T-A95B-FP8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8)。云上 Max 另带视觉、可关思考、默认 1M，与这份权重不是同一份货 |
| 许可证 | [Qwen3.8-Max License](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE) |
| 发布日期 | 2026-08-12（HF `lastModified`；仓库 `createdAt` 为 2026-08-08。云 Max 博客为 2026-08-03） |
| `model_type` | `qwen3_5_moe_text` |
| 推理依赖 | 模型卡主推 SGLang / vLLM / TokenSpeed；config `transformers_version` 为 4.57.3，未写最低版本。加载示例未使用 `trust_remote_code` |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> STK["92 层 共 23 个循环"]
    subgraph CYCLE["一个循环"]
        D1["Gated DeltaNet 加 MoE"] --> D2["Gated DeltaNet 加 MoE"]
        D2 --> D3["Gated DeltaNet 加 MoE"]
        D3 --> FA["门控注意力加 MoE"]
    end
    STK --> MTP["MTP 一层"]
    MTP --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头"]
```

`layer_types` 为 3 层 `linear_attention` 加 1 层 `full_attention` 循环，共 69 层线性注意力、23 层全注意力。每层后面都是 MoE，没有单独的稠密 FFN 段。多 token 预测（Multi-Token Prediction，MTP，白话：训练时一次多猜几个后续 token，推理可当草稿层）`mtp_num_hidden_layers` 为 1。纯文本，无视觉编码器。模型卡写思考不可关、不接受多模态输入。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 92 | 23 个四层循环 |
| 隐藏维 | `hidden_size` | 8192 | 残差流宽度 |
| 注意力头 | `num_attention_heads` | 64 | 仅全注意力层的 Q 头 |
| KV 头 | `num_key_value_heads` | 4 | 分组查询注意力（Grouped-Query Attention，GQA，白话：多个人看同一份笔记） |
| 注意力类型 | `layer_types` / `full_attention_interval` | 69×`linear_attention` + 23×`full_attention`；间隔 4 | 线性层是门控 Delta 网络（Gated DeltaNet，白话：用一组会衰减的状态记住过去，不必每次跟所有字两两打分） |
| 线性注意力头 | `linear_num_value_heads` / `linear_num_key_heads` | 128 / 16 | 模型卡：V 128、QK 16 |
| 线性头维 | `linear_value_head_dim` / `linear_key_head_dim` | 128 / 128 | 与 `head_dim` 256 不是同一套 |
| 卷积核 | `linear_conv_kernel_dim` | 4 | DeltaNet 短卷积 |
| 全注意力头维 | `head_dim` | 256 | 模型卡 RoPE 维 64，对应 `partial_rotary_factor` 0.25 |
| 输出门 | `attn_output_gate` / `output_gate_type` | true / `swish` | 全注意力输出再乘一门 |
| 专家数 | `num_experts` | 512 | 每层路由专家 |
| 每 token 激活专家 | `num_experts_per_tok` | 10 | 模型卡另加 1 个共享专家 |
| 共享专家 | `shared_expert_intermediate_size` | 2048 | 无 `n_shared_experts` 字段；模型卡写 1 个共享 |
| 专家中间维 | `moe_intermediate_size` | 2048 | SwiGLU 中间宽 |
| 稠密 FFN 中间维 | 无 `intermediate_size` | 未公开 | 全部层走 MoE |
| 词表 | `vocab_size` | 248320 | 模型卡写 padded |
| 上下文 | `max_position_embeddings` | 262144 | 模型卡：原生 262,144，可扩到 1,010,000。config 的 `rope_parameters.rope_type` 为 `default`，本仓库未写入 YaRN |
| 位置编码 | `rope_parameters.rope_theta` / `partial_rotary_factor` | 10000000 / 0.25 | 只转头维的四分之一 |
| 激活函数 | `hidden_act` | `silu` | MoE 里的 SwiGLU |
| 归一化 | `rms_norm_eps` | 1e-06 | RMSNorm（均方根归一化，白话：按向量长度缩放，不减均值） |
| 精度 | `dtype` | `bfloat16` | 无 `quantization_config` |
| MTP | `mtp_num_hidden_layers` | 1 | `mtp_use_dedicated_embeddings` 为 false |
| 路由辅助损失 | `router_aux_loss_coef` | 0.001 | 训练用；推理无关 |
| 架构名 | `architectures` | `Qwen3_5MoeForCausalLM` | 与 3.5 文本骨架同族 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 2.4T | 官方，模型卡 |
| 每 token 激活 | 95B | 官方，模型卡 |
| 输入嵌入 | 2.03B | 估算：`248320 × 8192`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 2.03B | 估算：同宽，`tie_word_embeddings=false` |
| 单个专家 | 50.3M | 估算：`3 × hidden_size × moe_intermediate_size` = 3 × 8192 × 2048 |
| 全部路由专家 | 2371B | 估算：`92 × 512 × 50.3M` |
| 全部共享专家 | 4.63B | 估算：按每层 1 个共享、尺寸同路由专家，`92 × 50.3M` |
| 单层全注意力 | 约 285M，若计入输出门约 419M | 估算：Q/O = `hidden × heads × head_dim`，K/V = `hidden × kv_heads × head_dim`；输出门权重未在 config 拆开，按再加一路 Q 维投影计 |
| 单层线性注意力 | 约 302M | 估算：输入投影 `hidden × (2 × 16 × 128 + 128 × 128)` + 输出 `16384 × hidden`；卷积与门控未计入 |
| 视觉编码器 | 无 | 纯文本 |
| MTP 层 | ≈26.12B（估算，见 tools/estimate_mtp.py） | index 有 `mtp.layers.0`；按 1 层 GQA + 512+1 专家 SwiGLU + eh_proj。是否计入官方 2.4T 未核实 |

估算把路由专家、共享专家、嵌入对上后约 2380B，余下注意力、卷积、MTP、归一化等，与官方 2.4T 同量级。激活 95B 无法从 config 精确复现，保留官方数。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 213（`model-00001-of-00213` …） |
| 总体积 | 4892.4 GB（`_status.json`，按 1e9 字节） |
| 精度变体 | 本仓库 BF16；同系列 FP8 在独立仓库 |
| 加载显存（估算） | 权重约 4.9 TB，需多机专家并行。全注意力 KV 只在 23 层：batch=1、长 262144、BF16 约 `2 × 23 × 4 × 256 × 262144 × 2` ≈ 25 GB；线性层不存全量 KV。长到 1M 时 KV 再按长度线性放大 |

## 技术细节

1. 开源卡是纯文本、思考常开。云 Max 才有视觉、可关思考、默认 1M。来源：[模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)。
2. 思考深度用 `reasoning_effort`：`xhigh`（默认）/ `medium` / `low`；`preserve_thinking` 默认开。来源：同上。
3. 线性层状态用 `mamba_ssm_dtype`=`float32`。来源：`config.json`。
4. 许可证不是 Apache：月活超 1 亿或月收入超 2000 万美元须显著展示模型名；连续 12 个月集团收入超 5000 万美元且做 MaaS / AI 工作助手，商用前要另签。来源：[LICENSE](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE)。
5. 采样官方建议 `temperature=1.0, top_p=0.95, top_k=20`。来源：模型卡 Best Practices。
6. 1M 场景建议推理内容上限 262,144、最终回答 131,072。来源：同上。扩到 1,010,000 的具体 RoPE 改写未写入本仓库 config。

## 对话模板与监督边界

新版不再在 `tokenizer_config.json` 内嵌对话模板。独立的 `chat_template.jinja` 将助手正文、按条件保留的推理内容、工具调用和 `<|im_end|>` 放进 `generation` 区间。助手角色前缀和结束后的换行位于区间外。

分词配置新增 `response_template`，定义推理、工具调用及正文的拆分方式。部署时应一起检查两个文件。若训练使用模板产生助手掩码，可用一次带工具调用的对话逐位置检查角色前缀与结束符。

2026 年 12 月 14 日依据官方提交 `4f885e51d6` 的[chat_template.jinja](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/chat_template.jinja)、[tokenizer_config.json](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/tokenizer_config.json) 核对。

## 和同类比

- 相对 [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)：同一套 3 比 1 混合注意力和 512 专家，3.8 把隐藏维从 4096 拉到 8192、层数 60→92，并砍掉视觉。
- 相对 [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)：两边都打长程编码代理；GLM 用 DSA 稀疏注意力 + 自定义 GLM-5.3 License，Qwen3.8 用线性注意力换长上下文吞吐，许可证阈值更低就会触发展示/另签。
- 相对 [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)：gpt-oss 是 Apache、单卡 80GB、激活 5.1B；3.8 是集群旗舰。
- 不要把云 Max 榜分直接当成这份权重的分数。

## 来源

- [config.json](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json)
- [模型卡 README](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)
- [Qwen3.8-Max License](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE)
- [Qwen3.8-Max 博客](https://qwen.ai/blog?id=qwen3.8)
- [vLLM Qwen3.8 Recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-2.4T-A95B)
- [SGLang Qwen3.8 Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8)
