# gpt-oss-120b（openai/gpt-oss-120b）

gpt-oss-120b 的总参数为 116.8B，每个 token 激活约 5.1B。专家权重使用 MXFP4。36 层文本骨干交替使用局部与全局注意力，局部窗口长度为 128 个 token。部署时应区分单套权重的体积和仓库内所有格式的文件总量。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) |
| 变体 | 本仓库 MXFP4 专家 + BF16 其余；`original/` 为原始打包。同系列还有 [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)。safeguard 是安全分类微调，不是新基座 |
| 许可证 | [Apache 2.0](https://huggingface.co/openai/gpt-oss-120b/blob/main/LICENSE) |
| 发布日期 | 2025-08-05（[官方博客](https://openai.com/index/introducing-gpt-oss/)；HF `createdAt` 2025-08-04） |
| `model_type` | `gpt_oss` |
| 推理依赖 | 模型卡：`pip install -U transformers kernels torch`；vLLM 示例钉死 `vllm==0.10.1+gptoss`。config `transformers_version` 为 4.55.0.dev0。聊天模板会套 Harmony 格式。未使用 `trust_remote_code`。模型卡未写 SGLang |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> STK["36 层交替"]
    subgraph PAIR["两层一组"]
        SW["滑动窗口注意力 128"] --> MOE1["MoE 128 选 4"]
        FA["全注意力"] --> MOE2["MoE 128 选 4"]
    end
    STK --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头"]
```

`layer_types` 从层 0 起 `sliding_attention` / `full_attention` 严格交替，各 18 层。窗口 `sliding_window`=128。每层都是 MoE，没有稠密 FFN 段，没有 MTP，没有视觉。注意力汇（attention sink，白话：每个头学一个虚拟槽位，参与 softmax 分母，让模型可以「谁也不看」）写在官方模型卡里，不在 config 字段中；参考实现里是每头一个 `sinks` 参数。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 36 | |
| 隐藏维 | `hidden_size` | 2880 | 官方称 residual stream 2880 |
| 注意力头 | `num_attention_heads` | 64 | 头维 `head_dim`=64 |
| KV 头 | `num_key_value_heads` | 8 | GQA |
| 注意力类型 | `layer_types` / `sliding_window` | 18 滑窗 + 18 全注意力；窗口 128 | 另有注意力汇，见技术细节 |
| 注意力偏置 | `attention_bias` | true | QKV/O 带 bias |
| 专家数 | `num_local_experts` | 128 | |
| 每 token 激活专家 | `num_experts_per_tok` / `experts_per_token` | 4 / 4 | 两字段同值 |
| 共享专家 | 无 | 未公开 / 无 | 模型卡未写共享专家 |
| 专家中间维 | `intermediate_size` | 2880 | 与隐藏维相同 |
| 稠密 FFN 中间维 | 同上 | 2880 | 全部层是 MoE，此字段即专家宽 |
| 词表 | `vocab_size` | 201088 | |
| 上下文 | `max_position_embeddings` | 131072 | 128K |
| 位置编码 | `rope_theta` / `rope_scaling` | 150000；YaRN `factor` 32，`original_max_position_embeddings` 4096 | `initial_context_length`=4096 |
| 激活函数 | `hidden_act` / `swiglu_limit` | `silu` / 7.0 | 官方称非常规 SwiGLU，含截断和残差 |
| 归一化 | `rms_norm_eps` | 1e-05 | Pre-LN RMSNorm |
| 精度 | `quantization_config` | `quant_method`=`mxfp4` | 不量化：`self_attn`、`mlp.router`、`embed_tokens`、`lm_head` |
| 路由辅助损失 | `router_aux_loss_coef` | 0.9 | 训练用 |
| 架构名 | `architectures` | `GptOssForCausalLM` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

官方拆分见模型卡 Table 1（[arXiv:2508.10925](https://arxiv.org/html/2508.10925)）。未嵌入计入激活，嵌入不计。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 116.83B（对外常称 117B） | 官方 Table 1 |
| 每 token 激活 | 5.13B（README 写 5.1B） | 官方 Table 1 |
| MLP / 全部专家 | 114.71B | 官方。估算：`36 × 128 × 3 × 2880 × 2880` = 114.66B，差 0.05B，猜测含路由器 |
| 注意力 | 0.96B | 官方。估算：`36 × (Q+O+K+V)` ≈ 0.956B，含 bias 后接近 |
| 输入嵌入 | 0.579B | 官方 Embed+Unembed 合计 1.16B 的一半。估算：`201088 × 2880`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.579B | 官方 Unembed。估算：同宽，`tie_word_embeddings=false` |
| 单个专家 | 24.88M | 估算：`3 × 2880 × 2880` |
| 视觉编码器 | 无 | |
| MTP 层 | 无 | |

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | `_status.json` 计 22 片、130.5 GB，其中根目录 transformers 权重 15 片（`model-00000-of-00014` …）约 65.3 GB，`original/` 另 7 片 |
| 总体积 | HF 130.5 GB 含 `original/` 目录；MXFP4 本体约 60.8 GiB（官方 Table 1 checkpoint 口径） |
| 精度变体 | MXFP4 专家 + 未量化注意力/嵌入；另有 `metal/model.bin` |
| 加载显存（估算） | 官方称单卡 80GB（H100 / MI300X）可跑。transformers 根目录约 65 GB 权重 + KV。128K、GQA 8 头、36 层的 KV 按实现交替窗口，全注意力 18 层仍按序列长度涨 |

## 技术细节

1. 专家用 MXFP4 量化感知后训练，约 4.25 bit/参，占参数 90%+。来源：[模型卡 §2.1](https://arxiv.org/html/2508.10925)。
2. 注意力汇：每头一个学到的 softmax 分母偏置，类似 off-by-one / attention sink，允许对任何 token 都分配接近 0 的注意力。来源：模型卡 Attention 段；[参考实现 `self.sinks`](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)。
3. 必须走 Harmony 响应格式，否则行为不对。来源：[HF 模型卡](https://huggingface.co/openai/gpt-oss-120b)。
4. 推理深度 low / medium / high，写在系统提示。来源：同上。
5. YaRN 把稠密层上下文从 4096 扩到 131072。来源：模型卡 + `rope_scaling`。
6. 训练量官方称 gpt-oss-120b 约 210 万 H100-小时。来源：模型卡 Training。数据不放。

## 和同类比

- 相对 Gemma 4 26B-A4B：两边都是小激活 MoE + Apache。gpt-oss 无视觉、靠 MXFP4 进 80GB；Gemma 有视觉、256K、局部/全局 5 比 1。
- 相对 Qwen3.8 / GLM-5.3：gpt-oss 不是旗舰总参竞赛，是「写着 OpenAI 的 Apache 权重」。截至 2026-09-16 未见继任开源基座。
- 相对 gpt-oss-20b：同族缩小，24 层、32 专家、激活 3.6B。

## 来源

- [config.json](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
- [模型卡 README](https://huggingface.co/openai/gpt-oss-120b)
- [gpt-oss-120b & gpt-oss-20b Model Card arXiv:2508.10925](https://arxiv.org/abs/2508.10925)
- [Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/)
- [openai/gpt-oss 参考实现](https://github.com/openai/gpt-oss)
