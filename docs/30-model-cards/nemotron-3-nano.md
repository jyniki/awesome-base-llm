# Nemotron 3 Nano（nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16）

本卡对应 NVIDIA Nemotron 3 Nano 的 BF16 版本。模型混合使用 Mamba-2、注意力和专家路由。模型卡列出的总参数和激活参数约为 30B 和 3.5B，家族页采用 31.6B 和 3.2B 的口径。比较计算量时需注明是否计入嵌入参数。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)（`gated: false`） |
| 变体 | Instruct BF16 本仓；[Base BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16)。家族页还列 FP8。推理引擎表含 llama.cpp，GGUF 仓名本卡未给 |
| 许可证 | [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)（仓库无 LICENSE 文件，404；front matter `license_name`） |
| 发布日期 | 2025-12-15 |
| `model_type` | `nemotron_h` |
| 推理依赖 | 模型卡：原生进 transformers ≥ 5.3.0，示例**不**传 `trust_remote_code`。config 仍带 `auto_map` 指向 `configuration_nemotron_h` / `modeling_nemotron_h`，更早版本需要 `trust_remote_code`。vLLM ≥ 0.12.0（启动示例带 `--trust-remote-code`）；SGLang / TRT-LLM / llama.cpp 卡上均列。config `transformers_version` 4.55.4 |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token"] --> EMB["词嵌入"]
    EMB --> P["52 层 hybrid_override_pattern"]
    subgraph PAT["M 为 Mamba-2 / E 为 MoE / 星号为 GQA"]
        M["23 层 Mamba-2"]
        E["23 层 MoE 128 选 6 加共享"]
        A["6 层分组查询注意力"]
    end
    P --> NORM["RMSNorm"] --> HEAD["输出头"]
```

`hybrid_override_pattern` 长度 52，与 `num_hidden_layers` 一致：

`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`

计数：M=23、E=23、\*=6。与模型卡「23 层 MoE、23 层 Mamba-2、其余 6 层 GQA」一致。每层 MoE：128 路由专家 + 1 共享，每 token 激活 6 个路由专家。共享专家中间维是路由专家的两倍（`moe_shared_expert_intermediate_size=3712` vs `moe_intermediate_size=1856`）。Mamba-2 用 `mamba_num_heads=64`、`mamba_head_dim=64`、`ssm_state_size=128`、`conv_kernel=4`、`expand=2`。无视觉编码器。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `num_hidden_layers` | 52 | |
| 层排布 | `hybrid_override_pattern` | 见上，长度 52 | M / E / \* |
| 隐藏维 | `hidden_size` | 2688 | |
| 注意力头 | `num_attention_heads` | 32 | 只在 6 个 \* 层 |
| KV 头 | `num_key_value_heads` | 2 | GQA |
| 头维 | `head_dim` | 128 | |
| 注意力类型 | 6×GQA + 23×Mamba-2 | 混合 | 长上下文走 SSM |
| 专家数 | `n_routed_experts` | 128 | |
| 每 token 激活专家 | `num_experts_per_tok` | 6 | |
| 共享专家 | `n_shared_experts` | 1 | |
| 专家中间维 | `moe_intermediate_size` | 1856 | ReLU² MLP |
| 共享专家中间维 | `moe_shared_expert_intermediate_size` | 3712 | 两倍宽 |
| 稠密 MLP 中间维 | `intermediate_size` | 1856 | 与专家同宽 |
| MLP 激活 | `mlp_hidden_act` | `relu2` | 不是 SwiGLU |
| 词表 | `vocab_size` | 131072 | 未绑定 |
| 上下文 | `max_position_embeddings` | 262144 | 卡面默认 256K；正文称可到 1M |
| 位置编码 | `rope_theta` | 10000 | 注意力层 |
| Mamba 头 | `mamba_num_heads` / `mamba_head_dim` | 64 / 64 | 内宽 4096 |
| SSM 状态 | `ssm_state_size` / `conv_kernel` | 128 / 4 | |
| 归一化 | `norm_eps` / `layer_norm_epsilon` | 1e-05 | |
| 路由 | `norm_topk_prob` / `routed_scaling_factor` | true / 2.5 | |
| 精度 | `torch_dtype` | `bfloat16` | |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 30B（本卡）/ 31.6B（家族页） | 两处官方数字不一致，见下 |
| 每 token 激活 | 3.5B（本卡）/ 3.2B，含嵌入 3.6B（家族页） | 同上 |
| 输入嵌入 | 0.352B | 估算：`131072 × 2688`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 0.352B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.0234B | 估算：GQA；共 6 层 → 0.140B |
| 单个路由专家 | 0.0100B | 估算：`2 × 2688 × 1856`（`relu2` 按两矩阵，不是 SwiGLU 三矩阵） |
| 全部路由专家 | 29.4B | 估算：`23 × 128 × 2 × 2688 × 1856` |
| 共享专家 | 0.459B | 估算：`23 × 2 × 2688 × 3712` |
| 23 层 Mamba-2 | 约 0.89B | 估算：`in_proj≈2688×10304` + `out_proj=4096×2688` 等 ×23 |
| 视觉 / MTP | 无 | |

两矩阵 MoE + Mamba + 注意力 + 嵌入合计约 31.6B，与**家族页** 31.6B 对齐，与本卡「30B」差约 1.6B。若误用 SwiGLU 三矩阵，路由专家会到 44B，明显对不上。激活侧：23×（6 个专家 + 共享）≈1.84B，再加 6 层注意力、嵌入和 Mamba，落在 3.2–3.6B 家族页口径。本卡 3.5B 未给拆分。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 13 |
| 总体积 | 63.2 GB |
| 精度变体 | 本仓 BF16；Base BF16；家族页 FP8 |
| 加载显存（估算） | BF16 权重约 63 GB，另加 KV / Mamba 状态。默认上下文 256K；开到 1M 需 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` |

## 技术细节

1. 混合 Mamba-2 / MoE / GQA，从零训练，不是 Llama-Nemotron 那种改 Llama 结构。预训练 25T token，WSD 学习率。[模型卡 Model Design](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)；[技术报告 arXiv:2512.20848](https://arxiv.org/abs/2512.20848)。
2. 层串是一条字符串而不是 `layer_types` 列表：`hybrid_override_pattern`。改排布等于改这个字符串。config。
3. 思考开关在 chat template 的 `enable_thinking`，默认真。温度：推理任务 1.0/1.0，工具调用 0.6/0.95。[模型卡 Quick Start](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)。
4. 后训练：SFT → 多环境同步 GRPO → 生成式奖励模型 RLHF。数据与环境尽量公开（Nemotron-CC、NeMo Gym）。[模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)；[家族页](https://research.nvidia.com/labs/nemotron/Nemotron-3/)。
5. 多语言能力官方写「Improved using Qwen」。不要当成纯英文模型，也不要当成 Qwen 衍生——主体仍是 NVIDIA 从零训。[模型卡 Description](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)。
6. config 默认 256K，正文说支持 1M。RULER 表报到 1M。256K 与 1M 不要混写成「原生 1M」。

## 和同类比

- 相对 Llama-Nemotron Super/Ultra：那些改 Llama、要叠 Llama 社区许可；Nano 3 是自己的 `nemotron_h`，只走 NVIDIA Nemotron Open Model License。
- 相对 Granite 4.0-H：都是 Mamba+注意力混合；Granite 偏企业 Apache 稠密/细粒度 MoE，Nemotron 偏开放数据配方 + NVIDIA 栈。
- 相对 gpt-oss-20B：两边都是小激活 MoE 推理向；Nemotron 用 Mamba 换长上下文内存，并放出可再分发的预训练子集。
- 相对 Falcon-H1：都是混合头；Falcon 许可带 AUP，Nemotron 走 NVIDIA 开放模型许可并给训练配方。

## 来源

- [config.json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json)
- [模型卡 README](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
- [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)
- [Nemotron 3 Nano 技术报告 arXiv:2512.20848](https://arxiv.org/abs/2512.20848)
- [Nemotron 3 家族页](https://research.nvidia.com/labs/nemotron/Nemotron-3/)
- [Hugging Face 博客](https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models)
