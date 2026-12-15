# MiniMax-M3（MiniMaxAI/MiniMax-M3）

MiniMax-M3 是支持多模态输入的混合专家模型，总参数约 428B，每个 token 激活约 23B。MSA 先筛选历史块，再对选中的内容计算注意力。减少读取的块数能节省计算，缓存容量还取决于引擎是否保留其他块。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) |
| 变体 | 本仓 BF16；[MiniMax-M3-MXFP8](https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8) MXFP8 |
| 许可证 | [MiniMax Community License](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE) |
| 发布日期 | 2026-06-01 |
| `model_type` | `minimax_m3_vl` |
| 推理依赖 | 仓库 `auto_map` 指向 `configuration_minimax_m3_vl.py`，加载配置需 `trust_remote_code=True`。config 写入 `transformers_version` 4.52.4；transformers 文档类名 `MiniMaxM3VL`，[2026-06-12 合入](https://huggingface.co/docs/transformers/model_doc/minimax_m3_vl)。官方支持 [vLLM](https://recipes.vllm.ai/MiniMaxAI/MiniMax-M3)、[SGLang](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3)、KTransformers、unsloth、ATOM |

## 模块结构

```mermaid
flowchart TB
    IMG["图像或视频"] --> VIS["CLIP 风格视觉塔 32 层"]
    VIS --> MERGE["空间时间 patch 合并"]
    MERGE --> PROJ["投影到 6144 维"]
    TXT["文本 token"] --> EMB["词嵌入"]
    PROJ --> MIX["多模态拼接"]
    EMB --> MIX
    MIX --> D["第 0-2 层 稠密 FFN 加全注意力 GQA"]
    D --> S["第 3-59 层 MoE 加 MSA"]
    S --> NORM["最终归一化"]
    NORM --> HEAD["输出头"]
```

`text_config.num_hidden_layers=60`。`moe_layer_freq` 前 3 项为 0（稠密 FFN），后 57 项为 1（MoE）。`sparse_attention_config.sparse_attention_freq` 同样前 3 层为 0（全注意力分组查询），后 57 层为 1，即 MiniMax 稀疏注意力（MiniMax Sparse Attention，MSA，白话：在 GQA 上加索引分支，按 128 token 一块选 top-k 再做精确注意）。

视觉塔 `vision_config.model_type=clip_vision_model`：32 层、隐藏 1280、中间 5120、16 头，3D RoPE，patch 14，动态分辨率到 2016。`num_nextn_predict_layers=1` 且 `num_mtp_modules=7` 出现在 config，模型卡未描述 MTP 规格。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 60 | 3 稠密 + 57 MoE |
| 隐藏维 | `text_config.hidden_size` | 6144 | 文本通道 |
| 注意力头 | `text_config.num_attention_heads` | 64 | GQA 查询头 |
| KV 头 | `text_config.num_key_value_heads` | 4 | 分组查询 |
| 头维 | `text_config.head_dim` | 128 | 单头宽 |
| 注意力类型 | `sparse_attention_config.use_sparse_attention` / `sparse_attention_freq` | true；前 3 层 0、后 57 层 1 | 全 GQA + MSA |
| MSA 块 | `sparse_block_size` / `sparse_topk_blocks` / `sparse_num_index_heads` / `sparse_index_dim` | 128 / 16 / 4 / 128 | 每查询约 16 块 + 1 局部块 |
| QK 归一化 | `use_qk_norm` / `qk_norm_type` | true / `per_head` | 稳定注意力 logit |
| 专家数 | `text_config.num_local_experts` | 128 | 每层路由专家 |
| 每 token 激活专家 | `text_config.num_experts_per_tok` | 4 | 另加共享 |
| 共享专家 | `text_config.n_shared_experts` | 1 | 每个 token 都走 |
| 专家中间维 | `text_config.intermediate_size` | 3072 | MoE SwiGLU |
| 共享专家中间维 | `text_config.shared_intermediate_size` | 3072 | 与路由专家同宽 |
| 稠密 FFN 中间维 | `text_config.dense_intermediate_size` | 12288 | 前 3 层 |
| 词表 | `text_config.vocab_size` | 200064 | 含图像/视频占位 |
| 上下文 | `text_config.max_position_embeddings` | 1048576 | 原生 1M |
| 位置编码 | `rope_theta` / `rotary_dim` / `partial_rotary_factor` | 5000000 / 64 / 0.5 | 只转头维前一半 |
| 激活函数 | `hidden_act` | `swigluoai` | SwiGLU-OAI，`swiglu_alpha=1.702`、`swiglu_limit=7.0` |
| 归一化 | `rms_norm_eps` / `use_gemma_norm` | 1e-06 / true | Gemma 式 RMSNorm |
| 路由 | `scoring_func` / `routed_scaling_factor` / `use_routing_bias` | `sigmoid` / 2.0 / true | 带偏置 |
| MTP 相关 | `num_mtp_modules` / `num_nextn_predict_layers` | 7 / 1 | 模型卡未给参数量 |
| 视觉 | `vision_config.*` | 32 层 / 1280 维 / 5120 中间 / patch 14 | CLIP 风格 + 3D RoPE |
| 精度 | `torch_dtype` | `bfloat16` | 本仓 BF16 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 约 428B | 官方模型卡 |
| HF 计参 | 427.04B | `safetensors.total` |
| 每 token 激活 | 约 23B | 官方模型卡 |
| 输入嵌入 | 1.229B | 估算：`200064 × 6144`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 1.229B | 估算：同宽，`tie_word_embeddings=false` |
| 单层注意力 | 0.107B | 估算：GQA `hidden×(heads+2×kv_heads)×head_dim + heads×head_dim×hidden` |
| 单个专家 | 0.0566B | 估算：`3 × 6144 × 3072` |
| 全部路由专家 | 413B | 估算：`57 × 128 × 3 × 6144 × 3072` |
| 共享专家 | 3.23B | 估算：`57 × 3 × 6144 × 3072` |
| 视觉编码器 | 0.63B | 估算：32×（4×1280² + 2×1280×5120），不含 patch 嵌入与投影 |
| MTP 层 | ≈7.45B（估算，见 tools/estimate_mtp.py） | config 有 num_nextn_predict_layers=1；weight_map 无 MTP 张量，按 1 层 GQA+MoE shape 估。num_mtp_modules=7 未见对应权重 |

模块估算加总约 426.8B，相对 HF 427.0B 差约 0.2B，相对官方约 428B 差约 1B。差值来自 QK-Norm、Gemma 归一化、视觉投影、路由器。MTP 按 shape 估约 7.45B，但本仓 weight_map 没有对应张量，官方 428B 是否含 MTP 未核实。激活粗算约 24B，略高于官方约 23B，口径是否含注意力/嵌入未公开。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 59 |
| 总体积 | 854.2 GB |
| 精度变体 | 本仓 BF16；[MXFP8](https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8)（HF 元数据约 440B 计数，含量化辅助张量） |
| 加载显存（估算） | BF16 权重约 854 GB；官方本地部署基线写 8×B200 + MXFP8。另加 1M KV。vLLM 有 Day-0 MSA 支持 |

## 技术细节

1. MSA 在 GQA 上加闪电索引器：按 `sparse_block_size=128` 把 key 分块，每查询保留 `sparse_topk_blocks=16` 块加 1 个局部块，再做精确注意。官方称相对 M2，1M 下 prefill 约 9×、decode 约 15×，每 token 算力约 1/20。厂商自报，未核实。[模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3)；[arXiv:2606.13392](https://arxiv.org/abs/2606.13392)。
2. 原生多模态：从预训练第一步就做文本/图像/视频混合，而不是后挂视觉编码器。[模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3)。
3. 思考参数 `thinking`：`enabled` / `adaptive` / `disabled` 三档。[模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3)。
4. SwiGLU-OAI 激活（`swigluoai`）+ Gemma 式 RMSNorm + 每头 QK-Norm + 半头 RoPE，和 MiniMax 前代 Text-01/M1 的线性注意力路线不同。[config.json](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json)；[transformers 文档](https://huggingface.co/docs/transformers/model_doc/minimax_m3_vl)。
5. MiniMax Community License：商用须显著标注 “Built with MiniMax M3”；年收入不超过 2000 万美元一次性通知，超过须书面授权；微调衍生品同样适用。[LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE)。
6. 推荐采样 `temperature=1.0`、`top_p=0.95`。[模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3)。

## M3 与后续版本的边界

上游模型说明新增 `new_version`，指向 `MiniMaxAI/MiniMax-M3.1-Flash`。产品链接的显示名称由 MiniMax Agent 改为 MiniMax Code。

这次变化只涉及模型说明。M3 的参数、缓存和部署估算仍依据本卡所列仓库。评估 M3.1-Flash 时需要单独核对该版本的配置。

2026 年 12 月 14 日依据官方提交 `8f11016727` 的[README.md](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/README.md) 核对。

## 和同类比

- 相对 DeepSeek-V4-Flash：激活同量级；Flash 纯文本 MIT + CSA/HCA，M3 多模态 + MSA + 社区许可。
- 相对 Kimi K3：都做 1M 多模态；K3 总参/激活大一个数量级，许可证是 MaaS 另签口径。
- 相对 Hy4：Hy4 是 Apache 文本 preview；M3 能看图看视频，许可证更绕。
- 相对自家 M2：从改装 MIT 小激活 Agent 改成社区协议 + 稀疏注意 + 原生多模态。

## 来源

- [config.json](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json)
- [模型卡 README](https://huggingface.co/MiniMaxAI/MiniMax-M3)
- [MINIMAX COMMUNITY LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE)
- [官方博客](https://www.minimax.io/blog/minimax-m3)
- [GitHub MiniMax-M3](https://github.com/MiniMax-AI/MiniMax-M3)
- [MSA 论文 arXiv:2606.13392](https://arxiv.org/abs/2606.13392)
- [transformers MiniMax-M3-VL 文档](https://huggingface.co/docs/transformers/model_doc/minimax_m3_vl)
- [vLLM M3 博客](https://vllm.ai/blog/2026-06-12-minimax-m3-vllm)
