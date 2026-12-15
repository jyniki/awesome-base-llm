# Kimi-K3（moonshotai/Kimi-K3）

Kimi K3 的 93 层骨干由 69 层 KDA 和 24 层门控 MLA 组成。两类层的缓存增长方式不同，前者维护固定状态，后者按历史长度累积潜向量和位置键。模型总参数约 2.8T，每个 token 激活约 104B。

## 仓库与许可证

| 项 | 值 |
| --- | --- |
| HF 仓库 | [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) |
| 变体 | 本仓 MXFP4 权重 / MXFP8 激活（量化感知训练）。模型卡未列 BF16 独立仓 |
| 许可证 | [Kimi K3 License](https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE) |
| 发布日期 | 产品 2026-07-16/17；权重复用日期按官方 GitHub/HF 对应 2026-07-27 |
| `model_type` | `kimi_k3`（文本骨干 `text_config.model_type`=`kimi_linear`） |
| 推理依赖 | 仓库含 `auto_map` 与 `modeling_kimi_k3.py`，必须 `trust_remote_code=True`。config 写入 `transformers_version` 4.56.2，未声明最低版本。官方推荐 [vLLM](https://recipes.vllm.ai/moonshotai/Kimi-K3) / [SGLang](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3) / TokenSpeed |

## 模块结构

```mermaid
flowchart TB
    IN["输入 token 或图像"] --> VIS["MoonViT-V2 视觉编码器"]
    VIS --> PROJ["视觉投影到隐藏维"]
    IN --> EMB["词嵌入"]
    EMB --> STACK["93 层 Transformer"]
    PROJ --> STACK
    subgraph CYCLE["循环 3 层 KDA 加 1 层门控 MLA"]
        K1["KDA"] --> K2["KDA"] --> K3["KDA"] --> MLA["门控 MLA"]
    end
    STACK --> CYCLE
    CYCLE --> TAIL["末层额外 1 层门控 MLA"]
    TAIL --> NORM["最终 RMSNorm"]
    NORM --> HEAD["输出头"]
```

`text_config.num_hidden_layers=93`，`first_k_dense_replace=1`：第 0 层稠密 FFN，其余 92 层 MoE。

`linear_attn_config` 用 1-based 层号：`kda_layers` 69 个，`full_attn_layers` 24 个（4,8,…,92 再加 93）。即三层 Kimi Delta Attention（KDA，白话：用递推状态近似长程注意，不必每个字跟前面所有字算分）后接一层门控多头潜在注意力（Gated MLA，白话：V3 式压缩 KV，再加输出门）。第 93 层额外一层 MLA。注意力残差（Attention Residuals / AttnRes，白话：每隔一块层把注意力输出再残差回去）由 `attn_res_block_size=12` 控制。`num_nextn_predict_layers=0`，无 MTP。视觉是 MoonViT-V2，官方 401M。

## 关键超参（引 config.json 字段名）

| 项 | config.json 字段 | 值 | 字段含义 |
| --- | --- | --- | --- |
| 层数 | `text_config.num_hidden_layers` | 93 | 1 层稠密 + 92 层 MoE |
| 稠密层起点 | `text_config.first_k_dense_replace` | 1 | 仅第 0 层稠密 |
| 隐藏维 | `text_config.hidden_size` | 7168 | 文本通道 |
| 注意力头 | `text_config.num_attention_heads` | 96 | MLA / 配置头数 |
| KV 头 | `text_config.num_key_value_heads` | 96 | MLA 侧与查询头相同 |
| KDA 头 | `text_config.linear_attn_config.num_heads` / `head_dim` | 96 / 128 | 线性注意力 |
| 注意力类型 | `kda_layers` + `full_attn_layers` | 69 KDA + 24 门控 MLA | 3+1 循环，末层再 MLA |
| MLA 低秩 | `q_lora_rank` / `kv_lora_rank` | 1536 / 512 | 潜在注意力 |
| MLA 头维 | `qk_nope_head_dim` / `qk_rope_head_dim` / `v_head_dim` | 128 / 64 / 128 | 部分 RoPE |
| 输出门 | `mla_use_output_gate` | true | 门控 MLA |
| AttnRes | `attn_res_block_size` | 12 | 注意力残差块长 |
| 专家数 | `text_config.num_experts` | 896 | 路由专家 |
| 每 token 激活专家 | `text_config.num_experts_per_token` | 16 | 另加共享 |
| 共享专家 | `text_config.num_shared_experts` | 2 | 融成一条更宽 MLP |
| 潜在 MoE 维 | `text_config.routed_expert_hidden_size` | 3584 | 专家在半宽空间干活 |
| 专家中间维 | `text_config.moe_intermediate_size` | 3072 | 每专家 SwiGLU |
| 稠密 FFN 中间维 | `text_config.intermediate_size` | 33792 | 仅第 0 层 |
| 词表 | `text_config.vocab_size` | 163840 | 模型卡写约 160K |
| 上下文 | `text_config.max_position_embeddings` | 1048576 | 原生 1M |
| 位置编码 | 无顶层 `rope_theta` | 未公开 | MLA 有 RoPE 维；KDA 用短卷积 `short_conv_kernel_size=4` |
| 激活函数 | `text_config.hidden_act` | `situ` | SiTU-GLU，`activation_situ_beta=4.0` |
| 归一化 | `text_config.rms_norm_eps` | 1e-05 | RMSNorm；潜在 MoE 另有 `latent_moe_use_norm=true` |
| 路由 | `topk_method` / `moe_router_activation_func` | `noaux_tc` / `sigmoid` | 无辅损 |
| 视觉 | `vision_config.vt_num_hidden_layers` 等 | 27 层 / `vt_hidden_size=1024` / `vt_intermediate_size=4096` / 12 头 | MoonViT-V2 |
| 精度 | `text_config.quantization_config` | `mxfp4-pack-quantized`，忽略注意力、共享专家、稠密 MLP、lm_head、视觉 | 专家 MXFP4；激活官方写 MXFP8 |

## 参数量拆分

公式统一见 [参数量拆分方法](README.md#参数量拆分方法)。

| 模块 | 参数量 | 来源 |
| --- | --- | --- |
| 总参数 | 2.8T | 官方模型卡 |
| HF 计参 | 2.780T | `safetensors.total` |
| 每 token 激活 | 104B | 官方模型卡 |
| 输入嵌入 | 1.174B | 估算：`163840 × 7168`，见 [README 公式](README.md#参数量拆分方法) |
| 输出头（不共享） | 1.174B | 估算：同宽，`tie_word_embeddings=false` |
| 单层 MLA | 0.232B | 估算：低秩 Q/KV + `o_proj` + `g_proj` |
| 单层 KDA | 0.444B | 估算：`q/k/v/o` 与全秩门，头数 96×128 |
| 单个路由专家 | 0.0330B | 估算：`3 × 3584 × 3072` |
| 全部路由专家 | 2723B | 估算：`92 × 896 × 3 × 3584 × 3072` |
| 共享专家 | 12.2B | 估算：`92 × 3 × 7168 × 6144`（`3072×2` 合成一条 MLP） |
| 潜在投影 | 4.73B | 估算：每 MoE 层 `2 × 7168 × 3584` |
| 视觉编码器 | 0.401B | 官方模型卡 |
| MTP 层 | 无 | `num_nextn_predict_layers=0` |

估算加总约 2779B，相对官方 2.8T 差约 21B，相对 HF 2.780T 几乎对齐。差值来自路由器、AttnRes 投影、KDA 短卷积、视觉投影 `mm_projector`、归一化。官方 104B 激活未拆公式。

## 权重文件

| 项 | 值 |
| --- | --- |
| safetensors 分片数 | 96 |
| 总体积 | 1560.9 GB |
| 精度变体 | 本仓 MXFP4 packed（`U8` 2.72T 计数 + 部分 BF16）。模型卡只发布这一档 |
| 加载显存（估算） | 至少约 1561 GB 权重；另加 1M KV。官方 vLLM/SGLang 配方按多机专家并行，不是单卡模型 |

## 技术细节

1. Stable LatentMoE：先把 7168 压到 3584 再进 896 专家，官方称相对 K2 整体缩放效率约 2.5×。厂商自报。[模型卡](https://huggingface.co/moonshotai/Kimi-K3)；实现见 `modeling_kimi_linear.py` 的 `routed_expert_down_proj`。
2. KDA 是线性/状态更新注意力，官方称百万上下文解码最多约 6.3×；AttnRes 官方称以不到 2% 额外成本换约 25% 训练效率。均未核实。[Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)。
3. 门控 MLA：`mla_use_output_gate=true`，注意力输出乘 sigmoid 门。[config.json](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)。
4. MXFP4 从 SFT 起做量化感知训练；量化配置显式跳过注意力、共享专家、稠密 MLP、lm_head、视觉。[模型卡 §4](https://huggingface.co/moonshotai/Kimi-K3)。
5. 始终开思考，返回 `reasoning_content`；`reasoning_effort` 为 `low`/`high`/`max`。多轮必须回传完整推理内容。[模型卡 §6](https://huggingface.co/moonshotai/Kimi-K3)。
6. Kimi K3 License：MaaS 且连续 12 个月集团收入超 2000 万美元须另签；月活超 1 亿或月收入超 2000 万美元须展示 “Kimi K3”；纯内用不对外可豁免。[LICENSE](https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE)。

## 多段消息的分词边界

消息编码器会先合并相邻的纯文本片段，再提交分词。遇到图片时会先处理已累积的文本。对于可跨片段合并的子词，旧版与新版即使呈现相同文本，也可能产生不同的 token ID。

复现旧轨迹时应保存编码器版本与实际输入 ID。升级前用整段文本、分成两段的同一文本和中间插入图片的消息做对照。上游模型说明另将 `new_version` 指向 `moonshotai/Kimi-K3.1-Pro`。

2026 年 12 月 14 日依据官方提交 `0352df43ab` 的[README.md](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/README.md)、[encoding_k3.py](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/encoding_k3.py) 核对。

## 和同类比

- 相对 DeepSeek-V4-Pro：K3 更大、有视觉、许可证不是 MIT；V4 注意力走 CSA/HCA，K3 走线性+MLA 混排。
- 相对 Hy4：Hy4 是 Apache 文本旗舰、激活 49B；K3 是 104B 激活的多模态超稀疏 MoE。
- 相对 MiniMax-M3：都做 1M 多模态；M3 激活约 23B、社区许可；K3 总参和专家数高一个数量级。
- 相对 K2：K3 把 MLA 主线改成 KDA 混排，专家 8/384 改成 16/896，并加上视觉。

## 来源

- [config.json](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json)
- [模型卡 README](https://huggingface.co/moonshotai/Kimi-K3)
- [Kimi K3 License](https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE)
- [Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)
- [GitHub 技术报告 PDF](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)
- [modeling_kimi_linear.py](https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py)
- [vLLM K3 博客](https://vllm-project.github.io/2026/07/27/k3.html)
- [SGLang Kimi-K3 cookbook](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3)
