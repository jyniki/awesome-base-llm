# 位置编码演进：从正弦表到隔层不编位置

**一句话：** 位置编码（positional encoding）告诉模型「字在第几位」；2024 年后开源旗舰几乎都用旋转位置编码（RoPE），再用外推、部分旋转、隔层无位置编码（NoPE）和线性层「根本不编位置」，把窗口从 8K 拉到规格上的 1M–10M。

**白话类比：** 没有位置，模型分不清「猫吃鱼」和「鱼吃猫」。绝对位置像给每个座位贴号牌；RoPE 像转椅子，相对远近写进转角；NoPE 隔几排不贴号，靠上下文自己猜顺序；线性/状态空间层则只更新一份「当前摘要」，座位表可以收起来。

窗口规格、KV 账单和稀疏/线性注意力见 [注意力与长上下文](./attention-long-context.md)。这里只讲「位置怎么写进去」。

## 演进图

```mermaid
flowchart LR
    A["绝对正弦位置"] --> B["可学习位置表"]
    B --> C["ALiBi 注意力偏置"]
    C --> D["RoPE 旋转"]
    D --> E["长度外推"]
    E --> F["部分 RoPE"]
    F --> G["NoPE 与 iRoPE"]
    G --> H["线性与 SSM 层不编位置"]
```

```mermaid
flowchart LR
    P["位置插值"] --> N["NTK-aware 调基数"]
    N --> A["ABF 调大 theta"]
    A --> Y["YaRN"]
    Y --> L["LongRoPE"]
```

上图第二条是 RoPE 外推方法的出现顺序，不是每家都走完。本仓 18 个权重里，写进 `config.json` 的外推几乎只剩 YaRN 和 Llama 3 型频率缩放；PI / NTK-aware / LongRoPE 是方法史，本仓字段读不到就标未公开。

## 正文

### 绝对正弦与可学习表：给每个座位贴号

2017 年 Transformer 用固定正弦/余弦把位置加到词向量上。GPT-2、BERT 改成一张可学习的位置表，长度等于训练窗口。

做了什么：位置是绝对下标。第 5 号永远是第 5 号。

为什么：短窗口够用，实现直。

带来什么：表有多长，句子就只能那么长。超出要截断或换更大的表再训。本仓 18 个模型都不用这两招当文本骨干。

### ALiBi：不编位置，改打分

ALiBi（Attention with Linear Biases，带线性偏置的注意力）：按 Query 和 Key 的距离给注意力分数减一分，距离越远减得越多。

做了什么：位置不进向量，进偏置。

为什么：想外推，又不想维护位置表。

带来什么：早期开源长窗口常用。本仓 18 个 `config.json` 都没有 ALiBi 字段；2024 年后 RoPE 成了开源默认。

### RoPE：把位置写进旋转角

旋转位置编码（Rotary Position Embedding, RoPE）：对 Query、Key 的成对维度做平面旋转，转角与位置成正比。相对距离出现在点积里，不必另加一张位置表。

做了什么：位置变成「转了多少度」。基数 `rope_theta` 越大，同一距离转得越慢，远位置更好区分。

为什么：相对位置对语言更自然，外推比绝对表稳。

带来什么：Llama 2 之后的开源骨干几乎都是 RoPE。`rope_theta` 从早期 10000，涨到 Llama 4 / Muse 的 500000、Qwen 的 10000000。调大 theta 本身就是一种外推，常被叫做调整基频（Adjusted Base Frequency, ABF）。

代价：RoPE 与 MLA 的低秩吸收不兼容，必须解耦，见下文 DeepSeek 案例。头维全转时，超长序列的高频维度会抖。

### 长度外推：训练短、推理长

训练原长（`original_max_position_embeddings`）往往只有 4K–64K，规格窗口却写成 128K–1M。中间靠改 RoPE，而不是把位置表加长。

| 方法 | 是什么 | 解决什么 | 代价 | 谁在用 |
| --- | --- | --- | --- | --- |
| 位置插值 PI | 把位置下标按比例压回训练原长 | 直接外推 RoPE 会崩 | 近距离分辨率变差 | 本仓 18 个未写入该类型 |
| NTK-aware | 按目标长度改 RoPE 基数，高频少动、低频多动 | 插值伤局部 | 超长仍不稳 | 本仓 18 个未写入该类型 |
| ABF | 直接把 `rope_theta` 调大 | 远位置频率太高 | 短文通常无事，但不等于无限长 | Llama 4 / Muse 500000；Qwen 1e7；GLM-5.3 8e6 |
| YaRN | 分段缩放频率，再配注意力温度 | 要把原长乘一个 `factor` | 静态 YaRN 可能伤短文；引擎要认缩放字段 | OLMo 3、DeepSeek-V4、gpt-oss、Mistral Large 3；Qwen 推理时覆盖 |
| LongRoPE | 搜索不同维度的插值比例 | 固定公式不够用 | 实现重，本仓无此 `rope_type` | 本仓 18 个未写入 |
| Llama 3 型缩放 | 低频插值、高频保留 | 从 8K 拉到 128K 量级 | 再往上不够，要靠 iRoPE | [Llama 4 Scout](../30-model-cards/llama-4-scout.md) `rope_type=llama3` |

YaRN（Yet another RoPE extensioN）：把频率谱切成「要缩放 / 过渡 / 不缩放」三段，用 `factor`、`beta_fast`、`beta_slow` 控制。本仓读到的写入方式有两种：`rope_scaling.type=yarn`（DeepSeek-V4）和 `rope_scaling.rope_type=yarn`（OLMo 3、gpt-oss）。Mistral Large 3 写在 `params.json` 的 `yarn` 块，没有 Hugging Face 风格的 `rope_scaling`。

### 部分 RoPE：只转头维的一截

`partial_rotary_factor`：只对头维的一部分做旋转，剩下的维度当普通内容通道。

做了什么：位置信号变稀。Gemma 4 全局层 0.25，Qwen3.5 / 3.8 全注意力层 0.25，MiniMax-M3 0.5。Nemotron 3 Nano 写成 1.0，等于整头都转。

为什么：全转在超长窗口上高频维度先坏；留下未旋转维度，既像微型 NoPE，也方便多模态把一部分维分给高/宽。

带来什么：Qwen3.5 还把旋转维切成 `mrope_section=[11,11,10]`，给时间/高/宽。代价是实现必须认 `partial_rotary_factor`，认成全转会错位。

### NoPE / iRoPE：隔层故意不贴号

无位置编码（No Positional Encoding, NoPE）：这一层的注意力不旋转、不加位置。模型靠内容顺序和因果掩码过日子。

[Llama 4](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) 把这件事做成 iRoPE（interleaved RoPE）：每 4 层里 3 层 RoPE、1 层 NoPE。RoPE 层用块状因果注意，块长 `attention_chunk_size=8192`；NoPE 层看全上下文，并在推理时做注意力温度缩放。配置在 `text_config.no_rope_layers`：`1,1,1,0` 循环，`0` 是 NoPE。Scout 和 Maverick 都是 48 层里 12 层 NoPE。

[Muse Glimmer 30B](../30-model-cards/muse-glimmer-30b.md) 走同一思路的稠密版：`layer_types` 按 3 滑窗 + 1 全注意循环，全注意层 `layer_rope_theta=0`。官方没有把它叫做 iRoPE。

### 混合架构：线性层和 SSM 层不需要位置编码

Gated DeltaNet、KDA、Mamba-2 维护固定大小的状态，长度不进 RoPE。位置只出现在「每隔几层插入的全注意力 / MLA」上。

本仓对应关系：

- [Qwen3.5](../30-model-cards/qwen3.5-397b-a17b.md) / [Qwen3.8](../30-model-cards/qwen3.8-2.4t-a95b.md)：多数层 `linear_attention`，RoPE 只作用在 `full_attention`。
- [Kimi-K3](../30-model-cards/kimi-k3.md)：69 层 KDA 无 `rope_theta` 字段；24 层门控 MLA 带 `qk_rope_head_dim=64`。
- [Nemotron 3 Nano](../30-model-cards/nemotron-3-nano.md)：`hybrid_override_pattern` 里的 M 是 Mamba-2，E 是 MoE，星号是 GQA；RoPE 只跟 GQA 走。

稀疏注意力本身仍要 RoPE，只是少算几对。不要把「不看全体过去」写成「没有位置」。细节见 [注意力与长上下文](./attention-long-context.md)。

## 案例一：DeepSeek MLA 的解耦 RoPE 为什么必须

[DeepSeek-V2 论文](https://arxiv.org/abs/2405.04434) 写明：MLA 把 KV 压进潜向量，推理时希望把 Key 的上投影吸收进 Query，缓存里只留低秩潜状态。RoPE 对 Key 的旋转与位置有关，矩阵乘法不可交换。若把 RoPE 打在压缩 Key 上，吸收公式作废，decode 必须把前缀 Key 全部重建。

解耦 RoPE（decoupled RoPE）：内容维不旋转（NoPE 维），另劈出一小截专门旋转，Key 的旋转维跨头共享。配置字段是 `qk_rope_head_dim`。V2/V3 还显式写 `qk_nope_head_dim`。缓存从「每头一份 KV」变成「潜向量 + 64 维 RoPE Key」。

本仓 [V4-Flash](../30-model-cards/deepseek-v4-flash.md) / [V4-Pro](../30-model-cards/deepseek-v4-pro.md) 骨干已换成 CSA + HCA，不再叫 MLA，但 `qk_rope_head_dim` 仍是 64。`qk_nope_head_dim` 未写入。压缩支路另用 `compress_rope_theta=160000`，与主干 `rope_theta=10000` 不是同一套频率。

沿用同一拆法的还有：[Kimi-K3](../30-model-cards/kimi-k3.md) MLA 层 128/64、[Hy4-preview](../30-model-cards/hy4-preview.md) 192/64、[GLM-5.3](../30-model-cards/glm-5.3.md) 192/64、[Mistral Large 3](../30-model-cards/mistral-large-3.md) 128/64。

## 案例二：Llama 4 iRoPE + 推理时温度缩放

[Meta Llama 4 博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) 把 iRoPE 的「i」同时解释成 interleaved 和「朝无限上下文」。官方称 Scout 先按 256K 做预训练与后训练，再扩到规格 10M。

温度缩放不是采样温度。softmax 在极长序列上会把分数摊平。[官方实现](https://github.com/meta-llama/llama-models/blob/main/models/llama4/model.py) 只在 NoPE 层、且 `attn_temperature_tuning=true` 时，按位置放大 Query：

`attn_scales = log(floor((position + 1) / floor_scale) + 1) × attn_scale + 1`

Scout / Maverick 都是 `floor_scale=8192`、`attn_scale=0.1`。短于 8192 时因子为 1，不改短文；到百万级才慢慢拧紧。RoPE 层看 8K 块，不做这步。

Maverick 的 `rope_scaling` 为 `null`，1M 主要靠 iRoPE。Scout 另有 Llama 3 型 `factor=16`、`original_max_position_embeddings=8192`，只覆盖到 128K 量级；10M 不是把 RoPE 因子乘到 10M。10M 有效长度未核实，见 [Scout 模型卡](../30-model-cards/llama-4-scout.md) 与 [注意力与长上下文](./attention-long-context.md)。

Mistral Large 3 的 `llama_4_scaling.beta=0.1`、原长 8192，是同一类温度项，与 YaRN `factor=36` 并存。

## 案例三：Qwen 用 YaRN 从 262K 到 1M

[Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) 与 [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) 的 `max_position_embeddings` 都是 262144。模型卡写原生 262,144，可扩到 1,010,000。

做法：推理时把 `rope_parameters` 改成 YaRN，`factor=4.0`，`original_max_position_embeddings=262144`，`rope_theta` 仍是 10000000，`partial_rotary_factor` 仍是 0.25。3.5 是多模态，官方 JSON 还保留 `mrope_interleaved` 与 `mrope_section=[11,11,10]`。本仓 3.8-2.4T 是纯文本，`rope_type=default`，YaRN **没有**写进仓库；要 1.01M 必须自己覆盖，并开 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 一类开关。

代价，官方写在模型卡 YaRN 节：开源框架实现的是**静态** YaRN，缩放因子不随当前长度变，可能伤短文。典型上下文若只有 524,288，官方建议 `factor=2.0` 而不是 4.0。另外，1M 的 KV 只发生在全注意力层（3.5 为 15/60，3.8 为 23/92），线性层不跟 n 涨；但引擎必须同时认 Gated DeltaNet 和覆盖后的 RoPE，部署见 [部署配方](../50-inference/deployment-recipes.md)。

云上 Qwen3.8-Max 默认 1M，与这份开源权重不是同一份配置。不要把云默认写进开源卡。

## 案例四：Gemma 4 局部小 theta / 全局大 theta

Gemma 2/3 用过字段名 `rope_local_base_freq`。Gemma 4 **没有**这个字段。本仓两张卡写在 `text_config.rope_parameters`：

- 局部滑窗层 `sliding_attention`：`rope_type=default`，`rope_theta=10000`
- 全局全注意层 `full_attention`：`rope_type=proportional`（p-RoPE），`rope_theta=1000000`，`partial_rotary_factor=0.25`

[Gemma 4 技术报告](https://arxiv.org/html/2607.02770) 官方称：局部用 RoPE、频率 10k；全局用 p-RoPE、p=0.25、频率 1M；再加全局层 Key 当 Value、KV 共享。官方称全局 KV 可降到约 62.5% 量级（文中写减少 37.5%）。

分工：局部层窗口只有 512–1024，需要高频率分辨邻居；全局层要看 256K，需要慢频率，并且只转四分之一头维，剩下的维度不随位置转，相当于「内容通道 + 轻量 NoPE」。视觉编码器另用 `rope_theta=100`，与文本不是一套。

两张卡同构，只是层数不同：26B-A4B 为 25 滑窗 + 5 全局；31B 为 50 + 10。见 [Gemma 4 31B](../30-model-cards/gemma-4-31b.md)、[26B-A4B](../30-model-cards/gemma-4-26b-a4b.md)。

## 原生 vs 外推 vs 有效

三个数经常被写成同一个「上下文长度」。本仓模型卡的「原生」列取 `max_position_embeddings`，见 [30 模型卡读法](../30-model-cards/README.md)。位置这篇必须拆开。

| 概念 | 看什么 | 白话 | 例子 |
| --- | --- | --- | --- |
| 训练原长 | `original_max_position_embeddings`，或分阶段课程的最后一档之前 | 位置编码按这个长度学会转角 | gpt-oss 4096；OLMo 3 / Mistral Large 3 / Scout 的缩放原长 8192；V4 YaRN 原长 65536；Qwen YaRN 原长 262144 |
| 规格窗口 | `max_position_embeddings`；有时再加模型卡声明的外推上限 | 配置允许的下标上界，已可能把 YaRN 烤进去 | V4 / K3 / Hy4 / GLM-5.3 / MiniMax / Maverick 写成 1M；Scout 写成 10M；Qwen 仓库是 262144，卡面另给 1.01M |
| 有效窗口 | 中间插入事实、长文档引用等任务 | 真能找到第 2 页脚注的长度 | Scout 10M **未核实**；静态 YaRN 的短文质量要自测 |

V4、OLMo 3、gpt-oss、Mistral Large 3 的规格窗口 **已经** 含 YaRN：`max_position_embeddings ≈ original × factor`（Mistral 8192×36=294912；gpt-oss 4096×32=131072；OLMo 8192×8=65536；V4 65536×16=1,048,576）。Qwen 相反：仓库仍是 default RoPE，1.01M 是推理覆盖。Llama 4 Scout 的 `rope_scaling` 只解释到 128K，10M 靠 iRoPE。

Nemotron 3 Nano 的 config 是 262144；yaml 记官方称可到 1M，但本仓没有 YaRN 字段，外推机制未公开。

## 关键数字表

字段取文本骨干。Llama 4 / Gemma 4 / Qwen3.5 / MiniMax / Kimi / Muse 在 `text_config`。Mistral Large 3 无 `config.json`，读 `params.json`。读不到的写「未公开」。`rope_scaling` 为 JSON `null` 的写成 `null`，与「未写入」分开。Gemma 4 局部/全局 theta 与部分旋转读 `text_config.rope_parameters`，没有 `rope_local_base_freq`。

| 模型 | `max_position_embeddings` | `rope_theta` | `rope_scaling` 或等价 | `partial_rotary_factor` | NoPE | 局部/全局 theta | `qk_rope_head_dim` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [OLMo 3 32B](../30-model-cards/olmo-3-32b.md) | 65536 | 500000 | `rope_type=yarn`，`factor=8`，原长 8192 | 未公开 | 无 | 未公开 | 未公开 |
| [DeepSeek-V4-Flash](../30-model-cards/deepseek-v4-flash.md) | 1048576 | 10000；压缩支路 `compress_rope_theta=160000` | `type=yarn`，`factor=16`，原长 65536 | 未公开 | 无 | 未公开 | 64 |
| [DeepSeek-V4-Pro](../30-model-cards/deepseek-v4-pro.md) | 1048576 | 同 Flash | 同 Flash | 未公开 | 无 | 未公开 | 64 |
| [Gemma 4 26B-A4B](../30-model-cards/gemma-4-26b-a4b.md) | 262144 | 全局 1e6 / 局部 1e4 | 无 `rope_scaling`；`rope_parameters` 分类型 | `full_attention.partial_rotary_factor=0.25`；`sliding_attention` 未写入该字段 | 无整层 NoPE；p-RoPE 留 75% 维不转 | `rope_parameters.sliding_attention.rope_theta=10000` / `full_attention.rope_theta=1000000` | 未公开 |
| [Gemma 4 31B](../30-model-cards/gemma-4-31b.md) | 262144 | 同 26B-A4B | 同左 | 同左 | 同左 | 同左 | 未公开 |
| [Llama 4 Maverick](../30-model-cards/llama-4-maverick.md) | 1048576 | 500000.0 | `null` | 未公开 | 有：`no_rope_layers` 每 4 层 1 个 `0`，共 12 层 | 未公开 | 未公开 |
| [Llama 4 Scout](../30-model-cards/llama-4-scout.md) | 10485760 | 500000.0 | `rope_type=llama3`，`factor=16`，原长 8192 | 未公开 | 同 Maverick | 未公开 | 未公开 |
| [Muse Glimmer 30B](../30-model-cards/muse-glimmer-30b.md) | 131072 | 滑窗层 500000.0 | `rope_type=default` | 未公开 | 有：全注意层 `layer_rope_theta=0`，13 层 | 滑窗 500000 / 全注意 0 | 未公开 |
| [Phi-4](../30-model-cards/phi-4.md) | 16384 | 250000 | `null` | 未公开 | 无 | 未公开 | 未公开 |
| [MiniMax-M3](../30-model-cards/minimax-m3.md) | 1048576 | 5000000 | 未公开 | 0.5；另有 `rotary_dim=64` | 无 | 未公开 | 未公开 |
| [Mistral Large 3](../30-model-cards/mistral-large-3.md) | 294912 | 10000.0 | `yarn.factor=36`，原长 8192；另有 `llama_4_scaling.beta=0.1` | 未公开 | 无整层 NoPE；MLA 头内拆 NoPE 维 128 | 未公开 | 64 |
| [Kimi-K3](../30-model-cards/kimi-k3.md) | 1048576 | 未公开 | 未公开 | 未公开 | 无整层 NoPE；MLA 头内 `qk_nope_head_dim=128` | 未公开 | 64 |
| [Nemotron 3 Nano](../30-model-cards/nemotron-3-nano.md) | 262144 | 10000 | 未公开；yaml 记官方称可到 1M | 1.0 | 无；Mamba-2 层不编 RoPE | 未公开 | 未公开 |
| [gpt-oss-120b](../30-model-cards/gpt-oss-120b.md) | 131072 | 150000 | `rope_type=yarn`，`factor=32`，原长 4096 | 未公开 | 无 | 未公开 | 未公开 |
| [Qwen3.5-397B-A17B](../30-model-cards/qwen3.5-397b-a17b.md) | 262144 | 10000000 | 仓库 `rope_type=default`；模型卡 YaRN `factor=4` 原长 262144 扩到 1010000 | 0.25 | 无；线性层不编 RoPE | 未公开 | 未公开 |
| [Qwen3.8-2.4T-A95B](../30-model-cards/qwen3.8-2.4t-a95b.md) | 262144 | 10000000 | 同左；本仓未写入 YaRN | 0.25 | 同左 | 未公开 | 未公开 |
| [Hy4-preview](../30-model-cards/hy4-preview.md) | 1048576 | 10000000 | `rope_type=default` | 未公开 | 无整层 NoPE；`qk_nope_head_dim=192` | 未公开 | 64 |
| [GLM-5.3](../30-model-cards/glm-5.3.md) | 1048576 | 8000000 | `rope_type=default`；`rope_interleave=true` | 未公开 | 无整层 NoPE；`qk_nope_head_dim=192` | 未公开 | 64 |

Llama 4 另有推理字段：`attn_temperature_tuning=true`，`floor_scale=8192`，`attn_scale=0.1`，`attention_chunk_size=8192`。表里未单列。

## 和别人比

- DeepSeek 系：解耦 RoPE 是 MLA/CSA 能吸收的前提，不是锦上添花。V4 还把压缩支路的 theta 单独做成 160000。
- Qwen / Kimi / Nemotron：多数层根本不走 RoPE。位置只发生在周期性全注意或 MLA。外推时不要给线性层「补」位置。
- Llama 4 / Muse：用隔层 NoPE 换超长规格。Scout 10M 是这条路上最激进的数字，也是最需要自测有效长度的数字。
- Gemma 4：不靠 YaRN 字段打 256K，靠局部/全局两套 theta + p-RoPE。
- Mistral Large 3：YaRN 与 Llama 4 式温度项写在一起，上下文口径还有卡面 256K / `params.json` 294912 / vLLM 示例 262144 三个数，落地不要混用。

## 工程上怎么用

- 先读 `max_position_embeddings`，再读 `rope_scaling` / `rope_parameters` / `yarn`。三者不一致时，按「训练原长 × factor」核对，不要只信营销窗口。
- Qwen 开 1.01M 必须覆盖 `rope_parameters`，并且只在长请求档开。短聊天继续用仓库 default。
- Llama 4 的 `--max-model-len` 不要按 Scout 10M 写 SLA。RoPE 缩放只到 128K，更长靠 NoPE + 温度；有效长度未核实。
- 推理引擎要认 `partial_rotary_factor`、MLA 的 `qk_rope_head_dim`、Llama 4 的 `no_rope_layers`。不认就退回全转 RoPE，长窗口会静默变差。
- 评测长上下文用中间插入事实，不用「config 写了 1M」。规格、外推、有效是三件事。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 旋转位置编码 | RoPE | 把位置写成 Query/Key 的转角 |
| 解耦 RoPE | decoupled RoPE | 内容维不转，另留一小截专门转，MLA 才能压缩 |
| 无位置编码 | NoPE | 这层注意力不看座位号 |
| 交错 RoPE | iRoPE | 多数层 RoPE、隔层 NoPE，推理时再拧注意力温度 |
| 部分旋转 | partial RoPE | 只转头维的一部分 |
| 比例 RoPE | p-RoPE | Gemma 4 全局层：按头维算频率，未转维当恒等 |
| 调整基频 | ABF | 把 `rope_theta` 调大 |
| YaRN | Yet another RoPE extensioN | 分段缩放 RoPE 频率以拉长窗口 |
| 训练原长 | original max position | 位置编码真正学会的长度 |
| 规格窗口 | max position embeddings | 配置允许的最长下标 |
| 有效窗口 | effective context | 任务上还能找得到远处事实的长度 |
| 注意力温度缩放 | attention temperature tuning | 超长时放大 Query，避免 softmax 摊平；不是聊天采样温度 |

## 来源

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [RoFormer / RoPE 论文](https://arxiv.org/abs/2104.09864)
- [ALiBi 论文](https://arxiv.org/abs/2108.12409)
- [Position Interpolation 论文](https://arxiv.org/abs/2306.15595)
- [YaRN 论文](https://arxiv.org/abs/2309.00071)
- [LongRoPE 论文](https://arxiv.org/abs/2402.13753)
- [DeepSeek-V2 论文](https://arxiv.org/abs/2405.04434)
- [The Llama 4 herd（Meta，2025-04-05）](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [Llama 4 参考实现 model.py](https://github.com/meta-llama/llama-models/blob/main/models/llama4/model.py)
- [Llama 4 MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Qwen/Qwen3.5-397B-A17B 模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- [Qwen/Qwen3.8-2.4T-A95B 模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)
- [Gemma 4 技术报告 arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
- [Gemma 4 官方模型卡](https://ai.google.dev/gemma/docs/core/model_card_4)
- [gpt-oss-120b 模型卡](https://huggingface.co/openai/gpt-oss-120b)
- [Mistral Large 3 模型卡](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)
- 本仓一手 `data/raw/<slug>/config.json`（Mistral 为 `params.json`）
