# 显存与 KV cache

生成式模型在推理时需要同时存放权重、历史位置的键值缓存（KV cache）、临时激活和通信缓冲。固定权重精度后，长对话的新增显存需求主要来自缓存。全注意力保留所有历史位置，滑动窗口只保留最近一段，线性注意力还需要为每条序列保存固定状态。以下估算使用 `tools/estimate.py` 和仓内配置快照。

<a id="演进图"></a>

## 一次请求占用的显存

```mermaid
flowchart TB
    subgraph mem["一张卡上的显存"]
        W["权重常驻"]
        KV["KV cache 随长度涨"]
        ACT["激活与通信缓冲"]
    end
    IN["一次请求"] --> W
    IN --> KV
    IN --> ACT
```

估算峰值时，先扣除常驻权重和临时工作区，再计算剩余空间能容纳多少条会话。路线概览见 [注意力与长上下文](../10-routes/attention-long-context.md)。

## 正文

### 为什么长上下文吃显存

生成时每层要把过去 token 的 Key、Value 留下来，否则下一步还得从头算。这就是 KV cache（键值缓存）。

全注意力的 KV 占用随序列长度线性增长。预填阶段计算整段注意力，计算量随序列长度平方增长。增量解码阶段每次只增加一个查询位置，每步注意力计算量和 KV 读取量都随历史长度线性增长。

粗算（MHA/GQA、BF16、batch=1）：

`KV 字节 ≈ 2 × 层数 × KV 头数 × 头维 × 序列长 × 2`

前一个 2 是 K 与 V，后一个 2 是 BF16 的每元素字节。把序列长换成 131072，再除以 1e9，就是下面表里的「128K KV GB」。

### MHA / GQA

多头注意力（Multi-Head Attention, MHA）：Query 头数等于 KV 头数。分组查询注意力（Grouped-Query Attention, GQA）：多个 Query 头共享一组 KV 头。

**实例：Phi-4。** 40 层，10 个 KV 头，`head_dim=128`。

`2 × 40 × 10 × 128 × 2 = 204800` 字节/token → 128K 约 26.84 GB。

按标称 14B 参数乘 2 字节得到 28 GB。按[实际分片体积](../30-model-cards/phi-4.md)做部署预算，应从约 29.3 GB 起算。原生窗口为 16K，单条满长 KV 约 3.36 GB。四条独立会话的容量估算见[选型指南](../00-overview/selection-guide.md)。表内 128K 是跨模型统一换算，不能据此推断 Phi-4 能处理该长度的输入。

Llama 4 Scout / Maverick 同是 48 层、8 个 KV 头、`head_dim=128`，每 token 都是 196608 字节，128K KV 约 25.77 GB。Maverick 总参 400B，账单在权重；Scout 109B，KV 占比更高。两者都带 iRoPE（交错旋转位置编码），不改这条线性公式。

### MLA

多头潜在注意力（Multi-head Latent Attention, MLA）：cache 里存低秩潜向量 `c^KV`（长度 `kv_lora_rank`）和 RoPE 键（长度 `qk_rope_head_dim`），用时再展开。

`每 token 字节 = 层数 × (kv_lora_rank + qk_rope_head_dim) × 2`

**实例：Mistral Large 3。** 61 层，`kv_lora_rank=512`，`qk_rope_head_dim=64`。

`61 × (512+64) × 2 = 70272` 字节/token → 128K 约 9.21 GB。

若按 config 里的 128 个 KV 头、`head_dim=192` 做成 MHA，同一 61 层会是 `2 × 61 × 128 × 192 × 2 ≈ 6.0e6` 字节/token，128K 约 786 GB。MLA 把斜率砍掉约两个数量级。GLM-5.3、Hy4-preview 的 MLA 段同样是 78 层 × (512+64) × 2；config 带 `index_head_dim`，公式名 `mla_dsa+indexer`，合计 99840 字节/token，128K 约 13.09 GB。

### 滑窗混合

滑动窗口注意力（sliding window attention）：这一层只看最近 `window` 个 token。给 128K 对照表时，滑窗层按 `window/131072` 折算；全注意层仍按 1.0。Gemma 4 / Muse / OLMo 3 / gpt-oss 用 `layer_types` 标明哪些层是 `sliding_attention`。

**实例：Gemma 4 31B。** 50 层局部（8 个 KV 头改为 16 头 × `head_dim=256`，窗 1024）+ 10 层全局（`num_global_key_value_heads=4`，`global_head_dim=512`）。

等效 88320 字节/token，128K 约 11.58 GB。若 60 层全按局部 GQA 全长计，会到约 128 GB。若引擎仍为局部层预留全长缓存，就无法获得上述显存节省。

Muse Glimmer 30B：39 滑窗（窗 2048、2 个 KV 头）+ 13 全注意 → 13936 字节/token，128K 约 1.83 GB，约为 [BF16 权重文件体积 59.6 GB](../30-model-cards/muse-glimmer-30b.md) 的 3.1%。OLMo 3 窗 4096、gpt-oss 窗 128，折算系数差一截。

### 线性注意力与 SSM

线性注意力 / 状态空间（SSM）：历史收成固定大小的递推状态，不随 n 增长。per-token KV 记 0。状态单独一列，读得出就估，读不出写未估。

**实例：Qwen3.8-2.4T-A95B。** 69 层 Gated DeltaNet + 23 层门控 GQA。GQA 段 `2 × 23 × 4 × 256 × 2 = 94208` 字节/token；线性段 0。128K KV 约 12.35 GB。线性状态按 config 的 `linear_num_value_heads × value_dim × key_dim`（fp32）估算约 599 MB，不随 128K 涨。

Kimi-K3：24 层门控 MLA 给出 27648 字节/token（128K 约 3.62 GB），69 层 KDA per-token=0。KDA 固定状态按 GDN 公式估约 0.461 GB。Nemotron 3 Nano：6 层 GQA + 23 层 Mamba-2，GQA 段只有 6144 字节/token；Mamba-2 固定状态约 0.050 GB。

### 混合：CSA/HCA 与 MSA

DeepSeek V4 没有 `kv_lora_rank`。config 给出每层 `compress_ratios`（4=CSA，128=HCA，0=滑窗）和 `sliding_window=128`。脚本按「GQA 维 × 1/压缩比 + 近端滑窗」估算，CSA 层再加 indexer：`index_head_dim × 1` 字节/token（FP8，单 key，与 `index_n_heads` 无关）。公式名 `csa_hca+indexer`。见 [DeepSeek-V3.2 论文](https://arxiv.org/abs/2512.02556) §2.1。

Flash：压缩+滑窗 11158 字节/token，CSA indexer 2688，合计 13846 → 128K 约 1.81 GB。Pro：压缩+滑窗 15978 + indexer 3840 = 19818 → 128K 约 2.60 GB。论文口径是 1M 下相对 V3.2 的百分比，不是这张 128K 绝对 GB。见 [V4 论文](https://arxiv.org/html/2606.19348) 与 [Flash 模型卡](../30-model-cards/deepseek-v4-flash.md)。

MiniMax-M3 的 MSA（MiniMax Sparse Attention）按块选择历史。60 层 GQA 每个位置共保存 122880 字节主 KV，128K 约 16.11 GB。每步只有 3 层全量读取，另外 57 层按块选择。下一步选中的块可能变化，不能据此缩小历史存储预算。

### 五个补全公式

**KDA 固定状态（Kimi-K3）。** `linear_attn_config`：`num_heads=96`，`head_dim=128`，`short_conv_kernel_size=4`，69 层，满秩（`use_full_rank_gate=true`）。复用 GDN：S 矩阵 `v_heads × v_dim × k_dim`，K/V 同宽。

```text
S    = 69 × 96 × 128 × 128 × 4 = 434110464
conv = 69 × 4 × (96×128 + 96×128) × 4 = 27131904
合计 = 461242368 B ≈ 0.461 GB
```

**Mamba-2 固定状态（Nemotron 3 Nano）。** 23 层 `M`；`mamba_num_heads=64`，`mamba_head_dim=64`，`ssm_state_size=128`，`conv_kernel=4`，`n_groups=8`，`mamba_ssm_cache_dtype=float32`。

```text
SSM  = 23 × 64 × 64 × 128 × 4 = 48234496
conv_dim = 64×64 + 2×8×128 = 6144
conv = 23 × 4 × 6144 × 4 = 2260992
合计 = 50495488 B ≈ 0.050 GB
```

**CSA indexer（DeepSeek-V4-Flash）。** 只加在 CSA 层（HCA 无索引器）。每 token 只缓存一条 indexer key：`index_head_dim × 1` 字节（FP8），与 `index_n_heads` 无关。Flash：`index_head_dim=128`，21 层 CSA；`index_n_heads=64` 是 query 头数；`index_topk=512` 只影响算力。见 [DeepSeek-V3.2 论文](https://arxiv.org/abs/2512.02556) §2.1。

```text
indexer B/token = 21 × 128 × 1 = 2688
压缩+滑窗       = 11158
合计            = 13846 → 128K = 13846 × 131072 / 1e9 ≈ 1.81 GB
```

**MLA + DSA indexer（Hy4-preview / GLM-5.3）。** MLA 缓存潜向量与 RoPE 键，再加 indexer key（FP8，单 key）。78 层，`kv_lora_rank=512`，`qk_rope_head_dim=64`，`index_head_dim=128`。

```text
78 × (512 + 64) × 2 + 78 × 128 × 1 = 89856 + 9984 = 99840
→ 128K = 99840 × 131072 / 1e9 ≈ 13.09 GB
```

**MSA 单次选中量（MiniMax-M3）。** 单层 GQA = `2 × 4 × 128 × 2 = 2048` 字节/token。3 层全注意读取全长；57 层 MSA 各选 `16 × 128 = 2048` 个位置，忽略局部块、索引和重叠。

```text
上界 = 60 × 2048 = 122880 B/token → 128K ≈ 16.11 GB
单次选中量 = (3 × 131072 + 57 × 2048) × 2048 ≈ 1.04 GB
```

## 关键数字表

估算。命令：`python3 tools/estimate.py --format md`。
前提：batch=1，BF16 KV，128K=131072 token，权重按 `weights.dtype` 估算，`estimate_basis: shards` 时按分片合计，最低卡数 = ceil((权重+128K KV+已知固定状态)/(卡显存×0.9))。未计入激活与通信缓冲。
128K 是对照长度。OLMo 3 32B 和 Phi-4 的原生上限分别为 64K 和 16K。
每 token FLOPs ≈ 2×激活参数（注意力二次项忽略）。训练 FLOPs 缺 `training.pretrain_tokens_t` 时为未核实。
固定状态 GB 是线性/KDA/Mamba 不随序列增长的部分。MiniMax 按完整历史计，单步选中量见备注。

| 模型 | 权重估算 GB | HF 文件合计 GB | KV B/token | 固定状态 GB | 128K KV GB | H100 卡 | H200 卡 | token FLOPs | 训练 FLOPs | 公式 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| OLMo 3 32B | 64.0 | 64.5 | 71680 | — | 9.40 | 2 | 1 | 64.00 GFLOPs | 1056.00 ZFLOPs | gqa_sliding |
| DeepSeek-V4-Flash | 156.2 | 159.6 | 13846 | — | 1.81 | 3 | 2 | 26.00 GFLOPs | 2496.00 ZFLOPs | csa_hca+indexer |
| DeepSeek-V4-Pro | 880.0 | 864.7 | 19818 | — | 2.60 | 13 | 7 | 98.00 GFLOPs | 9702.00 ZFLOPs | csa_hca+indexer |
| DeepSeek-V4.1-Flash-1214 | 510.3 | 510.3 | 3240 | — | 0.42 | 8 | 5 | 32.00 GFLOPs | 未核实 | csa2_shared |
| Gemma 4 26B-A4B | 50.4 | 51.6 | 22080 | — | 2.89 | 1 | 1 | 7.60 GFLOPs | 未核实 | gqa_sliding |
| Gemma 4 31B | 61.4 | 62.5 | 88320 | — | 11.58 | 2 | 1 | 61.40 GFLOPs | 未核实 | gqa_sliding |
| Llama 4 Maverick | 800.0 | 803.2 | 196608 | — | 25.77 | 12 | 7 | 34.00 GFLOPs | 2244.00 ZFLOPs | gqa |
| Llama 4 Scout | 218.0 | 217.3 | 196608 | — | 25.77 | 4 | 2 | 34.00 GFLOPs | 4080.00 ZFLOPs | gqa |
| Muse Glimmer 30B | 59.2 | 59.6 | 13936 | — | 1.83 | 1 | 1 | 59.20 GFLOPs | 未核实 | gqa_sliding |
| Phi-4 | 28.0 | 29.3 | 204800 | — | 26.84 | 1 | 1 | 28.00 GFLOPs | 823.20 ZFLOPs | gqa |
| MiniMax-M3 | 856.0 | 854.2 | 122880 | — | 16.11 | 13 | 7 | 46.00 GFLOPs | 未核实 | gqa_msa |
| MiniMax-M3.1-Flash | 252.4 | 252.4 | 122880 | — | 16.11 | 4 | 3 | 46.00 GFLOPs | 未核实 | gqa_msa |
| Mistral Large 3 | 675.0 | 681.5 | 70272 | — | 9.21 | 10 | 6 | 82.00 GFLOPs | 未核实 | mla |
| Mistral-Large-4 (NVFP4) | 610.0 | 610.0 | 78208 | — | 10.25 | 9 | 5 | 104.00 GFLOPs | 未核实 | mla_dsa_shared |
| Kimi-K3 | 1400.0 | 1560.9 | 27648 | 0.461 | 3.62 | 20 | 12 | 208.00 GFLOPs | 未核实 | kda_mla |
| Kimi-K3.1-Pro | 1561.3 | 1561.3 | 30720 | 0.461 | 4.03 | 22 | 13 | 208.00 GFLOPs | 未核实 | kda_dsa+indexer |
| Nemotron 3 Nano | 63.2 | 63.2 | 6144 | 0.050 | 0.81 | 1 | 1 | 6.40 GFLOPs | 480.00 ZFLOPs | mamba_gqa |
| gpt-oss-120b | 58.4 | 130.5 | 36900 | — | 4.84 | 1 | 1 | 10.26 GFLOPs | 未核实 | gqa_sliding |
| Qwen3.5-397B-A17B | 794.0 | 806.8 | 30720 | 0.196 | 4.03 | 12 | 7 | 34.00 GFLOPs | 未核实 | gdn_gqa |
| Qwen3.8-2.4T-A95B | 4800.0 | 4892.4 | 94208 | 0.599 | 12.35 | 67 | 38 | 190.00 GFLOPs | 未核实 | gdn_gqa |
| Qwen4-35B-A3B | 113.6 | 113.6 | 21120 | 0.066 | 2.77 | 2 | 1 | 6.00 GFLOPs | 未核实 | gdn_qsa+indexer |
| Hy4-preview | 1540.0 | 1560.0 | 99840 | — | 13.09 | 22 | 13 | 98.00 GFLOPs | 未核实 | mla_dsa+indexer |
| GLM-5.3 | 744.0 | 755.6 | 99840 | — | 13.09 | 11 | 6 | 80.00 GFLOPs | 6840.00 ZFLOPs | mla_dsa+indexer |
| GLM-5.4 | 780.2 | 780.2 | 未估 | — | 未估 | 未估 | 未估 | 未核实 | 未核实 | loop_indexed |

卡数只作显存容量折算。分片合计包含打包数据和量化元数据，不能保证引擎装载后保持同样布局。尤其是 NVFP4，需核对设备、算子和运行时是否原生支持；若加载时转换成更高精度，应按转换后的驻留空间重算。gpt-oss 的 HF 130.5 GB 含 `original/` 目录；MXFP4 本体约 60.8 GiB。

表中的 DeepSeek V4.1 使用 BF16 对照口径，不能直接和官方按 FP4 主缓存报告的 890 字节比较。Qwen4 的 21,120 字节包括 20,480 字节主 KV 与 640 字节索引，另列固定状态。MiniMax 的命中块只说明一次选择涉及的数据量，未选中的历史可能仍需驻留。GLM-5.4 缺少已核实的循环缓存布局，留为未估，原因见[循环层状态](../10-routes/loop-transformer.md)。

## 和别人比

- **压缩 KV 为什么省（V4-Pro 与全长 GQA）。** indexer 缓存很小（Pro 3840 B/token）。V4-Pro 128K KV 约 2.60 GB。Llama 4 Maverick 总参更小（400B vs 1.6T），全层 GQA 的 128K KV 是 25.77 GB。若 Pro 61 层按 config 的 1 个 KV 头、`head_dim=512` 做全长 GQA，约 12.5 万字节/token。论文比较的是 1M 上下文时 V4 与 V3.2 的缓存，基线架构和上下文都不同。见 [V4-Pro 模型卡](../30-model-cards/deepseek-v4-pro.md)。
- **滑窗混合为什么省（Gemma 4 / Muse）。** Gemma 4 31B 和 Phi-4 的 BF16 权重分别约为 61.4 GB 和 28 GB。统一按 128K 外推时，KV 分别为 11.58 GB 和 26.84 GB。Phi-4 的原生窗口为 16K，对应约 3.36 GB 的 KV。Phi-4 全层全注意；Gemma 50/60 层只看 1024 窗。Muse 把 KV 头降到 2、再加 2048 窗，30B 模型 128K KV 不到 2 GB。
- **线性层的固定状态**。单条 128K 序列，Qwen3.8 的 KV 约 12.35 GB，固定状态约 0.599 GB。Kimi K3 的两项分别约 3.62 GB 和 0.461 GB。增加并发时，每条序列都需要自己的状态。
- MiniMax M3 的 MSA 减少了参与注意力计算的块数。若引擎仍保留所有历史块，显存需求按全长 GQA 上界估算。仅凭计算加速比无法判断缓存节省量。

## 工程上怎么用

先按部署变体确定权重和缓存精度。若使用相同前缀，可进一步测量前缀复用率和淘汰频率，见 [效率与推理](../10-routes/efficiency-inference.md)。显存估算只能给出容量下限。Mistral Large 3 按表中假设至少需要 6 张 H200，官方示例使用 8 张。实际并行度还受模型切分、通信缓冲与峰值激活限制。

引擎缺少对应算子时，可能无法加载模型，也可能采用不同的缓存表示。检查[逐模型部署配方](./deployment-recipes.md)和实际分配量后，再考虑使用 FP8 缓存。将单个元素从 16 位改成 8 位可节省一半数据区空间，缩放因子与块内空闲另计。精度比较见[量化与投机解码](./quantization-speculative.md)。

估算 1M 时需按层重算。若每个位置都保留一条等宽记录，普通 GQA 和全长 MLA 的缓存都会随位置数线性增长。固定窗口在达到上限后不再增长，线性注意力的固定状态也无需乘以 8。最后还要核查模型本身是否支持 1M 位置。

## 术语表

| 术语 | 白话 |
| --- | --- |
| KV cache | 为了不重复算过去，把每层的 Key、Value 摊在显存里 |
| MHA | 每个 Query 头自己一本 KV 笔记 |
| GQA | 几组 Query 头合看一本 KV 笔记 |
| MLA | 笔记先压成一张潜向量卡片，用时再展开 |
| 滑窗 | 这一层只留最近 window 个 token |
| 线性注意力 / SSM / KDA / Gated DeltaNet | 历史收成固定摘要，显存不再随 n 涨 |
| CSA / HCA | V4 先按比例压缩历史，再稀疏或稠密看 |
| MSA | MiniMax 的块稀疏注意力，主要砍算力 |
| 估算 | 由公式和 config 算出，不是集群实测 |

## 来源

- 数字：`python3 tools/estimate.py --format md`，config 在 `data/raw/<slug>/`
- [注意力与长上下文](../10-routes/attention-long-context.md)
- [30 模型架构](../30-model-cards/README.md)
- [DeepSeek-V4 论文](https://arxiv.org/html/2606.19348)
- [DeepSeek-V3.2 论文](https://arxiv.org/abs/2512.02556)
- [Mistral Large 3 模型卡](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)
- [Gemma 4 31B config](https://huggingface.co/google/gemma-4-31B/blob/main/config.json)
- [Kimi K3 模型卡](https://huggingface.co/moonshotai/Kimi-K3)
- [互联与显存](../60-hardware-kernels/interconnect-memory.md)
