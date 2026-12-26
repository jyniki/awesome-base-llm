# 开放权重模型的架构演进与部署成本

模型规模、单次计算和显存占用可以朝不同方向变化。要判断一项架构改动是否适合自己的负载，先分清它影响的是权重常驻、历史状态、每步读取量，还是必须串行完成的计算。

## 2026 年第四季度：相同的百万上下文，不同的部署约束

| 模型与配置来源 | 计算或存储发生了什么变化 | 部署前优先核查 |
|---|---|---|
| [DeepSeek V4.1 Flash 1214](../30-model-cards/deepseek-v4.1-flash-1214.md) | 因果编码器为解码器提供全局状态，局部滑窗可重建 | 分开测量长输入预填充、冷恢复与持续解码，区分全局缓存和活跃请求显存 |
| [Qwen4 35B-A3B](../30-model-cards/qwen4-35b-a3b.md) | 30 层递推状态与 10 层块选择结合；另有 N-gram 嵌入 | 估计常驻空间要计入额外嵌入；选择 2,048 个位置不等于只需保存这些位置 |
| [GLM-5.4](../30-model-cards/glm-5.4.md) | 复用中间 28 层，78 组参数对应 106 次主干层执行 | 检查引擎在第二次进入同一层时如何寻址缓存，测量串行延迟 |
| [Kimi K3.1 Pro](../30-model-cards/kimi-k3.1-pro.md) | 69 层 KDA 搭配 24 层门控稀疏注意力 | 同时计入递推状态、主缓存和索引，检查分块预填充与前缀复用 |
| [MiniMax M3.1 Flash](../30-model-cards/minimax-m3.1-flash.md) | 60 层均使用稀疏块选择 | 按完整历史核算存储，按命中块分析访问量，另测块调入延迟 |
| [Mistral Large 4 NVFP4](../30-model-cards/mistral-large-4.md) | 低精度专家权重与跨层 KV 共享并存 | 先查设备是否支持所需算子，再核对解包后的占用、共享组和授权范围 |

对照实验可选 8K、32K、128K 三档输入，固定输出长度和并发数，分别测冷启动与复用同一前缀的场景。显存随长度变化的斜率主要反映逐位置缓存；短输入下已经很高的占用还要查常驻权重、固定状态和工作区。若引擎预分配整池显存，改读实际占用块数，不能从进程显存曲线推断没有缓存增长。

计算过程见[循环层](../10-routes/loop-transformer.md)、[混合注意力](../10-routes/attention-long-context.md)和[显存表](../50-inference/memory-kv-cache.md)。以下各表保留截至 2026 年 8 月的 18 款历史样本；全量数据见[模型卡索引](../30-model-cards/README.md)。

## 演进图

```mermaid
flowchart LR
    A["2024 稠密全注意"] --> B["2025 滑窗与 MoE"]
    B --> C["2026 线性注意力加 2T"]
    C --> D["合同从宽松再收条款"]
```

## 稀疏度：总参 / 激活随时间

稀疏度（sparsity，白话：花名册很长，每个字只叫几个人）= 总参 ÷ 激活。稠密模型是 1.0×。历史对照用 [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) 官方 671B / 37B = 18.1×，不在本仓 18 卡里。

| 模型 | 日期 | 总参 | 激活 | 稀疏度 | 区间 |
| --- | --- | ---: | ---: | ---: | --- |
| Phi-4 | 2024-12-12 | 14B | 14B | 1.0× | 稠密 |
| Llama 4 Scout | 2025-04-05 | 109B | 17B | 6.4× | 中稀疏 |
| Llama 4 Maverick | 2025-04-05 | 400B | 17B | 23.5× | 高稀疏 |
| gpt-oss-120b | 2025-08-05 | 116.83B | 5.13B | 22.8× | 高稀疏 |
| DeepSeek-V4-Flash | 2026-04-24 | 284B | 13B | 21.8× | 高稀疏 |
| DeepSeek-V4-Pro | 2026-04-24 | 1.6T | 49B | 32.7× | 本仓最高 |
| Gemma 4 26B-A4B | 2026-04-02 | 25.2B | 3.8B | 6.6× | 中稀疏 |
| Gemma 4 31B | 2026-04-02 | 30.7B | 30.7B | 1.0× | 稠密 |
| Qwen3.8-2.4T-A95B | 2026-08-12 | 2.4T | 95B | 25.3× | 高稀疏 |
| Kimi-K3 | 2026-07-27 | 2.8T | 104B | 26.9× | 高稀疏 |

Llama 4 两档激活同为 17B，Scout 6.4×、Maverick 23.5×。Gemma 4 同时放 6.6× 的 MoE 与 1.0× 的稠密。gpt-oss 22.8×，和 Maverick 同一量级，总参小一个数量级。

V3 18.1× → V4-Pro 32.7×。Qwen3.8 25.3× 低于 V4-Pro，总参更高。

```mermaid
xychart-beta
    title Sparsity total over active
    x-axis [Phi4, L4Mav, gptoss, V4Pro, Q38, K3]
    y-axis "ratio" 0 --> 40
    bar [1.0, 23.5, 22.8, 32.7, 25.3, 26.9]
```

## 全注意力层占比下降

全注意 = `layer_types` 的 `full_attention`、K3 的 `full_attn_layers`、Nemotron 的 `*`、MiniMax `sparse_disable_index_value=0`、以及无混合时的全层 GQA/MLA。CSA / HCA / DSA / 滑窗 / 线性 / KDA / Mamba / MSA 不计。口径与 `tools/estimate.py` 的 `full_attention_share` 相同。

历史对照：Llama 3 系列全层 GQA，按 100% 计，不在本仓 18 卡。

| 模型 | 全注意 / 分母 | 占比 | 公式 |
| --- | ---: | ---: | --- |
| Llama 4 Scout / Maverick | 48/48 | 100% | gqa |
| Mistral Large 3 | 61/61 | 100% | mla |
| GLM-5.3 | 78/78 | 100% | mla_dsa+indexer |
| gpt-oss-120b | 18/36 | 50% | gqa_sliding |
| Kimi-K3 | 24/93 | 25.8% | kda_mla |
| Qwen3.5 / Qwen3.8 / OLMo 3 / Muse | 15/60、23/92、16/64、13/52 | 25% | gdn_gqa / gqa_sliding |
| Nemotron 3 Nano | 6/29 | 20.7% | mamba_gqa |
| Gemma 4 26B / 31B | 5/30、10/60 | 16.7% 即 1/6 | gqa_sliding |
| MiniMax-M3 | 3/60 | 5% | gqa_msa |
| DeepSeek-V4 / Hy4 | 0/43、0/61、0/78 | 0% | csa_hca+indexer / mla_dsa+indexer |

一条可见的下降链：Llama 3 100% → Gemma 4 1/6 → K3 24/93 → Nemotron 6/29 → Qwen3.8 23/92。Nemotron 分母是 Mamba-2 + GQA，不含纯 MoE 槽。

GLM-5.3 与 Hy4 同属 MLA-DSA 家族：GLM 的 config 没有 `layer_types`，脚本走 MLA 记 78/78；Hy4 写满 `deepseek_sparse_attention`，记 0/78。这是字段口径，不是 Hy4 比 GLM 更不「全注意」。

```mermaid
xychart-beta
    title Full attention percent
    x-axis [L4, Gemma4, Nemo, K3, Q38, V4Pro]
    y-axis "percent" 0 --> 100
    bar [100, 16.7, 20.7, 25.8, 25.0, 0]
```

## 原生上下文 vs 有效上下文

原生上下文取 `max_position_embeddings`。有效上下文要看 RULER、NIAH、[LongBench v2](https://longbench2.github.io/) 是否还站得住。找不到公开复现写未核实。

| 模型 | 原生 | 官方扩展 | 公开评测 | 来源 |
| --- | ---: | --- | --- | --- |
| Llama 4 Scout | 10M | 预训练/后训练先 256K | 官方称文本 NIAH 检索可到 10M；RULER 有效长度未核实 | [Llama 4 博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) |
| Llama 4 Maverick | 1M | — | RULER / LongBench v2 未核实 | 同上 |
| Nemotron 3 Nano | 256K | 正文称 1M | 官方 RULER-100：256k 92.9、512k 91.3、1M 86.3 | [Nemotron 3 Nano 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) |
| Qwen3.5-397B-A17B | 256K | YaRN 1.01M | 官方 LongBench v2 63.2；RULER 未核实 | [Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5) |
| Qwen3.8-2.4T-A95B | 256K | YaRN 1.01M | [Qwen3.8-Max 博客](https://qwen.ai/blog?id=qwen3.8) LongBench v2 66.3、MRCR v2 256K 八针 92.9。博客报 Max，开源卡是 2.4T-A95B | 官方博客 |
| DeepSeek-V4 两档 | 1M | — | RULER / LongBench v2 未核实 | — |
| Kimi-K3 / MiniMax-M3 / GLM-5.3 / Hy4 | 1M | — | 未核实 | — |
| Mistral Large 3 | 294912 | 卡面 256K | 未核实 | `params.json` |
| gpt-oss-120b | 128K | — | 未核实 | — |
| Gemma 4 | 256K | — | 未核实 | — |
| Phi-4 | 16K | — | 未核实 | — |
| OLMo 3 | 64K | — | 未核实 | — |
| Muse Glimmer | 128K | 卡面写 131072+ | 未核实 | — |

规格窗口不等于有效窗口。Scout 的 10M 不要写进 SLA。Qwen 的 1.01M 要在推理时覆盖 `rope_parameters`。

## 每 token 推理 FLOPs 与 KV bytes/token

估算。FLOPs ≈ 2 × 激活参数，忽略注意力二次项。KV 为 BF16、batch=1，公式见 `tools/estimate.py`。下表摘 `diff_models.py`。

| 模型 | KV B/token | 每 token FLOPs | 相对 Phi-4 KV |
| --- | ---: | ---: | ---: |
| Phi-4 | 204800 | 28.00 GFLOPs | 1.00× |
| Llama 4 两档 | 196608 | 34.00 GFLOPs | 0.96× |
| MiniMax-M3 | 122880 | 46.00 GFLOPs | 0.60× |
| Gemma 4 31B | 88320 | 61.40 GFLOPs | 0.43× |
| Qwen3.8 | 94208 | 190.00 GFLOPs | 0.46× |
| GLM-5.3 / Hy4 | 99840 | 80 / 98 GFLOPs | 0.49× |
| OLMo 3 | 71680 | 64.00 GFLOPs | 0.35× |
| Mistral Large 3 | 70272 | 82.00 GFLOPs | 0.34× |
| gpt-oss-120b | 36900 | 10.26 GFLOPs | 0.18× |
| Qwen3.5 | 30720 | 34.00 GFLOPs | 0.15× |
| Kimi-K3 | 27648 | 208.00 GFLOPs | 0.14× |
| Gemma 4 26B | 22080 | 7.60 GFLOPs | 0.11× |
| V4-Pro | 19818 | 98.00 GFLOPs | 0.10× |
| Muse Glimmer | 13936 | 59.20 GFLOPs | 0.07× |
| V4-Flash | 13846 | 26.00 GFLOPs | 0.07× |
| Nemotron 3 Nano | 6144 | 6.40 GFLOPs | 0.03× |

KV 下降靠少全注意层、MLA / CSA 压缩、线性与 Mamba 状态不按 token 涨。FLOPs 仍跟激活走：K3 208 GFLOPs、Qwen3.8 190 GFLOPs，比 V4-Pro 的 98 GFLOPs 贵。账单要两列一起看。

同厂商相邻两代见 `diff_models.py` 表 B：V4-Flash→Pro 总参 5.63×，KV 只 +5972 B/token；Qwen3.5→3.8 总参 6.05×，KV +63488；Scout→Maverick 总参 3.67×，KV 不变；Maverick→Glimmer 总参 0.07×，KV −182672。

## 许可证回摆

四类：宽松 Apache-MIT；带条款（GLM-5.3 / Kimi K3 / Qwen3.8-Max）；社区许可（Llama 4 / MiniMax / Nemotron）；本仓 18 卡无专有权重。

```mermaid
timeline
    title License swing 2024 to 2026
    2024-12 : Phi-4 MIT
    2025-04 : Llama 4 Community License
    2025-08 : gpt-oss Apache 2.0
    2025-12 : Mistral Large 3 Apache
    2026-02 : Qwen3.5 Apache 2.0
    2026-04 : DeepSeek V4 MIT and Gemma 4 Apache
    2026-06 : MiniMax Community License
    2026-07 : Kimi K3 License
    2026-08 : Qwen3.8-Max License and GLM-5.3 License
    2026-08 : Muse Glimmer Apache distilled
```

2025 年 4 月 Llama 4 仍走社区许可。随后 gpt-oss、Large 3、Qwen3.5、V4、Gemma 4、Hy4、Glimmer 把 Apache/MIT 做成主流。2026 年 7–8 月旗舰再加收入/月活门槛：K3、Qwen3.8-Max、GLM-5.3。Meta 旗舰收进闭源 Muse Spark，开源只放 Glimmer 蒸馏 30B。条款细则见 [对照篇](./comparison.md)。

## 词表

| 阶段 | 代表 | vocab_size |
| --- | --- | ---: |
| 32K 旧默认 | Llama 1 / 2，不在本仓 18 卡 | 32000 |
| 约 100K–131K | Phi-4 100352；V4 129280；Mistral / Nemotron 131072 | 100352–131072 |
| 150K+ | GLM-5.3 154880；K3 163840 | 154880–163840 |
| 200K 档 | Llama 4 / Muse 202048；gpt-oss 201088 | 201088–202048 |
| 248K–262K | Qwen3.5 / 3.8 248320；Gemma 4 262144 | 248320–262144 |

Gemma 4 的 262144 是本仓最大词表，与原生上下文 262144 同数，不是同一件事。

## 关键数字表

摘 `diff_models.py` 表 A。FLOPs、KV 为估算。

| 日期 | 模型 | 总参 → 激活 | 稀疏度 | 全注意 | 原生上下文 | KV B/token | token FLOPs | 许可 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2024-12-12 | Phi-4 | 14B → 14B | 1.0× | 40/40 | 16K | 204800 | 28.00 GFLOPs | 宽松 Apache-MIT |
| 2025-04-05 | Llama 4 Scout | 109B → 17B | 6.4× | 48/48 | 10M | 196608 | 34.00 GFLOPs | 社区许可 |
| 2025-04-05 | Llama 4 Maverick | 400B → 17B | 23.5× | 48/48 | 1M | 196608 | 34.00 GFLOPs | 社区许可 |
| 2025-08-05 | gpt-oss-120b | 116.83B → 5.13B | 22.8× | 18/36 | 128K | 36900 | 10.26 GFLOPs | 宽松 Apache-MIT |
| 2025-11-20 | OLMo 3 32B | 32B → 32B | 1.0× | 16/64 | 64K | 71680 | 64.00 GFLOPs | 宽松 Apache-MIT |
| 2025-12-02 | Mistral Large 3 | 675B → 41B | 16.5× | 61/61 | 288K | 70272 | 82.00 GFLOPs | 宽松 Apache-MIT |
| 2025-12-15 | Nemotron 3 Nano | 31.6B → 3.2B | 9.9× | 6/29 | 256K | 6144 | 6.40 GFLOPs | 社区许可 |
| 2026-02-16 | Qwen3.5-397B-A17B | 397B → 17B | 23.4× | 15/60 | 256K | 30720 | 34.00 GFLOPs | 宽松 Apache-MIT |
| 2026-04-02 | Gemma 4 26B-A4B | 25.2B → 3.8B | 6.6× | 5/30 | 256K | 22080 | 7.60 GFLOPs | 宽松 Apache-MIT |
| 2026-04-02 | Gemma 4 31B | 30.7B → 30.7B | 1.0× | 10/60 | 256K | 88320 | 61.40 GFLOPs | 宽松 Apache-MIT |
| 2026-04-24 | DeepSeek-V4-Flash | 284B → 13B | 21.8× | 0/43 | 1M | 13846 | 26.00 GFLOPs | 宽松 Apache-MIT |
| 2026-04-24 | DeepSeek-V4-Pro | 1.6T → 49B | 32.7× | 0/61 | 1M | 19818 | 98.00 GFLOPs | 宽松 Apache-MIT |
| 2026-06-01 | MiniMax-M3 | 428B → 23B | 18.6× | 3/60 | 1M | 122880 | 46.00 GFLOPs | 社区许可 |
| 2026-07-27 | Kimi-K3 | 2.8T → 104B | 26.9× | 24/93 | 1M | 27648 | 208.00 GFLOPs | 带条款 |
| 2026-08 | Muse Glimmer 30B | 29.6B → 29.6B | 1.0× | 13/52 | 128K | 13936 | 59.20 GFLOPs | 宽松 Apache-MIT |
| 2026-08-12 | Qwen3.8-2.4T-A95B | 2.4T → 95B | 25.3× | 23/92 | 256K | 94208 | 190.00 GFLOPs | 带条款 |
| 2026-08-25 | GLM-5.3 | 744B → 40B | 18.6× | 78/78 | 1M | 99840 | 80.00 GFLOPs | 带条款 |
| 2026-08-28 | Hy4-preview | 770B → 49B | 15.7× | 0/78 | 1M | 99840 | 98.00 GFLOPs | 宽松 Apache-MIT |

Mistral 的 288K 是 294912÷1024。Gemma / Qwen 的 256K 是 262144。

## 和别人比

- 相对 2024 的 Llama 3 全注意稠密：2026 年旗舰默认是「少数全注意 + 多数线性/压缩」，不是把 100% softmax 拉到 1M。
- 相对「总参最大=最贵」：V4-Pro 1.6T 的 KV 低于 MiniMax 428B；K3 2.8T 的 KV 低于 Qwen3.8 2.4T。
- 相对「1M 都能用」：本仓只有 Nemotron 给出官方 RULER 到 1M；其余 1M 规格多数未核实。
- 相对「开源=Apache」：2026 年 8 月新旗舰里，Hy4 与 Glimmer 仍宽松，K3 / Qwen3.8 / GLM-5.3 带条款。
- 相对闭源：不写传闻分数。开源这边能核的是权重、config、许可证和上面几张表。

## 工程上怎么用

- 选型先看激活与 KV，再看总参。2.4T 权重和 95B 激活不是同一张账单。
- 引擎要认 CSA / KDA / Gated DeltaNet / MSA，否则全注意占比表只是纸面。
- 合同按 [对照篇](./comparison.md) 四类审，不要只搜「MIT」。
- 长上下文先跑 NIAH / RULER 再写 SLA。Scout 10M、Qwen YaRN 1.01M 都是规格。
- 数字复算：`python3 tools/diff_models.py --format md` 与 `--format csv`。

## 结论：2027 该看什么

以下是判断，不是事实。

1. **稀疏度：** 总参还会涨，激活会压在 50B–100B 一带；超过 40× 的旗舰要先问路由是否稳，不要只看倍数。
2. **全注意占比：** 1/4 到 1/6 会变成默认；0 全注意的 CSA/DSA 要看引擎是否把索引器误差吃掉。
3. **有效上下文：** 1M 规格会继续印在卡上；差的是有没有第三方 RULER / LongBench 复现，而不是再印一个 10M。
4. **KV 与 FLOPs：** 每 token 字节会继续降；激活若涨到 100B 以上，FLOPs 会把 KV 省下来的钱吃回去。
5. **许可证：** Apache/MIT 会留在中小档与蒸馏档；2T 级旗舰更常带收入门槛。法务要按模型逐份审。

## 术语表

| 术语 | 白话 |
| --- | --- |
| 稀疏度 | 总参 ÷ 激活。花名册很长，每个字只叫几个人 |
| 激活 | 每个 token 真正算到的参数 |
| 全注意力层 | 对整段序列做稠密 softmax 的层 |
| 原生上下文 | `max_position_embeddings`，位置表长度 |
| 有效上下文 | 评测还过线的长度 |
| KV bytes/token | 每增加 1 个 token，键值缓存涨多少字节 |
| 每 token FLOPs | 生成一步的矩阵乘估算，2×激活 |
| MTP | 多 token 预测，草稿层 |
| MLA / CSA / HCA / DSA / KDA / MSA | 压缩或稀疏注意力，详见各模型卡 |
| 带条款许可 | 看起来像 MIT，但有月活或收入门槛 |

## 来源

- 本仓脚本：`tools/diff_models.py`、`tools/estimate.py`、`tools/estimate_mtp.py`
- 合并表：`data/models.yaml`
- [模型卡索引](../30-model-cards/README.md)
- [时间线](./timeline.md)
- [对照](./comparison.md)
- [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) 671B / 37B
- [Llama 4 博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [Nemotron 3 Nano 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) RULER-100
- [Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5) LongBench v2 63.2
- [Qwen3.8-Max 博客](https://qwen.ai/blog?id=qwen3.8) LongBench v2 66.3
- [LongBench v2](https://longbench2.github.io/)
- [RULER 仓库](https://github.com/NVIDIA/RULER)
