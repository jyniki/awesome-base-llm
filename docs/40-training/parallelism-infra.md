# 并行与基础设施

**一句话：** 大模型训练把一张网切成数据、张量、流水线、专家、序列几块同时算；算力账要写 GPU 类型和 GPU 小时，估算 FLOP 用激活参数。

**白话类比：** 数据并行是多开几家分店卖同一份菜单。张量并行是一道菜几个人同时炒。流水线是后厨按工序排班。专家并行是不同厨师只做自己那一味。

层数与专家数见 [30 模型卡](../30-model-cards/README.md)。

## 切分示意

```mermaid
flowchart TB
    subgraph batch["数据并行 DP"]
        G1["副本 1 一份完整模型"]
        G2["副本 2 另一份数据"]
    end
    subgraph layer["张量并行 TP"]
        T1["一层矩阵切列"]
        T2["另一卡切其余列"]
    end
    subgraph pipe["流水线并行 PP"]
        P1["浅层"] --> P2["中层"] --> P3["深层"]
    end
    subgraph expert["专家并行 EP"]
        E1["专家 0 到 31"]
        E2["专家 32 到 63"]
    end
```

| 缩写 | 英文 | 白话 |
| --- | --- | --- |
| DP | Data Parallelism | 每张卡一份完整（或分片后的）模型，吃不同 batch |
| TP | Tensor Parallelism | 把同一层大矩阵切到多卡，前向要集体通信 |
| PP | Pipeline Parallelism | 按层切开，微批在阶段间流动 |
| EP | Expert Parallelism | 不同专家放不同卡，token 按路由 all-to-all |
| SP | Sequence Parallelism | 把序列维切开，常和 TP 配套省激活显存 |
| CP | Context Parallelism | 超长序列再切，注意力跨卡换 KV |

DeepSeek DualPipe：双向流水线，从管道两端同时喂微批，把前向、反向与 MoE all-to-all 重叠。[DualPipe 仓库](https://github.com/deepseek-ai/DualPipe) 给了气泡公式。相对 1F1B，气泡更小，但每设备存两份参数。

Zero-bubble PP：把反向拆成「对输入的反向」和「对权重的反向」，再排程把气泡压到接近 0。DualPipe 的反向切分借用了同一思路，见 [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)。

All-to-all：EP 时每个 token 要送到它选中的专家所在卡。跨节点带宽往往比算力先见顶。DeepSeek 为此写了跨节点 dispatch/combine 内核，并开源 [DeepEP](https://github.com/deepseek-ai/DeepEP)。V3 把每个 token 的路由目标限制在至多 4 个节点，先走 IB 再到 NVLink。V4 去掉「路由目标节点数」限制，重做并行策略。

Nemotron 3 Nano 官方表：主训练 TP=8、PP=1、EP=8、CP=1；长上下文 PP=4、CP=8。见 [预训练文档](https://docs.nvidia.com/nemotron/latest/nemotron/nano3/pretrain.html)。

## FP8 与 MXFP4

[DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) 官方：细粒度 FP8 混合精度。激活按 `1×128` tile 缩放，权重按 `128×128` block 缩放。前向、反向激活、反向权重三条 GEMM 走 FP8。嵌入、输出头、门控、归一化、注意力保持更高精度。主权重、梯度、优化器状态仍高精。

E4M3：4 位指数、3 位尾数。V3 前向与反向都用 E4M3，而不是前向 E4M3、反向 E5M2。靠细粒度缩放撑动态范围。

累加精度：H800 上 FP8 Tensor Core 累加大约只留 14 bit，K 维大时相对误差可到约 2%。V3 每隔 `Nc=128` 把部分和提到 CUDA Core 做 FP32 累加。

对专家权重采用量化感知训练时，应分别记录主权重的存储格式、量化时的目标格式和实际矩阵乘的输入格式。V4 的转换过程见[训练精度实践](../60-hardware-kernels/numerics-precision.md#训练精度实践)。

gpt-oss 的 MXFP4 是专家权重的后训练量化，让 120B 能进单卡 80GB。[模型卡](https://huggingface.co/openai/gpt-oss-120b) 写 post-trained with MXFP4，不是预训练精度。K3 的 MXFP4 从 SFT 起做量化感知训练，预训练精度未核实。

## 算力

只写官方数。媒体「据传 X 万卡」不写。各代卡的官方规格与出口管制时间线见 [加速卡演进](../60-hardware-kernels/accelerators.md)；FP8 训练的格式细节见 [数值精度](../60-hardware-kernels/numerics-precision.md)。

| 模型 | GPU 类型 | GPU 小时 | 集群规模 | 备注 |
| --- | --- | --- | --- | --- |
| DeepSeek-V3 对照 | H800 | 全流程 2.788M；预训练 2.664M，上下文扩展 119K，后训练 5K | 官方 2048 张 H800，每 T token 约 180K 小时 | 不在 18 卡内，但是公开账本 |
| DeepSeek-V4-Flash / Pro | 未核实 | 未核实 | 未核实 | 论文验证细粒度 EP 可在 NVIDIA GPU 与华为昇腾 NPU 上跑，没有说预训练用哪套 |
| Gemma 4 26B-A4B | TPUv6e | 未核实总小时 | 官方 Table 2：6144 芯 | [Gemma 4 技术报告](https://arxiv.org/abs/2607.02770) |
| Gemma 4 31B | TPUv6e | 未核实总小时 | 官方 Table 2：10240 芯 | 同上 |
| OLMo 3 32B | H100 | 未核实总小时 | 预训练最多 1024 张；中训练 128；后训练 256 | [Olmo 3 博客](https://allenai.org/blog/olmo3) |
| Llama 4 Scout | H100-80GB | 官方 5.0M | 未核实 Scout 自己的卡数 | [GitHub 模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md) |
| Llama 4 Maverick | H100-80GB | 官方 2.38M | 未核实 | 与 Scout 合计 7.38M |
| Llama 4 Behemoth 对照 | FP8，32K GPU | 未核实小时 | 官方 32K GPU，390 TFLOP/GPU | 教师模型，未发权重。不要把 32K 写到 Scout / Maverick 行 |
| Mistral Large 3 | H200 | 未核实小时 | 官方 3000 张 H200 | [Mistral 3 博客](https://mistral.ai/news/mistral-3/) |
| gpt-oss-120b | H100 | 官方 2.1M | 未核实卡数 | [gpt-oss 模型卡](https://arxiv.org/abs/2508.10925) |
| Phi-4 | H100 | 估算 0.97M | 官方 1920 张 H100-80G，21 天；小时 = 1920×21×24 | [HF 模型卡](https://huggingface.co/microsoft/phi-4) |
| 其余 8 个 | 未核实 | 未核实 | 未核实 | — |

华为昇腾：

- [GLM-5 论文](https://arxiv.org/abs/2602.15763) 官方：从第一天适配国产 GPU 生态，列出华为昇腾、摩尔线程、海光、寒武纪、昆仑芯、沐曦、燧原。这是官方声明，写的是适配，不是「GLM-5 只在昇腾上预训练」。
- DeepSeek-V4 论文写在 NVIDIA GPU 和昇腾 NPU 上都验证了细粒度 EP。验证 ≠ 预训练集群。
- 后续有华为关联团队做 V4 全家全参后训练的第三方报告，属后训练适配，不是 DeepSeek 官方预训练账。

## 估算训练 FLOP

稠密 Transformer 一次前向约 `2ND` FLOP，反向约两倍，合计

```text
C ≈ 6 · N_active · D
```

- `N_active`：激活参数个数。MoE 用每 token 真正算的参数，不用总参。本仓取 `data/models.yaml` 的 `params.active_b`，单位十亿，再乘 `1e9`。
- `D`：预训练 token 数。取本文和 yaml `training.pretrain_tokens_t`，单位万亿，再乘 `1e12`。
- 为什么是 6：前向矩阵乘约 `2ND`（乘加各算一次），反向相对前向大约 2 倍，合计约 6。注意力的额外项、MoE 路由、MTP、再计算、通信都不在这个 6 里。
- 单位：`C` 的 ZFLOP（`1e21` FLOP）= `6 × active_b × pretrain_tokens_t`。

以 32B 激活参数、5.5T 个训练 token 为例，估算量为 `6 × 32 × 5.5 = 1,056 ZFLOP`。如果训练数据重复两遍，D 应按模型实际处理的 token 总数计算。只有数据集规模、缺少实际训练量时，这个算式给出的是假设场景下的预算。

各模型的训练 FLOPs 见[显存与 KV cache 的关键数字表](../50-inference/memory-kv-cache.md#关键数字表)。用 `python3 tools/estimate.py --format md` 可从模型配置重新生成。缺少 `training.pretrain_tokens_t` 时保留“未核实”。

Nemotron 激活口径家族页 3.2B、本卡 3.5B。估算脚本使用 YAML 中的 `active_b=3.2`。GLM-5.3 的 28.5T 是 GLM-5 基座官方数，含中训练。Llama 的 22T / 40T 是约数。

这个 6ND 估的是预训练主体，不含长上下文扩展和 RL。V3 官方 GPU 小时里扩展和后训练只占 124K / 2.788M，主体仍是预训练。

## 和别人比

- DeepSeek 把 DualPipe、FP8 tile、2048×H800 写成可核对工程。V4 算力账收回去了。
- Meta 给 Scout / Maverick 小时数，把 32K GPU 写在未开源的 Behemoth 上。
- OLMo 给卡数和吞吐，不给总 GPU 小时。
- GLM 官方写国产芯片适配清单；DeepSeek 官方只写 EP 验证。两者都不是「预训练集群=昇腾」。
- 多数旗舰不公布小时。缺了就空着。

## 工程上怎么用

- 估账单用激活参数，不要用 1.6T / 2.8T 总参乘 6ND。
- MoE 的真实瓶颈经常是 EP all-to-all，不是 6ND 里的矩阵乘。
- 长上下文阶段要加 CP。Nemotron 主训练 CP=1，1M 阶段 CP=8。
- 把 gpt-oss MXFP4 当推理格式。训练精度另查。
- 32K GPU 只引用 Behemoth 那句，不要写进 Llama 4 开源两卡的集群格。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 气泡 | pipeline bubble | 流水线两端的空转时间 |
| 微批 | micro-batch | 切小的数据块，用来填满流水线 |
| 集体通信 | collective communication | 多卡一起做 all-reduce / all-to-all |
| 细粒度量化 | fine-grained quantization | 按小块而不是整张张量缩放 |
| 主权重 | master weights | 优化器里的高精度副本 |
| GPU 小时 | GPU-hour | 一张 GPU 跑一小时；2048 卡跑 1 小时=2048 GPU 小时 |
| MFU | Model FLOPs Utilization | 实际 FLOP 占硬件峰值的比例 |
| 量化感知训练 | QAT | 训练时插入伪量化 |
| 专家并行 | Expert Parallelism | 专家分家，token 按路由送信 |

## 来源

- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [DeepSeek DualPipe](https://github.com/deepseek-ai/DualPipe)
- [DeepEP](https://github.com/deepseek-ai/DeepEP)
- [DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)
- [Llama 4 GitHub 模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Llama 4 herd 博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [Olmo 3 博客](https://allenai.org/blog/olmo3)
- [GLM-5 论文](https://arxiv.org/abs/2602.15763)
- [Nemotron 3 Nano 预训练文档](https://docs.nvidia.com/nemotron/latest/nemotron/nano3/pretrain.html)
- [Gemma 4 技术报告](https://arxiv.org/abs/2607.02770)
- [gpt-oss-120b 模型卡](https://huggingface.co/openai/gpt-oss-120b)
- [Mistral 3 / Large 3 博客](https://mistral.ai/news/mistral-3/)
- [Phi-4 模型卡](https://huggingface.co/microsoft/phi-4)
- [加速卡演进](../60-hardware-kernels/accelerators.md)
- [数值精度](../60-hardware-kernels/numerics-precision.md)
- `tools/estimate.py`
