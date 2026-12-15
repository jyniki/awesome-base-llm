# 数值精度演进

**一句话：** 训练和推理能把每参从 4 字节砍到 1 字节或半字节，靠的是格式本身的动态范围、块级缩放，以及哪代卡的 Tensor Core 能原生吃这种格式。

**白话类比：** 精度是账本格子。FP32 是全格草稿纸。FP8 是只留数量级和三位有效数字。MX / NVFP4 是一小组共用一把尺子。尺子对了，短数字也能还原长账；尺子错了，再密的核也是错账。

量化怎么压、掉多少点，见 [量化与投机解码](../50-inference/quantization-speculative.md)。那篇讲方法。这篇讲格式与硬件。片上带宽和卡型见 [加速器](./accelerators.md)、[国产加速器](./domestic-accelerators.md)。

## 演进图

```mermaid
timeline
    title 数值格式 2017 到 2026
    2017 : 混合精度 FP16 训练
    2020 : BF16 随 A100 在 GPU 普及
    2022 : Hopper 原生 FP8 E4M3 与 E5M2
    2024 : DeepSeek-V3 公开大规模 FP8 训练
         : Blackwell 与 OCP MX 规范
    2025 : NVFP4 推理与 12B 预训练实验
         : gpt-oss 以 MXFP4 发权重
    2026 : 引擎默认接 FP4 与 MX 核
         : 本仓旗舰仍少见 FP4 预训练权重
```

```mermaid
flowchart LR
    ELEM["元素位"] --> SCALE["块共享 scale"]
    SCALE --> ACC["累加精度"]
    ACC --> HW["哪代卡原生"]
```

元素位决定格子多窄。块 scale 决定这组数能跨多大数量级。累加精度决定乘加算不算歪。硬件原生决定是 Tensor Core 吃，还是先解回 BF16。

## 正文

### 格式

位宽是元素本身。MX / NVFP4 另加共享 scale，有效比特会略高于元素位宽。

| 格式 | 位宽 | 指数 | 尾数 | 动态范围 | 硬件原生 | 主要用途 |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | 32 | 8 | 23 | 约 1e-38–3e38 | 全世代 | 主权重、优化器、部分梯度累加、通信里的高精归约 |
| FP16 | 16 | 5 | 10 | 约 6e-5–65504 | Volta V100 起 Tensor Core | 2017 起混合精度激活；现在训练少用，推理仍见于消费级 |
| BF16 | 16 | 8 | 7 | 范围接近 FP32，精度更粗 | TPU 起；GPU 从 A100 普及 | 训练激活、部分权重、未量化层 |
| FP8 E4M3 | 8 | 4 | 3 | 最大 448，无 Inf | Hopper H100/H800 起 | 权重、激活、部分 KV；V3 前向与反向都用它 |
| FP8 E5M2 | 8 | 5 | 2 | 最大 57344，有 Inf/NaN | Hopper 起 | 早期方案常把反向梯度放这里；V3 不用 |
| MXFP8 | 8 + 块 scale | 元素同 E4M3 或 E5M2 | 块 32，scale 为 E8M0 | Blackwell 原生 MX；Hopper 可软件解 | 激活。K3 官方写 MXFP8 激活 |
| FP4 E2M1 | 4 | 2 | 1 | 幅度最大 ±6 | Blackwell Tensor Core | NVFP4 / MXFP4 的元素 |
| MXFP4 | 4 + 块 scale | 元素 E2M1 | 块 32，scale 为 E8M0 | Blackwell 原生 MX；Hopper 可跑 gpt-oss | 专家权重。gpt-oss / K3 |
| NVFP4 | 4 + 两级 scale | 元素 E2M1 | 块 16 用 E4M3，张量级再乘 FP32 | Blackwell | 推理变体；NVIDIA 预训练实验 |
| INT8 | 8 | 整数 | — | 固定点 | 多代卡 | 推理权重量化；2026 年旗舰默认更常走 FP8 |

FP8 的两种编码见 NVIDIA Hopper 与 [OCP FP8](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1)。E4M3 更准、更窄；E5M2 更宽、更糙。V3 两头都用 E4M3，靠细粒度缩放补范围，见下节。

2017 的混合精度：前向和反向用 FP16，主权重和累加留 FP32。[Mixed Precision Training](https://arxiv.org/abs/1710.03740) 与 Volta Tensor Core 同期。BF16 先在 TPU 上场，A100（2020）让 GPU 训练把它当成默认激活格式。Hopper（2022）把 FP8 做成 Tensor Core 输入。DeepSeek-V3 报告（2024-12）是开源侧第一份把细粒度 FP8 训到 671B 的公开账本，不写「全球第一个」——闭源更早的实验未公开。

### 微缩放

微缩放（microscaling，白话：一小块数共用一个比例尺）解决的是：4 bit / 8 bit 格子太窄，一个 outlier 会把整张张量的 scale 拉爆。

**OCP MX。** [OCP Microscaling Formats v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) 规定：块大小 32，每块一个 E8M0 scale（8 位指数、0 位尾数，只能表示 2 的整数次幂）。元素可以是 MXFP8（E4M3 或 E5M2）、MXFP6、MXFP4（E2M1）、MXINT8。还原：`x ≈ element × 2^scale`。块越小，越能跟上局部动态范围；32 是规范和硬件的折中。

**NVFP4。** NVIDIA 在 MX 之外另做了一套。[Transformer Engine NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/nvfp4/nvfp4.html) 与[介绍博客](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)写明两级 scale：

1. 每 16 个元素一个 FP8 E4M3 块 scale（有尾数，不是纯 2 的幂）。
2. 整张张量再乘一个 FP32 scale，把块 scale 拉回 E4M3 能表示的区间。

公式：`x = x_e2m1 × s_block × s_global`。权重默认可走 16×16 的 2D scale，激活和梯度走 1×16。Blackwell 上有硬件随机舍入。元素仍是 E2M1，所以单值最大还是 ±6。

**为什么 gpt-oss 选 MXFP4。** [gpt-oss-120b 模型卡](https://huggingface.co/openai/gpt-oss-120b) 写专家权重 post-trained with MXFP4，注意力、路由器、嵌入、输出头不量化。yaml `weights.dtype` 为 `MXFP4`。官方口径让 120B 能进单卡 80GB；HF 130.5 GB 含 `original/`，MXFP4 本体约 60.8 GiB。评测和 MXFP4 是同一套，不是先报 BF16 再另压一档。这是后训练量化，不是预训练精度。预训练精度 yaml 为 null。

**为什么 K3 用 MXFP4 权重 + MXFP8 激活。** yaml `weights.dtype` 为 `MXFP4 weights / MXFP8 activations`。模型卡：从 SFT 起做量化感知训练；`quantization_config` 跳过注意力、共享专家、稠密 MLP、lm_head、视觉。专家用 MXFP4 才能把 2.8T 总参放到可发布体积（HF 1560.9 GB）。激活用 MXFP8，比把激活也砍到 4 bit 更稳。没有官方 BF16 独立仓。预训练精度 yaml 为 null。

V4 Instruct 是专家 FP4 + 其余 FP8 Mixed，不是 MX 块格式；Base 是 FP8 Mixed。不要把 V4 的 FP4 写成 MXFP4。

### 训练精度实践

DeepSeek-V3 的细粒度 FP8 是 2024 年开源训练的参照实现。细节与气泡、并行写在 [并行与基础设施](../40-training/parallelism-infra.md)，这里只留格式层：

- 激活按 `1×128` tile 缩放，权重按 `128×128` block 缩放。比 MX 的 32 更粗，也不是 E8M0。
- 前向、反向激活、反向权重三条 GEMM 走 FP8 E4M3。
- 嵌入、输出头、门控、归一化、注意力保持更高精度。主权重、梯度、优化器仍高精。
- Hopper 上 FP8 Tensor Core 累加大约 14 bit。V3 每隔 `Nc=128` 提到 CUDA Core 做 FP32 累加。

已知坑：

- **下溢。** 对指数偏置为 7 的 E4M3，最小正规正数为 `2^(1−7) = 2^-6`。尾数有 3 位，因此最小非正规正数为 `2^-6 × 2^-3 = 2^-9`。缩放后落在两者之间的值仍有机会保留，但可用精度更低。
- **outlier。** 个别通道极大，块 scale 被拉高，块里其余数挤进 1–2 个格子。V3 用小块；NVFP4 论文再用随机 Hadamard 把 outlier 打散。
- **累加精度。** 只信 Tensor Core 的粗加，K 维一长，误差到约 2%。必须两级累加。推理侧同一坑见 vLLM 2026-04-22 的 FA3 FP8 KV：128K 找针从 91% 掉到 13%，修好累加回到 89%。方法篇已写，这里只强调：格式能表示，不等于这条核的累加够。

V4 的专家权重保留 FP32 主副本。量化感知训练把权重量化到 FP4，计算前再把量化值转换为 FP8。即使 FP8 能精确表示缩放后的 FP4 数值，最初量化到 FP4 时的舍入误差仍然存在。

**2026 年 FP4 训练。** 有公开成功实验，不是本仓 18 个模型的发权精度。

- [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)（2025-09）：NVIDIA 官方称 12B 混合 Mamba-Transformer，10T token，损失贴近 FP8 基线；MMLU-Pro 62.58% vs FP8 的 62.62%。厂商自报。公开权重是否放出未核实。
- 2026 年 [MaxText / Transformer Engine 博客](https://developer.nvidia.com/blog/train-models-faster-with-jax-and-maxtext-using-nvfp4-on-nvidia-blackwell/) 称 Llama 3 8B / 3.1 405B 在 GB200/GB300 上 NVFP4 相对 FP8 吞吐 1.31–1.73×，损失曲线接近。厂商自报。
- 本仓 18 个模型没有 yaml 写成「预训练精度 = NVFP4 / MXFP4」的。gpt-oss 的 MXFP4 是后训练。K3 的 MXFP4 从 SFT 的 QAT 起。V4 专家 FP4 是后训练 / QAT，主干训练仍走 FP8 框架。

yaml `training.train_precision`：

| 模型 | train_precision | 备注 |
| --- | --- | --- |
| OLMo 3 32B | BF16 | yaml |
| DeepSeek-V4-Flash | 混合 | 复用 V3 FP8 框架；专家再 QAT 到 FP4 |
| DeepSeek-V4-Pro | 混合 | 同上 |
| Nemotron 3 Nano | BF16 | yaml |
| Gemma 4 两档、Llama 4 两档、Muse、Phi-4、MiniMax-M3、Large 3、K3、gpt-oss、Qwen 两档、Hy4、GLM-5.3 | 未核实 | yaml 为 null |

Llama 4 Behemoth 对照模型官方写 FP8，未发权重，不要写进 Scout / Maverick 的训练格。

### 推理精度实践

发布仓的元素格式取 yaml `weights.dtype`。变体列在 `weights.variants`。掉点、QAT vs PTQ、投机解码见 [量化与投机解码](../50-inference/quantization-speculative.md)。

| 模型 | 发布精度 | 常见变体 | 卡 |
| --- | --- | --- | --- |
| OLMo 3 32B | BF16 | BF16 | [OLMo 3 32B](../30-model-cards/olmo-3-32b.md) |
| DeepSeek-V4-Flash | FP4 experts + FP8 mixed | FP4+FP8 Instruct；FP8 Mixed Base | [V4-Flash](../30-model-cards/deepseek-v4-flash.md) |
| DeepSeek-V4-Pro | FP4 experts + FP8 mixed | 同上 | [V4-Pro](../30-model-cards/deepseek-v4-pro.md) |
| Gemma 4 26B-A4B | BF16 | BF16；IT；QAT-GGUF | [Gemma 4 26B-A4B](../30-model-cards/gemma-4-26b-a4b.md) |
| Gemma 4 31B | BF16 | BF16；IT；QAT-GGUF；QAT-w4a16 | [Gemma 4 31B](../30-model-cards/gemma-4-31b.md) |
| Llama 4 Maverick | BF16 | BF16；FP8 | [Llama 4 Maverick](../30-model-cards/llama-4-maverick.md) |
| Llama 4 Scout | BF16 | BF16；Int4 runtime | [Llama 4 Scout](../30-model-cards/llama-4-scout.md) |
| Muse Glimmer 30B | BF16 | BF16；GGUF Q4；DFlash；ExecuTorch | [Muse Glimmer 30B](../30-model-cards/muse-glimmer-30b.md) |
| Phi-4 | BF16 | BF16 | [Phi-4](../30-model-cards/phi-4.md) |
| MiniMax-M3 | BF16 | BF16；MXFP8 | [MiniMax-M3](../30-model-cards/minimax-m3.md) |
| Mistral Large 3 | FP8 | FP8；BF16；NVFP4；Eagle | [Mistral Large 3](../30-model-cards/mistral-large-3.md) |
| Kimi-K3 | MXFP4 weights / MXFP8 activations | 仅 MXFP4 | [Kimi-K3](../30-model-cards/kimi-k3.md) |
| Nemotron 3 Nano | BF16 | BF16；Base BF16；FP8 | [Nemotron 3 Nano](../30-model-cards/nemotron-3-nano.md) |
| gpt-oss-120b | MXFP4 | MXFP4 | [gpt-oss-120b](../30-model-cards/gpt-oss-120b.md) |
| Qwen3.5-397B-A17B | BF16 | BF16；FP8；GPTQ-Int4 | [Qwen3.5-397B-A17B](../30-model-cards/qwen3.5-397b-a17b.md) |
| Qwen3.8-2.4T-A95B | BF16 | BF16；FP8 | [Qwen3.8-2.4T-A95B](../30-model-cards/qwen3.8-2.4t-a95b.md) |
| Hy4-preview | BF16 | BF16；FP8 | [Hy4-preview](../30-model-cards/hy4-preview.md) |
| GLM-5.3 | FP8 | FP8；BF16 | [GLM-5.3](../30-model-cards/glm-5.3.md) |

读表时三件不要混：

1. **发布精度 ≠ 训练精度。** gpt-oss / K3 / V4 Instruct 的 4 bit 是发权或后训练，yaml 训练格另算。
2. **发布精度 ≠ 运行时 KV。** KV 仍可再压到 FP8，见方法篇。MLA / CSA 的 cache 布局不是两份全头 K/V，乱开 `fp8` 可能无加速或算错。
3. **MXFP4 ≠ NVFP4 ≠ V4 专家 FP4。** 块大小、scale 编码、能不能在 Hopper 上跑，三套规矩。

### 国产卡的精度支持

只写官方页。硬件峰值留给 [国产加速器](./domestic-accelerators.md)。

**昇腾 910B / 910C。**

- [CANN 9.0 Ascend C 矩阵乘文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_10017.html) 把 `fp8_e4m3fn_t` / `fp8_e5m2_t` 写在 **Atlas 350** 一行。Atlas A2（910B）/ A3（910C）同一张表列了 FP16、BF16、INT8、INT4，**未列 FP8**。
- 华为 2025-09 发布会把「新增支持 FP8 / MXFP8 / MXFP4 / HiF8」写在 **Ascend 950** 系列，并给 950 的 FP8 约 1 PFLOPS、FP4 约 2 PFLOPS。910B/910C 该页没有对等的原生 FP8 句子。产品页若写「支持 FP8」也不等于有细粒度 scaling 核，见 [国产加速器](./domestic-accelerators.md)。
- Triton-Ascend 官方镜像覆盖 910B / A3 / 950，并有 FP8 **类型转换**接口。类型转换 ≠ 910B/910C 上有 FP8 Tensor Core。
- DeepSeek-V4 论文写细粒度 EP 在 NVIDIA GPU 与昇腾 NPU 上验证过。验证 ≠ 预训练集群，也不是 910C 原生 FP8 声明。

结论：910B/910C 是否有原生 FP8 Tensor Core，上述官方材料未写明，记未核实。950 起官方明确写了 FP8 / MX。

**其他国产卡。**

- 寒武纪：BANG / CNNL 官方文档检索到 BF16 等，**FP8 / FP4 硬件支持未公开**。
- 海光：[DTK 26.04 Release Note](https://download.sourcefind.cn:65024/file/1/DTK-26.04/Document/DTK%2026.04%20Release%20Note.pdf) 写 BW1100 上 BLAS 覆盖 FP8，MIOpen 有 FP8 卷积，hipBLASLt 支持 FP8-blockwise。这是 DTK 软件栈声明，峰值 TFLOP 未在该页给出。
- 摩尔线程、昆仑芯、沐曦、燧原：本篇不写硬件峰值。软件栈是否公开 FP8 算子，未检索到可引用的官方精度表，记未公开。

## 关键数字表

| 项 | 数字 | 来源 | 口径 |
| --- | --- | --- | --- |
| E4M3 最大值 | 448 | OCP / NVIDIA FP8 | 无 Inf |
| E2M1 最大值 | ±6 | NVFP4 / MXFP4 元素 | 4 bit |
| MX 块大小 | 32，scale E8M0 | [OCP MX v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | 规范 |
| NVFP4 块 | 16，scale E4M3 + 张量 FP32 | [TE NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/nvfp4/nvfp4.html) | 官方 |
| V3 缩放 | 激活 1×128，权重 128×128 | [V3 报告](https://arxiv.org/abs/2412.19437) | 官方 |
| Hopper FP8 累加 | 约 14 bit；Nc=128 提 FP32 | 同上 | 官方 |
| NVFP4 12B / 10T | MMLU-Pro 62.58 vs FP8 62.62 | [arXiv:2509.25149](https://arxiv.org/abs/2509.25149) | 厂商自报 |
| gpt-oss MXFP4 本体 | 约 60.8 GiB | 官方 Table 1 | 不含 `original/` |
| 昇腾 FP8 写入位置 | Atlas 350 与 950 系列 | CANN 9.0 表；2025-09 发布会 | 官方；910B/C 未列 |

## 和别人比

- DeepSeek 用自家 128 块 + E4M3，不走 OCP MX 的 32 + E8M0。同一句「FP8 训练」不是同一套 scale。
- NVIDIA 推 NVFP4：块更小（16）、scale 有尾数（E4M3）、再加张量 FP32。官方用它做 4 bit 预训练实验。
- OpenAI / 月之暗面发权走 OCP MX。gpt-oss 是 PTQ 专家；K3 是 SFT 起 QAT，激活留 MXFP8。
- Google Gemma 4 发 BF16，另给 QAT GGUF。TPU 训练精度 yaml 未写。
- 开源旗舰 2026 年推理默认已经是 FP8 或 MXFP4。FP4 **预训练**公开成功案例有，公开旗舰权重还没有。

## 工程上怎么用

- 先看 yaml `weights.dtype`，再看卡是否原生。Hopper 跑 MXFP4 是软件解或专用核，不是 NVFP4 Tensor Core。
- V4 Instruct 与 Base 不要混。Instruct 才是专家 FP4。
- K3 没有 BF16 对照仓。评测数字站在 MXFP4/MXFP8 上。
- 训练要对齐三件事：元素格式、块大小、累加精度。只改 dtype、不改两级累加，长 K 会歪。
- 国产卡按官方算子表选格式。910B/910C 上不要默认「和 H800 一样的 FP8 核」。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 指数位 | exponent bits | 管数量级的格子 |
| 尾数位 | mantissa bits | 管有效数字的格子 |
| 混合精度 | mixed precision | 计算用窄格式，主权重用宽格式 |
| 微缩放 | microscaling | 一小块数共用一把尺子 |
| 块缩放 | block scale | 每 16 或 32 个数一个 scale |
| 两级缩放 | two-level scale | 块一把尺子，整张张量再一把 |
| 两级累加 | two-level accumulation | 窄硬件先加，宽寄存器再加 |
| 主权重 | master weights | 优化器里那份高精度副本 |
| 下溢 | underflow | 数太小，窄格式直接变成 0 |
| 异常值 | outlier | 个别极大的数，把整块 scale 拉爆 |
| HiF8 | HiFloat8 | 华为自研 8 bit 格式，官方写在 950 上 |

## 来源

- [Mixed Precision Training](https://arxiv.org/abs/1710.03740)
- [OCP 8-bit Floating Point Specification](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1)
- [OCP Microscaling Formats v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)
- [Transformer Engine NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/nvfp4/nvfp4.html)
- [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
- [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)
- [MaxText NVFP4 博客](https://developer.nvidia.com/blog/train-models-faster-with-jax-and-maxtext-using-nvfp4-on-nvidia-blackwell/)
- [gpt-oss-120b 模型卡](https://huggingface.co/openai/gpt-oss-120b)
- [Kimi-K3 模型卡](https://huggingface.co/moonshotai/Kimi-K3)
- [CANN 9.0 矩阵乘量化](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_10017.html)
- [华为 2025-09 发布会](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)
- [DTK 26.04 Release Note](https://download.sourcefind.cn:65024/file/1/DTK-26.04/Document/DTK%2026.04%20Release%20Note.pdf)
- `data/models.yaml`
