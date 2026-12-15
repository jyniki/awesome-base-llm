# 国产加速卡与模型适配

**一句话：** 国产卡能跑大 MoE，靠的是超节点把几百张 NPU 织成一台机器、再靠厂商适配清单；适配 ≠ 预训练集群，HBM 和互联仍是硬瓶颈。

**白话类比：** 进口起重机被海关卡住之后，工地改用国产塔吊。单台吊力往往更小，就把几百台用光缆绑成一座「超级工地」。模型能不能在上面训，要看厂家有没有把吊钩接口（算子库）焊好，不能看新闻稿里的「已适配」四个字。

## 演进图

```mermaid
timeline
    title 国产加速卡
    2019 : 华为昇腾 910
    2022 : 昇腾 910B
    2025 : 昇腾 910C 与 CloudMatrix 384
    2025-09 : Atlas 950 SuperPoD 路线图
    2023 : 寒武纪思元 590
    2024 : 摩尔线程 MTT S4000
    2026 : 沐曦 C600 量产
```

```mermaid
flowchart LR
    A["单卡 NPU"] --> B["机柜内灵衢 UB"]
    B --> C["CloudMatrix 384 超节点"]
    C --> D["多超节点光互联"]
```

## 正文

### 昇腾路线

昇腾 910 是华为 2019 年那一代训练 NPU。910B 进 Atlas 800T A2 训练服务器，被国内团队广泛用来做推理和部分训练；华为当前产品页给整机规格，**不单列 910B 的 FP16 / 显存数字**，本页不编 B1/B2/B3 俗称。910C 是 2025 年超节点的计算芯：Atlas 900 A3 SuperPoD 满配 **384 张**，片上内存官方写每张 **128 GB**、带宽最高 **3.2 TB/s**。

2025-09 华为全联接大会，徐直军主题演讲公布后续路线：Ascend 950 系列分 950PR / 950DT，再往后 960 / 970。[华为新闻稿](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech) 写 Atlas 950 SuperPoD 基于 950DT，最大 **8192** 张卡，FP8 **8 EFLOPS**、FP4 **16 EFLOPS**，互联 **16 PB/s**，**上市时间 2026 年四季度**。截稿按路线图抄，不写成已出货。

### 其他国产卡

规格以厂商产品页为准。很多页只写「支持 FP16/BF16/FP8」，不给 TFLOPS。缺的格子写 **未公开**。第三方博客数字标 **第三方**，不当官方。

| 卡 | 官方能抄的规格 | 算力 | 互联 | 状态 |
| --- | --- | --- | --- | --- |
| 昇腾 910 | 2019 发布 | 当前产品站未列单卡表，**未核实** | 未核实 | 上一代 |
| 昇腾 910B | Atlas 800T A2 整机页不列单卡 FLOPS / HBM | **未公开**单卡表 | 整机 8×200GE RoCE | 训练服务器在售 |
| 昇腾 910C | SuperPoD：384×128 GB，带宽最高 3.2 TB/s；系统 FP16 **307.2 / 288.7 PFLOPS** | 单卡未单列；384 卡相除约 800 / 753 TFLOPS FP16 | D2D 双向 **784 GB/s** | 2025 超节点量产 |
| 昇腾 950DT | 路线图：8192 卡 SuperPoD | 系统 FP8 8E / FP4 16E | 16 PB/s | 官方 2026 Q4 上市 |
| 寒武纪思元 590 | 厂商公开完整 datasheet **未核到** | **未公开** | MLU-Link 带宽 **未公开** | 有产品，数字不写进官方列 |
| 寒武纪思元 690 | 同上 | **未公开** | **未公开** | 媒体有 196 GB 等口径，标第三方，本表不用 |
| 海光 DCU 深算 | 官方完整训练卡 datasheet **未核到** | **未公开** | **未公开** | GLM-5 适配清单里有「海光」 |
| 摩尔线程 MTT S4000 | 48 GB，768 GB/s，PCIe 5.0，最大功耗 450 W；支持 FP64/FP32/TF32/FP16/BF16/INT8 | 产品页 **未写** TFLOPS | MTLink，I/O 240 GB/s | [S4000 产品页](https://www.mthreads.com/product/S4000) |
| 摩尔线程 MTT S5000 | 官方称训推一体、PH100、「平湖」架构，支持 FP8 到 FP64 | 产品页 **未写** TFLOPS / 显存数字 | MTLink，8 卡 OAM | [S5000 产品页](https://mthreads.com/product/S5000) |
| 沐曦曦云 C500 | 用户指南确认 C500 系列通用 GPU、MXMACA、MetaXLink | 用户指南 **未列** TFLOPS；云厂商表有 FP16/BF16 280 TFLOPS，标 **第三方** | MetaXLink | [C500 用户指南](https://developer.metax-tech.com/api/client/document/preview/376/C500_UserGuide_CN.html) |
| 沐曦曦云 C600 | 2026-05 量产，见公司业绩说明会转述 | **未公开**完整数字 | MetaXLink 超节点 | [C600 适配新闻](https://www.metax-tech.com/ndetail/12556.html) |
| 燧原 / 天数智芯 / 壁仞 | 一笔带过 | **未公开**本页不编 | — | GLM-5 论文点名燧原；壁仞、天数不在该 7 家清单里也常见于国内集群，缺官方大模型适配稿就空着 |

寒武纪、海光缺官方可链 datasheet，本表留空。摩尔线程 S4000 是少数把显存、带宽、功耗写上产品页的。

### CloudMatrix 384 超节点

2025-04 华为云发布 CloudMatrix 384，并称已在芜湖数据中心上线。[华为云新闻](https://www.huaweicloud.com/intl/zh-cn/news/20250424094932570.html) 写超节点用高速互联总线把资源从服务器级收到矩阵级。徐直军 2025-09 讲稿把口径钉死：

> 今年 3 月推出 Atlas 900 超节点，满配 384 卡。这 384 颗 Ascend 910C 像一台计算机。CloudMatrix384 是华为云基于 Atlas 900 超节点构建的云服务实例。

硬件规格以 [Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod) 为准：

| 项 | 官方数 |
| --- | --- |
| 形态 | 12 计算柜 + 4 总线柜 |
| NPU | 最多 384 × 昇腾 910 |
| CPU | 最多 192 × 鲲鹏 920 |
| 片上内存 | 最多 384 × 128 GB，带宽最高 3.2 TB/s |
| AI 算力 | 最多 307.2 / 288.7 PFLOPS @ FP16 |
| D2D | 双向 784 GB/s |
| 逻辑超节点 | 16 / 32 / 64 / 128 / 256 / 384 卡 |

产品页 NPU 栏写「昇腾 910」，演讲写 910C。本页把超节点计算芯记为 **910C**，整机名 Atlas 900 A3 SuperPoD，云实例名 CloudMatrix 384。

对 GB200 NVL72 的比较要标来源，不要混成官方对标。

| 口径 | CloudMatrix 384 / Atlas 900 A3 | GB200 NVL72 | 来源 |
| --- | --- | --- | --- |
| 加速器数量 | 384 NPU | 72 Blackwell GPU | 双方产品页 |
| 域内算力 | 307.2 / 288.7 PFLOPS FP16 | BF16 180 dense / 360 sparse PFLOPS | 华为产品页；[GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) |
| 域内互联 | 灵衢 UB，D2D 784 GB/s | NVLink 5，130 TB/s 聚合 | 同上 |
| 第三方系统比较 | 约 300 PFLOPS dense BF16；显存容量约 3.6×、带宽约 2.1×、功耗约 4.1× 相对 NVL72 | 约 180 PFLOPS dense BF16 | [SemiAnalysis CloudMatrix 384](https://newsletter.semianalysis.com/p/huawei-ai-cloudmatrix-384-chinas-answer-to-nvidia-gb200-nvl72) |

SemiAnalysis 的倍数是第三方系统级测算，不是华为或 NVIDIA 联合基准。功耗和「谁更快」以该文为准，本仓不复测。

华为超节点论文 [Serving Large Language Models on Huawei CloudMatrix384](https://arxiv.org/html/2506.12708v3) 用 CloudMatrix-Infer 在 384×910C 上服 DeepSeek-R1：Prefill 每 NPU 约 6,688 tok/s，Decode 约 1,943 tok/s（TPOT 低于 50 ms）。这是 **推理服务** 论文，作者是华为侧，不是 DeepSeek 官方预训练账。

### 模型适配现状

和 [并行与基础设施](../40-training/parallelism-infra.md)、[GLM](../20-lineages/glm.md)、[DeepSeek](../20-lineages/deepseek.md) 同一句话：**适配或验证 ≠ 预训练集群 = 昇腾。**

**DeepSeek**

- V3 / R1 官方训练与 Day 6 推理公开样本是 **H800**，见 [并行与基础设施](../40-training/parallelism-infra.md)、[MoE 服务化](../50-inference/moe-serving.md)。
- CloudMatrix-Infer 论文在 910C 超节点上跑 **R1 推理**，EP 可到 EP320。这是华为服务化结果。
- [V4 论文](https://arxiv.org/abs/2606.19348) 原话口径：细粒度 EP 在 NVIDIA GPU 与华为昇腾 NPU 上都 **验证过**。验证过并行策略，没有说 Flash / Pro 的预训练用哪套。yaml `gpu_type` 为 null。

**GLM-5**

- [GLM-5 论文](https://arxiv.org/abs/2602.15763) 官方：从第一天适配国产 GPU 生态，列出华为昇腾、摩尔线程、海光、寒武纪、昆仑芯、沐曦、燧原。七家是 **适配清单**。
- 「昇腾全流程训练」只核实到图像模型 GLM-Image（Atlas 800T A2 + MindSpore），不要写到 GLM-5.3 语言旗舰上。

**Qwen**

- 昇腾社区与媒体：Qwen3 发布当日华为称 MindSpeed / MindIE 0Day 部署；后续有 [Qwen3-Next + vLLM Ascend](https://www.hiascend.com/developer/techArticles/20250914-2) 操作稿。
- 本仓旗舰是 Qwen3.5-397B-A17B 与 Qwen3.8-2.4T-A95B。**未见**与这两张卡同名的官方预训练-在-昇腾声明。适配稿停留在 Qwen3 / Qwen3-Next 产品线。

**Kimi**

- 昇腾社区 2026-02-14：[基于昇腾 AI 部署 Kimi K2.5](https://www.hiascend.com/zh/activities/dynamic-news/20260214-1?domainCode=)，Atlas 800 A2 / A3 + vLLM，含 PD 分离。对象是 **K2.5**，不是本仓 [Kimi-K3](../30-model-cards/kimi-k3.md)。

**MiniMax**

- 媒体报道 MiniMax **M2.7** 开源首日适配昇腾、摩尔线程、沐曦、昆仑芯。对象不是本仓 [MiniMax-M3](../30-model-cards/minimax-m3.md)。M3 的 yaml `gpu_type` 为 null。

国产卡跑 MoE 大模型的主要瓶颈，按工程频率排：

1. **HBM 供应。** 910C 单卡 128 GB 已接近 H200 档；590 / S4000 仍是 48–64 GB 量级。SK 海力士 / 三星 / 美光的 HBM 对国内交货受出口与产能约束，见 [互联与显存](./interconnect-memory.md)。
2. **互联带宽。** MoE all-to-all 随激活专家数线性涨。超节点用 UB 把 384 卡收成一台机器，是在补 NVLink 域；跨超节点仍要光互联。DeepEP / DualPipe 的 NVIDIA 路径不能假设在 CANN 上原样存在，见 [并行与基础设施](../40-training/parallelism-infra.md)。
3. **算子库成熟度。** 国产卡 / 非 Hopper 不要假设 DeepGEMM FP8 核能用，见 [MoE 服务化](../50-inference/moe-serving.md)。缺 MLA / CSA / MXFP4 核就会退回全量注意力，KV 爆。
4. **FP8 支持。** V3 起开源权重默认 FP8 训练/推理。卡名支持 FP8 ≠ 有细粒度 scaling 核。数值细节见 [numerics-precision.md](./numerics-precision.md)。

软件栈（CANN、MindSpore、昇腾 Triton 后端、vLLM Ascend）由 [kernels-software.md](./kernels-software.md) 展开。

## 关键数字表

| 项 | 数字 | 口径 |
| --- | --- | --- |
| Atlas 900 A3 NPU 数 | 384 | 华为产品页 |
| 单卡片上内存 | 128 GB，最高 3.2 TB/s | 同上 |
| 系统 FP16 | 307.2 / 288.7 PFLOPS | 同上；未标 dense/sparse |
| D2D | 双向 784 GB/s | 同上 |
| Atlas 950 上市 | 2026 Q4 | 2025-09 官方演讲 |
| CloudMatrix-Infer Decode | 1,943 tok/s/NPU | 华为论文，R1 推理 |
| MTT S4000 | 48 GB，768 GB/s，450 W | 摩尔线程产品页 |
| GLM-5 适配厂家 | 7 家 | 论文；不是预训练集群 |

## 和别人比

- 昇腾走「超节点 scale-up」：用更多相对弱的芯换总内存和 UB 全域。NVL72 走「更少更强的 GPU + NVLink 5」。SemiAnalysis 认为算力/容量可对上，功耗大约 4×。
- GLM 写 7 家适配；DeepSeek 只写 EP 验证；Qwen / Kimi / MiniMax 的国产稿多是 **推理 0Day**，且版本号对不上本仓旗舰。
- 摩尔线程、沐曦有产品页或用户指南，寒武纪 690 / 海光深算缺可链 datasheet，表里空着比抄自媒体干净。
- 不要把 CloudMatrix 上的 R1 推理吞吐写进 DeepSeek 官方训练账。

## 工程上怎么用

- 采购材料分开写：推理适配、EP 验证、预训练集群。只有第三项才能填 yaml `gpu_type`。
- 上昇腾先跑官方镜像和 vLLM Ascend cookbook，不要把 CUDA 的 DeepEP 旗标抄过去。算子与 Triton 后端见 [kernels-software.md](./kernels-software.md)。
- 384 卡超节点适合大 EP decode；单机 8 卡 910B 更像 H20/L40S 那一档推理，不是 NVL72。
- MoE 显存仍按 [显存与 KV cache](../50-inference/memory-kv-cache.md) 估下限，再加 UB 通信缓冲。
- FP8 / INT8 掉点以各卡量化报告为准，本页不编。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 昇腾 | Ascend | 华为的 AI 处理器品牌 |
| 超节点 | SuperPoD | 几百张卡用私有总线收成一台计算机 |
| 灵衢 | UnifiedBus, UB | 超节点里的电梯，对标 NVLink 域 |
| CANN | Compute Architecture for Neural Networks | 昇腾的 CUDA 对应物 |
| 适配 | enablement / port | 能跑起来；不是在这上面从零训完 |
| 验证 | verified | 论文里某种并行策略跑通了 |

## 来源

- [Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)
- [Atlas 800T A2](https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a2)
- [徐直军 2025-09 主题演讲](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)
- [华为云 CloudMatrix 384 新闻](https://www.huaweicloud.com/intl/zh-cn/news/20250424094932570.html)
- [SemiAnalysis: CloudMatrix 384](https://newsletter.semianalysis.com/p/huawei-ai-cloudmatrix-384-chinas-answer-to-nvidia-gb200-nvl72)
- [CloudMatrix384 服务论文](https://arxiv.org/html/2506.12708v3)
- [DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)
- [GLM-5 论文](https://arxiv.org/abs/2602.15763)
- [MTT S4000](https://www.mthreads.com/product/S4000)
- [MTT S5000](https://mthreads.com/product/S5000)
- [沐曦 C500 用户指南](https://developer.metax-tech.com/api/client/document/preview/376/C500_UserGuide_CN.html)
- [沐曦 C600 新闻](https://www.metax-tech.com/ndetail/12556.html)
- [Qwen3-Next 昇腾 vLLM 指南](https://www.hiascend.com/developer/techArticles/20250914-2)
- [Kimi K2.5 昇腾部署](https://www.hiascend.com/zh/activities/dynamic-news/20260214-1?domainCode=)
- [并行与基础设施](../40-training/parallelism-infra.md)
- [GLM 谱系](../20-lineages/glm.md)
- [DeepSeek 谱系](../20-lineages/deepseek.md)
- [kernels-software.md](./kernels-software.md)
- [numerics-precision.md](./numerics-precision.md)
