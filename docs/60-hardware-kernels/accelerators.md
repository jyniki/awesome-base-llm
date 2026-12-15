# 训练 / 推理加速卡演进

**一句话：** 大模型把加速卡从「算力够不够」改成「显存、带宽、互联谁先见顶」；训练卡堆稠密 TFLOPS 和高速互联，推理卡堆 HBM 容量和「带宽 / 算力」比。

**白话类比：** 训练像盖楼，要起重机（算力）和塔吊轨道（NVLink / IB）。推理像把书从书架抽出来读：decode 是反复翻同一本笔记，书架带宽比起重机更要紧；prefill 是一次把整章算完，起重机又排前面。

## 演进图

```mermaid
timeline
    title NVIDIA 数据中心 GPU
    2017 : V100 Volta
    2020 : A100 Ampere
    2022 : H100 Hopper
    2023 : H800 与 H200
    2024 : B200 与 GB200 NVL72
    2025 : B300 与 GB300 NVL72
    2026 : Rubin 出货 Rubin CPX 年底
```

```mermaid
timeline
    title 其他训练加速器
    2023 : AMD MI300X 与 TPU v5p
    2024 : TPU v6e Gaudi 3 MI325X Trainium 2
    2025 : AMD MI355X 与 TPU v7 Ironwood
    2026 : Trainium 3 与 MI400 路线图
```

第二张图把 AMD、Google TPU、AWS Trainium、Intel Gaudi 放在同一时间轴上，便于和 NVIDIA 对照，不是同一条产品线。

## 正文

### NVIDIA：从 V100 到 Rubin

V100（2017）把 Tensor Core 做成训练默认。A100（2020）把 HBM2e 推到 80 GB、带宽过 2 TB/s，BF16 成为训练主流格式。H100（2022）上 FP8 Transformer Engine，NVLink 4 到 900 GB/s。H200 不算力换代，把显存换成 141 GB HBM3e、带宽 4.8 TB/s。Blackwell 的 B200 / GB200 NVL72 把单卡 NVLink 加倍到 1.8 TB/s，并第一次把 FP4 写进产品表。B300 / GB300 是 Blackwell Ultra：FP4 更密、HBM 更大。Rubin 换 HBM4 和 NVLink 6；Rubin CPX 是长上下文 prefill 专用卡，不是通用训练卡。

为什么换代：模型总参和专家数涨得比单卡算力快。瓶颈从「矩阵乘峰值」挪到「权重 + KV 能不能留下、all-to-all 走得动」。带来什么：选型要同时看 dense TFLOPS、HBM 容量、HBM 带宽、域内互联。只看宣传上的稀疏 TFLOPS 会把卡买错。

2026-09-17 状态：

- [HGX 产品页](https://www.nvidia.com/en-us/data-center/hgx/) 写 HGX B200 / B300 **shipping now**。
- [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) 产品页写 Available Now。
- [HGX 产品页](https://www.nvidia.com/en-us/data-center/hgx/) 写 Vera Rubin 已进入量产爬坡，供应链在出货基于 Vera Rubin 的系统。[NVIDIA 博客 2026-08-27](https://blogs.nvidia.com/blog/vera-cpu-delivery/) 写 AWS 已收到首颗 Vera CPU 服务器和 Vera Rubin GPU。
- [Rubin CPX 新闻稿 2025-09-09](https://nvidianews.nvidia.com/news/nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference) 官方：Rubin CPX **expected to be available at the end of 2026**。截稿时按「年底可买」理解，不写成已大规模出货。

### AMD、Google、AWS、Intel

AMD Instinct：MI300X 用 192 GB HBM3 打「单卡装得下大专家切片」。MI325X 换 256 GB HBM3E。MI355X 换 CDNA 4、288 GB、原生 MXFP4。MI400 系列在公开路线图里，完整 datasheet 未核实。

Google TPU：Gemma 4 官方训练卡是 TPUv6e（Trillium），见 [Gemma 4 技术报告](https://arxiv.org/abs/2607.02770) 与本仓 yaml。TPU v7 Ironwood（文档称 TPU7x）把单芯 HBM 拉到 192 GiB。TPU 的「卡」是芯片，互联是 ICI 三维 torus，不要按 NVLink 八卡去对。

AWS Trainium 2/3：云上自研训练芯，规格以 Neuron 文档为准。Intel Gaudi 3：128 GB HBM2e，BF16 与 FP8 矩阵算力同一档，节点内用自带以太网口做 scale-up。

### 规格对照

口径：SXM / OAM 训练卡优先。NVIDIA 产品表带 `*` 的 Tensor 数是 **sparse（2:4 稀疏）**；dense 是表数的一半，脚注写明的除外。找不到官方 datasheet / 产品规格表的格子写「未核实」。TDP 取产品页 Max / configurable 上限。

#### NVIDIA

| 卡 | 发布年 | 制程 | 显存 | 带宽 | BF16 Tensor | FP8 Tensor | FP4 / NVFP4 | 互联 | TDP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V100 SXM2 | 2017 | 12 nm（Volta 白皮书；规格表未列） | HBM2 16 或 32 GB | 900 GB/s | 无 BF16 Tensor；FP16 Tensor **125 TFLOPS**（无 2:4 sparse 翻倍） | 不支持 | 不支持 | NVLink 2 **300 GB/s** | 300 W |
| A100 80GB SXM | 2020 | 7 nm（Ampere 白皮书；规格表未列） | HBM2e 80 GB | 2,039 GB/s | **312 dense / 624 sparse** TFLOPS | 不支持 | 不支持 | NVLink 3 **600 GB/s** | 400 W |
| H100 SXM | 2022 | TSMC 4N（Hopper 白皮书；规格表未列） | HBM3 80 GB | 3.35 TB/s | **989 dense / 1,979 sparse** TFLOPS | **1,979 dense / 3,958 sparse** TFLOPS | 不支持 | NVLink 4 **900 GB/s** | 最高 700 W |
| H800 | 2022–23 | 与 H100 同代，未核实独立 datasheet | 未核实官方独立规格表 | 未核实 | 未核实官方独立规格表 | 未核实 | 不支持 | 未核实官方独立规格表 | 未核实 |
| H200 SXM | 2023 宣布 / 2024 出货 | 与 H100 同 Hopper | HBM3e **141 GB** | **4.8 TB/s** | 与 H100 相同：989 dense / 1,979 sparse | 与 H100 相同：1,979 dense / 3,958 sparse | 不支持 | NVLink 4 **900 GB/s** | 最高 700 W |
| B200 SXM | 2024 | 未在 HGX 规格表列出 | HBM3e **180 GB** | 最高 **8 TB/s** | 8 卡表 36 PFLOPS 为 sparse → 单卡 **2,250 dense / 4,500 sparse** TFLOPS | 8 卡表 72 PFLOPS sparse → 单卡 **4,500 dense / 9,000 sparse** TFLOPS | 8 卡 144 sparse \| 72 dense PFLOPS → 单卡 **9,000 dense / 18,000 sparse** TFLOPS | NVLink 5 **1.8 TB/s** | 可配到 **1000 W** |
| GB200 NVL72 | 2024–25 | 未在规格表列出 | 72 GPU 合计 **13.4 TB** HBM3e | 合计 **576 TB/s** | 360 PFLOPS 为 sparse → 合计 **180 dense / 360 sparse** PFLOPS | 720 PFLOPS sparse → 合计 **360 dense / 720 sparse** PFLOPS | 1,440 sparse \| 720 dense PFLOPS | NVLink 5 域内 **130 TB/s**；单 GPU 1.8 TB/s | 机柜级 TDP 未核实 |
| B300 / HGX B300 | 2025 | 未在规格表列出 | 8 卡合计 **2.1 TB**；组件表单卡 **288 GB** HBM3e | 最高 **8 TB/s** | 与 B200 同档 8 卡 36 PFLOPS sparse | 与 B200 同档 8 卡 72 PFLOPS sparse | 8 卡 144 sparse \| **108 dense** PFLOPS → 单卡 dense FP4 **13,500** TFLOPS | NVLink 5 **1.8 TB/s** | 未核实单卡 TDP |
| GB300 NVL72 | 2025 | 未在规格表列出 | 72 GPU 合计 **20 TB** HBM3e | 最高 **576 TB/s** | 360 PFLOPS sparse（脚注 1） | 720 PFLOPS sparse | **1,440 sparse / 1,080 dense** PFLOPS | NVLink 5 **130 TB/s** | 机柜级 TDP 未核实 |
| Rubin GPU | 2026 | 未在规格表列出 | HBM4 **288 GB** | **22 TB/s** | 单卡表 4 PFLOPS，脚注 2 = sparse → dense 约 2 PFLOPS | 训练列 FP8/FP6 17.5 PFLOPS sparse | 推理 NVFP4 **50 PFLOPS/卡**（该列未标 sparse） | NVLink 6 **3.6 TB/s**；NVL72 域内 **260 TB/s** | 未核实 |
| Rubin CPX | 2025 宣布；官方称 2026 年底上市 | 未核实 | **GDDR7 128 GB**（不是 HBM） | 未核实 | 未核实 | 未核实 | 官方称最高 **30 PFLOPS** NVFP4 | 未核实单卡 NVLink | 未核实 |

B200 单卡算力由 [HGX 产品页](https://www.nvidia.com/en-us/data-center/hgx/) 8 卡表 ÷8；显存 180 GB、带宽最高 8 TB/s 见 [HGX AI Factory 组件表](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html) 与 [HGX B200 PCF](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf)。HGX 脚注：`1` = Sparse \| Dense；`2` = Sparse，dense 为表数一半。GB200 NVL72 脚注同口径，见 [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)。GB300 脚注：「All Tensor Core specifications are with sparsity unless otherwise noted. 2 Without sparsity。」H800 没有与 H100 并列的 NVIDIA 产品规格表，不编 NVLink 数字。

#### AMD / TPU / Trainium / Gaudi

| 卡 | 发布年 | 制程 | 显存 | 带宽 | BF16 | FP8 | FP4 | 互联 | TDP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MI300X | 2023 | 5 nm \| 6 nm FinFET | HBM3 **192 GB** | **5.3 TB/s** | **1,307.4 dense / 2,614.9 sparse** TFLOPS | 规格页有 FP8；峰值未在本表单列核实 | 不支持 | Infinity Fabric 七条链路，峰值合计约 1,024 GB/s | **750 W** |
| MI325X | 2024 | 与 MI300X 同 CDNA 3 | HBM3E **256 GB** | **6 TB/s** | ROCm 文档 **1.3 dense / 2.6 sparse** PFLOPS | 文档列 FP8 | 不支持 | Infinity Fabric，P2P ring 896 GB/s | 未在本表核实 |
| MI355X | 2025 | TSMC 3 nm / 6 nm | HBM3E **288 GB** | **8 TB/s** | ROCm 文档 **2.5 dense / 5.0 sparse** PFLOPS | OCP FP8；另有 MXFP8 | **MXFP4**（CDNA 4） | Infinity Fabric 38.4 Gbps/链路，P2P ring 1,075.2 GB/s | **1400 W** |
| MI400 | 2026 路线图 | 未核实 | 未核实官方完整 datasheet | 未核实 | 未核实 | 未核实 | 未核实 | 未核实 | 未核实 |
| TPU v4 | 2021 云上 | 未核实 | HBM2 **32 GiB** | 1,200 GB/s | 每芯峰值 **275** TFLOPS（官方写 bf16 or int8，未标 sparse） | 未列独立 FP8 | 不支持 | ICI 3D mesh | 实测 90/170/192 W，非 TDP |
| TPU v5p | 2023 | 未核实 | **95 GiB** | 2,765 GB/s | 每芯 **459** TFLOPS | 每芯 **459** TFLOPS | 不支持 | ICI 1,200 GB/s 双向 | 未核实 |
| TPU v6e Trillium | 2024 | 未核实 | **32 GB** | 1,638 GB/s | 每芯 **918** TFLOPS | 未列独立 FP8；Int8 1,836 TOPS | 不支持 | ICI 800 GB/s 双向 | 未核实 |
| TPU v7 Ironwood / TPU7x | 2025 | 未核实 | **192 GiB** | 7,380 GB/s | 每芯 **2,307** TFLOPS | 每芯 **4,614** TFLOPS | 不支持 | ICI 1,200 GB/s 双向 | 未核实 |
| Trainium 2 | 2024 | 未核实 | **96 GiB** | 2.9 TB/s | **667** TFLOPS；sparse 与 FP8 等合计 2,563 | **1,299** TFLOPS | 不支持 | NeuronLink-v3 **1.28 TB/s**/芯 | 未核实 |
| Trainium 3 | 2025–26 | 未核实 | HBM3e **144 GiB** | 4.9 TB/s | **671** TFLOPS | MXFP8 **2,517** TFLOPS | MXFP4 **2,517** TFLOPS | NeuronLink-v4 **2.56 TB/s**/器件 | 未核实 |
| Gaudi 3 | 2024 | 未核实 | HBM2e **128 GB** | **3.7 TB/s** | MME **1,835** TFLOPS（官方未标 sparse） | MME **1,835** TFLOPS | 不支持 | 板载以太网合计双向 **1,200 GB/s** | PCIe 卡 **600 W**；OAM 900 W 风冷 / 1,200 W 液冷 |

TPU、Trainium 的 BF16 峰值按云文档「Peak compute」抄，官方未写 2:4 sparse 翻倍。不要把它们和 NVIDIA 带 `*` 的表直接横比。

### 训练卡 vs 推理卡分化

训练默认要 dense GEMM、高速域内互联、能跑 FP8/FP4 的 Tensor Core。推理默认要能放下权重 + KV，decode 还要吃饱 HBM 带宽。同一架构会切出「训练向」和「推理向」SKU。

| SKU | 定位 | 能核实的规格 | 说明 |
| --- | --- | --- | --- |
| L40S | 通用推理 / 图形 | 48 GB GDDR6，864 GB/s，BF16 **362 dense / 733 sparse** TFLOPS，FP8 **733 dense / 1,466 sparse**，350 W，**无 NVLink** | [L40S 产品页](https://www.nvidia.com/en-us/data-center/l40s/) |
| L20 | 对华 Ada 推理卡 | NVIDIA 无公开产品页 | 规格标 **未核实** |
| H20 | 对华 Hopper 推理向 | NVIDIA 无公开产品页 | 规格标 **未核实**；出口许可见下节 |
| Rubin CPX | 长上下文 prefill | GDDR7 128 GB；官方称最高 30 PFLOPS NVFP4；「purpose-built for massive-context processing」 | [新闻稿](https://nvidianews.nvidia.com/news/nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference)。和 Rubin GPU 配对进 Vera Rubin NVL144 CPX。官方称 2026 年底上市，截稿未把它写成已出货 |

**带宽 / 算力比**决定一张卡更像 decode 还是 prefill。

decode 每步只产 1 个 token，却要反复读整份 KV 和一层权重，算术强度低，瓶颈是 HBM 带宽。prefill 把整段提示一次变成 KV，大矩阵乘把 Tensor Core 喂饱，瓶颈是 dense FLOPS。见 [显存与 KV cache](../50-inference/memory-kv-cache.md)。

用官方 SXM 数粗算「GB/s 带宽 ÷ dense BF16 TFLOPS」：

| 卡 | 带宽 / dense BF16 | 更像 |
| --- | --- | --- |
| H100 | 3,350 / 989 ≈ **3.4** B/FLOP | 训练 + prefill 都能打，decode 被 80 GB 卡住 |
| H200 | 4,800 / 989 ≈ **4.9** | 同算力，带宽和容量偏向 decode / 长上下文 |
| L40S | 864 / 362 ≈ **2.4** | GDDR、无 NVLink，适合中小模型推理，不适合大 MoE decode |
| B200 | 8,000 / 2,250 ≈ **3.6** | 容量 180 GB，MoE 专家切片更好放 |

H20 没有官方 FLOPS 表，不在上表里编比。

**为什么 H200 141 GB 比 H100 80 GB 对 MoE 推理更关键。** 两者 Hopper 算力同一档。多出来的是 61 GB 容量和 1.4× 带宽。MoE 推理的显存账单是「专家权重切片 + KV + all-to-all 缓冲」，不是 6ND 训练 FLOP。[显存与 KV cache](../50-inference/memory-kv-cache.md) 同一张 128K 表：

| 模型 | 权重估算 | 128K KV | 估算 H100 卡 | 估算 H200 卡 |
| ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4-Pro | 880 GB | 2.60 GB | 13 | 7 |
| Kimi-K3 | 1,400 GB | 3.62 GB | 20 | 12 |
| Qwen3.8-2.4T-A95B | 4,800 GB | 12.35 GB | 67 | 38 |
| GLM-5.3 | 744 GB | 13.09 GB | 11 | 6 |
| Mistral Large 3 | 675 GB | 9.21 GB | 10 | 6 |

最低卡数 = ceil((权重+128K KV)/(卡显存×0.9))，不含激活与通信缓冲。旗舰 MoE 的卡数差几乎全来自 **80 GB vs 141 GB 能不能少切一刀专家**。V4-Pro 的 128K KV 只有 2.60 GB，权重才是 880 GB；换 H200 不是因为 KV 本身 2.60 GB 放不下，而是每张卡能多装专家、少做一层 EP。EP 和 PD 分离见 [MoE 服务化](../50-inference/moe-serving.md)。Large 3 官方配方是 8×H200，估算 6×H200，差在缓冲。

### 出口管制时间线

只写官方公告和主流媒体对齐的事实。影响国内能买到什么卡，从而影响训练 / 推理选型。

| 时间 | 事实 | 来源 |
| --- | --- | --- |
| 2022-10-07 | BIS 对先进计算芯片对华出口加许可要求，卡住 A100 / H100 这一档 | [Federal Register 2022-10-13 规则](https://www.federalregister.gov/documents/2022/10/13/2022-21658/implementation-of-additional-export-controls-certain-advanced-computing-and-semiconductor) |
| 2022 秋–2023 | NVIDIA 推出 A800 / H800 等对华 SKU，把互联或性能做到当时门槛以下 | NVIDIA 后续 8-K 承认这些产品随后被纳入管制 |
| 2023-10-17 | BIS 升级规则，改用 TPP / 性能密度，A800 / H800 被罩住。NVIDIA 8-K：A100、A800、H100、H800、L40、L40S、RTX 4090 等立即需要许可 | [NVIDIA Form 8-K 2023-10-17](https://www.sec.gov/Archives/edgar/data/1045810/000104581023000217/nvda-20231017.htm) |
| 2023 末–2024 | NVIDIA 再推 H20 / L20 / L2 等对华产品 | 见上表：H20 / L20 **无** NVIDIA 公开产品页 |
| 2025-04-09 | 美国政府通知 NVIDIA：H20 及达到同等带宽/互联组合的芯片对华（含港、澳）及 D:5 需要许可；04-14 称无限期。一季度计提最多约 55 亿美元 | [NVIDIA Form 8-K 2025-04-09](https://www.sec.gov/Archives/edgar/data/1045810/000104581025000082/nvda-20250409.htm)；[CNBC 2025-04-15](https://www.cnbc.com/2025/04/15/nvidia-says-it-will-record-5point5-billion-quarterly-charge-tied-to-h20-processors-exported-to-china.html) |
| 2025-08 | 据 [路透 2025-08-08](https://www.reuters.com/world/china/us-licenses-nvidia-export-chips-china-official-says-2025-08-08/) 报道，商务部开始向 NVIDIA 发放 H20 对华许可 | 媒体 |
| 2026-01 披露 | 2025-08 许可下 H20 收入约 **6,000 万美元**。美方官员口头期望抽成 15% 及以上，**未公布成文规则**。2026-02 批准向特定中国客户少量 H200；截稿时该许可计划 **尚未产生收入**，须在美检验，进口美国时 25% 关税 | [NVIDIA SEC 2026-01-25](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm) |

2026-09-17 可读成：H100 / H200 / B200 / GB200 对华仍走许可；H20 有过「先卡死后少量放行」；H200 对华只核实到「特定客户小量许可、尚无收入」。国内团队能稳定买到的，仍是许可内 SKU 和国产卡，见 [国产加速卡](./domestic-accelerators.md)。

DeepSeek-V3 官方训练账本是 2048 张 **H800**，见 [并行与基础设施](../40-training/parallelism-infra.md)。那是 2024 年还能买到 H800 之后的公开账，不是 2026 年的可采购清单。

### 本仓 18 个模型谁用什么卡训的

字段取 `data/models.yaml` 的 `training.gpu_type`。`null` 写未核实。不把模型卡里的旁注写进「已核实」列。

| 模型 | yaml `gpu_type` | 链 |
| --- | --- | --- |
| OLMo 3 32B | H100 | [模型卡](../30-model-cards/olmo-3-32b.md) |
| DeepSeek-V4-Flash | 未核实 | [模型卡](../30-model-cards/deepseek-v4-flash.md) |
| DeepSeek-V4-Pro | 未核实 | [模型卡](../30-model-cards/deepseek-v4-pro.md) |
| Gemma 4 26B-A4B | TPUv6e | [模型卡](../30-model-cards/gemma-4-26b-a4b.md) |
| Gemma 4 31B | TPUv6e | [模型卡](../30-model-cards/gemma-4-31b.md) |
| Llama 4 Maverick | H100 | [模型卡](../30-model-cards/llama-4-maverick.md) |
| Llama 4 Scout | H100 | [模型卡](../30-model-cards/llama-4-scout.md) |
| Muse Glimmer 30B | 未核实 | [模型卡](../30-model-cards/muse-glimmer-30b.md) |
| Phi-4 | H100 | [模型卡](../30-model-cards/phi-4.md) |
| MiniMax-M3 | 未核实 | [模型卡](../30-model-cards/minimax-m3.md) |
| Mistral Large 3 | H200 | [模型卡](../30-model-cards/mistral-large-3.md) |
| Kimi-K3 | 未核实 | [模型卡](../30-model-cards/kimi-k3.md) |
| Nemotron 3 Nano | 未核实 | [模型卡](../30-model-cards/nemotron-3-nano.md) |
| gpt-oss-120b | H100 | [模型卡](../30-model-cards/gpt-oss-120b.md) |
| Qwen3.5-397B-A17B | 未核实 | [模型卡](../30-model-cards/qwen3.5-397b-a17b.md) |
| Qwen3.8-2.4T-A95B | 未核实 | [模型卡](../30-model-cards/qwen3.8-2.4t-a95b.md) |
| Hy4-preview | 未核实 | [模型卡](../30-model-cards/hy4-preview.md) |
| GLM-5.3 | 未核实 | [模型卡](../30-model-cards/glm-5.3.md) |

对照：[并行与基础设施](../40-training/parallelism-infra.md) 另有 V3 的 2048×H800（不在 18 卡内）、Gemma 4 的 TPUv6e 芯数、Llama 4 小时数、Large 3 的 3000 张 H200、gpt-oss 的 2.1M H100 小时。Phi-4 yaml 为 H100；GPU 小时估算自「1920 张 × 21 天」，见 [并行与基础设施](../40-training/parallelism-infra.md)。V4 论文只写 EP 在 NVIDIA GPU 与昇腾 NPU 上验证过，不是预训练集群字段。

## 关键数字表

| 项 | 数字 | 口径 |
| --- | --- | --- |
| H100 SXM BF16 | 989 dense / 1,979 sparse TFLOPS | 产品页 `*` = sparse |
| H200 显存 | 141 GB HBM3e，4.8 TB/s | 与 H100 同算力 |
| B200 显存 | 180 GB HBM3e，最高 8 TB/s | NVLink 5 = 1.8 TB/s |
| GB200 NVL72 | 72 GPU，域内 130 TB/s，13.4 TB HBM3e | 脚注 sparse；dense 一半 |
| GB300 NVL72 FP4 | 1,440 sparse / 1,080 dense PFLOPS | 产品页脚注 2 = 无稀疏 |
| Rubin 单卡显存 | 288 GB HBM4，22 TB/s | NVLink 6 = 3.6 TB/s |
| MI300X | 192 GB，1,307 dense BF16 TFLOPS | AMD 规格页 |
| TPU v6e | 918 BF16 TFLOPS/芯，32 GB | Gemma 4 训练卡 |
| TPU v7x | 2,307 BF16 / 4,614 FP8 TFLOPS/芯，192 GiB | Google Cloud 文档 |
| H20 2025 许可后收入 | 约 6,000 万美元 | NVIDIA SEC 2026-01-25 |

## 和别人比

- NVIDIA 把训练（H100/B200/Rubin）和推理向（L40S、对华 H20、Rubin CPX）拆开。H200 是「同算力换显存」的过渡。
- AMD 用更大 HBM 换单卡专家容量；互联是 Infinity Fabric 八卡环，不是 NVSwitch 72 卡域。
- Google 只在自己的 TPU Pod 上把 Gemma 4 训完；yaml 写 TPUv6e，不要改写成 H100。
- 对华可买清单被 BIS 时间线切开：V3 能写 H800，V4 / K3 / Qwen3.8 不能从 yaml 推出训练卡。
- 国产超节点见 [国产加速卡](./domestic-accelerators.md)，不要和 NVL72 直接当同一张卡比。

## 工程上怎么用

- 估 MoE 推理卡数先看 [显存与 KV cache](../50-inference/memory-kv-cache.md) 的 H100/H200 列，再加 EP 缓冲；不要用 sparse TFLOPS 去除以模型 FLOP。
- decode 集群优先带宽和容量（H200 / B200 / MI325X）；prefill 集群优先 dense FLOPS（H100/B200/B300）。PD 分离见 [MoE 服务化](../50-inference/moe-serving.md)。
- 国内采购先对出口管制表：H100/H200/B200 默认当买不到；H20 按当时许可，不按产品页。
- 训练精度与核：Hopper 原生 FP8，Blackwell 原生 FP4。算子细节见 [kernels-software.md](./kernels-software.md)，数值见 [numerics-precision.md](./numerics-precision.md)。
- yaml `gpu_type` 为 null 的模型，不要在选型材料里写成「H100 预训练」。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 高带宽显存 | HBM, High Bandwidth Memory | 叠在计算芯旁边的超宽内存，容量和带宽一起看 |
| NVLink | NVLink | GPU 之间的电梯，比 PCIe 马路宽 |
| 稠密 / 稀疏 TFLOPS | dense / sparse TFLOPS | 稀疏按 2:4 结构把一半权重当零，表上常翻倍；训练默认用 dense |
| 热设计功耗 | TDP | 电源和散热按这个瓦数备，不是平均用电 |
| 制程 | process node | 晶体管刻多细；NVIDIA 规格表常不写，要去架构白皮书 |
| SXM | SXM module | 焊在板上的训练模组，不是插槽显卡 |
| 出口许可 | BIS license | 美国商务部批了才能出货的那张纸 |

## 来源

- [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/)
- [NVIDIA H100](https://www.nvidia.com/en-gb/data-center/h100/)
- [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/)
- [NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s/)
- [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/)
- [HGX AI Factory 组件表](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html)
- [HGX B200 PCF](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf)
- [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)
- [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)
- [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)
- [Rubin CPX 新闻稿](https://nvidianews.nvidia.com/news/nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference)
- [Tesla V100 datasheet](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf)
- [AMD Instinct MI300](https://www.amd.com/en/products/accelerators/instinct/mi300.html)
- [AMD MI300X datasheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf)
- [AMD MI355X brochure](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi355x-gpu-brochure.pdf)
- [ROCm MI300/MI350 对照](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html)
- [Cloud TPU v4](https://docs.cloud.google.com/tpu/docs/v4)
- [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p)
- [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e)
- [TPU7x Ironwood](https://docs.cloud.google.com/tpu/docs/tpu7x)
- [Trainium2 架构](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html)
- [Trainium3 架构](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium3.html)
- [Intel Gaudi 3 eBook](https://cdrdv2.intel.com/v1/dl/getContent/835649?fileName=introducing-intel-gaudi-3-ai-accelerator-ebook.pdf)
- [BIS 2022-10 规则](https://www.federalregister.gov/documents/2022/10/13/2022-21658/implementation-of-additional-export-controls-certain-advanced-computing-and-semiconductor)
- [NVIDIA 8-K 2023-10-17](https://www.sec.gov/Archives/edgar/data/1045810/000104581023000217/nvda-20231017.htm)
- [NVIDIA 8-K 2025-04-09](https://www.sec.gov/Archives/edgar/data/1045810/000104581025000082/nvda-20250409.htm)
- [NVIDIA SEC 2026-01-25](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm)
- [路透 2025-08-08 H20 许可](https://www.reuters.com/world/china/us-licenses-nvidia-export-chips-china-official-says-2025-08-08/)
- `data/models.yaml`
- [并行与基础设施](../40-training/parallelism-infra.md)
- [显存与 KV cache](../50-inference/memory-kv-cache.md)
- [MoE 服务化](../50-inference/moe-serving.md)
