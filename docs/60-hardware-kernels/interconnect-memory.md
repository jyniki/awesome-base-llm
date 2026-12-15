# 互联与显存

**一句话：** scale-up 决定 MoE 专家并行能不能把 token 送进同一栋楼；scale-out 决定楼与楼之间的 KV 和梯度走得动；HBM 代际决定单卡能留下多少权重和 KV。

**白话类比：** scale-up 是一栋楼里的电梯，NVLink / UB / NVSwitch 把几十张卡收成一部高速电梯。scale-out 是楼与楼之间的马路，InfiniBand / RoCE / 800G 以太网跑货车。电梯不够，专家并行先堵在门厅；马路不够，PD 分离的 KV 在路上排队。

## 演进图

```mermaid
flowchart LR
    A["单卡"] --> B["NVLink 八卡"]
    B --> C["NVSwitch 机柜 NVL72"]
    C --> D["InfiniBand 或 RoCE 跨机"]
    D --> E["光互联与 CPO"]
```

上图从左到右是域变大、延迟变差。MoE 的 all-to-all 尽量停在电梯里；跨机只运梯度、KV 池和机柜间剩余流量。

## 正文

### 为什么先分 scale-up 和 scale-out

单卡算完一层矩阵乘，数据还在这张卡的 HBM 里。八卡 NVLink 把同一台服务器收成一个内存域，张量并行和专家并行的短消息走这里。NVSwitch / NVL72 把这个域扩到机柜：GB200 / GB300 是 72 GPU、130 TB/s；Vera Rubin NVL72 用 NVLink 6 到 260 TB/s。跨机柜必须换网卡：InfiniBand 或 RoCE。2026 年光模块和 CPO 开始把交换机 ASIC 和硅光焊在一起，减的是马路入口的电损耗，不是电梯本身。

### HBM 代际

高带宽显存（HBM, High Bandwidth Memory）：把 DRAM 叠在计算芯旁边，用宽位宽换带宽。单栈容量、每栈带宽随代际涨；一张卡用几栈，决定总容量。

| 代际 | 代表卡 | 卡上容量 | 卡上带宽 | 单栈容量 / 每栈带宽 | 供应 |
| --- | --- | --- | --- | --- | --- |
| HBM2 | V100 | 16 或 32 GB | 900 GB/s | 未核实官方单栈表 | SK 海力士 / 三星 |
| HBM2e | A100 80GB；Gaudi 3 | A100 80 GB；Gaudi 3 128 GB | A100 2,039 GB/s；Gaudi 3 3.7 TB/s | 未核实官方单栈表 | 同上 |
| HBM3 | H100 80GB；MI300X | 80 GB；192 GB | 3.35 TB/s；5.3 TB/s | 未核实官方单栈表 | 同上 |
| HBM3e | H200；B200；B300；MI325X；MI355X | 141 / 180 / 288 / 256 / 288 GB | 4.8 / 8 / 8 / 6 / 8 TB/s | 未核实官方单栈表 | 三家都供 NVIDIA / AMD |
| HBM4 | Rubin GPU | **288 GB**，**22 TB/s** | 见 [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | SK 海力士 2025-09-12 宣布完成开发并备好量产；JEDEC 标准速率 8 Gbps，该公司称样品超 10 Gbps | 早期产能优先 Rubin 类平台 |

HBM4 量产状态（2026-09-17）：[SK 海力士新闻稿 2025-09-12](https://news.skhynix.com/en/sk-hynix-completes-worlds-first-hbm4-development-and-readies-mass-production/) 官方写 mass production system has been readied。据 [EE Times CES 2026](https://www.eetimes.com/the-state-of-hbm4-chronicled-at-ces-2026/) 报道，SK 海力士展出 16 层 48 GB 栈、计划 2026 年三季度量产；三家都在给 NVIDIA 送样。媒体数字标「据 EE Times 报道」，不当 JEDEC 条目。

国产卡约束：HBM 仍主要由 SK 海力士、三星、美光出货。出口管制和产能排队同时卡住国内加速卡的容量档。910C 能上 128 GB，已经是国产训练卡少见的 HBM 档；S4000 仍是 48 GB GDDR 类带宽（768 GB/s），和 HBM3e 差一个数量级。缺栈就不能把 MoE 专家留下，只能加卡、加 EP、加通信。公开可核的供应口径仍是三星、海力士、美光通稿，不是国内加速卡 datasheet。

### 互联代际

| 技术 | 官方带宽 | 域 | 用途 |
| --- | --- | --- | --- |
| NVLink 2 | 每 GPU **300 GB/s** | 机内 | V100 |
| NVLink 3 | 每 GPU **600 GB/s** | 机内，NVSwitch 最多 16×A100 | A100 |
| NVLink 4 | 每 GPU **900 GB/s**；NVSwitch 聚合 7.2 TB/s（8 卡） | 机内；机柜外 NVLink 曾规划 256 GPU | H100 / H200 |
| NVLink 5 | 每 GPU **1.8 TB/s**；NVL72 聚合 **130 TB/s** | 8 卡或 72 卡 | B200 / GB200 / GB300 |
| NVLink 6 | 每 GPU **3.6 TB/s**；NVL72 聚合 **260 TB/s** | 72 卡 | Rubin / Vera Rubin NVL72 |
| InfiniBand NDR | 400 Gb/s/口（Quantum-2 代） | 跨机 scale-out | Hopper 集群常见 |
| InfiniBand XDR | **800 Gb/s/口**；Quantum-X800 交换机 144×800G | 跨机 | Blackwell / Rubin 机柜间 |
| 以太网 800G / Spectrum-X | 800 Gb/s 级 AI 以太网 | 跨机 RoCE | 与 IB 二选一或混部 |
| UEC | Ultra Ethernet Consortium 规范 | 跨机 | 2026 状态：产业联盟规范，本页不把它写成已替代 IB 的默认织物 |
| 华为灵衢 UB | SuperPoD D2D 双向 **784 GB/s** | 384 卡超节点 | CloudMatrix / Atlas 900 A3 |
| PCIe 5 | x16 双向 **128 GB/s** | CPU–GPU | H100/H200/B200 主机口 |
| PCIe 6 | 规格上 x16 双向约 256 GB/s | CPU–GPU | 2026 服务器在切换；GPU 产品页仍多写 Gen5 |
| CXL | 缓存一致的内存扩展 | CPU 侧内存池 | 加速卡 HBM 不靠 CXL 当主显存；Mooncake 类 KV 池可走主机内存，见 [效率与推理](../10-routes/efficiency-inference.md) |
| CPO | 硅光与交换机 ASIC 共封装 | 交换机 | [Quantum-X800 Q3450-LD](https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/) 已有 CPO IB 交换机；[Spectrum-X Ethernet Photonics](https://www.nvidia.com/en-us/networking/products/silicon-photonics/) 官方称 **2026 下半年** 上市 |

NVLink 数字见 [NVIDIA NVLink](https://www.nvidia.com/en-au/data-center/nvlink/)。NDR/XDR 见 NVIDIA 网络产品页。UB 见 [Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)。

### MoE 把互联推到台前

稠密模型的集体通信主要是 DP 的 all-reduce。MoE 多了专家并行（Expert Parallelism, EP）：每个 token 只激活几位专家，却要把激活送到持有那些专家的卡上，算完再取回。这是 all-to-all，不是 all-reduce。

每 token 一次分发（dispatch）的载荷：

```text
bytes_dispatch ≈ E_active × H × B
```

- `E_active`：每 token 激活的路由专家数。DeepSeek-V3 官方 8；V4-Flash/Pro 的 yaml 是 6；K3 是 16。
- `H`：隐层宽度。V3 / V4-Pro / K3 是 7168；V4-Flash 是 4096。
- `B`：每个元素字节。FP8 = 1，BF16 = 2。

combine 再走一趟，往返：

```text
bytes_roundtrip ≈ 2 × E_active × H × B
```

**实例：V3 官方 8 专家、H=7168、FP8。** `8 × 7168 × 1 = 57,344` 字节/token 分发；往返约 112 KB。这还没算共享专家和 MLA。EP 变大不会把这个每 token 字节变小，只会把对端从「几张卡」变成「几十上百张卡」。所以 EP 32 还能停在 4 个 H800 节点的 NVLink+IB 边界里；EP 144 decode 必须跨 18 节点。见 [MoE 服务化](../50-inference/moe-serving.md) 的 Day 6 表，以及 [并行与基础设施](../40-training/parallelism-infra.md) 的 DeepEP / DualPipe：V3 把路由目标限制在至多 4 个节点，先 IB 再 NVLink；V4 去掉「路由目标节点数」限制。通信核与 DualPipe 气泡重叠，是为了把 all-to-all 藏进计算，不是为了减少公式里的字节。

K3 的 `E_active=16`、H=7168，同样 FP8 时分发约 114 KB/token，往返约 229 KB，比 V3 再翻一倍。没有 72 卡 NVLink 域或 384 卡 UB 域，跨机 IB 会先见顶。

### PD 分离对互联的要求

Prefill 算力密，Decode 带宽密。拆开之后，Prefill 集群要把 KV 写到池，Decode 集群读池。池可以在 GPU HBM、CPU DRAM 或专用 KV 织物上。传输带宽按「并发请求 × 每请求 KV」估，不是按 GPU TFLOPS 估。

[显存与 KV cache](../50-inference/memory-kv-cache.md) 的 128K 列（BF16 KV，batch=1）：

| 模型 | 每 token KV | 128K KV |
| --- | ---: | ---: |
| DeepSeek-V4-Flash | 13,846 B | 1.81 GB |
| DeepSeek-V4-Pro | 19,818 B | 2.60 GB |
| Llama 4 Maverick / Scout | 196,608 B | 25.77 GB |
| Kimi-K3 | 27,648 B | 3.62 GB |
| Qwen3.8-2.4T-A95B | 94,208 B | 12.35 GB |
| GLM-5.3 / Hy4-preview | 99,840 B | 13.09 GB |
| Phi-4 | 204,800 B | 26.84 GB |

V4-Pro 单条 128K 请求要搬约 2.60 GB KV。1,000 并发就是 2.6 TB。机柜内走 NVLink / UB 还能扛；跨机走 400 Gb/s IB（约 50 GB/s 量级）时，必须靠前缀缓存命中、MLA/CSA 压缩、或 Mooncake 这类分层池，否则 Prefill 写完 Decode 读不到。Day 6 把 Prefill 和 Decode 划在同一代 H800 织物上，用节点数（4 vs 18）分开，不是用两种网。

长上下文把压力从「权重放不放得下」改成「KV 斜率」。Scout / Maverick 128K 已是 25.77 GB；原生窗口再拉到 1M，全长 GQA 会再乘 8，H100 80 GB 会先被 KV 吃掉。H200 141 GB 和 B200 180 GB 的意义见 [加速卡演进](./accelerators.md)：对 MoE 旗舰，多出来的几十 GB 主要用来多装专家；对 GQA 长上下文 Dense，才是直接给 KV 的。

## 关键数字表

| 项 | 数字 | 口径 |
| --- | --- | --- |
| NVLink 4 / 5 / 6 | 0.9 / 1.8 / 3.6 TB/s 每 GPU | NVIDIA NVLink 页 |
| NVL72 聚合 | Blackwell 130 TB/s；Rubin 260 TB/s | 同上 |
| H200 | 141 GB，4.8 TB/s | 产品页 |
| B200 | 180 GB，最高 8 TB/s | 组件表 |
| Rubin HBM4 | 288 GB，22 TB/s | Vera Rubin 产品页 |
| XDR | 800 Gb/s/口 | Quantum-X800 |
| UB D2D | 784 GB/s 双向 | Atlas 900 A3 |
| V3 dispatch | 8 × 7168 × 1 B ≈ 56 KB/token | 公式；官方专家数 |
| V4-Pro 128K KV | 2.60 GB | estimate.py |

## 和别人比

- NVIDIA 把电梯做到 72 卡全互联；华为用 384 张相对弱的芯 + UB 换总内存。比的是域，不是单卡 TFLOPS。
- AMD 八卡 Infinity Fabric 环的聚合带宽约 1 TB/s 量级，对大 EP 比 NVSwitch 72 卡域紧。
- TPU 用 ICI torus，没有 NVLink 这个产品名，但「先域内再 DCN」是同一件事。
- CPO 2026 先出现在 IB 交换机；以太网光子交换机官方写 2026 下半年。不要把 CPO 写成已经替代了机柜内铜 NVLink。

## 工程上怎么用

- 估 EP 通信量用 `2 × E_active × H × B`，再乘 batch 和层数。层数在公式外，因为每层 MoE 都走一次。
- Prefill / Decode 拆集群时，单独给 KV 织物留带宽。MLA / CSA 把 128K KV 压到个位数 GB，GQA 旗舰仍是 20 GB+。
- 国内超节点按 UB 域做大 EP；跨超节点按光互联估，不要抄 NVL72 的 130 TB/s。
- 算子与通信核（DeepEP、UB 上的 dispatch）见 [kernels-software.md](./kernels-software.md)。
- 精度从 BF16 KV 改 FP8 KV 大约减半传输，掉点见 [numerics-precision.md](./numerics-precision.md)。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 域内扩展 | scale-up | 楼内电梯，NVLink / UB / NVSwitch |
| 跨机扩展 | scale-out | 楼间马路，IB / RoCE |
| 高带宽显存 | HBM | 叠在芯上的超宽内存 |
| 共封装光学 | CPO, co-packaged optics | 把光模块焊进交换机芯片，少一段电 |
| 全互连 | all-to-all | 每个 token 按专家编号互寄 |
| CXL | Compute Express Link | CPU 内存池协议，不是 GPU HBM 替代 |
| UEC | Ultra Ethernet Consortium | 要把以太网补成 AI 织物的联盟 |

## 来源

- [NVIDIA NVLink](https://www.nvidia.com/en-au/data-center/nvlink/)
- [NVIDIA NVLink 技术博客](https://developer.nvidia.com/blog/nvidia-nvlink-and-nvidia-nvswitch-supercharge-large-language-model-inference/)
- [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)
- [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)
- [Quantum-X800 InfiniBand](https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/)
- [NVIDIA Silicon Photonics / CPO](https://www.nvidia.com/en-us/networking/products/silicon-photonics/)
- [SK 海力士 HBM4](https://news.skhynix.com/en/sk-hynix-completes-worlds-first-hbm4-development-and-readies-mass-production/)
- [EE Times: HBM4 at CES 2026](https://www.eetimes.com/the-state-of-hbm4-chronicled-at-ces-2026/)
- [Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)
- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [DeepEP](https://github.com/deepseek-ai/DeepEP)
- [并行与基础设施](../40-training/parallelism-infra.md)
- [MoE 服务化](../50-inference/moe-serving.md)
- [显存与 KV cache](../50-inference/memory-kv-cache.md)
- [kernels-software.md](./kernels-software.md)
- [numerics-precision.md](./numerics-precision.md)
