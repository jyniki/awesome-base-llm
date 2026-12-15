# MoE 服务化

**一句话：** 大 MoE 能跑起来，靠的是专家并行把专家拆到多卡、Prefill 与 Decode 分集群、再用冗余专家和开源通信核把 all-to-all 藏进计算；公开样本是 DeepSeek 2025-03「Day 6」H800 集群。

**白话类比：** 权重是一栋 256 间办公室的大楼，每个 token 只开几间灯。专家并行是把办公室拆到不同楼。Prefill 是一次性备齐图纸，Decode 是按图纸砌下一块砖。两件事节奏不同，绑在同一栋楼会互相堵门。

## 演进图

```mermaid
flowchart LR
    REQ["请求"] --> PRE["Prefill 集群"]
    PRE --> POOL["解耦 KV 池"]
    POOL --> DEC["Decode 集群"]
    DEC --> OUT["输出 token"]
```

```mermaid
flowchart TB
    PRE2["Prefill EP32 跨 4 节点"] --> DISP["all-to-all 分发 token 到专家"]
    DISP --> EXP["每卡只算自己那几位专家"]
    EXP --> COMB["all-to-all 收回激活"]
    COMB --> KV2["写入 KV 池"]
    KV2 --> DEC2["Decode EP144 跨 18 节点"]
```

上图并行度取 DeepSeek-V3/R1 生产口径，不是 V4/K3 的默认启动参数。V4 专家数和稀疏注意力都变了，要按当时 cookbook 重测。

## 正文

### 专家并行

专家并行（Expert Parallelism, EP）：每个 GPU 只驻留一部分路由专家。张量并行（Tensor Parallelism, TP）切的是同一层矩阵；EP 切的是「哪几位专家在这张卡上」。

为什么：671B–2.8T 的总参放不进一张卡，而且每 token 只激活几位专家。把专家拆开，单卡显存跟「专家切片」走，算力跟激活走。

带来什么：batch 必须够大，每位专家才能吃饱和。DeepSeek 写明 V3/R1 每层 256 专家只激活 8 个，所以要跨节点 EP 才能把每专家 batch 做大。见 [Day 6 原文](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。

启动侧常见 `--enable-expert-parallel` 或引擎自己的 EP 规模。K3、V4-Pro、Qwen3.8 这类旗舰，官方配方是多机 EP，不是单机 TP 硬塞。

### Prefill / Decode 分离

Prefill：整段提示一次变成 KV，算力密集。Decode：每步一个新 token，反复读 KV，带宽密集。两者绑在同一组卡会互相拖死。

分离后：Prefill 集群写 KV 池，Decode 集群只读池、只产 token。月之暗面的 Mooncake 把池做到 CPU/DRAM/SSD，见 [效率与推理](../10-routes/efficiency-inference.md)。DeepSeek Day 6 用同一思路，但池和并行度按 H800 节点划分。

### 大规模 EP 下的 all-to-all

token 要先 dispatch 到持有目标专家的 GPU，算完再 combine 回来。这是跨节点 all-to-all。不重叠通信，EP 越大越亏。

Day 6 的做法：Prefill 用双 microbatch，一块在算、一块在传。Decode 把注意力拆成两步，走 5 段流水线。矩阵乘和 dispatch 走 FP8，MLA 核心和 combine 走 BF16，与训练对齐。

开源组件：

- [DeepEP](https://github.com/deepseek-ai/DeepEP)：跨节点专家通信。
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)：FP8/FP4 专家 GEMM。
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)：MLA 解码核。vLLM / SGLang 的 MLA 后端会接这类核，版本以引擎 release notes 为准。

通信核与引擎选核见 [算子与内核库](../60-hardware-kernels/kernels-software.md)；NVLink / IB / 超节点带宽见 [互联与显存](../60-hardware-kernels/interconnect-memory.md)。

### 冗余专家与负载均衡

专家热度不均匀。某几位专家承接过多 token，对应 GPU 变长尾，整组 EP 等它。

Day 6 写了三类均衡器：Prefill 均衡（注意力计算与 dispatch 发送量）、Decode 均衡（KV 占用与请求数）、专家并行均衡（最小化最大 dispatch 接收量）。Prefill 部署单元跨 4 节点，**32 个冗余路由专家**，每 GPU 9 个路由专家 + 1 个共享专家。Decode 跨 18 节点，同样 32 个冗余专家，每 GPU 2 个路由专家 + 1 个共享专家。

EPLB（Expert-Parallel Load Balancer）后来也出现在 SGLang 的 V4 roadmap 勾选项里，见 [sgl-project/sglang#23602](https://github.com/sgl-project/sglang/issues/23602)。

### DeepSeek 推理系统公开数据（Day 6）

统计窗口：UTC+8 2025-02-27 12:00 到 2025-02-28 12:00。服务在 H800 上。原文数字如下，官方称；第三方集群复现未核实。

| 项 | 原文 |
| --- | --- |
| Prefill 并行 | Routed Expert EP32，MLA/共享专家 DP32；4 节点 |
| Decode 并行 | Routed Expert EP144，MLA/共享专家 DP144；18 节点 |
| 冗余专家 | Prefill / Decode 均为 32 个冗余路由专家 |
| 峰值 / 平均节点 | 278 / 226.75 个节点，每节点 8×H800 |
| 租金假设 | 每 H800 每小时 2 美元 → 日成本 87,072 美元 |
| 输入 / 磁盘缓存命中 | 608B token，其中 342B（56.3%）命中 |
| 输出 | 168B token；平均 20–22 tok/s；每输出 token 平均 KV 长度 4989 |
| 每 H800 **节点**吞吐 | Prefill 约 73.7k 输入 tok/s（含缓存命中）；Decode 约 14.8k 输出 tok/s |
| 理论收入 / 成本利润率 | 若全部按 R1 标价计，日收入 562,027 美元，成本利润率 545% |

原文立刻声明：真实收入明显更低。V3 比 R1 便宜；Web/App 免费；夜间折扣。545% 是「全量按 R1 价」的假想口径，不是财报利润率。

R1 标价原文：缓存命中 0.14 美元/百万输入、未命中 0.55 美元/百万输入、输出 2.19 美元/百万。

## 关键数字表

引擎支持矩阵。2026-09 查阅官方文档与 release notes。单元格是「该架构能否在该引擎跑」，不是「我们这 18 个模型每一个都 day-0」。不确定写未核实。

| 能力 | vLLM | SGLang | TensorRT-LLM | llama.cpp |
| --- | --- | --- | --- | --- |
| MLA | 支持。文档列 FlashMLA；DeepSeek-V3 起 | 支持。K3 / GLM / Large 3 类 cookbook | 支持。`DeepseekV3ForCausalLM` 等 | 有 DeepSeek V2/V3 路径。K3 混合运行时是否完整未核实 |
| DSA / CSA | V4 在 [v0.20+](https://vllm.ai/blog/2026-04-24-deepseek-v4) 进入，[v0.24](https://github.com/vllm-project/vllm/releases/tag/v0.24.0) 继续优化稀疏 indexer | [Day-0 V4](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)；cookbook 列 Flash/Pro | Blackwell `DeepseekV4ForCausalLM`，仅 SM100+ | [PR #24162](https://github.com/ggml-org/llama.cpp/pull/24162) 社区称已合入。生产成熟度未核实 |
| Gated DeltaNet | [v0.21](https://github.com/vllm-project/vllm/releases/tag/v0.21.0) 写 Qwen3.5 / GDN | Qwen3.5 / 3.8 cookbook | PyTorch 后端有 Qwen3-Next GDN；AutoDeploy 工单 2026-02 关闭 | 有实现。ROCm 挂起报告是否已修未核实 |
| Lightning / MSA | MiniMax-M3：[v0.24](https://github.com/vllm-project/vllm/releases/tag/v0.24.0) 加 MSA / MXFP4 | [M3 cookbook](https://docs.sglang.io/cookbook/autoregressive/MiniMax/MiniMax-M3) | 支持块稀疏路径。脚注：该版本稀疏路径无 KV reuse、无 MTP | 未核实 |
| Mamba-2 混合 | 文档列 Mamba / Qwen3.5 hybrid；Nemotron 3 卡要求 ≥0.12.0 | Nemotron cookbook | `Mamba2Mixer` 在树内 | Nemotron 3 模型卡列 llama.cpp |
| iRoPE | Llama 4 架构支持。最低小版本官方卡未写 | Llama 4 支持 | `Llama4ForConditionalGeneration` | llama.cpp 有 llama4 目标文件 |
| MXFP4 | 稳定文档列 MXFP4；gpt-oss 早期示例钉 `0.10.1+gptoss`；K3 compressed-tensors 见 [v0.27](https://github.com/vllm-project/vllm/releases/tag/v0.27.0) | K3 cookbook：Blackwell 走 FlashInfer MXFP4 | Blackwell 上 MXFP4 专家 × MXFP8 激活 | gpt-oss 原生 MXFP4。K3 GGUF 在 HF 上有，运行时完整性未核实 |

## 和别人比

- DeepSeek：把 EP 规模、节点吞吐、成本假设公开到可引用。这是 2025 年开源侧少有的生产切片，不是 V4 的默认拓扑。
- Kimi：Mooncake 把 KV 池做成产品；K3 还要把 KDA 状态和 MLA KV 放进同一分页池，否则前缀缓存残缺。
- SGLang / vLLM：2026 年把 DeepEP、FlashMLA、MTP、PD 分离做成可开关配方，旗舰 cookbook 比「随便 TP=8」更接近生产。
- TensorRT-LLM：V4 锁 Blackwell。Hopper 上不要假设 CSA 核能跑。
- llama.cpp：适合 gpt-oss / Gemma / Muse / 小 Dense。2T 级 EP 不是它的场景。

## 工程上怎么用

- 先按 [显存与 KV cache](./memory-kv-cache.md) 看单并发下限，再按官方 cookbook 加 EP 与 PD 分离。估算卡数不含 all-to-all 缓冲。
- Prefill 和 Decode 的 EP 度不要抄同一数字。Day 6 是 32 vs 144。
- 启用 EP 后必看专家负载。热专家不冗余，延迟被最慢那张卡决定。
- 国产卡 / 非 Hopper：不要假设 DeepGEMM FP8 核能用。先跑官方镜像。
- 具体启动旗标见 [逐模型部署配方](./deployment-recipes.md)。

## 术语表

| 术语 | 白话 |
| --- | --- |
| EP | 专家拆到不同 GPU，每卡只算自己那几位 |
| TP | 把同一张大矩阵切条 |
| DP | 多份数据并行，EP 常和它绑在一起 |
| PD 分离 | Prefill 集群和 Decode 集群拆开 |
| all-to-all | token 按专家编号互寄 |
| 冗余专家 | 热专家复制多份，避免单卡成为长尾 |
| DeepEP / DeepGEMM / FlashMLA | DeepSeek 开源的通信、GEMM、MLA 核 |

## 来源

- [Day 6 原文：V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- [DeepEP](https://github.com/deepseek-ai/DeepEP)
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)
- [SGLang DeepSeek-V4 Day-0](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)
- [vLLM DeepSeek-V4 博客](https://vllm.ai/blog/2026-04-24-deepseek-v4)
- [TensorRT-LLM 支持模型表](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md)
- [Mooncake 文档](https://kvcache-ai.github.io/Mooncake/)
- [算子与内核库](../60-hardware-kernels/kernels-software.md)
- [互联与显存](../60-hardware-kernels/interconnect-memory.md)
