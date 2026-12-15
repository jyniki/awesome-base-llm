# 算子与内核库演进

**一句话：** 推理和训练变快，靠的不是换模型公式，而是把注意力、GEMM、通信、采样写成贴着硬件的内核，再由内核库把这些工位排满。

**白话类比：** 算子是工厂里的工位。内核库是把工位排得最紧的排班表。工位公式不变，班排错了，卡就在搬货，不在干活。

硬件代际、片上互连和国产芯片规格见 [加速器](./accelerators.md)、[国产加速器](./domestic-accelerators.md)、[互连与显存](./interconnect-memory.md)。注意力公式见 [注意力与长上下文](../10-routes/attention-long-context.md)。EP 拓扑见 [MoE 服务化](../50-inference/moe-serving.md)。

## 演进图

```mermaid
timeline
    title 算子与内核库 2022 到 2026
    2022 : FlashAttention 1 分块与在线 softmax
    2023 : FlashAttention 2 更好切分
         : PagedAttention 与 vLLM
         : SGLang RadixAttention
    2024 : FlashAttention 3 Hopper 异步与 FP8
         : torch.compile 与 CUDA Graphs 进服务
    2025 : DeepSeek 开源周 FlashMLA DeepEP DeepGEMM DualPipe 3FS
         : FlashMLA 稀疏核与 DSA
         : TileLang 与 CUTLASS 4
    2026 : FlashAttention 4 Blackwell
         : DeepGEMM Mega MoE 与 FP4 索引器
         : cuDNN DSA 与引擎接 FA4
```

```mermaid
flowchart LR
    ATTN["注意力核"] --> GEMM["GEMM 与 MoE 核"]
    GEMM --> SAMP["采样与验证核"]
    SAMP --> COMM["通信核"]
```

上图四类核叠在同一条 decode 步里。注意力读 KV，GEMM 算专家，采样验草稿，通信把 token 寄走。重叠做不好，整步跟最慢那个核走。

## 正文

### 注意力

注意力核解决的是：公式仍是 softmax 加权，但不能把 n×n 分值矩阵写进 HBM。架构为什么改 MLA / DSA / 线性，见 [注意力与长上下文](../10-routes/attention-long-context.md)。这里只写核怎么算。

**FlashAttention 1→4。**

| 代 | 时间 | 核心思想 | 谁在用 |
| --- | --- | --- | --- |
| FA1 | 预印本 [2022-05-27](https://arxiv.org/abs/2205.14135) | 分块 tiling，片上算完一块再写下一块；在线 softmax，不必先落整表 | 训练与早期推理的 CUDA 基线 |
| FA2 | 预印本 [2023-07-17](https://arxiv.org/abs/2307.08691) | 按序列再切线程块，减少非矩阵乘，warp 之间少走共享内存 | Ampere 上的默认高质量核 |
| FA3 | 预印本 [2024-07-11](https://arxiv.org/abs/2407.08608) | Hopper 上 warp 专用化：一波 warp 搬数，一波打 Tensor Core；TMA / WGMMA 异步；GEMM 与 softmax 交错；FP8 分块量化 | Hopper 上 vLLM / SGLang 的 MHA 默认之一 |
| FA4 | 预印本约 2026-03，[arXiv:2603.05451](https://arxiv.org/abs/2603.05451) | Blackwell 算力涨、指数单元和共享内存没同比例涨。更大 tile、全异步 MMA、软件模拟指数、Tensor Memory 与 2-CTA MMA。实现走 Python 里的 CuTe-DSL | 2026 年 vLLM 在 SM100+ 默认 FA4；SGLang 有 `fa4` 后端。beta 包 2026-03 起，覆盖仍在扩，Ampere 完整度未核实 |

FA3 官方称相对 FA2 约 1.5–2.0×。NeurIPS 文本写 H100 上 BF16 最高 840 TFLOP/s，FP8 约 1.3 PFLOP/s。FA4 官方称 B200 BF16 相对 cuDNN 9.13 最高 1.3×、相对 Triton 2.7×，最高 1613 TFLOP/s。厂商自报。

**MLA 专用。** [FlashMLA](https://github.com/deepseek-ai/FlashMLA) 是 DeepSeek 2025-02-24 开源周 Day 1 放出的 MLA 解码核，后来补上 prefill 与稀疏。它按 MLA 的吸收形（MQA，K 头维 576、V 头维 512）写死，不是通用 FA 再套一层。2025-09-29 随 V3.2 放出 token 级稀疏核，官方称 prefill 最高 640 TFLOP/s、decode 最高 410 TFLOP/s。2026-04 随 V4 再出混合核：同一调用里算滑窗 cache 和压缩 cache（CSA 的 top-k 或 HCA 的稠密压缩流）。vLLM / SGLang / TensorRT-LLM 的 MLA 后端都会接到这类核或 CUTLASS / FlashInfer / TRTLLM-Gen 的同形状替代。

**稀疏注意力。** DSA 的核分两段：indexer 打分，top-k gather 再送给稀疏 MLA。V3.2 的开源前向在 FlashMLA；V4 的 CSA/HCA 是 FlashMLA 变体加双池。NVIDIA [cuDNN DSA](https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/dsa.html) 用 CuTe-DSL 提供反向、indexer、top-k；官方写明生产前向仍是 C++ FlashMLA，未融进 cuDNN。Indexer Forward / Top-K 文档写 SM100+，top-k 上限 2048。Native Sparse Attention（NSA）是另一篇 2025 论文；SGLang 把 `nsa` 标成 DSA 后端的旧别名。NSA 独立开源核未核实。

**线性注意力 / GDN / KDA。** 把历史收成固定状态。训练要用 chunked 算法，才能把块内做成矩阵乘。[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（fla）提供 Gated DeltaNet 的 `chunk_gated_delta_rule`，默认 chunk 16/32/64。Qwen3.5 / 3.8 的 GDN 走这类核。K3 的 KDA 同属 delta-rule 家族；SGLang 用独立的 `KDAKernelDispatcher`，Blackwell 上 GDN prefill 可自动切到 FlashInfer。Mamba-2 的 SSD（Structured State Space Duality，结构化状态空间对偶，白话：状态更新能改写成一块块矩阵乘）核在 `mamba_ssm` / `causal-conv1d`。Nemotron 3 Nano 用它。

**PagedAttention 与 RadixAttention。** [PagedAttention](https://arxiv.org/abs/2309.06180)（2023-09-12 预印本）把 KV 切成固定页，消除连续预留的空洞。它是调度，下面仍要接 FA / FlashInfer / FlashMLA。[SGLang RadixAttention](https://arxiv.org/abs/2312.07104) 用前缀树复用 KV。它也是调度层；真正打分的是 `--attention-backend` 选出的核。

### GEMM 与 MoE

GEMM 核解决的是：专家大小不一、精度是 FP8/FP4、还要和通信抢 SM。

**Grouped GEMM。** MoE 每个专家的 token 数不同。Grouped GEMM 一次启动、按组走不同 M，避免 128 次小核启动。CUTLASS 与 DeepGEMM 都有 MoE 布局。

**FP8 细粒度量化 GEMM。** [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) 是 2025-02-26 开源周 Day 3。运行时 JIT，安装时不编 CUDA。缩放跟 V3 报告：激活 `1×128`，权重 `128×128`。Hopper FP8 Tensor Core 累加大约 14 bit，K 维大时相对误差可到约 2%；核里每隔一段把部分和提到 CUDA Core 做 FP32 累加。这叫两级累加。训练侧同一套数字见 [并行与基础设施](../40-training/parallelism-infra.md)。开源周称 Hopper 上可到 1350+ FP8 TFLOP/s。早期 README 写只支持 Hopper；2026-04 起仓库收进 FP8×FP4 GEMM、FP4 indexer、Mega MoE。

**Blackwell FP4 GEMM。** Blackwell Tensor Core 能直接吃 FP4 元素加块 scale。V4 Instruct 专家是 FP4，激活常走 FP8。SGLang Day-0 写两条路：FlashInfer TRTLLM-Gen 的 MXFP8×MXFP4 融合 MoE，以及 DeepGEMM Mega MoE（dispatch + 两段 FP8×FP4 + SwiGLU + combine 融进一个核，用对称内存叠 NVLink）。Mega MoE 官方称仍在优化，需要 PyTorch ≥ 2.9。

**Permute / unpermute。** token 按专家编号重排，GEMM 才能按组连续读。算完再排回去。这是 MoE 层里常被忽略的带宽核，和 grouped GEMM 绑在一起。

**专家并行 all-to-all。** [DeepEP](https://github.com/deepseek-ai/DeepEP) 是 2025-02-25 Day 2。高吞吐核给训练和 prefill，低延迟核给 decode。站内 FP8 dispatch。V1 走 NVSHMEM / IBGDA；上游 V2 改 NCCL Gin，官方 README 写 NCCL ≥ 2.30.4、PyTorch ≥ 2.10，NVSHMEM 留给遗留路径。引擎「能不能开 EP」见 [MoE 服务化](../50-inference/moe-serving.md)，那张表是架构支持。这里只记通信核用哪套库。

### 采样与解码

投机解码的接受率与旗标见 [量化与投机解码](../50-inference/quantization-speculative.md)。这里只写核。

**验证核。** 草稿先写出 n 个 token，大模型一次前向，核按位置比 logits，接受连续前缀，从第一处错误切开。要和 CUDA Graphs、paged KV、MTP 头的额外序列维对齐。对不上就静默退回逐步解码。

**MTP 头。** 多 token 预测头是几层小 Transformer，挂在主干隐状态上。算子仍是注意力 + GEMM，但序列维是「草稿位置」不是「请求」。V4、GLM-5.3、Qwen3.5 / 3.8、MiniMax-M3、Hy4 带 MTP。K3 的 `num_nextn_predict_layers=0`，草稿另仓。

**结构化输出。** [XGrammar](https://arxiv.org/abs/2411.15100)（2024-11）在 CPU 上走文法，生成下一 token 的 bitmask，和 GPU 前向重叠；`apply_token_bitmask_inplace` 在 CUDA 上把非法 logit 置成 -inf。vLLM / SGLang / TensorRT-LLM / MLC-LLM 已接。它不是采样分布本身，是采样前的掩码核。

### 通信

集合通信库（NCCL，NVIDIA Collective Communications Library，白话：多卡约好一起做 all-reduce / all-to-all 的库）仍是训练默认。2025–2026 的变化是：GPU 可以单边发起远端写，不必双方同时进集合原语。NVSHMEM 先走这条路；NCCL 后来加 Device API / Gin。DeepEP V2 改绑 NCCL，是为了复用已有 communicator，少装一套 NVSHMEM。

通信-计算重叠：训练侧 DualPipe 从管道两端同时喂微批，把前向、反向和 MoE all-to-all 叠起来，见 [并行与基础设施](../40-training/parallelism-infra.md)。推理 prefill 用双 microbatch：一块在算、一块在传。Decode 把注意力拆步，矩阵乘和 dispatch 走低精度，combine 走更高精度。重叠公式在调度，真正藏通信的是 DeepEP 低延迟核和 Mega MoE。

### 编程模型演进

| 层 | 抽象 | 可移植性 | 谁在用 | 国产卡软件栈 |
| --- | --- | --- | --- | --- |
| CUDA C++ / [CUTLASS](https://docs.nvidia.com/cutlass/latest/overview.html) 4 | 线程、smem、TMA、WGMMA；CUTLASS 4 把 CuTe 布局和 Python CuTe-DSL 摊开 | NVIDIA | FA3 部分路径、DeepGEMM、TensorRT-LLM FMHA、vLLM CUTLASS MLA | 无。国产卡走各自编译器 |
| [Triton](https://github.com/triton-lang/triton) | Python 写 tile，编译器管线程和流水 | NVIDIA、AMD；昇腾有官方后端 | vLLM / SGLang 的通用回退；GDN 默认 `triton` | [Triton-Ascend](https://github.com/triton-lang/triton-ascend/) 官方支持 910B / A3 / 950。2026-07-31 发 3.2.2，文档配 CANN 9.1.0、torch_npu 2.7.1.post8 |
| [TileLang](https://github.com/tile-ai/TileLang) | Python 写 tile，可显式标布局和流水；底层 TVM，2025-12 加 CuTe-DSL 后端 | NVIDIA、AMD，文档列 H100 / A100 / MI300X | BitBLAS、AttentionEngine；SGLang V4 Day-0 提到 TileLang mHC | 昇腾后端是否生产可用未核实 |
| [ThunderKittens](https://hazyresearch.stanford.edu/blog/2024-06-17-tk) | C++ tile 原语，贴 Hopper / Blackwell | NVIDIA | 研究与部分自研核 | 无 |
| Pallas | JAX 里写 TPU/GPU 核 | TPU 一等；GPU 次之 | Gemma 4 训在 TPUv6e，核走这条栈 | 无 |
| Mojo | Python 超集，MLIR 多后端 | 官方称多厂商 | 2026 年是否进本仓 18 个模型的默认引擎路径未核实 | 未核实 |

国产卡软件栈只写官方公开页，硬件规格留给 [国产加速器](./domestic-accelerators.md)。

- **昇腾：** CANN、Ascend C、torch_npu、MindSpore。自定义核走 Ascend C；框架核走 CANN 算子库。Triton-Ascend 是把 Triton 降到昇腾的官方后端，不是把 CUDA 核直接搬走。
- **寒武纪：** [BANG C](https://www.cambricon.com/docs/sdk_1.15.0/cntoolkit_3.7.2/programming_guide_1.7.0/hardware_implementation/index.html)、CNCC、CNRT、CNNL / CNNL-Extra。算子写成 `.mlu`，由 CNCC 编译。
- **海光：** [DTK](https://developer.hpccube.com/)（DCU Toolkit）。官方称支持 HIP / CUDA / OpenCL，用来迁 ROCm / CUDA 生态。[DTK 26.04 Release Note](https://download.sourcefind.cn:65024/file/1/DTK-26.04/Document/DTK%2026.04%20Release%20Note.pdf) 写 BW1100 上 BLAS 覆盖 FP8。

`torch.compile` 把 PyTorch 图收成融合核，常降到 Triton 或 inductor CUDA。CUDA Graphs 把 decode 的启动收成一次回放。vLLM / SGLang 的 decode 默认走图。图和 paged KV、投机解码、动态 top-k 长度打架时，要预分配缓冲，不能每步重建。

### 推理引擎内核栈对照

下表是「用哪套核」，不是「架构支不支持」。架构矩阵见 [MoE 服务化](../50-inference/moe-serving.md)。查阅日期 2026-09。不确定写未核实。

| 能力 | vLLM | SGLang | TensorRT-LLM | llama.cpp | MLX |
| --- | --- | --- | --- | --- | --- |
| 注意力核 | FA2/3/4、FlashInfer、FlashMLA、CUTLASS MLA、Triton MLA | RadixAttention 下接 FlashInfer / FA3 / FA4 / FlashMLA / TRTLLM MHA·MLA / Triton | 自研 FMHA / TRTLLM-Gen；可选 FlashInfer MLA | ggml 自研 CUDA / Metal FlashAttention 风格核 | `mx.fast.scaled_dot_product_attention`，STEEL 分块 Metal 核 |
| GEMM | CUTLASS、DeepGEMM | DeepGEMM、FlashInfer TRTLLM-Gen MoE、Mega MoE | CUTLASS / TRTLLM-Gen | ggml 量化 GEMM | MLX Metal GEMM |
| FA3 | 支持。Hopper 默认之一 | 支持。Hopper MHA/MLA 默认 | 自研核，是否包装 Dao FA3 未核实 | 不接 Dao 包 | 不适用 |
| FA4 | 支持。SM100+ 默认；MLA prefill 可走 FA4 | 支持。`fa4`；文档写 page 128，无 FP8 KV | 自研 Blackwell FMHA，是否包装 Dao FA4 未核实 | 不接 Dao 包 | 不适用 |
| FP8 | 权重与 KV | 权重与 KV；FlashMLA FP8 KV | 权重与 KV | GGUF / 部分 CUDA 路径 | 未核实 |
| FP4 / MXFP4 | 文档列 MXFP4；K3 compressed-tensors 见 v0.27 | K3 cookbook：Blackwell 走 FlashInfer MXFP4 | Blackwell 上 MXFP4 专家 × MXFP8 激活；Large 3 有 NVFP4 | gpt-oss 原生 MXFP4。K3 GGUF 完整性未核实 | 未核实 |
| MLA | FlashMLA / FlashInfer MLA / CUTLASS MLA | FlashMLA / FlashInfer MLA / Cutlass MLA / TRTLLM MLA | 官方 MLA + V4 双池核 | V2/V3 路径有。K3 混合运行时未核实 | 未核实 |
| DSA / V4 稀疏 | `FLASHMLA_SPARSE`、`FLASHINFER_MLA_SPARSE`、`*_DSV4` | `--attention-backend dsa`，子核 FlashMLA / FA3 / TRTLLM / TileLang | Blackwell `DeepseekV4ForCausalLM`，官方博客写 indexer + 双池 FMHA | [PR #24162](https://github.com/ggml-org/llama.cpp/pull/24162) 社区称已合入。生产成熟度未核实 | 未核实 |
| GDN | v0.21 写 Qwen3.5 / GDN | `--linear-attn-backend`，默认 Triton；SM100 上 FlashInfer prefill | PyTorch 后端有 Qwen3-Next GDN | 有实现。ROCm 是否已修未核实 | 未核实 |
| Mamba-2 | 文档列 Mamba / hybrid；Nemotron 卡要求 ≥0.12.0 | Nemotron cookbook | 树内 `Mamba2Mixer` | Nemotron 3 模型卡列 llama.cpp | 未核实 |

SGLang 自动选核（官方文档 2026-09）：Hopper MHA/MLA 默认 FA3；Blackwell MHA 默认 `trtllm_mha`，MLA 默认 FlashInfer，DeepSeek V3 会自动切 `trtllm_mla`。vLLM：`--attention-config.flash_attn_version` 可钉 2/3/4，默认 SM100+ 为 4、SM90 为 3、其余为 2。

### 十八个模型的专用内核

每个模型主要依赖哪些核。架构解释链到模型卡，不在这里复述层数。

| 模型 | 主要专用核 | 卡 |
| --- | --- | --- |
| OLMo 3 32B | 滑窗 + 全注意力 FA2/3/4 或 FlashInfer；稠密 GEMM | [OLMo 3 32B](../30-model-cards/olmo-3-32b.md) |
| DeepSeek-V4-Flash | FlashMLA V4 变体、DSA indexer / top-k、DeepGEMM FP8×FP4 或 Mega MoE | [V4-Flash](../30-model-cards/deepseek-v4-flash.md) |
| DeepSeek-V4-Pro | 同上，专家更多，EP / DeepEP 更重 | [V4-Pro](../30-model-cards/deepseek-v4-pro.md) |
| Gemma 4 26B-A4B | 滑窗 FA；MoE grouped GEMM；TPU 侧曾走 Pallas | [Gemma 4 26B-A4B](../30-model-cards/gemma-4-26b-a4b.md) |
| Gemma 4 31B | 滑窗 FA，无专家核 | [Gemma 4 31B](../30-model-cards/gemma-4-31b.md) |
| Llama 4 Maverick | GQA + iRoPE 的 FA / FlashInfer；MoE grouped GEMM | [Llama 4 Maverick](../30-model-cards/llama-4-maverick.md) |
| Llama 4 Scout | 同上 | [Llama 4 Scout](../30-model-cards/llama-4-scout.md) |
| Muse Glimmer 30B | 滑窗 FA；DFlash 块草稿核 | [Muse Glimmer 30B](../30-model-cards/muse-glimmer-30b.md) |
| Phi-4 | 标准 GQA FA | [Phi-4](../30-model-cards/phi-4.md) |
| MiniMax-M3 | MSA 块稀疏核；MoE grouped GEMM | [MiniMax-M3](../30-model-cards/minimax-m3.md) |
| Mistral Large 3 | MLA（FlashMLA / FA3 / TRTLLM MLA）；NVFP4 GEMM 变体 | [Mistral Large 3](../30-model-cards/mistral-large-3.md) |
| Kimi-K3 | KDA chunk 核、门控 MLA / FlashMLA、FlashInfer MXFP4 GEMM | [Kimi-K3](../30-model-cards/kimi-k3.md) |
| Nemotron 3 Nano | Mamba-2 SSD、GQA FA、MoE grouped GEMM | [Nemotron 3 Nano](../30-model-cards/nemotron-3-nano.md) |
| gpt-oss-120b | 滑窗 FA + attention sink；MXFP4 专家 GEMM | [gpt-oss-120b](../30-model-cards/gpt-oss-120b.md) |
| Qwen3.5-397B-A17B | GDN chunk（fla / Triton / FlashInfer）、全层 GQA FA | [Qwen3.5-397B-A17B](../30-model-cards/qwen3.5-397b-a17b.md) |
| Qwen3.8-2.4T-A95B | 同上，状态更大 | [Qwen3.8-2.4T-A95B](../30-model-cards/qwen3.8-2.4t-a95b.md) |
| Hy4-preview | Gated DSA indexer、IndexCache、HPC-Ops 或 FlashMLA 系稀疏核 | [Hy4-preview](../30-model-cards/hy4-preview.md) |
| GLM-5.3 | MLA + DSA（FlashMLA 稀疏核 + indexer） | [GLM-5.3](../30-model-cards/glm-5.3.md) |

## 关键数字表

| 项 | 数字 | 来源 | 口径 |
| --- | --- | --- | --- |
| FA3 vs FA2 | 约 1.5–2.0×；H100 BF16 最高 840 TFLOP/s | [FA3 论文](https://arxiv.org/abs/2407.08608) | 官方，H100 |
| FA4 vs cuDNN 9.13 | 最高 1.3×；B200 BF16 最高 1613 TFLOP/s | [FA4 论文](https://arxiv.org/abs/2603.05451) | 官方，B200 |
| FlashMLA 稀疏 | prefill 640、decode 410 TFLOP/s | [FlashMLA README](https://github.com/deepseek-ai/FlashMLA) | 官方，H800 |
| DeepGEMM Hopper FP8 | 1350+ TFLOP/s | 开源周 Day 3 原文 | 官方称 |
| DeepEP V2 | NCCL ≥ 2.30.4 | [DeepEP README](https://github.com/deepseek-ai/DeepEP) | 官方依赖 |
| cuDNN DSA top-k | 上限 2048 | [cuDNN DSA](https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/dsa.html) | 官方限制 |
| XGrammar | 论文称相对旧方案最高约 100× 掩码 | [arXiv:2411.15100](https://arxiv.org/abs/2411.15100) | 官方评测，不是端到端 TPS |

## 和别人比

- Dao 系 FA 走「通用 softmax 注意力」。MLA / DSA / GDN 必须另写核，套 FA 会算错或把压缩 KV 当普通头。
- DeepSeek 把核和通信开源到可被 vLLM / SGLang 直接接。NVIDIA 用 cuDNN / CUTLASS / TRTLLM-Gen 做同形状替代，前向仍常回落到 FlashMLA。
- SGLang 把调度（Radix）和核（backend）拆开。vLLM 也拆，默认按 SM 选 FA 版本。TensorRT-LLM 把核收进自己的 FMHA，换核不如换引擎版本。
- llama.cpp / MLX 是另一套：ggml 或 Metal STEEL，不吃 Dao FA4，也不吃 DeepEP。
- 国产卡先看 Triton-Ascend / CANN / BANG / DTK 有没有对应算子，不要假设 CUDA 核能编过去。

## 工程上怎么用

- 先对架构选核：GQA 用 FA3/FA4 或 FlashInfer；MLA 用 FlashMLA 系；DSA/V4 用稀疏后端；GDN/KDA 用 linear backend；Mamba 用 SSD。选错会退回全量注意力或直接报错。
- Hopper 上 FA3 的 FP8 KV 必须用已修累加的引擎版本，见 [量化与投机解码](../50-inference/quantization-speculative.md) 的 2026-04-22 博客。
- Blackwell 上 V4 / K3 优先走官方 cookbook 的 FlashInfer MXFP4 或 Mega MoE，不要在 Hopper 上假设 FP4 Tensor Core。
- 开 EP 之后看的是 DeepEP 是否真在跑、专家负载是否偏。只开 `--enable-expert-parallel` 不够。
- 国产卡先跑官方镜像。DeepGEMM / FlashMLA 的 SM90 汇编在昇腾上不存在。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 算子 | operator | 一层里的一种计算，如注意力、矩阵乘 |
| 内核 | kernel | 跑在 GPU 上的那一支程序 |
| 分块 | tiling | 把大矩阵切成能放进片上内存的小块 |
| 在线 softmax | online softmax | 边看下一块边改归一化，不必先看完全表 |
| warp 专用化 | warp specialization | 一部分 warp 只搬数，一部分只算 |
| 分页注意力 | PagedAttention | KV 按页分配，像操作系统的页表 |
| 前缀树注意力 | RadixAttention | 用前缀树复用已经算过的 KV |
| 分组矩阵乘 | grouped GEMM | 一次启动算多组不同长度的矩阵乘 |
| 两级累加 | two-level accumulation | Tensor Core 粗加，CUDA Core 再精加 |
| 重排 | permute / unpermute | 按专家编号把 token 排齐再排回 |
| 多 token 预测 | MTP | 模型自带的草稿头 |
| 文法约束解码 | structured decoding | 按 JSON/文法把不合法的词挡掉 |

## 来源

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [FlashAttention-3](https://arxiv.org/abs/2407.08608)
- [FlashAttention-4](https://arxiv.org/abs/2603.05451)
- [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180)
- [SGLang](https://arxiv.org/abs/2312.07104)
- [SGLang Attention Backend](https://docs.sglang.io/docs/advanced_features/attention_backend)
- [vLLM Attention Backends](https://docs.vllm.ai/en/latest/design/attention_backends/)
- [DeepSeek 开源周索引](https://github.com/deepseek-ai/open-infra-index)
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)
- [DeepEP](https://github.com/deepseek-ai/DeepEP)
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)
- [DualPipe](https://github.com/deepseek-ai/DualPipe)
- [cuDNN DSA](https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/dsa.html)
- [SGLang DeepSeek-V4 Day-0](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)
- [TensorRT-LLM DeepSeek-V4 博客](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog26_DeepSeek_V4_on_NVIDIA_Blackwell_Model_Specific_and_Agentic_Workload_Optimizations_in_TensorRT-LLM.html)
- [XGrammar](https://arxiv.org/abs/2411.15100)
- [TileLang](https://github.com/tile-ai/TileLang)
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
- [Triton-Ascend](https://github.com/triton-lang/triton-ascend/)
- [寒武纪 BANG 编程指南](https://www.cambricon.com/docs/sdk_1.15.0/cntoolkit_3.7.2/programming_guide_1.7.0/hardware_implementation/index.html)
- [DTK 26.04 Release Note](https://download.sourcefind.cn:65024/file/1/DTK-26.04/Document/DTK%2026.04%20Release%20Note.pdf)
