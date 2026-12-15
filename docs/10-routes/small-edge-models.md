# 小模型与端侧线：不靠 2T，靠数据、蒸馏和内存布局

**一句话：** 手机、笔记本、单张消费级 GPU 跑的不是缩小版旗舰，而是合成课本、教师蒸馏、量化感知训练和端侧内存技巧叠出来的另一条产品线。

**白话类比：** 旗舰像电厂。端侧像充电宝。充电宝不靠把电厂缩印进口袋，靠配方更纯、外壳更薄、充电协议跟插座对上。说明书上的「有效 2B」是加速器里常驻的那一截，不是仓库里的全部零件。

## 演进图

```mermaid
timeline
    title 小模型与端侧
    2023 : Phi-1 与 Phi-2 教科书数据
    2024 : Gemma 2B 与 Qwen1.5 0.5B : Llama 3.2 1B 与 3B : Phi-3 与 Phi-3.5 : Qwen2.5 小档 : SmolLM2
    2025 : Gemma 3n 端侧 PLE : Qwen3 0.6B 到 4B : SmolLM3 : Phi-4-mini
    2026 : Gemma 4 小档 : Nemotron Nano : Muse Glimmer 30B : Qwen3.5 0.8B
```

```mermaid
flowchart LR
    T["旗舰教师"] --> D["蒸馏学生"]
    S["合成课本"] --> D
    D --> Q["QAT 与 GGUF"]
    D --> P["PLE 与 MatFormer"]
    Q --> E["手机笔记本单卡"]
    P --> E
```

全集评测和选型默认围着旗舰转，见 [选型指南](../00-overview/selection-guide.md)。这条线回答另一件事：分类、指令、看图、本机 Agent，能不能不上 8 卡。

## 正文

### Phi-1 / Phi-2：合成数据「教科书」路线

做了什么：微软用过滤网页加合成课本训小 Dense。[Phi-1](https://arxiv.org/abs/2306.11644) 约 2023-06-20，1.3B，MIT，专攻 Python；官方称 HumanEval pass@1 约 50.6%。[Phi-2](https://www.microsoft.com/en-us/research/blog/phi-2-the-surprising-power-of-small-language-models/) 2023-12-12，2.7B，MIT。

为什么：当时开源默认「7B 才能对话」。Phi 赌数据质量可以换参数。

带来什么：端侧第一次有「数学和代码看起来不像玩具」的 2B 级权重。事实会过时，不能当知识库。谱系细节见 [其他海外开源系列](../20-lineages/others.md)。

### Gemma 2B / Qwen1.5 0.5B：大厂把最小档放到桌上

做了什么：[Gemma 1](https://blog.google/technology/developers/gemma-open-models/) 2024-02-21 放 2B/7B，Gemma Terms of Use。[Qwen1.5](https://qwenlm.github.io/blog/qwen1.5/) 2024-02-05 从 0.5B 铺到 110B，进 transformers。

为什么：没有最小档，开发者会默认从 Llama 7B 起步。Google 用 Gemini 技术下放；Qwen 用尺寸墙占私有化。

带来什么：0.5B–2B 成为「能进演示 App」的标配。Gemma 1–3n 的许可不是 Apache，见 [Gemma](../20-lineages/gemma.md)。

### Llama 3.2 1B/3B：官方端侧 Dense

做了什么：[Llama 3.2](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/) 2024-09-25。文本档 1B（约 1.23B）与 3B（约 3.21B），上下文 128K，Llama 3.2 Community License。官方称面向摘要、改写、端侧指令；当天对齐 Qualcomm / MediaTek / Arm。

为什么：405B 证明开源能上前沿，但口袋里跑不了。Meta 把蒸馏后的边车单独发。

带来什么：手机和 NPU 厂商第一次有官方点名的 Llama 边车。许可证仍有月活和冠名，和后来 Muse Glimmer 的 Apache 不是同一档。

### Phi-3 / 3.5：端侧尺寸墙

做了什么：Phi-3 2024-04-23，mini 3.8B / small 7B / medium 14B，MIT。官方称 mini 训 3.3T token。Phi-3.5 2024-08-22 补多语言、视觉和 16×3.8B MoE。

为什么：2.7B 还不够进「能当助手」的产品叙事。需要 4B 级和 128K 窗。

带来什么：MIT 小模型成为专有云第一层的常见备选。16K 的后续 Phi-4 正文不适合长合同，不要把系列窗口混用。

### Qwen2.5 0.5–3B：把墙上的最小扳手补齐

做了什么：[Qwen2.5](https://qwenlm.github.io/blog/qwen2.5/) 2024-09-19 加 3B 等档，0.5B 仍在。当时官方写多数开源型号 Apache 2.0，3B 与 72B 当时除外，以各卡为准。

为什么：只有 7B 和 72B，消费卡和手机都不好选。

带来什么：中文业务的端侧默认基座长期是 Qwen 小 Dense，生态接 llama.cpp / Ollama 最快。见 [Qwen](../20-lineages/qwen.md)。

### SmolLM2 / 3：开放配方的 3B

做了什么：Hugging Face TB 的 SmolLM 线。SmolLM2 约 2024-11，135M / 360M / 1.7B。[SmolLM3](https://huggingface.co/blog/smollm3) 2025-07-08，3B，Apache 2.0，训约 11T token，think / no_think，原生多语言，上下文训 64K、YaRN 到 128K。权重、数据 mix、训练配置一起放。

为什么：多数小模型只放权重。要复现「3B 为什么强」，需要配方。

带来什么：和 OLMo 同属「能审计训练」的小尺寸样本，中文不是设计目标。不要用它替 Qwen 做中文产品语料。

### Gemma 3n：端侧 PLE 与套娃

做了什么：完整版 [2025-06-26](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)。MatFormer（套娃 Transformer）：E4B 里嵌着 E2B。逐层嵌入（Per-Layer Embeddings, PLE，白话：每层自己一本小词表，可以放在 CPU，加速器只留主干）。官方：总参约 5B/8B，加速器常驻约 2B/4B，内存可落到约 2GB/3GB 量级。图、声、视频、文。许可仍是 Gemma Terms of Use。

为什么：Gemma 3 的 4B 对手机仍偏重。要把 Gemini Nano 那条线交给可下载权重。

带来什么：有效参数 ≠ 文件体积。选型按官方内存数字，不要按 HF 仓的 8B 文件名去估手机峰值。

### Qwen3 0.6B–4B：思考开关下放到口袋

做了什么：[Qwen3](https://qwenlm.github.io/blog/qwen3/) 2025-04-29，稠密从 0.6B 到 32B，全部 Apache 2.0。官方称 4B 可接近前代 72B 的部分任务。同一权重带思考开关。

为什么：R1 证明思考能蒸馏进小 Dense。运维不想为「快答 / 深想」养两套模型。

带来什么：手机档也能开思考，但开思考等于买输出 token 和电池。分类任务默认关。

### 2026：Gemma 4 小档、Phi-4-mini、Nemotron Nano、Glimmer、Qwen3.5 0.8B

做了什么：

- [Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/) 2026-04-02：E2B 有效 2.3B / 含嵌入约 5.1B，E4B 有效 4.5B / 含嵌入约 8B，128K，文图声，**Apache 2.0**。另有 26B A4B MoE（25.2B / 3.8B）和 31B 稠密打单卡。官方发 [QAT](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/) GGUF。
- Phi-4-mini 约 2025-02，3.8B，128K，MIT，端侧加工具调用。2026-03 前后有 Phi-4-reasoning-vision-15B，开权重，许可以当时卡为准。Phi-5 旗舰规格 **未核实**。
- [Nemotron 3 Nano](https://research.nvidia.com/labs/nemotron/Nemotron-3/) 2025-12-15：家族页约 31.6B 总 / 3.2B 激活，本仓卡写 30B / 3.5B，两处并列。256K 原生，正文称可到 1M。NVIDIA Nemotron Open Model License。Mamba-Transformer MoE，单卡消费级能放下权重，激活按 3B 级计。
- [Muse Glimmer 30B](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model) 2026-08：从闭源 Muse Spark 蒸馏，官方约 29.6B **含** 约 1.8B 视觉编码器，131,072+，Apache 2.0。目标 24–32GB 本地 Agent。官方给 GGUF、ExecuTorch PTE、DFlash 草稿。
- Qwen3.5-0.8B：2026-02 随 3.5 家族，Apache 2.0（以卡为准），原生多模态，262K。HF 仓 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)。
- [Granite 4.1](https://research.ibm.com/blog/granite-4-1-ai-foundation-models) 2026-04-29 有 3B 稠密 Apache，企业工具调用，不做长思维链。

为什么：2026 年开源旗舰走到 2T，端侧不能跟着走。实验室的对策是继续蒸馏，并把许可证改到法务认得的 Apache / MIT。

带来什么：消费级单卡的合理上限停在约 30B Dense 或 30B 级小激活 MoE。2T 仍是机房或 API。Apple 在 WWDC 2026 把 [Foundation Models 框架](https://developer.apple.com/videos/play/wwdc2026/339/) 开给第三方：系统模型、Private Cloud Compute、Core AI、MLX 走同一套 Swift API。

## 关键数字表

| 模型 | 参数 | 上下文 | 许可证 | 目标设备 | 发布 |
| --- | --- | --- | --- | --- | --- |
| Phi-1 | 1.3B | 2K | MIT | 研究 / 代码小模型 | 约 2023-06-20 |
| Phi-2 | 2.7B | 2K | MIT | 笔记本 CPU | 2023-12-12 |
| Gemma 1 2B | 2B | 约 8K | Gemma Terms of Use | 单卡 / 端侧 | 2024-02-21 |
| Qwen1.5-0.5B | 0.5B | 常见 32K | 以卡为准 | 端侧原型 | 2024-02-05 |
| Llama 3.2 1B / 3B | 约 1.23B / 3.21B | 128K | Llama 3.2 Community License | 手机 / NPU | 2024-09-25 |
| Phi-3 mini | 3.8B | 4K–128K 按卡 | MIT | 手机 / 笔记本 | 2024-04-23 |
| Qwen2.5-0.5B / 3B | 0.5B / 3B | 常见 32K | 多数 Apache；3B 当时除外，以卡为准 | 端侧 | 2024-09-19 |
| SmolLM2 | 135M / 360M / 1.7B | 按卡 | Apache 2.0 | 端侧 | 约 2024-11 |
| Gemma 3n E2B / E4B | 有效约 2B / 4B；原始约 5B / 8B | 端侧卡面 32K 级 | Gemma Terms of Use | 手机 | 2025-06-26 完整版 |
| Qwen3-0.6B / 1.7B / 4B | 0.6B–4B | 32K–128K | Apache 2.0 | 手机 / 笔记本 | 2025-04-29 |
| SmolLM3 | 3B | 64K 训 / YaRN 128K | Apache 2.0 | 笔记本 / 手机 | 2025-07-08 |
| Phi-4-mini | 3.8B | 128K | MIT | 端侧 + 工具 | 约 2025-02 |
| Phi-4 | 14B | 16K | MIT | 笔记本 / 单卡 | 2024-12-12 |
| Gemma 4 E2B / E4B | 有效 2.3B / 4.5B | 128K | Apache 2.0 | 手机 | 2026-04-02 |
| Gemma 4 26B A4B | 25.2B / 3.8B | 256K | Apache 2.0 | 单卡延迟档 | 2026-04-02 |
| Gemma 4 31B | 30.7B | 256K | Apache 2.0 | 单卡质量档 | 2026-04-02 |
| Qwen3.5-0.8B | 0.8B | 262K 原生 | Apache 2.0（以卡为准） | 端侧多模态 | 2026-02 |
| Nemotron 3 Nano | 家族页 31.6B / 3.2B；本卡 30B / 3.5B | 256K，正文称可到 1M | NVIDIA Nemotron Open Model License | 单张消费级 GPU | 2025-12-15 |
| Muse Glimmer 30B | 约 29.6B，含约 1.8B 视觉 | 131,072+ | Apache 2.0 | 24–32GB 本地 Agent | 2026-08 |
| gpt-oss-20b | 约 21B / 3.6B | 128K | Apache 2.0 | 笔记本级 MoE | 2025-08-05 |
| Granite 4.1 3B | 3B 稠密 | 按卡 | Apache 2.0 | 企业端侧工具 | 2026-04-29 |

## 技术路线

### 合成数据与课程（Phi）

过滤网页 + 合成课本 + 习题式微调。对数学、代码、工具调用有效。开放域事实会过时，生产必须配检索。Phi-4 官方称约 9.8T token，网页截止约 2024-06。

### 蒸馏

教师可以闭源，学生公开。[DeepSeek-R1 Distill](https://github.com/deepseek-ai/DeepSeek-R1/) 把推理轨迹交给 Qwen2.5 / Llama 1.5B–70B。Gemma 2 起就把知识蒸馏写成主线；Gemma 4 继续从 Gemini 3 蒸馏。Muse Glimmer 是 Spark → 30B，官方给 DFlash 草稿，见 [量化与投机解码](../50-inference/quantization-speculative.md)。Llama 蒸馏学生要遵守 Llama 协议，不要假设教师 MIT、学生就能 MIT。

### QAT

量化感知训练：训练时就假装已经是脏精度。Gemma 4 QAT 官方称相对普通 PTQ Q4_0，llama.cpp 困惑度跌幅减少 54%。K3 的 MXFP4 也是从 SFT 起 QAT，但是旗舰仓，不是端侧。端侧优先用厂商发的 QAT GGUF，而不是自己 GPTQ 一刀。

### PLE / 参数共享 / MatFormer

PLE 把逐层嵌入放到 CPU，加速器只留约 2B/4B 主干。MatFormer 在大模型里嵌可单独跑的小模型，E4B 可切出 E2B。Gemma 3n 用这套；Gemma 4 E 档沿端侧定位，参数以 [Gemma 4 模型卡](https://ai.google.dev/gemma/docs/core/model_card_4) 为准。不要把「有效 2.3B」和磁盘上的 5B 文件当成同一个显存数字。

### 端侧推理栈（2026）

| 栈 | 2026 状态 | 适合 |
| --- | --- | --- |
| llama.cpp / GGUF | 仍是跨平台默认。Gemma 4 QAT、Muse GGUF、Qwen 小档都走这里 | 笔记本、消费 GPU、嵌入式 Linux |
| MLX | Apple Silicon 统一内存。WWDC 2026 可经 Foundation Models 的 `MLXLanguageModel` 接入 | Mac / 本机开发 |
| ExecuTorch | 官方称 1.0 约 2025-10。Muse 发 PTE 仓 | 手机 App、PyTorch 导出 |
| MNN | 阿里端侧推理库，Qwen 移动部署常用 | 安卓 / 端侧 Qwen |
| Apple Foundation Models | WWDC 2026 对第三方开放 `LanguageModel` 协议；系统模型、Core AI、MLX、PCC | iOS / macOS 应用 |
| Core AI / Core ML | WWDC 2026 的 Core AI 用 `.aimodel`；社区有 Gemma 4 E2B 转换仓，**非 Google 官方仓** | Apple NPU |
| Qualcomm QNN / AI Hub | Snapdragon NPU 的部署路径，Llama 3.2 发布时已点名 | 安卓 NPU |

MNN 相对 llama.cpp 的 2026 功能对等、延迟数字 **未核实**。Core AI 社区仓的 tok/s 是第三方自报，不写入上表。

### NPU 部署格式

| 格式 | 谁吃 | 备注 |
| --- | --- | --- |
| GGUF | llama.cpp、Ollama | 端侧最常见；优先 QAT 版 |
| Core ML / Core AI `.aimodel` | Apple | 官方转换链随 Xcode / Core AI 工具走 |
| ONNX | ONNX Runtime、部分 Windows / NPU | 通用中间格式，内核不一定认新注意力 |
| QNN / `.pte` | Qualcomm Hexagon、ExecuTorch | 手机生产路径；架构要有对应 delegate |
| MLX 权重 | Apple Silicon | 不是 GGUF；别混量化表 |

新注意力（Gated DeltaNet、MLA、MatFormer PLE）在 NPU 上经常没有核，会退回 CPU。上线前在真机打一条延迟。

## 多小算小

粗算权重：GB ≈ 参数量（十亿）× 每参字节。BF16=2，INT8/FP8=1，INT4≈0.5。再加 KV。全量 GQA 的 KV 公式见 [显存与 KV cache](../50-inference/memory-kv-cache.md)：

`KV 字节 ≈ 2 × 层数 × KV 头数 × 头维 × 序列长 × 2`

短上下文（2K–8K）时权重主导。128K 时小 Dense 的 KV 可能接近权重：Phi-4 就是例子，14B BF16 权重约 28 GB，128K KV 对照约 26.8 GB，而原生窗只有 16K。

| 档 | 2026 代表 | 权重显存粗算 | 注意 |
| --- | --- | --- | --- |
| 手机小于 4B | Gemma 4 E2B/E4B、Qwen3 0.6B–4B、Qwen3.5-0.8B、Phi-4-mini、SmolLM3、Llama 3.2 1B/3B | INT4 约 0.3–2.5 GB 权重；PLE 档按官方 2–3 GB 内存，不要按原始 8B 估 | 开思考会打爆电池和热。上下文先锁 4K–8K |
| 笔记本小于 15B | Phi-4 14B、Qwen3 8B/14B、Gemma 3 12B、gpt-oss-20b 的 MXFP4 | Phi-4 BF16 约 28 GB，INT4 约 7–8 GB；gpt-oss-20b 官方约 16 GB MXFP4 | 16K 的 Phi-4 不能接长合同。Llama 蒸馏要审协议 |
| 单张消费级 GPU 小于 35B | Muse Glimmer 30B、Gemma 4 31B / 26B MoE、Nemotron 3 Nano、OLMo 3 32B、Granite 4.1 30B | Glimmer 官方 Q4 目标语言模型低于 20 GB，连同 KV、视觉、DFlash 进 24/32 GB。Gemma 4 31B BF16 约 61 GB，QAT Q4 才能进 24 GB 卡。Nano BF16 约 63 GB，激活约 3.2B | 24 GB 卡默认 Q4/MXFP4，不要假设 BF16。Nano 总参按仓库面积备，算力按激活 |

24–48 GB 单卡的选型默认仍是 Qwen 稠密 8B–32B 或 Glimmer / Gemma 4，见 [选型指南](../00-overview/selection-guide.md)。不要上 2T。

## 小模型评测的特殊性

MMLU 对 4B 以下区分度差：题是四选一知识，小模型的失败模式是指令、工具、格式，不是「少背了两科」。旗舰已经饱和的卷，拿来给 1B 打分，只会看到「都低」，看不到谁能进 App。

更有用的尺子：IFEval / IFBench（格式约束）、工具调用（BFCL 一类）、端侧延迟和峰值内存、本机 RAG 命中后能不能按引用作答。HumanEval 仍可作代码地板，但不要外推到仓库 Agent。

思考开关：Qwen3 小档和 SmolLM3 都能 think。手机默认关；只给「这一问需要草稿纸」的入口打开。评测必须写是否开思考，否则 4B 会看起来像 14B。

## 和别人比

- 对旗舰 MoE：端侧比的是峰值内存和许可证，不是 HLE。Glimmer 30B 不是 K3 的替代品。
- 对 Phi vs Gemma：Phi 靠合成课本和 MIT；Gemma 靠 Gemini 教师、PLE/MatFormer，1–3n 用 Terms of Use，4 才 Apache。
- 对 Qwen：尺寸墙最全，中文和社区适配第一；3.8 Max 级权重不是端侧货。
- 对 Llama 3.2 vs Glimmer：3.2 1B/3B 是社区许可边车；Glimmer 是 2026 年 Meta 用 Apache 放的 30B Agent，不再姓 Llama。
- 对 Nemotron Nano：激活小、总参仍按 30B 级占盘；从 Llama 衍生的旧 Nano 要双许可，3 的 Nano 走 Nemotron Open Model License。

## 工程上怎么用

- 手机：Gemma 4 E 档或 Qwen3 0.6B–4B。先按官方内存，再在真机开 4K 窗打延迟。Gemma 3n 旧项目继续用 Terms of Use；新项目优先 Gemma 4 Apache。
- 笔记本助手：Phi-4 或 Qwen3 8B，INT4；要本机 Agent 再上 Glimmer Q4。
- 一张 24 GB 卡：Glimmer Q4、Gemma 4 26B MoE、Qwen3-32B INT4、gpt-oss-20b。不要同时开 128K 和 BF16。
- 量化后跑自己的指令 / 工具抽检。Gemma 4 QAT 的「nearly identical」没有逐项 BF16 对照表。
- 评测不要只报 MMLU。把 IFEval、工具调用、端侧 tok/s、峰值 RSS 四项写进验收。

## 术语表

| 术语 | 白话 |
| --- | --- |
| 有效参数 | 加速器上真正常驻、每个 token 会算到的那一截 |
| PLE | 逐层嵌入放 CPU，省加速器内存 |
| MatFormer | 大模型里套能单独跑的小模型 |
| QAT | 训练时就模拟量化噪声 |
| GGUF | llama.cpp 的量化文件格式 |
| NPU | 手机上的神经网络加速器 |
| 蒸馏 | 让学生学教师的答题方式或软标签 |

## 来源

- [Textbooks Are All You Need / Phi-1](https://arxiv.org/abs/2306.11644)
- [Phi-2 博文（2023-12-12）](https://www.microsoft.com/en-us/research/blog/phi-2-the-surprising-power-of-small-language-models/)
- [Phi-3 Technical Report](https://arxiv.org/abs/2404.14219)
- [microsoft/phi-4](https://huggingface.co/microsoft/phi-4)
- [Gemma 1（2024-02-21）](https://blog.google/technology/developers/gemma-open-models/)
- [Introducing Gemma 3n（2025-06-26）](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- [Gemma 4（2026-04-02）](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Gemma 4 QAT](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/)
- [Introducing Qwen1.5](https://qwenlm.github.io/blog/qwen1.5/)
- [Qwen2.5](https://qwenlm.github.io/blog/qwen2.5/)
- [Qwen3](https://qwenlm.github.io/blog/qwen3/)
- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [Llama 3.2（2024-09-25）](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/)
- [SmolLM3（2025-07-08）](https://huggingface.co/blog/smollm3)
- [NVIDIA Nemotron 3](https://research.nvidia.com/labs/nemotron/Nemotron-3/)
- [Muse Glimmer](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)
- [Granite 4.1（2026-04-29）](https://research.ibm.com/blog/granite-4-1-ai-foundation-models)
- [WWDC 2026：把 LLM 接入 Foundation Models](https://developer.apple.com/videos/play/wwdc2026/339/)
- [量化与投机解码](../50-inference/quantization-speculative.md)
- [显存与 KV cache](../50-inference/memory-kv-cache.md)
- [其他：Phi / Nemotron / OLMo / gpt-oss](../20-lineages/others.md)
- [Gemma](../20-lineages/gemma.md)
- [Qwen](../20-lineages/qwen.md)
- [选型指南](../00-overview/selection-guide.md)
