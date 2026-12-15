# 注意力与长上下文：从全量 softmax 到 1M 默认

**一句话：** 长上下文的账单不在「模型有多大」，而在 KV cache 随长度线性膨胀、注意力随长度平方变贵；开源旗舰用分组、压缩、稀疏、线性状态把这条曲线压弯，2026 年 1M 成为开源默认规格。

**白话类比：** 全量注意力像每次回消息都把聊天记录从头读一遍。GQA 是几个人合看一本笔记。MLA 把笔记压成一张卡片。稀疏注意力只翻目录里标过的页。线性/状态空间则只更新一个「当前摘要」，不再把整本贴在桌上。

## 演进图

```mermaid
timeline
    title 开源注意力主线
    2017 : 全量 softmax 注意力
    2023 : GQA 成为开源标配
    2024 : DeepSeek MLA 压 KV
    2025 : DSA 与线性注意力混入
    2026 : CSA 加 HCA 与 1M 默认
```

```mermaid
flowchart LR
    A["8K 约 1GB"] --> B["128K 约 16GB"]
    B --> C["1M 约 128GB"]
```

上图是 **估算**，不是实测。粗算：KV 字节 ≈ 2 × 层数 × KV 头数 × 头维 × 序列长 × 每元素字节。Llama 3 级 8B、GQA、FP16、batch=1 时，8K 约 1GB、128K 约 16GB、1M 约 128GB，随长度线性涨。换 MLA / 稀疏 / 线性后，同一 1M 会低一个数量级。层数、KV 头、精度一变，数字就变，不要当采购单。

## 正文

### 全量 softmax：每次都看完全部过去

Transformer 的自注意力（self-attention）：当前 token 对过去每个 token 打分，softmax 后加权求和。复杂度约 O(n²)。生成时还要把每层的 Key、Value 存下来，这就是 KV cache（键值缓存，白话：为了不重复算过去，把笔记摊在显存里）。

做了什么：质量上限高，实现直。

为什么：短上下文时显存和算力都不是瓶颈。

带来什么：上下文一长，decode 被内存带宽卡住。这是 2024 年后所有长窗口工作的共同敌人。

### GQA：少存几本笔记

分组查询注意力（Grouped-Query Attention, GQA）：多个 Query 头共享同一组 Key/Value 头。Llama 3、Qwen3 稠密档、GLM-4.5 都用它。

做了什么：KV 头数从「等于 Q 头」降到 4 或 8。

为什么：MHA 的 KV 随头数线性涨；GQA 用很小的质量代价换显存。

带来什么：128K 变得可部署。但 1M 时，8B 级 GQA 的 KV 仍可到百 GB。只靠 GQA 撑不住 2026 年旗舰窗口。

### MLA：把 KV 压成潜向量

多头潜在注意力（Multi-head Latent Attention, MLA）：[DeepSeek-V2（2024-05-06）](https://github.com/deepseek-ai/DeepSeek-V2) 把 KV 低秩压进潜向量再缓存。官方称相对 DeepSeek 67B，KV 降 93.3%，最大生成吞吐 5.76×。V3、Kimi K2 沿用。

做了什么：cache 里不再存全量多头 KV，而存压缩潜状态，用时再展开。

为什么：decode 的瓶颈是搬 KV，不是算矩阵。

带来什么：128K 从「实验」变成 DeepSeek/Kimi 的日常。它仍随长度线性增长，只是斜率更小。1M 还要再砍一刀。

### 稀疏注意力：先查目录再精读

**DSA（DeepSeek Sparse Attention，深度求索稀疏注意力）。** [V3.2-Exp（2025-09-29）](https://www.deepseek.com/en/news/v3-2-exp/) 在 MLA 上加 lightning indexer：每个 query 只对 top-k 个历史 token 做核心注意力。HF 实现默认 `index_topk=2048`。[GLM-5](https://z.ai/blog/glm-5) 也接入 DSA。

**MSA（MiniMax Sparse Attention）。** [M3（2026-06-01）](https://www.minimax.io/blog/minimax-m3) 用块级稀疏打 1M。官方称相对 M2，1M 下 prefill 约 9×、decode 约 15×，每 token 算力约 1/20。**第三方按同协议复现未核实。**

**Gated DSA（门控 DeepSeek 稀疏注意力）。** [Hy4 preview](https://huggingface.co/tencent/Hy4-preview) 在 DSA 上加门控，并用 IndexCache 跨层复用稀疏索引。indexer top-k=2048。

做了什么：注意力从「全看」改成「先打分、再看一小撮」。

为什么：n=1M 时，即使用了 MLA，平方项仍贵。

带来什么：1M prefill 从「理论可跑」变成「API 默认开」。稀疏选错会丢远距离约束，长文档问答必须实测引用准确性。

### 线性注意力与状态空间：只更新摘要

**Gated DeltaNet（门控 Delta 网络）。** [Qwen3.5（2026-02-16）](https://qwen.ai/blog?id=qwen3.5) 用 3 层线性注意力 + 1 层门控全注意力循环。397B-A17B 的 HF 卡写：15 × (3 × Gated DeltaNet-MoE → 1 × Gated Attention-MoE)。线性层不存随 n 增长的 KV，只维护固定大小的状态。

**KDA（Kimi Delta Attention）。** [K3](https://www.kimi.com/blog/kimi-k3)：93 层里 69 层 KDA + 24 层门控 MLA。KDA 维护固定递归矩阵；MLA 层周期性恢复全局交互。另有 AttnRes（注意力残差）：一层可以选择看更早层的表示，不只看上一层。

**Mamba 混合。** [Hunyuan-TurboS 论文 arXiv:2505.15431](https://arxiv.org/abs/2505.15431)：560B 总 / 56B 激活，128 层（57 Mamba2 + 7 注意力 + 64 FFN），256K 上下文。这是大规模上线的 SSM–Transformer–MoE。TurboS **未开源权重**；开源侧对应的是后来的 Hy4（改走 Gated DSA，不再主打 Mamba）。

做了什么：把「历史」从列表改成固定状态。

为什么：1M 的 KV 列表再压缩也仍是列表。

带来什么：长 decode 的显存更可预测。代价是实现和前缀缓存都要同时管「状态」和「KV」，K3 的 Mooncake 适配就是在做这件事。

### DeepSeek V4：CSA + HCA

[V4 论文](https://arxiv.org/html/2606.19348) 用混合注意力替换 MLA：

- **CSA（Compressed Sparse Attention，压缩稀疏注意力）**：先把每 m 个 token 的 KV 压成一条，再对压缩条目做 DSA（top-k）。近端另留滑动窗口。Flash config 里可见压缩比 4 与滑动窗口 128。
- **HCA（Heavily Compressed Attention，重度压缩注意力）**：用更大的 m' 压缩后做稠密注意力，不做稀疏选择。config 里可见 128 这一档。

[Hugging Face transformers 文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4) 概括为：CSA 约 4× 压缩后再 top-k，HCA 约 128× 压缩后稠密，近端滑窗。官方称 1M 下 V4-Pro 相对 V3.2：单 token FLOPs 约 27%，KV 约 10%；Flash 约 10% FLOPs、7% KV。这是论文估算图，不是第三方测量。

### 1M 成为开源默认

2023 年开源常见 8K–32K。2024 年 128K 普及，1M 仍是闭源实验。2026 年截稿时，下列开源旗舰默认或官方支持 1M：DeepSeek-V4、Kimi K3、Hy4 preview、MiniMax M3、Qwen3.8 云（默认 1M）与 2.4T 开源档（262K 原生 / YaRN 扩到 1.01M；YaRN 即位置编码外推）、Llama 4 Maverick（1M）/ Scout（规格 10M）。Qwen3-2507 也宣布可开 1M。

规格窗口 ≠ 有效窗口。1M 塞进整本财报后，模型是否还找得到第 2 页的脚注，要按任务测。闭源侧同样把 1M 当门票，这里不展开。

## 关键数字表

| 机制 | 代表模型 | 对 KV / 算力的作用 | 窗口 |
| --- | --- | --- | --- |
| GQA | Llama 3、Qwen3、GLM-4.5 | KV 头数下降 | 32K–128K 常见 |
| MLA | DeepSeek-V2/V3、Kimi K2 | 官方称 V2 相对 67B KV -93.3% | 128K |
| DSA | V3.2-Exp、GLM-5 | indexer 选 top-k，默认 2048 | 长上下文实验到旗舰 |
| MSA | MiniMax M3 | 官方称 1M 下相对 M2 大幅加速 | 1M |
| Gated DSA | Hy4 preview | 门控 + IndexCache | 1M |
| Gated DeltaNet | Qwen3.5 / 3.8 系列 | 多数层无增长型 KV | 云上 1M |
| KDA + 门控 MLA | Kimi K3 | 固定状态 + 周期性全局 | 1M |
| CSA + HCA | DeepSeek-V4 | 官方称 1M KV 约 V3.2 的 10% | 1M |
| Mamba2 混合 | Hunyuan-TurboS | 线性复杂度，权重未开源 | 256K |

## 和别人比

- DeepSeek：压缩（MLA）→ 稀疏（DSA）→ 再压缩+稀疏（CSA/HCA），一条线走到底。
- Qwen / Kimi：把线性注意力做成主干，全量或 MLA 只当「每隔几层的全局刷新」。
- MiniMax / 混元 Hy4：坚持稀疏注意力打 1M，不走线性状态。
- Llama 4：窗口规格激进（Scout 10M），注意力仍偏传统 MoE Transformer，有效长度要自测。
- 闭源长窗口更早产品化；开源 2026 年在规格上已经对齐 1M，差距更多在「用满 1M 时是否还稳」。

## 工程上怎么用

- 128K 以内：GQA + 前缀缓存通常够。不要为了规格上的 1M 上 V4/K3。
- 合同/财报/全仓代码：选 1M 旗舰，并强制「引用原文」。窗口大不能替代检索。
- 部署要问推理引擎是否认 MLA / DSA / KDA / Gated DSA。不认就退回全量注意力，显存会爆。
- Prefill 和 decode 分集群（见效率篇的 Mooncake）。1M 请求不要和短聊天抢同一块 KV 池。
- 评测长上下文用「中间插入事实」类针，不用「模型声称支持 1M」。

## 来源

- [DeepSeek-V2 GitHub](https://github.com/deepseek-ai/DeepSeek-V2)
- [DeepSeek-V2 论文](https://arxiv.org/abs/2405.04434)
- [Introducing DeepSeek-V3.2-Exp（2025-09-29）](https://www.deepseek.com/en/news/v3-2-exp/)
- [DeepSeek-V3.2 论文 arXiv:2512.02556](https://arxiv.org/abs/2512.02556)
- [DeepSeek-V4 论文](https://arxiv.org/html/2606.19348)
- [transformers：DeepSeek-V4](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
- [Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5)
- [Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)
- [Kimi K3 论文](https://arxiv.org/html/2607.24653v1)
- [MiniMax M3 博客](https://www.minimax.io/blog/minimax-m3)
- [Hy4-preview 模型卡](https://huggingface.co/tencent/Hy4-preview)
- [Hunyuan-TurboS arXiv:2505.15431](https://arxiv.org/abs/2505.15431)
- [Llama 4 MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [GLM-5 博客](https://z.ai/blog/glm-5)
