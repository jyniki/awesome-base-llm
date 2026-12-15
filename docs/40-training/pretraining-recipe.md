# 预训练配方

**一句话：** 预训练把世界知识装进权重；2025–2026 年各家仍在堆 token，但公开配方差很大：多数只报总量，能核到数据配比的几乎只有 OLMo 3。

**白话类比：** 预训练像把整座图书馆按课程读完。先读短文打底，再加数学和代码加餐，最后拿长卷做阅读耐力，再把学习速度慢慢降下来。

总览见 [训练范式](../10-routes/training-paradigm.md)。RL 算法见 [后训练流水线](./post-training-pipeline.md)。

## 演进图

```mermaid
flowchart LR
    A["数据清洗与配比"] --> B["短上下文主体训练"]
    B --> C["知识密集续训"]
    C --> D["上下文分阶段扩展"]
    D --> E["学习率退火"]
```

## 逐模型对照

词表一律取各卡 `config.json` 的 `vocab_size`，与 [30 模型卡](../30-model-cards/README.md) 一致。拿不到的格写「未核实」。V3 的 14.8T 不在这 18 个权重里，只作 DeepSeek 案例对照。

| 模型 | 预训练 token | 数据配比 / 课程 | 词表 | 上下文扩展路径 | 训练精度 |
| --- | --- | --- | --- | --- | --- |
| [OLMo 3 32B](../30-model-cards/olmo-3-32b.md) | 官方 5.50T | Stage1 Dolma 3 Mix 覆盖预算 94.83%+；Stage2 两份 100B mid-training；Stage3 100B 长上下文。Mix 主体 Common Crawl，代码与数学占比高于早期 Dolma。精确百分比未在模型卡列出 | 100278 | YaRN 从 8192 到 65536 | BF16 |
| [DeepSeek-V4-Flash](../30-model-cards/deepseek-v4-flash.md) | 官方 32T | 在 V3 语料上加强代码、数学、长文档、多语言；中训练加入 agent 轨迹。精确配比未核实 | 129280 | 4K → 16K → 64K → 1M；前 1T 稠密注意，64K 起上稀疏 | 混合：FP8 计算，专家走 FP4 QAT |
| [DeepSeek-V4-Pro](../30-model-cards/deepseek-v4-pro.md) | 官方 33T | 同 Flash，总量多 1T | 129280 | 同 Flash；稠密注意阶段更长 | 同上 |
| [Gemma 4 26B-A4B](../30-model-cards/gemma-4-26b-a4b.md) | 未核实 | 网页、代码、数学、图像；截止约 2025-01。配比未核实 | 262144 | 原生 262144；训练分阶段未核实 | BF16 权重；训练精度未核实。预训练硬件官方 Table 2：TPUv6e 6144 芯 |
| [Gemma 4 31B](../30-model-cards/gemma-4-31b.md) | 未核实 | 同上 | 262144 | 同上 | 同上；Table 2：TPUv6e 10240 芯 |
| [Llama 4 Maverick](../30-model-cards/llama-4-maverick.md) | 官方约 22T 多模态 | 公开网页、授权数据、Meta 产品数据。配比未核实 | 202048 | 官方称先按 256K 预训练与后训练，再扩到 1M | 权重 BF16；Behemoth 教师官方写 FP8，Maverick 本身未核实 |
| [Llama 4 Scout](../30-model-cards/llama-4-scout.md) | 官方约 40T 多模态 | 同 herd | 202048 | 先 256K，再扩到规格 10M | 同上 |
| [Muse Glimmer 30B](../30-model-cards/muse-glimmer-30b.md) | 未核实 | 官方：用 Muse Spark 输出做 logit 蒸馏，数据配比接近教师 | 202048 | 卡面 131072 | BF16 权重；训练精度未核实 |
| [Phi-4](../30-model-cards/phi-4.md) | 官方 9.8T | 过滤网页 + 教科书式合成 + 购入教材问答；多语言约 8% | 100352 | 16384 | 训练精度未核实。HF 卡：1920 张 H100-80G × 21 天，估算约 0.97M GPU 小时 |
| [MiniMax-M3](../30-model-cards/minimax-m3.md) | 未核实 | 官方：第一步就做文本/图像/视频混合。MSA 论文里 3T 是 109B 消融，不是 M3 旗舰总量 | 200064 | 原生 1M；训练路径未核实 | BF16 权重；训练精度未核实 |
| [Mistral Large 3](../30-model-cards/mistral-large-3.md) | 未核实 | 未核实 | 131072 | YaRN `8192×36`，`params.json` 294912；卡面写 256K | 本仓 FP8 权重；训练精度未核实。官方称从零训于 3000 张 H200 |
| [Kimi-K3](../30-model-cards/kimi-k3.md) | 未核实 | 网页、代码、数学、知识，加视觉语料。总量官方未给。K2 是 15.5T，不能外推到 K3 | 163840 | 8K → 64K，冷却期 256K → 1M | 专家 MXFP4 QAT 从 SFT 起；预训练精度未核实。优化器官方 Per-Head Muon |
| [Nemotron 3 Nano](../30-model-cards/nemotron-3-nano.md) | 官方 25T | Phase1 23.5T 多样；Phase2 1.5T 提高质量与 STEM；长上下文再 121B | 131072 | 主训练序列 8192，随后扩到 1M | BF16 |
| [gpt-oss-120b](../30-model-cards/gpt-oss-120b.md) | 未核实（官方只写 trillions） | 未核实 | 201088 | YaRN 从 4096 到 131072 | MXFP4 是专家权重后训练量化，不是预训练精度。官方 H100，全流程 2.1M GPU 小时 |
| [Qwen3.5-397B-A17B](../30-model-cards/qwen3.5-397b-a17b.md) | 未核实 | 原生多模态交错。Qwen3 家族公开 36T 三阶段，不能直接记到 3.5 | 248320 | 原生 262144，YaRN 到 1,010,000 | BF16 权重；训练精度未核实 |
| [Qwen3.8-2.4T-A95B](../30-model-cards/qwen3.8-2.4t-a95b.md) | 未核实 | 未核实 | 248320 | 同上；本仓 `rope_type=default`，YaRN 要推理时覆盖 | 同上 |
| [Hy4-preview](../30-model-cards/hy4-preview.md) | 未核实 | 未核实 | 120832 | 原生 1M；训练路径未核实 | BF16 权重；训练精度未核实 |
| [GLM-5.3](../30-model-cards/glm-5.3.md) | 基座官方 28.5T | 先约 27T 打底，偏代码与推理；中训练再拉长上下文。5.3 未单列新预训练 | 154880 | 32K 1T → 128K 500B → 200K 50B；5.3 规格 1M | 本仓 FP8 权重；训练精度未核实 |

## 案例 1：DeepSeek

V3 不在 18 卡里，但是至今最完整的公开账本。[DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) 官方称：14.8T token，4K 主体，再 YaRN 两段扩到 32K 和 128K；AdamW；细粒度 FP8；全程 2.788M H800 小时。学习率是 warmup-stable-decay：2K 步升到 `2.2e-4`，10T 内恒定，再余弦降到 `2.2e-5`，最后 500B 再降一档。

V4 换配方。[DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348) 官方：Flash 32T、Pro 33T；主体 Muon，嵌入、预测头、RMSNorm 仍 AdamW；序列 4K → 16K → 64K → 1M。前 1T 用稠密注意热身，64K 起上 CSA/HCA。MTP 损失权重大部分时间 0.3，进入衰减后改 0.1。训练走 FP8 框架，专家再做 FP4 量化感知训练。GPU 小时未给。

[训练范式](../10-routes/training-paradigm.md) 现已按 Flash 32T、Pro 33T 写。

## 案例 2：Qwen3.x

[Qwen3 博客](https://qwenlm.github.io/blog/qwen3/) 与 [Qwen3 技术报告](https://arxiv.org/abs/2505.09388) 官方：约 36T，覆盖 119 种语言。Qwen2.5 是 18T。三阶段：

1. S1：超过 30T，上下文 4K，打语言和常识。
2. S2：再约 5T，提高 STEM、代码、推理占比；用 Qwen2.5-Math / Coder 造合成数据。
3. 长上下文：数千亿 token，序列 32768；其中 75% 在 16K–32K，25% 在 4K–16K。

18 个模型里的是 3.5 与 3.8。两张卡都没写自己的预训练 token。3.5 是原生视觉—语言交错；3.8 开源卡是纯文本。不要把 36T 填进这两行。词表都是 248320。长上下文靠 YaRN 从 262144 扩到 1,010,000，见 [Qwen3.5 模型卡](../30-model-cards/qwen3.5-397b-a17b.md)。

## 案例 3：OLMo 3

这是 18 家里唯一把数据、代码、中间 checkpoint 一起放出来的。

[OLMo 3 32B 模型卡](https://huggingface.co/allenai/Olmo-3-1125-32B) 官方：32B 训 5.50T；同族 7B 训 5.93T。不要混。

[Olmo 3 博客](https://allenai.org/blog/olmo3) 官方：Dolma 3 底库约 9.3T；抽成 Dolma 3 Mix 约 5.9T–6T。Mix 主体 Common Crawl，代码与数学占比高于早期 Dolma。[数据集卡](https://huggingface.co/datasets/allenai/dolma3_mix-5.5T-1125) 也写约 6T。32B 实际吃掉 5.50T，覆盖预算 94.83%+。

三阶段：

| 阶段 | 数据 | token | 作用 |
| --- | --- | --- | --- |
| Stage1 | `dolma3_mix-5.5T-1125` | 5.50T | 广覆盖 |
| Stage2 | `dolma3_dolmino_mix-100B-1125`，两份 ingredient 各 100B | 200B | 网页、代码、数学/问答/思考/指令/PDF |
| Stage3 | `dolma3_longmino_mix-100B-1125` | 100B | 中训练数据加长 PDF |

32B 在 100B mix 上训两个版本，合并后再跑长上下文；终稿再合并 4 个 checkpoint。权重与代码 Apache 2.0；Dolma 3 主体是 ODC-By。

谱系 [其他](../20-lineages/others.md) 现已把 32B 记成 5.50T，Mix 约 5.9T–6T 只当数据池。

## 和别人比

- DeepSeek 把 FP8、上下文路径、MTP 权重写成可核对的超参；V4 仍不报 GPU 小时。
- Qwen 把 36T 三阶段写进 Qwen3 报告；3.5 / 3.8 只继承词表和 YaRN 路径，总量未核实。
- OLMo 能复现数据课程。别家最多报「网页+代码+数学」。
- Llama 4 报 token 和 GPU 小时，不报配比；10M 是 Scout 规格，有效长度未核实。
- K3 写上下文课程和优化器，故意不报 token。

## 工程上怎么用

- 对账先看 `vocab_size` 和原生上下文，不要用营销口径的「开源 128K」。
- 要复现训练，目前只有 OLMo 3 加 Dolma 3 这条路可走。
- YaRN 是推理期外推。Qwen3.8 本仓没写入 YaRN 字段，扩到 1.01M 要自己覆盖 `rope_parameters`。
- gpt-oss 的 MXFP4 不要写成预训练精度。
- MiniMax MSA 论文的 3T 是 109B 实验，不要写进 M3 行。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 词元 | token | 模型读写的最小碎片，不一定是一个汉字 |
| 轮次 | epoch | 把同一批数据完整看一遍 |
| 退火 | annealing | 训练末期把学习率降下来，让权重稳住 |
| 课程学习 | curriculum learning | 先易后难，或先短后长 |
| 中训练 | mid-training | 主体预训练之后、指令微调之前的加料阶段 |
| YaRN | Yet another RoPE extensioN | 改位置编码的缩放，让模型看更长的句子 |
| ABF | Adjusted Base Frequency | 把 RoPE 基数调大，另一种拉长窗口的办法 |
| 填充中间 | Fill-in-Middle, FIM | 给前后文，让模型补中间，代码预训练常用 |
| 量化感知训练 | Quantization-Aware Training, QAT | 训练时假装低精度，让权重量化后别崩 |

## 来源

- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)
- [Qwen3 博客](https://qwenlm.github.io/blog/qwen3/)
- [Qwen3 技术报告](https://arxiv.org/abs/2505.09388)
- [OLMo 3 32B 模型卡](https://huggingface.co/allenai/Olmo-3-1125-32B)
- [Olmo 3 博客](https://allenai.org/blog/olmo3)
- [Dolma 3 Mix](https://huggingface.co/datasets/allenai/dolma3_mix-5.5T-1125)
- [Llama 4 GitHub 模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Llama 4 herd 博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [Nemotron 3 Nano 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
- [Nemotron 3 Nano 预训练文档](https://docs.nvidia.com/nemotron/latest/nemotron/nano3/pretrain.html)
- [GLM-5 论文](https://arxiv.org/abs/2602.15763)
- [Phi-4 模型卡](https://huggingface.co/microsoft/phi-4)
- [Kimi K3 论文](https://arxiv.org/abs/2607.24653)
- [Gemma 4 技术报告](https://arxiv.org/abs/2607.02770)
- [Mistral 3 / Large 3 博客](https://mistral.ai/news/mistral-3/)
- [gpt-oss-120b 模型卡](https://huggingface.co/openai/gpt-oss-120b)
- [MiniMax Sparse Attention 论文](https://arxiv.org/abs/2606.13392)
- [Muse Glimmer 博客](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)
