# Gemma（Google）

Gemma 是 Gemini 技术下放到可下载小模型的产品线。路线不是「开源追最大」，而是「大模型蒸馏出能在一张卡或手机上跑的好模型」。2026 年许可改 Apache，尺寸上限仍刻意停在约 30B。

白话类比：像把总厨的菜谱收成家用烤箱菜单。菜单能做晚饭，不等于开放后厨全部库存和炉灶图纸。Gemma 4 才把许可证改成行业熟悉的 Apache。

```mermaid
timeline
    title Gemma 代际
    2024 : Gemma 1 自定义许可 : Gemma 2 蒸馏与交错注意力
    2025 : Gemma 3 多模态 128K : Gemma 3n 端侧 MatFormer
    2026 : Gemma 4 改 Apache 2.0
```

```mermaid
flowchart LR
    A["Gemini 教师"] --> B["蒸馏到 Gemma 学生"]
    B --> C["端侧 E2B E4B"]
    B --> D["单卡 26B MoE 与 31B 稠密"]
```

## Gemma 1：用自定义许可放出 Gemini 的小兄弟

2024-02-21 发 Gemma 1，2B 与 7B，预训练和指令权重都给。上下文按当时卡，约 8K 量级。

许可证是 Gemma 使用条款（Gemma Terms of Use；白话：Google 自己写的合同，不是 Apache 那种行业模板）。可以商用，但绑禁止用途政策，且限制要向下游传递。托管 API 在条款里常被当成分发。这和「改了代码就能随便转授权」不是一回事。

这一代解决的是：Google 不能只把 Gemini 放在自家 API 里。它要占住 Hugging Face 和 Kaggle 上的小模型槽，避免开发者默认只从 Llama / Mistral 起步。训练数据不公开。官方叙事是「基于 Gemini 的研究与技术」。

Google 选择这条路，是因为闭源 Gemini 已经扛前沿，开源侧只要足够好、足够便宜、能进设备。和 Meta 当时用 Llama 3.1 405B 冲击「开源即前沿」不是同一局。

## Gemma 2：交错注意力 + 知识蒸馏

2024-06-27 发 Gemma 2，先出 9B 与 27B；2B 随后补上。上下文 8K。

这一代解决 Gemma 1 质量不够、推理效率一般。两处改动是后续所有 Gemma 的底：

- **局部 / 全局交错注意力**：一层只看滑动窗口（局部，约 4K），下一层看全文（全局，约 8K）。比全程全量注意力省，又比全程窗口更不怕丢掉远处信息。
- **知识蒸馏**（knowledge distillation；白话：让小模型学大模型的软标签，而不是只学标准答案）：2B / 9B 从更大教师学；27B 官方称从零训。

GQA 成为默认。27B 能在单张 H100 上跑满精度，这是 Google 刻意打的「单卡好模型」定位。许可仍是 Gemma Terms of Use。

蒸馏路线在这里定型：教师可以闭源，学生权重公开。质量来自教师的软标签，不来自把学生训到教师同尺寸。后面的 3n / 4 的 E 档都是同一逻辑的硬件版。

## Gemma 3：多模态、128K、1B 到 27B

2025-03-12 发 [Gemma 3](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-3/)。规格 1B / 4B / 12B / 27B。4B 及以上看图，1B 只文本。上下文：1B 为 32K，其余 128K。官方称覆盖 140+ 语言。视觉编码器基于 SigLIP，训练中冻结，多尺寸共用。

注意力继承 Gemma 2 的局部/全局交替，并加长窗口以撑 128K。官方产品句是：单卡或单 TPU 上最好的可下载模型。

这一代解决 Gemma 2 不会看图、8K 不够用。它仍不是「开源前沿总参」，27B 稠密对标的是同尺寸质量，不是 400B MoE。许可仍是 Gemma Terms of Use。

## Gemma 3n：端侧 MatFormer

Gemma 3n 预览后，完整版于 2025-06-26 放出。面向手机、笔记本、平板。

MatFormer（Matryoshka Transformer；白话：大模型里套着能单独跑的小模型，像套娃）是核心。E4B 里嵌着 E2B。有效参数约 2B / 4B，原始参数约 5B / 8B。加上逐层嵌入缓存等，官方称内存可落到约 2GB / 3GB 量级。输入含图、声、视频、文。

这一代解决「Gemma 3 的 4B 对手机仍偏重」。它把 Gemini Nano 那条端侧线，用可下载权重交给开发者。许可仍走 Gemma Terms of Use。

## Gemma 4：许可证改走 Apache，尺寸仍故意不大

2026-04-02 发 [Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)。官方当天四档：E2B、E4B、26B MoE、31B 稠密。模型卡后来列出 12B Unified。以 [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4) 为准：

| 档 | 参数 | 上下文 | 模态 |
| --- | --- | --- | --- |
| E2B | 有效 2.3B，含嵌入约 5.1B | 128K | 文 / 图 / 声 |
| E4B | 有效 4.5B，含嵌入约 8B | 128K | 文 / 图 / 声 |
| 12B Unified | 11.95B | 256K | 文 / 图 / 声 |
| 26B A4B MoE | 25.2B 总 / 3.8B 激活 | 256K | 文 / 图 |
| 31B Dense | 30.7B | 256K | 文 / 图 |

官方称与 Gemini 3 同源技术，面向推理和 Agent 工作流，Apache 2.0。这是 Gemma 族第一次用 OSI 常见许可。Gemma 1–3n 与附录里的 PaliGemma、ShieldGemma 等**不追溯改许可**，仍按 Gemma Terms of Use。

26B 激活仅 3.8B，打的是延迟；31B 稠密打的是质量和微调底子。官方 Arena 名次是厂商引用，独立协议复现标 **未核实**。

Gemma 没有改成「开源 2T 旗舰」。2026 年 Google 的前沿仍在 Gemini 闭源线。Gemma 4 解决的是开发者怨言：自定义条款难进企业法务。Apache 降低摩擦，不改变「小而强、可蒸馏」的产品角色。

和 Meta 2026 年把 Muse Spark 收进产品相反：Google 没有停止放 Gemma 权重，只是继续不放 Gemini。开源姿态变的是许可文本，不是「把旗舰开出来」。

截稿时未见 Gemma 5 官方规格，时间表 **未核实**。

## Gemma Terms of Use 和 Apache 2.0 差在哪

| | Gemma Terms of Use（1–3n） | Apache 2.0（Gemma 4） |
| --- | --- | --- |
| 商用 | 可以，但绑禁止用途 | 可以，按 Apache 通知与专利条款 |
| 再分发 | 限制要传给下游；托管常算分发 | 保留 NOTICE / 版权声明即可 |
| 衍生许可 | 不能当成「改成 MIT 就清掉原条款」 | 允许更常见的二次许可实践 |
| 法务熟悉度 | 要读 Google 文本 | 多数企业模板已有 |

不要对法务说「Gemma 都是开源」。要说具体名字和代际。

## 关键数字

| 版本 | 参数 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| Gemma 1 | 2B / 7B 稠密 | 约 8K | Gemma Terms of Use | 2024-02-21 | Gemini 同源小模型 |
| Gemma 2 | 2B / 9B / 27B 稠密 | 8K | Gemma Terms of Use | 2024-06-27 | 蒸馏；局部/全局交错注意力 |
| Gemma 3 | 1B–27B 稠密 | 32K 或 128K | Gemma Terms of Use | 2025-03-12 | 多模态；长上下文 |
| Gemma 3n | 有效 2B / 4B | 端侧卡面 | Gemma Terms of Use | 2025-06-26 完整版 | MatFormer 套娃 |
| Gemma 4 E2B / E4B | 有效 2.3B / 4.5B | 128K | Apache 2.0 | 2026-04-02 | 端侧多模态含音频 |
| Gemma 4 26B A4B | 25.2B / 3.8B | 256K | Apache 2.0 | 2026-04-02 | 首个 Gemma 开源 MoE |
| Gemma 4 31B | 30.7B 稠密 | 256K | Apache 2.0 | 2026-04-02 | 单卡质量档 |

## 和别人比

- 对 Llama：Llama 3.1 用 405B 冲击前沿；Gemma 始终把上限压在约 30B 级可本机运行。2026 年 Llama 前沿闭源，Gemma 4 反而把许可放松。
- 对 Mistral：Mistral 开过 675B MoE；Gemma 开的是蒸馏后的单卡模型。选型问题不同：要集群旗舰还是要笔记本 Agent。
- 对 Phi：两边都信「数据质量 / 教师质量 > 盲目堆参」。Phi 更靠合成课本；Gemma 更靠 Gemini 教师和端侧架构。
- 对 Qwen：Qwen 开源覆盖面从 0.5B 到万亿 MoE。Gemma 不走那条全家桶总参路线。

## 工程上怎么用

- 手机 / 树莓派 / Jetson：Gemma 3n 或 Gemma 4 E2B/E4B。有效参数不等于仓库里的总文件大小，按官方内存数字做预算。
- 单卡工作站 Agent：Gemma 4 26B MoE 看速度，31B 看微调。不要用 Gemma 去替 2T 级开源 MoE 做仓库级编码。
- 许可证：3.x 权重继续用 Terms of Use；新项目尽量从 Gemma 4 Apache 起，避免把旧条款带进产品。
- 多模态：Gemma 3 的 1B 无视觉；Gemma 4 的 26B/31B 官方卡未列音频。按档位接管道，不要假设全家都能听。
- 评测：官方 Arena 名次只能当水位。生产以自家文档、OCR、函数调用集为准。

## 来源

- [Gemma: introducing Google’s new open models（2024-02-21）](https://blog.google/technology/developers/gemma-open-models/)
- [Gemma 2 is now available（2024-06-27）](https://blog.google/innovation-and-ai/technology/developers-tools/google-gemma-2/)
- [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
- [Introducing Gemma 3（2025-03-12）](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-3/)
- [Introducing Gemma 3n: The developer guide（2025-06-26）](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- [Gemma 3n 模型概览](https://ai.google.dev/gemma/docs/gemma-3n)
- [Gemma 4（2026-04-02）](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [google/gemma-4-E4B](https://huggingface.co/google/gemma-4-E4B)
- [Gemma 4 Technical Report arXiv:2607.02770](https://arxiv.org/abs/2607.02770)
