# Llama（Meta）

Llama 把「可下载的前沿权重」做成 2023–2025 年的事实标准；2026 年 Meta 把旗舰收进闭源 Muse Spark，只放出蒸馏的 30B 小模型 Muse Glimmer。

白话类比：像把发动机图纸公开给修车厂用了三年，然后改口只卖整车，只公开一款小排量发动机的图纸。旧图纸还能用，大排量新发动机不再公开。

```mermaid
timeline
    title Llama 开源权重演进
    2023 : LLaMA 1 研究许可 : Llama 2 商用社区许可
    2024 : Llama 3 与 3.1 开出 405B : Llama 3.2 多模态与端侧 : Llama 3.3 蒸馏式 70B
    2025 : Llama 4 首个开源 MoE : Scout 与 Maverick 放权重 : Behemoth 预告未发
    2026 : Muse Spark 闭源上线 : Muse Glimmer 30B 开源 Apache 2.0 : Llama 5 时间表未核实
```

## LLaMA 1：先给研究、不给商用

2023-02-24，Meta 放出 LLaMA 1，规格约 7B / 13B / 33B / 65B，上下文 2K。

许可证是非商用研究许可，不是后来的社区协议。权重按申请分发，很快被泄漏，变成事实上的公开权重。

这一代解决的是「学术界拿不到接近 GPT-3 的可复现基座」。它没有对齐产品，也没有商用授权。工程上只能当论文基座，不能上生产。

## Llama 2：把许可改成能进产品

2023-07-18 发 Llama 2，规格 7B / 13B / 70B，上下文 4K。同时放出 Chat 对齐版。

这一代解决 LLaMA 1 的两个硬伤：不能商用、不会听话。许可证换成 Llama 2 Community License。月活超过 7 亿的公司要单独向 Meta 申请——条款对准 Google、Amazon 这类对手，中小团队通常碰不到。

架构仍是稠密 Transformer。上下文短，多语言和代码弱于后来的 3.x。但它让「可商用开源权重」第一次成为默认选项。大量 LoRA、量化包和私有化方案都从这里长出来。

## Llama 3 / 3.1：用规模把开源推到当时的前沿

Llama 3 于 2024-04-18 发布，8B / 70B，上下文 8K。官方称预训练约 15T token。分词器和数据都比 Llama 2 大一截。

Llama 3.1 于 2024-07-23 发布，补上 405B 稠密模型，上下文拉到 128K。8B / 70B 也一起升级。官方叙事是：开源权重可以跟当时的 GPT-4 级闭源打。

405B 解决的是「开源只有 70B、旗舰在闭源那边」。它证明开源可以做前沿，但推理太贵。单机私有化不现实，云上租也贵。生态随后把力气花在蒸馏、量化、投机解码上，而不是人人都跑 405B。

许可证仍是 Llama Community License，7 亿月活条款保留。从 3.1 起，用 Llama 输出训练别的模型并对外分发时，衍生模型名要以 `Llama` 开头，产品上要展示 Built with Llama。

## Llama 3.2 / 3.3：补多模态、端侧，再把 405B 压回 70B

Llama 3.2 于 2024-09-25 发布。两条线并行：

- 1B / 3B：端侧文本。
- 11B / 90B Vision：外挂视觉编码器的多模态。

这一代解决 3.1 只有文本、小模型不够端侧的问题。多模态许可对欧盟主体另有限制，落地前要读 [Llama 3.2 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE) 和 Acceptable Use Policy。

Llama 3.3 于 2024-12-06 发布，只出 70B Instruct，上下文 128K。官方和模型卡的说法是：后训练把 70B 推到接近 3.1 405B 的对话质量。GitHub 总表写 2024-12-04，以模型卡 2024-12-06 为准。

3.3 解决的是「405B 太贵、70B 不够聪明」。它是 Llama 3.x 的收尾：不再堆稠密总参，改打后训练效率。

## Llama 4：第一次开源 MoE，也是开源旗舰的终点

2025-04-05，Meta 发 [Llama 4 herd](https://ai.meta.com/blog/Llama-4-multimodal-intelligence/)。这是 Llama 第一次用混合专家（Mixture of Experts，MoE；白话：每次只叫醒一部分专家，显存按总参、算力按激活）。

官方规格：

| 成员 | 激活 / 总参 | 专家 | 上下文 | 权重 |
| --- | --- | --- | --- | --- |
| Scout | 17B / 109B | 16 | 官方称 10M | 已发 |
| Maverick | 17B / 400B | 128 路由 + 共享专家 | 1M | 已发 |
| Behemoth | 288B / 约 2T | 16 | 未公布 | 预告时仍在训练，截至 2026-09 未发 |

Scout 和 Maverick 是原生多模态：早期融合（early fusion；白话：图和文从一开始进同一骨干），不是 3.2 那种后挂视觉头。长上下文用 iRoPE：部分层去掉位置编码，推理时再做注意力温度缩放。官方称 Scout 预训练与后训练先按 256K 做，再扩到 10M。10M 是规格，真实有效上下文要按任务测，第三方系统复现标 **未核实**。

预训练量与 GPU 小时写在 [GitHub MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)：Scout 约 40T / 5.0M H100 小时，Maverick 约 22T / 2.38M。官方 32K GPU 是 Behemoth 教师的集群规模，不是 Scout / Maverick 的。

Behemoth 只当教师。Scout / Maverick 用它做共蒸馏。Meta 当时仍说「开放推动创新」。权重许可是 [Llama 4 Community License](https://www.llama.com/llama4/license/)，生效日 2025-04-05。7 亿月活按**发布日当月**计，之后涨过 7 亿不回溯。衍生模型命名、Built with Llama、Notice 文件仍在。多模态对欧盟主体的授权收得更紧，法务要单独看 Use Policy。

这一代解决 3.x 的三个问题：稠密旗舰太贵、没有原生多模态、128K 不够长文档。它留下两个洞：Behemoth 权重不公开；社区对评测口径有过质疑，独立复现与官方榜不完全同协议。

## 2026：前沿转到 Muse Spark，Llama 5 没有官方表

2026-04-08，Meta Superintelligence Labs 发 [Muse Spark](https://ai.meta.com/blog/introducing-muse-spark-msl/)。官方定位：原生多模态推理模型，工具调用、视觉思维链、多 Agent 编排。入口是 Meta AI 产品与少量 API 预览，**不放前沿权重**。

这不是「Llama 仓库被删」。Llama 4 权重仍可申请下载。变的是：算力和下一代研究转到闭源 Muse。Llama 不再被官方当成「开源即前沿」的旗舰。

Llama 5 的发布时间、规格、许可证，外部预测多、官方少，**未核实**。有报道把内部代号 Avocado 说成 Llama 5 或 Muse 前身，Meta 没有公开对应关系，不当作事实。

2026-08，Meta 放出 [Muse Glimmer 30B](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)：从 Muse Spark 蒸馏的多模态 Agent 模型，官方约 29.6B **含** 约 1.8B 视觉编码器，上下文 131,072+，[Apache 2.0](https://huggingface.co/meta-models/Muse-Glimmer-30B)。官方给了 BF16、GGUF 4-bit、ExecuTorch 构建和投机解码草稿头，目标是 24–32GB 显存本地跑。这是 Meta 第一次用 Apache 2.0 而不是社区协议放权重，也是第一次不带「Llama」名字。

所以 2026 年的姿态是「旗舰闭源、小模型开源」，不是「彻底不开源」。Spark 本体的开源权重截至 2026-09-16 没有官方模型卡，标 **未核实**。

```mermaid
flowchart LR
    A["Llama 1到3 开源追前沿"] --> B["Llama 4 开源 MoE 终点"]
    B --> C["Muse Spark 闭源旗舰"]
    C --> D["Muse Glimmer 30B 蒸馏开源"]
    C --> E["Llama 5 官方时间表未核实"]
```

对生态的影响是结构性的，不是一次版本号停更：

- 2023–2024 的默认基座是 Llama。微调教程、量化格式、评测脚手架都围着它转。
- 2025 年 Llama 4 没有保住「开源最强」口碑，中国实验室的 MoE 在编码和性价比上把话语权拿走。
- 2026 年新项目若还把 Llama 当「明年会自动有更强开源旗舰」，会选错底座。存量系统可以继续用 3.3 / 4；新底座要按许可证和是否还迭代来选。

## 关键数字

| 版本 | 参数 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| LLaMA 1 | 7B / 13B / 33B / 65B 稠密 | 2K | 非商用研究许可 | 2023-02-24 | 研究基座，无商用 |
| Llama 2 | 7B / 13B / 70B 稠密 | 4K | Llama 2 Community License | 2023-07-18 | 可商用；7 亿月活条款登场 |
| Llama 3 | 8B / 70B 稠密 | 8K | Llama 3 Community License | 2024-04-18 | 约 15T token；分词升级 |
| Llama 3.1 | 8B / 70B / 405B 稠密 | 128K | Llama 3.1 Community License | 2024-07-23 | 开源稠密旗舰；衍生模型冠名 |
| Llama 3.2 | 1B / 3B 文本；11B / 90B Vision | 128K | Llama 3.2 Community License | 2024-09-25 | 端侧 + 外挂视觉 |
| Llama 3.3 | 70B 稠密 | 128K | Llama 3.3 Community License | 2024-12-06 | 后训练逼近 405B 档 |
| Llama 4 Scout | 17B 激活 / 109B 总 | 官方称 10M | Llama 4 Community License | 2025-04-05 | 首个开源 MoE；原生多模态；iRoPE |
| Llama 4 Maverick | 17B 激活 / 400B 总 | 1M | Llama 4 Community License | 2025-04-05 | 128 专家 + 共享专家 |
| Llama 4 Behemoth | 288B 激活 / 约 2T 总 | 未公布 | 无公开权重 | 2025-04-05 预告 | 教师模型，截至 2026-09 未发 |
| Muse Spark | 未公布 | 未公布 | 闭源产品 / API | 2026-04-08 | 前沿离开开源线 |
| Muse Glimmer | 约 29.6B，含约 1.8B 视觉编码器 | 131,072+ | Apache 2.0 | 2026-08 | Spark 蒸馏；本地 Agent；无 Llama 冠名 |

## 和别人比

- 对 Mistral：Llama 用社区协议绑归因和月活门槛；Mistral 的 7B / Mixtral / Large 3 / Small 4 走 Apache 2.0，法务更省事。
- 对 Gemma：两边都是「大实验室蒸馏给社区」。Gemma 4 改 Apache 2.0；Llama 4 仍是社区协议，且 2026 前沿闭源。
- 对中国开源 MoE：Llama 4 之后，DeepSeek / Qwen / Kimi 在总参、激活比和编码性价比上更常被拿来当新底座。
- 对 gpt-oss：OpenAI 2025-08 用 Apache 2.0 放了 120B / 20B，没有 7 亿月活条款；它不是持续谱系，是一次性开源姿态。
- Llama 不是 OSI 意义上的开源。限制看「你是谁」，不看「你改了什么代码」。

## 工程上怎么用

- 存量 Llama 3.3 70B 仍适合英文对话和中等编码；不要等 Llama 5 来替换它。
- 新项目要可商用、少法务摩擦：优先 Apache / MIT 的 Qwen、DeepSeek、Mistral、Gemma 4，而不是默认 Llama 4。
- 必须用 Llama 4 时：Scout 看长上下文和单卡；Maverick 看质量。10M 规格不要直接写进 SLA。
- 许可证清单：7 亿月活、Built with Llama、衍生模型冠名、欧盟多模态、Acceptable Use Policy。金融对外产品先让法务过一遍。
- 不要把 Muse Spark 当可私有化基座。它是 Meta 产品模型。能私有化的是 Muse Glimmer 30B：Apache 2.0、单卡 24–32GB 可跑，适合端侧或专有云第一层，不适合当旗舰。

## 来源

- [The Llama 4 herd（Meta，2025-04-05）](https://ai.meta.com/blog/Llama-4-multimodal-intelligence/)
- [Llama 4 Community License](https://www.llama.com/llama4/license/)
- [llama-models MODEL_CARD.md](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [meta-llama/llama-models 版本表](https://github.com/meta-llama/llama-models)
- [Llama 4 Scout 模型卡（Hugging Face）](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E)
- [Llama 3.3 70B Instruct 模型卡](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)
- [Llama FAQs（冠名与 Built with Llama）](https://developer.meta.com/ai/faq/)
- [Introducing Muse Spark（Meta，2026-04-08）](https://ai.meta.com/blog/introducing-muse-spark-msl/)
- [Introducing Muse Spark（about.fb.com）](https://about.fb.com/news/2026/04/introducing-muse-spark-meta-superintelligence-labs/)
- [Introducing Muse Glimmer（Meta AI Research，2026-08）](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)
- [meta-models/Muse-Glimmer-30B 模型卡（Hugging Face）](https://huggingface.co/meta-models/Muse-Glimmer-30B)
