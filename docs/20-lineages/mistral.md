# Mistral：模型规模、权重格式与授权范围

[Large 3](../30-model-cards/mistral-large-3.md) 与 [Large 4 NVFP4](../30-model-cards/mistral-large-4.md) 都需要从 `params.json` 读取文本配置。Large 4 引入跨层 KV 共享，容量估算应按共享组计数。NVFP4 是权重格式；该变体使用 Mistral Ecosystem Open-Weight License，不能沿用旧型号的授权判断。

```mermaid
timeline
    title Mistral 开源与双轨
    2023 : Mistral 7B 滑动窗口注意力 : Mixtral 8x7B 开源 MoE 可上线
    2024 : Mixtral 8x22B : Large 2 研究许可分叉
    2025 : Small 3 回到 Apache : Magistral 与 Devstral : Large 3 开源 675B
    2026 : Small 4 统一推理编码多模态 : Medium 3.5 开权重
```

```mermaid
flowchart LR
    A["Apache 小模型引流"] --> B["MRL 或 API 收企业"]
    B --> C["2025 起部分旗舰再开源"]
    C --> D["OCR 语音 机器人仍闭源"]
```

## Mistral 7B：用小稠密模型打品牌

2023-09-27 发 Mistral 7B，约 7.3B 稠密参数，Apache 2.0。当时用磁力链接发权重，姿态就是「先给、少废话」。

架构要点是分组查询注意力（Grouped-Query Attention，GQA；白话：多组查询共用一组键值，省 KV 缓存）和滑动窗口注意力（Sliding Window Attention，SWA；白话：每个 token 只看最近一段，长文按窗口滑）。原始上下文约 8K。

这一代解决的是「7B 档被 Llama 2 占住、开源小模型不够快」。它把 Mistral 从实验室名字变成可下载的默认 7B。训练数据不公开。

## Mixtral 8x7B：第一个能上线的开源 MoE

2023-12-11 发 Mixtral 8x7B。[官方博客](https://mistral.ai/news/mixtral-of-experts/)：总参 46.7B，激活 12.9B，上下文 32K，Apache 2.0。每 token 走 8 个专家里的 2 个。

混合专家（Mixture of Experts，MoE；白话：总参数很大，每次只算一部分）在论文里早就有。Mixtral 的贡献是工程可上线：质量打当时的 70B 稠密，速度接近 12.9B 级激活。私有化第一次可以按「激活量」而不是「总参」估账单。

它留下的问题是专家通信和显存仍按 46.7B 备，不是免费午餐。API 侧该端点后来退役，权重仍可下载。官方替换建议指向后来的 Small 4。

## Mixtral 8x22B：把 MoE 再放大一档

2024-04-17 发 Mixtral 8x22B。官方：141B 总 / 39B 激活，上下文 64K，Apache 2.0。带原生函数调用。

这一代解决 8x7B 知识密度不够、长文档和工具调用偏弱。它仍是「开源主场」。同期 Mistral 已经把更大、更赚钱的模型放到另一条许可上。

## Large 线：研究许可与闭源，才是双轨的另一半

Mistral Large 先走 API。Mistral Large 2 于 2024-07-24 放 123B 权重，上下文 128K。许可证是 Mistral Research License：研究与非商用可以改；商用自部署要买 Mistral Commercial License。

这就是双轨的定义，不是口号：

- Apache 档：7B、Mixtral、后来的 Small / Large 3 / Small 4，用来占开发者心智和云市场。
- MRL / 专有档：Large 2、早期 Medium、OCR、部分语音和机器人，用来卖平台、专有云和合同。

2025-01-30 的 Small 3 官方明确：通用模型回到 Apache 2.0，逐步离开 MRL；企业要的速度、领域、代码补全仍用商业模型补。

## Small 3、Medium 3、Magistral、Devstral：按任务拆产品

**Mistral Small 3**（2025-01-30）：24B 稠密，Apache 2.0。官方称延迟向、可对标当时 Llama 3.3 70B 的部分指标，且更快。预训练和指令权重都放。官方还写：这版不用 RL、不用合成数据，方便社区自己加推理。

后续 Small 3.1 / 3.2 在同一 24B 上补视觉和上下文，仍是 Apache。细节以当时模型卡为准。

**Mistral Medium 3**（2025-05-07）：企业主打档。官方强调相对 Claude Sonnet 3.7 约 90% 能力、价格低一个数量级，可在 4 卡以上自部署。**权重当时不公开**，走 API 与签约自托管。这是双轨里「收钱」的一侧。

**Magistral**（2025-06-10）：第一条推理模型线。Magistral Small 24B，Apache 2.0，可自部署；Magistral Medium 走企业 API。官方自报 AIME2024：Medium 73.6%，Small 70.7%。推理能力被单独产品化，而不是只藏在闭源 Large 里。

**Devstral**：编码 Agent 线。2025 年中的 Small 档走 Apache；2025-12-09 的 Devstral 2 为 123B Modified MIT，Devstral Small 2 为 24B Apache 2.0。同一能力，许可证按体量分叉。API 端点后来按官方表退役，权重仍可下载。

2025-12-02 的 [Mistral 3](https://mistral.ai/news/mistral-3/) 把双轨里「开源能开多大」上了一档：Mistral Large 3 为 41B 激活 / 675B 总参的细粒度 MoE，多模态，256K 上下文，**Apache 2.0**。同日 Ministral 3 出 3B / 8B / 14B，同样 Apache。开源引流不再只靠 24B。

## 2026：Small 4 合并三条线，Medium 也开权重

**Mistral Small 4**（2026-03-16）：官方第一篇把 Magistral 的推理、Devstral 的编码 Agent、Pixtral 的多模态收进一个 Small。[发布文](https://mistral.ai/news/mistral-small-4/) 写明：119B 总参，每 token 激活 6B（含嵌入和输出层计 8B），128 专家中激活 4 个，256K 上下文，Apache 2.0。用 `reasoning_effort` 在快答和深想之间切换。

这一代解决的是「用户要为聊天、推理、编码各部署一个模型」。最低硬件官方写 4×H100 或 1×B200，已经不是笔记本模型，名字里的 Small 指产品档，不指 7B。

**Mistral Medium 3.5**：Mistral 文档 changelog 写明开权重，Modified MIT。第三方版本表记 2026-04-28、128B 稠密、256K、多模态。本稿以 changelog 的许可证为准；精确参数以 [Hugging Face 卡](https://huggingface.co/mistralai) 当时条目为准，卡面数字若与第三方表冲突标 **未核实**。

2026 年仍闭源或限制许可的，是 OCR、部分语音商用、机器人导航等垂直产品。双轨没改成「全部 Apache」，改成「通用语言模型尽量开，垂直系统继续卖」。

原因很具体：Apache 小模型换来云市场、Hugging Face 下载和欧洲「开放」叙事；合同收入来自部署、定制和不愿开源的文档/语音/机器人栈。Large 3 开源并不取消这条账本，只是把「引流用的货」从 24B 抬到了 675B MoE。

## 关键数字

| 版本 | 参数 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| Mistral 7B | 约 7.3B 稠密 | 约 8K | Apache 2.0 | 2023-09-27 | GQA + 滑动窗口注意力 |
| Mixtral 8x7B | 46.7B / 12.9B | 32K | Apache 2.0 | 2023-12-11 | 首个可上线开源 MoE |
| Mixtral 8x22B | 141B / 39B | 64K | Apache 2.0 | 2024-04-17 | 原生函数调用 |
| Mistral Large 2 | 123B 稠密 | 128K | Mistral Research License | 2024-07-24 | 商用自部署需另购许可 |
| Mistral Small 3 | 24B 稠密 | 官方按当时卡 | Apache 2.0 | 2025-01-30 | 通用模型回到 Apache |
| Mistral Medium 3 | 未公开权重 | 128K | 专有 / API | 2025-05-07 | 企业价效档 |
| Magistral Small | 24B 稠密 | 按模型卡 | Apache 2.0 | 2025-06-10 | 开源推理 |
| [Mistral Large 3](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512) | 675B / 41B | 卡面 256K；params.json 294912 | Apache 2.0 | 2025-12-02 | 细粒度多模态 MoE |
| Devstral 2 | 123B | 按模型卡 | Modified MIT | 2025-12-09 | 编码 Agent |
| Devstral Small 2 | 24B 稠密 | 按模型卡 | Apache 2.0 | 2025-12-09 | 笔记本级编码 |
| Mistral Small 4 | 119B / 6B | 256K | Apache 2.0 | 2026-03-16 | 推理+编码+多模态合一 |
| Mistral Medium 3.5 | changelog 称开权重 | changelog 未在此核总参 | Modified MIT | 约 2026-04 | 原闭源 Medium 开回权重 |

## 和别人比

- 对 Llama：Mistral 早期就用真正的 Apache；Llama 一直是社区协议。2026 年 Meta 把前沿闭源，Mistral 反而把 Large 3 / Small 4 开在 Apache 上。
- 对 Gemma：两边都服务开发者生态。Gemma 走 Gemini 蒸馏小模型；Mistral 走自己训练的 MoE 与中型稠密。
- 对中国实验室：Large 3 的 675B-A41B 与 DeepSeek-V3 级 MoE 同一量级，但生态和中文数据不是同一赛道。
- 对 IBM Granite：Granite 卖合规证书和签名；Mistral 卖开放许可 + 欧洲云与专有云合同。
- 「开源」两字不够。同一周可以同时存在 Apache、Modified MIT、MRL、纯 API。

## 工程上怎么用

- 新集成看官方替换表：Mixtral API 已退役，新项目用 Small 4 或 Large 3，不要把 2023 的 endpoint 写进生产。
- 要最省法务：Small 4、Large 3、Ministral 3、Small 3 走 Apache 2.0。Devstral 2、Medium 3.5 是 Modified MIT，先读附加条款。
- Large 2 仍在网盘里不等于能商用自部署。MRL 卡住的是商业，不是技术。
- Small 4 的 6B 激活看起来像小模型，权重按 119B 备显存。4×H100 是官方下限，不是推荐笔记本。
- 垂直能力（OCR、部分 TTS 商用、机器人）默认按闭源采购，不要从 Hugging Face 找同名权重。

## 来源

- [Mixtral of experts（Mistral，2023-12-11）](https://mistral.ai/news/mixtral-of-experts/)
- [Mixtral 8x7B 文档](https://docs.mistral.ai/models/mixtral-8x7b-0-1)
- [Mixtral 8x22B（2024-04-17）](https://mistral.ai/news/mixtral-8x22b/)
- [Mistral Large 2 / Research License（2024-07-24）](https://mistral.ai/news/mistral-large-2407/)
- [Mistral Small 3（2025-01-30）](https://mistral.ai/news/mistral-small-3/)
- [Mistral Medium 3（2025-05-07）](https://mistral.ai/news/mistral-medium-3/)
- [Magistral（2025-06-10）](https://mistral.ai/news/magistral/)
- [Mistral 3 / Large 3（2025-12-02）](https://mistral.ai/news/mistral-3/)
- [Mistral Large 3 模型卡](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)
- [Mistral Small 4（2026-03-16）](https://mistral.ai/news/mistral-small-4/)
- [Mistral Docs changelog](https://docs.mistral.ai/resources/changelogs)
