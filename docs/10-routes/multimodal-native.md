# 多模态原生：从外挂视觉编码器到早期融合

**一句话：** 开源视觉能力从「语言模型旁边挂一个看图插件」变成「预训练第 0 步就把图/视频和文本编在一起」；会看图已是门票，差异在 GUI 操作、图表接地和是否真能听/说。

**白话类比：** 外挂编码器像给盲人配翻译：图先被说成一串外语向量，再塞进只会中文的模型。原生多模态像从小双语：图和字在同一套课表里学，对齐不必每次现教。

## 演进图

```mermaid
timeline
    title 开源多模态主线
    2023 : LLaVA 外挂视觉编码器
    2025 : Llama 4 早期融合
    2026-01 : Kimi K2.5 MoonViT
    2026-02 : Qwen3.5 原生多模态
    2026-06 : MiniMax M3 图与视频
```

```mermaid
flowchart LR
    A["图像或视频"] --> B["视觉编码器"]
    B --> C["投影层对齐"]
    C --> D["语言模型骨干"]
    D --> E["文本输出"]
```

外挂路线停在 C 之后才开始「像语言一样训」。原生路线从预训练就把 A–D 放进同一损失。

## 正文

### LLaVA 式外挂：先有语言模型，再接线

LLaVA（Large Language and Vision Assistant，大型语言视觉助手）：冻结或轻训一个 CLIP/SigLIP 视觉编码器，用 MLP 投影到 LLM 词嵌入空间，再在视觉指令数据上微调。2023–2024 开源 VLM 的默认做法。Qwen-VL、早期 InternVL、大量「某 LLM + ViT」复刻都走这条路。

做了什么：几个亿参数的视觉塔 + 已有 LLM，就能做看图问答。

为什么：训一个新 LLM 太贵；接线便宜。

带来什么：日常 caption、OCR 雏形可用。图和文的语义空间是后对齐的，复杂图表、GUI 截图、细粒度文字容易「看见但说不准」。视频往往再打补丁，不是同一套权重。

### Gemma 3：小模型上的成熟外挂

[Gemma 3（2025-03-12）](https://developers.googleblog.com/introducing-gemma3/)：4B/12B/27B 看图，1B 纯文本。技术报告：共享约 417M 的 SigLIP 编码器，训练中冻结；图归一化到 896×896，每图 256 token；上下文 128K。许可证 [Gemma Terms of Use](https://ai.google.dev/gemma/terms)，不是 Apache。

做了什么：把 LLaVA 式接线做成可端侧部署的产品级小模型。

为什么：27B 可在单卡做图表问答，不必上 MoE 旗舰。

带来什么：专有云看图的合理默认。不是 omni：不生成图像，也不把语音当一等公民。

### Llama 4：早期融合写成开源旗舰叙事

[Llama 4（2025-04-05）](https://ai.meta.com/blog/Llama-4-multimodal-intelligence/) 模型卡：早期融合（early fusion）的原生多模态 MoE。输入文本+图像，输出文本。Scout 最多约 5 张图（开发者文档）。知识截止 2024-08。许可证 Llama 4 Community License。

做了什么：Meta 把「从训练开始就混模态」做成开源旗舰卖点。

为什么：后接视觉塔解决不了「视觉 token 与文本 token 不在同一课表」。

带来什么：开源侧「会看图」不再稀缺。Llama 4 **没有**把语音/视频小时级做成同等公民。Behemoth 教师未放权重。Meta 此后开源节奏放慢，前沿转向闭源 Muse，这里不展开。

### Qwen3.5：原生视觉语言 + 线性注意力骨干

[Qwen3.5（2026-02-16）](https://qwen.ai/blog?id=qwen3.5) 开源 397B-A17B，官方称原生视觉语言模型，早期文本–视觉融合，数据含图/视频/STEM。处理文本、图像、视频，生成文本。语言/方言从 119 扩到 201。Apache 2.0。云上 Plus 对应该档，默认 1M。后续 122B-A10B、35B-A3B、27B 等同系列。

做了什么：把原生多模态和 Gated DeltaNet 效率栈绑在同一套开源权重。

为什么：Qwen-VL 外挂系列已碰到「再接一层也补不齐 GUI/视频」的墙。

带来什么：开源覆盖面第一的多模态底座。3.8-Max 开源 2.4T-A95B 继续这条架构，但[开源模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) 标成文本生成（`text-generation`），并写明纯文本、不支持多模态输入；视觉留在云版。旗舰许可换成 Qwen3.8-Max License。

Qwen2.5-Omni 曾把语音做进开源；3.5 公开材料强调图/视频入、文本出。开源「听/说一体」没有与 3.5 旗舰同步升级成默认，**未核实是否有同等 omni 权重**。

### Kimi：MoonViT → MoonViT-V2

[K2.5（约 2026-01-27）](https://github.com/moonshotai/Kimi-K2.5)：在 K2-Base 上对约 15T 图文混合 token 继续预训练。视觉塔 MoonViT-3D，约 400M，从 SigLIP-SO-400M 初始化，NaViT 式变分辨率打包；视频 4 帧一组、参数与图像共享。上下文 256K。许可证 [Modified MIT](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/LICENSE)。

[K3](https://www.kimi.com/blog/kimi-k3)：视觉塔改名 MoonViT-V2，约 401M，**从零用 next-token prediction 训**，不再靠 SigLIP 初始化。官方称这样梯度更稳，且不输对比学习起点。像素 shuffle 4× 降 token，官方称可承受最高约 3584² 输入并放进 1M 上下文。

做了什么：视觉从「插件」变成与 2.8T MoE 一起做 next-token 的主干课。

为什么：接预训练 ViT 时，联合优化易炸；GUI 和细文字更需要像素级语言损失，而不是 CLIP 的全局语义。

带来什么：长文档里的截图、设计稿、视频帧可以和代码/工具调用放在同一窗口。这是开源 GUI Agent 的底座条件，不是完成条件。

### MiniMax M3：图+视频+1M+编码，捆成一个开源包

[M3（2026-06-01）](https://www.minimax.io/blog/minimax-m3)：~428B-A23B，官方称第 0 步混合模态训练，图像与视频输入，并可操作桌面。许可证 [MiniMax Community License](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE)：年收入超 2000 万美元须书面授权，须展示 “Built with MiniMax M3”。

做了什么：把「原生多模态 + 1M + 编码 Agent」做成同一开源叙事。

为什么：这三项在闭源已是门票；开源过去要拼三套模型。

带来什么：选型简单。许可不是 Apache。官方「桌面操作」能力以厂商演示和自有评测为主，与 OSWorld 论文同协议交叉 **未核实**。

### 开源 omni（语音/视频）现状

| 模态 | 开源现状（2026-09） |
| --- | --- |
| 静态图 | 旗舰默认。Llama 4 / Qwen3.5 / K3 / M3 / Gemma 3 都够日常图表 |
| 视频 | Qwen3.5、K2.5/K3、M3 官方支持。小时级理解仍是产品叙事，开源复现口径不一 |
| 语音入出 | 有 Qwen2.5-Omni 等专线；2026 旗舰开源权重默认仍是「看+读+写」，不是 GPT-4o 式全双工。闭源仍明显领先 |
| 图像生成 | 不在这些 LLM 旗舰里，另走扩散/自回归图像模型 |

「会看图」不能当 2026 年的差异化。差异在：视觉接地的工具调用、GUI 点选、表格/财报图是否引用到单元格。

### 对 GUI Agent / 图表理解的意义

GUI Agent：模型看屏幕、点按钮、填表。需要原生分辨率（MoonViT/NaViT 这类变长打包）、短步工具循环、以及环境奖励。只加 1M 窗口不够：截图 token 会迅速吃光预算，必须降采样或区域裁剪。

图表/财报：早期融合对轴标签、图例、脚注更友好，因为这些符号在预训练里当过「字」。外挂 CLIP 更擅长自然图，弱于格子和坐标。即便如此，生产上仍应：图 → 结构化抽取 → 再推理，并保留原图像引用。不要让模型「看过」就算审计通过。

## 关键数字表

Qwen3.8 开源卡上下文为 262K 原生 / YaRN（位置编码外推）扩到 1.01M。

| 模型 | 日期 | 视觉路径 | 输入模态 | 上下文 | 许可证 |
| --- | --- | --- | --- | --- | --- |
| Gemma 3 4B/12B/27B | 2025-03-12 | 冻结 SigLIP 约 417M | 图 → 文 | 128K | Gemma Terms of Use |
| Llama 4 Scout | 2025-04-05 | 早期融合 | 文+图 → 文 | 规格 10M | Llama 4 Community License |
| Llama 4 Maverick | 2025-04-05 | 早期融合 | 文+图 → 文 | 1M | 同上 |
| Kimi K2.5 | 约 2026-01-27 | MoonViT-3D 约 400M | 文+图+视频 | 256K | Modified MIT |
| Qwen3.5-397B-A17B | 2026-02-16 | 原生早期融合 | 文+图+视频 → 文 | 云上默认 1M | Apache 2.0 |
| MiniMax M3 | 2026-06-01 | 第 0 步混合模态 | 文+图+视频 | 1M | MiniMax Community License |
| Kimi K3 | 权重 2026-07-27 | MoonViT-V2 约 401M 从零训 | 文+图+视频 | 1M | Kimi K3 License |
| Qwen3.8-2.4T-A95B | 2026-08-12 | 开源卡无视觉塔 | 文本；云版官方称有视觉 | 262K 原生 / YaRN 扩到 1.01M | Qwen3.8-Max License |

DeepSeek-V4 公开材料以文本长上下文为主，原生视觉不是其开源卖点。需要看图时用 Qwen/Kimi/M3/Llama 4/Gemma，不要假设 V4 自动能看。

## 和别人比

- Qwen：模态覆盖和尺寸梯度最好，Apache 档适合作为默认底座。
- Kimi：视觉塔与超长窗口、Agent Swarm 绑在一起，适合「长文档里夹截图 + 工具」。
- MiniMax：一条模型打满编码、1M、视频；许可有收入门槛。
- Llama 4 / Gemma：海外开源合规叙事清楚，语音 omni 不是重点。
- 闭源在计算机使用和实时语音上仍领先；开源追的是「可私有化的看图 + 编码」。

## 工程上怎么用

- 只做图表问答、发票 OCR：Gemma 3 12B/27B 或 Qwen 小视觉档，单卡即可。
- 设计稿转代码、带截图的 issue：K2.5/K3 或 Qwen3.5，并限制每图 token。
- GUI Agent 必须有环境（浏览器/系统）和逐步验收，不能只换多模态基座。
- 财报：图表抽取与文本 RAG 分开，模型输出必须带页码/图号。
- 许可证：Gemma、Llama 4、K3、M3、Qwen3.8-Max 都不能用「开源」二字代替法务审阅。

## 来源

- [Gemma 3 技术报告 arXiv:2503.19786](https://arxiv.org/html/2503.19786v1)
- [Introducing Gemma 3（2025-03-12）](https://developers.googleblog.com/introducing-gemma3/)
- [The Llama 4 herd](https://ai.meta.com/blog/Llama-4-multimodal-intelligence/)
- [Llama 4 开发者模型卡](https://developer.meta.com/ai/docs/model-cards-and-prompt-formats/llama4/)
- [Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5)
- [阿里巴巴 Qwen3.5 新闻稿（2026-02-16）](https://home.alibabagroup.com/en-US/document-1960233590314762240)
- [Kimi K2.5 GitHub](https://github.com/moonshotai/Kimi-K2.5)
- [moonshotai/Kimi-K2.5 LICENSE](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/LICENSE)
- [Kimi K2.5 论文 arXiv:2602.02276](https://arxiv.org/pdf/2602.02276)
- [Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)
- [Kimi K3 论文 MoonViT-V2 节](https://arxiv.org/html/2607.24653v1)
- [MiniMax M3 博客](https://www.minimax.io/blog/minimax-m3)
- [MiniMax-M3 LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE)
- [Qwen3.8 GitHub](https://github.com/QwenLM/Qwen3.8)
- [Qwen/Qwen3.8-2.4T-A95B 模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)
