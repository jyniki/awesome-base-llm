# 书生·浦语：先把开源工具链铺开，再把科学多模态做深

上海 AI Lab 的 InternLM 用中小稠密模型占住国内开发者，用 XTuner / LMDeploy / OpenCompass 把「能训、能部、能评」做成公共设施；2025 年起旗舰改走科学多模态 MoE，2026 年是 Intern-S1-Pro 与 Intern-S2。

## 白话类比

别人卖发动机。书生先把扳手、举升机、检测线开源放到车间门口，再自己造一台会读分子式和地震波的特种车。工具链是它留下来的公共品；特种车是 2025 年后的产品故事。

## 演进图

```mermaid
timeline
    title 书生浦语从 InternLM 到 Intern-S2
    2023 : InternLM-7B 开源 : 20B 随后补上
    2024 : InternLM2 改 Apache : InternLM2.5 加 1M 档
    2025 : InternLM3-8B 思考开关 : Intern-S1 科学多模态
    2026 : Intern-S1-Pro 万亿档 : Intern-S2-Preview 35B 与 397B
```

```mermaid
flowchart LR
    A["中小稠密基座"] --> B["开源训部评工具"]
    B --> C["思考开关进 8B"]
    C --> D["科学多模态 MoE"]
    D --> E["任务缩放代替只堆总参"]
```

## 正文：每一代在解上一代的什么题

### InternLM：2023 年先把 7B 放到桌上

[InternLM GitHub](https://github.com/InternLM/InternLM) 2023-07-06 建仓。[InternLM-7B](https://huggingface.co/internlm/internlm-7b) 同期开源；[2023-09-20](https://github.com/InternLM/InternLM) 补 InternLM-20B。代码 Apache 2.0。第一代**权重要申请商用**，不是后来的 Apache 权重。

这一代解决「国内实验室有没有可下载的中英基座」。没解决的是：尺寸少、许可证劝退、长上下文和工具调用都弱。

### InternLM2：权重改 Apache，上下文先拉到 32K

[InternLM2-7B / 20B](https://github.com/InternLM/InternLM) 2024-01-17。官方：先 4K 再 32K 预训练，位置编码外推后 Needle-in-a-Haystack 做到约 **200K**。[论文 arXiv:2403.17297](https://arxiv.org/abs/2403.17297) 2024-03-26。代码和权重 Apache 2.0。Chat 走 SFT + COOL RLHF。

上一代的痛是「能下不能商用、窗口太短」。2 把合同和窗口一起修。

### InternLM2.5：补小尺寸，并开出 1M 聊天档

[InternLM2.5-7B](https://github.com/InternLM/InternLM) 2024-07-03，同日 [Chat-1M](https://huggingface.co/internlm/internlm2_5-7b-chat-1m) 官方写 1M 上下文。2024-08-01 补 1.8B / 20B。Apache 2.0。

这一代解决「只有 7B 和 20B 不够选」。1M 是规格档，不要按窗口下单。

### InternLM3：8B 带思考开关，语言旗舰停在小模型

[InternLM3-8B-Instruct](https://huggingface.co/internlm/internlm3-8b-instruct) 2025-01-15，Apache 2.0。官方：约 4T 高质量 token；深思考与普通回复同一套权重。上下文以模型卡为准，本稿不锁死。

语言开源线到 8B 为止。后面的旗舰预算给了科学多模态，没有 InternLM4 稠密 70B 这一档。

### Intern-S1：科学多模态，骨干不是自家 8B

[微信通稿](https://mp.weixin.qq.com/s/d7DfDz4yw_5ktewSpjzVDA) 写 2025-07-26 发布开源。[论文 arXiv:2508.15763](https://arxiv.org/abs/2508.15763) 2025-08-21。[Hugging Face](https://huggingface.co/internlm/Intern-S1) Apache 2.0，计参 **241B**。

官方结构：语言骨干是 Qwen3 **235B-A22B**，视觉是 InternViT **6B**，再续训约 **5T** 多模态 token，其中科学域超过 **2.5T**。论文写激活 **28B**、总参 **241B**。不要把「235B-A22B」写成整模规格——那是语言骨干。分子式、蛋白序列、地震波走动态词表。后训练在 InternBootCamp 里对 1000+ 任务做 Mixture-of-Rewards。部署官方表：BF16 约 8×A100 / 4×H200。默认思考开，可用 `enable_thinking=False` 关掉。

### Intern-S1-Pro 与 Intern-S2：2026 年两条并行

[Intern-S1-Pro](https://huggingface.co/internlm/Intern-S1-Pro) 论文 [arXiv:2603.25040](https://arxiv.org/abs/2603.25040) 2026-03-26。官方：约 **1T** 总参、512 专家、每 token 激活 8 个专家合 **22B**。HF 计参 **917B**，和「1T」口径不一致，第三方复现标未核实。科学任务扩到 100+。许可证以卡面为准，**本稿未在卡头读到与 S1 相同的 Apache 声明，标未核实**。

[Intern-S2-Preview](https://huggingface.co/internlm/Intern-S2-Preview) 约 2026-05：官方写 **35B**，从 Qwen3.5 续训，科学任务上对标万亿档 S1-Pro。同系列还有 [Intern-S2-Preview-397B](https://huggingface.co/internlm/Intern-S2-Preview-397B)，Apache 2.0，HF 计参 **404B**；评测写文本 256K、多模态 64K。叙事从「把模型堆到 1T」改成「把科学任务和 Agent 环境堆厚，小模型也能打」。HF 集合 2026-09 仍在更新 Intern-S2-Mobius，细节以当时卡为准。

### InternVL：视觉线一笔

[InternVL3](https://internvl.github.io/blog/2025-04-11-InternVL-3.0/) 2025-04-11，1B–78B，原生多模态预训练。后来的 InternVL3.5 含 241B-A28B 档。这是通用视觉—语言线，和 Intern-S 的科学模态不是同一张卡。架构背景见 [多模态原生](../10-routes/multimodal-native.md)。

### 工具链才是独特贡献

三件套跟模型走：

- [XTuner](https://github.com/InternLM/xtuner)：微调
- [LMDeploy](https://github.com/InternLM/lmdeploy)：压缩与服务，S 系列官方首选
- [OpenCompass](https://github.com/open-compass/opencompass)：评测；S2 还用 VLMEvalKit / AgentCompass

很多团队用的是这套工具，不是 InternLM3-8B 本身。S1-Pro 论文把万亿级 RL 的吞吐写在 XTuner / LMDeploy 头上。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| InternLM-7B | 7B / 7B | 以当时卡为准 | 代码 Apache；权重要商用申请 | 约 2023-07-06 | 第一代稠密 |
| InternLM-20B | 20B / 20B | 以当时卡为准 | 同上 | 2023-09-20 | 补大一档 |
| InternLM2-7B / 20B | 7B / 20B | 训 32K，NIAH 约 200K | Apache 2.0 | 2024-01-17 | GQA，Chat 带 RLHF |
| InternLM2.5-7B-Chat | 7B / 7B | 常见 32K | Apache 2.0 | 2024-07-03 | 补尺寸 |
| InternLM2.5-7B-Chat-1M | 7B / 7B | 1M | Apache 2.0 | 2024-07-03 | 长窗口规格档 |
| InternLM3-8B-Instruct | 8B / 8B | 以卡为准，**未核实锁死值** | Apache 2.0 | 2025-01-15 | 思考 / 非思考 |
| Intern-S1 | 241B / 28B；骨干 235B-A22B + ViT 6B | 服务示例 max_new_tokens 32K；窗口 **未核实** | Apache 2.0 | 2025-07-26 | 科学多模态 MoE |
| Intern-S1-Pro | 官方 1T / 22B；HF 917B | 以卡为准 | **未核实** | 论文 2026-03-26 | 万亿科学 MoE |
| Intern-S2-Preview | 35B 稠密档 | 以卡为准 | 以卡为准，系列常见 Apache | 约 2026-05 | 从 Qwen3.5 续训 |
| Intern-S2-Preview-397B | 官方 397B；HF 404B | 评测文本 256K / 多模态 64K | Apache 2.0 | 约 2026-08 | 科学 + 长程 Agent |

## 和别人比

- 相对 [Qwen](./qwen.md)：S1 / S2 的语言骨干大量借用 Qwen3 / Qwen3.5。书生的增量在科学模态、工具链和评测套件，不在「再训一个通用 235B」。
- 相对 [DeepSeek](./deepseek.md)：DeepSeek 把结构论文写进通用旗舰；书生把开源工程套件写成日常依赖。
- 相对 GLM / Kimi：那两家 2026 年押编码 Agent。书生押化学、材料、地学、时序。选型先问任务是不是科学模态。
- 相对纯视觉 InternVL：要看图选 InternVL3 / 3.5；要分子和地震波选 Intern-S。不要混卡。

## 工程上怎么用

1. 通用中文对话、要 Apache 小模型：InternLM2.5-7B 或 InternLM3-8B。不要用 S1 当聊天模型，8 张 A100 账单不对。
2. 科学多模态：默认 Intern-S1；要长程 Agent 再看 S2-397B。1T 的 S1-Pro 按集群项目，不按单机。
3. 服务优先 LMDeploy，官方给了 S1 的 `--reasoning-parser intern-s1`。vLLM / SGLang 要 `trust_remote_code`。
4. 评测跟 OpenCompass，不要拿 MMLU 代替 ChemBench / 时序任务。
5. InternLM-7B 的商用申请和 InternLM2 之后的 Apache 不是同一合同。法务按代审。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 书生·浦语 | InternLM | 上海 AI Lab 的语言和科学模型家族 |
| 科学多模态 | scientific multimodal | 分子、蛋白、地震波等和文字一起读 |
| 混合奖励 | Mixture-of-Rewards, MoR | 一千多道题同时给奖励，避免只练会一道 |
| 动态词表 | dynamic tokenizer | 分子式这种符号不当成乱码切碎 |
| 工具链 | XTuner / LMDeploy / OpenCompass | 微调、部署、评测三件套 |

## 来源

- [InternLM GitHub](https://github.com/InternLM/InternLM)
- [InternLM-7B 模型卡](https://huggingface.co/internlm/internlm-7b)
- [InternLM2 论文 arXiv:2403.17297](https://arxiv.org/abs/2403.17297)
- [InternLM3-8B-Instruct](https://huggingface.co/internlm/internlm3-8b-instruct)
- [Intern-S1 发布通稿](https://mp.weixin.qq.com/s/d7DfDz4yw_5ktewSpjzVDA)
- [Intern-S1 论文 arXiv:2508.15763](https://arxiv.org/abs/2508.15763)
- [Intern-S1 模型卡](https://huggingface.co/internlm/Intern-S1)
- [Intern-S1-Pro 模型卡](https://huggingface.co/internlm/Intern-S1-Pro)
- [Intern-S1-Pro 论文 arXiv:2603.25040](https://arxiv.org/abs/2603.25040)
- [Intern-S2-Preview](https://huggingface.co/internlm/Intern-S2-Preview)
- [Intern-S2-Preview-397B](https://huggingface.co/internlm/Intern-S2-Preview-397B)
- [InternVL3 博客](https://internvl.github.io/blog/2025-04-11-InternVL-3.0/)
- [XTuner](https://github.com/InternLM/xtuner)
- [LMDeploy](https://github.com/InternLM/lmdeploy)
- [OpenCompass](https://github.com/open-compass/opencompass)
- [多模态原生](../10-routes/multimodal-native.md)
