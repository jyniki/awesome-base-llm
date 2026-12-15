# MiniMax：用注意力形态换超长上下文，再用许可证挡住超大规模商用

MiniMax 从闭源 abab 对话模型，走到 Text-01 的线性注意力和 4M 推理窗口，再经 M1 的强化学习、M2 的小激活 Agent，到 M3 的稀疏注意力 + 原生多模态。M3 的许可证是 **MiniMax Community License**，年收入超 2000 万美元要书面授权。

## 白话类比

MiniMax 先开短租柜台（abab），再自研「读整座图书馆也不太费电」的阅读法，接着把阅读法收成会思考的推理模型，最后做成又会看视频又会写代码的一体机。一体机可以搬回家，超大规模拿去对外卖，要先跟厂家打招呼。

## 演进图

```mermaid
timeline
    title MiniMax 从 abab 到 M3
    2023 : abab 闭源对话产品
    2025 : Text-01 线性注意力 : M1 混合注意力加 CISPO : M2 小激活 Agent
    2026 : M3 稀疏注意力 1M 原生多模态
```

```mermaid
flowchart LR
    A["abab 闭源产品"] --> B["Lightning Attention 拉长窗口"]
    B --> C["M1 用 CISPO 做推理 RL"]
    C --> D["M2 砍激活服务 Agent"]
    D --> E["M3 MSA 加原生多模态"]
```

## 正文：每一代在解上一代的什么题

### abab 系列：先有产品，权重不开放

2023–2024 年 MiniMax 对外主要是 abab 云模型（abab5.5、abab6 等，具体档位随产品改名）。这是对话、语音和生成 API，不是社区可复现的开源谱系。公司同时做视频和语音，语言模型只是其中一条产品线，所以早期没有「先开源再做产品」的压力。

这一代解决「公司有没有能卖的模型」。没解决：私有化、长上下文成本、外界对架构的对齐。后来开源，是因为 2025 年开源旗舰变成获客和生态入口，闭源 API 单独不够。

### MiniMax-Text-01：Lightning Attention，训练 1M、推理 4M

[论文 arXiv:2501.08313](https://arxiv.org/abs/2501.08313) 2025-01-14。[Hugging Face MiniMax-Text-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) 与 [GitHub MiniMax-01](https://github.com/MiniMax-AI/MiniMax-01)：456B 总参、每 token 激活 45.9B，32 专家。混合注意力：每 7 层线性的 Lightning Attention 后接 1 层 softmax。训练上下文 1M，推理可外推到 4M。同期有 VL-01。

Lightning Attention（闪电注意力，一种线性注意力）：不用每个字跟前面所有字算分，用递推状态近似。白话：记流水账，不翻整本日记。

这一代要解 abab 的「窗口短、开源缺席」。4M 是推理外推规格，不是训练长度。有效上下文仍应按任务测。许可证以当时模型卡为准，常见 Apache 2.0；若卡面与仓库不一致，以 LICENSE 文件为准。

### M1：同一骨架上做推理 RL，窗口回到扎实的 1M

[官方新闻](https://www.minimax.io/news/minimaxm1) 与[论文 arXiv:2506.13585](https://arxiv.org/abs/2506.13585) 对齐 2025-06-16。基座就是 Text-01：456B / 45.9B。原生 1M，不是 4M。放出 40K 与 80K 两种思考预算。

CISPO（Clipped Importance Sampling Policy Optimization）：不按 token 裁更新，改裁重要性采样权重。官方称 512 张 H800、约三周、租卡约 53.47 万美元跑完 RL。相对 DeepSeek-R1，官方称 100K 生成长度下 FLOP 约 25%。厂商自报。

[M1-40k](https://huggingface.co/MiniMaxAI/MiniMax-M1-40k) 标 Apache 2.0。M1 要解的是：Text-01 读得长，但还不是推理模型。

### M2：把激活砍到 10B，专供 Agent 和代码

[官方博客](https://www.minimax.io/blog/minimax-m2-en-1748600000) 与平台发布说明写 2025-10-27。官方：230B 总参、激活 10B。定位 Mini 形态、Max 编码与 Agent。API 当时定价官方称约 $0.30 / $1.20 每百万 token。

许可证在 README 写 MIT，Hugging Face 元数据写 `modified-mit`，以 [仓库 LICENSE](https://github.com/MiniMax-AI/MiniMax-M2/blob/main/LICENSE) 为准。

M2 要解 M1 的「45.9B 激活仍然重」：Agent 要的是低延迟工具循环，不是更大的线性注意力实验。从 45.9B 激活砍到 10B，是承认旗舰推理模型和线上 Agent 不是同一个部署问题。M1 证明 CISPO 和混合注意力能训出推理；M2 把账单和延迟放到第一位，用小激活去换 Claude 类工作流的日活。

许可证从 M1 的 Apache 收到 M2 的改装 MIT，已经在为超大规模商用留口子。M3 再收成社区协议，把「开源」和「大公司可随便对外卖」拆开。这是同一条产品策略：权重公开换生态，收入门槛挡住云厂商白嫖。

### M3：MSA、1M、原生多模态，许可证改社区协议

[官方博客](https://www.minimax.io/blog/minimax-m3) 与 [GitHub MiniMax-M3](https://github.com/MiniMax-AI/MiniMax-M3) 对齐 2026-06-01。[模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3) 写约 428B 总参、约 23B 激活，1M 上下文，文本 / 图像 / 视频。思考参数：`enabled` / `adaptive` / `disabled`。

MiniMax 稀疏注意力（MiniMax Sparse Attention，MSA）：在分组查询注意力上加索引分支，按块选 top-k 再做精确稀疏注意力。[MSA 论文 arXiv:2606.13392](https://arxiv.org/abs/2606.13392) 里的 3T token 是 109B 消融实验，不是 M3 旗舰预训练量。官方称相对 M2，1M 下 prefill 约 9×、decode 约 15×，每 token 算力约 1/20。**第三方同协议复现未核实。**

从 Lightning Attention 换到 MSA，是承认线性注意力好训长窗口，但 2026 年的 Agent 更吃「该看哪一段就精确看哪一段」。线性状态会把远处细节糊掉；稀疏块检索保留局部精确注意力，只在选块上花钱。M3 同时做原生多模态，是因为编码 Agent 已经要读 UI 截图和录屏，再外挂视觉编码器会回到 2024 年的接法。

[MINIMAX COMMUNITY LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE) 要点：

1. 非商用：免费使用、修改、分发。
2. 商用必须显著标注 “Built with MiniMax M3”。
3. 相关产品年收入不超过 2000 万美元：给 api@minimax.io 发一次性通知，主题 `M3 licensing — notice`。
4. 超过 2000 万美元：先书面授权，主题 `M3 licensing - authorization request`。
5. 微调、后训练后的商用部署同样适用。

这不是 Apache，也不是 MIT。M1 的 Apache 与 M3 的社区协议不要混用。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| abab 系列 | 未完整开源 | 产品档 | 云服务条款 | 2023–2024 | 闭源对话 |
| MiniMax-Text-01 | 456B / 45.9B | 训练 1M，推理外推 4M | 以模型卡为准，常见 Apache 2.0 | 约 2025-01-14 | Lightning + softmax 混合，32 专家 |
| MiniMax-M1 | 456B / 45.9B | 1M | Apache 2.0 | 2025-06-16 | 混合注意力 + CISPO；40K/80K 思考预算 |
| MiniMax-M2 | 230B / 10B | 以模型卡为准 | Modified MIT，README 写 MIT | 2025-10-27 | 小激活 Agent/代码 |
| MiniMax-M3 | 约 428B / 约 23B | 1M | MiniMax Community License | 2026-06-01 | MSA，原生多模态 |

## 和别人比

- 相对 DeepSeek：M1 用线性注意力换长生成 FLOP；V4 用 CSA/HCA 换 1M。路线不同，目标都是「长上下文别把显存吃光」。
- 相对 Qwen：Qwen 尺寸墙和 Apache 生态更好；MiniMax 在 1M + 视频输入上更早做成单一旗舰。
- 相对 Kimi：K3 总参更大；M3 激活更小，许可证门槛是年收入 2000 万美元书面授权，不是 K3 的 MaaS 另签口径，但一样要做法务。
- 相对混元 Hy4：两边都开 1M 旗舰；Hy4 是 Apache 2.0 preview，M3 是社区协议 + 多模态。
- 不要把 Text-01 的 4M 外推写成 M1/M3 的训练规格。M 系列官方扎实窗口是 1M。

## 工程上怎么用

1. 内部编码 Agent、要看图看视频：先评估 M3 API；自托管前读 Community License。
2. 年收入可能过 2000 万美元还要对外提供模型能力的，先拿书面授权，再定架构。
3. 商用界面预留 “Built with MiniMax M3”，包括微调衍生品。
4. MSA 尚未被你的推理栈支持时，会退回稠密注意力，1M 加速消失。上线前确认 vLLM / SGLang 的 MSA 内核。
5. 只要文本、要干净许可证：M1 的 Apache 2.0 仍可用；不要默认「全家社区协议」。

## 来源

- [MiniMax-01 GitHub](https://github.com/MiniMax-AI/MiniMax-01)
- [MiniMax-Text-01 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-Text-01)
- [MiniMax-01 论文 arXiv:2501.08313](https://arxiv.org/abs/2501.08313)
- [MiniMax-M1 新闻](https://www.minimax.io/news/minimaxm1)
- [MiniMax-M1 论文 arXiv:2506.13585](https://arxiv.org/abs/2506.13585)
- [MiniMax-M1-40k LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M1-40k)
- [MiniMax M2 博客](https://www.minimax.io/blog/minimax-m2-en-1748600000)
- [MiniMaxAI/MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2)
- [MiniMax M3 博客](https://www.minimax.io/blog/minimax-m3)
- [MiniMax-AI/MiniMax-M3](https://github.com/MiniMax-AI/MiniMax-M3)
- [MiniMax-M3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3)
- [MINIMAX COMMUNITY LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/LICENSE)
- [MSA 论文 arXiv:2606.13392](https://arxiv.org/abs/2606.13392)
