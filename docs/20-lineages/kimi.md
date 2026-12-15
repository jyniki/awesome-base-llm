# Kimi：先把上下文做成长文档产品，再把旗舰权重开出去

月之暗面从「能一次读完整份材料」起家，经 k1.5 的强化学习、K2 的万亿混合专家（Mixture of Experts, MoE），走到 K3 的 2.8T 开源。许可证从改装 MIT 收到 **Kimi K3 License**，不是 Apache，也不是 MIT。

## 白话类比

Kimi 先开了一家「整本合同都能摊在桌上」的阅览室，再把阅览室里的馆员训练成会分工的团队，最后把最大的那套书架搬到门口让人搬回家。搬的时候多签了一张「超大规模对外卖模型要另谈」的条子。

## 演进图

```mermaid
timeline
    title Kimi 从长上下文产品到 K3
    2023 : Kimi Chat 产品化约 20 万汉字
    2024 : 上下文扩到约 200 万汉字
    2025 : k1.5 用强化学习拉长思考 : K2 开源 1T 激活 32B
    2026 : K2.5 原生多模态与 Agent Swarm : K3 产品上线后放 2.8T 权重
```

```mermaid
flowchart LR
    A["产品先做长上下文"] --> B["k1.5 把思考当 RL 维度"]
    B --> C["K2 开源万亿 MoE"]
    C --> D["K2.5 视觉加并行子代理"]
    D --> E["K3 线性注意力加超大专家池"]
```

## 正文：每一代在解上一代的什么题

### 长上下文产品：先赢使用场景，不先开源旗舰

[2023-10-09 前后](https://news.qq.com/rain/a/20231009A0AHN000) 月之暗面推出 Kimi Chat，官方称可无损处理约 20 万汉字。2023-11-16 对公众开放。2024-03 产品侧把窗口扩到约 200 万汉字。这些是产品规格，不是开源模型卡。

这一代解决的是 2023 年聊天机器人「只能看几页」：论文、合同、代码库必须整份贴进去。没解决的是：权重不开放，架构细节 externally 对不齐，流量一挤就容易挂。后续扩容事故见媒体报道，当作运维风险，不当作模型能力。

### k1.5：把上下文长度做成强化学习的一维

[k1.5 论文 arXiv:2501.12599](https://arxiv.org/abs/2501.12599) 2025-01 提交。[GitHub](https://github.com/MoonshotAI/Kimi-k1.5) 定位 o1 级多模态推理。官方称把强化学习上下文扩到 128K，用 partial rollout 复用旧轨迹后半段，避免每次从零生成。不依赖蒙特卡洛树搜索、价值网络、过程奖励模型。并给出 long2short：用长思维链教短答模型。

k1.5 要解的是：只会「读得长」，还不会「想得深」。权重没有像后来 K2 那样成为社区默认下载对象。

### K2：开源 1T-A32B，Muon 要先夹住注意力

[Kimi K2 博客](https://www.kimi.ai/blog/kimi-k2) 与[路透](https://www.reuters.com/business/media-telecom/chinas-moonshot-ai-releases-open-source-model-reclaim-market-position-2025-07-11/) 对齐到 2025-07-11。[论文 arXiv:2507.20534](https://arxiv.org/abs/2507.20534) 写 1T 总参、激活 32B。架构接近 DeepSeek-V3 一路的潜在注意力 MoE。预训练官方称 15.5T token。

Muon 优化器比 AdamW 更吃 token，但注意力 logit 容易爆。[Moonlight](https://www.kimi.ai/blog/kimi-k2) 之后他们加 QK-clip，做成 MuonClip：Muon 更新后再缩放 Q/K 投影。官方称预训练零 loss spike。

K2 是非思考旗舰：强在编码和 Agent，当时官方写不支持视觉、不走长思考。许可证是 [Modified MIT](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/LICENSE)：商业产品月活超 1 亿或月收入超 2000 万美元，界面必须显著展示 “Kimi K2”。

这一代解决「只有产品、没有可私有化的万亿 MoE」。留下的洞：不会看图、不会开思考、许可证已开始加展示条款。

### K2.5：在 K2 基座上续训视觉，并放出 Agent Swarm

[K2.5 产品页](https://www.kimi.com/ai-models/kimi-k2-5) 写 2026-01-27 发布。[GitHub](https://github.com/MoonshotAI/Kimi-K2.5/) 与[论文 arXiv:2602.02276](https://arxiv.org/html/2602.02276) 说：在 K2-Base 上对约 15T 视觉—文本混合 token 做持续预训练。 instant / thinking、对话 / Agent 两套范式并存。

Agent Swarm（智能体蜂群，白话：一个主代理现场招一群临时工并行干活）：官方称最多约 100 个子代理、约 1500 次工具调用，宽搜索场景相对单代理最多约 4.5× 降时延。训练用并行代理强化学习（Parallel-Agent Reinforcement Learning，PARL）：只更新编排者，冻结子代理，避开信用分配。数字是厂商自报，第三方同协议复现未核实。

K2.5 要解 K2 的「纯文本、单代理」。中间还有 K2.6 等产品迭代，帮助中心写 2026-04-20 开源过 K2.6；谱系主线仍以 K2.5 → K3 为准。

### K3：2.8T、KDA + 门控 MLA，许可证不再装成 MIT

英文[技术博客](https://www.kimi.com/blog/kimi-k3) 与 [Kimi Code 更新日志](https://www.kimi.com/code/docs/en/kimi-code/whats-new.html) 写 2026-07-16 产品上线；中文新闻页落在 [2026-07-17](https://www.kimi.com/news/kimi-k3)。[Hugging Face `moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3) 与 [GitHub](https://github.com/moonshotai/Kimi-K3) 对应权重 2026-07-27。

官方规格：

| 项 | 值 |
| --- | --- |
| 总参 / 激活 | 2.8T / 104B |
| 层 | 93，其中 1 层稠密 |
| 注意力 | 69 层 Kimi Delta Attention + 24 层门控 MLA |
| 专家 | 896 路由，每 token 选 16，另 2 个共享 |
| 上下文 | 1,048,576 |
| 量化 | MXFP4 权重 / MXFP8 激活，量化感知训练 |
| 视觉 | MoonViT-V2，约 401M |

Kimi Delta Attention（KDA）：线性 / 状态更新类注意力，官方称百万上下文解码最多约 6.3×。注意力残差（Attention Residuals）：官方称以不到 2% 额外成本换约 25% 训练效率。两者都是厂商材料，未核实。

[Kimi K3 License](https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE) 要点：

1. 保留声明。
2. 做「模型即服务」（第三方能实质控制输入或微调）且连续 12 个月集团收入超过 2000 万美元，商用前必须另签。
3. 月活超 1 亿或月收入超 2000 万美元，界面必须显著展示 “Kimi K3”。
4. 纯内用不对外、或走官方 / 认证推理伙伴，可豁免 2、3 条。

这不是 Apache，也不是 MIT。K2 只加展示条款；K3 把超规模对外卖模型收成谈判项。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| Kimi Chat 产品 | 未公开完整权重 | 约 20 万汉字，后约 200 万汉字 | 产品条款 | 2023-10-09 起 | 长上下文产品 |
| k1.5 | 未作为社区默认开源旗舰 | RL 窗口官方称 128K | 以当时材料为准 | 约 2025-01 | 多模态 RL，long2short |
| K2 | 1T / 32B | 128K | Modified MIT | 2025-07-11 | MuonClip，非思考 Agent |
| K2.5 | 续训自 K2-Base | 以模型卡为准 | Modified MIT | 2026-01-27 | 原生多模态，Agent Swarm |
| K3 | 2.8T / 104B | 1M | Kimi K3 License | 产品 2026-07-16/17；权重 2026-07-27 | KDA+门控 MLA，16/896 专家，MXFP4 |

K2 上下文以 [Hugging Face `Kimi-K2-Instruct` 模型卡](https://huggingface.co/moonshotai/Kimi-K2-Instruct) 为准：128K。后续 Instruct-0905 档扩到 256K，本文主规格写 K2 Instruct 原卡。

## 和别人比

- 相对 DeepSeek：K2 学 V3 骨架但更早把 Muon 用到 1T；K3 改走线性注意力混合，总参领先。DeepSeek 许可证后期更干净。
- 相对 Qwen：Qwen 全尺寸 Apache 更适合「先落地再换旗舰」；K3 是研究级 / 集群级选项。
- 相对 GLM：两边都押 Agent；Kimi 把并行子代理写进模型叙事，GLM 把 Agentic Engineering 写进产品套件。
- 相对 MiniMax：都做 1M；M3 是社区许可证 + 原生视频，K3 是更大 MoE + 自定义许可证。
- 不要用 2024 年的「Kimi = 长文本聊天」规划 2026。现在的差异在 Swarm 账单和 K3 许可证。

## 工程上怎么用

1. 长文档 + 编码 Agent 优先考虑 Kimi API；前缀缓存命中率决定真实单价，官方提过编码场景缓存命中很高，当作厂商说法。
2. 私有化 K3 先按 2.8T 权重 + 16/896 专家并行估集群，不是默认生产选项。
3. 用法务读 Kimi K3 License。内部部署不对外通常豁免；对外 API / 助手超 2000 万美元年收入要另签。
4. Agent Swarm 的账单按子代理相加。能单代理结束的任务不要开蜂群。
5. K2 仍适合「只要文本 Agent、接受改装 MIT」的场景；不要把 K2 和 K3 许可证当成同一份。

## 来源

- [Kimi Chat 发布报道 2023-10](https://news.qq.com/rain/a/20231009A0AHN000)
- [k1.5 论文 arXiv:2501.12599](https://arxiv.org/abs/2501.12599)
- [MoonshotAI/Kimi-k1.5](https://github.com/MoonshotAI/Kimi-k1.5)
- [Kimi K2 博客](https://www.kimi.ai/blog/kimi-k2)
- [Kimi K2 论文 arXiv:2507.20534](https://arxiv.org/abs/2507.20534)
- [Kimi K2 Modified MIT](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/LICENSE)
- [moonshotai/Kimi-K2-Instruct 模型卡](https://huggingface.co/moonshotai/Kimi-K2-Instruct)
- [路透：K2 发布 2025-07-11](https://www.reuters.com/business/media-telecom/chinas-moonshot-ai-releases-open-source-model-reclaim-market-position-2025-07-11/)
- [Kimi K2.5 博客](https://www.kimi.com/en/blog/kimi-k2-5)
- [Kimi K2.5 GitHub](https://github.com/MoonshotAI/Kimi-K2.5/)
- [moonshotai/Kimi-K2.5 LICENSE](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/LICENSE)
- [Kimi K2.5 论文](https://arxiv.org/html/2602.02276)
- [Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)
- [Kimi K3 中文新闻 2026-07-17](https://www.kimi.com/news/kimi-k3)
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3)
- [Kimi K3 License](https://huggingface.co/moonshotai/Kimi-K3/blob/main/LICENSE)
