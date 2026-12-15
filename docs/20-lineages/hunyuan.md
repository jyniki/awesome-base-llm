# 混元：先社区许可的大 MoE，再 Mamba 混合，最后用 preview 节奏开 Apache 旗舰

腾讯混元从 Hunyuan-Large 的社区许可证 MoE，走到 TurboS 的 Mamba2–Transformer 混合，再经 A13B 小激活开源，到 Hy3 / Hy4 preview 的 Apache 2.0。节奏是：**preview 先发收反馈，正式版再稳**。

## 白话类比

混元像先开一家会员制仓库（社区许可），中间试过用另一种货架结构省空间（Mamba），最后改成「先出样品店、再开旗舰店」。样品店的货可以按 Apache 带走，但门上写着 preview，不等于量产合格证。

## 演进图

```mermaid
timeline
    title 腾讯混元从 Large 到 Hy4 preview
    2024 : Hunyuan-Large 389B 激活 52B
    2025 : TurboS 论文公开 Mamba 混合 : A13B 开源 80B 激活 13B
    2026 : Hy3 preview 后转正 : Hy4 preview 770B 激活 49B
```

```mermaid
flowchart LR
    A["社区许可大 MoE"] --> B["TurboS 用 Mamba 降 KV"]
    B --> C["A13B 小激活可部署"]
    C --> D["Hy3 preview 再转正"]
    D --> E["Hy4 preview 稀疏注意力加 MTP"]
```

## 正文：每一代在解上一代的什么题

### Hunyuan-Large：2024 年把当时最大的开源 Transformer MoE 放出来

[GitHub](https://github.com/Tencent-Hunyuan/Tencent-Hunyuan-Large) 写 2024-11-05 开源 Pretrain / Instruct / FP8；11-18 更新 Instruct。[论文](https://arxiv.org/pdf/2411.02265) 官方：389B 总参、激活 52B，上下文到 256K。混合专家路由、KV 压缩、专家分学习率。

许可证是 [Tencent Hunyuan Community License](https://huggingface.co/tencent/Tencent-Hunyuan-Large)，不是 Apache 2.0。仓库里的 Apache 只覆盖 vLLM 等第三方组件。

这一代解决「腾讯有没有能对标 Llama-3.1-405B 水位的开源 MoE」。留下的是：社区许可劝退一部分法务，256K 已不够 2026 年旗舰默认。

### TurboS：大规模上线 Mamba2–Transformer–MoE

[arXiv:2505.15431](https://arxiv.org/abs/2505.15431) 描述 Hunyuan-TurboS：560B 总参、激活 56B；128 层，官方拆成 57 层 Mamba2、7 层注意力、64 层 FFN/MoE；AMF/MF 块；上下文 256K；预训练约 16T token。自适应长短思维链，简单题快走、难题深想。官方自称业界首个大规模部署的 Mamba 混合大模型。

[GitHub Hunyuan-TurboS](https://github.com/Tencent-Hunyuan/Hunyuan-TurboS) 主要是论文与报告。完整可商用开源权重是否与论文规格一一对应，**未核实**。选型时按「云 API + 论文架构」理解，不要默认和 Hy4 一样能 `git clone` 权重。

TurboS 要解 Large 的 KV 缓存：Mamba2 线性复杂度，注意力层变少。它证明混合状态空间能上线，但没有把「开源 Apache 旗舰」这件事做完。对内，这是腾讯云上要降推理成本的一代；对外，社区很难把它和后来的 Hy 系列接进同一套 vLLM 配方。所以谱系上 TurboS 是架构实验，不是开源主线的下一棒。

### Hunyuan-A13B：小激活、快慢思考，给能部署的人

[GitHub](https://github.com/Tencent-Hunyuan/Hunyuan-A13B) 2025-06-27 开源 Pretrain / Instruct / FP8 / GPTQ-Int4。官方：80B 总参、激活 13B，256K，快慢思考，GQA。许可证是 Tencent Hunyuan A13B 社区许可，不是 Apache。

A13B 要解 Large / TurboS 的「太大、太不开放」：一张消费级集群就能试 MoE，并验证混合思考。它仍不是 Apache，商用要读社区条款。可以把它看成混元开源策略的过渡态：结构已经是后来 Hy 的快慢思考 MoE，法律文本还停在社区许可。到 Hy3 才把这两件事一次剪齐。

### Hy3：preview 先发，7 月转正，许可证改 Apache 2.0

[腾讯新闻](https://www.tencent.com/tencent-hunyuan-officially-releases-hy3-advancing-agent-capabilities-and-deeper-product-integration/) 2026-07-06：Hy3 正式版 295B 总参、激活 21B，256K，快慢思考 MoE，Apache 2.0。preview 在 2026-04-23，官方称先在 50 多个产品收反馈，再加高质量后训练。相对 preview，正式版强调更稳、更便宜。

[GitHub Hy3](https://github.com/Tencent-Hunyuan/Hy3) 还写额外约 3.8B 的 MTP 层。权重 Hugging Face / ModelScope 可下。

Hy3 要解的是：社区许可阻碍采用，以及「只发论文不发可商用权重」。preview → 转正成为混元公开说过的节奏。和 Qwen 先铺全尺寸再放 Max 不同，混元 2026 年是「先让腾讯自己的办公和开发工具用起来，再把同一套权重按 Apache 外发」。采用率来自产品分发，不来自模型尺寸墙。这也解释了为什么 Hy 系列没有 0.6B 到 32B 的开源矩阵：对内不需要，对外用 Apache 旗舰换品牌。

### Hy4 preview：770B-A49B，Gated DSA，内置 MTP，1M

[腾讯新闻](https://www.tencent.com/tencent-releases-and-open-sources-tencent-hy4-preview/) 与 [GitHub Hy4-preview](https://github.com/Tencent-Hunyuan/Hy4-preview) 2026-08-28。官方：

- 770B 总参，每 token 激活 49B
- 78 层：第 1 层稠密 FFN，其余 77 层 MoE
- 256 路由专家 + 1 共享，top-8
- 门控 DeepSeek 稀疏注意力（Gated DSA）+ IndexCache 跨层复用索引
- 残差用 iHC，4 条流
- 额外 1 层 MTP：约 10B 总参 / 0.7B 激活，服务投机解码
- 上下文 1M，词表 120,832
- Apache 2.0；BF16 与 FP8 权重

「preview」写在名字里。按 Hy3 的先例，正式版会再收一波产品反馈和后训练，不保证规格不变。内部盲测自称略高于 GLM-5.3、Kimi K3，这是厂商评测，**未核实**。

为什么混元愿意公开讲 preview 节奏？腾讯要把模型铺进元宝、ima、WorkBuddy、CodeBuddy 和云 TokenHub。先让几十个内部产品打，比先写一张完美模型卡更符合他们的分发结构。Hy3 preview 2026-04-23 发、07-06 转正，中间大约十周。Hy4 2026-08-28 仍挂 preview，截稿时正式版未到。工程上应把 preview 当可下载的技术预览：能评测、能试部署，不要写进不可改的采购合同。

Hy4 preview 要解 Hy3 的 256K 和「注意力仍偏传统」：直接吸收 DSA 路线，并把 MTP 焊进主干，对齐 DeepSeek 和混元自己的投机解码需求。从 TurboS 的 Mamba 混合改回 Transformer 稀疏注意力，说明混元 2026 年的判断是：开源生态和推理栈更好接 DSA，Mamba 大模型的工程税更高。Mamba 没有被证明失败，只是不再承担开源旗舰的兼容性。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| Hunyuan-Large | 389B / 52B | 256K | Tencent Hunyuan Community License | 2024-11-05 | Transformer MoE |
| Hunyuan-TurboS | 560B / 56B | 256K | 以产品/论文为准；完整开源权重未核实 | 论文 2025-05 | Mamba2–Attention–MoE，自适应 CoT |
| Hunyuan-A13B | 80B / 13B | 256K | Tencent Hunyuan A13B 社区许可 | 2025-06-27 | 细粒度 MoE，快慢思考 |
| Hy3 preview | 以当时说明为准 | 256K | 以当时卡为准 | 2026-04-23 | 快慢思考，先产品后开源 |
| Hy3 | 295B / 21B | 256K | Apache 2.0 | 2026-07-06 | preview 转正，含 MTP 层 |
| Hy4 preview | 770B / 49B | 1M | Apache 2.0 | 2026-08-28 | Gated DSA，iHC，内置 MTP |

Hugging Face safetensors 计参 780B，比官方骨干 770B 多出的是 MTP 层（官方另计 MTP 约 10B 总 / 0.7B 激活）。

## 和别人比

- 相对 DeepSeek：Hy4 明确写借鉴 DSA 和超连接；DeepSeek 已走到 CSA/HCA。混元胜在 Apache + 腾讯办公链，不在注意力原创。
- 相对 Qwen：Qwen 尺寸墙更全；混元 2026 年用 Apache 单点旗舰追采用率，3.8 Max 反而收紧许可证。
- 相对 GLM：两边都快迭代；GLM-5.3 是同基座后训练，Hy4 是新架构 preview。不要把「正式版」和「preview」当同一 SLA。
- 相对 Kimi / MiniMax：Hy4 文本旗舰、Apache；K3 / M3 多模态更完整，但许可证更绕。
- 早期 Large / A13B 仍是社区许可。谱系里「混元 = Apache」只从 Hy3 算起。

## 工程上怎么用

1. 要 Apache、要跟腾讯文档/会议/元宝同一条链：优先 Hy3 正式版；要 1M 和 DSA，用 Hy4 preview，并接受还要再转正。
2. 私有化读 LICENSE。Large / A13B 不是 Apache；Hy3 / Hy4 preview 才是。
3. TurboS 当云能力与架构参考，不当默认可下载基座，除非你找到对应权重卡。
4. 上 Hy4 的 vLLM / SGLang 要用官方镜像和 FLASHMLA_SPARSE 一类后端，并打开 MTP 投机解码。通用模板可能跑不对。
5. 两个月一个大版本的 preview 节奏意味着：网关按模型 ID 路由，不要把业务绑死在 preview 名字上。

## 来源

- [Tencent-Hunyuan-Large GitHub](https://github.com/Tencent-Hunyuan/Tencent-Hunyuan-Large)
- [Hunyuan-Large 论文](https://arxiv.org/pdf/2411.02265)
- [Hunyuan-Large 社区许可说明](https://huggingface.co/tencent/Tencent-Hunyuan-Large)
- [Hunyuan-TurboS 论文 arXiv:2505.15431](https://arxiv.org/abs/2505.15431)
- [Tencent-Hunyuan/Hunyuan-TurboS](https://github.com/Tencent-Hunyuan/Hunyuan-TurboS)
- [Hunyuan-A13B GitHub](https://github.com/Tencent-Hunyuan/Hunyuan-A13B)
- [tencent/Hunyuan-A13B-Instruct](https://huggingface.co/tencent/Hunyuan-A13B-Instruct)
- [腾讯：Hy3 正式发布 2026-07-06](https://www.tencent.com/tencent-hunyuan-officially-releases-hy3-advancing-agent-capabilities-and-deeper-product-integration/)
- [Tencent-Hunyuan/Hy3](https://github.com/Tencent-Hunyuan/Hy3)
- [腾讯：开源 Hy4 preview 2026-08-28](https://www.tencent.com/tencent-releases-and-open-sources-tencent-hy4-preview/)
- [Tencent-Hunyuan/Hy4-preview](https://github.com/Tencent-Hunyuan/Hy4-preview)
