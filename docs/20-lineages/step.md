# 阶跃星辰 Step：先把解码账单砍下来，再把 Agent 做成 Flash 档

StepFun 早期用 API 卖 130B 稠密和 1T MoE；2025-07 开源 Step-3 时把卖点写成 MFA 注意力加 AFD 推理拆分。2026 年开源主线是 Step 3.5 Flash 与 Step 3.7 Flash，激活约 11B。

## 白话类比

别人比仓库有多大。阶跃比的是收银台扫一件商品要多久。MFA 是少记几本库存账；AFD 是把「查账的人」和「搬货的人」拆到两个班次。Flash 档后来改成：激活人数不多，但能在仓库里连续干活。

## 演进图

```mermaid
timeline
    title 阶跃星辰从 Step-1 到 3.7 Flash
    2024 : Step-1 一百三十亿稠密 : Step-2 万亿 MoE 走 API
    2025 : Step-3 开源 MFA 与 AFD : Step-Audio 语音线
    2026 : 3.5 Flash 十一亿激活 : 3.7 Flash 补原生视觉
```

```mermaid
flowchart LR
    A["API 稠密与万亿 MoE"] --> B["MFA 压 KV"]
    B --> C["AFD 拆注意力与 FFN"]
    C --> D["Flash 小激活 Agent"]
    D --> E["3.7 加上原生看图"]
```

## 正文：每一代在解上一代的什么题

### Step-1：130B 稠密基座，权重不是这条线的开源主角

[Step-Audio](https://github.com/stepfun-ai/Step-Audio) 写明语言基座是 **Step-1、130B** 稠密模型。第三方版本表常记约 2024-04 上 API。Step-1 **开源权重未核实**；开出来的是续训后的 Step-Audio-Chat。

这一代解决「公司有没有自己的大稠密基座」。没解决的是：部署贵，外面拿不到权重。

### Step-2：1T MoE，仍然走 API

2024-07-04 世界人工智能大会，官方推出万亿混合专家 Step-2，同期有多模态 Step-1.5V 与图像模型 Step-1X。媒体与公司通稿写「对标 GPT-4 级」，这是自比，不是第三方复现。Step-2 **开源权重未核实**。上下文第三方常写 16K–128K，本稿不锁死。

公开材料里没有名为 **Step-1o** 的 Hugging Face 卡，标未核实。早期视觉档以 Step-1V / Step-1.5V 的产品名为准。

### Step-3：第一次把结构论文和权重一起开出来

[官方页](https://chat.stepfun.com/research/en/step3) 写 **2025-07-31**。[GitHub](https://github.com/stepfun-ai/Step3) 2025-07-25 建仓。[Hugging Face `stepfun-ai/step3`](https://huggingface.co/stepfun-ai/step3) Apache 2.0。

规格：

| 项 | 官方值 |
| --- | --- |
| VLM 总参 | 321B |
| LLM 总参 | 316B |
| 激活 | 38B |
| 层 | 61，其中稠密 5 |
| 专家 | 48 选 3 + 1 共享 |
| 上下文 | 65,536 |
| 视觉 | Eva-CLIP 约 5B，16× 空间下采样 |

预训练官方称文本超过 20T，退火留 3.7T；图文混合约 4T。

**MFA**（Multi-Matrix Factorization Attention，多矩阵分解注意力）：查询先从 7168 降到低秩 2048，再升到 64×256；64 个查询头共享一组 Key / Value。白话：DeepSeek 的 MLA 把 KV 压成一张潜卡片再展开；MFA 把查询也做矩阵分解，并让所有头共用一本 KV 账。官方称每 token 注意力成本约为 DeepSeek-V3 的 **22%**，32K KV 约 1.02e9，低于 V3 的 1.15e9。原理对照见 [注意力与长上下文](../10-routes/attention-long-context.md)。

**AFD**（Attention-FFN Disaggregation，注意力与前馈拆分）：注意力和 MoE FFN 放到不同机器上，多级流水线并行，用 [StepMesh](https://github.com/stepfun-ai/StepMesh) 做 GPUDirect RDMA。白话：DeepSeek 的 PD 分离拆的是 Prefill 集群和 Decode 集群；AFD 拆的是 Decode 内部的「算注意力的卡」和「算专家的卡」。对照见 [MoE 服务化](../50-inference/moe-serving.md)。官方 Hopper 数字：4K 上下文、FP8、50ms TPOT、无 MTP，最高约 **4039 token/s/GPU**，对比他们引用的 V3 2324。厂商自报。

已知问题官方自己写了：死专家；vibe coding 偏弱；文本推理变强时视觉会掉。不要把 Step-3 当 2026 年的编码默认底座。

### Step 3.5 Flash：激活砍到 11B，专打 Agent

[博客](https://static.stepfun.com/blog/step-3.5-flash) 2026-02-12 更新；[论文 arXiv:2602.10604](https://arxiv.org/html/2602.10604) 2026-02-11；[Hugging Face](https://huggingface.co/stepfun-ai/Step-3.5-Flash) Apache 2.0。[GitHub](https://github.com/stepfun-ai/Step-3.5-Flash) 2026-01-31 建仓。

官方：196B 总参、激活 11B；288 路由专家选 8 + 1 共享；滑动窗口与全注意力 **3:1**；MTP-3；上下文 256K。这是文本推理模型，官方表写无原生多模态。

官方自报：SWE-bench Verified **74.4%**，Terminal-Bench 2.0 **51.0%**，LiveCodeBench-v6 **86.4%**，IMO-AnswerBench **85.4%**。3.7 的对照表把 3.5 的 SWE-Bench Pro 写成 51.3%、Terminal-Bench 2.1 写成 53.4%。

Step-3 证明「解码可以靠 MFA+AFD 变便宜」。3.5 证明「11B 激活也能打仓库 Agent」。注意力形态从 MFA 换成了 SWA 混合，不要把两代结构画成同一张图。

### Step 3.7 Flash：2026 年截稿时的开源主推

[官方博客](https://static.stepfun.com/blog/step-3.7-flash) 与 [GitHub](https://github.com/stepfun-ai/Step-3.7-Flash) 对齐约 **2026-05-27/28**。[Hugging Face](https://huggingface.co/stepfun-ai/Step-3.7-Flash) Apache 2.0。

官方：196B 语言骨干 + **1.8B** 视觉编码器，合计约 198B，激活仍约 11B，256K，`reasoning_effort` 分 low / medium / high。在 3.5 上补原生看图、视觉搜索、GUI。官方自报 SWE-Bench Verified **76.5%**、SWE-Bench Pro **56.3%**、Terminal-Bench 2.1 **59.6%**。本地部署官方写 128GB 统一内存档。

到 2026-09-16，开源权重主线是 3.7 Flash，不是再等一个 321B 的 Step-4。Step-3 权重仍在，API 侧以平台当时目录为准。

### Step-Audio：语音线一笔

[Step-Audio-Chat](https://github.com/stepfun-ai/Step-Audio) 在 Step-1 上做音频续训，开源 130B Chat。[Step-Audio 2 mini](https://github.com/stepfun-ai/Step-Audio2) 2025-08-29 开源，Apache 2.0，端到端语音。选语音模型走这条，不要从 Step-3.7 找 TTS。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| Step-1 | 130B 稠密 | 第三方常写 128K，**开源卡未核实** | 基座权重 **未核实** | 约 2024-04 | 文本稠密，Audio 的老师 |
| Step-2 | 官方万亿 MoE | **未核实** | API，权重 **未核实** | 2024-07-04 | 大会发布，不开权重 |
| Step-1.5V | **未核实** | **未核实** | 产品档 | 2024-07-04 同期 | 多模态产品名 |
| [Step-3](https://huggingface.co/stepfun-ai/step3) | 321B / 38B | 64K | Apache 2.0 | 2025-07-31 | MFA + AFD，VLM |
| [Step 3.5 Flash](https://huggingface.co/stepfun-ai/Step-3.5-Flash) | 196B / 11B | 256K | Apache 2.0 | 约 2026-02 | SWA 3:1，MTP-3，纯文本 |
| [Step 3.7 Flash](https://huggingface.co/stepfun-ai/Step-3.7-Flash) | 196B+1.8B ViT / 11B | 256K | Apache 2.0 | 约 2026-05-28 | 原生视觉 Agent |
| Step-Audio 2 mini | 官方约 8B 档 | 以卡为准 | Apache 2.0 | 2025-08-29 | 语音到语音 |

## 和别人比

- 相对 [DeepSeek MLA / PD 分离](../10-routes/attention-long-context.md)：MLA 压 KV；MFA 连查询一起分解。PD 分离按请求阶段拆集群；AFD 按层类型拆 Decode。两边都在砍解码账单，切的刀不同。
- 相对 [MoE 服务化](../50-inference/moe-serving.md) 里的 DeepSeek Day 6：那是 Prefill EP32 / Decode EP144。Step-3 公开数字是 Attention 实例对 FFN 实例的 2A2F / 3A2F。
- 相对 Qwen / Kimi 的线性注意力：3.5 / 3.7 用滑动窗口混全注意力，不是 Gated DeltaNet。
- 相对专用 [代码模型线](./code-models.md)：3.5 / 3.7 没有 Coder 后缀，但官方主打 SWE-bench。2026 年编码 Agent 可以直接看 Flash，不必等 Step-Coder。

## 工程上怎么用

1. 2026 年新部署默认 Step 3.7 Flash。要纯文本、少视觉干扰，用 3.5 Flash。
2. Step-3 的 38B 激活和 MFA/AFD 是另一套 serving。不要把 3.7 的 vLLM 配方抄到 Step-3 上。
3. 3.7 官方下限是 128GB 统一内存，不是笔记本 24GB。量化 GGUF 另看 HF 卡。
4. Step-1 / Step-2 不要写进私有化清单。能下的是 3 / 3.5 / 3.7 和 Audio。
5. 官方评测里带 `*` 的是他们复现别人；对账只用 Step 自己那一列。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 多矩阵分解注意力 | Multi-Matrix Factorization Attention, MFA | 查询降维、KV 共享，少记账 |
| 注意力-前馈拆分 | Attention-FFN Disaggregation, AFD | 算注意力的卡和算专家的卡分开 |
| PD 分离 | Prefill-Decode disaggregation | 预填充集群和逐字生成集群分开 |
| 滑动窗口注意力 | Sliding Window Attention, SWA | 每个字只看最近一段 |
| 多 token 预测 | Multi-Token Prediction, MTP | 一次猜后面好几个字，给投机解码用 |
| 死专家 | dead expert | 专家权重范数塌成零，还在被路由点名 |

## 来源

- [Step-3 官方页](https://chat.stepfun.com/research/en/step3)
- [Step-3 论文 arXiv:2507.19427](https://arxiv.org/html/2507.19427)
- [stepfun-ai/step3](https://huggingface.co/stepfun-ai/step3)
- [stepfun-ai/Step3 GitHub](https://github.com/stepfun-ai/Step3)
- [MFA 论文 arXiv:2412.19255](https://arxiv.org/abs/2412.19255)
- [MFA Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.1288/)
- [StepMesh](https://github.com/stepfun-ai/StepMesh)
- [Step 3.5 Flash 博客](https://static.stepfun.com/blog/step-3.5-flash)
- [Step 3.5 Flash 论文 arXiv:2602.10604](https://arxiv.org/html/2602.10604)
- [Step-3.5-Flash 模型卡](https://huggingface.co/stepfun-ai/Step-3.5-Flash)
- [Step 3.7 Flash 博客](https://static.stepfun.com/blog/step-3.7-flash)
- [Step-3.7-Flash 模型卡](https://huggingface.co/stepfun-ai/Step-3.7-Flash)
- [Step-Audio GitHub](https://github.com/stepfun-ai/Step-Audio)
- [Step-Audio 2 GitHub](https://github.com/stepfun-ai/Step-Audio2)
- [注意力与长上下文](../10-routes/attention-long-context.md)
- [MoE 服务化](../50-inference/moe-serving.md)
