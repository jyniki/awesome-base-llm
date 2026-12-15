# Qwen：全尺寸家族先铺满，再把 Max 级权重放出来

Qwen 用「从小到大都能下、多数 Apache 2.0」做成私有化默认底座；云上 Max 一直比开源权重大一档。到 3.8，开源第一次摸到 Max 级总参，但许可证不再是 Apache。

## 白话类比

Qwen 像工具墙：墙上挂满不同尺寸的扳手，大多数能直接带回家改装。旗舰电动扳手长期只在店里租。2026 年把店里那把也卖了，但合同多了几条店规。

## 演进图

```mermaid
timeline
    title Qwen 从通义千问到 3.8
    2023 : 开源 Qwen-7B 再补到 72B
    2024 : 1.5 全尺寸进 transformers : 2 多数改 Apache 2.0 : 2.5 加 3B 14B 32B
    2025 : Qwen3 思考非思考一体并开齐稠密与 MoE
    2026 : 3.5 原生多模态加线性注意力 : 3.8 云 Max 与开源 2.4T
```

```mermaid
flowchart LR
    A["先铺全尺寸"] --> B["中小模型改 Apache"]
    B --> C["思考开关写进同一权重"]
    C --> D["原生多模态加混合注意力"]
    D --> E["Max 级开源但许可证变严"]
```

## 正文：每一代在解上一代的什么题

### Qwen1：大厂先把权重放到桌上

阿里 2023-04-11 发布通义千问云服务。[Qwen-7B / 7B-Chat](https://github.com/QwenLM/Qwen) 2023-08-03 开源，随后 2023-09-25 出 14B，2023-11-30 出 1.8B 与 72B。早期权重走通义千问许可证，不是 Apache。

这一代解决「国内大厂肯不肯开源」。没解决的是：尺寸断档、许可证劝退商用、进 Hugging Face transformers 还要 `trust_remote_code`。

### Qwen1.5：先把开发体验修好

[Qwen1.5 博客](https://qwenlm.github.io/blog/qwen1.5/) 2024-02-05。0.5B 到 110B 加混合专家（Mixture of Experts，MoE），并入 `transformers>=4.37.0`。官方自己的话说：质量是小步，开发体验是大步。

上一代的痛是「能下不能顺手用」。1.5 把加载路径打通，为后面全尺寸铺货做准备。

### Qwen2：多数型号改 Apache 2.0

[Qwen2 博客](https://qwenlm.github.io/blog/qwen2/) 2024-06-06。尺寸：0.5B、1.5B、7B、57B-A14B、72B。全面上分组查询注意力（Grouped-Query Attention，GQA，白话：多个人看同一份笔记，省显存）。7B / 72B-Instruct 上下文到 128K。

许可证分流：0.5B / 1.5B / 7B / 57B-A14B 改 Apache 2.0；72B 仍走通义千问许可证。私有化团队从此可以「中小模型随便用，旗舰再单独审」。

### Qwen2.5：把墙上的扳手补齐

[Qwen2.5 博客](https://qwenlm.github.io/blog/qwen2.5/) 2024-09-19。语言型号加 3B、14B、32B，并拆出 Coder / Math。官方当时写：除 3B 与 72B 外，开源型号 Apache 2.0。

这一代解决的是「只有 7B 和 72B 不够选」。企业可以按显卡选 14B / 32B，不必一步跳到旗舰。

### Qwen3：思考和非思考写进同一家族

[Qwen3 博客](https://qwenlm.github.io/blog/qwen3/) 2025-04-29。开源两个 MoE：235B-A22B、30B-A3B；六个稠密：32B、14B、8B、4B、1.7B、0.6B。官方写全部 Apache 2.0。

思考模式一步步推理，非思考模式快答。默认思考开；`enable_thinking` 硬切，`/think` `/no_think` 软切。同一权重既能当日常聊天，也能当推理模型。

为什么这样走：DeepSeek-R1 证明思考能被 RL 练出来，但两套模型难运维。Qwen 选择「全尺寸都带开关」，继续吃生态。

### Qwen3.5：原生多模态，注意力开始混线性

[Qwen3.5 GitHub 日志](https://github.com/QwenLM/Qwen3.8) 写 2026-02-16 首发 397B-A17B；阿里云社区转载博客落在 2026-02-17。官方定位：原生视觉—语言模型，早期融合文本和视觉，不再外挂 Qwen3-VL 适配器。

架构沿 Qwen3-Next：更高稀疏的 MoE + 门控 Delta 网络（Gated DeltaNet，一种线性注意力，白话：用一组会衰减的状态记住过去，不必每次跟所有字两两算分）与门控注意力按约 3:1 混合。官方称 32K / 256K 下解码吞吐相对当时 Qwen3-Max 约 8.6× / 19.0×。厂商自报，第三方复现未核实。

语言覆盖官方称从 119 扩到 201。系列仓库标 Apache 2.0；具体以各模型卡为准。

3.5 要解的是：3 只会文本、长上下文全量注意力太贵、视觉线分裂。线性注意力不是为了发论文，是为了让 397B 这种总参在 256K 上还能当默认解码器。官方把吞吐倍数写进发布稿，等于承认 3 的旗舰 MoE 已经贵到必须换注意力形态。

### Qwen3.8：云 Max 和开源 2.4T 不是同一份货

[Qwen3.8-Max 博客](https://qwen.ai/blog?id=qwen3.8) 与[阿里云新闻](https://www.alibabacloud.com/en/press-room/alibaba-unveils-qwen3-8-max?_p_lc=1) 写 2026-08-03 云上线。[Hugging Face `Qwen3.8-2.4T-A95B`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) 2026-08-12 放权重。官方：2.4T 总参、激活 95B；92 层；23 ×（3 × Gated DeltaNet→MoE + 1 × Gated Attention→MoE）；512 专家。上下文：原生 262,144 / YaRN（Yet another RoPE extensioN，位置编码外推）扩到 1,010,000。

云版 `qwen3.8-max` 官方称默认 1M、有视觉、可关思考、带官方工具。开源卡把任务标成文本生成（`text-generation`），并写明纯文本、不支持多模态输入、思考不可关；视觉与非思考等能力以云为准。

许可证是 [Qwen3.8-Max License](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE)，不是 Apache 2.0：

1. 保留版权声明。
2. 商业产品月活超 1 亿或月收入超 2000 万美元，界面必须显著展示模型名。
3. 做模型即服务或 AI 工作助手，且连续 12 个月集团收入超 5000 万美元，商用前要另签；纯内用不对外提供能力可豁免。

「全尺寸 + Apache」仍适用于 3 和多数 3.5 及以下。3.8 Max 级权重第一次开出来，同时把许可证收紧。这是有意的：开源追规模，超大规模商用留谈判位。

私有化团队为什么长期先看 Qwen，而不是看当时分数更高的单点旗舰？三件事叠在一起。第一，从 7B 到 32B 都能在一张或几张消费级卡上跑，法务对 Apache 2.0 的审查成本最低。第二，vLLM、SGLang、llama.cpp、Ollama 对 Qwen 的日支持通常比对新架构更快。第三，云上还有 Plus / Max / Turbo 可以当教师或路由上限，开源权重负责落地，云负责补齐模态和 SLA。3.8 把第三点撕开给大家看：同一代名字下，店里租的和带回家的不是同一份货。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| Qwen-7B | 7B / 7B | 8K 起，后延到 32K | 通义千问许可证 | 2023-08-03 | 稠密，大厂首开源档 |
| Qwen1.5 家族 | 0.5B–110B 及 MoE | 常见 32K | 以各卡为准 | 2024-02-05 | 进 transformers |
| Qwen2-7B / 57B-A14B | 7B；57B / 14B | 128K / 64K | Apache 2.0 | 2024-06-06 | 全面 GQA |
| Qwen2-72B | 72B / 72B | 128K | 通义千问许可证 | 2024-06-06 | 当时开源旗舰 |
| Qwen2.5 家族 | 0.5B–72B | 常见 32K–128K | 多数 Apache 2.0；3B/72B 当时除外 | 2024-09-19 | 补 14B/32B，拆 Coder/Math |
| Qwen3 稠密 | 0.6B–32B | 32K–128K | Apache 2.0 | 2025-04-29 | 思考非思考一体 |
| Qwen3-30B-A3B | 30B / 3B | 128K | Apache 2.0 | 2025-04-29 | 小 MoE |
| Qwen3-235B-A22B | 235B / 22B | 32K 原生 / 128K YaRN | Apache 2.0 | 2025-04-29 | 开源旗舰 MoE |
| Qwen3.5-397B-A17B | 397B / 17B | 262K 原生 / YaRN 扩到 1.01M | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/LICENSE) | 2026-02-16 | 原生多模态，Gated DeltaNet 混合 |
| Qwen3.8 开源权重 | 2.4T / 95B | 262K 原生 / YaRN 扩到 1.01M | Qwen3.8-Max License | 2026-08-12 | 3.5 骨架放大；纯文本 |
| Qwen3.8-Max 云 | 官方称同 2.4T / 95B | 默认 1M | 云服务条款 | 2026-08-03 | 视觉、可关思考、内置工具 |

## 和别人比

- 相对 DeepSeek：Qwen 尺寸覆盖和社区适配第一；DeepSeek 后期 MIT 更干净，架构论文更锋利。私有化默认仍常先看 Qwen 8B–32B。
- 相对 Kimi：K3 单卡旗舰总参更大，许可证从 K2 的改装 MIT 收到 K3 自定义；Qwen 胜在「总有一款能塞进你的机器」。
- 相对 GLM：GLM 后期更押 Agent 工程和 MIT 大 MoE；Qwen 押全家桶和云上 Max。
- 相对混元 Hy4：Hy4 preview 是 Apache 2.0 单点旗舰；Qwen 是可替换的产品线。
- 3.8 开源不是「又一个 Apache 旗舰」。法务按 Qwen3.8-Max License 审，不要沿用 3 的结论。

## 工程上怎么用

1. 专有云默认：Qwen3 稠密 8B–32B 或 30B-A3B，Apache 2.0，生态最好接。
2. 要原生多模态再上 3.5；不要把 3 当视觉模型。
3. 3.8 权重按文本 + 思考常开规划。要看图、关思考、1M 默认，走云 API，或自己补模态。
4. 月活 / 收入可能撞 3.8 展示条款或 MaaS 另签条款的，先找法务，再下载 2.4T。
5. 云 Max 和开源卡不要当同一评测对象。对完 API 再对权重，否则会把「少了的模态」写成「模型变差」。

## 来源

- [Qwen 官方仓库与 2023 年发布记录](https://github.com/QwenLM/Qwen)
- [Introducing Qwen1.5](https://qwenlm.github.io/blog/qwen1.5/)
- [Hello Qwen2](https://qwenlm.github.io/blog/qwen2/)
- [Qwen2.5: A Party of Foundation Models](https://qwenlm.github.io/blog/qwen2.5/)
- [Qwen3: Think Deeper, Act Faster](https://qwenlm.github.io/blog/qwen3/)
- [Qwen/Qwen3-235B-A22B 模型卡](https://huggingface.co/Qwen/Qwen3-235B-A22B)
- [QwenLM/Qwen3.8 发布日志](https://github.com/QwenLM/Qwen3.8)
- [Qwen3.5 阿里云社区转载](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894)
- [Qwen3.8-Max 博客](https://qwen.ai/blog?id=qwen3.8)
- [阿里云：发布 Qwen3.8-Max](https://www.alibabacloud.com/en/press-room/alibaba-unveils-qwen3-8-max?_p_lc=1)
- [Qwen/Qwen3.8-2.4T-A95B 模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)
- [Qwen3.8-Max License](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE)
