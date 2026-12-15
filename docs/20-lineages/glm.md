# GLM：从对话小模型走到 Agentic Engineering

智谱把 GLM 从 2022 年的 130B 研究基座，做成 ChatGLM 对话产品，再收成 4.5 的混合思考 MoE（Mixture of Experts，混合专家），到 5.x 明确转向「能把工程任务做完的代理」。[GLM-5 论文](https://arxiv.org/abs/2602.15763) 写适配 7 家国产芯片；不要写成「预训练集群=昇腾」。语言旗舰「昇腾全流程训练」未见一手来源，标未核实。国产卡与适配清单见 [国产加速卡](../60-hardware-kernels/domestic-accelerators.md)。

## 白话类比

GLM 像从教研室白板，变成人人能聊的客服窗口，再变成能进仓库改代码的值班工程师。口号从「会说话」改成「能把活干完」。国产芯片叙事目前坐实的是图像模型 GLM-Image，不是 GLM-5 正文。

## 演进图

```mermaid
timeline
    title GLM 从 130B 到 5.3
    2022 : GLM-130B 双语研究基座
    2023 : ChatGLM 系列把对话做成产品
    2024 : GLM-4-9B 开源并加长上下文
    2025 : 4 系列补 32B : 4.5 混合思考 355B 激活 32B
    2026 : GLM-5 转向代理工程 : 5.1 到 5.3 后训练快迭代
```

```mermaid
flowchart LR
    A["研究基座 130B"] --> B["ChatGLM 对话产品"]
    B --> C["GLM-4 开源小模型"]
    C --> D["4.5 混合思考 MoE"]
    D --> E["5.x 代理工程加稀疏注意力"]
```

## 正文：每一代在解上一代的什么题

### GLM-130B：先做能复现的双语稠密大模型

[ChatGLM 家族综述](https://arxiv.org/html/2406.12793v1) 把 GLM-130B 定为 2022 年双语稠密基座。目标是：中英都能训、论文和中间检查点可复现。这是研究线，不是聊天产品。

没解决的是：130B 部署门槛高，不会听指令，不能当 App。

### ChatGLM 系列：把基座收成能聊的小模型

2023 年起 ChatGLM-6B、ChatGLM2、ChatGLM3 把对话、工具调用做成可下载小模型。代码常 Apache 2.0，权重要走智谱模型许可证，商用常要登记。ChatGLM 吃的是国内开发者「能在消费卡上跑中英对话」的窗口，和同期 Llama 微调潮平行，但中文对齐和工具协议是自家的。

这一代解决「研究模型没人用」。留下的是：6B–9B 打不过当时闭源旗舰，许可证劝退一部分商用，产品名 ChatGLM 和基座名 GLM 长期混用，选型时容易下错卡。

### GLM-4：开源 9B，云上另有大模型

[GLM-4 GitHub](https://github.com/zai-org/GLM-4) 写 2024-06-05 开源 GLM-4-9B / 9B-Chat，对话 128K，另有实验性 1M 的 9B-Chat-1M。云上 GLM-4 / All Tools 从 2024-01-16 起走 API。2025-04-14 再开源 [GLM-4-32B-0414](https://github.com/zai-org/GLM-4)。

9B 权重要走 glm-4 自定义许可：学术免费，商用登记，衍生模型名称带 glm-4。这一代对齐 Llama-3-8B 水位，并把「全工具」能力从云回灌到开源小模型。

### GLM-4.5：第一次开源大 MoE，思考做成开关

[官方博客](https://z.ai/blog/glm-4.5) 2025-07-28。GLM-4.5：355B 总参、激活 32B；Air：106B / 12B。[论文 arXiv:2508.06471](https://arxiv.org/html/2508.06471) 写 GLM-4.5 为 160 选 8 + 1 共享；Air 为 128 选 8 + 1 共享。都是混合推理：思考模式走复杂推理和工具，非思考模式快答。论文写预训练约 23T token。权重 MIT。

为什么这时候转 MoE：稠密 32B 已经不够跟 DeepSeek-V3 / K2 比 Agent。智谱的选择是「总参小于对手、激活相近」，用更高参数效率换部署。4.6（约 2025-09-30）、4.7（约 2025-12-22）基本是同骨架后训练，不换代。

### GLM-5：从 vibe coding 改口到 Agentic Engineering

[官方博客](https://z.ai/blog/glm-5) 与[论文](https://arxiv.org/html/2602.15763v2) 对齐 2026-02-11。官方：744B 总参、激活 40B，预训练从 23T 加到 28.5T token，并接入 DeepSeek 稀疏注意力（DSA）。博客写权重 MIT；GitHub 仓库本身是 Apache 2.0，两套许可不要混。

Agentic Engineering（代理工程，白话：不是陪你聊着写几行，而是把仓库级任务拆开、调用工具、改到能过验收）：官方把这当成 5 相对 4.5 的产品转向。论文还写异步 RL 基建，生成和训练解耦。转向的背景是 2025 下半年编码代理成为付费入口：智谱把 GLM 接到 Claude Code、自研 ZCode 和 Coding Plan，用配额和思考档位卖「能值班的工程师」，不再主打聊天窗口。4.5 证明混合思考 MoE 能进开源第一梯队；5 以后比的是长程任务能不能收尾，不是再发一个对话版。

「昇腾全流程训练」：一手来源出现在 [GLM-Image](https://www.zhipuai.cn/zh/research/158) 与[昇腾社区稿](https://www.hiascend.com/zh/activities/dynamic-news/20260114-1?domainCode=)，对象是图像模型，设备写 Atlas 800T A2 + MindSpore。[GLM-5 论文](https://arxiv.org/abs/2602.15763) 官方：从第一天适配国产 GPU 生态，列出华为昇腾、摩尔线程、海光、寒武纪、昆仑芯、沐曦、燧原。这是适配清单，不是「预训练集群=昇腾」。把「昇腾全流程」安到 GLM-5 语言旗舰上，**未核实**。见 [国产加速卡](../60-hardware-kernels/domestic-accelerators.md)。

### 5.1 / 5.2 / 5.3：基座不动，后训练换能力

[GLM-5.1](https://z.ai/blog/glm-5.1) 2026-04-07，MIT，面向长程任务。第三方写 5.1 上下文约 200K，本文以模型卡为准，不锁死。

[GLM-5.2](https://z.ai/blog/glm-5.2) 官方博客 2026-06-16。同 744B-A40B，第一次把长程能力放到官方所称「扎实的 1M 上下文」。引入 IndexShare：轻量索引器，若干层共用 top-k，降低稀疏注意力开销。Coding Plan 有 2026-06-13 预放的报道，公开权重以 06-16 为准。

[GLM-5.3](https://z.ai/blog/glm-5.3) 博客 2026-08-14：与 5.2 **同一基座**，增益全部来自后训练，强调复杂编码和长程。权重 Hugging Face `createdAt` 2026-08-25。GitHub 表仍写 744B-A40B。许可证是 [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)：MIT 风格，但运营模型即服务且连续 12 个月集团收入超 100 亿美元时，商业使用前须通过 Z.AI 安全审查。不是纯 MIT。聚合站 753B 与官方 744B 口径冲突，**未核实**。

5.x 的节奏是：架构升级一次（5 + DSA），后面用后训练追 Agent 时长。这和混元「preview 先发」不同，更像同底座连发补丁。对采购的含义是：你买的是后训练配方和工具协议，不是每两个月换一套注意力。显存和专家并行方案可以沿用 5 的 744B-A40B，换的是 checkpoint 和提示词模板。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| GLM-130B | 130B / 130B | 以论文为准 | 研究许可 | 2022 | 双语稠密 |
| ChatGLM-6B 等 | 6B 级 | 2K–32K | 智谱模型许可 | 2023 | 对话小模型 |
| GLM-4-9B-Chat | 9B / 9B | 128K；1M 为实验档 | glm-4 License | 2024-06-05 | 工具调用，多语言 |
| GLM-4-32B-0414 | 32B / 32B | 32K→128K | 以模型卡为准 | 2025-04-14 | 稠密对话/推理 |
| GLM-4.5 | 355B / 32B | 以模型卡为准 | MIT | 2025-07-28 | 160 选 8 + 1 共享；混合思考 |
| GLM-4.5-Air | 106B / 12B | 以模型卡为准 | MIT | 2025-07-28 | 128 选 8 + 1 共享；小激活档 |
| GLM-5 | 744B / 40B | 以模型卡为准 | 权重 MIT | 2026-02-11 | DSA，代理工程转向 |
| GLM-5.1 | 744B / 40B | 以模型卡为准 | MIT | 2026-04-07 | 长程后训练 |
| GLM-5.2 | 744B / 40B | 官方称 1M | MIT | 2026-06-16 | IndexShare，长程 |
| GLM-5.3 | 744B / 40B | 以模型卡为准 | [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE) | 博客 2026-08-14；权重 HF createdAt 2026-08-25 | 同基座后训练 |

## 和别人比

- 相对 DeepSeek：5 直接用了 DSA；DeepSeek 自己已走到 CSA/HCA。GLM 更靠后训练和编码套件追 Agent。
- 相对 Qwen：Qwen 尺寸墙更全、3.x 多数 Apache；GLM 4.5 之后大模型 MIT 更干脆，但小模型年代许可证更绕。
- 相对 Kimi：两边都做长程 Agent；K3 总参更大、许可证更严；GLM 迭代更快、更贴 Claude Code 类工作流。
- 相对混元：Hy4 是 preview 新架构；GLM-5.3 是旧基座新后训练。选型时先问「要新注意力还是要新 RL」。
- 国产芯片叙事：[GLM-5 论文](https://arxiv.org/abs/2602.15763) 写适配 7 家国产芯片；不是「预训练集群=昇腾」。图像线 GLM-Image 有智谱和昇腾一手稿。

## 工程上怎么用

1. 国内合规 + 开源大 MoE：4.5 / 5.x 可进短名单。5.3 是 [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)，不是纯 MIT。
2. 编码 Agent 用官方推荐的 Claude Code / ZCode 路径，并固定 `reasoning_effort`。对榜用 `max`，生产设预算。
3. 5.2 起按 1M 规格规划，但仍要检索。长程失败多半是状态漂移，不是窗口不够。
4. 不要把「预训练集群=昇腾」写进 GLM-5 采购材料。论文写的是适配 7 家国产芯片；「昇腾全流程」只核实到图像模型 GLM-Image。
5. 4.5-Air / 较小稠密档做专有云第一层；744B 是集群选项。

## 来源

- [ChatGLM: from GLM-130B to GLM-4 All Tools](https://arxiv.org/html/2406.12793v1)
- [zai-org/GLM-4](https://github.com/zai-org/GLM-4)
- [GLM-4.5 博客](https://z.ai/blog/glm-4.5)
- [GLM-4.5 论文 arXiv:2508.06471](https://arxiv.org/html/2508.06471)
- [GLM-5 博客](https://z.ai/blog/glm-5)
- [GLM-5 论文](https://arxiv.org/html/2602.15763v2)
- [zai-org/GLM-5](https://github.com/zai-org/glm-5)
- [GLM-5.1 博客](https://z.ai/blog/glm-5.1)
- [GLM-5.2 博客](https://z.ai/blog/glm-5.2)
- [GLM-5.3 博客](https://z.ai/blog/glm-5.3)
- [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)
- [智谱：GLM-Image 昇腾训练](https://www.zhipuai.cn/zh/research/158)
- [昇腾社区：GLM-Image 全流程训练](https://www.hiascend.com/zh/activities/dynamic-news/20260114-1?domainCode=)
- [国产加速卡](../60-hardware-kernels/domestic-accelerators.md)
