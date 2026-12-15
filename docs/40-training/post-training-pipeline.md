# 后训练流水线

**一句话：** 预训练之后，能力从「会续写」变成「会听指令、会做对题、会在环境里把事做完」；开源侧 2025–2026 的主杠杆是可验证奖励和 Agentic RL，细节见 [训练范式](../10-routes/training-paradigm.md)。

**白话类比：** 预训练读完图书馆。SFT 教答题格式。偏好对齐教礼貌。RLVR 拿会自动批改的卷子刷。Agentic RL 把模型关进机房跑测试。蒸馏把大模型的解题过程抄给小模型。

时间线见 [训练范式](../10-routes/training-paradigm.md)。下面比算法和各家接法。

## 通用流水线

```mermaid
flowchart LR
    A["预训练"] --> B["中训练或长上下文"]
    B --> C["SFT"]
    C --> D["偏好对齐 RLHF 或 DPO"]
    D --> E["RLVR"]
    E --> F["Agentic RL"]
    F --> G["蒸馏到小模型"]
```

真实产品会跳步或并行。V4 用分域 SFT+GRPO 再 on-policy 蒸馏，替换 V3.2 的混合 RL。OLMo Think 是 SFT → DPO → RLVR。Nemotron 是 SFT → 多环境同步 GRPO → GenRM RLHF。

## 算法对照

| 算法 | 优势估计 | 价值模型 | Clip | 适用场景 |
| --- | --- | --- | --- | --- |
| PPO | GAE，要价值网络减基线 | 要，常与策略同规模 | 按 token 重要性比率 clip | 经典 RLHF。超参多，开源复现差 |
| DPO | 不用在线优势，直接在赢/输对上优化 | 不要 | 隐式在分类目标里 | 指令遵循、安全口径。Mixtral Instruct 官方 SFT+DPO |
| GRPO | 同题采一组答案，组内相对打分当基线 | 不要 | 按 token 比率 clip，近似 PPO | DeepSeek-R1 / V4 分域 RL。白话：一次出几份作业互相比较 |
| DAPO | 同 GRPO 组相对，另做动态采样 | 不要 | Clip-Higher：上下 clip 解耦 | 字节 Seed + 清华 AIR。[DAPO 论文](https://arxiv.org/abs/2503.14476) 在 Qwen2.5-32B 上公开复现 |
| GSPO | 用整段序列似然当重要性比率 | 不要 | 序列级 clip | Qwen 团队。[GSPO 博客](https://qwenlm.github.io/blog/gspo/) 称对 MoE 更稳，不必 Routing Replay |
| RLOO | 留一法：同组其他样本当基线 | 不要 | 实现各异 | 无价值网络的 REINFORCE 变体。公开旗舰主文较少当主算法 |
| CISPO | MiniMax-M1：裁重要性采样权重，不按 token 裁更新 | 视实现 | 裁 IS 权重 | M1 官方；M3 未写沿用，故 M3 行不填 CISPO |

IcePop 不是独立算法。GLM-5 在 GRPO 上区分训练策略与推理策略，去掉 KL，缓解训推不一致。

## 思考与非思考

[训练范式](../10-routes/training-paradigm.md) 已写开关产品形态。这里只补训练怎么融进同一套权重。

Qwen3 thinking fusion：同一权重，`enable_thinking` 或 `/think` `/no_think`。官方称质量随思考预算平滑上升。见 [Qwen3 博客](https://qwenlm.github.io/blog/qwen3/)。3.8 开源卡思考不可关；云 Max 可关。

DeepSeek-V3.1：模板切 Think / Non-Think。V4 三档：Non-think / Think High / Think Max。Max 评测上下文可到 384K。官方称相对 R1-0528 思考更短。

GLM-4.5 起 hybrid reasoning。K3 多档 reasoning-effort。MiniMax-M3：`thinking` 为 enabled / adaptive / disabled。Nemotron 用 `reasoning_budget` 在下一换行处截思考。

思考预算（thinking budget）：同一套权重，多花输出 token 换更高分。训练要同时见到短答和长链，否则关思考会忘格式、开思考会啰嗦。

## Agentic RL

环境：终端、浏览器、仓库、MCP 工具。奖励来自单测通过、页面是否到达、进程退出码，而不是聊天打分。

长程 reward：轨迹跨几百到几千次工具调用。稀疏奖励要逐步引导，否则无法归因。K3 用部分 rollout：不等最慢的轨迹结束就开优化，暂停的轨迹下轮接着跑；沙箱可恢复。官方称百万 token agentic RL 是一等基础设施目标。数字是厂商系统描述，外部很难同规模复现。

公开做法：

- K2：大规模 agent 数据合成 + 联合 RL。K2.5：PARL，只更新编排者、冻结子代理。K3：编码、通用 agent、推理多域、多努力档，再多教师 on-policy 蒸馏。
- GLM-5：Reasoning RL → Agentic RL → General RL；异步解耦生成与训练；全程 on-policy 跨阶段蒸馏防遗忘。5.3 是同 744B-A40B 基座的后训练迭代。
- MiniMax：M1 把 CISPO 和 512×H800 的 RL 周数写进论文。M3 强调从第一步混合模态和 MSA，Agent 数字是产品口径，训练算法未核实。
- DeepSeek-V4：分域专家含 agent，最后 on-policy 蒸馏收成一套权重。
- Nemotron 3 Nano：多环境同步 GRPO，环境进 NeMo Gym。
- Muse Glimmer：本地 agent；SFT + on-policy 蒸馏 + RL，算法名未给。

## 奖励

| 类型 | 怎么打分 | 适合 | 坑 |
| --- | --- | --- | --- |
| 可验证奖励 | 代码执行、数学最终答案、竞赛 0–1 | STEM、单测 | 覆盖不了投研判断 |
| 奖励模型 RM | 人排偏好训一个打分器 | 文风、安全 | 贵，易被拍马屁 |
| 生成式奖励模型 GenRM | 用生成模型当裁判，写出理由再打分 | 开放题 | 仍会奖励黑客 |
| Rubric | 事先写评分细则 | 过程分、多标准 | 细则本身要维护 |

Nemotron 对话质量用 [Qwen3-Nemotron GenRM](https://huggingface.co/nvidia/Qwen3-Nemotron-235B-A22B-GenRM)。DeepSeek-R1 数学和代码走可验证奖。不可验证的合规口径至今仍要人或更强模型。

## 蒸馏

DeepSeek-R1：约 80 万条自生成样本，对 Qwen2.5 与 Llama 3 稠密小模型做仅 SFT、不再 RL。官方称对 Qwen2.5-32B，直接蒸馏优于在小模型上自己做 RL。见 [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1/)。

Muse Glimmer：学生 30B，教师 Muse Spark。预训练对 Spark 输出做 logit 蒸馏；中训练加长上下文与 agent 轨迹；后训练 SFT + on-policy 蒸馏 + RL。见 [Muse Glimmer 博客](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)。

Llama 4 Maverick：预训练期与仍在训练的 Behemoth 共蒸馏。

Gemma 3 技术报告写全系列知识蒸馏。Gemma 4 模型卡没写同样一句话，是否蒸馏标未核实。

GLM-5 / DeepSeek-V4 / K3 都把 on-policy 蒸馏当「多专家收成一套权重」的最后一步，对象是同尺寸统一模型，不是 8B 小模型。

## 逐厂商流水线

| 厂商 | 预训练之后 | 对齐 / RL | 思考 | Agent | 蒸馏 |
| --- | --- | --- | --- | --- | --- |
| DeepSeek | V3.1 续训约 840B 做长上下文；V4 原生 1M | 分域 SFT + GRPO，再 on-policy 蒸馏 | 双模，V4 三档 | V3.2 起工具循环；V4 分域含 agent | R1 蒸馏 Qwen/Llama 小模型 |
| Qwen | Qwen3 三阶段见 [预训练配方](./pretraining-recipe.md)；3.5/3.8 总量未核实 | 官方强调大规模 RL；公开算法是 GSPO。3.5/3.8 是否 GSPO 未核实 | 3 可开关；3.8 开源卡常开 | 云上工具；开源卡能力以卡为准 | 小尺寸 Dense 共用后训练配方 |
| Kimi | K3 上下文 8K→1M；token 未核实 | 多域、多努力档 RL，算法跟 K2.5 文；具体名未在 K3 文点明 | 多档 effort | 百万 token 轨迹 + 可恢复沙箱 | 多教师 on-policy 蒸馏收统一模型 |
| GLM | 28.5T 基座含中训练 4K→200K | GRPO + IcePop；Reasoning → Agentic → General | hybrid | 异步 agent RL | 跨阶段 on-policy 蒸馏 |
| MiniMax | M3 原生多模态；token 未核实 | M1 用 CISPO；M3 未核实 | enabled / adaptive / disabled | 产品强调编码与 cowork | 未核实 |
| 混元 Hy4 | token 未核实 | 未核实 | 未在本卡展开 | 未核实 | 内置 MTP 当投机草稿 |
| Meta Llama 4 | Scout 40T / Maverick 22T，先 256K | 未核实完整 RL 名 | 非思考 herd | 未作开源 agent 旗舰 | Maverick 共蒸馏自 Behemoth |
| Meta Muse | Spark → Glimmer logit 蒸馏 | SFT + on-policy 蒸馏 + RL | 系统提示控制强度 | 本地 agent | 核心就是蒸馏 |
| Mistral | Large 3 token 未核实 | Mixtral Instruct 是 SFT+DPO；Large 3 未核实 | Small 4 有 reasoning_effort | 编码线在 Devstral，不在本卡 | Eagle 草稿仓 |
| Google Gemma 4 | token 未核实 | 未核实 | 系统提示 think 控制符 | 非 agent 旗舰 | Gemma 3 曾蒸馏；Gemma 4 未核实 |
| OpenAI gpt-oss | token 未核实 | 后训练含 MXFP4 量化 | 有推理档 | 未核实 | 未核实 |
| NVIDIA | 25T + 121B 长上下文 | 同步 GRPO + GenRM RLHF | reasoning_budget | NeMo Gym 多环境 | 未核实到小模型 |
| Ai2 OLMo 3 | 5.50T 三阶段 | Think 路径 SFT → DPO → RLVR | Think 另仓 | 非主卖点 | 不走闭源教师 |
| Microsoft Phi-4 | 9.8T | SFT + 迭代 DPO | 非思考 14B | 否 | 合成数据路线，不是 R1 式轨迹蒸馏 |

## 和别人比

- DeepSeek 把 GRPO 做成可蒸馏事件，再收进 V 系列双模。不要按「等 R2」选型。
- Qwen 把思考开关和 GSPO 写成家族工艺；3.8 开源卡与云 Max 不是同一份货。
- Kimi 后训练重心在百万 token 环境，不报预训练 token。
- GLM 把 agent 工程和国产芯片适配写进基座论文。
- OLMo 把 SFT/DPO/RLVR 的数据和代码放出来，分数不是第一目标。

## 工程上怎么用

- 分类、抽取、合规关键词：关思考，用蒸馏 8B–32B。见 [训练范式](../10-routes/training-paradigm.md)。
- 仓库编码：开思考 + 单测奖励。这是 RLVR 对口域。
- 自建 Agentic RL 成本在沙箱和回放。没有稳定环境，换算法名词没用。
- 选权重先看许可证，再看流水线是否匹配任务。Hy4 有 MTP 草稿，不等于有公开 RL 配方。
- DPO 足够多数指令遵循。不要默认上 PPO。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 监督微调 | SFT | 用问答对教格式 |
| 人类反馈强化学习 | RLHF | 人排偏好，训奖励模型，再优化策略 |
| 直接偏好优化 | DPO | 跳过奖励模型，直接在赢/输对上学习 |
| 可验证奖励强化学习 | RLVR | 对就是 1、错就是 0 |
| 组相对策略优化 | GRPO | 一组答案内部比较 |
| 序列级策略优化 | GSPO | 按整段话而不是每个字 clip |
| 在线策略蒸馏 | on-policy distillation | 学生跟当前自己采样的轨迹学教师 |
| 思考预算 | thinking budget | 允许多长的思考链 |
| 生成式奖励模型 | GenRM | 让模型写评语再打分 |
| 评分细则 | rubric | 事先写好的打分表 |

## 来源

- [训练范式](../10-routes/training-paradigm.md)
- [DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1/)
- [DeepSeek-V3.1 发布](https://www.deepseek.com/en/news/deepseek-v3-1/)
- [DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)
- [Qwen3 博客](https://qwenlm.github.io/blog/qwen3/)
- [GSPO 博客](https://qwenlm.github.io/blog/gspo/)
- [DAPO 论文](https://arxiv.org/abs/2503.14476)
- [Kimi K2 论文](https://arxiv.org/abs/2507.20534)
- [Kimi K3 论文](https://arxiv.org/abs/2607.24653)
- [GLM-5 论文](https://arxiv.org/abs/2602.15763)
- [Nemotron 3 Nano 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
- [Muse Glimmer 博客](https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model)
- [Mixtral of experts](https://mistral.ai/news/mixtral-of-experts/)
- [OLMo 3 32B 模型卡](https://huggingface.co/allenai/Olmo-3-1125-32B)
- [Phi-4 模型卡](https://huggingface.co/microsoft/phi-4)
