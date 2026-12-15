# 训练范式：从 Scaling Law 到 Agentic RL

**一句话：** 开源模型的能力跃迁，2024 年前主要靠堆预训练 token；2025–2026 年主杠杆改成可验证奖励的强化学习、可开关的思考预算，以及在沙箱里跑工具的 Agentic RL。

**白话类比：** 预训练是读完图书馆。SFT/RLHF 是请人教礼貌和答题格式。RLVR 是把会自动批改的卷子发给模型刷。Agentic RL 则把模型关进机房：让它改代码、跑单测、开浏览器，对了给糖，错了重来。

## 演进图

```mermaid
flowchart LR
    A["预训练交叉熵"] --> B["SFT 学格式"]
    B --> C["RLHF 或 DPO"]
    C --> D["RLVR 可验证奖"]
    D --> E["思考预算开关"]
    E --> F["Agentic RL 环境奖"]
    F --> G["蒸馏到小模型"]
```

```mermaid
timeline
    title 开源后训练主线
    2020 : Scaling Law 预训练
    2022 : RLHF 对话产品
    2023 : DPO 降对齐成本
    2025 : R1 GRPO 与思考开关
    2026 : 百万 token Agentic RL
```

## 正文

### 预训练 Scaling Law：把世界先装进权重

规模定律（Scaling Law）：损失随参数、数据、算力近似幂律下降。开源侧 Qwen、DeepSeek、Kimi、混元 2025–2026 仍在扩预训练：V4-Flash 32T、V4-Pro 33T（[DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)），GLM-5 称 28.5T，K2 称 15.5T。

做了什么：交叉熵语言建模，学知识和句法。

为什么：没有世界知识，后面的 RL 只能在空壳上刷技巧。

带来什么：模型会续写，不会听指令，也不会拒绝。高质量人类文本接近耗尽是行业共识；开源实验室的对策是继续预训练，但**代际差越来越不由这一步单独解释**。

### SFT + RLHF：学会听人话

监督微调（Supervised Fine-Tuning, SFT）：用「问题–回答」教格式。人类反馈强化学习（RLHF）：人排偏好，训练奖励模型，再用 PPO 一类算法更新策略。

做了什么：ChatGPT 式对话在开源复刻（Llama 2-Chat、Qwen-Chat）。

为什么：预训练目标不是「按用户意图回答」。

带来什么：能用，但贵、不稳定，容易拍马屁。开源团队很难养大规模标注农场，这推动了下一阶段。

### DPO / RLAIF：少用人打分

直接偏好优化（Direct Preference Optimization, DPO）：跳过奖励模型，直接在「赢/输」对上优化。Mixtral Instruct 官方写明用了 SFT+DPO。RLAIF 用模型当裁判，进一步降成本。

做了什么：对齐从「实验室工艺」变成中小团队可做。

为什么：PPO+奖励模型超参多，开源复现差。

带来什么：指令遵循变好。奖励黑客仍在：模型会找捷径讨好裁判，而不是把题做对。不可验证的文风、合规口径，至今仍要人类或更强模型当奖。

### RLVR：能自动判对的任务，用强化学习「练出」推理

可验证奖励强化学习（Reinforcement Learning with Verifiable Rewards, RLVR）：数学最终答案、代码单测、编程竞赛给 0–1 奖，不靠人类品味。

[DeepSeek-R1（2025-01-20）](https://github.com/deepseek-ai/DeepSeek-R1/) 是开源侧最清楚的一次。R1-Zero 在 V3-Base 上**不经 SFT** 做大规模 RL，使用 GRPO（Group Relative Policy Optimization，组相对策略优化）：同题采样一组答案，组内相对打分，省掉单独价值网络。白话：一次出几份作业，互相比较，好的加分。R1 再加冷启动 SFT，解决乱码和中英混杂。

做了什么：证明长思维链可以被 RL 激励出来，不必先有闭源 o1 的工艺。

为什么：STEM 和代码有标准答案，奖励密集、可复制。

带来什么：竞赛数学/代码跳升；输出 token（思考过程）变成新成本。RLVR **覆盖不了**没有自动判据的投研判断。

### 思考预算 / 思考开关：同一权重，换推理算力

[Qwen3（2025-04-29）](https://qwenlm.github.io/blog/qwen3/) 把思考模式与非思考模式做进同一套权重：`enable_thinking` 或提示词 `/think`、`/no_think`。官方称质量随思考预算平滑上升。

[DeepSeek-V3.1（2025-08-21）](https://www.deepseek.com/en/news/deepseek-v3-1/)：一个模型两种模式，API 上 `deepseek-chat` 非思考、`deepseek-reasoner` 思考。官方称相对 R1-0528，思考更短。V4 继续双模，并有 Pro-Max 最高思考档。

GLM-4.5 同样 hybrid reasoning。K3 官方写明多档 reasoning-effort。

做了什么：把 o1 式「先想再答」从独立产品收进开关。

为什么：简单问答付思考 token 是浪费；难题不开思考会掉点。

带来什么：延迟和账单随开关变化。默认应对齐产品：分类/抽取关思考，编码/数学开中档。

### Agentic RL：奖励来自环境，不来自聊天偏好

Agentic RL：模型在终端、浏览器、仓库、MCP 工具里行动，用单测通过、页面是否到达、脚本是否退出 0 当奖。过程往往还要「逐步引导」，否则稀疏奖励无法归因。

K2 论文已写大规模 agentic 数据合成 + 联合 RL。[K3 论文](https://arxiv.org/html/2607.24653v1) 把 **million-token agentic RL** 写成基础设施一等目标：部分 rollout、外部 KV 保留、可恢复微虚拟机沙箱。官方称 checkpoint/resume 可到百毫秒级。这是厂商系统描述，外部很难复现同等规模。

V3.2 论文同时强调大规模 agentic 任务合成，把推理嵌进工具循环。

做了什么：训练目标从「下一 token」改成「任务是否完成」。

为什么：聊天 RL 教不会「改完代码要跑测试」。

带来什么：编码 Agent 2026 年可进有人值守生产。长程办公/计算机使用仍远未过关；失败主因是状态漂移，不是窗口不够。开源公开 OSWorld 数字少，整体落后闭源，这里只点一句。

### 蒸馏：把大模型的推理轨迹交给小模型

R1 用约 80 万条自生成样本，对 Qwen2.5 与 Llama 3 稠密小模型做 **仅 SFT、不再 RL** 的蒸馏，得到 1.5B/7B/8B/14B/32B/70B。[官方表](https://github.com/deepseek-ai/DeepSeek-R1/)：32B 蒸馏在当时密模型推理榜靠前。论文写：对 Qwen2.5-32B，直接蒸馏优于在小模型上自己做 RL。

做了什么：把「思考方式」当数据，而不是把 671B 再训一遍。

为什么：专有云和边缘需要 8B–32B。

带来什么：2026 年的默认形态是「云上 2T MoE + 本地蒸馏 Dense」。蒸馏继承教师的思考格式，也继承其幻觉模式。

## 关键数字表

| 阶段 | 代表 | 日期 | 关键机制 | 许可证 |
| --- | --- | --- | --- | --- |
| 预训练 | DeepSeek-V3 14.8T；V4-Flash 32T、V4-Pro 33T | 2024–2026 | 交叉熵 | 见各模型卡 |
| SFT+DPO | Mixtral Instruct | 2023-12 | 偏好对 | Apache 2.0 |
| RLVR | DeepSeek-R1 / R1-Zero | 2025-01-20 | GRPO + 可验证奖 | 代码 MIT；权重见模型卡 |
| 思考开关 | Qwen3 | 2025-04-29 | `/think` 与硬开关 | Apache 2.0 |
| 双模收编 | DeepSeek-V3.1 | 2025-08-21 | chat / reasoner | 见 V3 系列许可 |
| Agentic RL | Kimi K3 | 2026-07 | 百万 token 轨迹 + 沙箱 | Kimi K3 License |
| 蒸馏 | R1-Distill 1.5B–70B | 2025-01 | 80 万条 SFT | 随基座许可 |

Qwen3.5 官方强调后训练与强化学习规模，具体 RL 小时数 **未核实**。K3「2.5× 缩放效率」是相对 K2 的厂商自报。

## 和别人比

- DeepSeek：把 RLVR 做成可蒸馏的开源事件，再把 R 系列能力收进 V3.1/V4 双模。不要按「等 R2」选型。
- Qwen：同一套权重上做思考开关，小模型 Dense 与大模型 MoE 共用后训练配方，生态工具最多。
- Kimi：后训练重心在 agent 轨迹和百万 token 环境，而不是再发一个纯聊天模型。
- GLM：从 4.5 起把 hybrid thinking 当 Agent 工程的默认，而不是竞赛数学专用。
- 闭源同期用 `reasoning_effort` 卖思考预算；开源用模板开关实现同一件事，计费颗粒度更粗。

## 工程上怎么用

- 内部分类、抽取、合规关键词：关思考，用蒸馏 8B–32B。
- 仓库编码：开思考 + 单测奖励；这是 RLVR 真正对口的域。
- 投研综述没有自动判据，不要指望纯 RLVR。要检索、引用、人审。
- 开思考等于买输出 token。设延迟和费用双上限；默认中档。
- 自建 Agentic RL 成本在沙箱和回放，不在算法名词。没有稳定环境，GRPO 帮不上忙。

## 来源

- [DeepSeek-R1 GitHub / 论文](https://github.com/deepseek-ai/DeepSeek-R1/)
- [DeepSeek-R1 论文 HTML](https://arxiv.org/html/2501.12948v1)
- [Qwen3 发布博客（2025-04-29）](https://qwenlm.github.io/blog/qwen3/)
- [DeepSeek-V3.1 Release（2025-08-21）](https://www.deepseek.com/en/news/deepseek-v3-1/)
- [Mixtral of experts](https://mistral.ai/news/mixtral-of-experts/)
- [Kimi K2 论文](https://arxiv.org/html/2507.20534)
- [Kimi K3 论文](https://arxiv.org/html/2607.24653v1)
- [Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)
- [DeepSeek-V4 论文](https://arxiv.org/html/2606.19348)
- [GLM-4.5 博客](https://z.ai/blog/glm-4.5)
- [Qwen3.5 博客](https://qwen.ai/blog?id=qwen3.5)
