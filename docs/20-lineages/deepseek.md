# DeepSeek：从潜向量缓存到分阶段计算

[V4 Flash](../30-model-cards/deepseek-v4-flash.md) 通过两种压缩尺度减少历史位置。[V4.1 Flash 1214](../30-model-cards/deepseek-v4.1-flash-1214.md) 进一步将全局 KV 的生成移到因果编码器一侧。长文档预填充和逐 token 解码经过的计算路径不同，比较成本时需分别统计输入和输出。

## 演进图

```mermaid
timeline
    title DeepSeek 从稠密基座到 V4
    2023 : LLM 67B 稠密基座
    2024 : V2 引入 MLA 与细粒度 MoE : V3 做到 671B 激活 37B
    2025 : R1 用可验证奖励练出思考 : V3.1 思考与非思考一体 : V3.2 上稀疏注意力
    2026 : V4-Pro 1.6T 激活 49B : V4-Flash 284B 激活 13B
```

```mermaid
flowchart LR
    A["稠密 67B 太贵"] --> B["MLA 压缩 KV"]
    B --> C["DeepSeekMoE 稀疏算力"]
    C --> D["R1 把思考练出来"]
    D --> E["双模收进 V 系列"]
    E --> F["V4 用压缩加稀疏扛 1M"]
```

## 正文：每一代在解上一代的什么题

### LLM 67B：先证明自己能训稠密大模型

[DeepSeek LLM](https://github.com/deepseek-ai/DeepSeek-LLM) 于约 2023-11-29 开源 7B / 67B。官方称从零训了约 2T token，上下文 4K。代码是 MIT，权重要走 [DeepSeek License](https://github.com/deepseek-ai/DeepSeek-LLM/blob/main/LICENSE-MODEL)。

这一代解决的是「有没有自家基座」。没解决的是：稠密 67B 训练贵、推理时 KV 缓存（Key-Value cache，白话：每多一个字都要记住前面所有字的钥匙）随长度线性涨。

### V2：MLA 和 DeepSeekMoE，把贵从根上砍

[GitHub 官方 News](https://github.com/deepseek-ai/DeepSeek-V2) 写 2024.05.06 发布 DeepSeek-V2。[论文 arXiv:2405.04434](https://arxiv.org/abs/2405.04434) 2024-05-07 提交。官方规格：236B 总参、每 token 激活 21B、上下文 128K。

多头潜在注意力（Multi-head Latent Attention，MLA）：不存完整 KV，先压成一段潜向量再展开。官方称相对 67B，KV 缓存降 93.3%，最大生成吞吐约 5.76 倍，训练成本省 42.5%。

DeepSeekMoE：除第一层外，前馈改成细粒度专家；共享专家保公共能力，路由专家按 token 挑人干活。白话：仓库很大，每次只叫几位专员。

这一代定下 DeepSeek 的主线：**先改结构，再堆规模**。

### V3：同一套骨架放大，加上 FP8 和 MTP

[DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) 仓库约 2024-12-26 创建，[技术报告](https://arxiv.org/abs/2412.19437) 2024-12-27。官方：671B 总参、激活 37B、上下文 128K。Hugging Face 上写 685B，是因为多了约 14B 的多 token 预测（Multi-Token Prediction，MTP，白话：一次试着猜后面好几个字）模块。

新东西有三件：

1. 无辅助损失的负载均衡，少为了「专家别偷懒」而扭曲学习信号。
2. FP8 混合精度训练，官方称全流程约 2.788M H800 GPU 小时。
3. MTP 既当训练目标，也给后面投机解码留接口。

权重仍走 DeepSeek License，不是 MIT。V3 把 V2 的结构证明成「可以再大一个数量级」。

### R1：思考不必另起炉灶，但要可自动判对

[DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1/) 仓库 2025-01-20 创建，[论文 arXiv:2501.12948](https://arxiv.org/abs/2501.12948) 2025-01-22。基座是 V3-Base，规格仍是 671B / 37B / 128K。权重改为 MIT。

可验证奖励强化学习（Reinforcement Learning with Verifiable Rewards，RLVR）：数学、代码、竞赛题对就是 1、错就是 0，不必人类写思考过程。

分组相对策略优化（Group Relative Policy Optimization，GRPO）：同一题采样一组答案，用组内分数当基线，省掉和策略一样大的评论家网络。

R1-Zero 纯 RL，会自我反思，也出现语言混用、死循环。R1 加冷启动数据后再 RL，并蒸馏到 Qwen / Llama 稠密小模型。

2025-05-28 还有 R1-0528 更新。R1 证明：思考可以被激励出来，也可以被蒸馏走。它留下的产品问题是——用户要在「聊天模型」和「推理模型」两套 API 之间选。

### V3.1：思考和非思考收成一个模型

[官方新闻](https://www.deepseek.com/en/news/deepseek-v3-1/) 写 2025-08-21。同一套权重，改聊天模板就能切 Think / Non-Think。API 上 `deepseek-chat` 对应非思考，`deepseek-reasoner` 对应思考。官方称 V3.1-Base 在 V3 上续训约 840B token 做长上下文。2025-09-21 再发 [V3.1-Terminus](https://www.deepseek.com/en/news/v3-1-terminus/)，修中英混杂和 Agent 稳定性。

这一代解决 R1 留下的「两套模型」：思考变成开关，不是另一份权重。

### V3.2：DSA，先在长上下文上省注意力

[V3.2-Exp](https://www.deepseek.com/en/news/v3-2-exp/) 2025-09-29，在 Terminus 上引入 DeepSeek 稀疏注意力（DeepSeek Sparse Attention，DSA）：用索引器挑重要 token，不再对所有位置做稠密注意力。官方称质量和 Terminus 持平，API 价降 50% 以上。

[正式 V3.2](https://www.deepseek.com/en/news/deepseek-v3-2/) 2025-12-01，骨架仍是 DSA，后训练加强推理和工具调用；同期有 API-only 的 V3.2-Speciale。V3.2 把「思考进工具循环」做成产品能力。

### V4：CSA + HCA、mHC、Muon，默认 1M

[V4 Preview](https://www.deepseek.com/en/news/v4-preview/) 2026-04-24。官方两档：

- V4-Pro：1.6T 总参、激活 49B
- V4-Flash：284B 总参、激活 13B

两者默认 1M 上下文，思考 / 非思考双模。权重 MIT。指令档官方写专家用 FP4、其余多用 FP8。

压缩稀疏注意力（Compressed Sparse Attention，CSA）：先约 4× 压缩，再做类似 DSA 的 top-k。重度压缩注意力（Heavily Compressed Attention，HCA）：约 128× 压缩后做稠密注意力。近端再留滑动窗口。官方称 1M 下 Pro 单 token 推理 FLOP 约为 V3.2 的 27%，KV 约为 10%。数字来自厂商，第三方同协议复现标未核实。

流形约束超连接（Manifold-Constrained Hyper-Connections，mHC）：用双随机矩阵约束多残差流，稳定超深 MoE。[论文](https://arxiv.org/abs/2606.19348) 写训练主体用 Muon 优化器，嵌入、预测头、部分归一化仍用 AdamW。预训练官方称 V4-Flash 32T、V4-Pro 33T。同一篇论文写细粒度 EP 在 NVIDIA GPU 与华为昇腾 NPU 上都验证过。验证 ≠ 预训练集群是昇腾。昇腾侧口径见 [国产加速卡](../60-hardware-kernels/domestic-accelerators.md)。

约 2026-07-31 的 V4-Flash-0731 在同结构上加强 Agent，并带投机解码模块。截稿时按「R 系列继任」去找 R2，会找错产品。

### R2 没有单独落地

到 2026-09-16，官方 API、Hugging Face、GitHub 都没有名为 R2 的模型卡或模型 ID。[路透](https://www.reuters.com/world/china/deepseek-r2-launch-stalled-ceo-balks-at-progress-information-reports-2025-06-26/) 2025-06-26 转述 The Information：管理层不满意进度，发布时点未定。后续芯片与延期报道是二手来源。

能核实的只有：R2 未作为独立旗舰发布。思考能力被收进 V3.1 双模和 V4，是产品观察，不是官方声明，标未核实。

## 关键数字表

| 版本 | 总参 / 激活 | 上下文 | 许可证 | 发布日期 | 架构特点 |
| --- | --- | --- | --- | --- | --- |
| LLM 67B | 67B / 67B | 4K | DeepSeek License | 约 2023-11-29 | 稠密 GQA |
| V2 | 236B / 21B | 128K | DeepSeek License | 2024-05-06 | MLA + DeepSeekMoE |
| V3 | 671B / 37B | 128K | DeepSeek License | 2024-12-26/27 | FP8、MTP、无辅损均衡 |
| R1 / R1-Zero | 671B / 37B | 128K | MIT | 2025-01-20 | RLVR + GRPO，可蒸馏 |
| V3.1 / Terminus | 671B / 37B | 128K | MIT | 2025-08-21 / 09-21 | 思考非思考一体 |
| V3.2-Exp / V3.2 | 671B / 37B | 128K | MIT | 2025-09-29 / 12-01 | DSA |
| V4-Pro | 1.6T / 49B | 1M | MIT | 2026-04-24 | CSA+HCA、mHC、Muon |
| V4-Flash | 284B / 13B | 1M | MIT | 2026-04-24 | 同结构小激活档 |

V4-Flash 的 Hugging Face safetensors 计参 290.9B，比官方骨干 284B 多出的是 MTP 层。V3.1 及之后的 MIT 以各模型卡为准；V3 本体权重仍是 DeepSeek License。

## 和别人比

- 相对 Qwen：DeepSeek 尺寸少、许可证后期更干净（MIT），生态工具和全尺寸家族不如 Qwen。
- 相对 Kimi：K3 总参更大、许可证不是 MIT；DeepSeek 更早把 MLA / 稀疏注意力写成可复用论文。
- 相对 GLM：GLM-5 走 Agent 工程叙事并吸收 DSA；DeepSeek 自己迭代 CSA/HCA，不靠产品套件说话。
- 相对 MiniMax / 混元：V4 和 Hy4、M3 都在抢 1M + 稀疏注意力；DeepSeek 的 Flash 档激活更小，更像默认推理引擎。
- 相对闭源：编码和 STEM 常进独立 harness 第一梯队；计算机使用、安全闸门、办公 Agent 产品仍弱。

## 工程上怎么用

1. 默认推理用 V4-Flash；仓库级编码、难推理用 V4-Pro。不要等 R2。
2. 私有化看激活量和专家通信，不要只看「1.6T」。Flash 的 13B 激活才是日常账单。
3. 1M 是规格。长文档仍要检索加强制引用，不要把整本尽调包无结构塞进去。
4. 思考模式的成本在输出 token。设延迟和 token 双上限，默认非思考或低思考。
5. 选权重先看许可证：V3 是 DeepSeek License，R1 / V3.2 / V4 是 MIT。法务不要写成「全家 MIT」。

## 来源

- [DeepSeek LLM GitHub](https://github.com/deepseek-ai/DeepSeek-LLM)
- [DeepSeek-V2 GitHub](https://github.com/deepseek-ai/DeepSeek-V2)
- [DeepSeek-V2 论文 arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V3 GitHub](https://github.com/deepseek-ai/DeepSeek-V3)
- [DeepSeek-V3 技术报告 arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [DeepSeek-R1 GitHub](https://github.com/deepseek-ai/DeepSeek-R1/)
- [DeepSeek-R1 论文 arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- [DeepSeek-V3.1 发布](https://www.deepseek.com/en/news/deepseek-v3-1/)
- [DeepSeek-V3.1-Terminus](https://www.deepseek.com/en/news/v3-1-terminus/)
- [DeepSeek-V3.2-Exp](https://www.deepseek.com/en/news/v3-2-exp/)
- [DeepSeek-V3.2](https://www.deepseek.com/en/news/deepseek-v3-2/)
- [DeepSeek-V4 Preview](https://www.deepseek.com/en/news/v4-preview/)
- [DeepSeek-V4 论文](https://arxiv.org/html/2606.19348)
- [国产加速卡](../60-hardware-kernels/domestic-accelerators.md)
- [DeepSeek-V4-Flash Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- [DeepSeek-V4 transformers 文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
- [路透：R2 发布受阻报道](https://www.reuters.com/world/china/deepseek-r2-launch-stalled-ceo-balks-at-progress-information-reports-2025-06-26/)
