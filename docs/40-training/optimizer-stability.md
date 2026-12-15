# 优化器与训练稳定性

**一句话：** 万亿 MoE 先要训练不炸；AdamW 仍是默认，Muon / MuonClip 在 Kimi 与 DeepSeek V4、GLM-5 上成为公开配方，负载均衡从辅助损失改成偏置或分位数。

**白话类比：** 优化器是油门和刹车。AdamW 稳但费步数。Muon 把每次更新掰正，跑得快，但方向盘一抖注意力分数就会爆。Kimi 给方向盘加了限幅。

阶段词汇见 [训练范式](../10-routes/training-paradigm.md)。

## 演进图

```mermaid
flowchart TD
    G["梯度矩阵"] --> M["Muon 正交化更新"]
    M --> Q{"注意力 logit 是否爆炸"}
    Q -->|"K2 会"| C["QK-Clip 缩放 Q 与 K"]
    Q -->|"V4 用 RMSNorm"| S["不需要 QK-Clip"]
    C --> U["写出新权重"]
    S --> U
```

## AdamW 与 Muon

AdamW：对每个参数维护一阶、二阶动量，再做权重衰减。白话：记住最近坡度有多陡，别一步迈太大。[DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) 官方：`β1=0.9`，`β2=0.95`，`weight_decay=0.1`；Adam 的一、二阶矩用 BF16，主权重和梯度仍 FP32。

Muon：对二维权重矩阵做正交化更新，而不是把矩阵摊平当一堆标量。白话：每次更新先摆正方向，再迈步。K2、V4、GLM-5 都公开用了。

[Kimi K2 论文](https://arxiv.org/abs/2507.20534) 官方：Muon 比 AdamW 更吃 token，但注意力 logit 会爆。他们在 Muon 更新后缩放 Q/K 投影，做成 MuonClip，并称预训练零 loss spike。

[DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348) 官方：主体 Muon；嵌入、预测头、mHC 的静态偏置与门控、全部 RMSNorm 仍 AdamW。注意力查询和 KV 上 RMSNorm，所以不用 QK-Clip。Flash 峰值学习率 `2.7e-4`，Pro `2.0e-4`；Muon momentum 0.95，更新 RMS 缩放到 0.18，以便沿用 AdamW 学习率。

[Kimi K3 论文](https://arxiv.org/abs/2607.24653) 官方：矩阵参数用 Per-Head Muon，按头切块做 Newton–Schulz，避免大梯度头抢走更新；并保留 K2 的权重裁剪。总量、GPU 小时未给。

[GLM-5 论文](https://arxiv.org/abs/2602.15763) 官方：Muon Split，把 MLA 的上投影按头切开再正交化；称注意力 logit 稳定，不必再 clip。

Nemotron 3 Nano 官方 [预训练文档](https://docs.nvidia.com/nemotron/latest/nemotron/nano3/pretrain.html)：AdamW，`β1=0.9`，`β2=0.95`，`weight_decay=0.1`。

## 学习率调度

余弦（cosine）：从峰值平滑降到接近 0。像把油门一路松到底。

WSD（warmup-stable-decay）：先升温，中间长时间恒定，再衰减。DeepSeek-V3 是典型 WSD 再加末段两档常数。Nemotron 3 Nano 模型卡写明 WSD：8B token warmup，峰值 `1e-3`，最小 `1e-5`。

多阶段 LR：换课程就换学习率。V4 大部分时间恒定，末期余弦降 10 倍。Qwen3 的 S2 提高知识密度时也会衰减，见 [Qwen3 技术报告](https://arxiv.org/abs/2505.09388)。

Warmup 步数：V3 / V4 都是前 2000 步线性升温。K3 官方 1% 线性 warmup。

Batch size ramp：V3 从 3072 升到 15360 序列。V4-Flash 升到 75.5M token/批，Pro 升到 94.4M token/批。Nemotron 主训练固定 3072 序列。

## 损失尖峰

Loss spike：损失突然跳上去。白话：车轮打滑。

常见处理：

- 回滚到上一个干净 checkpoint，换随机种子或跳过该 batch。
- 梯度裁剪。V3 官方 clip norm 1.0。
- z-loss：给 logits 加一个很小的平方惩罚，防止输出头数值爆炸。Switch Transformer 一类 MoE 用过。DeepSeek V3/V4 公开材料没写自己用 z-loss。
- 从结构上消尖峰。V4 官方称回滚只能暂避，根子在 MoE 离群值和路由正反馈；他们用打断路由恶性循环、压制异常值两套经验办法，理论仍开放。

V3 官方称全程没有不可恢复的 loss spike，也没有回滚。V4 明确写遇到了不稳定性。K2 官方称 MuonClip 后零 spike。三家不要写成同一句话。

## MoE 负载均衡

专家坍缩（routing collapse）：少数专家抢走几乎所有 token，其余专家学废。

辅助损失（auxiliary loss）：额外一项损失，逼每条序列或每个 batch 上专家负载平均。太大了会扭曲主任务。

DeepSeek 无辅助损失偏置法：给每个专家一个偏置 `b_i`，只参与选 top-k，不进门控输出。整 batch 过载就减小偏置，欠载就加大。V3 另外加一项极小的序列级平衡损失，防止单条序列极端不均。V4 沿用，偏置更新速度 0.001，序列平衡损失权重 0.0001。

K3 用 Quantile Balancing：用路由分数的分位数当门槛，一次前向定偏置，不再慢慢调辅助损失。官方称近千专家时旧的无辅损偏置不好使。

Nemotron 3 Nano 官方写采用 DeepSeek 的 aux-loss-free。

GLM-5.3 路由字段是 `noaux_tc`，见 [GLM-5.3 模型卡](../30-model-cards/glm-5.3.md)。

## MTP

多 token 预测（Multi-Token Prediction，MTP）：当前位置除了猜下一个字，再串行猜后面几个字。训练信号更密，推理时可当投机解码的草稿层。

V3 / V4：深度 1，推理可丢掉 MTP，主模型独立工作。V4 损失权重多数时间 0.3，衰减开始后 0.1。

Hy4-preview：`mtp_loss_factor=0.1`；serving 用 3 个投机 token，见 [Hy4 模型卡](../30-model-cards/hy4-preview.md)。

GLM-5：训练时共享 3 层 MTP 参数，减轻草稿显存，提高接受长度。

投机解码（speculative decoding）：草稿模型先猜一串，主模型并行验收。MTP 模块正好能当草稿。没有 MTP 也可以另训草稿，如 Muse 的 DFlash。

## 逐模型对照

| 模型 | 优化器 | LR 调度 | 负载均衡 | 已公开的稳定性手段 |
| --- | --- | --- | --- | --- |
| OLMo 3 32B | 未核实 | 未核实 | 稠密，无路由 | 开放 checkpoint，可回放 |
| DeepSeek-V4-Flash / Pro | Muon 主体 + AdamW 嵌入头与 RMSNorm | warmup 2000 步，长恒定，末期余弦 | 无辅损偏置 + 序列平衡损失 0.0001 | 不用 QK-Clip；官方写清 MoE 离群值与路由正反馈 |
| Gemma 4 | 未核实 | 未核实 | 26B-A4B 有 MoE，方案未核实 | 未核实 |
| Llama 4 Maverick / Scout | 未核实 | 未核实 | 未核实 | Scout 开 `use_qk_norm` |
| Muse Glimmer | 未核实 | 未核实 | 稠密 | 未核实 |
| Phi-4 | 未核实 | 未核实 | 稠密 | 未核实 |
| MiniMax-M3 | 未核实 | 未核实 | 未核实 | 未核实 |
| Mistral Large 3 | 未核实 | 未核实 | 未核实 | 未核实 |
| Kimi-K3 | Per-Head Muon + K2 权重裁剪 | 余弦 + 1% warmup | Quantile Balancing | 按头正交化，避免大头主导 |
| Nemotron 3 Nano | AdamW | WSD，8B token warmup | DeepSeek aux-loss-free | 未核实更多 |
| gpt-oss-120b | 未核实 | 未核实 | 未核实 | 注意力汇是推理结构，不是训练稳定性手段 |
| Qwen3.5 / 3.8 | 未核实 | 家族上 Qwen3 多阶段；本卡未核实 | 未核实 | 未核实 |
| Hy4-preview | 未核实 | 未核实 | 未核实 | 未核实 |
| GLM-5.3 | Muon Split | 未核实完整表 | `noaux_tc` | 官方称 logit 稳定、不必 clip |

K2 不在 18 卡内，但是 MuonClip 的出处。对照时把它当前史，不要填进 K3 的 token 栏。

## 和别人比

- DeepSeek V3 用 AdamW 把 14.8T 跑稳；V4 改 Muon，承认尖峰，不用 QK-Clip。
- Kimi 先在 K2 发明 QK-Clip，K3 改成按头 Muon，负载均衡换分位数。
- GLM-5 的 Muon Split 和 K3 的 Per-Head Muon 是同一类想法：别让一个头的尺度带崩整张投影。
- NVIDIA 小 MoE 仍公开 AdamW + WSD，配方能复现。
- 多数权重卡不写优化器。缺了就写未核实，不要默认 AdamW。

## 工程上怎么用

- 自训稠密或中小 MoE，AdamW + clip 1.0 仍是可复现基线。
- 上 Muon 必须同时处理注意力 logit：QK-Clip、QK-Norm 或 DeepSeek 式 RMSNorm，三选一要有依据。
- 辅助损失不是越大越均衡。先学 DeepSeek 的偏置法，序列级损失只作保险丝。
- MTP 权重 0.3→0.1 是 V4 官方数。Hy4 用 0.1。不要混抄。
- 看见「零 loss spike」只当厂商自报。V4 已经公开说遇到了不稳定性。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 权重衰减 | weight decay | 每步把权重略缩小，减少过拟合 |
| 正交化 | orthogonalization | 把更新矩阵掰正，减少方向互相干扰 |
| QK 裁剪 | QK-Clip | 限制 Q、K 投影的尺度，防止注意力分数爆 |
| 损失尖峰 | loss spike | 损失突然跳高 |
| 梯度裁剪 | gradient clipping | 把梯度长度上限封住 |
| z 损失 | z-loss | 惩罚过大的 logit，防输出头爆炸 |
| 辅助损失 | auxiliary loss | 额外损失，逼专家工作量平均 |
| 专家坍缩 | routing collapse | 少数专家包办，其余报废 |
| 预热 | warmup | 学习率从小爬到峰值 |
| 投机解码 | speculative decoding | 草稿先猜，主模型验收 |

## 来源

- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V4 论文](https://arxiv.org/abs/2606.19348)
- [Kimi K2 论文](https://arxiv.org/abs/2507.20534)
- [Kimi K3 论文](https://arxiv.org/abs/2607.24653)
- [GLM-5 论文](https://arxiv.org/abs/2602.15763)
- [Nemotron 3 Nano 预训练文档](https://docs.nvidia.com/nemotron/latest/nemotron/nano3/pretrain.html)
- [Nemotron 3 Nano 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
- [Hy4-preview 模型卡](../30-model-cards/hy4-preview.md)
