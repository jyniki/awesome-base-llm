# 40 训练深挖

**一句话：** 这一层把 [训练范式](../10-routes/training-paradigm.md) 展开成可对账的配方：预训练怎么喂数据、优化器怎么稳住、集群怎么切开、后训练怎么接到 Agent。

**白话类比：** 10 路线是导游图。30 模型卡是每辆车的结构说明书。40 训练是修车手册：油、档、车间和路试各写一篇。

## 四篇各讲什么

| 篇 | 问题 | 不讲什么 |
| --- | --- | --- |
| [预训练配方](./pretraining-recipe.md) | 18 个模型的 token、配比、词表、上下文路径、精度 | RL 算法名 |
| [优化器与稳定性](./optimizer-stability.md) | AdamW / Muon / 负载均衡 / MTP / 损失尖峰 | 集群拓扑 |
| [并行与基础设施](./parallelism-infra.md) | DP/TP/PP/EP、FP8、GPU 小时、6ND 估算 | 后训练奖励设计 |
| [后训练流水线](./post-training-pipeline.md) | PPO/DPO/GRPO/DAPO/GSPO、思考开关、Agentic RL、蒸馏 | 预训练 token 总量 |

机器可读字段在 `data/models/<slug>.yaml` 的 `training` 段。合并表 `data/models.yaml` 由脚本生成，不要手改。

## 推荐阅读顺序

```mermaid
flowchart LR
    A["10 训练范式"] --> B["40 预训练配方"]
    B --> C["40 优化器与稳定性"]
    C --> D["40 并行与基础设施"]
    D --> E["40 后训练流水线"]
    E --> F["30 对应模型卡"]
```

先读范式建立阶段词汇，再按「数据 → 优化 → 集群 → 对齐」往下。需要某一辆车的层数、专家数、许可证时，跳到 [30 模型卡](../30-model-cards/README.md)，不要在本层找 `hidden_size`。

## 和已有文档的关系

- [训练范式](../10-routes/training-paradigm.md) 写 2024 前堆 token、2025–2026 主杠杆改成 RLVR 与 Agentic RL。本层引用它，不重写那条时间线。
- 谱系文写产品代际。训练数字以本层和 yaml 为准；和谱系冲突时在各篇「和别人比」里点名。
- 模型卡写结构超参。本层只引用卡上的 `vocab_size`、原生上下文、MTP 系数，不重复拆参公式。

缺数字一律「未核实」。2025–2026 的 token、GPU 小时、优化器只引用官方报告、博客、HF 模型卡。

## 来源

- [训练范式](../10-routes/training-paradigm.md)
- [30 模型卡](../30-model-cards/README.md)
- `data/_SCHEMA.yaml`
- `tools/estimate.py`
