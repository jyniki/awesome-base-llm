# 60 硬件与算子

**一句话：** 这一层回答模型跑在什么卡上、靠什么算子和内核库真正跑起来。

**白话类比：** 40 训练是修车手册。50 推理是上路油耗。60 是车间本身：吊车哪台、轨道多宽、扳手是哪一套。

## 五篇各讲什么

| 篇 | 问题 | 不讲什么 |
| --- | --- | --- |
| [加速卡演进](./accelerators.md) | 各代训练 / 推理卡规格、训练与推理分化、出口管制、18 卡谁用什么训 | 单卡 KV 公式、国产超节点细节 |
| [互联与显存](./interconnect-memory.md) | scale-up / scale-out、HBM 代际、MoE all-to-all 字节、PD 分离对织物的要求 | 引擎启动旗标 |
| [数值精度](./numerics-precision.md) | FP16 / BF16 / FP8 / MX / NVFP4 格式、块缩放、哪代卡原生、国产卡官方精度表 | 量化掉点与投机接受率 |
| [算子与内核库](./kernels-software.md) | FlashAttention / FlashMLA / DeepGEMM / DeepEP、引擎选核、国产软件栈 | 产品规格表 |
| [国产加速卡](./domestic-accelerators.md) | 昇腾超节点、其他国产卡、适配 ≠ 预训练集群 | NVIDIA 产品规格 |

训练卡字段在 `data/models/<slug>.yaml` 的 `training.gpu_type`。合并表 `data/models.yaml` 由脚本生成，不要手改。

## 推荐阅读顺序

```mermaid
flowchart LR
    A["加速卡演进"] --> B["互联与显存"]
    B --> C["数值精度"]
    C --> D["算子与内核库"]
    D --> E["国产加速卡"]
```

先看能买到什么卡、域内和跨机带宽够不够，再看格式能不能原生吃，然后才是内核库和国产替代。需要某一辆车的层数、专家数时，跳到 [30 模型卡](../30-model-cards/README.md)，不要在本层找 `hidden_size`。

## 和已有文档的关系

- [并行与基础设施](../40-training/parallelism-infra.md) 写 DP/TP/PP/EP 怎么切、FP8 训练流程、GPU 小时账。本层写各代卡规格、出口管制和互联带宽，不重写那张小时表。
- [显存与 KV cache](../50-inference/memory-kv-cache.md) 按注意力类型套公式，给出 18 行 H100 / H200 卡数。本层写显存代际和为什么换卡，不重算那 18 行。
- [量化与投机解码](../50-inference/quantization-speculative.md) 写量化路径、掉点、投机解码。本层写格式本身和哪代卡能原生吃，不评接受率。

缺数字一律「未核实」。卡规格、互联带宽、格式位宽只引用官方产品页、datasheet、技术报告。

## 来源

- [加速卡演进](./accelerators.md)
- [互联与显存](./interconnect-memory.md)
- [数值精度](./numerics-precision.md)
- [算子与内核库](./kernels-software.md)
- [国产加速卡](./domestic-accelerators.md)
- [并行与基础设施](../40-training/parallelism-infra.md)
- [显存与 KV cache](../50-inference/memory-kv-cache.md)
- [量化与投机解码](../50-inference/quantization-speculative.md)
- `data/models.yaml`
