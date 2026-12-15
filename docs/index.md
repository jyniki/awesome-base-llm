# 开源基础模型演进路线

面向工程团队的开源 LLM 调研文档集：技术上走过哪几条路、每家厂商怎么走、选哪个怎么用。

## 阅读顺序

```mermaid
flowchart LR
    A["总览 时间线"] --> T["趋势线"]
    T --> B["横向 技术路线"]
    B --> C["纵向 厂商谱系"]
    C --> D["对照表加选型指南"]
    D --> E["模型架构"]
    E --> F["训练深挖"]
    F --> G["推理深挖"]
    G --> H["硬件与算子"]
```

## 七层

**[总览](00-overview/timeline.md)**：先看 [时间线](00-overview/timeline.md) 和 [趋势线](00-overview/trends.md)，再用 [对照表](00-overview/comparison.md) 和 [选型指南](00-overview/selection-guide.md) 收口；评测尺子换代见 [评测口径演进](00-overview/benchmark-evolution.md)。

**[技术路线](10-routes/architecture.md)**：横向拆 Dense/MoE、注意力与长上下文、训练范式、效率与推理、多模态、位置编码、词表、端侧。

**[厂商谱系](20-lineages/deepseek.md)**：纵向写每家怎么走，中国与海外分开，代码专用线单独一篇。

**[模型架构](30-model-cards/README.md)**：18 张卡从 Hugging Face 一手资料拆模块与超参，入口在本层 README。

**[训练深挖](40-training/README.md)**：预训练配方、优化器、并行与基础设施、后训练流水线。

**[推理深挖](50-inference/README.md)**：显存与 KV、MoE 服务化、量化与投机解码、逐模型部署配方。

**[硬件与算子](60-hardware-kernels/README.md)**：加速卡、互联与显存、数值精度、算子与内核库、国产加速卡。

## 怎么读

1. **未核实 / 未公开 / 估算**：第三方未复现或对不上账写「未核实」；config / 报告里根本没有写「未公开」；按公式或脚本从 config 推出来写「估算」。
2. **来源在篇末**：数字跟超链接走，厂商自报写「官方称」。
3. **评测分数**：先读 [评测口径演进](00-overview/benchmark-evolution.md)，再看各卡或谱系里的分。

写作约定见 [写作规范](style.md)。

## 工具

站内不链到仓库根下的脚本。在仓库根目录执行：

```bash
python3 tools/fetch_hf.py
python3 tools/build_models_yaml.py
python3 tools/estimate.py --format md
python3 tools/diff_models.py
python3 tools/estimate_mtp.py
python3 tools/recheck.py
```
