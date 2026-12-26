# 开源基础模型演进路线

按技术路线和厂商谱系比较模型。评估部署方案时，先用[选型指南](00-overview/selection-guide.md)筛选候选模型，再对照[模型卡](30-model-cards/README.md)和[显存估算](50-inference/memory-kv-cache.md)核对配置、许可证与资源需求。

2026 年 12 月专题：[循环深度与参数复用](10-routes/loop-transformer.md) · [混合注意力与缓存](10-routes/attention-long-context.md) · [六款模型的部署差异](00-overview/trends.md)。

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

## 按主题查阅

**[总览](00-overview/timeline.md)**：先看 [时间线](00-overview/timeline.md) 和 [趋势线](00-overview/trends.md)，再用 [对照表](00-overview/comparison.md) 和 [选型指南](00-overview/selection-guide.md) 比较候选模型；评测任务与指标的变化见 [评测口径演进](00-overview/benchmark-evolution.md)。

**[技术路线](10-routes/architecture.md)**：横向拆 Dense/MoE、注意力与长上下文、训练范式、效率与推理、多模态、位置编码、词表、端侧。

**[厂商谱系](20-lineages/deepseek.md)**：纵向写每家怎么走，中国与海外分开，代码专用线单独一篇。

**[模型架构](30-model-cards/README.md)**：按官方配置列出模块、超参数、权重与推理依赖。

**[训练深挖](40-training/README.md)**：预训练配方、优化器、并行与基础设施、后训练流水线。

**[推理深挖](50-inference/README.md)**：显存与 KV、MoE 服务化、量化与投机解码、逐模型部署配方。

**[硬件与算子](60-hardware-kernels/README.md)**：加速卡、互联与显存、数值精度、算子与内核库、国产加速卡。

## 怎么读

1. **未核实 / 未公开 / 估算**：第三方未复现或对不上账写「未核实」；config / 报告里根本没有写「未公开」；按公式或脚本从 config 推出来写「估算」。
2. **来源在篇末**：数字跟超链接走，厂商自报写「官方称」。
3. **评测分数**：先读 [评测口径演进](00-overview/benchmark-evolution.md)，再看各卡或谱系里的分。

写作约定见 [写作规范](style.md)。

## 工具

在仓库根目录安装 `requirements-docs.txt` 中的依赖后，可以离线核对本地配置、估算显存并比较各代模型：

```bash
python3 tools/check_models.py
python3 tools/estimate.py --format md
python3 tools/diff_models.py --format md
python3 tools/estimate_mtp.py
```

更新数据时，在仓库根目录按以下步骤操作：

1. 用 `python3 tools/recheck.py` 联网检查上游变化。命令会更新本地 `data/raw/<slug>/_status.json` 中的检查记录。
2. 按需刷新单个模型的原始元数据，例如 `python3 tools/fetch_hf.py --from-yaml --slugs phi-4`。将 `phi-4` 换成目标模型标识。
3. 核对原始配置并修订单模型 YAML，运行 `python3 tools/build_models_yaml.py --markdown-table` 重建汇总文件并打印索引表。
4. 更新对应文档，再运行 `python3 tools/check_models.py` 和 `python3 -m mkdocs build --strict`。
