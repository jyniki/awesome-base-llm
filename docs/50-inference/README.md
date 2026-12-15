# 50 推理深挖

**一句话：** 这一层把「能不能私有化跑」拆成显存公式、MoE 服务化、量化与投机解码、逐模型配方；读完能按卡数和引擎版本下手，而不是停在路线故事。

[效率与推理](../10-routes/efficiency-inference.md) 和 [注意力与长上下文](../10-routes/attention-long-context.md) 是 10 层概览：为什么有 FP8/MTP/MLA。本目录是深挖：把 18 个模型的 config 代入公式，核对 2026 年引擎文档，给出可抄的启动旗标。模型长什么样，仍以 [30 模型卡](../30-model-cards/README.md) 和 `data/models.yaml` 为准。

## 四篇各讲什么

| 篇 | 文件 | 读完能做什么 |
| --- | --- | --- |
| 显存与 KV cache | [memory-kv-cache.md](./memory-kv-cache.md) | 按注意力类型套公式，读 18 行估算表，解释 MLA / 滑窗 / 线性为什么省 |
| MoE 服务化 | [moe-serving.md](./moe-serving.md) | 讲清 EP、PD 分离、all-to-all、Day 6 公开数字，对照四家引擎支持矩阵 |
| 量化与投机解码 | [quantization-speculative.md](./quantization-speculative.md) | 选 FP8/FP4/MXFP4/GGUF，决定开不开 MTP / EAGLE-3 / DFlash |
| 逐模型部署配方 | [deployment-recipes.md](./deployment-recipes.md) | 按 yaml 顺序抄硬件、引擎、旗标、已核实的量化仓 |

## 阅读顺序

```mermaid
flowchart LR
    R10["10 层效率与注意力"] --> M["显存与 KV"]
    M --> S["MoE 服务化"]
    S --> Q["量化与投机"]
    Q --> D["逐模型配方"]
    C["30 模型卡"] --> D
    E["estimate.py"] --> M
```

只关心单卡小模型：读显存篇的 GQA/滑窗节 + 配方里 Phi-4 / Gemma / Muse / gpt-oss。上 2T 旗舰：四篇都读，再对模型卡。

## `tools/estimate.py`

脚本读 `data/models.yaml` 和 `data/raw/<slug>/config.json`（Large 3 读 `params.json`），用标准库 + PyYAML。默认只打印，不改 yaml。

```bash
python3 tools/estimate.py --format md
python3 tools/estimate.py --format yaml
python3 tools/estimate.py --write-yaml --dry-run
```

`--write-yaml` 会把 `kv_bytes_per_token`、`kv_128k_gb`、`min_gpus_h100_128k`、`min_gpus_h200_128k`、`weight_gb_native`、`kv_formula` 写回 `data/models/<slug>.yaml` 的 `inference:` 段。同事在改这些文件时不要开；需要落盘时自己跑。公式写在脚本注释和 `--help` 里。

估算口径：batch=1，BF16 KV，128K=131072，权重按 `weights.dtype`，最低卡数留 10% 余量。不含激活与通信缓冲。训练 FLOPs 在 `training.pretrain_tokens_t` 缺失时输出未核实。

## 和已有文档的分工

- 10 层讲路线和为什么，数字是量级。本层把同一套公式套进 18 个 config，表标估算。
- 30 层讲单个模型的模块与超参。本层讲怎么 serve，并回链到各卡。
- 选型故事仍看 [选型指南](../00-overview/selection-guide.md)。本层不重新做场景推荐。

## 来源

- `tools/estimate.py`
- [`STYLE.md`](../style.md)
- [效率与推理](../10-routes/efficiency-inference.md)
- [注意力与长上下文](../10-routes/attention-long-context.md)
- [30 模型卡 README](../30-model-cards/README.md)
