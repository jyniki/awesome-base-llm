# 开源基础模型演进路线

这份资料面向需要比较模型架构、训练方法和部署成本的工程团队。可以按手头的问题直接查阅：

| 问题 | 阅读入口 |
|---|---|
| 哪些模型符合部署条件？ | 先按[选型指南](docs/00-overview/selection-guide.md)筛选，再用[模型卡](docs/30-model-cards/README.md)核对具体变体、配置和许可 |
| 同样的上下文长度，显存为什么不同？ | 对照[注意力结构](docs/10-routes/attention-long-context.md)和[显存与 KV 缓存](docs/50-inference/memory-kv-cache.md)，分开看权重、逐位置缓存和固定状态 |
| 不同代际的变化影响了什么？ | 先看[时间线](docs/00-overview/timeline.md)和[趋势](docs/00-overview/trends.md)，比较分数前确认[评测口径](docs/00-overview/benchmark-evolution.md) |

2026 年 12 月专题：[循环层如何复用参数](docs/10-routes/loop-transformer.md) · [长上下文如何减少读取与存储](docs/10-routes/attention-long-context.md) · [新模型的部署差异](docs/00-overview/trends.md)。配置以各模型卡标注的来源和修订版本为准。写作规范见 [STYLE.md](STYLE.md)。

想把模型参数用于多轮任务的容量估算，可从 [Agent 系统原理与面试实践](https://github.com/jyniki/agent-interview-kb) 继续阅读上下文管理、KV 缓存和推理调度，并用配套代码复算。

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

### 本地阅读（MkDocs）

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-docs.txt && .venv/bin/mkdocs serve
```

然后打开 http://127.0.0.1:8000 。

## 目录

### 00 总览

| 文档 | 内容 |
| --- | --- |
| [开源模型时间线](docs/00-overview/timeline.md) | 2023–2026 主要开源模型发布总图 |
| [趋势线](docs/00-overview/trends.md) | 比较计算深度、稀疏度、缓存和许可条件 |
| [评测口径演进](docs/00-overview/benchmark-evolution.md) | 评测任务与指标的变化：MMLU → SWE-bench → OSWorld / HLE |
| [谱系对照表](docs/00-overview/comparison.md) | 参数 / 激活 / 上下文 / 许可证 / 架构特点 |
| [选型指南](docs/00-overview/selection-guide.md) | 按任务和部署条件挑模型 |

### 10 技术路线（横向）

| 文档 | 技术问题 |
| --- | --- |
| [架构路线：Dense → MoE → 混合](docs/10-routes/architecture.md) | Dense → MoE → 混合 |
| [循环深度与参数复用](docs/10-routes/loop-transformer.md) | GLM-5.4 的 78 层参数如何参与 106 次计算 |
| [注意力与长上下文](docs/10-routes/attention-long-context.md) | MLA / 稀疏 / 线性 / SSM，到 1M 上下文 |
| [训练范式](docs/10-routes/training-paradigm.md) | 预训练 → SFT/RLHF → RLVR → Agentic RL |
| [效率与推理](docs/10-routes/efficiency-inference.md) | 蒸馏 / 量化 / MTP / 投机解码 |
| [多模态原生](docs/10-routes/multimodal-native.md) | 从外挂视觉编码器到原生 omni |
| [位置编码](docs/10-routes/position-encoding.md) | RoPE / YaRN / NoPE，窗口从 8K 拉到规格 1M |
| [分词与词表](docs/10-routes/tokenizer-vocab.md) | 词表从 32K 涨到 262K，嵌入表变贵 |
| [小模型与端侧](docs/10-routes/small-edge-models.md) | 蒸馏 / 量化 / 端侧内存，不靠 2T |

### 20 厂商谱系（纵向）

| 中国 | 海外 |
| --- | --- |
| [DeepSeek](docs/20-lineages/deepseek.md) | [Llama（Meta）](docs/20-lineages/llama.md) |
| [Qwen（阿里）](docs/20-lineages/qwen.md) | [Mistral](docs/20-lineages/mistral.md) |
| [Kimi（月之暗面）](docs/20-lineages/kimi.md) | [Gemma（Google）](docs/20-lineages/gemma.md) |
| [GLM（智谱）](docs/20-lineages/glm.md) | [其他：Phi / Nemotron / OLMo / gpt-oss](docs/20-lineages/others.md) |
| [MiniMax](docs/20-lineages/minimax.md) | |
| [混元（腾讯）](docs/20-lineages/hunyuan.md) | |
| [InternLM（上海 AI Lab）](docs/20-lineages/internlm.md) | |
| [Step（阶跃星辰）](docs/20-lineages/step.md) | |
| [代码专用线（跨厂商）](docs/20-lineages/code-models.md) | |

### 30 模型架构

[模型卡索引](docs/30-model-cards/README.md)列出各模型的架构和超参数。单模型数据保存在 [data/models/](data/models/)，[data/models.yaml](data/models.yaml) 由脚本合并生成。

| 中国 | 海外 |
| --- | --- |
| [DeepSeek-V4.1-Flash-1214](docs/30-model-cards/deepseek-v4.1-flash-1214.md) | [Mistral Large 4](docs/30-model-cards/mistral-large-4.md) |
| [Qwen4-35B-A3B](docs/30-model-cards/qwen4-35b-a3b.md) | [Llama 4 Maverick](docs/30-model-cards/llama-4-maverick.md) |
| [GLM-5.4](docs/30-model-cards/glm-5.4.md) | |
| [Kimi-K3.1-Pro](docs/30-model-cards/kimi-k3.1-pro.md) | |
| [MiniMax-M3.1-Flash](docs/30-model-cards/minimax-m3.1-flash.md) | |
| [DeepSeek-V4-Pro](docs/30-model-cards/deepseek-v4-pro.md) | |
| [DeepSeek-V4-Flash](docs/30-model-cards/deepseek-v4-flash.md) | [Llama 4 Scout](docs/30-model-cards/llama-4-scout.md) |
| [Qwen3.8-2.4T-A95B](docs/30-model-cards/qwen3.8-2.4t-a95b.md) | [Muse Glimmer 30B](docs/30-model-cards/muse-glimmer-30b.md) |
| [Qwen3.5-397B-A17B](docs/30-model-cards/qwen3.5-397b-a17b.md) | [Mistral Large 3](docs/30-model-cards/mistral-large-3.md) |
| [Kimi-K3](docs/30-model-cards/kimi-k3.md) | [Gemma 4 31B](docs/30-model-cards/gemma-4-31b.md) |
| [GLM-5.3](docs/30-model-cards/glm-5.3.md) | [Gemma 4 26B-A4B](docs/30-model-cards/gemma-4-26b-a4b.md) |
| [MiniMax-M3](docs/30-model-cards/minimax-m3.md) | [gpt-oss-120b](docs/30-model-cards/gpt-oss-120b.md) |
| [Hy4-preview](docs/30-model-cards/hy4-preview.md) | [Nemotron 3 Nano](docs/30-model-cards/nemotron-3-nano.md) |
| | [OLMo 3 32B](docs/30-model-cards/olmo-3-32b.md) |
| | [Phi-4](docs/30-model-cards/phi-4.md) |

### 40 训练深挖

入口：[40 训练深挖](docs/40-training/README.md)。机器可读字段在 `data/models/<slug>.yaml` 的 `training` 段。

| 文档 | 一句话 |
| --- | --- |
| [40 训练深挖 README](docs/40-training/README.md) | 这一层的入口：四篇怎么读、和 10/20/30 怎么分工 |
| [预训练配方](docs/40-training/pretraining-recipe.md) | 18 个模型的 token、配比、词表、上下文路径、精度 |
| [优化器与稳定性](docs/40-training/optimizer-stability.md) | AdamW / Muon / 负载均衡 / MTP / 损失尖峰 |
| [并行与基础设施](docs/40-training/parallelism-infra.md) | DP/TP/PP/EP、FP8、GPU 小时、6ND 估算 |
| [后训练流水线](docs/40-training/post-training-pipeline.md) | PPO/DPO/GRPO/DAPO/GSPO、思考开关、Agentic RL、蒸馏 |

### 50 推理深挖

入口：[50 推理深挖](docs/50-inference/README.md)。数字由 [`tools/estimate.py`](tools/estimate.py) 按 config 估算。

| 文档 | 一句话 |
| --- | --- |
| [50 推理深挖 README](docs/50-inference/README.md) | 这一层的入口：四篇怎么读、脚本怎么跑 |
| [显存与 KV cache](docs/50-inference/memory-kv-cache.md) | 按注意力类型套公式，读 18 行估算表 |
| [MoE 服务化](docs/50-inference/moe-serving.md) | EP、PD 分离、all-to-all、Day 6 公开数字 |
| [量化与投机解码](docs/50-inference/quantization-speculative.md) | FP8/FP4/MXFP4/GGUF，MTP / EAGLE-3 / DFlash |
| [逐模型部署配方](docs/50-inference/deployment-recipes.md) | 按模型查硬件、引擎、启动参数和量化版本 |

### 60 硬件与算子

入口：[60 硬件与算子](docs/60-hardware-kernels/README.md)。训练卡字段在 `data/models/<slug>.yaml` 的 `training.gpu_type`。

| 文档 | 一句话 |
| --- | --- |
| [60 硬件与算子 README](docs/60-hardware-kernels/README.md) | 这一层的入口：五篇怎么读、和 40/50 怎么分工 |
| [加速卡演进](docs/60-hardware-kernels/accelerators.md) | 各代卡规格、训练与推理分化、出口管制、谁用什么训 |
| [互联与显存](docs/60-hardware-kernels/interconnect-memory.md) | scale-up / scale-out、HBM 代际、MoE all-to-all 字节 |
| [数值精度](docs/60-hardware-kernels/numerics-precision.md) | FP8 / MX / NVFP4 格式、块缩放、哪代卡原生 |
| [算子与内核库](docs/60-hardware-kernels/kernels-software.md) | FlashAttention / FlashMLA / DeepGEMM / DeepEP、引擎选核 |
| [国产加速卡](docs/60-hardware-kernels/domestic-accelerators.md) | 昇腾超节点、其他国产卡、适配 ≠ 预训练集群 |

### 工具

| 脚本 | 用法 |
| --- | --- |
| [`tools/fetch_hf.py`](tools/fetch_hf.py) | 拉 HF 元数据与权重索引到 `data/raw/<slug>/`，索引直接写成 `.json.gz`，不下载权重 |
| [`tools/build_models_yaml.py`](tools/build_models_yaml.py) | 合并 `data/models/*.yaml` 为 `data/models.yaml` |
| [`tools/check_models.py`](tools/check_models.py) | 离线核对仓库与许可证标识、配置快照、单模型 YAML、汇总、模型卡、索引、导航和显存估算表。存在差异时返回非零退出码 |
| [`tools/estimate.py`](tools/estimate.py) | 按 config 估算权重显存、KV、最低 GPU 数与 FLOPs |
| [`tools/diff_models.py`](tools/diff_models.py) | 按模型卡日期比较各代参数，同厂商的相邻行可能属于不同规模的产品线 |
| [`tools/estimate_mtp.py`](tools/estimate_mtp.py) | 读 config 与 safetensors 索引，估算 MTP 层参数量 |
| [`tools/recheck.py`](tools/recheck.py) | 对照 HF `lastModified` 与 `data/raw/<slug>/_status.json`，列出上次抓取后有更新的仓库 |

更新单模型 YAML 后，在仓库根目录运行 `.venv/bin/python tools/build_models_yaml.py --markdown-table`，它会重建汇总文件并打印模型卡索引表。对照输出更新[索引](docs/30-model-cards/README.md)；若显存估算变化，再用 `.venv/bin/python tools/estimate.py --format md` 复核[显存表](docs/50-inference/memory-kv-cache.md)。

```bash
.venv/bin/python tools/check_models.py
.venv/bin/python -m mkdocs build --strict
```

第一条命令离线核对数据与文档，第二条构建站点。若上游配置字段变化，先核对原始配置和模型卡，再调整字段映射。

### 参考

- [LLM 基础模型演进路线研报（2026-09）](reference/llm-foundation-model-roadmap-2026-09.md)：闭源 + 开源全景，本文档集的起点。
