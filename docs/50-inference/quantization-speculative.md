# 量化与投机解码

**一句话：** 量化把每参字节从 2 砍到 1 或 0.5，决定权重能不能放下；投机解码让草稿先猜、大模型一次验，决定 decode 能不能从「一步一 token」变成「一步多 token」。

格式本身与硬件支持见 [数值精度](../60-hardware-kernels/numerics-precision.md)。

**白话类比：** 量化是把图纸缩印：FP8 缩一半，FP4 再缩。投机解码是小工按图预砌下一块砖，老师傅一眼验过就跳步，验错了拆掉重来。

## 演进图

```mermaid
flowchart LR
    D["草稿头猜 n 个 token"] --> V["大模型一次验证"]
    V --> OK["接受连续前缀"]
    V --> BAD["从第一处错误回退"]
```

接受率高，decode 吞吐接近「一次验多个」。接受率低，等于白做草稿前向，延迟可能更差。编码、补全通常比开放写作更划算。

## 正文

### 量化路径

每种一句白话 + 硬件。精度损失只写找得到公开数字的；找不到写未核实。

| 路径 | 白话 | 硬件 | 精度损失（有来源才写） |
| --- | --- | --- | --- |
| FP8 W8A8 | 每参 1 字节，Hopper 张量核原生 | Hopper（H100/H800）起；国产卡要确认核 | 旗舰多从训练起用 FP8。DeepSeek-V3 起开源默认。逐模型掉点未核实 |
| FP4 / NVFP4 | 专家或整网 4 bit 级，盘再砍一半 | NVFP4 走 Blackwell 核；Hopper 上 Large 3 官方给 [NVFP4 仓](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4) 打 8×H100/A100 | Large 3 称 NVFP4 是 post-training 激活量化。掉点幅度未核实 |
| MXFP4 | 微缩放 4 bit，gpt-oss / K3 原生 | Hopper 可跑 gpt-oss；K3 cookbook 在 Blackwell 走 FlashInfer MXFP4 | [gpt-oss 模型卡](https://huggingface.co/openai/gpt-oss-120b)：评测与 MXFP4 同一套。K3 称从 SFT 起 QAT，第三方全面复现未核实 |
| INT4 AWQ / GPTQ | 训练后 4 bit，消费级卡常用 | 通用 CUDA；与架构内核无关，引擎要有对应 loader | Qwen 官方提供 [GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-GPTQ-Int4)。相对 BF16 的掉点表未核实 |
| GGUF Q4 / Q8 | llama.cpp 的块量化 | CPU / Apple Silicon / 消费 GPU | Gemma 4 QAT 称相对普通 PTQ Q4_0，困惑度跌幅减少 54%（llama.cpp perplexity）。见下 |
| QAT | 训练时就假装已经是脏精度 | 与目标格式绑定 | [Gemma 4 QAT 博文](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/)：Q4_0 上困惑度跌幅比 PTQ 少 54%。官方说「nearly identical」，没有逐项 BF16 对照表 |

V4 Instruct 是专家 FP4 + 其余 FP8，Base 是 FP8 Mixed，见 [V4-Pro 模型卡](../30-model-cards/deepseek-v4-pro.md)。K3 只有 MXFP4 仓，没有官方 BF16 独立仓。

权重大小对照用 `tools/estimate.py`：BF16≈2 B/参，FP8≈1，MXFP4/FP4≈0.5，V4 混合按 0.55 近似。HF 实测体积含 scale 与打包，会略高。

### KV cache 量化

权重压完，长上下文的下一刀是 KV。

`--kv-cache-dtype fp8`：K/V 从 BF16 的 2 字节压到 1 字节，显存约减半。[vLLM 2026-04-22 博客](https://vllm.ai/blog/2026-04-22-fp8-kvcache) 官方称：

- Hopper 上 FA3 曾因 Tensor Core 累加精度，128K 找针准确率从 BF16 的 91% 掉到 FP8 的 13%；两级 FP32 累加修回 89%。
- 修好的路径上，decode 侧 KV 成本最好可到 BF16 的 54%。
- 坑：很小的滑窗层建议跳过量化；`head_dim=256` 的 prefill 仍可能比 BF16 慢。

INT8 KV：更早的 vLLM PR 称吞吐约 +15%，MMLU 46.57%→46.48%。2026 年 INT8 路径不如 FP8 文档完整，生产优先 FP8，并在自己的长上下文针上回归。

MLA / CSA 的 cache 布局不是两份全头 K/V，量化核必须认架构。乱开 `fp8` 可能无加速或算错。

### 投机解码

多 token 预测（MTP）：训练时多看几个未来 token；推理时 MTP 模块当草稿头，不必再上一套小模型。DeepSeek-V3 起进主干。V3 官方注 HF 体积 685B=671B+14B MTP。[V3 技术报告](https://arxiv.org/html/2412.19437v1) 称第二 token 接受率 85%–90%，TPS 约 1.8×。

本仓带 MTP 头的模型：V4（`num_nextn_predict_layers=1`）、GLM-5.3、Qwen3.5 / 3.8、MiniMax-M3、Hy4（官方 10B/0.7B MTP）。K3 的 `num_nextn_predict_layers=0`，官方另发 DSpark 草稿，不是内置 MTP 层。

vLLM 旗标形如 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`。Qwen3.5 官方示例是 `qwen3_next_mtp`、`num_speculative_tokens: 2`。Hy4 官方 docker 用 `num_speculative_tokens: 3`。SGLang 侧常见 `--speculative-algorithm NEXTN`。

EAGLE-3：[论文 arXiv:2503.01840](https://arxiv.org/abs/2503.01840) 称相对逐步解码最高 6.5×，相对 EAGLE-2 约 1.4×；SGLang、batch=64 吞吐 1.38×。vLLM PR 在 Llama-3.1-8B、H100、bs=1 上测到 K=4 时 1.72×、平均接受长度 3.08。任务强相关：HumanEval 高于开放写作。

DFlash：Muse 的块扩散草稿，一次猜 16 token 一块。[官方表](https://huggingface.co/meta-models/Muse-Glimmer-30B)：K-Quant-17GB + 量化草稿，bs=1 greedy，RTX 5090 74.9→233.4 tok/s（3.1×），M5 Max 1.8×，M4 Max 1.5×。助手仓 `meta-models/Muse-Glimmer-30B-assistant`，5 层、BF16 5.1 GB。vLLM 文档把 `dflash` 列为 method 之一。

Medusa：主干上挂多颗解码头，一次出多个候选。2024 年框架，本仓 18 个模型没有官方 Medusa 头。加速比未核实（不要把 EAGLE/MTP 数字套过来）。

Mistral Large 3 提供 Eagle 变体仓，vLLM 示例 `--speculative_config` 带 `num_speculative_tokens: 3`。接受率官方卡未写。

[SGLang MTP 博客 2025-07-17](https://www.lmsys.org/blog/2025-07-17-mtp/) 称 DeepSeek V3 上输出吞吐最高 +60%；3-token 窗平均接受长度 2.18，4-token 窗 2.44。高并发时加速比会掉，因为 GPU 已经算满，草稿的「多余算力」变少。

## 关键数字表

| 技术 | 数字 | 来源 | 口径 |
| --- | --- | --- | --- |
| V3 MTP | 第二 token 接受率 85%–90%，约 1.8× TPS | [DeepSeek-V3 报告](https://arxiv.org/html/2412.19437v1) | 官方评测 |
| SGLang MTP | 输出吞吐最高 +60%；接受长度 2.18–2.44 | [LMSYS 2025-07-17](https://www.lmsys.org/blog/2025-07-17-mtp/) | DeepSeek V3，开源引擎 |
| EAGLE-3 论文 | 最高 6.5×；SGLang bs=64 为 1.38× | [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) | 任务相关 |
| EAGLE-3 vLLM | Llama-3.1-8B K=4 为 1.72× | [vLLM PR #16937](https://github.com/vllm-project/vllm/pull/16937) | H100 bs=1 |
| DFlash | RTX 5090 3.1× | [Muse 模型卡](https://huggingface.co/meta-models/Muse-Glimmer-30B) | 量化模型，bs=1 |
| Gemma 4 QAT | Q4_0 困惑度跌幅比 PTQ 少 54% | [Google QAT 博文](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/) | llama.cpp perplexity |
| FP8 KV | 找针 91%→13%→修好 89%；decode 成本最好 54% | [vLLM 2026-04-22](https://vllm.ai/blog/2026-04-22-fp8-kvcache) | Hopper FA3 |

## 和别人比

- DeepSeek / Hy4 / GLM / Qwen3.x：草稿内置，部署少一个模型。接受率仍随任务变。
- Muse：DFlash 是独立助手仓，面向单机 24–32 GB，不是集群 MTP。
- gpt-oss / K3：量化是出厂默认，不是事后 GPTQ。评测数字已经站在 MXFP4 上。
- 闭源同样用投机解码，但不给草稿权重。开源的差异是能不能把 MTP/EAGLE/DFlash 搬进自有机房。

## 工程上怎么用

- 先选能量化到目标卡上的格式，再开投机解码。草稿也要占显存。
- MTP 配错会静默退化成逐步解码。看日志里的 acceptance length，不要只看「flag 写了」。
- 高 QPS 时投机解码收益下降。吞吐优先的 PD 分离集群，先测再开。
- FP8 KV 必须用已修 FA3 的引擎版本，并在 128K 找针集上回归。
- 量化后跑自己的抽检集。不要假设 FP4 专家与 BF16 逐 token 一致。

## 术语表

| 术语 | 白话 |
| --- | --- |
| W8A8 / W4A16 | 权重 8 或 4 bit，激活 8 或 16 bit |
| MXFP4 | 带微缩放因子的 4 bit 浮点块 |
| QAT | 训练时就模拟量化噪声 |
| PTQ | 训完再压，省事，通常掉得更多 |
| KV 量化 | 只压 cache，不改权重 |
| MTP | 模型自己带的多 token 草稿头 |
| 投机解码 | 小草稿猜、大模型验，对了跳步 |
| 接受率 / 接受长度 | 一次验证里猜对了多少；长度是平均一次跳几步 |
| EAGLE-3 | 用多层隐状态融合成草稿模型 |
| DFlash | 一次猜一整块 token 的扩散草稿 |
| Medusa | 主干上多挂几颗解码头 |

## 来源

- [DeepSeek-V3 技术报告](https://arxiv.org/html/2412.19437v1)
- [EAGLE-3 论文](https://arxiv.org/abs/2503.01840)
- [vLLM 投机解码文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
- [vLLM FP8 KV 博客 2026-04-22](https://vllm.ai/blog/2026-04-22-fp8-kvcache)
- [SGLang MTP 博客](https://www.lmsys.org/blog/2025-07-17-mtp/)
- [Gemma 4 QAT 博文](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/)
- [Muse Glimmer 模型卡](https://huggingface.co/meta-models/Muse-Glimmer-30B)
- [gpt-oss-120b 模型卡](https://huggingface.co/openai/gpt-oss-120b)
- [数值精度](../60-hardware-kernels/numerics-precision.md)
