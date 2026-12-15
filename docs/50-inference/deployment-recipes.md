# 逐模型部署配方

先确定权重变体和运行精度，再按实际上下文长度核算缓存与固定状态。下文按模型列出厂商示例、引擎版本与启动参数。

表中的卡数只反映显存容量约束。实际部署还需要核对张量切分、互联带宽与请求并发。

## 演进图

```mermaid
flowchart TD
    B["显存预算"] -->|"单卡 80GB"| S["Phi-4 或 Gemma 31B 或 gpt-oss MXFP4"]
    B -->|"约 8 卡 H200"| M["V4-Flash 或 Large 3 FP8 或 GLM-5.3"]
    B -->|"多机"| L["V4-Pro 或 K3 或 Qwen3.8"]
    S --> P["先 BF16 或 MXFP4 再考虑 QAT"]
    M --> Q["官方 FP8 或 NVFP4"]
    L --> E["专家并行加 PD 分离"]
```

卡数未另写时，引用 `tools/estimate.py` 的单并发估算（权重、128K KV 和已知固定状态，留 10%）。官方推荐另行列出。引擎版本来自模型卡 README 或引擎 release notes；找不到写未核实。量化仓只列 HF API 能取到元数据的。

## OLMo 3 32B

- **显存预算**。原生 64K 上下文按 BF16 权重约 64 GB、KV 约 5.10 GB 估算。128K 对照表中的 9.4 GB KV 超出了该配置的原生窗口，不能据此认定基础部署至少需要两张 H100。
- **推荐引擎：** transformers ≥ 4.57.0，`Olmo3ForCausalLM`。vLLM / SGLang 模型卡未写，**最低版本未核实**。llama.cpp：社区 [lmstudio-community/Olmo-3-1125-32B-GGUF](https://huggingface.co/lmstudio-community/Olmo-3-1125-32B-GGUF)。
- **启动要点：** 无需 `--trust-remote-code`。`--max-model-len` 不要超过 65536，除非自己做 YaRN。`--dtype bfloat16`。滑窗 4096，引擎需认 `layer_types`。
- **量化变体：** 官方仅 BF16 [allenai/Olmo-3-1125-32B](https://huggingface.co/allenai/Olmo-3-1125-32B)。GGUF 见上。
- **注意事项：** 这是 Base。Think/Instruct 另仓。预训练数据许可主体是 ODC-By，不是 Apache。

## DeepSeek-V4-Flash

- **最低硬件：** 估算 3×H100 / 2×H200。官方：[SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4) 写单机 B200 TP=4 或 H100 TP=8。模型卡同口径。
- **推荐引擎：** vLLM ≥ 0.20；SGLang cookbook。transformers ≥ 4.57.1，原生 `DeepseekV4ForCausalLM`。
- **启动要点：** 权重无 `auto_map`，vLLM 示例仍常加 `--trust-remote-code`（tokenizer / 工具解析）。`--tensor-parallel-size 8`（H100）。`--enable-expert-parallel` 按 cookbook。`--dtype` 跟仓走（Instruct 为 FP4+FP8）。`--max-model-len` 按任务截，不要默认 1M。MTP：`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` 起；具体 n 以 recipe 为准。
- **量化变体：** Instruct [deepseek-ai/DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)；Base FP8 Mixed [deepseek-ai/DeepSeek-V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base)。草稿 [deepseek-ai/DeepSeek-V4-Flash-DSpark](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)。
- **注意事项：** CSA/HCA 必须走认 V4 的后端。引导两层是滑窗不是 HCA。`index_topk=512`。详见 [Flash 模型卡](../30-model-cards/deepseek-v4-flash.md)。

## DeepSeek-V4-Pro

- **最低硬件：** 估算 13×H100 / 7×H200。官方：vLLM 示例 8×B200/B300；SGLang 另列 H200 FP4 TP=8、H100 两机 TP=16。
- **推荐引擎：** 同 Flash，vLLM ≥ 0.20。TensorRT-LLM 仅 Blackwell SM100+。
- **启动要点：** `--tensor-parallel-size 8` 起步，生产加 EP。`--enable-expert-parallel`。示例常 `--trust-remote-code`。前 3 层 Hash-MoE。MTP 1 层。1M 上下文先用短窗把服务拉起。
- **量化变体：** [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)、[deepseek-ai/DeepSeek-V4-Pro-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-Base)。社区 [sgl-project/DeepSeek-V4-Pro-FP8](https://huggingface.co/sgl-project/DeepSeek-V4-Pro-FP8)、[RedHatAI/DeepSeek-V4-Pro-NVFP4-FP8](https://huggingface.co/RedHatAI/DeepSeek-V4-Pro-NVFP4-FP8)。
- **注意事项：** 估算卡数不含激活与 EP 缓冲，官方 8×B200 更接近可服务。MIT。详见 [Pro 模型卡](../30-model-cards/deepseek-v4-pro.md)。

## Gemma 4 26B-A4B

- **最低硬件：** 估算 1×H100 / 1×H200。MoE 激活 3.8B。vLLM recipe 对 31B 写 1×80GB；本档更小，单卡 80GB 够 BF16。
- **推荐引擎：** transformers `5.5.0.dev0` 起，`AutoModelForMultimodalLM`。[vLLM Gemma 4 配方](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html) Day-0（2026-04-02）。PyPI `vllm==0.19.0` 钉 `transformers<5`，与 Gemma 4 冲突，用 recipe 镜像或更新轮子。SGLang 模型卡未写最低版本。llama.cpp 走官方 QAT GGUF。
- **启动要点：** 无需 `--trust-remote-code`。`--tensor-parallel-size 1`。`--dtype bfloat16`。`--max-model-len` 先 16K–32K。IT 仓加 `--reasoning-parser gemma4 --tool-call-parser gemma4`。滑窗 1024 + 全局 GQA，引擎需认 unified-KV。
- **量化变体：** BF16 [google/gemma-4-26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B)。QAT GGUF [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)。
- **注意事项：** Apache 2.0。有约 550M 视觉编码器。vLLM / SGLang 已支持，见 [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)。详见 [26B-A4B 模型卡](../30-model-cards/gemma-4-26b-a4b.md)。

## Gemma 4 31B

- **最低硬件：** 估算 2×H100 / 1×H200。官方 vLLM 表：BF16 1×80GB；另给 2×A100/H100、`--max-model-len 32768` 的例子。
- **推荐引擎：** 同 26B。vLLM ≥ 0.19.1 或 `vllm/vllm-openai:gemma4-*` 镜像。MTP 投机解码 recipe 写仅 nightly，稳定版未落地。
- **启动要点：** `--tensor-parallel-size 1` 或 `2`。`--reasoning-parser gemma4 --tool-call-parser gemma4`。`--max-model-len` 262144 能写进 config，生产按显存下调。
- **量化变体：** [google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B)。QAT GGUF [google/gemma-4-31B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)；W4A16 [google/gemma-4-31B-it-qat-w4a16-ct](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct)。
- **注意事项：** 31B 无音频。许可证看 [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)，根目录 LICENSE 404。详见 [31B 模型卡](../30-model-cards/gemma-4-31b.md)。

## Llama 4 Maverick

- **最低硬件：** 估算 BF16 12×H100 / 7×H200。官方：FP8 可放进单台 H100 DGX host；BF16 需多机。
- **推荐引擎：** transformers ≥ 4.51.0，原生 `Llama4ForConditionalGeneration`。vLLM / SGLang 有 Llama 4 实现，**最低小版本官方卡未写**。
- **启动要点：** 官方仓 gated，下载需许可。无需 `--trust-remote-code`。`--tensor-parallel-size` 按节点 8 起。`--max-model-len` 1M 先不要开满。iRoPE，每隔 4 层 NoPE。
- **量化变体：** 官方 Instruct [meta-llama/Llama-4-Maverick-17B-128E-Instruct](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)。[unsloth/Llama-4-Maverick-17B-128E-Instruct-FP8](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct-FP8)、[unsloth/Llama-4-Maverick-17B-128E-Instruct-GGUF](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct-GGUF)。
- **注意事项：** Llama 4 Community License。config 来自官方 `meta-llama/Llama-4-Maverick-17B-128E-Instruct` 仓（gated，用户授权后下载；`data/raw/llama-4-maverick/config.mirror.unsloth.json` 保留镜像版供对照）。详见 [Maverick 模型卡](../30-model-cards/llama-4-maverick.md)。

## Llama 4 Scout

- **最低硬件：** 估算 BF16 4×H100 / 2×H200。官方：运行时 Int4 可塞进单卡 H100。
- **推荐引擎：** 同 Maverick。
- **启动要点：** gated。`--tensor-parallel-size 4` 或 `8` 视精度。`--max-model-len` 不要按 10M 写 SLA；rope_scaling 只覆盖到 128K 量级，更长靠 iRoPE，有效长度未核实。
- **量化变体：** 官方 [meta-llama/Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)。[unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF)、[RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic](https://huggingface.co/RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic)。
- **注意事项：** 与 Maverick 许可证相同。`use_qk_norm=true`。

## Muse Glimmer 30B

- **最低硬件：** 估算 BF16 1×H100。官方量化目标：约 4 bit、语言模型 <20 GB，连同 KV、视觉、DFlash 放进 24/32 GB。
- **推荐引擎：** transformers ≥ 5.15 原生 `muse_glimmer`；更早要 `trust_remote_code`。vLLM / SGLang 有架构实现。llama.cpp 走 GGUF。ExecuTorch 走 PTE。
- **启动要点：** `--max-model-len 131072`。`--dtype bfloat16`。DFlash：vLLM `method dflash`；SGLang `--speculative-algorithm DFLASH`；llama.cpp `--spec-type draft-dflash`。草稿 [meta-models/Muse-Glimmer-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-30B-assistant)。
- **量化变体：** BF16 [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)；[meta-models/Muse-Glimmer-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF)；ExecuTorch PTE 仓另列。
- **注意事项：** Apache 2.0。官方 29.6B 已含约 1.8B 视觉编码器。滑窗+门控注意力，旧引擎会当全注意。

## Phi-4

- **最低硬件：** 估算 1×H100 / 1×H200。14B BF16 约 28 GB；128K 对照 KV 约 26.8 GB，但原生窗口 16K。
- **推荐引擎：** transformers `Phi3ForCausalLM`，config 4.47.0。vLLM / SGLang **最低版本未核实**。GGUF：[microsoft/phi-4-gguf](https://huggingface.co/microsoft/phi-4-gguf)、[unsloth/phi-4-GGUF](https://huggingface.co/unsloth/phi-4-GGUF)。
- **启动要点：** 无需 `--trust-remote-code`。`--max-model-len 16384`。`--dtype bfloat16`。`--tensor-parallel-size 1`。
- **量化变体：** 官方 BF16 [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) 与上列 GGUF。
- **注意事项：** MIT。`model_type` 仍是 `phi3`。不要和 Phi-4-mini 搞混。

## MiniMax-M3

- **最低硬件：** 估算 BF16 13×H100 / 7×H200。官方本地基线：8×B200 + MXFP8。
- **推荐引擎：** vLLM recipes、SGLang cookbook。transformers 文档类 `MiniMaxM3VL`。加载配置需 `--trust-remote-code`。
- **启动要点：** `--tensor-parallel-size 8` 加 EP。`--dtype` 跟仓。`--max-model-len` 先 32K–128K。MTP：`num_nextn_predict_layers=1`，具体 flag 见 recipe。MSA 必须走认 MiniMax 的稀疏后端。
- **量化变体：** BF16 [MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3)；[MiniMaxAI/MiniMax-M3-MXFP8](https://huggingface.co/MiniMaxAI/MiniMax-M3-MXFP8)。
- **注意事项：** MiniMax Community License。TRT-LLM 脚注：稀疏路径本版无 KV reuse、无 MTP。详见 [M3 模型卡](../30-model-cards/minimax-m3.md)。

## Mistral Large 3

- **最低硬件：** 估算 FP8 10×H100 / 6×H200。官方：FP8 单节点 8×H200/B200；NVFP4 8×H100/A100。
- **推荐引擎：** vLLM ≥ 1.12.0，`mistral_common ≥ 1.8.6`。尚未进 transformers。SGLang 本卡未写。
- **启动要点：** `--tokenizer_mode mistral --config_format mistral --load_format mistral`。`--tensor-parallel-size 8`。`--max-model-len 262144`（示例；可下调）。Eagle：`--speculative_config` 里 `num_speculative_tokens: 3`。
- **量化变体：** FP8 [mistralai/Mistral-Large-3-675B-Instruct-2512](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)；[mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4)；[mistralai/Mistral-Large-3-675B-Instruct-2512-BF16](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512-BF16)。RedHatAI 同名 NVFP4 镜像存在。
- **注意事项：** Apache 2.0。卡面写 256K，`params.json` 为 294912。MLA。无 Hugging Face `config.json`。

## Kimi-K3

- **最低硬件：** 估算 20×H100 / 12×H200。官方 vLLM/SGLang 配方按多机专家并行，不是单机模型。
- **推荐引擎：** 必须 `--trust-remote-code`。[vLLM K3 recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3)、[SGLang K3 cookbook](https://docs.sglang.io/cookbook/autoregressive/Moonshotai/Kimi-K3)。transformers 最低版本未公开。
- **启动要点：** `--enable-expert-parallel`。`--dtype` 跟 MXFP4 仓。`--max-model-len` 先短后长。KDA 状态要和 MLA KV 进同一分页池，否则前缀缓存残缺。`num_nextn_predict_layers=0`；草稿走独立 DSpark 仓，不是内置 MTP。
- **量化变体：** 官方仅 [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) MXFP4。社区 [unsloth/Kimi-K3-GGUF](https://huggingface.co/unsloth/Kimi-K3-GGUF)（llama.cpp 是否完整跑 KDA 未核实）。
- **注意事项：** Kimi K3 License。视觉 MoonViT-V2。详见 [K3 模型卡](../30-model-cards/kimi-k3.md)。

## Nemotron 3 Nano

- **最低硬件：** 估算 1×H100。官方示例 `--tensor-parallel-size 1`。测试硬件列 A100 80GB、H100 80GB。
- **推荐引擎：** transformers ≥ 5.3.0 原生；更早要 `trust_remote_code`。vLLM ≥ 0.12.0，示例带 `--trust-remote-code`。SGLang / TRT-LLM / llama.cpp 卡上均列。
- **启动要点：** `--max-model-len 262144`；正文称可到 1M。`--dtype bfloat16`。混合 Mamba-2 + GQA，引擎必须认 `hybrid_override_pattern`。
- **量化变体：** [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)；[nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8)；[RedHatAI/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8)。
- **注意事项：** NVIDIA Nemotron Open Model License。家族页 31.6B/3.2B 与本卡 30B/3.5B 口径不一致，见 [模型卡](../30-model-cards/nemotron-3-nano.md)。

## gpt-oss-120b

- **最低硬件：** 估算 1×H100。官方：单卡 80GB（H100 / MI300X）。
- **推荐引擎：** 模型卡示例 `vllm==0.10.1+gptoss`，不代表当前最低；稳定文档已列 MXFP4 / gpt-oss。SGLang 本卡未写。llama.cpp：[ggml-org/gpt-oss-120b-GGUF](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF)、[unsloth/gpt-oss-120b-GGUF](https://huggingface.co/unsloth/gpt-oss-120b-GGUF)。
- **启动要点：** `vllm serve openai/gpt-oss-120b`。聊天模板走 Harmony。18/18 滑窗与全注意交错，窗 128。无需 `--trust-remote-code`。
- **量化变体：** 官方即 MXFP4 [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)。上列 GGUF。
- **注意事项：** Apache 2.0。HF 130.5 GB 含 `original/`；估算 58.4 GB 对 MXFP4 本体。评测与 MXFP4 同一套。

## Qwen3.5-397B-A17B

- **最低硬件：** 估算 BF16 12×H100 / 7×H200。官方 vLLM 示例 `--tensor-parallel-size 8`。
- **推荐引擎：** 当时主分支的 vLLM / SGLang。transformers 指向 git main，`4.57.0.dev0`。无需 `trust_remote_code`。
- **启动要点：** `--tensor-parallel-size 8 --max-model-len 262144 --reasoning-parser qwen3`。MTP：`--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'`。文本-only：`--language-model-only`。YaRN 到 1.01M 需 `--hf-overrides` 覆盖 `rope_parameters`，并设 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`。Gated DeltaNet 必须走认 Qwen3.5 的核。
- **量化变体：** BF16 [Qwen/Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)；[Qwen/Qwen3.5-397B-A17B-FP8](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8)；[Qwen/Qwen3.5-397B-A17B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-GPTQ-Int4)。
- **注意事项：** Apache 2.0。超参在 `text_config`。详见 [3.5 模型卡](../30-model-cards/qwen3.5-397b-a17b.md)。

## Qwen3.8-2.4T-A95B

- **最低硬件：** 估算 BF16 67×H100 / 38×H200。FP8 仓把权重约砍半，仍是多机。官方主推 SGLang / vLLM / TokenSpeed，具体节点表见 recipe。
- **推荐引擎：** [vLLM Qwen3.8 Recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-2.4T-A95B)、[SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8)。transformers_min 取 config 4.57.3，模型卡未声明最低。
- **启动要点：** `--enable-expert-parallel`。`--max-model-len 262144`。MTP 1 层。开源卡纯文本、思考不可关。本仓 `rope_type=default`，YaRN 到 1.01M 要自己覆盖。
- **量化变体：** BF16 [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)；[Qwen/Qwen3.8-2.4T-A95B-FP8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8)；[RedHatAI/Qwen3.8-2.4T-A95B-FP8](https://huggingface.co/RedHatAI/Qwen3.8-2.4T-A95B-FP8)。
- **注意事项：** Qwen3.8-Max License，不要沿用 Qwen3 Apache 结论。69 层线性注意力，旧引擎会把 KV 按 92 层 GQA 爆炸。

## Hy4-preview

- **最低硬件：** 估算 BF16 22×H100 / 13×H200。官方 docker 示例 `--tensor-parallel-size 8` 跑 **FP8** 仓。
- **推荐引擎：** 官方镜像 `vllm/vllm-openai:hy4-preview`、`lmsysorg/sglang:hy4-preview`。config `transformers_version` 5.16.2。
- **启动要点：**
  ```bash
  vllm/vllm-openai:hy4-preview tencent/Hy4-preview-FP8 \
    --tensor-parallel-size 8 \
    --speculative-config '{"num_speculative_tokens":3,"method":"mtp"}' \
    --attention-backend FLASHMLA_SPARSE \
    --tool-call-parser hy_v4 --reasoning-parser hy_v4
  ```
  SGLang：`--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`。
- **量化变体：** BF16 [tencent/Hy4-preview](https://huggingface.co/tencent/Hy4-preview)；[tencent/Hy4-preview-FP8](https://huggingface.co/tencent/Hy4-preview-FP8)。
- **注意事项：** Apache-2.0。preview 规格不保证转正后不变。Gated DSA + IndexCache。MTP 另计 10B/0.7B。详见 [Hy4 模型卡](../30-model-cards/hy4-preview.md)。

## GLM-5.3

- **最低硬件：** 估算 FP8 11×H100 / 6×H200。官方节点表未在本卡写死，见 recipe。
- **推荐引擎：** [vLLM GLM-5.3 recipe](https://recipes.vllm.ai/zai-org/GLM-5.3)、SGLang cookbook。transformers 5.15.0。无需 `trust_remote_code`。
- **启动要点：** `--tensor-parallel-size 8` 加 EP。`--dtype` 跟 FP8 仓。MTP：`--speculative-config.method mtp`。MLA+DSA，indexer 21 full + 57 shared。`--max-model-len` 按任务截。
- **量化变体：** FP8 [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)；BF16 [zai-org/GLM-5.3-BF16](https://huggingface.co/zai-org/GLM-5.3-BF16)（282 分片，约 1506.7 GB）。
- **注意事项：** GLM-5.3 License，不是 MIT；收入超 100 亿美元的 MaaS 须安全审查。选 5.3 旗舰仓，不要和 5.3-Flash 320B 搞混。

## 和别人比

- 单卡故事：gpt-oss MXFP4、Phi-4、Gemma 4、Muse 量化、Nemotron Nano、Scout Int4。
- 8 卡故事：V4-Flash、Large 3 FP8、GLM-5.3、Qwen3.5、MiniMax MXFP8。
- 多机故事：V4-Pro、K3、Hy4 BF16、Qwen3.8。许可证先审。
- 必须自定义核：V4 CSA、Hy4 FLASHMLA_SPARSE、K3 KDA、Qwen Gated DeltaNet、M3 MSA。抄通用 `--dtype bfloat16` 不够。

## 工程上怎么用

- 先用短输入确认输出正常，再按原生位置上限测试长输入。启用投机解码前，先记录基线吞吐和显存。
- gated 仓（Llama 4）先登录再拉。
- 估算卡数 < 官方配方时，听官方：缺的是激活、碎片、EP 缓冲。
- 量化仓只用来源表里核过的 HF id，不要猜 `*-AWQ` 后缀。

## 术语表

| 术语 | 白话 |
| --- | --- |
| TP | `--tensor-parallel-size`，切同一层矩阵 |
| EP | `--enable-expert-parallel`，切专家 |
| recipe / cookbook | vLLM / SGLang 为该模型写的启动页 |
| gated | HF 要许可才能下权重 |
| Harmony | gpt-oss 的聊天模板 |

## 来源

- `tools/estimate.py`
- 各卡：[30 模型卡](../30-model-cards/README.md) 与 `data/raw/<slug>/README.md`
- [vLLM Gemma 4 配方](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)
- [SGLang DeepSeek-V4 cookbook](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4)
- HF API 核过的量化 id 见各节链接
