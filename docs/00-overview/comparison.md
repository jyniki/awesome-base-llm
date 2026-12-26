# 谱系对照：旗舰参数、许可证、开放程度

下方旗舰对照保留 2026 年 9 月的历史样本。比较新型号时，以[模型卡主表](../30-model-cards/README.md)中的具体变体为准。即使同属一个系列，权重格式、参数统计和许可也可能发生变化。

例如，Large 3 的 Apache 2.0 不能套用到 [Large 4 NVFP4](../30-model-cards/mistral-large-4.md)；[Qwen4 35B-A3B](../30-model-cards/qwen4-35b-a3b.md) 的 35B 也未包括额外嵌入与多 token 预测模块。先按分片合计估算装载容量，再按实际输入长度和并发核对[缓存预算](../50-inference/memory-kv-cache.md)。

## 演进图

```mermaid
flowchart TB
    subgraph permLarge["总参大且许可宽"]
        V4P["DeepSeek V4-Pro MIT 1.6T"]
        V4F["DeepSeek V4-Flash MIT 284B"]
        Hy["Hy4 preview Apache 770B"]
        GLM["GLM-5 MIT 744B"]
        ML3["Mistral Large 3 Apache 675B"]
        Q35["Qwen3.5 Apache 397B"]
    end
    subgraph permSmall["总参小且许可宽"]
        G4["Gemma 4 Apache 31B"]
        MG["Muse Glimmer Apache 30B"]
        Phi["Phi-4 MIT 14B"]
        OL["OLMo 3 Apache 32B"]
        OSS["gpt-oss-120b Apache"]
    end
    subgraph restLarge["总参大且许可有门槛"]
        K3["Kimi K3 2.8T"]
        Q38["Qwen3.8-Max 2.4T"]
        M3["MiniMax M3 约 428B"]
        L4["Llama 4 Maverick 400B"]
    end
    subgraph restSmall["总参较小且许可要双审"]
        LN["Llama-Nemotron 双许可"]
        G3["Gemma 3 Terms of Use"]
    end
```

GLM-5.3 许可证是 [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE)：MIT 风格，连续 12 个月收入超 100 亿美元的 MaaS 须安全审查。图上仍放在许可宽一侧。Nemotron 3 Nano 许可证为 [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/)，未画进四组。

## 旗舰对照

Qwen3.8 开源档上下文统一写 262K 原生 / YaRN（位置编码外推）扩到 1.01M，不要和云上默认 1M 混成一格。

| 厂商 | 模型 | 总参 | 激活 | 上下文 | 许可证 | 注意力与架构特点 | 原生多模态 | 发布日期 | 详见 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek | V4-Pro | 1.6T | 49B | 1M | MIT | CSA+HCA、mHC、DeepSeekMoE；指令档专家 FP4、其余多用 FP8 | 公开材料以文本为主，不是看图卖点 | 2026-04-24 Preview | [DeepSeek](../20-lineages/deepseek.md) |
| DeepSeek | V4-Flash | 284B | 13B | 1M | MIT | 同结构小激活档；256 路由选 6 + 1 共享 | 同上 | 2026-04-24 Preview | [DeepSeek](../20-lineages/deepseek.md) |
| 阿里 | Qwen3.8-2.4T-A95B | 2.4T | 95B | 262K 原生 / YaRN 扩到 1.01M | Qwen3.8-Max License | Gated DeltaNet 与门控注意力约 3:1，512 专家 | 开源卡纯文本，不支持多模态；云版官方称有视觉 | 权重 2026-08-12 | [Qwen](../20-lineages/qwen.md) |
| 阿里 | Qwen3.5-397B-A17B | 397B | 17B | 262K 原生 / YaRN 扩到 1.01M；云上 Plus 默认 1M | Apache 2.0 | 稀疏 MoE + Gated DeltaNet | 是，文+图+视频 → 文 | 2026-02-16 | [Qwen](../20-lineages/qwen.md) |
| 月之暗面 | Kimi K3 | 2.8T | 104B | 1M | Kimi K3 License | 69 层 KDA + 24 层门控 MLA；896 路由选 16 + 2 共享；MXFP4 QAT | 是，MoonViT-V2 约 401M，文+图+视频 | 产品 2026-07-16/17；权重 2026-07-27 | [Kimi](../20-lineages/kimi.md) |
| 智谱 | GLM-5.x | 744B | 40B | 5.2 官方称 1M；5 / 5.1 / 5.3 以模型卡为准 | 5 / 5.1 / 5.2 权重 MIT；5.3 为 [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE) | DSA；5.2 起 IndexShare；同 744B-A40B 后训练迭代 | 语言旗舰不以原生视觉为卖点 | 5：2026-02-11；5.3 博客 2026-08-14、权重 HF createdAt 2026-08-25 | [GLM](../20-lineages/glm.md) |
| MiniMax | M3 | 约 428B | 约 23B | 1M | MiniMax Community License | MSA 块级稀疏 | 是，文+图+视频；官方称可操作桌面，OSWorld 交叉**未核实** | 2026-06-01 | [MiniMax](../20-lineages/minimax.md) |
| 腾讯 | Hy4 preview | 770B | 49B | 1M | Apache 2.0 | Gated DSA、iHC 四条残差流、内置 MTP 10B/0.7B | 文本旗舰，不是多模态卖点 | 2026-08-28 | [混元](../20-lineages/hunyuan.md) |
| Meta | Llama 4 Maverick | 400B | 17B | 1M | Llama 4 Community License | 128 路由选 1 + 1 共享；早期融合；iRoPE | 是，文+图 → 文 | 2025-04-05 | [Llama](../20-lineages/llama.md) |
| Meta | Muse Glimmer 30B | 约 29.6B，含约 1.8B 视觉编码器 | 29.6B | 131,072+ | Apache 2.0 | Spark 蒸馏的多模态 Agent；含投机解码草稿头 | 是 | 2026-08 | [Llama](../20-lineages/llama.md) |
| Mistral | Large 3 | 675B | 41B | 卡面 256K；params.json 294912 | Apache 2.0 | 细粒度多模态 MoE | 是 | 2025-12-02 | [Mistral](../20-lineages/mistral.md) |
| Google | Gemma 4 31B | 30.7B 稠密 | 30.7B | 256K | Apache 2.0 | 单卡质量档；另有 26B A4B MoE，25.2B 总 / 3.8B 激活，打延迟 | 文/图；26B/31B 官方卡未列音频 | 2026-04-02 | [Gemma](../20-lineages/gemma.md) |
| OpenAI | gpt-oss-120b | 约 117B | 5.1B | 128K | Apache 2.0 | MoE + 分组注意力；MXFP4；官方称单卡 80GB 可跑 | 否 | 2025-08-05 | [其他](../20-lineages/others.md) |
| NVIDIA | Nemotron 3 Nano | 家族页约 31.6B；本卡 30B | 家族页约 3.2B；本卡 3.5B | 256K 原生，正文称可到 1M | [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/) | Mamba-Transformer MoE；部分预训练数据可再分发 | Nano 正文未强调原生视觉；Foundry 有 Omni 档 | 2025-12-15 | [其他](../20-lineages/others.md) |
| AI2 | OLMo 3 32B | 32B | 32B | 65,536 | Apache 2.0 权重与代码 | 全流程可复现；数据主体 ODC-By | 否，英语学术向 | [2025-11-20](https://allenai.org/blog/olmo3) | [其他](../20-lineages/others.md) |
| 微软 | Phi-4 | 14B | 14B | 16K | MIT License | 合成数据 + 蒸馏；2026-03 前后有视觉推理 15B 续作，许可以当时卡为准 | 正文 14B 为文本；视觉在后续档 | 2024-12-12 | [其他](../20-lineages/others.md) |
| 上海 AI Lab | Intern-S1-Pro | 官方 1T（HF 917B） | 22B | 以卡为准 | 许可证未核实 | 科学多模态 MoE，512 专家选 8 | 是，科学模态 | 2026-03-26 | [InternLM](../20-lineages/internlm.md) |
| 上海 AI Lab | Intern-S2-Preview-397B | 397B（HF 404B） | 以卡为准 | 文本 256K / 多模态 64K | Apache 2.0 | 科学 + 长程 Agent | 是 | 约 2026-08 | [InternLM](../20-lineages/internlm.md) |
| 阶跃星辰 | Step 3.7 Flash | 196B+1.8B ViT | 11B | 256K | Apache 2.0 | SWA 混合全注意；家族前代 MFA + AFD | 是，1.8B ViT | 约 2026-05-28 | [Step](../20-lineages/step.md) |
| 阿里 | Qwen3-Coder-480B-A35B | 480B | 35B | 256K 原生 / YaRN 1M | Apache 2.0 | 代码专用，160 专家选 8 | 否 | 2025-07-22 | [代码专用线](../20-lineages/code-models.md) |
| Mistral | Devstral 2 | 123B | 123B | 256K | Modified MIT | 代码专用 Agent | 否 | 2025-12-09 | [代码专用线](../20-lineages/code-models.md) |

Mistral 2026 年还有 Small 4：119B 总 / 6B 激活，256K，Apache 2.0，2026-03-16，推理+编码+多模态合一。Medium 3.5 changelog 称开权重、Modified MIT，精确参数**未核实**。旗舰按总参仍以 Large 3 入表。

Llama 4 Scout 未列入：109B / 17B，规格 10M，Llama 4 Community License，10M 有效长度**未核实**。预训练约 40T / 5.0M H100 小时，见 [GitHub MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)。官方 32K GPU 是 Behemoth 的数，不是 Scout / Maverick 集群规模。

训练与推理口径（与 40 / 50 层对齐）：V4-Flash 32T、V4-Pro 33T。OLMo 3 32B 预训练 **5.50T**；Dolma 3 Mix 约 5.9T–6T 是数据池，7B 才是 5.93T。Llama 4 Maverick 约 22T / 2.38M H100 小时。MSA 论文的 3T 是 109B 消融，不是 M3 预训练量。[GLM-5 论文](https://arxiv.org/abs/2602.15763) 写适配 7 家国产芯片；[V4 论文](https://arxiv.org/abs/2606.19348) 写 EP 在 GPU 与昇腾上验证过；都不是「预训练集群=昇腾」。Gemma 4 的 vLLM / SGLang 已支持，见 [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)。gpt-oss-120b 的 HF 130.5 GB 含 `original/`，MXFP4 本体约 60.8 GiB。

## 许可证分级

| 分级 | 代表模型 | 工程含义 |
| --- | --- | --- |
| 完全宽松：MIT / Apache 2.0 | DeepSeek-V4-Pro/Flash（MIT）；GLM-4.5 / GLM-5 / 5.1 / 5.2（MIT）；Hy3 / Hy4 preview、Qwen3、Qwen3.5、Mistral Large 3 / Small 4 / Small 3、Gemma 4、gpt-oss、Muse Glimmer、Phi-4、OLMo 3、Granite 4.1（Apache 2.0） | 可商用、可改、可再分发，保留版权声明即可。没有月活或收入门槛，也不强制产品冠名。Gemma 4 才改 Apache，Gemma 1–3n 不追溯。 |
| 带条款的社区许可 | Llama 4 Community License（Maverick / Scout）；Gemma Terms of Use（Gemma 1–3n）；Kimi K2 Modified MIT；Kimi K3 License；MiniMax Community License（M3）；Qwen3.8-Max License；GLM-5.3 License；Devstral 2 / Mistral Medium 3.5 的 Modified MIT；NVIDIA Open Model License；NVIDIA Nemotron Open Model License（Nemotron 3 Nano）；Llama-Nemotron 还要叠加 Llama 社区许可 | 一般能商用，但合同里有门槛。Llama 4：发布日当月月活超 7 亿要另申请，衍生模型名以 Llama 开头，产品展示 Built with Llama。K2：月活超 1 亿或月收入超 2000 万美元须显著展示品牌。K3：做模型即服务且连续 12 个月集团收入超 2000 万美元须另签；月活/收入超阈值须展示 Kimi K3；纯内用不对外可豁免。M3：须标注 Built with MiniMax M3；年收入不超过 2000 万美元一次性通知，超过须书面授权。Qwen3.8-Max：月活超 1 亿或月收入超 2000 万美元须显著展示模型名；做 MaaS 或 AI 工作助手且连续 12 个月集团收入超 5000 万美元须另签，纯内用不对外可豁免。GLM-5.3：MIT 风格，运营 MaaS 且连续 12 个月收入超 100 亿美元须通过 Z.AI 安全审查。Gemma Terms：可商用但绑禁止用途，托管常算分发。 |
| 仅研究 / 商用另议 | LLaMA 1 非商用研究许可；Mistral Large 2 的 Mistral Research License；GLM-130B 研究许可；Falcon-180B 的 TII 定制许可 | 研究可以改。商用自部署要另买或另授权，不能把「网上能下到权重」写成可上生产。Large 2 仍在网盘里不等于能商用。 |

Hy3 以前的 Hunyuan-Large / A13B 是腾讯社区许可，不是 Apache。「混元 = Apache」只从 Hy3 算起。

## 开放程度

只比较「你能否复现训练」，不比较营销上的开源。

| 档 | 给了什么 | 代表 | 工程含义 |
| --- | --- | --- | --- |
| 只放权重 | 可下载参数；训练数据不放；代码多为推理侧 | gpt-oss、Phi、Gemma、Llama、多数 Falcon / Granite / Mistral Apache 档、DeepSeek / Qwen / Kimi / GLM / MiniMax / Hy4 旗舰 | 能私有化推理。不能审计预训练语料，也不能从零复现同等模型。 |
| 权重 + 代码 | 权重之外有训练或推理配方、部分代码、中间检查点不一定全 | Nemotron 配方与部分代码；OLMo 之外多数「部分代码」都落在这档 | 够部署、够改 serving。不够按论文从零训一遍。 |
| 权重 + 代码 + 数据 | 预训练 mix 可下载 | OLMo（Dolma 3 主体 ODC-By，不是 Apache）；Nemotron 是「有权再分发的子集」如 Nemotron-CC | 能指出哪份 mix、哪次 checkpoint 改变了行为。开放数据不等于可商用爬虫，二次预训练先读数据集卡。 |

## 和别人比

- 总参最大的开源是 K3 2.8T，不是最宽松的；最宽松的大 MoE 是 V4（MIT）和 Hy4 preview（Apache 2.0）。
- Qwen 同时占两格：3.5 仍 Apache，3.8 Max 级权重第一次开出来并收紧许可证。
- Meta 2026 年旗舰闭源，开源剩下 Llama 4 社区协议和 Glimmer 的 Apache 30B。
- gpt-oss 许可干净，但 2026-09-16 未见继任基座，**未核实到继任**。
- 要审计训练过程选 OLMo，不要用它追 1M 或中文业务。

## 工程上怎么用

- 私有化先按总参 × 精度估权重显存，再按激活估吞吐。2.8T 的 FP8 权重约 2.8 TB，还没算 KV cache。
- 要宽松许可证：V4、Hy4 / Qwen3.5、GLM-4.5/5、Large 3 / Small 4、Gemma 4。
- 要看图：Qwen3.5、K3、M3、Llama 4、Gemma 4。不要假设 V4 / Hy4 自动能看。
- 表上的 1M 是规格。Scout 的 10M 不要写进 SLA。
- Llama 衍生的 Nemotron 要双许可审查。

## 来源

- [架构路线：Dense → MoE → 混合](../10-routes/architecture.md)
- [注意力与长上下文](../10-routes/attention-long-context.md)
- [多模态原生](../10-routes/multimodal-native.md)
- [DeepSeek](../20-lineages/deepseek.md)
- [Qwen](../20-lineages/qwen.md)
- [Kimi](../20-lineages/kimi.md)
- [GLM](../20-lineages/glm.md)
- [MiniMax](../20-lineages/minimax.md)
- [混元](../20-lineages/hunyuan.md)
- [Llama](../20-lineages/llama.md)
- [Mistral](../20-lineages/mistral.md)
- [Gemma](../20-lineages/gemma.md)
- [其他：Phi / Nemotron / OLMo / gpt-oss](../20-lineages/others.md)
- [InternLM](../20-lineages/internlm.md)
- [Step](../20-lineages/step.md)
- [代码专用线](../20-lineages/code-models.md)
