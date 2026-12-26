# 选型指南：按数据边界、显存和任务挑开源模型

先确认哪些数据允许传给外部服务。自托管需要估算常驻权重、并发会话缓存和运行时开销。使用云 API 时，分别计算缓存命中输入、未命中输入和输出的费用。最后在同一任务集上比较正确率、延迟和每次成功的成本。

长文档批处理重点测预填充；交互式编程重点测前缀复用、工具等待和后续解码。两类负载即使总 token 数相同，也可能选出不同模型。先按[架构差异](trends.md)确定要测的变量，再核对[具体变体与许可](../30-model-cards/README.md)。

<a id="演进图"></a>

## 根据数据边界和硬件选择候选模型

```mermaid
flowchart TD
    D{"数据能否出域"}
    D -->|"不能"| H{"显存与集群"}
    D -->|"能脱敏上云"| Cloud["云 API 追性价比"]

    H -->|"单卡 24到48GB"| S{"本地任务"}
    H -->|"约 8 卡集群"| M{"私有化任务"}
    H -->|"多机旗舰"| B["V4-Pro 或 Hy4 preview 或 2T 级"]

    S -->|"抽取分类"| S1["Qwen3 8B到32B 或 Phi-4"]
    S -->|"看图 OCR"| S2["Gemma 4 或 Gemma 3 12B到27B"]
    S -->|"轻量编码"| S3["Qwen3 稠密或 Distill 32B"]

    M -->|"编码 Agent"| M1["V4-Flash 或 GLM-4.5 或 Small 4"]
    M -->|"长文档"| M2["V4-Flash 或 Hy3 或 Qwen3.5"]
    M -->|"中文业务"| M3["Qwen 或 GLM"]

    B --> B1["许可证先审再下载"]

    Cloud --> C1{"云上任务"}
    C1 -->|"仓库编码"| C2["开思考的旗舰 API"]
    C1 -->|"长文档加截图"| C3["Kimi 或 Qwen 云 Max 或 M3"]
    C1 -->|"纯文本性价比"| C4["DeepSeek V4 双模"]
```

<a id="用同一批请求算两笔账"></a>

## 自托管显存与云端调用费用的估算

**自托管的显存预算。** 以 [Phi-4 的官方配置](https://huggingface.co/microsoft/phi-4/blob/main/config.json)为例（2026-12-14 核对）。40 层，每层 10 个 KV 头，每头 `5,120 / 40 = 128` 维。BF16 的 K、V 各占 2 字节/元素。每个 token 需要 `2 × 40 × 10 × 128 × 2 = 204,800` 字节的 KV。

| 算什么 | 条件 | 估算结果 |
| --- | --- | ---: |
| 权重 | [原始 BF16 分片](../30-model-cards/phi-4.md)的文件体积，作为装载预算起点 | 29.3 GB |
| 单条满长 KV | 16,384 个 token，含输入与已生成内容 | 3.36 GB |
| 4 条满长 KV | 无共享前缀，未压缩 | 13.42 GB |
| 权重加 4 条 KV | 十进制 GB，未计工作区、激活、分配器和引擎常驻内存 | 约 42.72 GB |

原精度的权重体积已超过 24 GB。在 48 GB 上，四条满长请求只给其他开销留下约 5.28 GB，须用目标引擎压测。混合滑窗模型还要核查每层实际保存的长度，参见 [OLMo 3 的两种缓存预算](../30-model-cards/olmo-3-32b.md)。MoE 只激活部分专家，但常驻部署仍要为全部驻留专家保留权重空间。

**API 的每次成功成本。** 假设按百万 token 计费，未命中输入、命中输入、输出单价分别为 2、0.5、8 个计价单位。一次请求有 10,000 个输入 token，其中 8,000 个命中缓存，输出 1,000 个计费 token。以下仅为演算用的虚构价格。

```text
单次费用 = (2,000 × 2 + 8,000 × 0.5 + 1,000 × 8) / 1,000,000 = 0.016
每次成功成本 = 测试期间全部费用 / 成功完成的任务数
```

100 个任务共发出 120 个同等费用的请求（含重试），其中 80 个任务通过验收，每次成功成本是 `120 × 0.016 / 80 = 0.024`。这个指标按完成的任务计数，重试会增加调用量，但不会增加独立任务数。若另收缓存写入、存储或工具费用，先计入总额。思考 token 是否已包含在输出账单中，按当期账单的分项核对，避免重复计费。

## 按场景推荐

下表沿用 2026 年 9 月的候选范围。部署前重新核对具体权重版本、精度、许可、引擎和实测结果。

| 场景 | 首选 | 备选 | 为什么 | 坑 |
| --- | --- | --- | --- | --- |
| 单卡 24–48GB 本地 | 先测 8B 稠密模型。Qwen3 32B、Muse Glimmer 30B、Gemma 4 26B MoE 和 31B 先核对量化档及引擎支持 | R1-Distill、Phi-4、gpt-oss-20b、Gemma 4 E4B 端侧 | 生态接 vLLM / llama.cpp 最快；小 Dense 许可证往往更好用。端侧/小模型见 [小模型与端侧](../10-routes/small-edge-models.md) | 不要上 2T。Llama 蒸馏要遵守 Llama 协议。Gemma 3.x 仍是 Gemma Terms of Use |
| 8 卡集群私有化 | DeepSeek-V4-Flash 284B-A13B，MIT，1M；或 GLM-4.5-Air 106B-A12B | Qwen3-30B-A3B、Qwen3.5 小 MoE、Mistral Small 4 119B-A6B、Hy3 295B-A21B | 每 token 激活参数可粗估计算量，还需压测跨卡通信和批处理吞吐 | Small 4 官方下限 4×H100，名字里的 Small 不指笔记本。专家并行仍按总参备显存 |
| 云 API 追性价比 | DeepSeek V4 双模：默认非思考，难题开思考 | Kimi API 做长文档+编码；MiniMax M3 API 做图视频 | 按命中输入、未命中输入、输出和附加费用分别计价，再除以成功任务数 | 前缀缓存未命中时账单差一个数量级。K3 / M3 的许可管的是自托管和对外卖模型，用官方 API 另读云条款 |
| 仓库级编码 Agent | V4-Pro 或 GLM-5.x + 官方 Claude Code / ZCode 路径；云上也可 Kimi / M3 | Mistral Small 4 或 Large 3；[Qwen3 Coder / Devstral](../20-lineages/code-models.md) 做第一层 | 可验证奖励强化学习（RLVR，白话：单测过了就给分）对口编码。GLM 后训练贴编码套件；DeepSeek 许可后期 MIT 更干净。专用线见 [代码专用模型](../20-lineages/code-models.md) | 开思考等于买输出 token，设延迟和费用双上限。SWE-bench 高不等于可无人值守。长程失败多半是状态漂移 |
| 财报 / 合同长文档 | 1M 旗舰：V4-Flash/Pro、Hy4 preview、M3、K3、Qwen3.8 云 | Llama 4 Maverick 1M；不要用 Scout 的 10M 规格下单 | 按文本长度与输出预算筛选。图表要原生多模态或拆成「图 → 结构化抽取 → 再推理」 | 规格窗口 ≠ 有效窗口。强制引用页码/图号。不要把整本尽调包无结构塞进去。V4 / Hy4 不以看图为卖点 |
| 图表与 GUI 理解 | Qwen3.5 Apache 档；K2.5/K3 做长文档夹截图 | Gemma 4 / Gemma 3 12B–27B 做单卡图表；M3 做视频和官方所称桌面操作 | 早期融合对轴标签、图例更友好。K3 的 MoonViT-V2 从零做 next-token，适合 GUI 底座条件 | 会看图不是 2026 年差异化。GUI Agent 必须有环境与逐步验收。M3 桌面操作与 OSWorld 交叉**未核实**。3.8 开源权重侧重文本 |
| 中文业务 | Qwen3 / 3.5，GLM-4.5 或 GLM-5 系列 | DeepSeek-V4；Kimi 产品线做长中文材料 | 对照领域术语、工具调用和长对话表现，逐版本核实许可 | [GLM-5.3 License](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE) 与 GLM-5 的许可分开核对。OLMo / gpt-oss / Granite 不是中文产品语料目标 |
| 需要 OSI 意义开源或宽松许可证 | Apache 2.0：Hy4 preview、Qwen3.5、Mistral Large 3 / Small 4、Gemma 4、gpt-oss、Muse Glimmer、OLMo；MIT：DeepSeek-V4、GLM-4.5/5、Phi-4 | 研究可复现再加 OLMo 的数据 mix | Llama / Gemma 1–3n / K3 / M3 / Qwen3.8-Max 都不是「改了就能随便转授权」。Hy4 是 Apache 单点旗舰，名字带 preview | 法务要具体许可证名字。K3 纯内用不对外通常豁免展示与 MaaS 另签；对外 API 超收入阈值要另签。preview 不要写进不可改的采购合同 |

专有云分层：第一层 Qwen 8B–32B 或 R1-Distill，FP8/INT4；第二层 V4-Flash 或 GLM-4.5-Air；第三层才是 V4-Pro / Hy4 / 2T 级，只为数据主权。

## 五个常见误判

**总参大 = 更好。** 显存跟总参走，算力跟激活走。K3 激活 104B，一次前向更像「一个 104B Dense」，不是 2.8T Dense。私有化先问仓库租得起吗，再问电费划不划算。抽取/分类 8B–30B 激活通常够。

**10M 上下文规格 = 有效上下文。** Llama 4 Scout 卡上写 10M，官方称先按 256K 训再扩；真实任务是否有效**未核实**。用文档开头、中间、结尾的证据分别测引用准确率和遗漏率。窗口大不能替代检索。

**SWE-bench 高 = 可无人值守。** 编码 Agent 2026 年可进有人值守生产。长程办公和计算机使用仍远未过关，失败主因是状态漂移，不是窗口不够。开源公开 OSWorld 数字少。生产要单测奖励、思考档位预算、人审收尾。读分先对齐口径，见 [评测口径演进](benchmark-evolution.md)：OpenAI 2026-02-23 [停报 SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)；Qwen3.8 仓 README 评测表头是 Qwen3.8-Max，不是开源权重；[OSWorld 2.0](https://osworld-v2.xlang.ai/) 长程完成率约 20%。

**开源 = 可商用。** MIT / Apache 2.0 才接近「拿来改产品」。Llama 4 Community License 有 7 亿月活、冠名、Built with Llama。Kimi K3 License、MiniMax Community License、Qwen3.8-Max License 都有收入或品牌条款。Mistral Large 2 是研究许可。网上能下到权重，只说明文件在。

**等 Llama 5。** Llama 5 发布时间、规格、许可证**未核实**。2026-04-08 起旗舰是闭源 Muse Spark；能私有化的新权重是 Muse Glimmer 30B。DeepSeek 的 R2 也没有单独落地，思考收进 V3.1 / V4。存量可以用 Llama 3.3 / 4；新底座按许可证和是否还迭代来选。

## 部署清单

- **精度：** 核对权重分片、量化比例、缩放因子和 KV 精度。V4 指令档专家 FP4、其余多用 FP8。K3 专家 MXFP4、激活 MXFP8，且从 SFT 起做量化感知训练。精确 GB **未核实**。量化后跑自己的抽检集。
- **硬件：** 各代卡规格与出口管制见 [加速卡演进](../60-hardware-kernels/accelerators.md)。国内买不到 H100/H200 时看 [国产加速卡](../60-hardware-kernels/domestic-accelerators.md)。
- **推理框架：** 通用 Dense / 老 MoE 用 vLLM 或 SGLang；笔记本和小 Dense 用 llama.cpp / GGUF。Hy4 要用官方镜像和 FLASHMLA_SPARSE 一类后端。引擎缺少对应后端时，可能启动失败，也可能退回较慢实现，需核对加载日志及峰值显存。
- **MTP / 投机解码：** DeepSeek-V3 起把 MTP 做进主干；Hy4 原生 1 层 MTP，10B 总 / 0.7B 激活，官方配方 `num_speculative_tokens: 3`。GLM 在 vLLM 用 `--speculative-config.method mtp`。错误配置会静默退化成逐步解码。编码、补全通常比开放写作更划算。
- **前缀缓存：** 系统提示和仓库树放在缓存友好的前缀，不要每轮重排。Mooncake 把 prefill 与 decode 分集群。vLLM × Mooncake Store 公开实验称 Codex 轨迹命中率从 1.7% 升到 92.2%，**不是** Kimi 生产集群官方百分比。K3 还要把 KDA 状态和 MLA KV 存在同一套分页池。
- **许可证审查：** 写下具体名字再过会。撞月活、收入、MaaS、冠名、欧盟多模态、Acceptable Use Policy 的，先找法务再下载。Llama-Nemotron 要双许可。GLM-5.3、Nemotron 3 Nano、Mistral Medium 3.5 以当时 LICENSE / 模型卡为准。

## 和别人比

- 要复现论文：OLMo，不要追总参。
- 要欧洲叙事、Apache 中型 MoE：Mistral Small 4 / Large 3。
- 要 NVIDIA 栈和合成数据管道：Nemotron；从 Llama 衍生的档要双审。
- 要企业签名 / ISO 叙事：Granite 4.1 Apache，不做长思维链。
- 闭源在计算机使用和实时语音上仍领先；开源追的是可私有化的看图 + 编码。

## 工程上怎么用

- 分类、抽取、合规关键词：关思考，用蒸馏 8B–32B。
- 仓库编码：开思考 + 单测；这是 RLVR 真正对口的域。
- 投研综述没有自动判据，不要指望纯 RLVR。要检索、引用、人审。
- 2T 级适合研究集群或云 API。专有云默认更合理的是 V4-Flash、Qwen 小 MoE / Dense、GLM-4.5-Air。
- 预览版的后续发布时间和兼容性尚不确定。网关记录模型 ID，升级前按相同请求样本回放。

## 来源

- [开源模型时间线](timeline.md)
- [谱系对照表](comparison.md)
- [趋势线](trends.md)
- [评测口径演进](benchmark-evolution.md)
- [架构路线：Dense → MoE → 混合](../10-routes/architecture.md)
- [注意力与长上下文](../10-routes/attention-long-context.md)
- [训练范式](../10-routes/training-paradigm.md)
- [效率与推理](../10-routes/efficiency-inference.md)
- [多模态原生](../10-routes/multimodal-native.md)
- [位置编码](../10-routes/position-encoding.md)
- [分词与词表](../10-routes/tokenizer-vocab.md)
- [小模型与端侧](../10-routes/small-edge-models.md)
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
- [加速卡演进](../60-hardware-kernels/accelerators.md)
- [国产加速卡](../60-hardware-kernels/domestic-accelerators.md)
