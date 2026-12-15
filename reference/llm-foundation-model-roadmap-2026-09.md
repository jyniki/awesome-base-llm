# LLM 基础模型演进路线（2017–2026）

**供金融 AI 团队技术负责人内部分享与选型参考**  
截稿：2026-09-16。文中数字尽量锚定官方博客、模型卡、技术文档；聚合榜单只作水位区间，冲突处标「未核实」。

---

## 一页摘要

1. **代际已从「更大的聊天模型」切到「可调度思考预算的 Agent 系统」。** 2025 年 GPT-5、Claude 4、Gemini 2.5 把推理模型与对话模型收成同一产品；2026 年竞争点是长程工具调用、子 Agent 并行、计算机使用。
2. **预训练仍在做，但边际收益下降。** 公开互联网文本接近耗尽（Epoch 估计存量约 300 万亿 token，用尽窗口约 2026–2032）。实验室把增量算力更多打在后训练 RL 与推理时计算上。
3. **架构共识是稀疏化。** Dense Transformer 不再是旗舰默认。MoE、MLA/稀疏注意力、线性注意力（Gated DeltaNet / KDA）、SSM 混合、百万级上下文，已成为 2026 年开源旗舰标配。
4. **开源旗舰由中国实验室主导。** DeepSeek-V4、Qwen3.8、Kimi K3、GLM-5.x、MiniMax M3、腾讯 Hy4 preview 在代码与性价比上逼近闭源；闭源仍领先计算机使用、安全闸门、长程办公 Agent。
5. **SWE-bench Verified 已接近饱和，但不能直接当「会写生产代码」。** 独立 harness 上多家 >95%；官方 swebench.com 约停在 ~79% 且 2026 上半年后几乎无新提交。harness 差异大于模型差异。
6. **长程计算机使用仍远未过关。** OSWorld 2.0 上 Opus 4.8 端到端完成率约 20.6%；Fable 5.1 有会上报 >45% 的说法，未与论文同协议交叉核验。失败主因是状态漂移，不是点选 GUI。
7. **Token 价格分叉，不是单边下降。** 相对 2023 年 3 月 GPT-4 上市价，前沿中位价约降 84%；但 2025–2026 年最强模型单价回升（Fable / Astra 约 $10/$50 per 1M）。中档与开源持续变便宜。
8. **DeepSeek-R2 没有作为独立旗舰落地。** 2025 年传闻延期后，能力被收进 V3.1 混合思考模式与 2026 年 V4。按「R 系列继任」选型会找错产品。
9. **2027 年的硬约束是电、封装、互联，不是「有没有新架构」。** Anthropic 公开认为 2027 年初有可能大幅加速顶级研究团队；产业侧同时把 2027 看成产能与电网最紧的一年。
10. **金融场景的正确默认：路由，而不是押一家。** 高风险研报/合规审查用闭源最强档；批量抽取、内部代码、可私有化部署用开源 MoE；长程无人值守 Agent 现在还不该上生产。

---

## 1. 时间线：按代际，不按品牌

### 第 0 代｜注意力机制（2017–2019）

- **Transformer**（Vaswani et al., 2017）：自注意力替代 RNN，训练可并行。
- **GPT / BERT / GPT-2**：预训练+微调成为默认；生成式与理解式分叉。
- 能力跃迁：机器翻译、完形填空级语言建模，尚不能当产品。

### 第 1 代｜规模定律（2020–2021）

- **GPT-3**（2020）：千亿参数、in-context learning。
- Kaplan / Chinchilla scaling law：损失随参数、数据、算力近似幂律下降。
- 能力跃迁：少样本即可完成多种 NLP 任务；幻觉与不可控仍是常态。

### 第 2 代｜指令对齐与对话产品（2022）

- **InstructGPT / RLHF**（Reinforcement Learning from Human Feedback，人类反馈强化学习）。
- **ChatGPT**（2022-11-30）：同一类模型变成日活产品。
- 能力跃迁：听指令、多轮对话；「能用」第一次大于「能刷榜」。

### 第 3 代｜GPT-4 与多模态窗口（2023–2024 上）

- **GPT-4**（2023-03）、**Claude 3**、**Gemini 1.5**（百万上下文实验）、**Llama 3**、**GPT-4o**（omni，文本/语音/图像一体）。
- 能力跃迁：视觉输入、128K–1M 上下文、工具调用雏形。代码助手进入 IDE。

### 第 4 代｜推理模型（2024 下 – 2025 中）

- **o1-preview**（2024-09）把「先想再答」做成产品；**o3 / o4-mini**（2025-04-16）可调用 ChatGPT 全套工具。
- **DeepSeek-R1**（2025-01-20）：开源权重 + 大规模 RL，证明推理能力可被 RL 激励出来，且可蒸馏到小模型。
- **Claude 3.7 / Claude 4**（Opus 4 / Sonnet 4，2025-05-22）：混合快答与 extended thinking；主打编码与长程 Agent。
- **Gemini 2.5**（2025-03）：思考能力写入全系列，1M 上下文。
- 能力跃迁：数学/STEM/竞赛题大幅跳升；输出 token（思考链）成为新的成本项。

### 第 5 代｜统一系统 + Agent 生产化（2025 下 – 2026 上）

- **GPT-5**（2025-08-07）：ChatGPT 内是路由器+快模型+思考模型；API 侧 `gpt-5 / mini / nano`，用 `reasoning_effort` 调思考量。官方价 $1.25 / $10 per 1M。
- **Llama 4**（2025-04-05）：Meta 首个开源 MoE，原生多模态。Scout 17B 激活 / 109B 总参、10M 上下文；Maverick 17B / 400B、1M 上下文。教师模型 Behemoth 预告后未公开权重。
- **Grok 4**（2025-07-09）、**Grok 4.1**（2025-11-17）：原生工具与实时搜索；4.1 侧重降幻觉与偏好。
- **Gemini 3**（2025-11-18）：Agent 工作流、vibe coding；随后 3.1 / 3.5 / 3.6 / 3.7 / 3.8 Flash 以工作马迭代。
- **Claude 4.x → Claude 5 家族**（2025 下–2026）：Sonnet 4.5（2025-09-29，计算机使用）、Opus 4.5–4.8、**Opus 5 / Sonnet 5 / Fable 5**（2026）；**Fable 5.1**（2026-09-01）定位长程 Agent，价 $10 / $50，1M 上下文。
- 中国侧同期：Qwen3（2025-04-29，思考/非思考一体）、Kimi K2（2025-07，1T-A32B）、GLM-4.5（2025-07，355B-A32B）、MiniMax-M1/M2、豆包 Seed 1.6（2025-06，自适应思考）。

### 第 6 代｜2026 年当下（截稿时）

| 实验室 | 当前旗舰（公开） | 时间 | 要点 |
| --- | --- | --- | --- |
| OpenAI | GPT-5.6 Sol / Terra / Luna；**GPT-6 Astra** | 2026-07-09；Astra 2026-09-03（分批放量，Plus 用户数日后才拿到） | 5.6 引入 `max` 与 `ultra`（默认同并行 4 个子 Agent）。Astra 官方称计算机使用、网络安全、科学任务 SOTA；厂商自报 ARC-AGI-3 99.9%、ExploitBench 100%。 |
| Anthropic | Claude Fable 5.1 / Opus 5 / Sonnet 5 / Haiku 4.5 | Fable 5.1：2026-09-01 | Fable 走长程；Opus 5 走企业编码（$5/$25）；Mythos 5.1 为同权重、放宽安全闸，仅受信项目。 |
| Google | Gemini 3.x Flash/Pro，changelog 已有 **3.8 Flash** | 3 Pro：2025-11；3.8 Flash：2026 夏秋 | 原生多模态 + Computer Use 工具；Flash 线做高吞吐 Agent。 |
| xAI | **Grok 4.6** | 2026-08-12 | 在 4.5 基座上做后训练，500K 上下文，$2/$6；新档 `xhigh`。 |
| Meta | Llama 4 Scout/Maverick（开源终点）；**Muse Spark**（闭源） | Spark：2026-04-08 | 开源旗舰停在 Llama 4；前沿转向 Superintelligence Labs 闭源。Behemoth 权重未发布。 |
| DeepSeek | **V4-Pro / V4-Flash** | Preview 2026-04-24 | 1.6T-A49B / 284B-A13B，默认 1M 上下文，思考/非思考双模。R2 未单列发布。 |
| 阿里 Qwen | **Qwen3.8-Max**（云）/ 开源 2.4T-A95B | 云：2026-08-03；权重：2026-08-12 | 3.5 起原生多模态+线性注意力混合；3.8 为 3T 级开源。 |
| 月之暗面 | **Kimi K3** | 发布 2026-07-16/17；权重 2026-07-27 | 2.8T-A104B，69 层 KDA + 24 层门控 MLA，1M 上下文；官方称首个开源 3T 级。许可证为自定义 Kimi K3 License，不是 Apache/MIT。 |
| 智谱 | GLM-5 → 5.1 / 5.2 / 5.3 | 5：2026-02-11 | 从对话编码转向 Agentic Engineering；5.2 称 1M 上下文。 |
| MiniMax | **M3** | 2026-06-01 | ~428B-A23B，MSA 稀疏注意力，1M 上下文，原生多模态。 |
| 字节 Seed | Seed2.0（2026-02-14）→ **Seed2.1**（2026-06-23） | 闭源 API | 产品流量驱动；主打成本低一个数量级、办公/编码 Agent。 |
| 腾讯混元 | TurboS（Mamba 混合）→ Hy3 → **Hy4 preview** | Hy4：2026-08-28 | 770B-A49B，Gated DSA，Apache 2.0，1M 上下文。 |

---

## 2. 架构演进

**Dense Transformer → MoE（Mixture of Experts，混合专家）**

- 2023 Mixtral 证明稀疏激活可上线；2024–2026 旗舰几乎都是 MoE。
- 典型激活比：Llama 4 Maverick 17B/400B；DeepSeek-V3 37B/671B；V4-Pro 49B/1.6T；Kimi K3 104B/2.8T。
- 含义：显存按总参，算力按激活。金融私有化要先看激活量与专家通信，不只看「几万亿」。

**注意力：从全量 softmax 到可压缩、可稀疏、可线性**

- **MLA**（Multi-head Latent Attention，多头潜在注意力）：DeepSeek-V2/V3，低秩压缩 KV cache。
- **DSA**（DeepSeek Sparse Attention）：V3.2，用索引器做 token 级稀疏选择。
- **V4 换成 CSA + HCA**：CSA 约 4× 压缩后再 top-k；HCA 约 128× 压缩后做稠密注意力；近端保留滑动窗口。Hugging Face transformers 文档写明 V4 用这套替换 MLA。
- **mHC**（Manifold-Constrained Hyper-Connections）：V4 用双随机矩阵约束的多残差流替代普通残差，稳定超深 MoE。
- **线性注意力 / 状态空间**：Qwen3.5 用 Gated DeltaNet + 稀疏 MoE；Kimi K3 用 **KDA**（Kimi Delta Attention）+ 注意力残差；混元 TurboS 是大规模上线的 **Mamba2–Transformer–MoE** 混合（560B 总 / 56B 激活，论文 arXiv:2505.15431）。
- **MiniMax Sparse Attention (MSA)**：相对 GQA，官方称 1M 上下文下 prefill/decode 相对 M2 有数量级加速。数字来自厂商材料，第三方复现标「未核实」。

**长上下文**

- 2023：8K–32K。2024：100K–1M 实验（Gemini 1.5）。
- 2026：1M 成为旗舰默认（Claude 5、Gemini 3、DeepSeek V4、Qwen3.8 云、Kimi K3、Hy4、MiniMax M3）。Llama 4 Scout 卡上写 10M，真实「有效上下文」仍应按任务测，不要按规格下单。

**多模态原生（omni / native VLM）**

- 早期是「语言模型 + 视觉编码器适配器」。
- Llama 4、Gemini、Qwen3.5、Kimi K2.5/K3、MiniMax M3 走早期融合或从第 0 步多模态预训练。
- 2026 年「会看图」已不是差异；差异是视觉接地的工具调用、GUI Agent、视频小时级理解。

---

## 3. 训练范式演进

| 阶段 | 机制 | 解决什么 | 留下什么 |
| --- | --- | --- | --- |
| 预训练 Scaling | 交叉熵 + 规模定律 | 世界知识、语言能力 | 不会听指令、不会拒绝 |
| SFT + RLHF | 人类偏好 | 对话、安全、格式 | 贵、不稳定、拍马屁 |
| RLAIF / DPO | 模型当裁判 / 直接偏好优化 | 降对齐成本 | 奖励黑客仍在 |
| **RLVR**（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习） | 数学/代码/单测给 0-1 奖 | DeepSeek-R1 路线；推理可被「练出来」 | 只覆盖可自动判对的任务 |
| 思考预算 / test-time compute | `reasoning_effort`、Best-of-N、并行采样 | 同一权重换更多推理 FLOP | 延迟与输出 token 暴涨 |
| **Agentic RL**（2025–2026） | 环境奖（单测、浏览器、终端）+ 过程引导 | SWE、工具循环、长程 | 稀疏奖、信用分配难 |
| 权重内多 Agent | GPT-5.6 `ultra`；Kimi Agent Swarm | 把编排从框架搬进模型 | 账单按子 Agent 相加；编排黑盒 |

2026 年能核实的新范式：

- **合成数据**：实验室在用（Phi、Nemotron 等公开过合成预训练语料）。Sutton 在 2025–2026 访谈里称「靠合成数据续命是大错」，主张经验学习（era of experience）。两派并存，没有判决。
- **持续学习 / 在线更新**：产品层有记忆、偏好、工作区；基座权重大多仍是静态 checkpoint。真正的 continual pretrain 作为旗舰默认，**未核实**。
- **自我博弈**：在可验证域（代码、数学、安全攻防）存在；开放世界自我博弈是否已规模化进 GPT-6 / Fable，**未核实**。

---

## 4. Scaling 的三条曲线

**预训练曲线**

- Ilya Sutskever 2024 年 NeurIPS：高质量人类文本像化石燃料，「只有一个互联网」。
- 2025–2026 的事实是：预训练仍在做（Qwen、DeepSeek、Kimi、混元都公开扩数据与总参），但单次预训练不再单独解释产品代际。
- Meta Muse Spark 官方说法：相对 Llama 4 Maverick，达到同等能力所需训练 FLOP 降一个数量级。这是「预训练更有效」，不是「预训练停了」。

**后训练 / RL 曲线**

- 2025 年的主杠杆。Grok 4.6 官方明确：基座不变，加长后训练 + 再生 SFT 轨迹 + Agent 环境 RL。
- 可验证任务上，RL 小时数往往比再堆 2× 预训练 token 更划算。
- 不可验证任务（文风、投研判断、合规口径）仍要人类或更强模型当奖，成本结构回到 RLHF。

**推理时曲线**

- 同一模型：minimal → low → high → xhigh → max → ultra，分数随 $ 上升。
- 并行：Best-of-N、verifier 再排、PDR（Parallel-Distill-Refine）类「先并行再精炼」。
- 对金融：默认 medium，难题才 max；ultra 只给能并行拆开的任务。否则是在买延迟。

**「预训练撞墙」现状**

- 撞的是**高质量人类数据**，不是 GPU。
- 合成数据在可验证域有效；在开放域是否避免 model collapse，文献分裂（替换人类数据会崩，与人类数据混着堆则不一定）。
- 结论：墙是真的，但实验室已经改爬另外两面墙（RL、测试时计算）。不要用 2023 年的「再堆 10× 数据」规划 2027 年预算。

---

## 5. 效率与部署

**蒸馏与 SLM（Small Language Model，小语言模型）**

- R1 把推理蒸馏到 Qwen/Llama 稠密小模型，是 2025 年最清楚的效率事件。
- 2026 年旗舰即服务：云上用 2T 级 MoE，端侧/专有云用 8B–32B 蒸馏或 Flash 档。
- 经验规则：内部分类、抽取、合规关键词，8B–30B 激活通常够；仓库级编码和多跳研报不够。

**量化与加速**

- 训练/推理：FP8 已是开源旗舰默认；Kimi K3 卡片写 MXFP4 权重量化感知训练。
- **MTP**（Multi-Token Prediction，多 token 预测）与投机解码：DeepSeek、Hy4 把 MTP 做进主干（Hy4 官方：额外 1 层 MTP，总参 10B / 激活 0.7B）。
- 投机解码、前缀缓存、分离式 prefill/decode（Kimi 称 Mooncake，官方称编码场景缓存命中 >90%）决定真实账单，往往比「模型单价」更重要。

**开源 vs 闭源（2026-09）**

- 开源能追上的：STEM、竞赛数学、SWE-bench 类编码、中文、性价比。
- 开源仍落后或不可比的：计算机使用、安全拒答边界、长程办公 Agent、受控的网络安全能力（Mythos / Astra 走受信渠道）。
- Meta 从「开源即前沿」退到「Llama 4 开源 + Muse 闭源」，开源前沿话语权更多在中国实验室。

**价格（每百万 token，官方或厂商页，输入/输出）**

| 档 | 代表 | 价格（输入/输出，每百万 token） |
| --- | --- | --- |
| 闭源最强 | Claude Fable 5.1、GPT-6 Astra | $10 / $50 |
| 闭源主力 | Claude Opus 5；GPT-5.6 Sol；Grok 4.6 | Opus $5/$25；Sol 上市 $5/$30（后有促销）；Grok $2/$6 |
| 闭源快档 | Claude Sonnet 5、Haiku 4.5、GPT-5（2025-08） | $2/$10；$1/$5；$1.25/$10 |
| 开源/中国 API | DeepSeek V4、Kimi K3、Hy4 preview | Flash 约 $0.14/$0.28；K3 $3 未命中 / $0.30 命中 / $15 输出；Hy4 ¥6/¥18 |

BenchLM（2026-09-14）：相对 2023-03 指数约 -84%；**过去 12 个月前沿价反而 +72%**，中档 -7.7%。中位 $0.95 / $3.75。含义：便宜智能在扩散，最强智能在涨价。

---

## 6. 能力前沿与 2026 评测水位

**怎么读榜：先看 harness，再看分数。**

### 代码（SWE-bench Verified）

- 独立/厂商 harness（vals.ai 等，2026 夏秋）：Claude Opus 5 约 **97%**；DeepSeek-V4-Pro-0813 约 **96.4%**；GPT-5.6 Sol 约 **96.2%**；Grok 4.6 约 **95.6%**。多家 >95%，区分度消失。
- 官方 swebench.com：公开榜约停在 **~79%**，2026 上半年后几乎无新提交。
- TensorFeed 等明确警告：两套都是真测量，协议不同。**>90% 必须注明 harness，否则不可比。**

### 学术推理

- **GPQA Diamond**：前沿约 **90–95%**，接近饱和。Grok 4.6 有聚合站记 94.9%。实验室已有停报此榜的讨论。
- **HLE**（Humanity’s Last Exam）：llm-stats（更新至 2026-09-13）Fable 5.1 **65.0%**，Opus 5 **64.7%**，DeepSeek-V4-Pro-0813 **60.0%**。另一聚合站把 Fable 5 记在 55.5%，且称 Artificial Analysis 8 月刚改过一批数。**取区间 55–65%，不要锁单一小数。**
- **ARC-AGI-2**：聚合站 GPT-6 Astra **95%**、GPT-5.6 Sol **92.5%**、Opus 5 **90.4%**。Astra 官方另报 **ARC-AGI-3 99.9%**——新基准几乎当场饱和，当作厂商自报，勿与 ARC-AGI-2 混列。

### Agent / 计算机使用 / 长程

- 编码 Agent、终端、仓库级修复：2026 年可进生产（有人值守、有单测）。
- **OSWorld 2.0**（108 个长程工作流，人类中位约 1.6 小时，平均约 318 次工具调用）：论文设定下 Claude Opus 4.8 二元完成率 **20.6%**，部分分 54.8%；GPT-5.5 约 13–14% 但更省 token。Fable 5.1 在相关会议上被称二元完成率 >45%、部分分 >60%，**未与论文同协议交叉核验**。
- 失败模式稳定：丢约束、中途信息不进状态、该问用户却猜、不做验收。加上下文窗口解决不了。

### 多模态、记忆、个性化

- 多模态理解：Gemini / Qwen3.5+ / Kimi K3 都够日常投研图表；视频小时级是 Seed2.1、Gemini 在强调的方向。
- 记忆：产品记忆（ChatGPT、Claude Project、Kimi Work）≠ 权重内持续学习。金融投研要自己做可审计的检索与会话状态，不要指望模型「记住客户」。

---

## 7. 中国厂商专线

| 厂商 | 路线特点 | 相对海外 | 选用时记住 |
| --- | --- | --- | --- |
| **DeepSeek** | 架构驱动降本：MLA→DSA→CSA/HCA + mHC；开源 MIT；思考/非思考收进同一 V 系列 | 编码与 STEM 接近闭源；计算机使用、产品 Agent 生态弱于 Claude/GPT | V4-Flash 做默认推理；Pro 做编码。不要等 R2 |
| **Qwen（阿里）** | 全家桶：稠密+MoE、开源 Apache + 云上 Max；3.5 原生多模态与线性注意力；生态工具最多 | 开源覆盖面第一；3.8-Max 总参 2.4T 级。HLE 等难榜上仍落后 Fable/Opus 一截 | 私有化首选底座；注意 3.8 开源权重相对云版砍了部分模态/模式 |
| **Kimi（月之暗面）** | 长上下文起家 → Agent Swarm → K3 2.8T 开源；KDA 混合线性注意力 | 开源参数量领先；视觉编码、并行子 Agent 是卖点。服务稳定性曾被报道挤兑 | 适合长文档+编码 Agent；API 缓存命中决定成本 |
| **GLM（智谱）** | Agent 工程化（编码/搜索/工具统一）；4.5 起混合思考；港股上市后迭代快 | 开源榜常进第一梯队；「昇腾全流程训练」见二手报道，**未核实** | 国内合规与国产芯片叙事；以自家 eval 为准 |
| **MiniMax** | 稀疏注意力打 1M 上下文；M 系列为 Agent/代码定价极低 | M3 称开源同时具备前沿编码+1M+多模态。许可是社区协议，商业有收入门槛 | 查 MiniMax Community License，不是 Apache |
| **豆包 / Seed（字节）** | 闭源、产品流量、自适应思考（AdaCoT）；2.0/2.1 对标当时 GPT-5.2 / Gemini 3 Pro | 中文产品与成本；很少开源权重。评测爱用自有办公/多轮集 | 高 QPS 中文业务；不要当可私有化基座 |
| **混元（腾讯）** | 先 Mamba 混合降 KV；2026 改走 Hy3/Hy4 开源，Apache 2.0，Gated DSA | Hy4 preview 内部盲测自称略高于 GLM-5.3、Kimi K3（厂商评测） | 腾讯文档/会议/办公链；preview 不等于正式版 |

**差距与领先（截稿判断）**

- 领先或打平：开源权重质量、API 性价比、中文、MoE/长上下文工程。
- 落后：计算机使用、安全分级发布、全球企业合规（SOC2/数据驻留组合）、把 Agent 做成可买的工作流产品。
- 不要用 2024 年的「中国落后一代」做 2026 预算。差距在「系统与闸门」，不在「会不会做 MoE」。

---

## 8. 2026 下半年 – 2027 展望

**各家公开能引用的东西**

- Anthropic RSP 路线图：认为 **2027 年初**有可能让系统充分自动化或大幅加速顶级研究团队（能源、机器人、武器、AI 自身等敏感域被点名）。这是风险评估时间表，不是产品发布会。
- OpenAI：GPT-6 Astra 刚铺开，强调计算机使用与网络安全能力到 Preparedness「Critical」。YouTube 上流传的「某月某日 AGI」**不当作官方路线图**。
- Google：Gemini 以 Flash 高频迭代 + Computer Use 工具进入企业 Agent 平台，比「再发一个 Pro 名字」更像 2026 下半年主线。
- Meta：开源节奏放慢，算力押闭源 Muse 与超大集群。Llama 5 时间表外部预测多、官方少，**未核实**。
- 中国实验室：两个月一个大版本（混元公开说过 preview 节奏）；开源 3T 级已经发生，下一步是推理栈（MXFP4、分离式推理）而不是再加一个零。

**共识**

- Agent 时长从分钟级走向小时级；评测从 MMLU/GPQA 转向 SWE、OSWorld、HLE、内部办公集。
- 1M 上下文、思考开关、工具调用，是门票不是卖点。
- 电、HBM、CoWoS 封装、并网是 2027 物理上限。有分析把 2027 称为约束峰值年。

**分歧**

- AGI 时间：实验室内部激进（自动化研究员），外界用任务时长（分钟→小时→周）衡量，两者不是同一句话。
- 模型是否收敛：SWE-bench 上在收敛；OSWorld、安全、个性化上在发散。
- 合成数据 vs 经验学习：实验室继续造数据，Sutton 继续反对。2027 年前不会停。

---

## 代际对照表

| 代际 | 年份 | 代表模型 | 核心突破 | 能力跃迁 |
| --- | --- | --- | --- | --- |
| Transformer | 2017–19 | Transformer, GPT-2 | 自注意力 | 可并行的语言模型 |
| 规模定律 | 2020–21 | GPT-3 | 千亿+in-context | 少样本通才雏形 |
| 对齐产品 | 2022 | InstructGPT, ChatGPT | RLHF | 能听人话 |
| 多模态旗舰 | 2023–24 | GPT-4, Claude 3, Gemini 1.5, Llama 3, GPT-4o | 视觉、长上下文 | Copilot 进 IDE |
| 推理模型 | 2024–25 | o1/o3, DeepSeek-R1, Claude 4, Gemini 2.5 | RLVR + 思考链 | STEM/代码跳升 |
| 统一 Agent | 2025–26 | GPT-5 系, Claude 5/Fable, Gemini 3, Grok 4.x, V4, Qwen3.x, Kimi K3 | 思考预算+工具+MoE | 有人值守的编码 Agent 可生产 |
| 长程系统（进行中） | 2026– | GPT-6 Astra, Fable 5.1, 各国 1M 上下文开源 | 子 Agent、计算机使用 | 小时级工作流仍不稳定 |

---

## 中外厂商对照表

| 维度 | 海外闭源（OpenAI / Anthropic / Google / xAI） | 中国开源+API（DeepSeek / Qwen / Kimi / GLM / MiniMax / 混元） | 字节 Seed / 腾讯产品线 |
| --- | --- | --- | --- |
| 最强智能 | Fable 5.1、Astra、Gemini 3.x Pro/Deep Think | K3、V4-Pro、Qwen3.8-Max、GLM-5.x、Hy4 preview | Seed2.1 对标当时中上前沿 |
| 编码 Agent | Claude 仍常居独立 harness 头部 | DeepSeek / GLM / Kimi 已进 90%+ 区间（注意 harness） | TRAE 等产品集成 |
| 计算机使用 | 明确领先，仍远低于人类 | 公开 OSWorld 数字少，整体落后 | 产品内浏览器/办公技能 |
| 上下文 | 1M 已普及；Grok 500K | 1M 已普及；Llama Scout 规格 10M | 256K–更长，看具体档 |
| 价格 | 最强档回升到 $10/$50 | Flash/开源可低一个数量级 | 强调「低一个数量级」 |
| 可私有化 | 基本不可 | 可以，但 2T 级需要集群与推理栈 | 基本不可 |
| 合规叙事 | 西方云合规、安全框架 | 国内等保、开源许可证分叉 | 国内云与内容安全 |

---

## 对金融 AI 团队的选型启示

1. **按任务路由，不要绑定单一旗舰。**  
   投研草稿、监管问答、需要拒答边界的：Claude Opus 5 / Fable 或 GPT-5.6 Sol。  
   仓库编码、内部工具、批量抽取：DeepSeek-V4 或 Qwen3.x。  
   长文档（财报、合同、尽调包）：先选 1M 上下文 + 强制引用检索，再选品牌。

2. **SWE-bench 95% ≠ 投研 Agent 可无人值守。**  
   代码有单测，研报没有。OSWorld 级长程失败率仍是主风险。生产形态应是「人审关键步骤 + 短工具循环」，不是隔夜全自动下单或出报告。

3. **成本模型按输出思考 token 算，不要按 2024 年聊天价算。**  
   推理模型的账单在 output；`ultra` / 多 Agent 是乘法。默认 medium，设延迟与美元双上限。前缀缓存、会话断点、Flash 档处理 80% 流量。

4. **私有化只为数据主权，不为追前沿。**  
   能上云且可脱敏的，用 API。必须本地的，选 Apache/MIT 的 MoE（Qwen、DeepSeek、Hy4），用 FP8/MTP 推理栈，蒸馏 8B–32B 做专有云第一层。2.8T 级 K3 是研究选项，不是默认生产选项。

5. **2027 规划按「电和配额」而不是按「下一个 GPT 名字」。**  
   预留多模型网关、评测集（自家投研/合规/代码）、以及思考预算开关。基座会被 6–12 个月替换一次；你们的护城河是工具、数据权限、验收和审计日志。

---

## 参考来源

- [Introducing GPT-5（OpenAI，2025-08-07）](https://openai.com/index/introducing-gpt-5/)
- [Introducing GPT-5 for developers](https://openai.com/index/introducing-gpt-5-for-developers/)
- [GPT-5.6（OpenAI，2026-07-09）](https://openai.com/index/gpt-5-6/)
- [GPT-6 Astra（OpenAI）](https://openai.com/index/gpt-6-astra/)
- [Claude 模型总览（Anthropic Docs）](https://docs.anthropic.com/en/docs/about-claude/models)
- [Introducing Claude 4（2025-05-22）](https://www.anthropic.com/news/claude-4)
- [Claude Fable 5.1 / Mythos 5.1](https://www.anthropic.com/claude-fable-and-mythos-5-1)
- [Gemini 2.5（Google，2025-03-25）](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-model-thinking-updates-march-2025/)
- [Gemini 3 in the Gemini app（2025-11-18）](https://blog.google/products-and-platforms/products/gemini/gemini-3-gemini-app/)
- [Gemini API changelog](https://ai.google.dev/gemini-api/docs/changelog)
- [Grok 4](https://x.ai/news/grok-4)
- [Grok 4.1（2025-11-17）](https://x.ai/news/grok-4-1)
- [Grok 4.6（2026-08-12）](https://x.ai/news/grok-4-6)
- [The Llama 4 herd（Meta，2025-04-05）](https://ai.meta.com/blog/Llama-4-multimodal-intelligence/)
- [Llama 4 MODEL_CARD](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)
- [Introducing Muse Spark（Meta，2026-04-08）](https://ai.meta.com/blog/introducing-muse-spark-msl/)
- [DeepSeek-R1 GitHub / 论文](https://github.com/deepseek-ai/DeepSeek-R1/)
- [DeepSeek-V4 Preview（2026-04-24）](https://www.deepseek.com/en/news/v4-preview/)
- [DeepSeek-V4 transformers 文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
- [Qwen3 发布博客（2025-04-29）](https://qwenlm.github.io/blog/qwen3/)
- [Qwen3.5（阿里云社区转载）](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894)
- [Kimi K3 技术博客](https://www.kimi.com/blog/kimi-k3)
- [moonshotai/Kimi-K3（Hugging Face）](https://huggingface.co/moonshotai/Kimi-K3)
- [Kimi K2.5 GitHub](https://github.com/MoonshotAI/Kimi-K2.5/)
- [GLM-4.5 博客](https://z.ai/blog/glm-4.5)
- [zai-org/GLM-4.5](https://github.com/zai-org/GLM-4.5)
- [MiniMax-M1](https://www.minimax.io/news/minimaxm1)
- [MiniMax M3](https://www.minimax.io/models/text/m3)
- [Seed 2.0 发布](https://research.doubao.com/en/blog/seed-2-0-official-launch)
- [Seed2.1 发布](https://seed.bytedance.com/en/blog/seed2-1-officially-released-advancing-ai-productivity)
- [腾讯发布并开源 Hy4 preview（2026-08-28）](https://www.tencent.com/zh-cn/tencent-releases-and-open-sources-tencent-hy4-preview/)
- [Hunyuan-TurboS 论文 arXiv:2505.15431](https://arxiv.org/abs/2505.15431)
- [Anthropic Frontier Safety Roadmap](https://www.anthropic.com/responsible-scaling-policy/roadmap)
- [OSWorld 2.0 项目页](https://osworld-v2.xlang.ai/)
- [OSWorld 2.0 论文](https://arxiv.org/html/2606.29537)
- [HLE 聚合榜（llm-stats）](https://llm-stats.com/benchmarks/humanity's-last-exam)
- [SWE-bench Verified 独立追踪（Steel.dev，更新 2026-09-04）](https://leaderboard.steel.dev/leaderboards/swe-bench-verified/)
- [BenchLM LLM Pricing Statistics（2026-09-14）](https://benchlm.ai/stats/llm-pricing)
- [Agent-RLVR（arXiv:2506.11425）](https://arxiv.org/html/2506.11425v1)

---

*内部使用。转发时请保留「harness 不可比」与「未核实」标注，避免把厂商自报写成行业事实。*
