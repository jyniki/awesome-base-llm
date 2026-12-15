# 分词与词表演进：从 32K 到 262K

**一句话：** 分词器（tokenizer）把原文切成模型能读的词元（token）；词表从 Llama 2 的 32K 涨到 Gemma 4 的 262K，中文和代码少切几刀，但嵌入表变贵，小模型会被词表吃掉一大截参数。

**白话类比：** 词表是字典。字典小，生僻字和汉字要拆成零件，一篇中文合同会变得很长。字典大，整词整标识符能一次装走，上下文窗口按 token 计，同样 128K 能多塞几页中文。Byte Latent Transformer 一类工作则想把字典扔掉，直接读字节——那是研究方向，本仓 18 个权重都还带着分词器。

嵌入参数公式见 [30 模型架构](../30-model-cards/README.md)。位置怎么编进这些 token，见 [位置编码演进](./position-encoding.md)。

## 演进图

```mermaid
flowchart LR
    A["BPE"] --> B["字节级 BPE"]
    B --> C["SentencePiece Unigram"]
    C --> D["tiktoken 风格大词表"]
    D --> E["多语言与代码扩表"]
    E --> F["无分词器探索 BLT"]
```

F 是研究方向，不是本仓 18 个模型的产线。Meta FAIR 的 [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) 在 ACL 2025 报告：对原始字节做熵切块，8B / 4T 字节量级可追 Llama 3 式词表模型。本仓没有 BLT 权重。

## 正文

### BPE 与字节级 BPE：把高频碎片合成词

字节对编码（Byte Pair Encoding, BPE）：反复把最常见的相邻符号合并。GPT-2 把底盘改成原始字节，任何 Unicode 都能切，不再出现「字典里没有这个字」。

做了什么：生僻字退回 1–4 个字节 token，而不是变成未知符。

为什么：网页和代码什么字符都有。

带来什么：英语压缩好。汉字、音节文字若词表没覆盖，一个字会碎成多个字节 token，上下文和 API 账单一起膨胀。

本仓走这条血缘的包括：`GPT2Tokenizer` 的 OLMo 3 / Phi-4，`PreTrainedTokenizerFast` 的 DeepSeek / MiniMax / Nemotron / gpt-oss，以及 `TikTokenTokenizer` 的 Kimi-K3。

### SentencePiece / Unigram：不先按空格切开

SentencePiece 把空格当成普通字符，Unigram 从一块大词表里做概率切分。Llama 2、Gemma 早期、很多多语言模型走这条。

做了什么：中文、日文没有空格也能训。

为什么：空白分隔是英语习惯。

带来什么：Gemma 4 仍声明与 Gemini 同一套 SentencePiece：切数字、保留空白、字节回退，词表 262k。[Gemma 4 技术报告](https://arxiv.org/html/2607.02770)。本仓 `tokenizer_class` 是 `GemmaTokenizer`。

### tiktoken 风格大词表：128K 起跳

Llama 3 把词表从 Llama 2 的 32K 扩到 128K：100K 来自 tiktoken，再加 28K 非英语。[Llama 3 博客](https://ai.meta.com/blog/meta-llama-3/) 官方称最多少切 15%。[Llama 3 论文](https://arxiv.org/abs/2407.21783) 官方称英语样本从 3.17 字符/token 升到 3.94。

做了什么：词表本身成为多语言预算。

为什么：32K 装不下中文词和长标识符。

带来什么：同一篇中文更短；嵌入表从「可以忽略」变成上亿到数十亿参数。Llama 4 继续扩到 `vocab_size=202048`。gpt-oss 用 o200k_harmony，201088。Qwen2 / Qwen3 一代常见约 152K；本仓 3.5 / 3.8 是 padded 后的 248320。

### 多语言与代码扩表：特殊 token 变成协议

扩表不只加汉字。各家把思考、工具、图像、FIM（Fill-in-the-Middle，填中间）做成独立 token，聊天模板（chat template）靠它们分段。没有统一协议，见下文 Harmony 与 ChatML。

### 无分词器探索：标明研究方向

固定词表会偏英语、怕错别字、对多语言不公平。BLT 把计算单位改成动态字节块，不是本仓部署选项。18 个模型全部仍要 tokenizer。

## 逐模型对照表

`vocab_size` 取 config 文本骨干。`tokenizer_class` 取 `tokenizer_config.json`。嵌入按 [README 公式](../30-model-cards/README.md#参数量拆分方法)：输入嵌入 = `vocab_size × hidden_size`（yaml `embedding_b`）；输出头不共享时再计一份（yaml `output_head_b`），`tie_word_embeddings=true` 时为 0。本表「含输出头」= 输入嵌入 + 输出头。

特殊 token 只列思考 / 工具 / 对话边界；占位 reserved 不抄。`added_tokens_decoder` 为空时，退回 `bos_token` / `eos_token` / `extra_special_tokens`。

| 模型 | `vocab_size` | `tokenizer_class` | `tie_word_embeddings` | 词嵌入 `vocab×hidden` | 含输出头 | 思考 / 工具 / 对话标记 |
| --- | --- | --- | --- | --- | --- | --- |
| [OLMo 3 32B](../30-model-cards/olmo-3-32b.md) | 100278 | `GPT2Tokenizer` | false | 0.513B | 1.03B | ChatML `<\|im_start\|>` `<\|im_end\|>`；FIM；无思考标记 |
| [DeepSeek-V4-Flash](../30-model-cards/deepseek-v4-flash.md) | 129280 | `PreTrainedTokenizerFast` | false | 0.530B | 1.06B | `<｜begin▁of▁sentence｜>` / `<｜end▁of▁sentence｜>`；`added_tokens_decoder` 空；无 chat_template |
| [DeepSeek-V4-Pro](../30-model-cards/deepseek-v4-pro.md) | 129280 | 同 Flash | false | 0.927B | 1.85B | 同 Flash。思考分档在仓库 `encoding/`，不在 tokenizer_config |
| [Gemma 4 26B-A4B](../30-model-cards/gemma-4-26b-a4b.md) | 262144 | `GemmaTokenizer` | true | 0.738B | 0.738B | `<\|think\|>`；`<\|tool>` / `<\|tool_call>` / `<\|tool_response>`；`<\|channel>`；`<\|turn>` |
| [Gemma 4 31B](../30-model-cards/gemma-4-31b.md) | 262144 | `GemmaTokenizer` | true | 1.409B | 1.409B | 同 26B-A4B |
| [Llama 4 Maverick](../30-model-cards/llama-4-maverick.md) | 202048 | `PreTrainedTokenizer` | false | 1.034B | 2.07B | `<\|header_start\|>` `<\|eot\|>` `<\|eom\|>` `<\|python_start\|>`；大量 reserved；无 `<think>` |
| [Llama 4 Scout](../30-model-cards/llama-4-scout.md) | 202048 | `PreTrainedTokenizer` | false | 1.034B | 2.07B | 同 Maverick |
| [Muse Glimmer 30B](../30-model-cards/muse-glimmer-30b.md) | 202048 | `TokenizersBackend` | false | 1.345B | 2.69B | Llama 家族 `<\|begin_of_text\|>` `<\|end_of_text\|>`；`added_tokens_decoder` 空 |
| [Phi-4](../30-model-cards/phi-4.md) | 100352 | `GPT2Tokenizer` | false | 0.514B | 1.03B | ChatML `<\|im_start\|>` `<\|im_sep\|>` `<\|im_end\|>`；FIM；无思考标记 |
| [MiniMax-M3](../30-model-cards/minimax-m3.md) | 200064 | `PreTrainedTokenizerFast` | false | 1.229B | 2.46B | `<think>` `</think>`；`<mm:think>`；`<tool_call>`；另有 `<function_call>` |
| [Mistral Large 3](../30-model-cards/mistral-large-3.md) | 131072 | `LlamaTokenizerFast` | false（`tied_embeddings`） | 0.940B | 1.88B | `[INST]`；`[THINK]`；`[TOOL_CALLS]` / `[TOOL_RESULTS]`；Tekken 词表 |
| [Kimi-K3](../30-model-cards/kimi-k3.md) | 163840 | `TikTokenTokenizer` | false | 1.174B | 2.35B | `[BOS]` `[EOS]` `<\|end_of_msg\|>` `[start_header_id]`；`<osagent_mode>`；无 `<think>` 字段 |
| [Nemotron 3 Nano](../30-model-cards/nemotron-3-nano.md) | 131072 | `PreTrainedTokenizerFast` | false | 0.352B | 0.705B | ChatML；`<think>` `</think>`；`<tool_call>`；另有 Mistral 风格 `[TOOL_CALLS]` |
| [gpt-oss-120b](../30-model-cards/gpt-oss-120b.md) | 201088 | `PreTrainedTokenizerFast` | false | 0.579B | 1.16B | Harmony：`<\|channel\|>` `<\|call\|>` `<\|constrain\|>` `<\|return\|>` `<\|message\|>` |
| [Qwen3.5-397B-A17B](../30-model-cards/qwen3.5-397b-a17b.md) | 248320 | `Qwen2Tokenizer` | false | 1.017B | 2.03B | ChatML；`<think>`；`<tool_call>` / `<tool_response>`；视觉/音频 pad |
| [Qwen3.8-2.4T-A95B](../30-model-cards/qwen3.8-2.4t-a95b.md) | 248320 | `Qwen2Tokenizer` | false | 2.034B | 4.07B | 与 3.5 同一套特殊 token；开源卡思考不可关 |
| [Hy4-preview](../30-model-cards/hy4-preview.md) | 120832 | `TokenizersBackend` | false | 0.742B | 1.48B | `<｜hy_start:opensource｜>` / `<｜hy_end:opensource｜>`；`added_tokens_decoder` 空 |
| [GLM-5.3](../30-model-cards/glm-5.3.md) | 154880 | `TokenizersBackend` | false | 0.952B | 1.90B | `<\|system\|>` `<\|user\|>` `<\|assistant\|>` `<\|observation\|>`；无 think 字段 |

DeepSeek、Hy4、Gemma、Muse 的 `added_tokens_decoder` 计数为 0，特殊符号写在 bos/eos 或并列字段里，不是「没有特殊 token」。Gemma 4 官方小模型把词嵌入单列：E2B 有效 2.3B、含嵌入 5.1B，词表占比比 31B 刺眼得多，见 [Gemma 4 模型卡](https://ai.google.dev/gemma/docs/core/model_card_4)。

## 词表规模趋势

| 档 | 大约词表 | 代表 | 收益 | 代价 |
| --- | --- | --- | --- | --- |
| 32K | 32000 | Llama 2 | 嵌入便宜 | 中文/代码碎 |
| ~100K | 100278–100352 | OLMo 3、Phi-4 | 仍偏 GPT-2 英语底盘 | 本次中文实测最碎 |
| 128K–131K | 128000–131072 | Llama 3；Nemotron、Mistral Large 3 | 官方称相对 Llama 2 最多少切 15% | 中文仍不如专表 |
| 151K–164K | ~152K；本仓 GLM 154880、Kimi 163840 | Qwen2/3 一代 | 中文词多 | 嵌入过亿 |
| 200K 级 | 200064–202048 | MiniMax、gpt-oss o200k、Llama 4 / Muse | 英语+代码+工具标记 | softmax 与嵌入都贵 |
| 248K | 248320 padded | Qwen3.5 / 3.8 | 中文实测最短之一 | 3.8 含输出头 4.07B |
| 262K | 262144 | Gemma 4 | 多语言官方 140+ 种 | 小模型嵌入可超过骨干 |

收益：同样的 token 预算能装下更多中文和更长的函数名。Llama 3 英语 3.94 字符/token 相对 Llama 2 的 3.17，来自 [Llama 3 论文](https://arxiv.org/abs/2407.21783)。TokLens（ACL 2026 SRW）在 15 种语言上测：中文「每 token 字符数」多数词表低于 1.0（一个汉字切成多于 1 个 token）；例外是 BLOOM 2.6、Qwen2.5 2.8、Gemma-2 2.2。[TokLens 论文](https://aclanthology.org/2026.acl-srw.18/)。

代价：输出层要对 `vocab_size` 做 softmax；未绑定则嵌入和输出头各一份。Qwen3.8 仅词表相关就约 4.07B。小模型更疼：Gemma 4 E2B 官方把有效参数和「含嵌入」分开报。本仓 18 个里相对最疼的是 Phi-4 / OLMo（约 1.03B 含输出头，占 14B–32B 的几个百分点）和 Nemotron（0.70B 含输出头，激活只有 3.2B）。

每 token 字节数没有一家把「本仓这 18 个词表 × 同一中文语料」写成官方表。下面用本地 tokenizer.json 实测补一刀，语料级数字继续引用 TokLens。

## 中文分词效率：本地实测

2026-09-16，用 `tokenizers` 库加载 Hugging Face 的 `tokenizer.json`（数 MB 到 31MB，**不是权重**），对下面 180 字 / 540 字节 UTF-8 的同一段中文计数。样本是技术说明句，不是平衡语料，不能替代 TokLens。

> 位置编码告诉模型每个词在句子里的顺序。没有它，猫吃鱼和鱼吃猫看起来几乎一样。旋转位置编码把位置写进查询和键的旋转角，让相对距离自然出现在点积里。长上下文的真正账单不在参数量，而在键值缓存随长度线性膨胀。同一段中文合同、财报脚注和代码注释，不同词表会切出完全不同的长度。开源旗舰把词表从三万扩到二十万以上，是为了少切汉字、少切标识符，而不是为了把嵌入表撑得更大。

| 词表 | 来源文件 | token 数 | 字符/token | 字节/token |
| --- | --- | --- | --- | --- |
| Qwen3.5 / 3.8 | `Qwen/Qwen3.5-397B-A17B` | 119 | 1.513 | 4.538 |
| DeepSeek-V4 | `deepseek-ai/DeepSeek-V4-Flash` | 120 | 1.500 | 4.500 |
| Llama 4 | `meta-llama/Llama-4-Scout-17B-16E-Instruct`（gated；词表实测加载镜像 tokenizer.json） | 122 | 1.475 | 4.426 |
| Gemma 4 | `google/gemma-4-31B` | 125 | 1.440 | 4.320 |
| gpt-oss o200k | `openai/gpt-oss-120b` | 147 | 1.224 | 3.673 |
| OLMo 3 | `allenai/Olmo-3-1125-32B` | 217 | 0.829 | 2.488 |

**本地实测。** 同机对一段英文对照句，六家都在 47–48 token，差距出现在中文。Llama 4 的 202K 词表在这段技术中文上已经贴近 Qwen / DeepSeek，不要再拿 Llama 2/3 的中文碎裂印象直接套 Scout。gpt-oss 与 OLMo 仍明显更碎。MiniMax / Kimi / GLM / Hy4 / Mistral 本次未下载 `tokenizer.json`，不填进实测表。

## chat template 与特殊 token

对话格式没有行业标准，只有几套互不认的括号。

**ChatML。** `<|im_start|>role` … `<|im_end|>`。本仓 OLMo、Phi-4、Qwen、Nemotron 都还在用。Qwen 在同一套 ChatML 里再加 `<think>` 与 `<tool_call>`。Nemotron 甚至 ChatML 与 `[TOOL_CALLS]` 并存。

**Llama 4 头标记。** `<|header_start|>` / `<|eot|>` / `<|python_start|>`。思考不走 `<think>` 字符串，而走模板角色。Muse 继承同一家族的 begin/end of text。

**Harmony。** gpt-oss 的强制格式。[官方说明](https://github.com/openai/gpt-oss) 写明不用 Harmony 行为不对。词表是 o200k 再加 Harmony 专用符，共 201,088。[模型卡](https://openai.com/index/introducing-gpt-oss/) 与 [Harmony 仓库](https://github.com/openai/harmony)：消息有角色层级 System > Developer > User > Assistant > Tool；内容走通道 `analysis`（思维链）、`commentary`（工具前言）、`final`（给用户看的答案）。工具调用用 `<|call|>`，不是 Qwen 的 `<tool_call>`。多轮要把历史思维链删掉再送。

**思考标记的分歧。** Qwen / MiniMax / Nemotron / Gemma 把思维链收进显式 token（`<think>` 或 `<|think|>`）。Mistral 用 `[THINK]`。DeepSeek V4 的思考分档不在 tokenizer_config。Kimi、GLM、Llama 4、Hy4 的 tokenizer_config **没有** think 字段；有的改走 `reasoning_effort` 一类请求参数。不要假设所有推理模型都会吐 `<think>`。

**工具调用的分歧。** Qwen / MiniMax / Nemotron：`<tool_call>`。Mistral / 部分 Nemotron：`[TOOL_CALLS]`。Harmony：`<|call|>` + `commentary` 通道。Gemma 4：`<|tool_call>` 与 `<|tool>`。MiniMax 另留 `<function_call>`。GLM 用 `<|observation|>` 接工具结果。接错一套模板，工具调用会整段变成普通文本。

## 关键数字表

词表与绑定已在逐模型表。这里只补「规模档 × 本仓谁在用」。

| 词表档 | 本仓模型 | 绑定嵌入 | 中文压缩印象 |
| --- | --- | --- | --- |
| ~100K GPT-2 底 | OLMo 3、Phi-4 | 否 | 本地实测最碎 |
| 120K–131K | Hy4、Nemotron、Mistral Large 3 | 否 | 未在本次中文样本上测 Hy4/Mistral |
| 129K DeepSeek | V4-Flash / Pro | 否 | 本地实测 120 token，与 Qwen 几乎并列 |
| 155K–164K | GLM-5.3、Kimi-K3 | 否 | 未测 |
| 200K 级 | MiniMax、gpt-oss、Llama 4、Muse | 否 | Llama 4 本地 122；gpt-oss 147 |
| 248K Qwen | 3.5 与 3.8 共用 | 否 | 本地最短 119 |
| 262K Gemma | 两张 Gemma 4 | 是 | 本地 125；小模型嵌入占比高 |

## 和别人比

- Qwen 把 ChatML、`<think>`、`<tool_call>` 和 248K 词表绑成一条产线，中文短、协议也最常见。
- gpt-oss 词表大，但 Harmony 与 Qwen 协议不互通；中文压缩在本次样本上明显不如 Qwen / DeepSeek / Llama 4。
- Gemma 4 词表最大且绑定嵌入，31B 还能消化 1.409B 词表；E2B 那种小模型会被 262K 拖成「一半参数在字典里」。
- Llama 4 / Muse 共用 202048，特殊 token 走 Meta 头标记，不走 `<think>`。
- DeepSeek 词表只有 129K，本次中文却几乎跟 248K 的 Qwen 打平，说明中文效率不只看词表数字，还看词表里装了什么。

## 工程上怎么用

- 计费和 128K 窗口都按 token。中文任务用 OLMo / 早期 Llama 词表，实际字数会短一截。换 Qwen / DeepSeek / Llama 4 能多塞页。
- 不要混用 chat template。gpt-oss 必须 Harmony；Qwen 必须 ChatML + `<think>`；Gemma 的 `<|think|>` 与 Qwen 的 `<think>` 不是同一个 token。
- `tie_word_embeddings=false` 时，量化/裁剪词表要同时动嵌入和输出头。Gemma 4 绑定，动一份即可。
- 私有化小模型先算 `vocab × hidden × (1 或 2)`。词表 262K 配 2B 级骨干，字典可能比脑子大。
- 评测中文长度用同一段原文数 token，不要用「词表更大所以一定更省」。本次样本里 Gemma 262K 并不比 Qwen 248K 更短。

## 术语表

| 中文 | English | 白话 |
| --- | --- | --- |
| 词元 | token | 模型读写的最小碎片，不一定是一个汉字 |
| 词表 | vocabulary | 合法 token 的集合，`vocab_size` 是它的长度 |
| 分词器 | tokenizer | 原文 ↔ token id 的翻译官 |
| 字节对编码 | BPE | 把高频相邻符号合并成词 |
| 生育率 | fertility | 每个空白词切出多少 token，越低越省 |
| 每 token 字符/字节 | CPT / BPT | 压缩率；中文常用字符/token |
| 绑定词嵌入 | tied embeddings | 输入表和输出头共用一份矩阵 |
| ChatML | Chat Markup Language | `<\|im_start\|>` 那套对话括号 |
| Harmony | harmony response format | gpt-oss 的通道式对话协议 |
| 填充中间 | FIM | 给前后文，让模型补中间 |
| 无分词器模型 | tokenizer-free / BLT | 直接读字节的研究方向 |

## 来源

- [Llama 3 博客（128K 词表，官方称最多少切 15%）](https://ai.meta.com/blog/meta-llama-3/)
- [Llama 3 论文 arXiv:2407.21783（英语 3.17→3.94 字符/token）](https://arxiv.org/abs/2407.21783)
- [Gemma 4 技术报告（词表 262k，SentencePiece）](https://arxiv.org/abs/2607.02770)
- [Gemma 4 官方模型卡](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/)
- [openai/harmony](https://github.com/openai/harmony)
- [openai/gpt-oss](https://github.com/openai/gpt-oss)
- [Byte Latent Transformer arXiv:2412.09871](https://arxiv.org/abs/2412.09871)
- [TokLens ACL 2026 SRW](https://aclanthology.org/2026.acl-srw.18/)
- [Qwen/Qwen3.5-397B-A17B 模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)
- [Qwen/Qwen3.8-2.4T-A95B 模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)
- 本仓 `data/raw/<slug>/tokenizer_config.json` 与 `config.json`
- 中文 token 表为 2026-09-16 本地实测，tokenizer.json 来自上表 HF 仓库
