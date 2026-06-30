# Toolformer: Language Models Can Teach Themselves to Use Tools

## Paper Info

- **Title**: Toolformer: Language Models Can Teach Themselves to Use Tools
- **Authors**: Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, Thomas Scialom
- **Venue**: arXiv preprint (Meta AI Research)
- **Year**: 2023
- **Institution**: Meta AI Research

---

## Core Problem / 核心问题

LLM 有几个**靠 scaling 也解决不了**的固有缺陷：

1. **无法获取最新信息**：训练数据有截止日期，不知道最近发生了什么
2. **幻觉（hallucination）**：编造不存在的事实
3. **低资源语言能力差**：训练数据中少数语言占比太低
4. **数学计算不准**：LLM 本质是 next-token prediction，不是计算器
5. **没有时间概念**：不知道"今天是几号"

这些问题都可以通过调用外部工具解决，但当时的方法要么需要**大量人工标注**（成本高），要么只能在**特定任务**中使用工具（不通用）。

**核心提问**：能否让 LLM 以自监督的方式，自主学会在文本生成过程中何时、如何调用外部工具？

---

## Key Contributions / 关键贡献

- 提出 **Toolformer**：通过自监督学习让 LLM 学会在文本中自主插入 API 调用，无需大量人工标注
- 设计了基于 **perplexity 过滤**的数据构造方法：用模型自身的 loss 判断哪些 API 调用有用，只保留真正降低 loss 的调用作为训练数据
- 基于 GPT-J（6.7B）的 Toolformer 在数学任务上**大幅超越 GPT-3（175B）**（ASDiv: 40.4 vs 14.0），证明小模型+工具可以超越大模型
- 集成了 **5 种工具**（QA 系统、计算器、Wikipedia 搜索、机器翻译、日历），模型自主决定在不同场景使用哪个工具
- Finetuning 后模型的基础语言建模能力**没有损失**（perplexity 不变）

---

## Method Overview / 方法概述

## **API 调用的文本表示**

用特殊 token 将 API 调用嵌入普通文本中：

- 不含结果：`<API> api_name(input) </API>`
- 含结果：`<API> api_name(input) → result </API>`

实际实现中用 `[`、`]`、`->` 代替特殊 token，无需修改模型词表。

## **五步数据构造 + 训练流程**

**第一步：Sampling — 采样候选 API 调用**

- 对每个 API 编写一个 few-shot prompt，展示该 API 的使用方式
- 用 LLM（GPT-J）对大规模文本数据集（CCNet 子集）进行标注
- 对文本中每个位置，计算模型生成 `<API>` token 的概率，超过阈值 $\tau_s$ 的位置作为候选
- 在每个候选位置采样最多 $m$ 个 API 调用

**第二步：Executing — 执行 API 调用**

- 真正调用外部工具（QA 系统、计算器等），获取返回结果
- 这是整个流程中**唯一真正调用 API 的阶段**（finetuning 时不调 API）

**第三步：Filtering — 过滤无用的 API 调用（核心创新）**

用模型自身的 loss 来判断一个 API 调用是否"有用"：

- $L_i^+$：给模型 API 调用 + 返回结果后，预测后续 token 的 loss
- $L_i^-$：取以下两者中较小的 loss：(a) 什么都不给；(b) 给 API 调用但不给结果

过滤准则：只保留满足 $L_i^- - L_i^+ \geq \tau_f$ 的 API 调用，即**返回结果使 loss 降低了至少 $\tau_f$**

权重函数 $w_t = \max(0, 1-0.2t)$ 确保只衡量 API 对**紧接着的 5 个 token** 的帮助程度（归一化后使用）

**第四步：Merge — 构造增强数据集 $C^*$**

- 将过滤后的 API 调用插入原始文本，得到增强数据集 $C^*$
- $C^*$ 除了插入的 API 调用外，与原始数据集 $C$ 完全相同 → 保证不损害通用语言能力

**第五步：Finetune — 微调模型**

- 在 $C^*$ 上用标准 causal language modeling 目标训练（next-token prediction）
- 超参数：batch size 128，learning rate 1e-5，前 10% linear warmup
- 模型学会：何时生成 `<API>`、调用哪个 API、传什么参数、生成 `→` 等待结果

## **推理时的运行方式**

- 模型正常生成文本
- 当生成 `→` token 时，外部程序暂停生成，调用对应 API，将返回结果和 `</API>` 插入上下文
- 模型继续生成后续文本
- 解码策略：当 `<API>` 在 top-k（k=10）最可能 token 中时就触发 API 调用（而非只在最可能时），增加工具使用倾向
- 限制每个输入最多一次 API 调用，防止无限循环

---

## **五种工具**

- **Question Answering**：Atlas（retrieval-augmented LM），回答事实性问题
- **Calculator**：四则运算，结果保留两位小数
- **Wikipedia Search**：BM25 检索器，返回 Wikipedia 片段
- **Machine Translation**：NLLB（600M 参数），200 种语言翻译到英文
- **Calendar**：返回当前日期，无需输入

---

## Key Results / 关键结果

## **数学任务 — Toolformer 最大的胜利**

6.7B 的 Toolformer 碾压 175B 的 GPT-3：

- ASDiv: Toolformer **40.4** vs GPT-3 14.0（97.9% 的样本调用了计算器）
- SVAMP: Toolformer **29.4** vs GPT-3 10.0
- MAWPS: Toolformer **44.0** vs GPT-3 19.8

## **知识任务 LAMA**

- Toolformer 大幅超越 GPT-3（T-REx: 53.5 vs 39.8）
- 98.1% 的样本调用了 QA 工具

## **QA 任务**

- Toolformer 超越同规模 baseline（WebQS: 26.3 vs 18.5），主要使用 Wikipedia 搜索
- 但仍落后于 GPT-3(175B)（WebQS: 26.3 vs 29.0）
- 原因：搜索引擎太简陋（BM25），且模型不能交互式搜索

## **语言建模能力没有损失**

- WikiText 和 CCNet 上的 perplexity，Toolformer(disabled) 与 GPT-J+CC 完全一样
- 证明 API 调用的 finetuning 不会伤害基础语言能力

## **Scaling Law**

- 工具使用能力需要模型至少 **775M 参数**才会涌现
- 更小的模型（124M, 355M）有没有工具效果一样 — 学不会用工具
- 越大的模型，工具使用能力越强

## **数据质量分析（Table 10）**

- 过滤分数 $L^- - L^+$ 高的 API 调用直觉上也是有用的（如 Wikipedia 搜索返回精确匹配信息，得分 5.49）
- 分数低或为负的调用通常无用或有害（如不合理的问题，得分 -1.23）

---

## Strengths & Weaknesses / 优势与不足

## **优势**

- **自监督学习**：不需要人工标注"哪里该用工具"，模型自己判断。论文指出"人类觉得有用的位置和模型觉得有用的位置可能不同"
- **不损害通用性**：增强数据集 $C^*$ 保留了原始文本，finetuning 后 perplexity 不变
- **小模型超越大模型**：6.7B + 工具 > 175B 无工具，在数学和知识任务上优势显著
- **过滤机制设计精妙**：用 $L^- - L^+$ 自动判断 API 调用质量，$L^-$ 取 min 排除了"格式暗示"的干扰
- **通用框架**：对工具的唯一要求是输入输出可以表示为文本，易于扩展新工具

## **不足**

- **不能链式调用工具**：无法把一个工具的输出作为另一个工具的输入（如先查日期再查事件），因为训练数据中 API 调用是独立采样的
- **不能交互式使用工具**：不能搜索 → 发现结果不好 → 换关键词重搜。这是 ReAct 的优势
- **对输入措辞敏感**：同样的意思换个说法，模型可能就不调 API 了
- **样本效率低**：处理百万级文档，Calculator 工具只筛出几千条有用样本
- **每次输入最多一次 API 调用**：限制了复杂任务的处理能力

---

## Connections / 论文关联

**与 ReAct 的对比（核心比较）**

- **ReAct**：Prompting 方式，不改模型 → 可交互式使用工具、有显式推理链 → 需要大模型（540B）、难以泛化到新任务
- **Toolformer**：Finetuning 方式，改模型参数 → 工具使用能力内化、自主判断何时用 → 小模型即可（6.7B），但不能链式/交互式调用
- 两者回答同一问题的不同方面：ReAct 重在"推理+行动的交互"，Toolformer 重在"自监督的工具学习"

**其他关联**

- **GPT-3**（Brown et al., 2020）：Toolformer 利用 in-context learning 能力来采样 API 调用
- **STaR**（Zelikman et al., 2022）：Toolformer 的 bootstrapping 思想与 STaR 的自我训练类似
- **WebGPT**（Nakano et al., 2021）：同样让 LLM 使用搜索引擎，但需要大量人类反馈做 RL，Toolformer 用自监督方式替代
- **TALM**（Parisi et al., 2022）：最接近的先行工作，也用自监督目标教模型使用计算器和搜索引擎，但只在特定下游任务上验证
- **Scaling Laws**（Kaplan et al., 2020）：Toolformer 发现工具使用能力也有涌现现象（775M+ 才出现）

---

## Key Takeaways / 关键要点

1. **让模型自己判断在哪里用工具，比人工标注更合理** — 模型觉得有用的位置和人类觉得有用的位置可能不同
2. **用 loss 来过滤训练数据是一种强大的自监督信号** — $L^- - L^+$ 过滤准则让模型自己为自己构造高质量训练数据
3. **小模型 + 工具可以超越大模型** — 6.7B Toolformer 在数学任务上碾压 175B GPT-3，说明工具使用是一种"力量倍增器"
4. **工具使用能力是一种涌现能力** — 需要模型达到一定规模（775M+）才能学会
5. **Toolformer 和 ReAct 代表了两种互补的范式** — 一个通过 finetuning 内化工具能力，一个通过 prompting 实现推理+行动的交互；真正强大的 Agent 系统可能需要结合两者

---

## Open Questions / 开放问题

- 如何让 Toolformer 学会**链式调用工具**（tool chaining）？需要在数据构造阶段引入多步 API 调用的样本
- 能否结合 ReAct 的交互式推理和 Toolformer 的自监督工具学习？
- 过滤阈值 $\tau_f$ 的选择对最终效果影响多大？有没有自动选择阈值的方法？
- Toolformer 的方法能否扩展到更复杂的工具（如代码解释器、数据库查询）？
- 随着模型规模增大，工具使用能力的涌现曲线会如何变化？
