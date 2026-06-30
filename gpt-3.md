# Language Models are Few-Shot Learners (GPT-3)

## Paper Info

- **Title**: Language Models are Few-Shot Learners
- **Authors**: Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, et al.
- **Venue**: NeurIPS 2020
- **Year**: 2020
- **Institution**: OpenAI

---

## Core Problem / 核心问题

2020 年之前，NLP 的主流范式是 Pre-train + Fine-tune（如 BERT），存在三个问题：

1. **每个任务都需要大量标注数据**：收集成本高，限制了应用范围
2. **微调可能学到虚假相关**：模型在窄分布上过拟合，泛化能力存疑
3. **和人类的学习方式差距大**：人类只需要几个示例或一段指令就能做新任务，现有系统做不到

**核心提问**：如果把语言模型做到极致大（175B 参数），它能否不经微调、仅靠几个示例就完成各种任务？

---

## Key Contributions / 关键贡献

- 训练了 **GPT-3**（175B 参数），比之前最大的 dense 模型大 10 倍
- 提出并系统验证了 **In-context Learning** 范式：不更新参数，通过 prompt 中的示例让模型完成任务
- 定义了 **zero-shot / one-shot / few-shot** 三种评估设置，构建了从"无示例"到"多示例"的评估框架
- 在多个任务上 few-shot 接近甚至超过微调的 SOTA（如 TriviaQA、LAMBADA）
- 发现 **in-context learning 是大模型的涌现能力**：小模型几乎不会利用示例，大模型能力随规模急剧增长
- 揭示了 **Scaling 的可预测性**：性能和计算量呈 power law 关系，跨 3 个数量级仍成立

---

## Method Overview / 方法概述

## **核心思路：不创新架构，只做 Scaling**

GPT-3 的方法论和 GPT-2 完全一样，只是把模型、数据、训练规模都放大了。论文原文明确说：*"Our basic pre-training approach... is similar to the process described in [GPT-2], with relatively straightforward scaling up."*

## **模型架构**

标准 Transformer Decoder（和 GPT-2 相同）：
- Masked Self-Attention（自回归，只看左边）
- Pre-Norm（LayerNorm 在 Attention/MLP 之前）
- 上下文窗口：2048 tokens
- 新增交替使用 dense 和 sparse attention（类似 Sparse Transformer）

## **模型配置**

从 125M 到 175B，共训练了 8 个不同大小的模型：

- GPT-3 Small: 12层, D=768, 12 heads, 125M 参数
- GPT-3 175B: 96层, D=12288, 96 heads, 175B 参数
- 所有模型都训练了 300B tokens（控制数据量，只变模型大小）
- 模型的具体配置（层数、维度）考虑了 GPU 并行效率和负载均衡

## **训练数据**

- Common Crawl（过滤后）：410B tokens，权重 60%
- WebText2：19B tokens，权重 22%
- Books1 + Books2：67B tokens，权重 16%
- Wikipedia：3B tokens，权重 3%
- 高质量数据被多次使用（Wikipedia 看了 3.4 遍），低质量数据看不到一遍
- 93% 的数据是英语

## **四种评估设置**

```
Fine-tuning：更新参数，需要大量标注数据（论文不用这种）
Few-shot：  不更新参数，prompt 中给 10~100 个示例
One-shot：  不更新参数，prompt 中给 1 个示例
Zero-shot： 不更新参数，只给自然语言指令
```

## **评估方式**

- **选择题任务**：计算每个选项的 per-token log likelihood，选概率最高的。部分任务用 unconditional normalization 消除选项的先验偏好
- **生成任务**：用 beam search（beam=4, length penalty=0.6）直接生成答案
- **Few-shot 的具体实现**：从训练集随机抽 K 个示例，拼成长文本，模型在最后一个问题处续写

## **In-context Learning 的本质**

模型参数完全不变，"学习"发生在 Attention 机制中：模型读到 prompt 中的示例时，通过 Self-Attention 理解任务模式，然后用同样的模式处理测试问题。这是一种在前向传播中完成的隐式学习，不涉及梯度更新。

---

## Key Results / 关键结果

## **Scaling 的 Power Law（Figure 3.1）**

- 训练 loss 和计算量在 log-log 坐标上呈近似直线关系
- 从 125M 到 175B（跨 3 个数量级），趋势没有偏离
- 验证了 Scaling Laws 论文的预测：scaling 是可预测的

## **Closed Book QA（Table 3.3）**

- TriviaQA few-shot：71.2%，超越所有微调模型（包括有检索系统的 RAG: 68.0%）
- NaturalQuestions few-shot：29.9%，仍不如微调 SOTA（44.5%）
- TriviaQA 偏常识知识（模型容易记住），NaturalQuestions 更多样更难

## **翻译（Section 3.3）**

- 德语→英语 few-shot：40.6 BLEU，超过有监督 SOTA（40.2 BLEU）
- 法语→英语 few-shot：32.6 BLEU，接近有监督 SOTA（35.0 BLEU）
- 英语→法语 few-shot：21.2 BLEU，远低于有监督 SOTA（45.6 BLEU）
- 翻译到英语强、翻译到外语弱，因为 93% 训练数据是英语

## **LAMBADA（Table 3.2）**

- Few-shot 通过改变 prompt 格式（填空式），准确率达到 86.4%，超过之前 SOTA 18 个点
- 展示了 few-shot 的灵活性：不仅给示例，还让模型理解任务格式和规则

## **SuperGLUE（Section 3.7）**

- GPT-3 few-shot 平均 71.8，超过 fine-tuned BERT_LARGE（69.0）
- 但远不如专门优化的 SOTA（T5+多任务：89.3）

## **算术（Section 3.9.1）**

- 两位数加法 100%，三位数 98.9%，四位数 80.4%，五位数 44.1%
- 算术能力是涌现的：13B 模型才"开始"展现，小模型几乎不会
- 乘法远难于加减法（两位数乘法仅 29.2%）

## **核心 Scaling 发现（Figure 1.3）**

- 模型越大，zero-shot 稳步提升，但 few-shot 提升更快
- 即 few-shot 和 zero-shot 的差距随模型增大而增大
- **结论：in-context learning 是大模型的涌现能力，小模型不具备**

---

## Strengths & Weaknesses / 优劣分析

## **Strengths**

- **范式变革**：从"每个任务训练一个模型"到"一个模型做所有任务"，大幅降低了使用门槛
- **实验规模空前**：8 个模型、几十个任务、三种评估设置，实验非常充分
- **诚实的分析**：明确列出了 GPT-3 失败的任务和局限性，没有只报好结果
- **前瞻性的 insight**：局限性部分预言了后续研究方向（RLHF、多模态、知识蒸馏）
- **Scaling 的可预测性**：证明 power law 跨 3 个数量级仍成立，给后续 scaling 提供了信心

## **Weaknesses**

- **单向架构的局限**：在 NLI、文本对比、阅读理解等需要双向理解的任务上表现不佳
- **预训练目标粗糙**：每个 token 等权预测，没有区分重要性
- **推理成本极高**：175B 参数需要多块 GPU，实际部署困难
- **in-context learning 本质不明**：是真的在"学"还是在"回忆"预训练见过的模式？论文坦承不知道
- **不可复现**：175B 模型的训练成本（约 1200 万美元）使得学术界无法复现
- **长文本质量问题**：语义重复、失去连贯性、自相矛盾

---

## Connections / 相关工作联系

## **承前**

- **Transformer** (2017): GPT-3 使用其 Decoder 架构
- **GPT-1** (2018): 确立了 Transformer Decoder + 自回归预训练的路线
- **GPT-2** (2019): 发现了 zero-shot 能力，GPT-3 是其直接的 scaling 延续
- **BERT** (2019): GPT-3 的对立面——双向 vs 单向，微调 vs in-context learning
- **Scaling Laws** (Kaplan et al., 2020): 为 GPT-3 的 scaling 决策提供了理论指导

## **启后**

- **InstructGPT / ChatGPT** (2022): 用 RLHF 解决了 GPT-3 "不听指令"的问题，论文 Section 5 预言了这个方向
- **Chain-of-Thought** (2022): 通过让模型"一步步思考"来解决 GPT-3 在推理任务上的弱项
- **LLaMA** (2023): 用更多数据训练更小的模型，解决 GPT-3 的推理成本问题
- **GPT-4** (2023): 加入多模态，解决 GPT-3 "不接地气"（lack grounding）的问题

---

## Key Takeaways / 核心要点

1. **In-context learning 是 GPT-3 的核心发现**：不更新参数，仅靠 prompt 中的示例就能完成各种任务。这种能力是大模型的涌现特性——小模型不具备，模型越大能力越强
2. **Scaling 是可预测的**：性能和计算量呈 power law 关系，跨 3 个数量级仍成立。这意味着"继续做大"是一个有理论支撑的策略
3. **GPT-3 的方法论极致简单**：和 GPT-2 完全相同的架构和训练方式，纯靠 scaling。与 ViT 的研究策略一脉相承——"不创新架构，只做 scaling，让实验结果说话"
4. **Few-shot 的灵活性超越微调**：通过改变 prompt 格式（如 LAMBADA 的填空式），可以灵活地定义任务，这是固定输入输出格式的微调做不到的
5. **GPT-3 的局限性预言了后续发展**：预训练目标粗糙 → RLHF；缺乏多模态 → GPT-4V；推理成本高 → LLaMA 和蒸馏；推理能力弱 → Chain-of-Thought

---

## Open Questions / 待探索问题

1. **In-context learning 的本质是什么？** 模型是在推理时"学新东西"还是在"回忆"预训练见过的模式？这个问题至今没有定论
2. **Scaling 的极限在哪？** Power law 会一直成立吗？会不会有一个"瓶颈"？后续 Chinchilla (2022) 发现 GPT-3 其实训练不够充分（数据量不够）
3. **为什么 GPT（单向）路线最终胜过了 BERT（双向）路线？** 理论上双向更强，但 GPT 系列通过 scaling 实现了更通用的能力。是因为自回归目标更适合 scaling，还是因为生成能力本身更有价值？
4. **预训练目标能否改进？** 每个 token 等权预测显然不是最优的。InstructGPT 用 RLHF 部分解决了这个问题，但更好的预训练目标是否存在？
5. **如何让小模型也获得 in-context learning 能力？** 目前这是大模型的特权，如果能让小模型也具备，将大幅降低使用门槛

---

*阅读日期：2026-03-22*
*学习计划进度：Phase 2 - 论文 1/4 完成*
*下一篇：Training Language Models to Follow Instructions (InstructGPT) (Ouyang et al., 2022)*
