# Chain-of-Thought Prompting Elicits Reasoning in Large Language Models

## Paper Info

- **Title**: Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
- **Authors**: Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H. Chi, Quoc V. Le, Denny Zhou
- **Venue**: NeurIPS 2022
- **Year**: 2022（arXiv v1: 2022-01；v6: 2023-01）
- **Institution**: Google Research, Brain Team

---

## Core Problem / 核心问题

LLM 在 NLP 上靠 scaling 取得了巨大进步，但**单纯 scaling model size 在推理类任务（arithmetic / commonsense / symbolic reasoning）上几乎没用** — scaling curve 是"平的"（flat scaling curve）。

当时已有两类思路，但各有局限：

1. **Rationale-augmented training/finetuning**（Ling et al. 2017、Cobbe et al. 2021）：让模型学会生成中间推理步骤
   - 问题：构造高质量 rationale 标注成本极高
2. **Few-shot prompting**（GPT-3，Brown et al. 2020）：用 in-context examples 教模型新任务
   - 问题：在需要推理的任务上效果差，且 scale 加大也无明显提升

**核心提问**：能否结合两者优势 — 不微调模型、只靠 prompt，就让 LLM 学会做多步推理？

---

## Key Contributions / 关键贡献

- 提出 **Chain-of-Thought (CoT) Prompting**：在 few-shot exemplar 中加入"中间推理步骤"，让模型在回答前先生成一段自然语言的思考过程
- 发现 CoT 是一种 **emergent ability of model scale** — 只有当模型规模达到 **~100B 参数**时才生效，小模型用 CoT 反而更差
- 在三大类推理任务上验证有效：**arithmetic / commonsense / symbolic reasoning**
- 在 GSM8K 数学题上，PaLM 540B + 8 个 CoT exemplars 直接刷新 SOTA，超越带 verifier 的 fine-tuned GPT-3
- 在 symbolic reasoning 上展示 **length generalization** — 训练只见过 2 步，推理时能泛化到 3-4 步（OOD）
- 通过精心设计的消融实验，证明 CoT 的收益**不是来自**"多算一些 token"或"激活知识"，而是真正来自**序列化的自然语言推理**

---

## Method Overview / 方法概述

## **核心思想（简单到惊人）**

标准 few-shot prompt 给的是 ⟨input, output⟩ 对：

```
Q: Roger has 5 tennis balls. He buys 2 more cans of 3 balls each. How many?
A: The answer is 11.
```

CoT prompt 把它扩展成 ⟨input, **chain of thought**, output⟩ 三元组：

```
Q: Roger has 5 tennis balls. He buys 2 more cans of 3 balls each. How many?
A: Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls.
   5 + 6 = 11. The answer is 11.
```

测试时模型看到新问题，会**模仿这种"先推理、再答案"的格式**自动生成推理链，最后再给出答案。

## **关键设计点**

- 实验使用 **8 个手写 exemplars**（除 AQuA 多选题用 4 个）
- 同一套 8 个 exemplars 用于**所有数学 benchmark**（不是每个数据集单独设计）
- exemplars **没有经过 prompt engineering**（论文专门强调，并在 §3.4 测试鲁棒性）
- 解码方式：**greedy decoding**（后续 Self-Consistency 论文证明可以靠多次采样 + majority vote 进一步提升）

## **CoT 的四个吸引人的属性**（Section 2 中作者的论证）

1. **分解多步问题**：能为复杂问题分配"更多的计算量"（intermediate tokens = extra compute）
2. **可解释性**：CoT 提供了一个查看模型推理过程的窗口，便于调试错误
3. **通用性**：原则上适用于任何"人类能用语言解决"的任务
4. **零训练成本**：现成大模型 + few-shot prompt 就能用

---

## Key Results / 关键结果

## **Arithmetic Reasoning（最强结果）**

5 个数学数据集：GSM8K、SVAMP、ASDiv、AQuA、MAWPS

GSM8K（多步数学题，最具挑战性）：

- 标准 prompting + GPT-3 175B：**15.6%**
- 标准 prompting + PaLM 540B：**18%**
- **CoT + PaLM 540B：57%**（新 SOTA）
- 对比：fine-tuned GPT-3 175B + verifier 的 prior best：55%

GSM8K 上 CoT 让最大 GPT/PaLM 模型的 solve rate **超过 2 倍提升**。

## **Emergent Ability（论文最重要的发现之一）**

CoT 的效果**强烈依赖模型规模**：

- 在 < 10B 参数的模型上，CoT 通常**反而损害性能**（生成的推理链"流畅但不合逻辑"）
- 在 ~100B 参数以上才出现明显增益
- 在 540B (PaLM) / 175B (GPT-3) 上效果最强
- 这一现象在 LaMDA (137B)、GPT-3 (175B)、PaLM (540B)、UL2 (20B)、Codex 上都被验证

## **Commonsense Reasoning**

5 个数据集：CSQA、StrategyQA、Date Understanding、Sports Understanding、SayCan

- PaLM 540B + CoT 在 StrategyQA 上达到 **75.6%**（超越 prior SOTA 69.4%）
- Sports Understanding：**95.4%**（超越普通体育爱好者 84%）
- CSQA 上增益较小（说明 CoT 不是万能的）

## **Symbolic Reasoning + 长度泛化**

设计了两个 toy task：

- **Last Letter Concatenation**：把人名中每个单词的最后一个字母拼起来（"Amy Brown" → "yn"）
- **Coin Flip**：状态追踪（"硬币是正面，A 翻了，B 没翻，现在是正面吗？"）

关键结果：

- In-domain（训练 2 步、测试 2 步）：PaLM 540B + CoT 达到接近 100% 准确率
- **OOD（训练 2 步、测试 3-4 步）**：标准 prompting **完全失败**，CoT 还能保持上升的 scaling curve
- 这表明 CoT 提供了**结构化的推理模板**，模型能将其推广到更长序列

## **消融实验（Section 3.3，非常重要）**

为了证明 CoT 的收益**真的来自序列化推理**，而不是其他因素，设计了 3 个对照：

- **Equation only**（只让模型输出方程，不写自然语言）：在 GSM8K 上没用，因为 GSM8K 的语义太复杂，无法直接翻译成方程
- **Variable compute only**（让模型输出等长的 "..."，提供同样多的"计算量"）：和 baseline 差不多 → 增益**不是来自多算 token**
- **Reasoning after answer**（先给答案再给推理）：和 baseline 差不多 → 增益**不是来自激活预训练知识**，模型确实**依赖前面的推理过程**得出最终答案

## **鲁棒性（Section 3.4）**

测试了多种扰动，CoT 都稳定优于 baseline：

- 3 位不同 annotator 写的推理链
- 简洁 vs 详细的推理风格
- 从 GSM8K 训练集随机采样的 exemplars（不同分布）
- 不同 exemplar 顺序
- 不同 exemplar 数量

但 prompt engineering **仍然重要** — 有的任务（如反转列表）只有特定 annotator 才能写出有效的 CoT。

## **错误分析（Appendix A.1）**

对 PaLM 62B 错误的 45 个样本人工分类：

- Semantic understanding 错误：20 个 → scale 到 540B 后修复 6 个
- One step missing 错误：18 个 → scale 到 540B 后修复 12 个
- Other（幻觉、重复、符号映射错误）：7 个 → 修复 4 个

说明 scaling 同时改善了**语义理解、逻辑完整性、符号操作**等多种能力。

---

## Strengths & Weaknesses / 优势与不足

## **优势**

- **简单到令人发指**：不需要训练、不需要梯度、不需要额外数据，只改 prompt 就能解锁推理能力
- **通用性强**：同一套 prompt 在多个数据集上都 work，跨 arithmetic / commonsense / symbolic 三大类
- **可解释性**：推理链给了一个调试模型的窗口（虽然不一定忠实反映模型真实计算过程）
- **鲁棒性好**：对 annotator、exemplar 选择、顺序、数量都不敏感
- **长度泛化**：在 symbolic task 上能从 2 步泛化到 4 步
- **零训练成本** → 与 Toolformer 这类需要 finetuning 的方法形成鲜明对比

## **不足**

- **强依赖模型规模**：< 100B 的模型基本不 work，部署成本高
- **不保证推理正确**：CoT 可能产生"看起来合理但完全错误"的推理链，会同时导致正确和错误答案
- **CoT 是否"真在推理"是个未解之谜**：作者明确承认"我们不知道模型是否真的在推理，还是在模仿推理的表面形式"
- **手写 exemplar 不可扩展**：虽然 8 个 exemplar 不算多，但对于复杂任务（如反转列表）需要 prompt engineering
- **CoT 与 prompt 风格强耦合**：换个 annotator 写的 CoT 性能可能差 30%（如 coin flip 任务从 99.6% 跌到 71.4%）
- **没有交互、没有外部工具**：纯文本推理，遇到大数计算仍可能算错（这是 ReAct 和 Toolformer 要解决的问题）

---

## Connections / 论文关联

**与已读论文的关系**

- **GPT-3**（Brown et al. 2020）：CoT 完全建立在 GPT-3 提出的 in-context learning 范式上，是对 few-shot prompting 的关键扩展
- **Scaling Laws**（Kaplan et al. 2020）：CoT 是 emergent ability 的代表性证据 — 论文同期作者 Wei et al. 2022 的 "Emergent Abilities of LLMs" 正是基于此类发现
- **ReAct**（Yao et al. 2023）：ReAct = CoT + Action（让模型在推理链中穿插工具调用）。可以理解为 ReAct 是 CoT 的"动作增强版"
- **Toolformer**（Schick et al. 2023）：解决"模型不会算数学"的另一条路 — Toolformer 通过 finetuning 教模型调用计算器；CoT 让模型自己一步步算。两者哲学完全不同：**Toolformer = 外包给工具，CoT = 内化为思考**
- **InstructGPT**（Ouyang et al. 2022）：本论文用的 GPT-3 是 text-davinci-002（InstructGPT 系列），说明 instruction tuning 后的模型对 CoT 的响应更好

**派生的后续工作（构成了一个完整的推理增强家族）**

- **Self-Consistency**（Wang et al. 2022）：CoT + 多次采样 + majority vote，立即可用的强化
- **Zero-shot CoT**（Kojima et al. 2022）：只加一句 "Let's think step by step" 就能 trigger CoT，连 exemplar 都省了
- **Least-to-Most Prompting**（Zhou et al. 2022）：把复杂问题分解为子问题，逐个解决
- **Tree of Thoughts (ToT)**（Yao et al. 2023）：把 CoT 的"链"扩展为"树"，允许 backtracking 和 lookahead — 是 Phase 3 的下一篇要读的论文
- **STaR**（Zelikman et al. 2022）：把 CoT 反过来用 — 让模型用 CoT 生成训练数据来 finetune 自己（self-evolving 路线的起点之一）

**对 Self-Evolving Agents 方向的意义**

- CoT 提供了**让 agent 拥有"思考"过程**的最简方式
- 大量 self-evolving 工作（Reflexion、STaR）都建立在 "CoT 输出可以被分析、被反思"这个基础上
- 但 CoT 的局限（不保证正确、规模依赖）也催生了一系列改进方向 — 比如如何 verify、如何 self-correct、如何在小模型上获得 CoT 能力

---

## Key Takeaways / 关键要点

1. **CoT 是 LLM 时代最重要的 prompting 技术之一** — 用一个极其简单的方法（在 prompt 里加入推理步骤）解锁了大模型的推理能力，证明"提示工程"本身就是一种强大的能力激发方式
2. **推理是一种 emergent ability** — 100B 以下没有，100B 以上突然涌现。这一发现重塑了人们对 scaling 的理解：不只是"性能更好"，而是"出现新能力"
3. **消融实验设计极其漂亮**（equation only / variable compute / reasoning after answer）— 用三个对照精确隔离出"序列化自然语言推理"这一关键变量，是 prompting 研究的方法论范本
4. **CoT 的本质是"让模型在生成答案前先生成更多与答案相关的 token"** — 它把原本一步预测的难题，拆解为模型擅长的"next-token prediction"序列
5. **CoT 不解决一切问题** — 在小模型上无效、不保证推理正确、对 prompt 风格敏感。这些局限直接催生了 Self-Consistency、ToT、STaR、Reflexion 等一系列后续工作

---

## Open Questions / 开放问题

- **CoT 真的是"推理"吗？** 模型生成的推理链与它真实的内部计算过程是否一致？这是 mechanistic interpretability 的核心问题之一
- **为什么 CoT 是 emergent 的？** 100B 这个阈值的本质是什么？是参数量？训练数据量？某种 phase transition？
- **如何在小模型上获得 CoT 能力？** 蒸馏？专门的 CoT 数据 finetuning？（STaR、Orca 等工作的方向）
- **如何 verify CoT 的正确性？** 推理链可能"过程错但答案对"或"过程对但答案错"。需要 verifier 或 self-consistency 这类机制
- **CoT 能否与 search / planning 结合？** ToT 把链扩展为树，但还有更多可能：图、循环、与 MCTS 结合等
- **CoT 在多模态、code、agent 等场景的最佳形态是什么？** 例如代码生成中的 scratchpad、agent 中的 ReAct 格式
- **从 Self-Evolving 角度**：能否让模型自己学会"何时应该 CoT、何时直接回答"？目前是 prompt 工程师在决定，能否让 agent 自主决定？
