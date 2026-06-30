# ReAct: Synergizing Reasoning and Acting in Language Models

## Paper Info

- **Title**: ReAct: Synergizing Reasoning and Acting in Language Models
- **Authors**: Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao
- **Venue**: ICLR 2023
- **Year**: 2023
- **Institution**: Princeton University, Google Research (Brain team)

---

## Core Problem / 核心问题

2022 年，LLM 的两大能力被**分开研究**，各有致命缺陷：

1. **Reasoning（推理）**：以 Chain-of-Thought（CoT）为代表，让模型生成推理链。但推理完全封闭在模型内部，无法获取外部信息，导致严重的 **hallucination（幻觉）**—— 56% 的失败来自编造事实
2. **Acting（行动）**：以 WebGPT 为代表，让模型调用 API 搜索信息。但没有显式的推理过程，模型可能盲目行动、无法综合信息得出答案

**核心提问**：能否像人类一样，将"想"和"做"交织进行——用推理指导行动（reason to act），用行动支持推理（act to reason）？

---

## Key Contributions / 关键贡献

- 提出 **ReAct**：一种通用的 prompting 范式，让 LLM 在 Thought（推理）和 Action（行动）之间交替生成，形成 Thought → Action → Observation → Thought → ... 的闭环
- 核心公式 **$\hat{A} = A \cup L$**：将动作空间扩展为"真实动作 + 自然语言思考"的并集，Thought 不影响环境但更新模型的工作记忆（上下文）
- 在 **4 个不同领域**的任务上验证有效性：知识问答（HotpotQA）、事实验证（FEVER）、文本游戏（ALFWorld）、网页导航（WebShop）
- 提出 **ReAct + CoT-SC 组合策略**：利用两种方法的互补性（ReAct 事实性强但灵活性差，CoT 灵活但易幻觉），在两个知识推理任务上取得最佳效果
- 发现 finetuned ReAct 大幅优于 finetuned CoT/Standard，因为 ReAct 教模型的是**技能（使用工具）**而非**知识（记忆事实）**

---

## Method Overview / 方法概述

## **形式化框架**

标准 Agent-Environment 交互设定：

- 时间步 $t$，agent 从环境获得观察 $o_t \in O$，根据策略 $\pi(a_t | c_t)$ 选择动作 $a_t \in A$
- 上下文 $c_t = (o_1, a_1, \cdots, o_{t-1}, a_{t-1}, o_t)$ 是完整的历史记录
- 策略 $\pi$ 就是 LLM 本身，$c_t$ 就是 prompt

**ReAct 的核心创新**：将动作空间扩展为 $\hat{A} = A \cup L$

- $A$ = 真实动作（如 search, lookup, finish），会影响环境，触发 Observation
- $L$ = 自然语言空间，agent 从中生成 Thought，**不影响环境**，但会更新上下文 $c_{t+1} = (c_t, \hat{a}_t)$
- Thought 是"无副作用的动作"：不改变外部世界，但改变模型的"工作记忆"

## **Thought 的五种功能（自然涌现，非预设）**

1. **目标分解**："I need to search X, find Y, then find Z"
2. **常识注入**："pepper shakers are likely in cabinets, countertops..."
3. **信息提取**："X was started in 1844"
4. **进度追踪**："Now I find the pepper shaker. Next, I need to put it in drawer."
5. **异常处理**："Front Row is not found. I need to search Front Row (software)"

## **两种 Thought 密度策略**

- **Dense thought**（知识推理任务）：每步严格交替 Thought → Action → Observation
- **Sparse thought**（决策任务）：Thought 只在关键节点出现，由模型自行决定何时"思考"

## **实现方式**

不需要修改模型架构或训练，纯靠 prompting：

- 人工标注几条完整的 ReAct 轨迹作为 few-shot 示例放入 prompt
- LLM 通过 in-context learning 学会遵循 Thought-Action-Observation 格式
- 外部程序解析 LLM 输出：检测到 Thought 则拼入上下文继续生成，检测到 Action 则调用 API 获取 Observation 再拼入上下文

---

## Key Results / 关键结果

## **知识推理任务（HotpotQA / FEVER）**

使用 PaLM-540B，各方法的 prompting 结果：

- HotpotQA (EM): Standard 28.7 / CoT 29.4 / CoT-SC 33.4 / Act 25.7 / ReAct 27.4 / **ReAct→CoT-SC 35.1**
- FEVER (Acc): Standard 57.1 / CoT 56.3 / CoT-SC 60.4 / Act 58.9 / ReAct 60.9 / **CoT-SC→ReAct 64.6**
- ReAct 单独使用与 CoT 互有胜负，但 **ReAct + CoT-SC 组合在两个任务上都是最佳**
- 组合方法用 3-5 个 CoT-SC samples 就达到纯 CoT-SC 21 个 samples 的效果，效率提升 4-7 倍

## **决策任务（ALFWorld / WebShop）**

- ALFWorld: ReAct best-of-6 成功率 **71%**，远超 Act(45%) 和 BUTLER(37%, 用 10 万条训练数据的模仿学习)
- WebShop: ReAct 成功率 **40%**，比 IL+RL 方法(28.7%) 高 10 个百分点
- ReAct 只用 1-2 个 in-context example，数据效率比传统方法高数万倍

## **Finetuning 结果**

- 用 PaLM-540B prompting 生成的 3000 条正确轨迹（bootstrapping）微调小模型
- PaLM-8B finetuned ReAct 超过所有 PaLM-62B prompting 方法
- PaLM-62B finetuned ReAct 超过所有 PaLM-540B prompting 方法
- 核心原因：ReAct/Act finetuning 教模型**使用工具的技能**，Standard/CoT finetuning 教模型**记忆事实**，前者更 generalizable

---

## **错误分析（Table 2，人工标注 200 个样本）**

## **成功模式**

- ReAct 答对时 **94%** 推理和事实都正确（True Positive），CoT 只有 86%
- CoT 有 14% 的成功是"蒙对的"（False Positive）—— 推理链有错但答案碰巧对

## **失败模式**

- **Hallucination**: CoT **56%** vs ReAct **0%** —— ReAct 完全消除了幻觉问题
- **Reasoning error**: ReAct **47%** vs CoT 16% —— ReAct 的结构约束降低了推理灵活性，模型容易陷入重复循环
- **Search result error**: ReAct 独有 **23%** —— 搜索返回空或无用结果时模型难以恢复
- **Label ambiguity**: 两者均约 28-29% —— 评估指标（Exact Match）的问题，非方法缺陷

**核心 Trade-off: Factuality vs. Flexibility**

- CoT：高灵活性、低事实性 → 推理自由但容易编造事实
- ReAct：高事实性、低灵活性 → 基于真实信息但推理受结构约束
- 组合方法互补：ReAct 搜不到就回退 CoT-SC，CoT-SC 不确定就回退 ReAct

---

## Strengths & Weaknesses / 优势与不足

## **优势**

- **极简实现**：不改模型架构、不需训练，纯 prompt engineering，few-shot 即可工作
- **通用性强**：同一框架适用于 QA、事实验证、文本游戏、网页导航等完全不同的任务
- **可解释性好**：轨迹是 human-readable 的，人类可以看到模型"为什么这么做"
- **可控性高**：人类可以通过 thought editing 在运行中纠正模型行为
- **消除幻觉**：通过外部信息源 grounding，幻觉错误降为 0%
- **实验设计干净**：所有 baseline 从 ReAct prompt ablation 得来，确保公平对比

## **不足**

- 推理灵活性受限于 Thought-Action-Observation 的交替结构，容易陷入**重复循环**
- 对搜索质量高度依赖，搜索失败时**难以恢复**
- Few-shot prompting 有天花板，离 Supervised SOTA 仍有很大差距（HotpotQA: 35.1 vs 67.5）
- Finetuning 部分细节不够明确（训练时 Observation 的处理方式、推理时是否仍调用 API 等未详细说明）
- 仅在 PaLM-540B 和 GPT-3 上验证，未测试更多模型

---

## Connections / 论文关联

- **认知科学基础**：方法灵感来自 Vygotsky 的 inner speech（内部语言）理论 —— 人类用语言化的"自言自语"进行自我调节和工作记忆维护
- **依赖 GPT-3 的 in-context learning**（Brown et al., 2020）：ReAct 的 prompting 方式建立在 few-shot learning 能力之上
- **扩展 CoT**（Wei et al., 2022）：在推理链基础上加入外部交互，解决 CoT 的幻觉问题
- **对比 WebGPT**（Nakano et al., 2021）：同样让 LLM 搜索网页，但 WebGPT 无显式推理且依赖昂贵的 RLHF
- **启发后续工作**：直接影响了 LangChain、AutoGPT 等 Agent 框架的设计，以及 Toolformer（下一篇要读的论文）
- **Finetuning 思路来自 STaR**（Zelikman et al., 2022）：用模型自身正确输出做 bootstrapping 训练
- **与 Scaling Laws 的联系**：finetuning 结果表明小模型 + 数据可以超越大模型 + prompting，呼应了数据效率的讨论

---

## Key Takeaways / 关键要点

1. **"想"和"做"的交织比单独"想"或"做"更强** —— ReAct 的核心 insight 是打破推理和行动的隔离
2. **Factuality vs. Flexibility 是一个基本 trade-off** —— 外部 grounding 消除幻觉但限制推理自由度，最佳方案是两者组合
3. **教模型"技能"比教模型"知识"更有价值** —— ReAct finetuning 效果最好，因为它教的是使用工具的能力
4. **Prompting 是一种极低成本的 paradigm 验证方式** —— 不需要新架构、新训练，用最简单的实现验证深刻 insight
5. **好的实验设计比好的结果更重要** —— 从同一份标注数据 ablation 出所有 baseline，Table 2 的人工错误分析提供了远超数字的洞察

---

## Open Questions / 开放问题

- ReAct 的重复循环问题如何系统性解决？beam search 够吗，还是需要更根本的机制（如 self-reflection）？
- Thought 的密度和类型能否自动学习，而非依赖人工标注的 few-shot 示例？
- ReAct 范式如何扩展到更复杂的工具使用场景（多工具协同、工具链）？
- 如何结合强化学习来优化 ReAct 的策略，超越 prompting 和简单 finetuning 的天花板？
- ReAct 的可控性（thought editing）能否发展为一种系统化的人机协作框架？
