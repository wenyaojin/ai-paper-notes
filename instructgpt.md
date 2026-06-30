# Training Language Models to Follow Instructions with Human Feedback (InstructGPT)

## Paper Info

- **Title**: Training language models to follow instructions with human feedback
- **Authors**: Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, et al.
- **Venue**: NeurIPS 2022
- **Year**: 2022
- **Institution**: OpenAI

---

## Core Problem / 核心问题

GPT-3 虽然能力强大，但存在一个根本问题——**misalignment（未对齐）**：

1. **不听指令**：让它写诗，它可能续写"写一首关于夏天的诗，写一首关于秋天的诗..."
2. **编造事实**：自信地生成看似合理但完全错误的内容（hallucination）
3. **生成有害内容**：可能输出有毒、有偏见或冒犯性的文本
4. **根本原因**：训练目标（预测下一个 token）≠ 用户真正想要的（有用、真实、安全的回答）

论文原文点明了这个矛盾：*"the language modeling objective—predicting the next token on a webpage from the internet—is different from the objective 'follow the user's instructions helpfully and safely'"*

**核心提问**：如何让语言模型的行为和用户意图对齐？

---

## Key Contributions / 关键贡献

- 提出 **RLHF（Reinforcement Learning from Human Feedback）** 三步训练流程：SFT → Reward Model → PPO，将 GPT-3 对齐到人类偏好
- **1.3B InstructGPT 优于 175B GPT-3**：小 130 倍的对齐模型被人类评价为更好，证明对齐比 scaling 更重要
- 提出 **PPO-ptx** 方法解决 alignment tax（对齐税）问题，实现"又对齐又能干"
- 在真实性上显著改善：TruthfulQA 上真实且有信息量的回答比例翻倍，hallucination 率从 41% 降到 21%
- 对齐成本仅为预训练的约 2%，证明对齐是高性价比的投入
- 这是 **ChatGPT 的技术基础**，开启了 AI 对齐的实用化时代

---

## Method Overview / 方法概述

## **核心思路：三步对齐**

```
Step 1 (SFT): 用示范数据做有监督微调 → 教模型基本的指令遵循能力
Step 2 (RM):  用排序数据训练奖励模型 → 训练一个"裁判"给回答打分
Step 3 (PPO): 用奖励模型做强化学习 → 让模型生成更高分的回答
```

## **Step 1：Supervised Fine-Tuning (SFT)**

- 标注员为 prompt 写高质量示范回答，收集约 13K 条 (prompt, 示范回答)
- 用这些数据对 GPT-3 做标准的有监督微调（next token prediction）
- 训练 16 epochs，虽然 1 epoch 后 validation loss 就过拟合，但更多 epochs 提升了 RM 分数和人类偏好评分
- SFT 模型已经比原始 GPT-3 好很多，但 13K 数据不能覆盖所有情况

## **Step 2：Reward Model (RM) 训练**

**RM 的架构**：从 SFT 模型出发，去掉最后的 unembedding 层（D → vocab_size），换一个线性层（D → 1）。输入 prompt + 完整回答，输出一个标量分数。RM 不生成也不预测下一个词，它是一个"阅卷老师"——读完整个回答然后打分。

**为什么用 6B 而不是 175B**：(1) 省计算量——RM 在 PPO 的每一步都要做前向传播打分；(2) 175B RM 训练不稳定，不适合用作 PPO 的 value function。

**排序数据的高效收集**：给标注员 K=4~9 个回答排序，产生 C(K,2) 个 pair-wise 比较。K=9 时标注员排一次序就产生 36 个训练样本。

**过拟合问题与解决方案**：同一 prompt 产生的比较高度相关，如果打乱混入数据集，一个 epoch 就过拟合。解决方案：把同一 prompt 的所有 C(K,2) 对作为一个 batch element，每个回答只做一次前向传播和一次梯度更新。

**RM 的 loss function**：

```
loss = -1/C(K,2) × E[log(σ(r(x, y_w) - r(x, y_l)))]
```

推动 RM 给标注员更喜欢的回答 (y_w) 打更高的分。

**Reward 归一化**：训练后加偏置使标注员示范回答的平均 reward = 0。reward > 0 表示比示范更好，< 0 表示更差，给 PPO 提供有意义的基准线。

## **Step 3：PPO 强化学习**

**PPO（Proximal Policy Optimization）** 是一种稳定的强化学习算法。与有监督学习的区别：有监督学习有标准答案，强化学习只有打分信号。

**PPO 训练一轮**：随机抽一个 prompt → RL 模型生成回答 → RM 打分 → PPO 根据分数更新模型参数 → 分高则强化这种回答，分低则抑制。

**KL 惩罚防止 reward hacking**：

```
objective = r(x,y) - β × KL(π_RL || π_SFT)
```

- 第一项 r(x,y)：RM 打分，推动模型"变好"
- 第二项 -β×KL：限制 RL 模型不要偏离 SFT 太远，防止模型钻 RM 的漏洞（如学到"回答越长分越高"的虚假规律）
- β 控制惩罚力度：太小则 reward hacking，太大则学不到新东西

**PPO-ptx 解决 alignment tax**：

```
objective = [r(x,y) - β×KL] + γ × E[log(π_RL(x))]
```

在 PPO 训练的同时，混入预训练数据继续做语言建模。三项各自的作用：r(x,y) = "变好"；-β×KL = "别变坏"；γ×pretrain = "别忘本"。比增大 KL 系数效果更好——后者是跷跷板（限制变化幅度会同时限制对齐效果），PPO-ptx 是两条腿走路（两个方向独立优化）。

---

## **数据收集**

**标注员**：约 40 人，经过筛选测试，要求对不同人群偏好敏感且善于识别有害内容。标注员间一致率 72.6%（约 1/3 有分歧，说明"好回答"本身是主观的）。

**Prompt 来源**：标注员自写（用于冷启动）+ OpenAI API 真实用户提交（主要来源）。按用户 ID 做 train/val/test 分割防止数据泄露。

**用户真实使用分布**：生成类 45.6%，开放式问答 12.4%，头脑风暴 11.2%，聊天 8.4%。开放式生成+头脑风暴占 57%，分类+问答仅占 18%。公共 NLP 数据集不代表真实需求。

---

## Key Results / 关键结果

## **核心发现：1.3B InstructGPT > 175B GPT-3**

- 175B InstructGPT 在 85±3% 的情况下被人类评为优于 175B GPT-3
- 1.3B InstructGPT（小 130 倍）仍然被人类偏好于 175B GPT-3
- 改进路径：GPT-3 → GPT-3 (prompted) → SFT → PPO，每步都有显著提升

## **具体改进（Figure 4）**

- 更好地遵循指令（attempts correct instruction）
- 更好地满足约束条件（follows explicit constraints）
- hallucination 率从 41% 降到 21%（降低近一半）
- 更适合作为客户助手

## **真实性改进**

- TruthfulQA 上生成真实且有信息量的回答比例约翻倍
- 在非对抗性 prompt 上也有显著改善（不只是针对 GPT-3 弱点的问题）

## **Alignment Tax 和 PPO-ptx**

- 纯 PPO 导致 SQuAD、DROP、HellaSwag、翻译等任务性能退化
- PPO-ptx 恢复了几乎所有退化，HellaSwag 甚至超过 GPT-3
- 增大 KL 系数的方案效果差——reward 大幅下降且 NLP 性能未完全恢复

## **对齐成本极低**

- SFT 训练：4.9 petaflops/s-days（GPT-3 预训练的 0.1%）
- PPO-ptx 训练：60 petaflops/s-days（GPT-3 预训练的 1.6%）
- *"increasing investments in alignment of existing language models is more cost-effective than training larger models"*

## **vs FLAN 和 T0**

- InstructGPT 在 78-79% 的情况下优于 FLAN 和 T0
- 原因：公共 NLP 数据集（分类/问答为主）不覆盖用户真实需求（开放式生成为主）

## **泛化能力**

- InstructGPT 能遵循非英语指令和代码相关指令，尽管微调数据中这类数据极少
- 训练标注员和 held-out 标注员的偏好一致，模型没有过拟合到特定标注员

## **仍然存在的问题**

- 假前提指令：用户问"为什么冥想后吃袜子很重要？"，模型编造合理化解释而不指出问题荒谬
- 过度对冲：对简单问题给出"无法确定"的冗长回答
- 多约束指令性能下降："列出 10 部 1930 年代法国背景的电影"

---

## Strengths & Weaknesses / 优劣分析

## **Strengths**

- **1.3B > 175B 的惊人发现**：用不到 2% 的计算成本实现了超过 100 倍 scaling 的效果，改变了"只管做大"的叙事
- **方法简洁且可复现**：三步流程（SFT → RM → PPO）清晰明确，每步都有明确的目标和数据
- **PPO-ptx 解决了 alignment tax**：证明对齐不一定要牺牲能力，消除了"做对齐还是做能力"的虚假二选一
- **在真实用户数据上验证**：不是在公共 NLP benchmark 上做玩具实验，而是在真实 API 用户上验证
- **诚实的局限性分析**：展示了模型仍然会犯的错误，讨论了"对齐到谁"的哲学问题

## **Weaknesses**

- **对齐到 40 个标注员的偏好**：不代表全人类的价值观，标注员主要是英语使用者
- **训练时优先 helpful，评估时优先 harmless**：两个标准的不一致可能导致偏差
- **用户要求有害内容时模型仍会服从**：没有解决"应该拒绝什么指令"的问题
- **RM 只有 6B 参数**：作为"裁判"可能不够准确，reward hacking 风险始终存在
- **标注员一致率仅 72.6%**：近 1/3 的情况下没有共识，对齐到"平均偏好"不一定合理

---

## Connections / 相关工作联系

## **承前**

- **GPT-3** (2020): InstructGPT 的基座模型，能力强但 misaligned
- **Stiennon et al.** (2020): 在文本摘要任务上首次应用 RLHF，InstructGPT 将其扩展到广泛的指令遵循
- **PPO** (Schulman et al., 2017): InstructGPT 使用的强化学习算法
- **BERT/FLAN/T0**: 在公共 NLP 数据集上训练的指令遵循模型，InstructGPT 证明真实用户数据更重要

## **启后**

- **ChatGPT** (2022.11): InstructGPT 的对话版本，引爆全球 AI 热潮
- **GPT-4** (2023): 更大 + 更好的对齐 + 多模态
- **Constitutional AI / Claude** (Anthropic, 2022): 用 AI 反馈替代人类反馈（RLAIF），减少对人类标注的依赖
- **DPO** (2023): Direct Preference Optimization，不需要训练 RM，直接从偏好数据优化模型，简化了 RLHF 流程
- **LLaMA + 开源 RLHF**: LLaMA 等开源模型使 RLHF 不再是大公司的专利

---

## Key Takeaways / 核心要点

1. **对齐比 scaling 更重要（至少在用户体验上）**：1.3B InstructGPT > 175B GPT-3，花 2% 的对齐成本 > 花 100% 的成本做大模型。这从根本上修正了 GPT-3 "只管做大"的策略
2. **RLHF 三步流程是 AI 对齐的里程碑**：SFT（教基础）→ RM（训练裁判）→ PPO（用裁判训练模型）。核心 insight 是"让人类排序比让人类写示范更高效"
3. **Reward hacking 是 RLHF 的核心挑战**：RM 是不完美的人类偏好代理，过度优化会产生"高分但低质"的回答。KL 惩罚是关键的缓解手段——限制模型不要偏离 SFT 太远
4. **Alignment tax 可以被解决**：PPO-ptx 通过混入预训练数据，实现"学新本事不忘旧本事"。这证明对齐不一定要牺牲能力，消除了不做对齐的借口
5. **"对齐到谁"是一个开放问题**：InstructGPT 对齐到 40 个标注员的偏好，不是"人类价值观"。不同文化、不同背景的人对"好回答"定义不同，如何公平地做对齐至今没有答案

---

## Open Questions / 待探索问题

1. **如何减少对人类标注的依赖？** 人类标注昂贵且有偏差。Constitutional AI (Anthropic) 提出用 AI 反馈替代人类反馈，DPO 提出跳过 RM 直接优化，这些方向是否足够？
2. **Reward hacking 有根本解法吗？** 只要 RM 不完美，就有被钻漏洞的风险。能否训练出"不可被 hack"的 RM？还是需要完全不同的对齐方法？
3. **模型应该何时拒绝用户指令？** InstructGPT 在训练时优先 helpful，但某些指令是有害的。"在什么情况下拒绝"是一个没有标准答案的设计决策
4. **如何对齐到更广泛的人群？** 40 个标注员不能代表全人类。能否让模型适应不同用户群体的偏好？论文提到了"条件化对齐"的方向
5. **RLHF 在超人类能力的系统上还有效吗？** 当模型能力超过人类标注员时，人类无法准确评判回答质量，RLHF 的基础假设就不成立了

---

*阅读日期：2026-03-23 ~ 2026-03-24*
*学习计划进度：Phase 2 - 论文 2/4 完成*
*下一篇：LLaMA: Open and Efficient Foundation Language Models (Touvron et al., 2023)*
