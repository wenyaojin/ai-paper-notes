# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding

## Paper Info

- **Title**: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
- **Authors**: Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova
- **Venue**: NAACL 2019
- **Year**: 2019
- **Institution**: Google AI Language

---

## Core Problem / 核心问题

2018 年之前，预训练语言模型都是**单向**的，这限制了预训练表示的能力：

- **ELMo**：分别训练前向和后向 LSTM，最后拼接。两个方向**独立训练**，不是真正的深度双向
- **OpenAI GPT**：用 Transformer Decoder，每个词只能看到左边的上下文（从左到右）

**核心矛盾**：标准语言模型不能做双向——如果让模型同时看左右，在多层网络中每个词可以通过其他位置间接"看到自己"，导致信息泄露，模型可以作弊

**核心提问**：如何在预训练中实现真正的深度双向上下文理解？

---

## Key Contributions / 关键贡献

- 提出 **Masked Language Model (MLM)** 预训练目标，通过遮住部分词来实现真正的**深度双向**预训练，解决了信息泄露问题
- 提出 **Next Sentence Prediction (NSP)** 任务，让模型学会理解句子间的关系
- 确立了 **Pre-train + Fine-tune** 范式：预训练一个通用模型，微调时只需加一个输出层即可适配各种下游任务
- 提出**统一架构**（unified architecture）：不同任务共享同一个 Transformer 架构，只需换输入输出格式
- 在 **11 个 NLP 任务**上全面达到 SOTA，大幅超越前人（GLUE +7.0, SQuAD v1.1 +1.5 F1, SQuAD v2.0 +5.1 F1）

---

## Method Overview / 方法概述

## **整体框架：Pre-train + Fine-tune**

```
预训练（一次，昂贵）:
  大量无标注文本 → Transformer Encoder → MLM + NSP 两个任务同时训练
  → 学会通用语言知识 → 保存参数

微调（每个任务各一次，便宜）:
  加载预训练参数 → 加一个小输出层 → 用少量标注数据微调所有参数
  → 适配具体任务（情感分析/问答/NER等）
```

## **模型架构**

直接使用 Transformer Encoder（Vaswani et al., 2017），无修改。

- **BERT_BASE**: L=12, H=768, A=12, 参数量=110M（与 GPT 相同，方便对比）
- **BERT_LARGE**: L=24, H=1024, A=16, 参数量=340M
- 关键区别：BERT 用双向 Self-Attention（无 mask），GPT 用单向 Self-Attention（有 mask）

## **输入表示**

每个 token 的输入 = 三个 embedding 相加：

```
输入向量 = Token Embedding + Segment Embedding + Position Embedding
```

- **Token Embedding**: WordPiece (30,000 词表)，罕见词拆成子词（如 "playing" → "play" + "##ing"）
- **Segment Embedding**: 标记属于句子 A 还是句子 B（只有 E_A 和 E_B 两个值）
- **Position Embedding**: 学习的位置编码（不同于 Transformer 原文的 sin/cos 固定编码）

特殊 token：
- **[CLS]**: 加在序列最前面，经过多层 attention 后汇总全句信息，输出 C 用于分类任务
- **[SEP]**: 分隔两个句子

输入格式示例：

```
[CLS] Where is Paris ? [SEP] Paris is in France . [SEP]
  A     A     A   A  A   A     B     B  B    B   B   B   ← Segment
  0     1     2   3  4   5     6     7  8    9  10  11   ← Position
```

## **预训练任务 1：Masked Language Model (MLM)**

随机选 15% 的 token 进行预测，被选中的 token：
- **80%** 替换成 [MASK]（主要训练信号，迫使模型用上下文推断）
- **10%** 替换成随机词（迫使模型不盲目相信输入，用上下文验证）
- **10%** 保持不变（缓解预训练和微调的不一致，因为微调时没有 [MASK]）

模型对每个位置输出 768 维向量，但**只在被选中的位置计算 Loss**：

```
被mask位置的输出 T_i (768维) → 词表矩阵 (30000×768) → softmax → 预测原词
Loss = -log(P(原词))
```

随机替换只影响全部 token 的 1.5%（15% × 10%），不会破坏语言理解。

## **预训练任务 2：Next Sentence Prediction (NSP)**

训练模型理解句子间的关系：
- 50%: B 是 A 的真正下一句（标签 IsNext）
- 50%: B 是语料库中的随机句子（标签 NotNext）

```
[CLS] 位置的输出 C (768维) → 分类矩阵 (2×768) → softmax → IsNext/NotNext
```

两个任务**同时训练**，共享 Transformer 参数：

```
Total Loss = MLM Loss + NSP Loss
```

## **预训练数据与配置**

- 数据：BooksCorpus (8亿词) + English Wikipedia (25亿词)，必须用文档级语料（NSP 需要连续句对）
- 优化器：Adam, lr=1e-4, warmup 10,000 步后线性衰减
- Batch size：256 序列 × 512 tokens = 128,000 tokens/batch
- 训练步数：1,000,000 步（约 40 epochs）
- 激活函数：GELU（而非 ReLU）
- BERT_BASE: 4 个 Cloud TPU, 4 天; BERT_LARGE: 16 个 Cloud TPU, 4 天

## **微调**

微调时**替换预训练的输出层**，加一个新的小输出层：

```
预训练的 MLM/NSP 输出层 → 扔掉
新的任务特定输出层 → 随机初始化，参数极少
```

两种输出模式：
- **句子级任务**（情感分析、推理）：用 C → 分类矩阵 → softmax → 标签
- **词级任务**（问答、NER）：用每个 T_i → 预测每个词的标签

微调超参数：Batch size 16/32, lr 2e-5~5e-5, Epochs 2-4, Dropout 0.1
所有参数微调（包括预训练的 Transformer），学习率很小以避免破坏预训练知识

---

## Key Results / 关键结果

## **GLUE Benchmark (Table 1)**

- OpenAI GPT: 平均 75.1
- BERT_BASE: 平均 79.6（+4.5，与 GPT 参数量相同，差异纯来自双向性）
- BERT_LARGE: 平均 82.1（+7.0）
- BERT_LARGE 在小数据集 RTE (2,500条) 上比 BERT_BASE 高 3.7 个点，说明大模型+预训练在低资源场景下特别有价值

## **SQuAD v1.1 问答 (Table 2)**

- 之前最好单模型: F1 85.8
- BERT_LARGE 单模型: F1 91.1（+5.3）
- BERT_LARGE 集成: F1 93.2
- 单个 BERT 模型超越之前的集成模型

## **SQuAD v2.0 可能无答案的问答 (Table 3)**

- 之前最好: F1 78.0
- BERT_LARGE: F1 83.1（+5.1）

## **SWAG 常识推理 (Table 4)**

- OpenAI GPT: 78.0%
- BERT_LARGE: 86.3%（+8.3，接近人类的 88.0%）

---

## Ablation Studies / 消融实验

## **预训练任务的影响 (Table 5) — 最重要的消融**

- 去掉 NSP: QNLI 从 88.4 降到 84.9（-3.5），对需要句间关系理解的任务影响大
- 改成单向 (LTR): MRPC 从 86.5 降到 77.5（-9.0），SQuAD 从 87.9 降到 77.8（-10.1）
- 在单向模型上加 BiLSTM: SQuAD 恢复到 84.9，但仍远低于 BERT 的 88.5
- **结论**：双向性是 BERT 效果好的最大原因；浅层双向补救 < 深度双向；NSP 有帮助但不是最关键

## **模型大小的影响 (Table 6)**

- 从 3 层到 24 层，效果持续提升，没有饱和
- 即使在只有 3,600 条数据的 MRPC 上，更大模型仍然更好（不会过拟合）
- **关键发现**：充分预训练的大模型在小数据集上也能获益，为后续 Scaling Laws 奠定直觉

## **Feature-based vs Fine-tuning (Table 7)**

- Fine-tuning BERT_LARGE: NER F1 96.6
- Feature-based 拼接最后4层: NER F1 96.1（只差 0.3）
- **结论**：BERT 的预训练表示本身就很强，feature-based 也能接近 fine-tuning 效果

## **训练步数 (Figure 5)**

- MLM 比 LTR 收敛稍慢（每个 batch 只预测 15% token）
- 但绝对准确率几乎立刻超越 LTR
- 1M 步比 500K 步高约 1%

## **Mask 策略 (Table 8)**

- Fine-tuning 对不同 mask 比例很鲁棒
- Feature-based 方式下，100% [MASK] 比 80/10/10 策略差 0.9，验证了混合策略的必要性

---

## Strengths & Weaknesses / 优劣分析

## **Strengths**

- **解决了核心问题**：通过 MLM 巧妙实现深度双向预训练，避免信息泄露
- **统一架构**：同一个模型适配所有任务，只需换输入输出，极大简化了 NLP pipeline
- **消融实验充分**：每个设计选择（双向性、NSP、模型大小、mask策略）都有实验验证
- **实验全面**：11 个任务覆盖句子级和词级，说服力强
- **实用性强**：微调便宜（1个GPU几小时），降低了使用门槛

## **Weaknesses**

- **预训练/微调不一致**：[MASK] 只在预训练出现，80/10/10 只是缓解而非根本解决
- **MLM 效率低**：每个 batch 只预测 15% 的 token，收敛比自回归模型慢
- **NSP 任务过于简单**：随机采样的负样本太容易区分（97-98% 准确率），后续研究（RoBERTa）发现去掉 NSP 反而更好
- **最大序列长度 512**：受限于位置编码和计算量，无法处理长文档
- **[CLS] 不是天然的句子表示**：预训练后的 C 是为 NSP 优化的，不能直接当句子嵌入用

---

## Connections / 相关工作联系

## **承前**

- **Word2Vec / GloVe** (2013-2014): 静态词向量，同一个词只有一个表示，无法处理一词多义
- **ELMo** (2018): 上下文相关的词表示，但两个方向独立训练后拼接（浅层双向）
- **OpenAI GPT** (2018): 用 Transformer Decoder 做预训练+微调，但是单向的
- **Transformer** (2017): BERT 的架构基础，直接使用 Encoder 部分

## **启后**

- **RoBERTa** (2019): 去掉 NSP，更大数据量，更长训练，动态 mask，证明 BERT 预训练不够充分
- **ALBERT** (2019): 参数共享和因式分解 embedding 降低 BERT 参数量
- **DistilBERT** (2019): 通过知识蒸馏把 BERT 压缩到 60% 大小，保留 97% 性能
- **GPT-2/3** (2019/2020): 走另一条路——不用双向，靠 scaling 和自回归实现强大的语言能力
- **Sentence-BERT** (2019): 解决 BERT 的 [CLS] 不适合做句子相似度的问题
- **ViT** (2020): 将 BERT 式的预训练思路迁移到计算机视觉

---

## Key Takeaways / 核心要点

1. **深度双向是关键**：BERT 通过 MLM 实现了在每一层都融合左右上下文，消融实验证明这是效果提升的最大来源（SQuAD 提升 10+ 个点）
2. **Pre-train + Fine-tune 范式**：昂贵的预训练只做一次，廉价的微调人人可做。预训练学语言知识（手段），微调做具体任务（目的）
3. **统一架构的优雅设计**：所有任务共享同一个 Transformer，只需要换输入格式（[CLS] A [SEP] B [SEP]）和输出方式（C 或 T_i），不需要任务特定架构
4. **充分预训练的大模型在小数据上也有效**：打破了"大模型需要大数据"的传统认知，为后续 Scaling Laws 奠定基础
5. **自监督预训练的威力**：不需要人工标注，从文本本身构造训练信号（遮词猜词、判断下一句），就能学到丰富的语言知识

---

## Open Questions / 待探索问题

1. **NSP 是否真的必要？** RoBERTa (2019) 发现去掉 NSP 效果反而更好。NSP 的负样本太简单，模型可能只学了主题区分而非真正的句间逻辑
2. **MLM 的效率问题能否解决？** ELECTRA (2020) 提出 replaced token detection，对所有 token 做判断而不只是 15%，训练效率大幅提升
3. **为什么 GPT 路线后来胜出了？** BERT 是双向的，理论上更强，但 GPT-3 及后续模型通过 scaling 和自回归实现了更通用的能力。双向 vs 单向之争的本质是什么？
4. **预训练/微调的 mismatch 有没有根本解法？** 80/10/10 只是缓解，能否设计一个没有 mismatch 的预训练目标？
5. **BERT 学到的知识具体存储在哪里？** 语法在浅层、语义在深层的假说有多少证据？FFN 是否扮演"知识存储"的角色？

---

*阅读日期：2026-03-17 ~ 2026-03-18*
*学习计划进度：Phase 1 - 论文 2/3 完成*
*下一篇：An Image is Worth 16x16 Words: ViT (Dosovitskiy et al., 2020)*
