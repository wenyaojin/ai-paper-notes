# Attention Is All You Need

## Paper Info

- **Title**: Attention Is All You Need
- **Authors**: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
- **Venue**: NeurIPS (NIPS) 2017
- **Year**: 2017
- **Institution**: Google Brain, Google Research, University of Toronto

---

## Core Problem / 核心问题

2017 年之前，序列建模（如机器翻译）主要依赖 RNN/LSTM，存在两个根本缺陷：

1. **无法并行训练**：RNN 必须逐步处理序列（h_t 依赖 h_{t-1}），训练速度慢
2. **长距离依赖困难**：序列越长，早期信息越容易在传递中衰减

**核心提问**：能否完全抛弃循环和卷积结构，仅用 Attention 来建模序列？

---

## Key Contributions / 关键贡献

- 提出 **Transformer** 架构：第一个完全基于 Attention 机制的 seq2seq 模型，彻底摒弃 RNN 和 CNN
- **Multi-Head Attention**：允许模型在不同的表示子空间中并行关注不同类型的信息
- 实现**全并行计算**，训练速度大幅提升
- 在机器翻译任务上达到新的 SOTA（英德 28.4 BLEU，英法 41.0 BLEU），训练成本仅为之前方法的 1/4 ~ 1/6
- 开创了后续所有主流模型（BERT、GPT、ViT 等）的基础架构

---

## Method Overview / 方法概述

## **整体架构：Encoder-Decoder**

```
输入 (源语言) → Encoder (理解输入) → z (中间表示) → Decoder (逐词生成翻译) → 输出 (目标语言)
```

- **Encoder**：读入完整的输入句子，通过 6 层处理，输出每个词融合了全句上下文的语义表示 z
- **Decoder**：拿到 z 后，一个词一个词地生成翻译，每步参考 z 和已生成的内容
- **z 的本质**：一个矩阵 (n × 512)，每行是一个输入词融合了完整上下文后的深层语义向量
- **连接方式**：Encoder 输出 z 经过线性变换生成 K 和 V，传入 Decoder 的 Cross-Attention

## **Encoder 结构（× 6 层）**

```
输入 → Self-Attention → Add & Norm → FFN → Add & Norm → 输出
```

每层输入输出形状不变（n × 512），但经过每层后每个词的向量包含的语义信息越来越丰富。

## **Decoder 结构（× 6 层）**

```
输入 → Masked Self-Attention → Add & Norm → Cross-Attention → Add & Norm → FFN → Add & Norm → 输出
```

比 Encoder 多一个 Cross-Attention 子层，这是 Encoder 和 Decoder 之间**唯一的连接点**。

## **Decoder 的输入**

已生成的输出词，**右移一位**：

```
正确答案:       我   爱   你  [END]
右移一位:  [START] 我   爱   你     ← Decoder 输入
```

训练时一次性给全（配合 mask 防止看到未来），推理时一步步给。

---

## 核心组件详解

## **1. Scaled Dot-Product Attention**

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

完整计算过程（以 "sat" 为例）：

1. **生成 Q, K, V**：每个词的向量 × W_Q, W_K, W_V（训练学到的参数矩阵）
2. **Q × K^T**：计算 "sat" 和每个词的相关度分数
3. **÷ √d_k**：缩放，防止 d_k 大时点积值过大导致 softmax 梯度消失
4. **softmax**：变成概率分布（每行加起来 = 1）
5. **× V**：用概率对 V 加权求和，得到融合了上下文的新向量

**所有词同时计算**：一次矩阵运算处理整个序列，这就是 Transformer 能并行的原因。

## **2. Multi-Head Attention (h=8)**

同一个输入 × **8 组不同的 W_Q, W_K, W_V** → 8 次不同的 Attention → 拼接 → × W_O 融合

- 每个 head：512 维 → 64 维 → Attention → 64 维
- 8 个 head 拼接：8 × 64 = 512 维
- × W_O (512×512)：融合 8 个 head 的信息

**为什么不同 head 会关注不同东西**：

- 初始化时 8 组 W 就是随机不同的 → 起点不同
- 梯度通过 W_O 的不同列回传给不同 head → 收到的更新信号不同
- 如果两个 head 学到一样的东西 → 信息冗余 → 梯度自然推动它们分化
- 训练过程自动使不同 head 特化（如：Head1 学语法关系，Head2 学语义关系）

**W_O 的作用**：调音台/混合器，把 8 个 head 各自独立的发现融合成一个统一的表示。每一列是一个输出维度的"配方"（从各 head 取多少信息）。

## **3. 三种 Attention 用法**

- **Encoder Self-Attention**：Q/K/V 全来自 Encoder，无 Mask → 输入句子中词与词互相理解
- **Decoder Masked Self-Attention**：Q/K/V 全来自 Decoder，有 Mask → 理解已生成内容的语义结构
- **Cross-Attention**：Q 来自 Decoder，K/V 来自 Encoder(z)，无 Mask → 根据当前需求去原文灵活提取信息

**Q/K/V 来源的本质**：Q = 提问方（需要信息），K/V = 回答方（提供信息）

**Masked Self-Attention vs Cross-Attention 的分工**：

- Masked Self-Attention："我已经写了什么？写的这些之间有什么关系？" → 产生"当前状态"
- Cross-Attention："基于当前状态，原文中哪些信息最有用？" → 灵活检索，不一定是一对一对应

**Mask 的实现**：softmax 前把不该看的位置加上 -∞ → softmax 后变成 0 → 完全屏蔽未来信息

## **4. Feed-Forward Network (FFN)**

```
FFN(x) = max(0, xW₁ + b₁)W₂ + b₂
```

- 512 → 2048（升维，更大的"思考空间"做特征分析）→ ReLU（非线性激活 + 特征选择）→ 512（降维，压缩回统一维度）
- 每个词独立计算，词之间不交互
- **分工**：Attention 负责收集信息（从其他词获取上下文），FFN 负责加工信息（非线性变换）
- FFN 参数量（~210万/层）大于 Attention（~100万/层），模型的大部分参数在 FFN 里

## **5. Add & Norm（残差连接 + 层归一化）**

- **Add（残差连接）**：output = x + Sublayer(x)，保证信息不丢失，缓解深层网络梯度消失
- **Norm（层归一化）**：将输出标准化到均值0、方差1，保证训练稳定

## **6. Positional Encoding（位置编码）**

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

- **为什么需要**：Attention 是集合运算，不感知顺序，"我爱你"和"你爱我"对它来说一样
- **加法注入**：最终输入 = 词嵌入 + 位置编码（两者都是 512 维）
- **256 对 sin/cos 波**，波长从 2π 到 10000·2π 按**等比数列**分布：
  - 高频维度（前面）：变化快，区分相邻位置（像秒针）
  - 低频维度（后面）：变化慢，区分远距离位置（像时针）
  - 等比分布确保从近到远均匀覆盖，不浪费维度
- **sin/cos 配合**：sin 和 cos 互补，组合才能唯一标识每个位置
- **和角公式保证相对位置可学习**：PE(pos+k) 可表示为 PE(pos) 的线性变换（变换矩阵只依赖 k）
- 与学习的位置编码效果相当，但可外推到训练中未见过的更长序列

## **7. Embedding 共享与缩放**

- Input Embedding、Output Embedding、Pre-Softmax Linear 三者**共享同一个权重矩阵**
- 嵌入 = 查找表（32000 × 512），每个 token 对应一个 512 维向量
- 预测 = 反过来查表，Decoder 输出和每个词的嵌入算点积，取最大的
- 嵌入权重 × √d_model（≈22.6），使嵌入和位置编码量级匹配

---

## 超参数配置

- **Base 模型**：N=6, d_model=512, d_ff=2048, h=8, d_k=d_v=64, Dropout=0.1, 参数量=65M, 训练=8×P100 12小时
- **Big 模型**：N=6, d_model=1024, d_ff=4096, h=16, d_k=d_v=64, Dropout=0.3, 参数量=213M, 训练=8×P100 3.5天

## 词表（Vocabulary）

- 不是按"词"划分，而是用 **BPE（子词编码）** 按 token 划分
- 常见词保持完整（"the" → 1 个 token），罕见词拆开（"unforgettable" → "un"+"forget"+"table"）
- 英德任务共享词表 ~37K tokens，英法任务 ~32K tokens

---

## Key Results / 关键结果

## **翻译质量（Table 2）**

- 之前最好单模型 (MoE)：英德 26.03 BLEU, 英法 40.56 BLEU, 训练成本 2.0×10¹⁹ FLOPs
- 之前最好集成模型：英德 26.36 BLEU, 英法 41.29 BLEU, 训练成本 ~10²¹ FLOPs
- **Transformer Base**：英德 **27.3** BLEU, 英法 38.1 BLEU, 训练成本 **3.3×10¹⁸** FLOPs
- **Transformer Big**：英德 **28.4** BLEU, 英法 **41.0** BLEU, 训练成本 2.3×10¹⁹ FLOPs

**关键发现**：单模型超越所有集成模型，英德 BLEU 高出 2.0+；Transformer Base 训练成本仅为之前方法的 1/6

## **消融实验关键发现（Table 3）**

- **(A) Head 数量**：h=8 最佳；h=1 差 0.9 BLEU；h=32 每个 head 维度太小(d_k=16)反而变差
- **(B) d_k 大小**：减小 d_k 损害匹配能力，效果变差
- **(C) 模型大小**：更大一致更好，但收益递减
- **(D) Dropout**：不加 Dropout BLEU 掉 1.2，非常重要；Label Smoothing 也有帮助
- **(E) 位置编码**：sin/cos 和学习的编码效果几乎相同

**消融实验的价值**：判断"每个设计是否真的有用"的最直接证据。如果一篇论文提出多个创新但没有消融实验，无法知道哪些真正有效。

---

## 训练细节

- **Dropout**：训练时随机关掉 10% 神经元，防止过拟合（模型不能只依赖少数神经元）；推理时关闭
- **Label Smoothing** (ε=0.1)：训练目标从"100%确定"变成"90%确定+10%分给其他词"，防止模型过度自信，提高泛化
- **优化器**：Adam，学习率先线性预热 4000 步再按平方根衰减
- **推理**：Beam Search (beam=4)，同时保留 4 个候选翻译取最优

---

## Strengths & Weaknesses / 优劣分析

## **Strengths**

- **范式革命**：完全抛弃 RNN/CNN，开创了新的建模范式
- **完全并行化**：训练速度大幅提升，使大规模模型成为可能
- **长距离依赖**：任意两个位置之间路径长度 O(1)，远优于 RNN 的 O(n)
- **消融实验充分**：每个设计选择都有实验验证
- **泛化性强**：后续被证明适用于 NLP、CV、语音等几乎所有领域

## **Weaknesses**

- **O(n²) 复杂度**：Self-Attention 对序列长度是平方复杂度，长序列计算量大
- **缺乏归纳偏置**：不像 CNN 天然理解局部性，不像 RNN 天然理解顺序，需要更多数据
- **位置编码是附加的**：位置信息通过加法注入，不是架构本身的一部分
- **只在翻译任务上验证**：论文发表时未验证其他任务（后续 BERT、GPT 弥补了）

---

## Connections / 相关工作联系

## **承前**

- **Bahdanau Attention** (2014)：首次在 RNN 中引入注意力，Transformer 将其推广到完全替代 RNN
- **Seq2Seq** (Sutskever et al., 2014)：encoder-decoder 框架的起源

## **启后**

- **BERT** (2019)：只用 Transformer Encoder，Pre-training + Fine-tuning 范式
- **GPT 系列** (2018-)：只用 Transformer Decoder，自回归语言模型 → 大语言模型时代
- **ViT** (2020)：将 Transformer 引入计算机视觉
- **Flash Attention** (2022)：通过 IO 感知算法解决 attention 的内存瓶颈
- **RoPE / ALiBi**：新的位置编码方案，替代 sin/cos 编码

---

## Key Takeaways / 核心要点

1. **Self-Attention 是核心创新**：Q×K^T 算词间相关度，softmax 归一化后对 V 加权求和，实现全局信息交互
2. **Multi-Head 让模型同时关注多种关系**：不同 head 的 W 参数不同 → 不同起点 + 不同梯度 → 自然分化出不同关注模式
3. **Encoder 理解输入，Decoder 逐步生成输出**：通过 Cross-Attention 连接，Q 来自 Decoder（提问方），K/V 来自 Encoder（回答方）
4. **位置编码解决顺序感知**：多频率 sin/cos 波组合，高频区分近距离，低频区分远距离，等比分布均匀覆盖
5. **这篇论文是现代 AI 的分水岭**：几乎所有主流模型（BERT、GPT、LLaMA、ViT、CLIP、Stable Diffusion）都建立在 Transformer 之上

---

## Open Questions / 待探索问题

1. **O(n²) 的注意力复杂度如何解决？** → Flash Attention、Sparse Attention、State Space Models (Mamba) 等
2. **位置编码的最优方案？** → RoPE 在 LLM 中胜出，但仍在演进
3. **FFN 的角色究竟是什么？** → "知识存储"假说，MoE 替代 FFN 的趋势
4. **Transformer 的成功是因为架构还是 Scaling？** → Scaling Laws 论文部分回答
5. **为什么 Transformer 能泛化到几乎所有模态？** → 可能与自注意力的通用性有关，缺乏完整理论解释

---

*阅读日期：2026-03-14 ~ 2026-03-16*
*学习计划进度：Phase 1 - 论文 1/3 完成*
*下一篇：BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2019)*
