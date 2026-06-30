# LLaMA: Open and Efficient Foundation Language Models

## Paper Info

- **Title**: LLaMA: Open and Efficient Foundation Language Models
- **Authors**: Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, et al.
- **Venue**: arXiv preprint (后被广泛引用)
- **Year**: 2023
- **Institution**: Meta AI

---

## Core Problem / 核心问题

2023 年初，LLM 领域面临两个问题：

1. **最强的模型全部闭源**：GPT-3、PaLM、Chinchilla 都不公开模型权重和训练数据，学术界无法复现和研究
2. **"做大"的策略被 Chinchilla 质疑**：GPT-3 (175B参数, 300B tokens) 其实训练不够充分。Chinchilla 证明 70B + 1.4T tokens 就能超越 280B 的 Gopher

LLaMA 进一步延伸了 Chinchilla 的 insight：

**核心提问**：如果不关心训练成本，只关心推理成本，是否可以用更多数据训练更小的模型，达到更好的效果？

---

## Key Contributions / 关键贡献

- **LLaMA-13B 超过 GPT-3 (175B)**：小 13 倍的模型在大多数 benchmark 上性能更好，可以在单块 GPU 上运行
- **完全使用公开数据**：证明不需要私有数据也能训练出 SOTA 级别的模型，使研究可复现
- **延伸 Chinchilla scaling law**：发现 7B 模型训练到 1T tokens（超过 Chinchilla 建议的 5 倍）性能仍在提升。训练成本更高但推理成本更低，而推理才是真正的长期成本
- **确立现代 LLM 的标准架构配方**：Pre-Norm + RMSNorm + SwiGLU + RoPE，后来几乎所有 LLM（LLaMA-2/3, Mistral, Qwen, DeepSeek）都采用了这个组合
- **开源模型权重**：开启了开源 LLM 的爆发（Alpaca, Vicuna 等在 LLaMA 发布后数周内涌现）

---

## Method Overview / 方法概述

## **训练数据：完全公开**

- CommonCrawl (过滤后): 67.0%, 3.3TB
- C4: 15.0%, 783GB
- Github: 4.5%, 328GB
- Wikipedia (20种语言): 4.5%, 83GB
- Books (Gutenberg + Books3): 4.5%, 85GB
- ArXiv: 2.5%, 92GB
- Stack Exchange: 2.0%, 78GB
- 总计约 1.4T tokens，大部分数据只看了不到一遍，Wikipedia 和 Books 看了约 2 遍
- Tokenizer: BPE (SentencePiece)，数字拆分为单独的 digit

## **模型配置**

- LLaMA-7B: 32层, D=4096, 32 heads, 训练 1.0T tokens
- LLaMA-13B: 40层, D=5120, 40 heads, 训练 1.0T tokens
- LLaMA-33B: 60层, D=6656, 52 heads, 训练 1.4T tokens
- LLaMA-65B: 80层, D=8192, 64 heads, 训练 1.4T tokens
- 所有模型 batch size = 4M tokens，优化器 AdamW

## **架构：三个关键改进**

LLaMA 的架构是标准 Transformer Decoder，但做了三处改进，这三处后来成了几乎所有现代 LLM 的标配。

## **改进 1：RMSNorm（替代 LayerNorm）**

Pre-Norm（归一化在 Attention/MLP 之前）+ 用 RMSNorm 替代 LayerNorm。

```
LayerNorm: 计算均值 μ 和方差 σ² → 标准化到均值=0、方差=1 → 用 γ, β 缩放平移
RMSNorm:  只计算 RMS = √(mean(x²)) → 除以 RMS → 用 γ 缩放（无平移）
```

RMSNorm 去掉了"减均值"步骤。实验表明真正重要的是"缩放"（防止向量大小在层间爆炸或消失），中心化贡献很小。计算更简单，效果几乎一样。

## **改进 2：SwiGLU 激活函数（替代 ReLU/GELU）**

```
标准 FFN:  FFN(x) = W₂ · GELU(W₁ · x)           （2个权重矩阵）
SwiGLU:   FFN(x) = W₂ · (Swish(W₁ · x) ⊗ (W₃ · x))  （3个权重矩阵）
```

- Swish(x) = x × sigmoid(x)，比 ReLU 更平滑
- W₁ 路径产生"门控信号"（经过 Swish 非线性），W₃ 路径产生"内容信号"（线性），逐元素相乘实现门控
- 门控的作用：模型可以选择性地放行或屏蔽信息，比单一的非线性变换更灵活
- 因为多了 W₃，隐藏维度从 4d 缩小到 2/3×4d ≈ 2.67d，保持总参数量不变

## **改进 3：RoPE（Rotary Position Embedding）**

替代绝对位置编码（Sinusoidal / Learned），在每一层的 Attention 中通过旋转 Q 和 K 向量注入位置信息。

核心思想（以 2D 为例）：位置 m 的 Q 旋转 mθ 角度，位置 n 的 K 旋转 nθ 角度。Q·K 的结果 = qᵀ · R((n-m)θ) · k，只依赖相对位置 (n-m)。

高维推广：D 维向量拆成 D/2 对，每对用不同频率旋转，频率从高到低（类似 Transformer 的 sin/cos 多频率设计）。

三个优势：(1) 每层都有位置信息，不会在深层被冲淡；(2) 数学上天然编码相对位置；(3) 可以外推到训练时未见过的更长序列。

## **高效实现**

- 使用 xformers 库的高效 causal attention（不存储 attention weights，不计算被 mask 掉的 scores，灵感来自 Flash Attention）
- Activation checkpointing 减少内存占用
- 65B 模型在 2048 个 A100 GPU 上训练约 21 天

---

## Key Results / 关键结果

## **LLaMA-13B 全面超越 GPT-3 (175B)**

Common Sense Reasoning (zero-shot):

- LLaMA-13B vs GPT-3 175B: BoolQ 78.1 vs 60.5, HellaSwag 79.2 vs 78.9, WinoGrande 73.0 vs 70.2, ARC-c 52.7 vs 51.4
- 13B 参数（比 GPT-3 小 13 倍）在几乎所有任务上胜出

## **LLaMA-65B 追上 Chinchilla-70B 和 PaLM-540B**

- HellaSwag: LLaMA-65B 84.2 vs Chinchilla-70B 80.8 vs PaLM-540B 83.4
- TriviaQA (5-shot): LLaMA-65B 72.6 vs Chinchilla-70B 64.1
- 65B 参数模型接近甚至超过 540B 的 PaLM

## **MMLU 是 LLaMA 的弱项**

- MMLU (5-shot): LLaMA-65B 63.4 vs Chinchilla-70B 67.5 vs PaLM-540B 69.3
- 原因：LLaMA 的书籍和学术数据只有 177GB，Chinchilla/PaLM 用了多达 2TB
- MMLU 测试知识密集型任务，数据不够导致性能落后

## **代码生成**

- HumanEval (pass@1): LLaMA-13B 15.8 ≈ PaLM-62B 15.9; LLaMA-65B 23.7 接近 PaLM-540B 26.2
- 训练数据包含 Github 代码（4.5%），代码能力不错

## **指令微调 (LLaMA-I)**

- 简单指令微调后 MMLU 从 63.4% 提升到 68.9%，超过 Flan-PaLM 62B (59.6%)
- 预示了后来基于 LLaMA 的微调模型（Alpaca, Vicuna）的成功

## **训练过程中的性能演进 (Figure 2)**

- 大多数 benchmark 性能随训练 token 数稳步提升
- 训练 loss 持续下降，没有饱和（Figure 1）
- 验证了"多训练数据对小模型仍然有效"的核心论点

---

## Strengths & Weaknesses / 优劣分析

## **Strengths**

- **开源的历史意义**：第一个性能追上闭源模型的开源 LLM，彻底改变了 LLM 研究生态
- **完全公开数据**：使研究可复现，不依赖任何私有数据集
- **推理成本视角的 scaling**：从"训练最优"转向"推理最优"，对实际部署意义重大——训练一次，推理无数次
- **确立标准配方**：RMSNorm + SwiGLU + RoPE 的组合被后续几乎所有 LLM 采用
- **实验充分**：在 20 个 benchmark 上和 GPT-3、Chinchilla、PaLM 全面对比

## **Weaknesses**

- **没有技术创新**：每个组件（RMSNorm, SwiGLU, RoPE）都是别人发明的，论文是工程集成而非方法创新
- **MMLU 明显落后**：知识密集型任务表现不如 Chinchilla/PaLM，因为书籍和学术数据不足
- **只做了预训练**：没有 RLHF 对齐，原始 LLaMA 不适合直接作为助手使用
- **英语为主**：虽然 Wikipedia 覆盖 20 种语言，但训练数据绝大多数是英语
- **模型泄露问题**：发布后一周内模型权重泄露到互联网，引发了关于"开源"边界的讨论

---

## Connections / 相关工作联系

## **承前**

- **Transformer** (2017): LLaMA 基于 Transformer Decoder 架构
- **GPT-3** (2020): LLaMA 证明 13B 就能超越 175B 的 GPT-3
- **Chinchilla** (2022): LLaMA 的 scaling 策略直接源于 Chinchilla 的发现并进一步延伸
- **PaLM** (2022): SwiGLU 的灵感来源，也是 LLaMA 的主要对比对象
- **GPT-NeoX / Su et al.** (2021): RoPE 的来源

## **启后**

- **Alpaca** (2023): 用 GPT-3.5 生成数据微调 LLaMA-7B，成本仅 $600，展示了"好基座 + 便宜微调"的范式
- **Vicuna** (2023): 用 ShareGPT 数据微调 LLaMA-13B，号称达到 ChatGPT 90% 能力
- **LLaMA-2** (2023): Meta 官方后续，加入 RLHF 对齐，正式开源
- **LLaMA-3** (2024): 继续 scaling，性能接近 GPT-4
- **Mistral, Qwen, DeepSeek, Yi**: 几乎所有后续开源 LLM 都采用了 LLaMA 确立的架构配方

---

## Key Takeaways / 核心要点

1. **推理成本比训练成本更重要**：Chinchilla 优化训练成本，LLaMA 优化推理成本。训练一次但推理无数次，所以"多训练换更小模型"是更实际的策略。7B 模型训练 1T tokens 远超 Chinchilla 建议，但推理时永远更快更便宜
2. **公开数据足够训练 SOTA 模型**：LLaMA 证明了不需要私有数据，这对学术界开放性和可复现性意义重大
3. **RMSNorm + SwiGLU + RoPE 是现代 LLM 的标配**：RMSNorm 简化归一化（去掉减均值），SwiGLU 引入门控机制（选择性放行信息），RoPE 在每层注入相对位置信息（旋转 Q 和 K）。这三个改进互相独立，组合后显著提升了训练稳定性和模型性能
4. **开源改变了整个领域**：LLaMA 发布后数周内，Alpaca、Vicuna 等微调模型涌现。"好的基座模型 + 便宜的微调 = 接近商业模型的性能"成为新范式
5. **工程集成型论文的价值**：LLaMA 没有发明任何新组件，但选对了每一个组件并做到极致。在实际影响力上，它可能是 2023 年最重要的论文之一

---

## Open Questions / 待探索问题

1. **"过度训练"的极限在哪？** LLaMA-7B 训练 1T tokens 还在提升，那 2T? 5T? 有没有一个点，更多数据不再帮助？
2. **数据质量 vs 数据数量的 trade-off？** LLaMA 在 MMLU 上落后，因为书籍数据不足。如果 177GB 高质量书籍 vs 3.3TB 过滤后的 CommonCrawl，哪个更有价值？
3. **开源模型的安全问题？** 模型泄露后任何人都可以使用，包括恶意用途。如何平衡开放性和安全性？
4. **RoPE 的外推能力极限？** 理论上 RoPE 可以外推到更长序列，但实际中需要 NTK-aware scaling 等技巧。长上下文的根本解法是什么？
5. **SwiGLU 的门控机制真的比简单的 GELU 好多少？** 参数量相同时，是门控本身的价值，还是多了一个 W₃ 带来的额外表达能力？

---

*阅读日期：2026-03-24 ~ 2026-03-25*
*学习计划进度：Phase 2 - 论文 3/4 完成*
*下一篇：Scaling Laws for Neural Language Models (Kaplan et al., 2020)*
