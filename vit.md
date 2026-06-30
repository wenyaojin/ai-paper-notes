# An Image is Worth 16x16 Words: Vision Transformer (ViT)

## Paper Info

- **Title**: An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- **Authors**: Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby
- **Venue**: ICLR 2021
- **Year**: 2020 (arXiv), 2021 (发表)
- **Institution**: Google Research, Brain Team

---

## Core Problem / 核心问题

2020 年之前，Transformer 已经统治了 NLP（Transformer → BERT → GPT），但在计算机视觉中：

1. **CNN 仍然是绝对统治者**：ResNet 等架构在大规模图像识别中占据 SOTA
2. **之前的尝试都不够彻底**：要么 CNN + Attention 混合，要么用 Attention 替代 CNN 的部分组件，但整体仍保持 CNN 框架
3. **核心障碍**：图像是 2D 像素网格，像素级的 Self-Attention 复杂度 O(n²) 无法承受（224×224 = 50,176 个像素）

**核心提问**：能否把图像视为"词"序列，用标准 Transformer 直接处理，不做任何图像特定的修改？

---

## Key Contributions / 关键贡献

- 提出 **Vision Transformer (ViT)**：将图像切成 16×16 的 patch，每个 patch 当作一个"词"，直接送入标准 Transformer Encoder，**几乎不做修改**
- 证明了**大规模预训练胜过归纳偏置**（"Large scale training trumps inductive bias"）：ViT 在大数据上超越 CNN，在小数据上不如 CNN
- 在 ImageNet (88.55%)、CIFAR-100 (94.55%) 等多个 benchmark 上达到或超越 SOTA CNN，**训练成本仅为 CNN 的 1/4 ~ 1/5**
- 证明了 Transformer 可以成为**跨模态的通用架构**（NLP + CV），开启了 CV 领域的 Transformer 时代

---

## Method Overview / 方法概述

## **整体流程**

```
图像 (224×224×3)
  → 切成 16×16 patch (196个)
  → 展平每个 patch (768维)
  → 线性投影到 D 维
  → 拼接 [CLS] token (197个token)
  → 加 Position Embedding
  → 标准 Transformer Encoder (L层)
  → 取 [CLS] 输出
  → 分类头
  → 预测类别
```

## **Step 1: 图像切 Patch**

把图像切成不重叠的小方块，每个方块就是一个"词"：

```
输入：x ∈ R^(224×224×3)
切割：16×16 的 patch，224÷16=14，共 14×14=196 个 patch
展平：每个 patch = 16×16×3 = 768 个数值 → 768 维向量
结果：x_p ∈ R^(196×768)
```

**标题 "An Image is Worth 16x16 Words" 的含义**：每个 16×16 的 patch 就是一个"词"。

## **Step 2: Patch Embedding（线性投影）**

```
每个展平的 patch (P²·C 维) × 投影矩阵 E ∈ R^(P²·C × D) → D 维向量
```

**等价于一次卷积**：`Conv2d(3, D, kernel_size=16, stride=16)` 一步完成切 patch + 展平 + 线性投影。但这和传统 CNN 本质不同——CNN 有几十层卷积每层只看局部，ViT 只用一次卷积做 embedding，之后全是全局 Self-Attention。

## **Step 3: [CLS] Token + Position Embedding**

```
z₀ = [x_class; x¹_p·E; x²_p·E; ...; xᴺ_p·E] + E_pos    ... (1)
```

- **[CLS] token**：和 BERT 一样，一个可学习的 D 维向量，拼在序列最前面。作用是通过 Attention 从所有 patch 收集全局信息，最终用于分类。[CLS] 不是分类头——[CLS] 是输入端的信息收集器，分类头是输出端的决策网络
- **Position Embedding**：197 个可学习的 D 维向量（1D 编码）。消融实验显示 1D、2D、相对位置编码效果几乎一样，因为 patch 级别空间分辨率很低（14×14），什么编码方式都够用
- Position Embedding 学到了 2D 空间结构：距离近的 patch 编码相似度高，同行/列更相似，出现周期性模式

## **Step 4: Transformer Encoder**

```
z'ₗ = MSA(LN(zₗ₋₁)) + zₗ₋₁     ... (2)  Attention + 残差
zₗ  = MLP(LN(z'ₗ)) + z'ₗ        ... (3)  MLP + 残差
y   = LN(z⁰_L)                   ... (4)  取 [CLS] 输出
```

**Pre-Norm（区别于原始 Transformer 的 Post-Norm）**：LayerNorm 放在 Attention/MLP 之前而不是之后。优势是残差连接路径"干净"，梯度可以直接从输出传回输入，训练更稳定，可训练更深的模型。GPT-2/3 也用 Pre-Norm。

**MLP**：D → 4D → D，激活函数为 GELU（比 ReLU 更平滑，BERT 也用 GELU）。

## **Step 5: 分类头**

- **预训练时**：MLP（D → D → tanh → 类别数）。Transformer 参数随机初始化，[CLS] 输出还很混乱，需要更强的非线性分类头
- **微调时**：单个线性层（D → 类别数），零初始化。Transformer 已经预训练好，特征空间已整齐，线性分类器就够了

## **高分辨率微调**

微调时可用更高分辨率（如 384×384），patch size 不变 → 序列从 196 变为 576。位置编码通过 2D 双线性插值从 14×14 上采样到 24×24。这是 ViT 中仅有的两处人工注入 2D 先验之一（另一处是切 patch）。

---

## **模型配置**

命名直接借鉴 BERT，ViT-Base 和 BERT_BASE 配置完全相同：

- ViT-Base: L=12, D=768, MLP=3072, Heads=12, 参数量=86M
- ViT-Large: L=24, D=1024, MLP=4096, Heads=16, 参数量=307M
- ViT-Huge: L=32, D=1280, MLP=5120, Heads=16, 参数量=632M

命名规则：`ViT-L/16` = Large 模型 + 16×16 patch size。Patch 越小 → 序列越长 → 计算越贵。

---

## **Inductive Bias 对比：CNN vs ViT**

- **CNN**：每一层都内置局部性（卷积核只看 3×3）和平移等变性（同一卷积核滑过整张图）→ 强先验，少量数据就能学好
- **ViT**：只在切 patch 和位置编码插值两处用到 2D 结构。Self-Attention 是全局的，不知道哪些 patch 相邻；Position Embedding 是 1D 的，模型必须自己从数据中学会空间关系

**后果**：数据少时 ViT 不如 CNN（缺少先验，过拟合）；数据多时 ViT 超越 CNN（没有先验限制，能学到更灵活的模式）

---

## Key Results / 关键结果

## **SOTA 对比 (Table 2)**

- BiT-L (ResNet152x4, JFT预训练): ImageNet 87.54%, 计算成本 9,900 TPU天
- Noisy Student (EfficientNet-L2): ImageNet 88.4%, 计算成本 12,300 TPU天
- **ViT-L/16 (JFT预训练)**: ImageNet 87.76%, 计算成本 **680 TPU天**（BiT 的 1/14）
- **ViT-H/14 (JFT预训练)**: ImageNet **88.55%**, 计算成本 **2,500 TPU天**（BiT 的 1/4）
- ViT-L/16 (ImageNet-21k预训练): ImageNet 85.30%, 计算成本 230 TPU天（公开数据，30天可训完）

**关键发现**：ViT 不仅准确率超越 CNN，计算成本还远低于 CNN。

## **数据量影响 (Figure 3, 4) — 最重要的实验**

- ImageNet (1.3M): ViT-Large 比 ViT-Base **还差**（过拟合），CNN 明显胜出
- ImageNet-21k (14M): ViT 和 CNN 差不多
- JFT-300M (303M): ViT 明显胜出，越大越好

JFT 子集控制实验（Figure 4）更严谨地证明了同一结论：9M 时 CNN 远好于 ViT，90M+ 时 ViT 反超。

**核心结论**：*"the convolutional inductive bias is useful for smaller datasets, but for larger ones, learning the relevant patterns directly from data is sufficient, even beneficial."*

## **Scaling Study (Figure 5)**

- ViT 用 2-4× 更少的计算量达到和 CNN 相同性能
- Hybrid (CNN+Transformer) 在小规模时略好于纯 ViT，大规模时差距消失
- ViT 在实验范围内没有饱和，暗示进一步 scaling 仍有收益

## **ViT 内部分析 (Section 4.5)**

- **Patch Embedding 滤波器**：学到了类似 CNN 浅层的 Gabor 滤波器（边缘/纹理检测），说明 ViT 自己学会了局部特征提取
- **Position Embedding**：从 1D 编码中自动学出了 2D 空间结构（距离近→相似度高，行列结构清晰）
- **Attention Distance**：浅层有些 head 注意力距离小（类似 CNN 小卷积核），有些大（全局注意力，CNN 做不到）；深层几乎所有 head 都关注全局

## **Self-supervised 预训练**

模仿 BERT 的 MLM，遮住 50% 的 patch 预测颜色。ViT-B/16 达到 79.9%（比从头训练 +2%，但比有监督预训练低 4%）。论文承认是初步探索。

---

## **消融实验关键发现 (Appendix)**

- **(D.4) 位置编码**：无位置编码差很多（0.614 vs 0.642）；1D/2D/相对位置编码效果几乎一样，因为 patch 级分辨率低
- **(D.3) [CLS] vs GAP**：效果一样好，但需要不同学习率。[CLS] 不是必须的
- **(D.2) Scaling 方向**：增加深度 > 减小 patch size > 增加 MLP 宽度 > 增加模型宽度。计算量比参数量更能预测性能
- **(D.1) Adam vs SGD**：Adam 在 ViT 和 ResNet 上都略好于 SGD

---

## Strengths & Weaknesses / 优劣分析

## **Strengths**

- **极致的简洁**：几乎不修改标准 Transformer，直接应用于图像，NLP 的高效实现可以直接复用
- **实验设计严谨**：三种数据规模对比、JFT 子集控制实验、充分的消融实验，每个结论都有直接的实验支撑
- **核心 insight 深刻**："大规模训练胜过归纳偏置"，揭示了模型设计的根本 trade-off
- **计算效率优势明显**：比 SOTA CNN 少 4-14× 的计算成本
- **可视化分析充分**：Position Embedding 结构、Attention Distance、Attention Map 让人直观理解模型行为

## **Weaknesses**

- **依赖大规模数据**：在 ImageNet 规模的数据上表现不如 CNN，限制了学术界和小团队的使用
- **JFT-300M 不公开**：最好的结果依赖 Google 私有数据集，可复现性受限（ImageNet-21k 结果缓解了这个问题）
- **只做了分类任务**：没有验证检测、分割等其他 CV 任务（后续 DeiT、Swin Transformer 弥补了）
- **Self-supervised 结果较弱**：和有监督预训练差距大，说明还没找到 CV 版的最佳自监督方法
- **没有理论解释**：为什么大规模训练能补偿 inductive bias 的缺失？缺乏理论分析

---

## Connections / 相关工作联系

## **承前**

- **Transformer** (2017): ViT 直接使用其 Encoder 架构，几乎无修改
- **BERT** (2019): [CLS] token 设计、Pre-train + Fine-tune 范式、学习的位置编码，ViT 全部继承
- **ResNet / BiT** (2016/2020): ViT 的主要对比基线，代表 CNN 在 CV 中的统治地位
- **Cordonnier et al.** (2020): 最相似的前序工作，用 2×2 patch + Self-Attention，但只在小分辨率上验证

## **启后**

- **DeiT** (2021): 用知识蒸馏 + 更强的数据增强，让 ViT 在 ImageNet 规模数据上也能达到好效果，解决了 ViT 依赖大数据的问题
- **Swin Transformer** (2021): 引入层级结构和移动窗口注意力，适配检测和分割任务
- **MAE** (2022): Masked Autoencoder，沿着 ViT Section 4.6 的方向，用自监督预训练达到了和有监督媲美的效果
- **CLIP** (2021): 用 ViT 作为图像编码器，文本-图像对比学习，开启多模态时代
- **DALL·E / Stable Diffusion**: ViT 变体被用于图像生成模型

---

## Key Takeaways / 核心要点

1. **Patch = 词**：把图像切成 16×16 的 patch，展平后线性投影，就变成了 Transformer 能处理的"词"序列。这等价于一次大 kernel、大 stride 的卷积，但本质上只是 embedding，不是 CNN 的层层特征提取
2. **大规模训练胜过归纳偏置**：CNN 的局部性和平移等变性在小数据上是优势（提供正确的先验），在大数据上反而成为限制。ViT 没有这些先验，需要更多数据但上限更高
3. **Transformer 是通用架构**：同一个架构（Self-Attention + FFN + 残差 + LayerNorm）可以处理文本和图像，开启了跨模态统一的可能性
4. **ViT 自动学会了 CNN 的能力**：浅层出现局部注意力（类似小卷积核），Position Embedding 学出 2D 结构，Patch Embedding 学出边缘/纹理滤波器——全部从数据中自动涌现
5. **研究策略的典范**："尽可能少改原始方法，让实验结果说话"。最少的修改 = 最强的论证，因为排除了"是修改带来的改进"的可能性

---

## Open Questions / 待探索问题

1. **如何让 ViT 在小数据上也能工作？** DeiT (2021) 用知识蒸馏和数据增强部分解决了，但根本问题——如何为 Transformer 设计适合视觉的轻量级 inductive bias——仍值得研究
2. **Self-supervised 预训练的最优方案？** 论文的 masked patch prediction 效果一般，MAE (2022) 大幅改进了，但 CV 的自监督是否已经收敛？
3. **为什么 Transformer 能跨模态通用？** 是因为 Self-Attention 的通用性，还是因为足够大的模型能学会任何 inductive bias？缺乏理论解释
4. **ViT 的 scaling 极限在哪？** 论文显示没有饱和，后续 ViT-22B (2023) 证实可以继续 scale，但边际收益如何？
5. **Patch size 的选择有没有最优方案？** 更小的 patch = 更长的序列 = 更多细节但更贵。有没有自适应 patch size 的方法？

---

*阅读日期：2026-03-21*
*学习计划进度：Phase 1 - 论文 3/3 完成*
*下一阶段：Phase 2 - 大语言模型（GPT-3, InstructGPT, LLaMA, Scaling Laws）*
