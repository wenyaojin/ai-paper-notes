# Learning Transferable Visual Models From Natural Language Supervision (CLIP)

## Paper Info

- **Title**: Learning Transferable Visual Models From Natural Language Supervision
- **Authors**: Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, et al.
- **Venue**: ICML 2021
- **Year**: 2021
- **Institution**: OpenAI

---

## Core Problem / 核心问题

2021 年之前，计算机视觉模型存在一个根本局限：

1. **固定标签集**：模型只能识别训练时定义的类别（如 ImageNet 的 1000 类），无法识别新概念
2. **每个新任务都要重新训练**：想识别新的物体类别 → 必须收集新数据、重新训练
3. **和 NLP 的巨大差距**：GPT-3 已经能用自然语言描述任务做 zero-shot，但 CV 还停留在固定标签的范式

**核心提问**：能否像 NLP 那样，用自然语言描述想识别的视觉概念，实现 CV 的 zero-shot 迁移？

---

## Key Contributions / 关键贡献

- 提出 **CLIP（Contrastive Language-Image Pre-training）**：通过对比学习让图像和文本在同一个空间中对齐，实现 CV 的 zero-shot 分类
- 在 4 亿互联网 (图像, 文本) 对上训练，**不需要人工标注类别标签**
- Zero-shot CLIP 在 **16/27** 个数据集上超过有监督的 ResNet-50 线性分类器，在 ImageNet 上 zero-shot 达到 76.2%（匹配原始 ResNet-50）
- 提出 **prompt engineering 和 ensembling** 技巧，在 embedding 空间取平均，推理时零额外成本
- 打通了视觉和语言，为后续所有多模态模型（Stable Diffusion, DALL·E 2, LLaVA, GPT-4V）奠定基础

---

## Method Overview / 方法概述

## **整体架构：两个独立的编码器**

CLIP 有两个完全独立的编码器（不共享参数），分别处理图像和文本，将两者投影到同一个共享空间中比较：

```
图像 → Image Encoder (ViT) → I_f → 线性投影 W_i → L2归一化 → I_e (d_e 维)
文本 → Text Encoder (Transformer) → T_f → 线性投影 W_t → L2归一化 → T_e (d_e 维)

在共享空间中：匹配的图文 cosine similarity 高，不匹配的低
```

## **图像编码器：ViT**

和 ViT 论文的架构完全一样。图像切成 16×16 patch → 展平 → 线性投影 → 拼 [CLS] token → Position Embedding → 多层双向 Self-Attention → 取 [CLS] 输出。

取 [CLS] 而非某个 patch 的输出，因为 [CLS] 没有局部偏好，学会了从所有 patch 均匀汇总全局信息，适合代表"整张图"。任意 patch 的输出虽然也融合了全局信息，但仍偏向编码自己那个局部区域的特征。

## **文本编码器：Transformer（类似 GPT）**

12 层，512 维，8 heads，63M 参数，BPE 词表 49,152，最大序列长度 76。

使用 Masked Self-Attention（只看左边），取 [EOS]（最后一个 token）的输出作为文本表示。取 [EOS] 而非 [SOS]，因为 Masked Attention 下只有最后一个位置能看到完整序列。（对比：ViT/BERT 用双向 Attention，[CLS] 在第一个位置也能看到所有 token。）

## **投影到共享空间 + L2 归一化**

两个编码器输出维度可能不同（图像 d_i=768，文本 d_t=512），通过各自的线性投影矩阵 W_i, W_t 映射到同一个 d_e 维空间。然后 L2 归一化使每个向量长度为 1，归一化后 dot product = cosine similarity，只比较方向（语义相似度），消除长度对相似度判断的干扰。

W_i 和 W_t 的作用不仅是对齐维度，更是把"图像的语言"和"文字的语言"翻译成同一种"通用语言"。

## **对比学习训练**

一个 batch 有 N=32,768 对 (图像, 文本)：

1. 两个编码器分别处理 → N 个图像向量 + N 个文本向量
2. 计算 N×N 相似度矩阵 × 可学习温度参数 τ（放大差异让 softmax 更尖锐）
3. 对角线 = 正确配对（应该高），其他 = 错误配对（应该低）
4. 两个方向的 cross-entropy loss：
   - loss_i（按行）：每张图从 N 个文本中找匹配的
   - loss_t（按列）：每段文本从 N 个图像中找匹配的
   - loss = (loss_i + loss_t) / 2

**为什么需要两个 loss？** 只有 loss_i 时，图像编码器可以独自变强，靠文本向量之间的微小差异勉强找到匹配，文本编码器"搭便车"不认真学。加上 loss_t 后，文本编码器也必须能区分不同图像，没法搭便车。双向约束确保两个编码器都学到有意义的表示。

**为什么用对比学习而不是预测文本？** 预测完整文本（image captioning）浪费模型能力在"措辞"上——同一张猫图可以有无数种正确描述。对比学习只判断"是否匹配"，不同措辞的描述和同一张图都算匹配，效率比预测文本高 12 倍。

## **Zero-shot 分类**

训练完成后，用 CLIP 做分类不需要任何训练数据：

1. 把所有类名用 prompt 模板变成文本（如 "a photo of a {label}"）
2. Text Encoder 编码所有类名 → 得到每个类的文本向量（可缓存）
3. Image Encoder 编码测试图像 → 得到图像向量
4. 计算图像向量和每个类名向量的 cosine similarity
5. similarity 最高的 = 预测类别

本质上，Text Encoder 充当了"分类器生成器"（hypernetwork）：给不同的文字描述 → 自动生成不同的分类器权重。换数据集 = 换一组文字描述 = 自动得到新分类器，不需要重新训练。

## **Prompt Engineering 和 Ensembling**

- 差的 prompt："cat" → 一词多义（猫？挖掘机品牌？），和训练数据分布不匹配（训练数据中文字通常是完整句子）
- 好的 prompt："a photo of a cat" → 提供上下文，ImageNet +1.3%
- 更好的 prompt：针对数据集定制（"a photo of a {label}, a type of pet"）
- Ensembling：80 个不同 prompt 分别编码 → 在 embedding 空间取平均 → 缓存一组向量 → 额外 +3.5%，推理时和用 1 个 prompt 一样快

---

## Key Results / 关键结果

## **Zero-shot CLIP vs 有监督 ResNet-50（Figure 5）**

- 27 个数据集对比：Zero-shot CLIP 在 16/27 上胜出
- CLIP 从未见过任何训练样本，ResNet-50 线性分类器用了全部训练数据
- ImageNet 上 zero-shot 76.2%，匹配原始 ResNet-50

## **CLIP 强的领域（训练数据覆盖到的）**

- Stanford Cars: +28.9%（汽车论坛、评测网站大量图文）
- Food101: +22.5%（美食博客、菜谱网站）
- Kinetics700: +14.5%（动作识别——自然语言擅长描述动作，ImageNet 只有名词标签）

## **CLIP 弱的领域（训练数据未覆盖的专业领域）**

- EuroSAT: -37.1%（卫星图像）
- KITTI Distance: -34.0%（距离估计）
- GTSRB: -18.4%（德国交通标志）
- MNIST: -10.0%（手写数字）

CLIP 的能力边界由训练数据（4 亿互联网图文对）决定。互联网上常见的概念 → 强；互联网上罕见的专业领域 → 弱。

## **Zero-shot CLIP ≈ 4-shot Linear Probe**

- Zero-shot 性能大约等于在 CLIP 特征上用 4 个标注样本训练的线性分类器
- 标注样本增加到 16+ 时，Linear Probe 开始超过 zero-shot
- 但 zero-shot 的优势是完全不需要任何标注数据

## **Prompt Engineering 的效果（Figure 4）**

- Prompt engineering + ensembling 平均提升约 5 个点
- 效果等价于使用 4 倍计算量训练更大的模型
- 但是"免费的"——推理时成本不增加

---

## Strengths & Weaknesses / 优劣分析

## **Strengths**

- **打通了视觉和语言**：图像和文本在同一个空间中比较，开创了多模态学习的新范式
- **实现了 CV 的 zero-shot**：和 GPT-3 对 NLP 的贡献平行，不需要为每个视觉任务收集标注数据
- **对比学习的效率**：比预测文本快 12 倍，使得在 4 亿数据上训练成为可能
- **双向 loss 的精巧设计**：确保两个编码器都学到有意义的表示，防止一方搭便车
- **Prompt engineering 在 embedding 空间做 ensemble**：零额外推理成本，实用性极强
- **极强的下游影响力**：CLIP 的编码器被 Stable Diffusion、LLaVA、DALL·E 2 等直接复用

## **Weaknesses**

- **性能边界由训练数据决定**：互联网图文不覆盖的专业领域（卫星图、医学影像等）表现差
- **4 亿数据不公开**：WIT 数据集没有发布，可复现性受限
- **fine-grained 分类不稳定**：细粒度任务性能方差大，有些好很多有些差很多
- **不能做像素级任务**：只能做图像级分类，不能做检测、分割
- **依赖 prompt 的质量**：不好的 prompt 会显著降低性能

---

## Connections / 相关工作联系

## **承前**

- **ViT** (2020): CLIP 的图像编码器直接使用 ViT 架构
- **GPT-3** (2020): CLIP 将 GPT-3 的 zero-shot 思想从 NLP 扩展到 CV；prompt engineering 概念也来自 GPT-3
- **Transformer** (2017): 两个编码器都基于 Transformer
- **Scaling Laws** (2020): CLIP 验证了对比学习的性能也和计算量呈平滑可预测的关系

## **启后**

- **DALL·E 2** (2022): 用 CLIP 的共享空间指导图像生成
- **Stable Diffusion** (2022): 用 CLIP 的 Text Encoder 理解文字描述
- **LLaVA** (2023): 用 CLIP 的 Image Encoder 作为视觉输入，连接到 LLM
- **GPT-4V** (2023): 多模态 LLM，思路上受 CLIP 启发
- **SigLIP, EVA-CLIP** (2023): CLIP 的改进版本，更好的训练方法和更大的规模

---

## Key Takeaways / 核心要点

1. **对比学习是连接视觉和语言的最高效方式**：不预测具体文字，只判断图文是否匹配，效率比 image captioning 高 12 倍。同一张图的不同描述都算"匹配"，避免了在措辞上浪费模型能力
2. **Text Encoder 是"分类器生成器"**：给不同的文字描述 → 自动生成不同的分类器。这使得 CLIP 可以 zero-shot 迁移到任何分类任务，不需要收集训练数据
3. **双向 loss 是必须的**：loss_i 约束图像编码器，loss_t 约束文本编码器，双向约束防止任何一方搭便车不学习
4. **自然语言监督比类别标签更灵活**：类别标签只有名词（"dog", "cat"），自然语言还能描述动作（"a person running"）、属性（"a red car"）、关系（"a cat on a mat"）——这就是 CLIP 在动作识别上特别强的原因
5. **CLIP 的组件被后续大量复用**：Image Encoder → LLaVA；Text Encoder → Stable Diffusion；共享空间 → DALL·E 2。理解 CLIP 就理解了整个多模态生态的基础

---

## Open Questions / 待探索问题

1. **如何让 CLIP 覆盖专业领域？** 互联网图文不覆盖的领域（医学、卫星、工业）表现差。用领域特定数据微调 CLIP 是否足够，还是需要从头训练？
2. **对比学习 vs 生成式预训练？** CLIP 用对比学习，但后来的多模态 LLM（如 LLaVA）用生成式方法。哪种更好？能否结合？
3. **更好的训练数据？** CLIP 用了 4 亿互联网图文对，质量参差不齐。如果用更高质量但更少量的数据，效果会怎样？
4. **能否扩展到像素级任务？** CLIP 只能做图像级分类。如何让对比学习也支持检测、分割？（后来的 GroupViT、CLIPSeg 等在探索这个方向）
5. **温度参数 τ 的最优选择？** 论文让 τ 可学习，但不同的 τ 对不同任务的影响如何？有没有理论指导？

---

*阅读日期：2026-03-28 ~ 2026-03-29*
*学习计划进度：Phase 3 - 论文 1/8 完成*
*下一篇：Visual Instruction Tuning (LLaVA) (Liu et al., 2023)*
