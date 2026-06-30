# AI 论文学习 · 离线复习手册

> 用途：无网络环境下 2 小时系统复习
> 覆盖：Phase 1-3 共 12 篇核心论文
> 阅读建议：先看「全局脉络图」建立框架，再按章节深入

---

## 目录

- [0. 全局脉络图：12 篇论文如何串起来](#0-全局脉络图)
- [1. Transformer (Attention Is All You Need, 2017)](#1-transformer)
- [2. BERT (2018)](#2-bert)
- [3. ViT (2020)](#3-vit)
- [4. GPT-3 (2020)](#4-gpt-3)
- [5. Scaling Laws (2020)](#5-scaling-laws)
- [6. InstructGPT / RLHF (2022)](#6-instructgpt)
- [7. LLaMA (2023)](#7-llama)
- [8. CLIP (2021)](#8-clip)
- [9. LLaVA (2023)](#9-llava)
- [10. ReAct (2022)](#10-react)
- [11. Toolformer (2023)](#11-toolformer)
- [12. DDPM (2020)](#12-ddpm)
- [13. Latent Diffusion / Stable Diffusion (2022)](#13-ldm)
- [附录 A：核心数学速查](#附录-a核心数学速查)
- [附录 B：高频概念辨析](#附录-b高频概念辨析)
- [附录 C：自测题（含答案）](#附录-c自测题)

---

## 0. 全局脉络图

```
                  ┌──────────────────────────────┐
                  │  Transformer (2017) 一切起点  │
                  └──────────────┬───────────────┘
                                 │
       ┌─────────────────────────┼──────────────────────────┐
       ▼                         ▼                          ▼
   Encoder 路线              Decoder 路线              视觉迁移
   BERT (2018)              GPT-3 (2020)              ViT (2020)
   双向理解 / 完形填空       自回归 / 涌现能力          图像 → patch token
       │                         │                          │
       │                         ▼                          │
       │                    Scaling Laws (2020)             │
       │                    幂律 → 大力出奇迹               │
       │                         │                          │
       │                         ▼                          │
       │                    InstructGPT (2022)              │
       │                    RLHF / Alignment                │
       │                         │                          │
       │                         ▼                          │
       │                    LLaMA (2023)                    │
       │                    开源 + RoPE/RMSNorm/SwiGLU      │
       │                         │                          │
       └────────────┬────────────┴──────────┬───────────────┘
                    ▼                       ▼
              多模态融合                 Agent 范式
              CLIP (2021) ─ 对比学习    ReAct (2022) ─ 推理+行动
              LLaVA (2023) ─ 指令微调   Toolformer (2023) ─ 工具调用

                     生成模型 (独立分支)
              DDPM (2020) → Latent Diffusion (2022) → Stable Diffusion
```

**三条主线，一句话概括：**

1. **理解线**：Transformer → BERT/GPT → 把语言模型做大（Scaling）→ 让它听话（RLHF）→ 开源工程化（LLaMA）
2. **多模态/Agent 线**：CLIP 把图文对齐 → LLaVA 让 LLM 看图 → ReAct/Toolformer 让 LLM 行动
3. **生成线**：DDPM 用扩散过程做生成 → LDM 把扩散搬到隐空间 → 文生图爆发

---

## 1. Transformer

**论文**：Attention Is All You Need (Vaswani et al., NeurIPS 2017)

### 1.1 解决了什么问题

2017 年之前序列建模主要靠 RNN/LSTM，有两个硬伤：
- **不能并行**：h_t 依赖 h_{t-1}，必须按顺序算
- **长距离依赖弱**：信息要经过很多步才能传递，会衰减

**核心提问**：能不能完全不用循环和卷积，只用 Attention 来建模序列？

### 1.2 Attention 的本质

Attention 是一个「**软查询表**」：

```
Query (我想找什么) × Key (你是什么) → 相似度 → softmax → 权重
然后用权重去加权 Value (你的内容) → 输出
```

数学形式：

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
```

为什么除以 `√d_k`？因为 Q 和 K 维度大时，点积方差会变大（≈ d_k），softmax 进入饱和区，梯度会消失。除以 `√d_k` 把方差归一回 1。

**一句话理解**：每个词都问一遍「句子里其他哪些词跟我相关？」，然后把相关的词的内容加权汇总过来，得到自己新的表示。

### 1.3 Multi-Head Attention

把 d_model=512 切成 h=8 个头，每头 d_k=64，各自做一次 Attention，然后拼回来再过一个线性层。

**为什么要多头？**
- 不同头学不同关系：句法（主谓宾）、语义（指代）、位置（前后邻居）
- 类似 CNN 的多通道，增加表示空间的多样性

**注意：参数量并不会因为多头而暴涨**，因为每头维度变小了，总维度还是 d_model。

### 1.4 三种 Attention 的位置

```
Encoder Self-Attention：Q=K=V 来自上一层 Encoder（看全句）
Decoder Masked Self-Attention：Q=K=V 来自上一层 Decoder，但有 mask（只能看前面）
Decoder Cross-Attention：Q 来自 Decoder，K=V 来自 Encoder 输出（翻译时看源句）
```

Mask 的实现：把不该看的位置的 attention score 设为 -∞，softmax 后变成 0。

### 1.5 Positional Encoding

Attention 本身**没有位置概念**（打乱输入顺序输出一样），所以要手动加位置信息。

原始 Transformer 用正弦余弦：

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

为什么这样设计？因为 sin(a+b) = sin·cos + cos·sin，**任意位置 pos+k 的 PE 都可以表示成 PE(pos) 的线性函数**，模型容易学到「相对距离」。

### 1.6 FFN（Feed-Forward Network）

每层 Attention 之后接一个 2 层 MLP：

```
FFN(x) = max(0, xW₁ + b₁) W₂ + b₂
中间维度通常是 4×d_model（512 → 2048 → 512）
```

**作用**：Attention 负责「信息混合」，FFN 负责「信息加工」。FFN 的参数量占整个模型的大头（约 2/3）。

近年研究认为 FFN 是**知识存储**的主要位置（key-value memory）。

### 1.7 残差连接 + LayerNorm

每个子层都是：`output = LayerNorm(x + Sublayer(x))`

- **残差**：解决深层梯度消失，让信息可以"跳过"层
- **LayerNorm**：稳定训练（注意是对每个 token 的 d_model 维度做 norm，不是 BatchNorm 跨样本）

**Post-LN vs Pre-LN**：原论文是 Post-LN（残差后做 norm），训练不稳定需要 warmup；后来 GPT/LLaMA 都改成 **Pre-LN**（norm 后再进子层）更稳定。

### 1.8 必须记住的数字

- d_model = 512，h = 8，d_k = d_v = 64
- 6 层 Encoder + 6 层 Decoder
- FFN 中间层 2048
- 训练数据 WMT14，英德 4.5M 句对
- 最终 BLEU：英德 28.4，英法 41.0
- 训练成本仅为之前 SOTA 的 1/4

---

## 2. BERT

**论文**：BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., NAACL 2019)

### 2.1 核心创新

**双向编码 + Pre-training/Fine-tuning 范式**

之前的 ELMo 是双向但浅层拼接，GPT-1 是单向（只能看前文）。BERT 用 Transformer Encoder 做**深层双向**编码。

但双向带来一个问题：标准的 LM 任务（预测下一个词）不能用，因为双向看得见答案。所以 BERT 设计了两个新任务：

### 2.2 两个预训练任务

**1) Masked Language Model (MLM) — 完形填空**

随机遮住 15% 的 token，让模型预测这些 token 是什么。

但有个问题：fine-tune 阶段没有 [MASK] 这个特殊 token，会造成 train/test 不一致。所以 15% 中：
- 80% 真的换成 [MASK]
- 10% 换成随机词
- 10% 保持原词

这样模型不能依赖「看到 [MASK] 才工作」。

**2) Next Sentence Prediction (NSP)**

给两句话 A 和 B，判断 B 是不是 A 的下一句（50% 是真的下一句，50% 随机抽的）。

后来 RoBERTa 实验证明 **NSP 几乎没用**，去掉反而更好。

### 2.3 输入表示

```
[CLS] 句子 A [SEP] 句子 B [SEP]
```

每个 token 的 embedding = Token Embedding + Segment Embedding (A/B) + Position Embedding（注意 BERT 用的是**学习的位置 embedding**，不是 sin/cos）

`[CLS]` 的最终 hidden state 用作整句的表示，给分类任务用。

### 2.4 模型规格

- BERT-Base：12 层，d=768，12 头，110M 参数
- BERT-Large：24 层，d=1024，16 头，340M 参数
- 训练数据：BookCorpus (800M words) + Wikipedia (2500M words)

### 2.5 Fine-tuning 范式

下游任务只需在 BERT 顶部加一个简单的输出层，端到端微调全部参数：

- **句子分类**：`[CLS]` → softmax
- **序列标注（NER）**：每个 token 的 hidden state → softmax
- **句对任务（NLI）**：用 [SEP] 分隔两句，`[CLS]` → 分类
- **抽取式 QA**：预测答案在 context 中的 start/end 位置

### 2.6 BERT 的影响和局限

**影响**：开创了 "Pre-train + Fine-tune" 的标准范式，刷爆 11 个 NLP benchmark。

**局限**：
- 不能直接做生成（双向特性决定）
- Fine-tune 需要大量带标签数据
- 后来被 GPT 系列的「Pre-train + Prompt」范式弯道超车

---

## 3. ViT

**论文**：An Image is Worth 16x16 Words (Dosovitskiy et al., ICLR 2021)

### 3.1 核心思想

**把图像切成 patch，每个 patch 当成一个"词"，直接喂给标准 Transformer Encoder**。

之前 CV 是 CNN 的天下，ViT 证明：只要数据够大，纯 Transformer 在图像上也能打过 CNN。

### 3.2 具体做法

1. 把 224×224 的图切成 16×16 的 patch → 共 14×14=196 个 patch
2. 每个 patch (16×16×3=768 维) 通过线性层投影到 d_model
3. 加上 [CLS] token 和位置 embedding（学习的，1D）
4. 喂给标准 Transformer Encoder
5. [CLS] 的输出过 MLP 做分类

```
图像 → patches → linear projection → + position embedding
       → Transformer Encoder → [CLS] → MLP head → class
```

### 3.3 关键发现：数据量决定一切

- 在 ImageNet (1.3M) 上训练：**ViT 不如 ResNet**
- 在 ImageNet-21k (14M) 上：打平
- 在 JFT-300M (300M) 上：**ViT 大幅超越 ResNet**

**为什么？** CNN 有强归纳偏置（局部性、平移不变性），数据少时是优势；ViT 几乎没有偏置，必须靠大数据"学"出这些规律。

**核心 takeaway**：归纳偏置在小数据上是恩赐，在大数据上是枷锁。

### 3.4 与 CNN 的对比

- CNN：layer 浅时只看局部，深层才看全局
- ViT：第 1 层就能看全图（self-attention 全连接）
- 实验发现 ViT 浅层确实学到了类似 CNN 的局部模式，深层关注全局语义

---

## 4. GPT-3

**论文**：Language Models are Few-Shot Learners (Brown et al., NeurIPS 2020)

### 4.1 核心论点

**模型够大时，不需要 fine-tune，只要在 prompt 里给几个例子（few-shot），就能解决新任务**。

这与 BERT 范式形成鲜明对比：
- BERT：每个任务要单独 fine-tune（改参数）
- GPT-3：模型参数完全冻结，只改 prompt（in-context learning）

### 4.2 架构

就是放大版的 GPT-2 (Decoder-only Transformer)：
- 175B 参数（之前最大的模型 17B）
- 96 层，d=12288，96 头
- Context length 2048
- 训练数据 ≈ 300B tokens（CommonCrawl + Books + Wikipedia）

唯一的架构改动：交替使用 dense 和 **sparse attention**（Sparse Transformer）以省算力。

### 4.3 三种使用方式

```
Zero-shot:  Translate English to French: cheese =>
Few-shot:   Translate English to French:
            sea otter => loutre de mer
            cheese =>
Fine-tune:  改模型参数（GPT-3 没用，只对比）
```

### 4.4 关键实验结果

- **模型越大，few-shot 提升越显著**：13B 模型 few-shot 接近 zero-shot，175B 模型 few-shot 远超 zero-shot
- **某些能力突然涌现（emergence）**：比如三位数加法在 13B 还几乎不会，到 175B 突然到 80%+
- 在很多任务上接近甚至超过专门 fine-tune 的 SOTA

### 4.5 In-Context Learning 的未解之谜

模型参数没变，仅靠输入的几个例子就能学会任务，**这不是传统意义的"学习"**。本质机制至今仍是研究热点（meta-learning？induction heads？任务定位？）。

### 4.6 局限与坦诚

论文罕见地有大段讨论局限：
- 长文档生成会失去连贯性
- 不擅长双向语义理解（Decoder-only 的代价）
- 训练成本 ~$4.6M，环境影响大
- 数据偏见、有害内容风险

---

## 5. Scaling Laws

**论文**：Scaling Laws for Neural Language Models (Kaplan et al., 2020, OpenAI)

### 5.1 核心发现

LM 的测试 loss 与三个变量呈**幂律关系**：
- N：参数量（不含 embedding）
- D：训练 token 数
- C：算力（FLOPs）

```
L(N) ≈ (Nc/N)^αN     αN ≈ 0.076
L(D) ≈ (Dc/D)^αD     αD ≈ 0.095
L(C) ≈ (Cc/C)^αC     αC ≈ 0.050
```

在 log-log 图上是直线，跨 7 个数量级都成立。

### 5.2 关键洞察

**1) 模型架构细节几乎不重要**

层数、宽度、头数等怎么配几乎不影响 loss（只要总参数量一样）。**只有 N、D、C 三个量决定性能**。

**2) 大模型样本效率更高**

同样的数据，大模型学到的更多。所以**给定算力预算，应该训练大模型而不是把小模型训练到收敛**。

**3) 算力分配公式**

给定算力 C，最优分配大致是：
```
N_opt ∝ C^0.73
D_opt ∝ C^0.27
```

意思是：**算力增加 10 倍，模型变大 5.4 倍，数据只多 1.9 倍**。

→ 这导致 GPT-3 选择把大部分预算砸在模型规模上。

### 5.3 Chinchilla 的修正（重要补充）

2022 年 DeepMind 的 Chinchilla 论文重新做了实验，得出**更平衡的结论**：

> **N 和 D 应该等比例增长**，即 N_opt ∝ C^0.5，D_opt ∝ C^0.5

按这个新公式，GPT-3 (175B 参数, 300B tokens) 是**严重欠训练**的，应该训 3.7T tokens。

Chinchilla 70B 用 1.4T tokens 训练，性能超过 GPT-3 175B。

**这是 LLaMA 的理论依据**：用更小的模型 + 更多数据，达到更好效果。

### 5.4 影响

Scaling Laws 给了"大力出奇迹"的**理论合法性**，让公司敢砸十亿美金训练大模型，催生了 GPT-3 → ChatGPT → GPT-4 这条路线。

---

## 6. InstructGPT

**论文**：Training Language Models to Follow Instructions with Human Feedback (Ouyang et al., 2022)

### 6.1 解决什么问题

GPT-3 强但难用：
- 不会跟随指令（只会续写）
- 输出可能有害、虚假、偏见
- 对齐问题（alignment）：模型目标（预测下个词）≠ 用户目标（有用、真实、无害）

### 6.2 RLHF 三阶段

**Step 1：SFT (Supervised Fine-Tuning)**

收集 13K 条 (prompt, 人工写的理想回复) 数据，做监督微调。让模型学会"指令-回答"格式。

**Step 2：训练 Reward Model (RM)**

- 同一 prompt 让 SFT 模型生成 K 个回复（K=4-9）
- 标注者把这 K 个回复**排序**（不是打分，排序更可靠）
- 训练一个 6B 的 RM，输入 (prompt, response) 输出标量分数
- Loss：pairwise ranking loss

```
loss = -log(σ(r(x, y_w) - r(x, y_l)))
y_w 是被偏好的回复，y_l 是被拒绝的
```

**Step 3：用 PPO 强化学习优化 SFT 模型**

```
目标 = E[ RM(x, y) - β · KL(π || π_SFT) ] + γ · E_pretrain[log π(x)]
```

- 第一项：最大化 reward
- 第二项：**KL 惩罚**，防止模型偏离 SFT 太远（避免 reward hacking）
- 第三项：混入预训练 loss，防止遗忘通用能力（PPO-ptx）

### 6.3 关键结果

- **1.3B 的 InstructGPT 比 175B 的 GPT-3 更被人喜欢**
- 这是革命性发现：**对齐比规模更重要**
- 真实性（TruthfulQA）↑，有害性 ↓，泛化到训练时没见过的指令也行

### 6.4 RLHF 的本质

把"无法用规则定义的好坏"（语言质量、有用性）**编码进 reward model**。RM 是人类偏好的"代理"，PPO 是优化器。

### 6.5 局限

- 标注成本极高（40 人团队）
- RM 会被 hack（reward model 也是模型，有盲区）
- 文化偏见（标注者大多是英语母语、美国背景）
- 对齐税（alignment tax）：在某些 NLP benchmark 上反而下降

### 6.6 后续发展

- **DPO** (Direct Preference Optimization)：跳过 RM，直接用偏好数据优化策略，简化流程
- **RLAIF** (RL from AI Feedback)：用 AI 代替人类做偏好标注
- **Constitutional AI** (Anthropic)：让模型用一套原则自我批评、自我改进

---

## 7. LLaMA

**论文**：LLaMA: Open and Efficient Foundation Language Models (Touvron et al., Meta, 2023)

### 7.1 核心论点

**用 Chinchilla 思路 + 工程优化，做小而美的开源 LLM**：
- 7B / 13B / 33B / 65B
- 全部用**公开数据**训练（CommonCrawl, C4, GitHub, Wiki, Books, ArXiv, StackExchange）
- 13B 在多数 benchmark 上超过 GPT-3 (175B)

### 7.2 三个关键架构改动（vs 原始 Transformer）

**1) Pre-Normalization + RMSNorm**

- Pre-LN 比 Post-LN 训练更稳定
- RMSNorm 比 LayerNorm 简单：去掉了减均值这一步

```
LayerNorm: y = (x - μ) / σ · γ + β
RMSNorm:   y = x / RMS(x) · γ          其中 RMS(x) = √(mean(x²))
```

更快（少一次均值计算），效果几乎没差。

**2) SwiGLU 激活函数**（替代 ReLU）

```
FFN_SwiGLU(x) = (Swish(xW₁) ⊙ xW₃) W₂
其中 Swish(x) = x · σ(x)
```

注意：SwiGLU 有 3 个权重矩阵（W₁, W₂, W₃），不是 2 个，所以 FFN 中间维度通常缩小到 2/3 × 4d 来保持参数量。

**3) RoPE (Rotary Position Embedding)**

把位置信息**通过旋转矩阵作用在 Q 和 K 上**，而不是加到 embedding 上：

```
对每对维度 (2i, 2i+1)，按位置 m 旋转角度 mθ_i
θ_i = 10000^(-2i/d)
```

**优点**：
- 自然编码相对位置：⟨RoPE(q,m), RoPE(k,n)⟩ 只依赖 m-n
- 可以外推到比训练长度更长的序列（虽然衰减明显）
- 不增加参数

### 7.3 训练数据细节

- 1.4T tokens（接近 Chinchilla 推荐量）
- 数据全部是公开来源，方便复现
- 重点提升数据质量：去重、过滤低质内容

### 7.4 影响

LLaMA + Alpaca/Vicuna 等指令微调版本，**催生了开源 LLM 生态**。LLaMA-2、LLaMA-3、Mistral、Qwen 都沿用了 RMSNorm + RoPE + SwiGLU 这套配方。

---

## 8. CLIP

**论文**：Learning Transferable Visual Models From Natural Language Supervision (Radford et al., 2021)

### 8.1 核心思想

**用 4 亿对 (图, 文) 做对比学习，让图像和文本在同一个 embedding 空间里对齐。**

之前视觉模型靠固定类别的 ImageNet 标签训练，CLIP 用**自然语言描述**作为监督，能理解任意类别。

### 8.2 训练目标：对比学习

每个 batch 有 N 对 (图, 文)：
- N×N 的相似度矩阵
- 对角线（真实配对）拉近，其他拉远
- 对称的 InfoNCE loss（图→文 + 文→图）

```python
# 伪代码
I_e = image_encoder(image)        # [N, d]
T_e = text_encoder(text)          # [N, d]
logits = I_e @ T_e.T * exp(τ)     # [N, N], τ 是温度参数
loss_i = CrossEntropy(logits, labels=arange(N))   # 行方向
loss_t = CrossEntropy(logits.T, labels=arange(N)) # 列方向
loss = (loss_i + loss_t) / 2
```

### 8.3 Zero-shot 分类

不需要 fine-tune，做新数据集分类：

1. 把每个类别名嵌入模板：`"a photo of a {class}"`
2. 文本编码器算出每个类的文本向量
3. 图像编码器算出图像向量
4. 选相似度最高的类作为预测

→ 在 ImageNet 上 zero-shot 准确率 76.2%，**追平了 ResNet-50 的监督学习水平**！

### 8.4 关键发现

- **数据规模和质量比模型架构更关键**（4 亿对 vs ImageNet 的 1.3M）
- **Robustness 极强**：在 ImageNet-Sketch、ImageNet-A 等分布外测试集上远超监督模型
- **Prompt engineering 有效**：`"a photo of a {class}"` 比单独类别名好很多

### 8.5 架构

- 图像编码器：ViT-L/14 或 ResNet
- 文本编码器：12 层 Transformer
- 投影到同一维度（如 512），都做 L2 归一化
- 温度 τ 是可学习参数

### 8.6 局限

- 细粒度任务（分清品种）不如监督模型
- 抽象任务（计数、空间关系）差
- 训练数据中的偏见会被放大
- 不能生成（只能匹配）

### 8.7 影响

CLIP 是**多模态时代的基石**：
- Stable Diffusion 用 CLIP text encoder 做文本条件
- LLaVA 用 CLIP visual encoder 提取图像特征给 LLM
- DALL·E、Imagen 都受 CLIP 启发

---

## 9. LLaVA

**论文**：Visual Instruction Tuning (Liu et al., NeurIPS 2023)

### 9.1 解决什么问题

让 LLM 能"看图说话"。已有的 GPT-4V 是闭源的，LLaVA 想用**最少的资源做一个开源版本**。

### 9.2 架构（极简）

```
图像 → CLIP ViT-L/14 (冻结) → 视觉特征 → 一个线性投影层 W → LLM 输入空间
                                                            ↓
                            文本 token → LLM (Vicuna) → 输出
```

只训练一个线性投影层 W（后来 LLaVA-1.5 升级成 2 层 MLP）+ LLM 微调。
**没有引入复杂的 Q-Former 之类的东西**（区别于 BLIP-2）。

### 9.3 关键创新：用 GPT-4 生成训练数据

**问题**：图文指令数据稀缺。
**解决**：用纯文本的 GPT-4 + COCO 图像的标注（caption + bounding box），生成三类指令数据：

1. **Conversation**：多轮 QA（"图里有几个人？""他们在做什么？"）
2. **Detailed Description**：详细描述图像
3. **Complex Reasoning**：基于图像的推理（"这种情况下应该怎么做？"）

共生成 158K 条样本。

### 9.4 两阶段训练

**Stage 1：Feature Alignment Pre-training**
- 用 558K (图, caption) 数据
- 只训练投影层 W
- 目标：把视觉特征"翻译"到 LLM 的语言空间

**Stage 2：Visual Instruction Tuning**
- 用上述 158K 指令数据
- 训练 W + LLM
- 目标：让模型学会"看图 + 听指令"

### 9.5 结果

- 在 Science QA 上 92.53%（接近 GPT-4 的 82.69%，注意这里指标解读要小心，原文是说 LLaVA + GPT-4 集成超过 GPT-4 单独）
- 用 8 张 A100 训 1 天就能跑出 demo 级模型
- 证明**架构可以很简单，关键是数据质量**

### 9.6 与 BLIP-2 对比

- BLIP-2：用 Q-Former（一个学习的 query 集合，从 ViT 提取信息），架构复杂
- LLaVA：直接线性投影，简单粗暴

LLaVA 证明：**只要 LLM 够强、指令数据够好，模态对接器可以非常简单**。

---

## 10. ReAct

**论文**：ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., ICLR 2023)

### 10.1 核心思想

**让 LLM 交替输出"思考"和"行动"，把推理 (Reasoning) 和行动 (Acting) 协同起来**。

之前两条路线各有缺陷：
- **CoT (Chain-of-Thought)**：只在脑子里推理，没有外部信息，容易幻觉
- **Action-only Agent** (如 WebGPT)：只做动作，没有显式推理，容易迷路

### 10.2 ReAct 格式

```
Thought 1: 我需要找出 X 的出生地
Action 1: Search[X]
Observation 1: X is born in 1980 in ...
Thought 2: 我找到了，是在 Y
Action 2: Finish[Y]
```

每一步：思考 → 行动 → 观察 → 思考 → ...

**关键**：Thought 不是隐式的，是**显式写出来作为输入的一部分**，下一步的决策能看到之前的思考过程。

### 10.3 实验任务

- **HotpotQA / FEVER**：知识密集型问答（需要查 Wikipedia）
- **ALFWorld / WebShop**：交互决策（需要在虚拟环境中行动）

### 10.4 关键发现

1. **Reasoning + Acting 互补**：
   - Thought 帮助分解任务、修正策略、追踪进度
   - Action 提供外部信息，矫正幻觉

2. **比 CoT 更可靠**：CoT 可能编造事实，ReAct 通过 search 验证

3. **比 Action-only 更高效**：思考让 agent 不会盲目尝试

4. **可解释性强**：thought 序列就是模型的推理过程，方便人类调试

### 10.5 局限

- 依赖 prompt 设计（few-shot 例子的质量）
- 长任务下错误会累积
- 工具集有限时表现差

### 10.6 影响

ReAct 是**现代 Agent 框架的雏形**，LangChain、AutoGPT、各类 Agent 工具调用模式都遵循这个 Thought-Action-Observation 循环。

---

## 11. Toolformer

**论文**：Toolformer: Language Models Can Teach Themselves to Use Tools (Schick et al., 2023, Meta)

### 11.1 核心思想

**让 LLM 自己学会什么时候调用工具，自监督，不需要人类标注**。

工具集：Calculator、QA system、Wikipedia search、Translator、Calendar。

### 11.2 自监督数据生成（核心创新）

整个流程是**自动**的，分 4 步：

**1. Sample API Calls**
- 给 LLM 一段文本和 few-shot 例子，让它在文本中**插入候选 API 调用位置**
- 例：`Pittsburgh is also known as [QA(What other name is Pittsburgh known by?)] the Steel City.`

**2. Execute API Calls**
- 真的去调用 API，得到结果（"the Steel City"）

**3. Filter（最关键）**
- 评判标准：**调用 API 是否降低了后续 token 的 perplexity（困惑度）**？
- 如果调用 API + 结果让模型预测后续文本更准 → 保留
- 如果没帮助甚至变差 → 丢弃

数学形式：保留满足 `L(原文) - L(原文+API结果) ≥ τ` 的样本。

**4. Fine-tune**
- 用筛选后的数据微调 LLM
- 学会"在合适位置插入合适 API 调用"

### 11.3 推理时

模型生成时遇到 `[API_NAME(query)]` → 暂停 → 调用 API → 把结果插入 → 继续生成。

### 11.4 结果

- Toolformer (6.7B GPT-J) 在多个任务上**超过 GPT-3 (175B)**
- 工具调用极大提升了数学、事实问答等任务

### 11.5 与 ReAct 的对比

- **ReAct**：prompt-based，靠 few-shot 引导，**不改模型权重**
- **Toolformer**：fine-tune 进模型，**学到工具使用能力**

可以理解成：ReAct 是"教提示词"，Toolformer 是"教肌肉记忆"。

### 11.6 局限

- 工具调用是**单步**的，不能链式调用（不能用前一个工具的结果决定下一个工具）
- 工具集是预定义的，不能动态学新工具
- 自监督的过滤标准是"降 perplexity"，可能漏掉一些有价值但模型已经能预测的调用

---

## 12. DDPM

**论文**：Denoising Diffusion Probabilistic Models (Ho et al., NeurIPS 2020)

### 12.1 核心思想

**把生成分解为 T 步去噪**：从纯噪声出发，逐步去噪还原成图像。

类比：把"画画"拆成"擦掉画上的污渍"，每一步只擦一点点。

### 12.2 两个过程

**Forward Process（前向 / 加噪，固定）**

从干净图像 x₀ 开始，逐步加高斯噪声 T 步（通常 T=1000）：

```
q(x_t | x_{t-1}) = N(x_t; √(1-β_t) x_{t-1}, β_t I)
```

β_t 是噪声调度（从小到大，如 0.0001 → 0.02 线性增长）。

**重要性质**：可以一步采样到任意 t：

```
q(x_t | x_0) = N(x_t; √ᾱ_t x_0, (1-ᾱ_t) I)
其中 α_t = 1-β_t, ᾱ_t = ∏α_s

也就是：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε,  ε ~ N(0, I)
```

→ 训练时不需要真的跑 T 步，直接采样 t 就行。

**Reverse Process（反向 / 去噪，需要学习）**

```
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
```

DDPM 固定 Σ = β_t I，只学均值 μ。

### 12.3 关键参数化技巧：预测噪声而非均值

直接预测均值难学，DDPM 改成**让网络预测前向加进去的噪声 ε**，损失变成超简单的 MSE：

```
L_simple = E_{t, x_0, ε}[ ‖ε - ε_θ(x_t, t)‖² ]
```

**训练算法**：
1. 采样 x_0 ~ 数据分布
2. 采样 t ~ Uniform(1, T)
3. 采样 ε ~ N(0, I)
4. 计算 x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
5. 梯度下降：‖ε - ε_θ(x_t, t)‖²

**采样算法**：
1. x_T ~ N(0, I)
2. for t = T, ..., 1:
   - z ~ N(0, I) (t>1) or 0 (t=1)
   - x_{t-1} = (1/√α_t) (x_t - (β_t/√(1-ᾱ_t)) ε_θ(x_t, t)) + σ_t · z
3. 返回 x_0

### 12.4 网络架构

ε_θ 用 **U-Net**：
- Encoder-Decoder + skip connections
- 时间 t 通过 sinusoidal embedding 注入每一层
- 中间层加 self-attention（特别是 16×16 分辨率）

### 12.5 与其他生成模型对比

- **VAE**：模糊（变分下界宽松）
- **GAN**：训练不稳、模式崩溃
- **Flow**：架构受限（要可逆）
- **Autoregressive**：逐像素，慢
- **Diffusion**：训练稳定 + 高质量 + 显式似然，但**采样慢**（要跑 T 步）

### 12.6 关键问题：采样慢

T=1000 意味着生成一张图要前向 1000 次。后续工作（DDIM, DPM-Solver）把它降到 10-50 步。

### 12.7 与 Score Matching 的联系

DDPM 等价于 Score-based Generative Model（Yang Song）：
- ε_θ(x_t, t) ≈ -√(1-ᾱ_t) · ∇_x log p(x_t)
- 也就是网络在学**数据分布的梯度场（score）**

这给了扩散模型坚实的数学基础。

---

## 13. LDM

**论文**：High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., CVPR 2022) — 即 **Stable Diffusion 的论文**

### 13.1 解决什么问题

DDPM 在像素空间扩散，**算力贵 + 慢**：
- 512×512 RGB 图像 = 786K 维度
- 每步去噪都在这么大的空间里跑

### 13.2 核心思想：在隐空间做扩散

```
图像 x → VAE Encoder E → 隐变量 z (32×32×4) → 扩散过程 → 还原 z' → VAE Decoder D → 图像
```

**两阶段训练**：

**Stage 1**：训练一个 VAE（实际是 VQ-GAN 风格的 autoencoder）
- 把 512×512 压成 64×64 或 32×32 的隐空间
- 用 perceptual loss + adversarial loss，保证 reconstruction 质量

**Stage 2**：在隐空间 z 上训练扩散模型
- z 维度小很多（约 1/48），算力大幅下降
- 同样的 ε-prediction 范式

### 13.3 条件控制：Cross-Attention

在 U-Net 的每一层加 **cross-attention**，让条件信息（文本、图像、布局等）影响去噪过程：

```
Q 来自图像特征
K, V 来自条件 embedding（如 CLIP text encoder 的输出）
```

**这就是文生图的关键**：text 通过 CLIP encoder → cross-attention → 控制 U-Net → 生成对应图像。

### 13.4 Classifier-Free Guidance（CFG）

实际生成时，同时算「有条件」和「无条件」的预测：

```
ε_pred = ε_uncond + w · (ε_cond - ε_uncond)
```

w 是 guidance scale（典型值 7.5）：
- w=1：标准条件生成
- w 越大：越听从条件，但多样性下降

训练时随机 10% 把条件丢掉（用空 prompt），让模型同时学有/无条件版本。

### 13.5 影响

- 算力门槛降到消费级 GPU 也能跑（Stable Diffusion 1.5 需 ~6GB VRAM）
- 开源（CompVis + Stability AI）
- 引爆 AIGC：ControlNet、LoRA、DreamBooth 等微调方法
- 视频扩散、3D 扩散都基于这个框架

---

## 附录 A：核心数学速查

### A.1 Softmax 与温度

```
softmax(x_i) = e^(x_i/T) / Σ_j e^(x_j/T)
```

T 越小 → 分布越尖锐（确定性强）
T 越大 → 分布越平坦（多样性强）

### A.2 KL 散度

```
KL(P || Q) = Σ P(x) log(P(x)/Q(x))
```

非对称：KL(P||Q) ≠ KL(Q||P)
非负：KL ≥ 0，当且仅当 P=Q 时为 0
直觉：用 Q 编码 P 的额外比特数

### A.3 交叉熵

```
H(P, Q) = -Σ P(x) log Q(x) = H(P) + KL(P||Q)
```

分类任务的标准 loss。当 P 是 one-hot 时，简化为 -log Q(true_class)。

### A.4 Cross-Entropy 与 MLE 的等价

最小化交叉熵 ⇔ 最大化数据的似然 ⇔ 最大似然估计 (MLE)

### A.5 重参数化技巧（VAE / DDPM 都用）

要从 N(μ, σ²) 采样并保持可微：

```
z = μ + σ · ε,  ε ~ N(0, 1)
```

把随机性"挤"到 ε 上，μ 和 σ 可以反传梯度。

### A.6 Cosine Similarity

```
cos(u, v) = u·v / (‖u‖ · ‖v‖)
```

CLIP 的图文相似度本质是 cosine（因为做了 L2 归一化）。

### A.7 InfoNCE Loss

对比学习的标准 loss：

```
L = -log [exp(sim(q, k+)/τ) / Σ_i exp(sim(q, k_i)/τ)]
```

把正样本拉近、负样本推远。CLIP 是双向 InfoNCE。

---

## 附录 B：高频概念辨析

### B.1 LayerNorm vs BatchNorm

- **BatchNorm**：跨样本，对每个特征维度归一化。依赖 batch size，推理时用滑动平均。
- **LayerNorm**：单样本内，对所有特征维度归一化。Transformer 用这个，因为序列长度可变、batch 内可能 padding。

### B.2 Pre-LN vs Post-LN

- **Post-LN**（原始 Transformer）：`LN(x + Sublayer(x))`，需要 warmup，训练敏感
- **Pre-LN**（GPT/LLaMA）：`x + Sublayer(LN(x))`，更稳定，可以不用 warmup

### B.3 Encoder-only / Decoder-only / Encoder-Decoder

- **Encoder-only** (BERT)：双向 attention，适合理解任务（分类、NER、QA）
- **Decoder-only** (GPT)：单向 attention（masked），适合生成任务
- **Encoder-Decoder** (原始 Transformer, T5)：适合 seq2seq（翻译、摘要）

现代 LLM 几乎全是 Decoder-only，因为：
1. 生成是核心需求
2. 双向理解能通过 prompt 部分实现
3. 训练数据更好用（一段文本就能训）

### B.4 In-context Learning vs Fine-tuning

- **ICL**：不改参数，靠 prompt 中的例子学习。便宜、灵活，但效果不如 FT
- **FT**：改参数（全量或 LoRA）。效果好，但成本高、易遗忘

### B.5 SFT vs RLHF

- **SFT**：监督学习，模仿"理想答案"。学会格式和基本质量
- **RLHF**：强化学习，从偏好中学习。学会"哪种好哪种更好"，能超越示范

### B.6 RoPE vs Sinusoidal vs Learned PE

- **Sinusoidal**（原始 Transformer）：固定，可外推但效果一般
- **Learned**（BERT, ViT）：可训练 embedding，效果好但不能外推
- **RoPE**（LLaMA）：相对位置 + 旋转，效果最好，可一定外推

### B.7 Top-k / Top-p / Temperature 采样

生成文本时控制随机性：
- **Greedy**：选概率最大的，无多样性
- **Top-k**：从概率前 k 个里采样
- **Top-p (nucleus)**：从累积概率达 p 的最小集合里采样（更自适应）
- **Temperature**：调整 logits 的尖锐度

### B.8 Diffusion vs GAN vs VAE

| 特性 | Diffusion | GAN | VAE |
|------|-----------|-----|-----|
| 训练稳定性 | 好 | 差 | 好 |
| 生成质量 | 极好 | 好 | 一般（模糊） |
| 采样速度 | 慢 | 快 | 快 |
| 显式似然 | 有（变分下界） | 无 | 有 |
| Mode coverage | 好 | 易模式崩溃 | 好 |

---

## 附录 C：自测题

### C.1 Transformer 系列

**Q1**：为什么 Self-Attention 中要除以 √d_k？
> A：QKᵀ 的方差近似 d_k，除以 √d_k 把方差归一回 1，避免 softmax 进入饱和区导致梯度消失。

**Q2**：Multi-Head 比 Single-Head 好在哪？参数量会变多吗？
> A：不同头能关注不同子空间的信息（句法/语义/位置等）。总参数量基本不变，因为每头维度变小（d_model/h）。

**Q3**：BERT 的 [MASK] 策略为什么要 80/10/10 而不是全部 100% 用 [MASK]？
> A：fine-tune 阶段没有 [MASK]，全 100% 会造成 train/test 分布不一致。10% 随机 + 10% 原词让模型不能依赖"看到 [MASK] 才工作"。

**Q4**：ViT 在 ImageNet 上不如 ResNet，为什么？
> A：CNN 有强归纳偏置（局部性、平移不变性），小数据上是优势；ViT 没有这些偏置，需要大数据自己学，所以小数据下不如 CNN。

### C.2 LLM 系列

**Q5**：In-Context Learning 和 Fine-Tuning 的本质区别？
> A：ICL 不改模型参数，仅靠 prompt 中的例子；FT 修改参数。ICL 灵活便宜但效果有限，FT 反之。

**Q6**：Scaling Laws 和 Chinchilla 的核心矛盾是什么？
> A：Kaplan 认为算力增加时模型应该变大更多（N ∝ C^0.73），Chinchilla 认为 N 和 D 应等比例增长（C^0.5）。Chinchilla 实验证明 GPT-3 严重欠训练。

**Q7**：RLHF 三阶段是什么？KL 惩罚的作用？
> A：SFT → RM → PPO。KL 惩罚防止 PPO 让模型偏离 SFT 太远，避免 reward hacking 和能力遗忘。

**Q8**：LLaMA 相比原始 Transformer 改了哪三个关键组件？
> A：Pre-Norm + RMSNorm（归一化）；SwiGLU（激活）；RoPE（位置编码）。

### C.3 多模态 & Agent

**Q9**：CLIP 的对比学习目标是什么？为什么 zero-shot 能行？
> A：让 N×N 相似度矩阵对角线最大、其他最小（双向 InfoNCE）。Zero-shot 利用文本编码器把任意类别名编码成向量，与图像匹配即可。

**Q10**：LLaVA 的"视觉指令微调"两阶段是什么？
> A：Stage 1 只训投影层（feature alignment）；Stage 2 训投影层 + LLM（visual instruction tuning，用 GPT-4 生成的指令数据）。

**Q11**：ReAct 和 Toolformer 的核心区别？
> A：ReAct 靠 prompt（不改模型），Toolformer 通过自监督数据微调进模型。ReAct 是"教提示词"，Toolformer 是"教肌肉记忆"。

**Q12**：Toolformer 的自监督过滤标准是什么？
> A：调用 API 后，是否让后续 token 的 perplexity 降低（≥ 阈值 τ）。降了说明 API 有用，保留；没降则丢弃。

### C.4 生成模型

**Q13**：DDPM 的训练目标是什么？为什么预测噪声而非均值？
> A：训练目标是 MSE 损失 ‖ε - ε_θ(x_t, t)‖²。预测噪声让损失形式简单、训练稳定，且可以直接用 reparameterization。

**Q14**：DDPM 训练时如何避免真的跑 T 步前向？
> A：利用 q(x_t | x_0) 的闭式解，可以从 x_0 一步采样到任意 t：x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε。

**Q15**：Latent Diffusion 解决了 DDPM 的什么问题？
> A：DDPM 在像素空间做扩散，算力开销大。LDM 先用 VAE 压缩到低维隐空间（如 64×64×4），在隐空间扩散，算力降一个数量级。

**Q16**：Classifier-Free Guidance (CFG) 是什么？
> A：训练时随机丢条件（10%），让模型同时学有/无条件版本。推理时用 ε = ε_uncond + w(ε_cond - ε_uncond)，w 控制听从条件的强度。

---

## 附录 D：复习路线建议（2 小时分配）

| 时段 | 内容 | 重点 |
|------|------|------|
| 0-15 min | 全局脉络图 + 12 篇一句话总结 | 建立框架感 |
| 15-45 min | Transformer + BERT + ViT | 打牢底层 |
| 45-75 min | GPT-3 + Scaling Laws + InstructGPT + LLaMA | LLM 主线 |
| 75-95 min | CLIP + LLaVA + ReAct + Toolformer | 应用拓展 |
| 95-110 min | DDPM + LDM | 生成模型 |
| 110-120 min | 附录 C 自测题 | 检验掌握 |

---

## 附录 E：12 篇论文一句话总结（终极速记）

1. **Transformer**：彻底抛弃 RNN/CNN，纯 Attention 做序列建模，开启所有现代模型。
2. **BERT**：双向 Transformer Encoder + MLM，确立"预训练+微调"范式。
3. **ViT**：把图像切 patch 当 token 喂给 Transformer，证明大数据下纯 attention 能打过 CNN。
4. **GPT-3**：175B 参数 + few-shot prompt，证明大模型能"在上下文中学习"，不需 fine-tune。
5. **Scaling Laws**：性能与参数/数据/算力呈幂律关系，给"大力出奇迹"理论依据。
6. **InstructGPT**：SFT + RM + PPO 三阶段 RLHF，让 LLM 跟随指令、对齐人类偏好。
7. **LLaMA**：Pre-Norm/RMSNorm + SwiGLU + RoPE，开源 LLM 工程范本，引爆开源生态。
8. **CLIP**：4 亿图文对的对比学习，让图像和文本对齐到同一空间，zero-shot 视觉分类。
9. **LLaVA**：用 GPT-4 生成视觉指令数据 + 简单线性投影，让 LLM 看懂图。
10. **ReAct**：交替"思考→行动→观察"，把推理和行动结合，是现代 Agent 框架雏形。
11. **Toolformer**：自监督学习 API 调用位置，用 perplexity 降低作为筛选标准。
12. **DDPM**：把生成分解成 T 步去噪，预测噪声 + MSE 损失，扩散模型的奠基作。
13. **LDM/SD**：在 VAE 隐空间做扩散 + cross-attention 注入条件，文生图实用化里程碑。

---

*手册生成时间：2026-04-22*
*覆盖：Phase 1 (3) + Phase 2 (4) + Phase 3 (6) = 13 篇核心论文*
*配套学习计划：study-plan.md*
