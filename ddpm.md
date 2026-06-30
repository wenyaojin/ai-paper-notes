# DDPM: Denoising Diffusion Probabilistic Models

## Paper Info

- **Title**: Denoising Diffusion Probabilistic Models
- **Authors**: Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley)
- **Venue**: NeurIPS 2020
- **Year**: 2020
- **arXiv**: 2006.11239

---

## Core Problem

如何在高维空间（如图像）中**直接学习数据分布 $p(x_0)$ 并生成高质量样本**？

之前的主流生成模型各有硬伤：
- **VAE**：图像模糊（后验近似的局限）
- **GAN**：训练不稳定、模式崩溃、没有显式似然
- **Normalizing Flow**：可逆约束限制架构表达力
- **Autoregressive**：采样极慢（逐像素）

DDPM 的思路：**不直接学 $p(x_0)$，而是把生成分解成 $T$ 步去噪**——每步只学一个简单的高斯转移。

---

## Key Contributions

- **首次证明扩散模型能生成高质量图像**（CIFAR-10 FID 3.17，超越同期所有 likelihood-based 模型）
- **提出 $\epsilon$-prediction 参数化**：让网络预测加进去的噪声而非均值，损失简化为 MSE
- **建立扩散模型与 score-based generative models 的等价性**（统一两条独立的研究线）
- **提出 simplified training objective $L_\text{simple}$**：去掉理论权重的简化损失，反而效果更好
- **完整的工程方案**：U-Net + 时间步嵌入 + 线性 $\beta_t$ 调度，成为后续所有扩散模型的模板

---

## Method Overview

## **前向过程 (Forward / Diffusion Process)**

固定的 Markov 链，逐步往数据加高斯噪声，**没有可学参数**。

单步转移（公式 2）：

```
q(x_t | x_{t-1}) = N(x_t; √(1-β_t) · x_{t-1}, β_t · I)
```

- **均值系数 $\sqrt{1-\beta_t}$** 保证 variance-preserving：每步信号+噪声总方差守恒
- $\beta_t$ 是预设的方差调度（线性 $10^{-4} \to 0.02$，$T=1000$）

**核心闭式公式（公式 4）**——任意时刻 $t$ 一步采样：

```
x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε,  ε ~ N(0, I)
```

其中 $\alpha_t := 1-\beta_t$，$\bar{\alpha}_t := \prod_{s=1}^t \alpha_s$。**这是训练效率的关键**：不需要迭代 $t$ 次。

## **反向过程 (Reverse Process)**

可学的 Markov 链，从纯噪声 $x_T \sim N(0, I)$ 出发，一步步去噪生成图像。

```
p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
```

- 方差 $\Sigma_\theta = \sigma_t^2 I$ 固定为常数（$\beta_t$ 或 $\tilde{\beta}_t$，效果近似）
- 均值 $\mu_\theta$ 由神经网络预测

## **关键参数化：预测噪声 $\epsilon$ 而非均值 $\mu$（公式 11）**

```
μ_θ(x_t, t) = (1/√α_t) · (x_t - (β_t/√(1-ᾱ_t)) · ε_θ(x_t, t))
```

让网络 $\epsilon_\theta$ 预测当初加进去的噪声，损失化简为优雅的 MSE（$L_\text{simple}$）：

```
L_simple = E[‖ε - ε_θ(√ᾱ_t · x_0 + √(1-ᾱ_t) · ε, t)‖²]
```

## **训练算法（Algorithm 1）**

1. 取真实样本 $x_0 \sim q(x_0)$
2. 随机时刻 $t \sim \text{Uniform}(1, ..., T)$
3. 随机噪声 $\epsilon \sim N(0, I)$
4. 一步构造 $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$
5. 梯度下降 $\|\epsilon - \epsilon_\theta(x_t, t)\|^2$

## **采样算法（Algorithm 2）**

1. $x_T \sim N(0, I)$
2. 对 $t = T, ..., 1$ 迭代：
   - $x_{t-1} = (1/\sqrt{\alpha_t})(x_t - (\beta_t/\sqrt{1-\bar{\alpha}_t}) \epsilon_\theta(x_t, t)) + \sigma_t z$
3. 返回 $x_0$

**网络架构**：U-Net + sinusoidal 时间步嵌入 + 16×16 分辨率上加 self-attention

---

## Key Results

## **CIFAR-10 无条件生成（核心结果）**

- DDPM (L_simple): **FID 3.17**, IS 9.46 — SOTA
- 击败 StyleGAN2-ADA、改进版 score matching 等同期方法
- 优于所有 likelihood-based 模型（VAE、Flow、PixelCNN）

## **关键消融：$\epsilon$-prediction vs $\tilde{\mu}$-prediction**

- 预测 $\tilde{\mu}_t$ + L (variational bound)：FID 13.22
- 预测 $\epsilon$ + L_simple：**FID 3.17**
- 证明 $\epsilon$ 参数化 + 简化损失的工程选择是论文成功的关键

## **LSUN 256×256 高分辨率生成**

- LSUN Church：FID 7.89
- LSUN Bedroom：FID 4.90
- 当时 likelihood-based 模型在高分辨率上罕见的成功

## **反直觉发现**

- 去掉 $L$ 中的理论权重（变成 $L_\text{simple}$）反而效果更好
- 暗示低 SNR（高 $t$）的样本对感知质量更重要

---

## Strengths & Weaknesses

## **Strengths**

- **训练极其稳定**：纯 MSE 损失，不像 GAN 需要平衡两个网络
- **理论优美**：变分下界 + 高斯共轭 + 重参数化的完美结合
- **样本质量高且多样**：不会模式崩溃
- **统一两个研究方向**：扩散模型 ↔ score-based models
- **架构简洁**：算法只有 6 行伪代码

## **Weaknesses**

- **采样极慢**：需要迭代 $T=1000$ 次反向过程，比 GAN 慢 2-3 个数量级
- **似然不竞争**：log-likelihood 不如纯 likelihood-based 模型
- **像素空间训练昂贵**：直接在 256×256 像素空间扩散计算量巨大（后续 LDM 解决）
- **缺乏可控性**：无条件生成，没有内置的条件控制机制（后续 Classifier Guidance / CFG 解决）
- **理论与实践的 gap**：$L_\text{simple}$ 效果好但失去了精确似然解释

---

## Connections

## **理论根源**

- **Sohl-Dickstein 2015** "Deep Unsupervised Learning using Nonequilibrium Thermodynamics" — 扩散模型的祖师爷，DDPM 是其工程化突破
- **VAE** (Kingma & Welling 2013) — DDPM 可视为 $T$ 层固定编码器的深度 VAE
- **Score Matching** (Hyvärinen 2005) + **NCSN** (Song & Ermon 2019) — §3.2 证明了 $\epsilon$-prediction 等价于 denoising score matching

## **直接后续（必读）**

- **DDIM** (Song et al. 2021) — 确定性采样，加速 10-50×
- **Improved DDPM** (Nichol & Dhariwal 2021) — cosine schedule + 学习方差
- **Score SDE** (Song et al. 2021, ICLR best paper) — 把 DDPM 推广到连续时间 SDE 框架，统一离散扩散与 score-based 方法

## **应用突破**

- **Classifier-Free Guidance** (Ho & Salimans 2022) — 现代条件生成基础
- **Latent Diffusion / Stable Diffusion** (Rombach et al. 2022) — 在 VAE latent 空间扩散，解决高分辨率成本问题
- **DiT** (Peebles & Xie 2023) — Transformer 替代 U-Net，Sora 架构基础
- **GLIDE / DALL-E 2 / Imagen** — 文生图浪潮的技术基石

## **与本人学过论文的联系**

- 与 **Transformer** 共享：positional encoding（时间步嵌入）、self-attention 模块
- 与 **VAE 思想**：变分推断、ELBO、重参数化技巧
- 与 **GPT 风格自回归**：§4.3 论文指出扩散模型是"广义自回归解码"

---

## Key Takeaways

1. **化整为零是核心思想**：直接学 $p(x_0)$ 不可能，分解成 $T$ 步简单高斯转移就可解 — 用采样慢换取训练稳定 + 高样本质量
2. **闭式前向公式 (Eq. 4) 是训练效率的命门**：$x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$，让单次训练只需一次加噪+一次网络推理
3. **$\epsilon$-prediction 是工程精华**：数学等价于预测均值/$x_0$，但训练目标尺度稳定（始终是单位高斯），实践效果远好
4. **扩散模型 = 多步 denoising score matching**：建立了与 Langevin dynamics 的桥梁，统一两个研究分支
5. **Variance-Preserving 设计**：$\sqrt{1-\beta_t}$ 系数保证总方差守恒，是 $x_T \to N(0,I)$ 的根本保证

---

## Open Questions

1. **采样加速的极限在哪？** DDIM 把 $T$ 从 1000 降到 50，Consistency Models 降到 1-4 步——一步生成的本质障碍是什么？
2. **离散数据怎么扩散？** DDPM 假设连续高斯噪声，但文本是离散的。Discrete Diffusion / D3PM 等工作是否真的走通？相比自回归 LLM 的优势是什么？
3. **扩散模型和 LLM 能融合吗？** 当前文本生成由自回归主导，图像由扩散主导。能否构造统一架构（如 Diffusion-LM、连续 latent token）？
4. **理论 vs 实践的 gap**：$L_\text{simple}$ 不是 ELBO 但效果更好——背后的真正损失函数是什么？是否有更原则化的解释？
5. **采样方差 $\sigma_t$ 的最优选择**：论文说 $\beta_t$ 和 $\tilde{\beta}_t$ 效果近似，Improved DDPM 让网络学习方差有提升——是否还有更好的参数化？
6. **扩散模型的可解释性**：每个时刻 $t$ 在做什么语义层次的生成（粗结构 vs 细节）？能否精确控制？这是 ControlNet/SDEdit 类工作的理论基础

---

## 个人学习反思

- **最难理解的点**：Section 3.2 与 score matching 的等价性——需要 score-based 模型的前置知识
- **最有启发的设计**：$\epsilon$-prediction 的参数化选择，体现了"理论等价、实践不等价"的工程美学
- **下一步要补**：
  - 手推 ELBO（公式 3 → 5）+ 后验 (公式 6, 7) 的贝叶斯推导
  - 用 lucidrains 的 denoising-diffusion-pytorch 跑一遍 MNIST/CIFAR
  - 顺序读：DDIM → Improved DDPM → Score SDE → CFG → Latent Diffusion
