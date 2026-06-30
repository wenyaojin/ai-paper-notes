# Self-Evolving Agents 领域综述

> **目的**：在精读具体论文前，先建立对该领域的 high-level 认知 — 知道有哪些子方向、代表工作、核心问题、流派之争。
> **创建日期**：2026-05-15
> **状态**：综述笔记（非论文精读），后续会持续更新

---

# 一、什么是 Self-Evolving Agents

## 核心定义

**Self-Evolving Agents** 是一类能够**通过与环境/任务的交互，自主改进自身能力**的智能体系统。"改进"可以发生在多个层面：

- **Prompt 层**：优化系统提示、few-shot 示例
- **Memory 层**：积累经验、提炼知识
- **Skill 层**：学习新工具、组合新技能
- **Workflow 层**：改进任务分解和执行流程
- **Weight 层**：通过自生成数据微调模型参数
- **Architecture 层**：自动设计 agent 系统结构

## 与相关概念的边界

| 概念 | 区别 |
|------|------|
| **Continual Learning** | 偏 ML 视角，关注权重更新避免遗忘；self-evolving 更偏 agent 视角，包含 prompt/memory/skill 等 |
| **Meta-Learning** | "学会如何学习"，更偏理论；self-evolving 更应用导向、闭环驱动 |
| **AutoML / NAS** | 自动设计模型结构；self-evolving 自动设计 agent 系统 |
| **RLHF** | 用人类反馈训练；self-evolving 更强调 AI 自身反馈（RLAIF / self-rewarding）|

**关键差异**：Self-evolving 强调 **闭环**（agent 在使用中持续变好）和 **自主性**（不依赖人工标注/设计）。

---

# 二、Taxonomy（分类法）

我把这个领域按"**进化在哪一层发生**"分成 6 大流派：

## 流派 A：Reflection-based（反思驱动）

**核心思想**：agent 完成任务后，对结果进行语言反思，下次任务参考反思内容。

- **代表工作**：Reflexion (NeurIPS 2023)、Self-Refine (NeurIPS 2023)
- **进化层**：Memory / Prompt
- **优点**：无需训练，即插即用
- **缺点**：依赖 LLM 自己判断对错，容易自欺；上下文窗口限制
- **关键问题**：reflection 的质量如何保证？

## 流派 B：Self-Taught Reasoning（自我教学推理）

**核心思想**：让模型生成推理过程，筛选出正确的，用来微调自己 → bootstrap 循环。

- **代表工作**：STaR (NeurIPS 2022)、Quiet-STaR (2024)、rStar-Math (2025)
- **进化层**：Weight（真的改模型参数）
- **优点**：能突破 base model 的能力上限
- **缺点**：需要可验证的 reward signal（如数学题答案）
- **关键问题**：能扩展到没有 ground truth 的开放任务吗？

## 流派 C：Skill Library（技能库积累）

**核心思想**：agent 把学到的技能（代码/workflow）存入可检索的库，遇到新任务时调用。

- **代表工作**：Voyager (NVIDIA 2023)、Generative Agents (Stanford 2023)、Agent Workflow Memory (2024)
- **进化层**：Skill / Memory
- **优点**：可解释、技能可组合
- **缺点**：技能的抽象层次难定；检索质量决定上限
- **关键问题**：如何避免技能库膨胀和冗余？

## 流派 D：Automated Agent Design（自动 agent 设计）

**核心思想**：用 meta-agent / 搜索算法自动设计 agent 架构、prompt、workflow。

- **代表工作**：PromptBreeder (DeepMind 2023)、ADAS (2024)、AFlow (ICLR 2025)
- **进化层**：Architecture / Workflow
- **优点**：跳出人工设计的局部最优
- **缺点**：搜索空间巨大；评估成本高
- **关键问题**：搜索出的 agent 是否真的泛化？

## 流派 E：Self-Play & RL-based Evolution

**核心思想**：借鉴 AlphaGo 思想，让模型自己跟自己对弈/对抗来提升。

- **代表工作**：SPIN (ICML 2024)、Self-Rewarding LLMs (Meta 2024)、Constitutional AI (Anthropic)
- **进化层**：Weight
- **优点**：理论清晰（博弈均衡）；可持续改进
- **缺点**：需要明确的 game / reward 定义；reward hacking 风险
- **关键问题**：开放任务上的 self-play 怎么定义"赢"？

## 流派 F：Code/Tool-based Evolution

**核心思想**：agent 在与代码/工具的真实交互中改进（特别适合软件工程领域）。

- **代表工作**：SWE-agent (Princeton 2024)、Toolformer (Meta 2023)、OpenDevin
- **进化层**：Tool / Skill
- **优点**：reward 信号明确（测试通过/编译成功）；与你的工程背景最契合
- **缺点**：领域特定，泛化到其他任务待研究
- **关键问题**：工程任务的成功能否反哺通用推理能力？

---

# 三、领域演进时间线

理解一个方向，时间线很重要 — 知道哪些是"老"的奠基作，哪些是当前 SOTA。

- **2022 上半年**：STaR (NeurIPS 2022) — 自教学推理的开山作
- **2022 底**：Constitutional AI (Anthropic) — RLAIF 范式确立
- **2023 春**：Reflexion、Self-Refine、Toolformer — 反思和工具使用并起
- **2023 夏**：Voyager、Generative Agents — skill/memory 范式爆发
- **2023 底**：Tree of Thoughts、PromptBreeder — 搜索 + 进化思想引入
- **2024 春**：Self-Rewarding LLMs、SPIN、Quiet-STaR — self-play / 自奖励路线成型
- **2024 夏-秋**：ADAS、SWE-agent、AFlow — 自动化 agent 设计成为热点
- **2025 初**：rStar-Math — 小模型通过 self-evolution 达 o1 水平，验证范式威力
- **2025 进行时**：可能的方向 — 多 agent co-evolution、长期记忆架构、agent OS

---

# 四、核心 Open Problems（PhD 课题候选）

这是综述最重要的部分 — 这些问题决定了你 PhD 期间能做什么。

## 问题 1：Plateau（性能饱和）

**现象**：几乎所有 self-evolving 方法在 3-5 轮迭代后性能就停滞。

**为什么重要**：如果不能突破 plateau，self-evolving 永远只是"找回 base model 的潜力"，而不是真正进化。

**可能切入角度**：
- 理论分析：是 base model capability 的硬上限，还是搜索效率的问题？
- 实验设计：什么样的任务/反馈能突破 plateau？
- 方法创新：引入外部信息源（搜索、工具、其他 agent）打破封闭循环

## 问题 2：Catastrophic Forgetting（灾难性遗忘）

**现象**：进化新能力时，旧能力可能退化。

**特别相关**：Track B/E（涉及微调权重的方法）

**可能切入角度**：
- 借鉴 continual learning 的方法（EWC、replay buffer）
- 模块化设计：新能力以 adapter / LoRA 形式叠加
- Skill library 路线天然规避此问题（不改权重）

## 问题 3：Reward Hacking（奖励黑客）

**现象**：self-rewarding 时模型学会"骗自己"，给烂答案打高分。

**为什么棘手**：评估者 = 被评估者，存在根本性循环。

**可能切入角度**：
- 引入多样化的 verifier（ensemble）
- 用客观信号（代码执行、数学验证）替代主观打分
- 对抗式评估（adversarial verifier）

## 问题 4：Generalization（泛化）

**现象**：在 task A 上 evolve 出的能力，迁移到 task B 时可能失效。

**为什么重要**：决定了 self-evolving 是"刷分工具"还是"通用智能路径"。

**可能切入角度**：
- 设计 cross-domain evolution benchmark
- 研究什么样的"进化"是 task-agnostic 的
- 多任务联合 evolution

## 问题 5：Interpretability（可解释性）

**现象**：agent 进化了，但我们不知道它学到了什么。

**为什么重要**：safety、debug、信任都依赖可解释性。

**可能切入角度**：
- Skill library 路线天然可解释（vs. weight evolution 的黑盒）
- 进化路径可视化
- Behavioral evaluation：进化前后 agent 在哪些维度变了？

## 问题 6：Multi-Agent Co-Evolution（多智能体共同进化）

**现象**：单 agent 进化易陷入局部最优；多 agent 互相推动可能突破。

**为什么 promising**：AlphaStar、AlphaGo 都验证了 population-based 的威力。

**可能切入角度**：
- 在 LLM agent 上复刻 population-based training
- 多 agent 角色专精化
- 协作 vs 对抗的不同进化路径

## 问题 7：Evaluation Methodology（评估方法学）

**现象**：现有 benchmark 容易被"过拟合刷分"，无法真正衡量"进化"。

**为什么重要**：没有好的 benchmark，整个领域无法判断进步。

**可能切入角度**：
- 设计 contamination-free 的动态 benchmark
- 衡量 agent 的"meta-ability"（学习速度、迁移能力）
- 长期 deployment-based 评估

---

# 五、强势研究组与代表 PI

## 学术界（活跃研究组）

- **Princeton NLP** — Karthik Narasimhan（SWE-agent、Tree of Thoughts 第一作者所在组）
- **Stanford NLP** — Christopher Manning、Diyi Yang、Percy Liang、Tatsu Hashimoto
- **CMU LTI** — Graham Neubig（code agents 大牛）、Daniel Fried
- **Berkeley BAIR** — Sergey Levine（RL + agents）、Dan Klein、Pieter Abbeel
- **MIT CSAIL** — Yoon Kim、Jacob Andreas、Pulkit Agrawal（embodied agents）
- **NYU** — He He、Tal Linzen、Kyunghyun Cho
- **UW** — Hannaneh Hajishirzi、Yejin Choi (现已转 Stanford)
- **UIUC** — Heng Ji、Jiawei Han
- **Georgia Tech** — Diyi Yang (现已转 Stanford)、Mark Riedl

## 工业界 Research

- **Anthropic** — Constitutional AI、agent safety 方向
- **DeepMind** — PromptBreeder、AlphaCode 系列
- **Meta FAIR** — Self-Rewarding LLMs、Toolformer
- **Microsoft Research** — rStar-Math、AutoGen 团队
- **NVIDIA** — Voyager 团队（Jim Fan 等）

## 中国 / 亚洲

- **清华** — 唐杰组（CogAgent）、刘知远组
- **北大** — 方卓涵
- **港中文 / HKUST** — 多 agent 方向活跃
- **新国立 NUS** — Bryan Hooi 等

---

# 六、必读资源（论文之外）

## 高质量综述博客
- **Lilian Weng**: ["LLM Powered Autonomous Agents"](https://lilianweng.github.io/posts/2023-06-23-agent/) — agent 综述天花板
- **Lilian Weng**: ["Reward Hacking in RL"](https://lilianweng.github.io/) — self-rewarding 必看
- **Chip Huyen**: 关于 agent 部署的实战博客

## GitHub 资源库
- `Awesome-LLM-Agents` — 最全 agent 论文列表
- `Awesome-Self-Evolving-Agents` — 该方向专门的 awesome list（如有）
- `OpenDevin` / `SWE-agent` 代码 — 工程实现参考

## 学术会议（按重要性）
- **顶会**：NeurIPS, ICML, ICLR — 方法创新
- **NLP 顶会**：ACL, EMNLP, NAACL — agent + LLM 方向
- **新会议**：**COLM**（Conference on Language Modeling，新创立但聚焦 LLM）
- **Workshop**：NeurIPS Foundation Models for Decision Making、ICLR Agent Workshop

---

# 七、High-Level 思考框架

读完 Phase 4 论文后，你应该能回答这些问题：

1. **如果给你一个新任务，你会用流派 A-F 中的哪一个？为什么？**
2. **这 6 大流派最可能融合成什么样的统一框架？**
3. **目前最被忽视的 open problem 是哪个？为什么没人做？**
4. **5 年后 self-evolving agents 会发展成什么样？AGI 路径上扮演什么角色？**
5. **你自己最想攻克哪个问题？为什么觉得自己能做出贡献？**

第 5 个问题就是你的 **Research Statement** 雏形。

---

# 八、下一步行动

按照新的学习计划（study-plan.md）：

1. **Phase 3 收尾**：CoT + ToT（为 Phase 4 推理类论文打基础）
2. **Phase 4 启动**：从 Reflexion / STaR / Voyager 三块基石开始
3. 每读完一篇论文，回到本综述更新 — 这是一份**活文档**

---

*本综述是 high-level 概览，论文细节需要在精读时建立。*
*随着阅读推进，本文档的"open problems"和"taxonomy"部分会持续修订。*
