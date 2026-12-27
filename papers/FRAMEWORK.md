# 与 CSUR 送审稿的分类对应

[返回文献目录](README.md)

本次增补对照用户提供的 `CTG_Survey__CSUR_/main.tex` 第 2 至 7 节，保留“控制任务 × 干预位置”的组织方式。文献仍按原稿的六类方法维护；扩散语言模型作为模型家族，通过 `diffusion` 标签表达。

## 任务范围

内容控制覆盖结构、格式、长度和词汇等可指定的输出要求；属性控制覆盖安全、情感、风格、主题及个性化等要求。纳入方法需要说明控制条件是什么、如何介入生成，以及如何评估条件遵循或文本质量。一般条件生成、单纯提升推理正确率、只做表征探测的论文，需要进一步核对其生成控制证据。

原稿把 Content/Attribute 与 Hard/Soft 并列使用。后续修稿宜将“控制对象”和“约束严格程度”分别说明：主题或风格也可能有严格判定规则，内容约束也可能仅被近似满足。目录用任务与机制标签保留这些区别。

## 扩散方法的归类依据

- **重新训练**：控制条件进入模型训练目标或条件去噪架构。例如 [RegDiff](https://arxiv.org/abs/2510.06386) 的训练期属性正则，以及[知识引导扩散](https://doi.org/10.1016/j.isci.2026.115946)的情感、主题条件融合与约束损失。
- **微调与适配**：在预训练语言模型上学习控制模块或任务适配。例如 [DiffLM](https://aclanthology.org/2025.findings-acl.1061/) 的潜变量注入模块，用于目标结构化文本数据合成。其下游效用指标不能直接替代严格的约束满足率。
- **强化学习与偏好优化**：通过控制反馈学习生成策略或控制器。例如 [AnchorDLM](https://arxiv.org/abs/2610.15097)训练锚点生成器，再用锚点引导冻结的扩散模型。目录同时标注其推理期模板条件化机制。
- **提示工程**：把控制信息作为文本提示、输出模板或分布于目标序列的结构锚点。例如 [Prompt Guided Diffusion](https://aclanthology.org/2025.wnut-1.9/)、[S3](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6d716f78d14affd43a5ad5911599ef8e-Abstract-Conference.html)与 [Template Infilling](https://aclanthology.org/2026.acl-long.284/)。扩散提示可以位于输出的中间或末尾，无需限定为自回归前缀。
- **隐空间操控**：控制发生在连续隐变量、表示或去噪轨迹。例如 [Diffusion-LM](https://papers.nips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract-Conference.html)、[DGLM](https://aclanthology.org/2024.findings-acl.887/)、[ParaGuide](https://ojs.aaai.org/index.php/AAAI/article/view/29780)与 [EdiText](https://aclanthology.org/2025.acl-long.1111/)。EdiText 的目标属性模型需要训练，编辑强度则通过推理期隐变量操作调节，两种机制分别记录。
- **解码时干预**：修改输出分布、候选空间或受约束采样过程。例如 [SSD-LM](https://aclanthology.org/2023.acl-long.647/)对词汇 logits 的分类器梯度引导，以及[上下文无关文法约束采样](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a1622fc2f8e37ea5fc696d1c13861c36-Abstract-Conference.html)、[有限自动机约束](https://arxiv.org/abs/2607.07026)和 [DConstrain](https://arxiv.org/abs/2610.30920)。SSD-LM 的梯度作用于词汇分布，因此与编辑隐藏表示的 Diffusion-LM 分开归类。

混合方法保留一个主要类别，并用标签和备注说明其余机制。归入推理阶段不表示准备过程无需训练；例如属性分类器、控制向量或条件扩散模型可以预先学习。偏好优化沿用原稿第 5.3 节纳入 TDPO 的组织方式，与反馈控制放在一起维护；这不表示 DPO 等离线偏好目标本身使用在线强化学习。

## 正文表述需要同步的地方

第 2 节的条件生成目标 `P(X | C)` 可继续作为共同定义；自回归逐 token 乘积分解应限定其适用模型。扩散模型需要另述噪声或掩码状态、迭代去噪，以及控制条件介入各步的方式。模型家族与控制方法是两个维度，纳入扩散研究无需增加第七类控制方法。

第 6 节的“解码时干预”可覆盖整个采样过程，并明确自回归下的逐 token 操作与扩散下的多位置联合更新。对并行更新，逐位置合法不自动意味着整段满足全局语法，需要按具体方法的约束处理机制讨论。

第 7 节继续区分控制遵循和文本质量；扩散方法还可比较去噪步数、延迟、吞吐、约束满足率及编辑后内容保持。直接研究结构可靠性的[扩散评估论文](https://aclanthology.org/2026.acl-srw.61/)归入评估目录。LLM-as-a-judge、元评估和相关综述也分别作为评价依据维护。

以上是目录分类与后续修稿的对应记录；本轮更新未改写 LaTeX 正文。
