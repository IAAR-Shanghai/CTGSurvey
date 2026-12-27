# 文献目录与综述的分类对应

[返回文献目录](README.md)

目录沿用[综述](../CTG_Survey_Chinese.pdf)第 2 至 7 节的分类框架。任务描述要控制的文本特征，方法按控制信号介入的位置分类。扩散语言模型用 `diffusion` 标签标记。

## 任务范围

内容控制覆盖结构、格式、长度和词汇等可指定的输出要求；属性控制覆盖安全、情感、风格、主题及个性化等要求。纳入方法需要说明控制条件是什么、如何介入生成，以及如何评估条件遵循或文本质量。一般条件生成、单纯提升推理正确率、只做表征探测的论文，需要进一步核对其生成控制证据。

内容与属性描述控制对象，硬约束与软约束描述要求的严格程度。例如，文本长度可以有明确上限，也可以只要求尽量简短。

## 扩散方法的归类依据

- **重新训练与模型架构改造**：控制条件进入模型训练目标或条件去噪架构。例如 [RegDiff](https://arxiv.org/abs/2510.06386) 的训练期属性正则，[DiffLM](https://aclanthology.org/2025.findings-acl.1061/) 的潜变量生成与注入架构，以及[知识引导扩散](https://doi.org/10.1016/j.isci.2026.115946)的情感、主题条件融合与约束损失。
- **微调与适配** 通过更新已有模型的部分参数或附加模块来学习控制要求。混合方法可以同时涉及架构改造和微调。例如，DiffLM 还训练了一个向指令模型注入潜变量的模块。
- **强化学习与偏好优化**：通过控制反馈学习生成策略或控制器。例如 [AnchorDLM](https://arxiv.org/abs/2610.15097)训练锚点生成器，再用锚点引导冻结的扩散模型。目录同时标注其推理期模板条件化机制。
- **提示工程**：把控制信息作为文本提示、输出模板或分布于目标序列的结构锚点。例如 [Prompt Guided Diffusion](https://aclanthology.org/2025.wnut-1.9/)、[S3](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6d716f78d14affd43a5ad5911599ef8e-Abstract-Conference.html)与 [Template Infilling](https://aclanthology.org/2026.acl-long.284/)。扩散提示可以位于输出的中间或末尾，无需限定为自回归前缀。
- **隐空间操控**：控制发生在连续隐变量、表示或去噪轨迹。例如 [Diffusion-LM](https://papers.nips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract-Conference.html)、[DGLM](https://aclanthology.org/2024.findings-acl.887/)、[ParaGuide](https://ojs.aaai.org/index.php/AAAI/article/view/29780)与 [EdiText](https://aclanthology.org/2025.acl-long.1111/)。EdiText 的目标属性模型需要训练，编辑强度则通过推理期隐变量操作调节，两种机制分别记录。
- **解码时干预**：修改输出分布、候选空间或受约束采样过程。例如 [SSD-LM](https://aclanthology.org/2023.acl-long.647/)对词汇 logits 的分类器梯度引导，以及[上下文无关文法约束采样](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a1622fc2f8e37ea5fc696d1c13861c36-Abstract-Conference.html)、[有限自动机约束](https://arxiv.org/abs/2607.07026)和 [DConstrain](https://arxiv.org/abs/2610.30920)。SSD-LM 的梯度作用于词汇分布，因此与编辑隐藏表示的 Diffusion-LM 分开归类。

混合方法按主要机制归入一个类别，其他机制用标签和备注说明。推理阶段使用的分类器、控制向量或条件扩散模型可以预先训练。第 5.3 节将强化学习与偏好优化并列讨论，涵盖在线奖励和离线偏好信号。

## 推理阶段的分类边界

判定方法类别时，先看控制器直接改变的对象。PPLM 在生成过程中用属性梯度调整注意力缓存中的键和值，归入潜空间操控。FUDGE 则根据候选词对后续属性的影响调整词元分数，归入解码时干预。两者的运行时机相近，干预位置不同。

对于扩散模型，控制可以发生在多个去噪步骤。比较方法时应同时考虑更新位置、去噪步数、生成延迟和约束满足率。单个位置的词元均合法，整段文本仍可能违反全局语法。[扩散模型结构可靠性评估](https://aclanthology.org/2026.acl-srw.61/)归入评估目录。
