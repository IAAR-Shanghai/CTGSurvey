<div align="right"><a href="./README.md">English</a> · <strong>简体中文</strong></div>

<div align="center"><h2>面向大语言模型的可控文本生成综述</h2></div>

<p align="center">
    <a href="https://arxiv.org/abs/2408.12599"><img alt="arXiv 2408.12599" src="https://img.shields.io/badge/arXiv-2408.12599-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
    <a href="./CTG_Survey_English.pdf"><img alt="英文论文 PDF" src="https://img.shields.io/badge/English-PDF-3273BB?style=flat"></a>
    <a href="./CTG_Survey_Chinese.pdf"><img alt="中文论文 PDF" src="https://img.shields.io/badge/Chinese-PDF-168574?style=flat"></a>
    <a href="./latex/"><img alt="LaTeX 源码" src="https://img.shields.io/badge/LaTeX-24292F?style=flat&amp;logo=github&amp;logoColor=white"></a>
    <a href="https://huggingface.co/papers/2408.12599"><img alt="Hugging Face Papers" src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-FFD21E?style=flat"></a>
</p>

<div align="center">
    <p>
        <a href="https://scholar.google.com/citations?user=d0E7YlcAAAAJ">Xun Liang</a><sup>1*</sup>,
        <a href="https://scholar.google.com/citations?user=5LrD2HoAAAAJ">Hanyu Wang</a><sup>1*</sup>,
        <a href="https://scholar.google.com/citations?user=EzKQkhwAAAAJ">Yezhaohui Wang</a><sup>2*</sup>,<br>
        <a href="https://ki-seki.github.io/">Shichao Song</a><sup>1</sup>,
        <a href="https://github.com/J1awei-Yang">Jiawei Yang</a><sup>1</sup>,
        <a href="https://github.com/siminniu">Simin Niu</a><sup>1</sup>,
        Jie Hu<sup>3</sup>,
        Dan Liu<sup>3</sup>,
        Shunyu Yao<sup>3</sup>,
        <a href="https://scholar.google.com/citations?user=GOKgLdQAAAAJ">Feiyu Xiong</a><sup>4</sup>,
        <a href="https://www.semanticscholar.org/author/Zhiyu-Li/2268429641">Zhiyu Li</a><sup>4†</sup>
    </p>
    <p>
        <sup>1</sup> <a href="https://en.ruc.edu.cn/">Renmin University of China</a><br>
        <sup>2</sup> Jilin University<br>
        <sup>3</sup> <a href="https://www.chinatelecom.com.cn/">China Telecom Research Institute</a><br>
        <sup>4</sup> MemTensor (Shanghai) Technology Co., Ltd.
    </p>
</div>

<div align="center"><small><sup>*</sup> 同等贡献</small></div>
<div align="center"><small><sup>†</sup> 通讯作者 Zhiyu Li（<a href="mailto:lizy@iaar.ac.cn">lizy@iaar.ac.cn</a>）</small></div>

> 🌟 如果这篇综述对你有所帮助，欢迎为仓库加星。

## 📰 最新动态

- **[2026/12/27]** 更新了[英文版](./CTG_Survey_English.pdf)和[中文版](./CTG_Survey_Chinese.pdf)综述，并扩充了[分类文献目录](papers/README.md)。
- **[2024/08/26]** 在 GitHub 上更新了[早期文献清单](papers/sources/readme-paper-list-original.md)。
- **[2024/08/23]** 综述在 [arXiv](https://arxiv.org/abs/2408.12599) 和 [Hugging Face Daily Papers](https://huggingface.co/papers/2408.12599) 上发布。

## 🔗 综述简介

欢迎访问《面向大语言模型的可控文本生成综述》的 GitHub 仓库。这里收录了中英文论文、[LaTeX 源码](latex/)以及按下图所示框架整理的相关文献。

<div align="center">
    <a href="latex/figures/framework.pdf"><img src="figures/framework.png" alt="可控文本生成综述框架" width="70%"></a>
</div>

### 🎯 可控文本生成的需求

可控文本生成（Controllable Text Generation，CTG）需要同时满足两方面的要求。

1. **遵循控制条件。** 生成的文本应符合指定的主题、写作风格或篇幅等要求。
2. **保持文本质量。** 文本应当流畅、连贯，并能满足读者的实际需要。

### 📜 可控文本生成的定义

给定一组控制条件 $C$，模型需要生成符合这些条件的文本 $X$。条件分布 $P(X \mid C)$ 可以描述自回归模型和扩散语言模型中的这一任务。我们还讨论了控制信号如何通过模型的内部表示影响生成过程。

### 🗂️ 可控文本生成的任务分类

按照用户希望控制的对象，我们将任务分为两类。

1. **内容控制**关注文本的结构、长度和用词，例如按照提纲组织文章，或在文中使用指定的关键词。
2. **属性控制**关注安全性、情感、主题和风格等特征，例如以中立的语气撰写新闻报道，或将故事改写为特定体裁。

### 🔧 可控文本生成的方法分类

按照控制信号介入的阶段，我们将方法分为两类。

1. **训练阶段的方法**包括重新训练与模型架构改造、微调、强化学习与偏好优化。
2. **推理阶段的方法**包括提示工程、潜空间操控和解码时干预。

我们从控制精度、模型访问权限和计算成本等方面比较这些方法，并讨论它们在扩散语言模型中的应用。

### 📊 评估方法与应用

1. **评估方法。** 我们梳理了自动评估、人工评估和大语言模型评判，比较了单项约束和组合约束的评测基准，讨论了如何同时衡量控制效果与文本质量。
2. **应用场景。** 可控文本生成可以帮助作者安排文档结构、为语言学习者选择合适的词汇，或在多轮对话中保持一致的角色设定。

### 🚀 挑战与未来方向

改变文风时如何保留事实信息，同时满足多项要求时如何减少条件之间的干扰，都是实际应用中的难题。我们还讨论了生成成本、跨任务与跨语言评估的可靠性，以及扩散模型同时更新多个词元时如何满足全局约束。

## 📚 文献目录

可浏览[分类文献目录](papers/README.md)或下载[正文参考文献的 BibTeX 文件](papers/searches/references.bib)。文献纳入截止日为 **2026 年 11 月 4 日**，检索与筛选过程见[检索记录](papers/searches/README.md)。

### 训练阶段

- [重新训练与模型架构改造](papers/training/retraining.md)
- [微调](papers/training/fine-tuning.md)
- [强化学习与偏好优化](papers/training/reinforcement-learning.md)

### 推理阶段

- [提示工程](papers/inference/prompt-engineering.md)
- [潜空间操控](papers/inference/latent-space.md)
- [解码时干预](papers/inference/decoding-time.md)

### 评估与综述

- [评估方法与基准](papers/evaluation/README.md)
- [相关综述](papers/surveys.md)
