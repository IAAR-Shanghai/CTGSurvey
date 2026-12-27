<div align="right"><strong>English</strong> · <a href="./README_zh.md">简体中文</a></div>

<div align="center"><h2>Controllable Text Generation for Large Language Models: A Survey</h2></div>

<p align="center">
    <a href="https://arxiv.org/abs/2408.12599"><img alt="arXiv 2408.12599" src="https://img.shields.io/badge/arXiv-2408.12599-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
    <a href="./CTG_Survey_English.pdf"><img alt="English PDF" src="https://img.shields.io/badge/English-PDF-3273BB?style=flat"></a>
    <a href="./CTG_Survey_Chinese.pdf"><img alt="Chinese PDF" src="https://img.shields.io/badge/Chinese-PDF-168574?style=flat"></a>
    <a href="./latex/"><img alt="LaTeX source" src="https://img.shields.io/badge/LaTeX-24292F?style=flat&amp;logo=github&amp;logoColor=white"></a>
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

<div align="center"><small><sup>*</sup> Equal contribution.</small></div>
<div align="center"><small><sup>†</sup> Correspondence to Zhiyu Li (<a href="mailto:lizy@iaar.ac.cn">lizy@iaar.ac.cn</a>).</small></div>

> 🌟 If you find our survey helpful, please consider starring this repository.

## 📰 News

- **[2026/12/27]** We released the revised [English](./CTG_Survey_English.pdf) and [Chinese](./CTG_Survey_Chinese.pdf) editions and expanded our [paper list](papers/README.md).
- **[2024/08/26]** We updated the [original paper list](papers/sources/readme-paper-list-original.md) on GitHub.
- **[2024/08/23]** Our survey appeared on [arXiv](https://arxiv.org/abs/2408.12599) and [Hugging Face Daily Papers](https://huggingface.co/papers/2408.12599).

## 🔗 Introduction

Welcome to the GitHub repository for our survey paper, *Controllable Text Generation for Large Language Models: A Survey*. Here you can find the paper, its [LaTeX source](latex/), and a collection of related studies organized by the classification framework below.

<div align="center">
    <a href="latex/figures/framework.pdf"><img src="figures/framework.png" alt="Survey Framework" width="70%"></a>
</div>

### 🎯 Demands of Controllable Text Generation

Controllable Text Generation (CTG) must meet two main requirements.

1. **Meeting predefined control conditions.** Generated text should follow requirements such as a given topic, a particular writing style, or a specified length.
2. **Maintaining text quality.** The text should remain fluent, coherent, and useful to the reader.

### 📜 Formal Definition of Controllable Text Generation

We formulate CTG as generating text $X$ under a set of control conditions $C$. The conditional distribution $P(X \mid C)$ captures this task for both autoregressive and diffusion language models. We also discuss how these conditions can guide generation through the model's internal representations.

### 🗂️ Classification of Controllable Text Generation Tasks

We group CTG tasks into two categories according to what users want to control.

1. **Content control** covers the structure, length, and wording of the output, such as following an outline or including a set of keywords.
2. **Attribute control** covers properties such as safety, sentiment, topic, and style. Examples include writing a neutral news report and adapting a story to a particular genre.

### 🔧 Controllable Text Generation Method Classification

We classify CTG methods according to the stage at which they intervene.

1. **Training-stage methods** include model retraining and redesign, fine-tuning, reinforcement learning, and preference optimization.
2. **Inference-stage methods** include prompt engineering, latent space manipulation, and decoding-time intervention.

We compare these methods in terms of control precision, model access requirements, and computational cost. We also examine how they apply to diffusion language models.

### 📊 Evaluation Methods and Applications

1. **Evaluation methods.** We review automatic metrics, human evaluation, and the use of LLMs as judges. We compare benchmarks for single and multiple constraints and discuss how to assess control alongside text quality.
2. **Applications.** We explore how CTG helps writers organize documents, choose vocabulary for language learners, and maintain a consistent persona in dialogue.

### 🚀 Challenges and Future Directions

We discuss how to preserve factual content when changing writing style, satisfy several conditions at once, and reduce the cost of generation. We also examine the reliability of evaluation across tasks and languages and how diffusion models can satisfy global constraints when updating several tokens at once.

## 📚 Paper List

Browse our [categorized paper list](papers/README.md) or download the [BibTeX references](papers/searches/references.bib). The [search record](papers/searches/README.md) describes how we selected studies available by **November 4, 2026**.

<!-- PAPER_INDEX_START -->

### Training Stage

- [Retraining and Model Redesign](papers/training/retraining.md)
- [Fine-Tuning](papers/training/fine-tuning.md)
- [Reinforcement Learning and Preference Optimization](papers/training/reinforcement-learning.md)

### Inference Stage

- [Prompt Engineering](papers/inference/prompt-engineering.md)
- [Latent Space Manipulation](papers/inference/latent-space.md)
- [Decoding-time Intervention](papers/inference/decoding-time.md)

### Evaluation and Surveys

- [Evaluation and Benchmarks](papers/evaluation/README.md)
- [Surveys](papers/surveys.md)

<!-- PAPER_INDEX_END -->
