<h1 align="center">Controllable Text Generation for Large Language Models: A Survey</h1>
<p align="center"><strong>面向大语言模型的可控文本生成综述</strong></p>

<p align="center">
  <a href="CTG_Survey_English.pdf"><strong>English PDF</strong></a> ·
  <a href="CTG_Survey_Chinese.pdf"><strong>中文 PDF</strong></a> ·
  <a href="latex/">LaTeX</a> ·
  <a href="papers/">Paper list</a> ·
  <a href="papers/searches/references.bib">BibTeX</a> ·
  <a href="https://arxiv.org/abs/2408.12599">arXiv</a> ·
  <a href="https://huggingface.co/papers/2408.12599">Hugging Face</a>
</p>

<div align="center">
    <p>
        <a href="https://scholar.google.com/citations?user=d0E7YlcAAAAJ">Xun Liang</a><sup>1*</sup>,
        <a href="https://scholar.google.com/citations?user=5LrD2HoAAAAJ">Hanyu Wang</a><sup>1*</sup>,
        <a href="https://scholar.google.com/citations?user=EzKQkhwAAAAJ">Yezhaohui Wang</a><sup>2*</sup>, <br>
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
        <sup>1</sup> <a href="https://en.ruc.edu.cn/">Renmin University of China</a> ·
        <sup>2</sup> Jilin University<br>
        <sup>3</sup> <a href="https://www.chinatelecom.com.cn/">China Telecom Research Institute</a> ·
        <sup>4</sup> MemTensor (Shanghai) Technology Co., Ltd.
    </p>
    <p><sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author <a href="mailto:lizy@iaar.ac.cn">Zhiyu Li</a></p>
</div>

## Overview · 综述简介

A summary can meet a word limit and still omit a key fact. How should a language model follow a control condition while preserving the quality of its response? The survey distinguishes **content control** over structure, length, and wording from **attribute control** over properties such as style, sentiment, and safety. It compares training and inference methods by where they intervene, then examines how benchmarks, human readers, and language models assess the results.

一篇摘要即使符合字数限制，也可能遗漏关键事实。怎样让模型在满足控制条件的同时保留文本质量？本文从结构、长度、用词等**内容控制**任务和风格、情感、安全性等**属性控制**任务出发，按控制信号在训练和推理阶段的介入位置比较方法，并讨论如何结合基准、人工评测和大模型评判来衡量控制效果。

<p align="center">
  <a href="latex/figures/framework.pdf"><img src="figures/framework.png" alt="Survey outline showing control tasks, training and inference methods, evaluation, applications and research directions" width="720"></a>
</p>

## Literature · 文献目录

The [reading catalog](papers/README.md) groups studies by their main contribution. The [manuscript bibliography](papers/searches/references.bib) includes all cited works with full author lists. The [search record](papers/searches/README.md) documents the November 4, 2026 cutoff, screening decisions, and source checks.

[阅读目录](papers/README.md)按主要贡献分类，收录范围与[正文参考文献](papers/searches/references.bib)有所不同。文献纳入截止日为 2026 年 11 月 4 日，详见[检索记录](papers/searches/README.md)和[分类说明](papers/FRAMEWORK.md)。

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

## Build · 编译

Run the following commands from the repository root with GNU Make and a full TeX Live installation. The English edition uses pdfLaTeX, the Chinese edition uses XeLaTeX with xeCJK and Fandol fonts, and both use BibTeX.

在仓库根目录运行以下命令即可编译[英文稿](latex/main.tex)和[中文稿](latex/chinese/main-zh.tex)。生成的 PDF 位于仓库根目录，编译中间文件保存在 `latex/build/`。

```sh
make -C latex
```

Use `make -C latex en` or `make -C latex zh` to build a single edition. 只编译一版时可指定 `en` 或 `zh`。

To update the literature pages, edit [catalog.csv](papers/catalog.csv) and regenerate the index. 修改文献目录后，运行以下命令更新并检查索引。

```sh
python3 papers/build_index.py
python3 papers/build_index.py --check
```
