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

The survey covers work available by **November 4, 2026**. The list below includes all cited works and further reading. Entries show up to three authors and one institution where available. The [full catalog](papers/catalog.csv) includes author lists, affiliations, and sources.

[Browse by category](papers/README.md) · [Manuscript BibTeX](papers/searches/references.bib) · [Search record](papers/searches/README.md)

<!-- PAPER_INDEX_START -->

[Training Stage](#training-stage) · [Inference Stage](#inference-stage) · [Evaluation](#evaluation) · [Surveys](#surveys) · [Background](#background)

### Training Stage

#### Retraining and Model Redesign

- **[Knowledge-guided diffusion for emotion and topic controllable text generation](https://doi.org/10.1016/j.isci.2026.115946)**\
  *iScience 2026* · Chao Wang, Hongjian Guo, Fanxi Xia · Suzhou City University
- **[Controllable Stylistic Text Generation with Train-Time Attribute-Regularized Diffusion](https://arxiv.org/abs/2510.06386)**\
  *arXiv 2025* · Fan Zhou, Chang Tian, Tim Van de Cruys · KU Leuven
- **[DiffLM: Controllable Synthetic Data Generation via Diffusion Language Models](https://aclanthology.org/2025.findings-acl.1061/)**\
  *Findings of ACL 2025* · Ying Zhou, Xinyao Wang, Yulei Niu, et al. · University of Chinese Academy of Sciences
- **[Fine-Grained Sentiment-Controlled Text Generation Approach Based on Pre-Trained Language Model](https://www.mdpi.com/2076-3417/13/1/264)**\
  *Appl. Sci. 2023* · Linan Zhu, Yifei Xu, Zhechao Zhu, et al. · Zhejiang University of Technology
- **[Lexical Complexity Controlled Sentence Generation for Language Learning](https://aclanthology.org/2023.ccl-1.56/)**\
  *CCL 2023* · Jinran Nie, Liner Yang, Yun Chen, et al. · Beijing Language and Culture University
- **[SweCTRL-Mini: a data-transparent Transformer-based large language model for controllable text generation in Swedish](https://arxiv.org/pdf/2304.13994)**\
  *arXiv 2023* · Dmytro Kalpakchi, Johan Boye · KTH Royal Institute of Technology
- **[CHAE: Fine-Grained Controllable Story Generation with Characters, Actions and Emotions](https://aclanthology.org/2022.coling-1.559/)**\
  *COLING 2022* · Xinpeng Wang, Han Jiang, Zhihua Wei, et al. · Tongji University
- **[Director: Generator-Classifiers For Supervised Language Modeling](https://aclanthology.org/2022.aacl-main.39/)**\
  *AACL-IJCNLP 2022* · Kushal Arora, Kurt Shuster, Sainbayar Sukhbaatar, et al. · McGill University
- **[Emotional Text Generation with Hard Constraints](https://ieeexplore.ieee.org/abstract/document/10075091)**\
  *ICFTIC 2022* · Zhenkai Gong, Bicheng Li · Huaqiao University
- **[Fine-Grained Controllable Text Generation Using Non-Residual Prompting](https://aclanthology.org/2022.acl-long.471/)**\
  *ACL 2022* · Fredrik Carlsson, Joey Öhman, Fangyu Liu, et al. · Research Institutes of Sweden
- **[Genre-Controllable Story Generation via Supervised Contrastive Learning](https://dl.acm.org/doi/10.1145/3485447.3512004)**\
  *WWW 2022* · JinUk Cho, MinSu Jeong, JinYeong Bak, et al. · Sungkyunkwan University
- **[A Simple and Efficient Multi-Task Learning Approach for Conditioned Dialogue Generation](https://aclanthology.org/2021.naacl-main.392/)**\
  *NAACL 2021* · Yan Zeng, Jian-Yun Nie · Université de Montréal
- **[CoCon: A Self-Supervised Approach for Controlled Text Generation](https://openreview.net/forum?id=VD_ozqvBy4W)**\
  *ICLR 2021* · Alvin Chan, Yew-Soon Ong, Bill Pung, et al. · Nanyang Technological University
- **[Parallel Refinements for Lexically Constrained Text Generation with BART](https://aclanthology.org/2021.emnlp-main.681/)**\
  *EMNLP 2021* · Xingwei He · The University of Hong Kong
- **[A Pre-Training Based Personalized Dialogue Generation Model with Persona-Sparse Data](https://doi.org/10.1609/aaai.v34i05.6518)**\
  *AAAI 2020* · Yinhe Zheng, Rongsheng Zhang, Minlie Huang, et al. · Samsung Research China – Beijing
- **[PAIR: Planning and Iterative Refinement in Pre-trained Transformers for Long Text Generation](https://aclanthology.org/2020.emnlp-main.57/)**\
  *EMNLP 2020* · Xinyu Hua, Lu Wang · Northeastern University
- **[POINTER: Constrained Progressive Text Generation via Insertion-based Generative Pre-training](https://aclanthology.org/2020.emnlp-main.698/)**\
  *EMNLP 2020* · Yizhe Zhang, Guoyin Wang, Chunyuan Li, et al. · Microsoft
- **[CTRL: A Conditional Transformer Language Model for Controllable Generation](https://arxiv.org/abs/1909.05858)**\
  *arXiv 2019* · Nitish Shirish Keskar, Bryan McCann, Lav R. Varshney, et al. · Salesforce Research

#### Fine-Tuning

- **[DcLM: Output Length Control of Large Language Models via Dynamic Length Markers](https://aclanthology.org/2026.findings-acl.1158/)**\
  *Findings of ACL 2026* · Zhe Chen, Jiaao Yu, Honglin Li · East China Normal University
- **[Do Implicit Personalization and Explicit Styles Conflict? PsPLUG: A Lightweight Plug-in for Balancing Personalization and Style in Customized LLMs](https://aclanthology.org/2026.emnlp-main.43/)**\
  *EMNLP 2026* · Yutong Song, Jiang Wu, Shaofan Yuan, et al. · University of California, Irvine
- **[LingGen: Scalable Multi-Attribute Linguistic Control via Power-Law Masking](https://aclanthology.org/2026.eacl-long.85/)**\
  *EACL 2026* · Mohamed Elgaar, Hadi Amiri · University of Massachusetts Lowell
- **[SENSESHIFT: Continuous Sentiment-Controlled Text generation via Encoder-based Mask Infilling](https://aclanthology.org/2026.findings-emnlp.1046/)**\
  *Findings of EMNLP 2026* · Shahed Masoudian, Markus Frohmann, Emmanouil Karystinaios, et al. · Johannes Kepler University Linz
- **[A Lightweight Multi Aspect Controlled Text Generation Solution For Large Language Models](https://aclanthology.org/2025.trustnlp-main.35/)**\
  *TrustNLP 2025* · Chenyang Zhang, Jiayi Lin, Haibo Tong, et al. · Tongji University
- **[Continuous Language Model Interpolation yields Dynamic and Controllable Text Generation](https://openreview.net/forum?id=xD9Nu2Wah4)**\
  *TMLR 2025* · Sara Kangaslahti, David Alvarez-Melis · Harvard University
- **[Contrastive Perplexity for Controlled Generation: An Application in Detoxifying Large Language Models](https://aclanthology.org/2025.acl-long.125/)**\
  *ACL 2025* · Tassilo Klein, Moin Nabi · SAP
- **[LingConv: An Interactive Toolkit for Controlled Paraphrase Generation with Linguistic Attribute Control](https://aclanthology.org/2025.emnlp-demos.4/)**\
  *EMNLP 2025* · Mohamed Elgaar, Hadi Amiri · University of Massachusetts Lowell
- **[Linguistically-Controlled Paraphrase Generation](https://aclanthology.org/2025.findings-emnlp.1137/)**\
  *Findings of EMNLP 2025* · Mohamed Elgaar, Hadi Amiri · University of Massachusetts Lowell
- **[Towards Lightweight, Adaptive and Attribute-Aware Multi-Aspect Controllable Text Generation with Large Language Models](https://arxiv.org/abs/2502.13474)**\
  *arXiv 2025* · Chenyu Zhu, Yefeng Liu, Chenyang Lyu, et al. · Alibaba International Digital Commerce
- **[CoDa: Constrained Generation based Data Augmentation for Low-Resource NLP](https://aclanthology.org/2024.findings-naacl.238/)**\
  *Findings of NAACL 2024* · Chandra Kiran Evuru, Sreyan Ghosh, Sonal Kumar, et al. · University of Maryland
- **[Controllable Text Generation with Residual Memory Transformer](https://aclanthology.org/2024.findings-acl.62/)**\
  *Findings of ACL 2024* · Hanqing Zhang, Si Sun, Haiming Wu, et al. · Beijing Institute of Technology
- **[CTGGAN: Controllable Text Generation with Generative Adversarial Network](https://www.mdpi.com/2076-3417/14/7/3106)**\
  *Appl. Sci. 2024* · Zhe Yang, Yi Huang, Yaqin Chen, et al. · JIUTIAN Team, China Mobile Research
- **[ECCRG: A Emotion- and Content-Controllable Response Generation Model](https://link.springer.com/chapter/10.1007/978-3-031-54528-3_7)**\
  *CollaborateCom (LNICST) 2024* · Hui Chen, Bo Wang, Ke Yang, et al. · Hunan Seefore Information Technology
- **[LiFi: Lightweight Controlled Text Generation with Fine-Grained Control Codes](https://arxiv.org/abs/2402.06930)**\
  *arXiv 2024* · Chufan Shi, Deng Cai, Yujiu Yang · Tsinghua University
- **[Word Embeddings Are Steers for Language Models](https://aclanthology.org/2024.acl-long.864/)**\
  *ACL 2024* · Chi Han, Jialiang Xu, Manling Li, et al. · University of Illinois Urbana-Champaign
- **[Click: Controllable Text Generation with Sequence Likelihood Contrastive Learning](https://aclanthology.org/2023.findings-acl.65/)**\
  *Findings of ACL 2023* · Chujie Zheng, Pei Ke, Zheng Zhang, et al. · Tsinghua University
- **[Controlled text generation with natural language instructions](https://proceedings.mlr.press/v202/zhou23g.html)**\
  *ICML 2023* · Wangchunshu Zhou, Yuchen Eleanor Jiang, Ethan Wilcox, et al. · ETH Zürich
- **[Controlling keywords and their positions in text generation](https://aclanthology.org/2023.inlg-main.29/)**\
  *INLG 2023* · Yuichi Sasazawa, Terufumi Morishita, Hiroaki Ozaki, et al. · Hitachi, Ltd. Research and Development Group
- **[DeepPress: guided press release topic-aware text generation using ensemble transformers](https://link.springer.com/article/10.1007/s00521-023-08393-4)**\
  *Neural Computing and Applications 2023* · Abir Rahali, Moulay A. Akhloufi · Université de Moncton
- **[DuNST: Dual Noisy Self Training for Semi-Supervised Controllable Text Generation](https://aclanthology.org/2023.acl-long.488/)**\
  *ACL 2023* · Yuxi Feng, Xiaoyuan Yi, Xiting Wang, et al. · University of British Columbia
- **[Language Detoxification with Attribute-Discriminative Latent Space](https://aclanthology.org/2023.acl-long.565/)**\
  *ACL 2023* · Jin Myung Kwak, Minseon Kim, Sung Ju Hwang · Korea Advanced Institute of Science and Technology (KAIST)
- **[LIMA: Less Is More for Alignment](https://papers.neurips.cc/paper_files/paper/2023/hash/ac662d74829e4407ce1d126477f4a03a-Abstract-Conference.html)**\
  *NeurIPS 2023* · Chunting Zhou, Pengfei Liu, Puxin Xu, et al. · Meta AI
- **[Toward Unified Controllable Text Generation via Regular Expression Instruction](https://aclanthology.org/2023.ijcnlp-main.1/)**\
  *IJCNLP-AACL 2023* · Xin Zheng, Hongyu Lin, Xianpei Han, et al. · Institute of Software, Chinese Academy of Sciences
- **[CTRLsum: Towards Generic Controllable Text Summarization](https://aclanthology.org/2022.emnlp-main.396/)**\
  *EMNLP 2022* · Junxian He, Wojciech Kryscinski, Bryan McCann, et al. · Carnegie Mellon University
- **[FAST: Improving Controllability for Text Generation with Feedback Aware Self-Training](https://arxiv.org/abs/2210.03167)**\
  *arXiv 2022* · Junyi Chai, Reid Pryzant, Victor Ye Dong, et al. · Microsoft
- **[Finetuned Language Models are Zero-Shot Learners](https://openreview.net/forum?id=gEZrGCozdqR)**\
  *ICLR 2022* · Jason Wei, Maarten Bosma, Vincent Y. Zhao, et al. · Google
- **[MReD: A Meta-Review Dataset for Structure-Controllable Text Generation](https://aclanthology.org/2022.findings-acl.198/)**\
  *Findings of ACL 2022* · Chenhui Shen, Liying Cheng, Ran Zhou, et al. · Alibaba
- **[Technical Report: Auxiliary Tuning and its Application to Conditional Text Generation](https://arxiv.org/abs/2006.16823)**\
  *arXiv 2020* · Yoel Zeldes, Dan Padnos, Or Sharir, et al. · AI21 Labs

#### Reinforcement Learning and Preference Optimization

- **[Anchors Enhance Controllability and Reasoning of Diffusion Language Models](https://arxiv.org/abs/2610.15097)**\
  *arXiv 2026* · Feiyu Qu, Zheng Huang, Andrea Zanette · Dartmouth College
- **[Personalized Alignment of Language Models with Human Value Profiles](https://aclanthology.org/2026.emnlp-main.1600/)**\
  *EMNLP 2026* · Rashon Poole, Farnaz Jahanbakhsh · University of Michigan
- **[VA-DPO: Valence-Arousal Direct Preference Optimization for Controllable Emotion Generation in Language Models](https://arxiv.org/abs/2608.20374)**\
  *arXiv 2026* · Hyunwoo Kim · Independent Researcher
- **[UltraGen: Extremely Fine-grained Controllable Generation via Attribute Reconstruction and Global Preference Optimization](https://arxiv.org/abs/2502.12375)**\
  *arXiv 2025* · Longfei Yun, Letian Peng, Jingbo Shang · University of California, San Diego
- **[Dynamic Multi-Reward Weighting for Multi-Style Controllable Generation](https://aclanthology.org/2024.emnlp-main.386/)**\
  *EMNLP 2024* · Karin De Langis, Ryan Koo, Dongyeop Kang · University of Minnesota
- **[Prompt-Based Length Controlled Generation with Multiple Control Types](https://aclanthology.org/2024.findings-acl.63/)**\
  *Findings of ACL 2024* · Renlong Jie, Xiaojun Meng, Lifeng Shang, et al. · Northwestern Polytechnical University
- **[Reinforcement Learning with Token-level Feedback for Controllable Text Generation](https://aclanthology.org/2024.findings-naacl.111/)**\
  *Findings of NAACL 2024* · Wendi Li, Wei Wei, Kaihe Xu, et al. · Huazhong University of Science and Technology
- **[Safe RLHF: Safe Reinforcement Learning from Human Feedback](https://openreview.net/forum?id=TyFrPOKYXw)**\
  *ICLR (Spotlight) 2024* · Juntao Dai, Xuehai Pan, Ruiyang Sun, et al. · Peking University
- **[Sentiment- and Keyword-Controllable Text Generation in German with Pre-trained Language Models](https://aclanthology.org/2024.swisstext-1.7/)**\
  *SwissText 2024* · Paulina Aleksandra Żal, Guang Lu, Nianlong Gu · Lucerne University of Applied Sciences and Arts
- **[Token-level Direct Preference Optimization](https://proceedings.mlr.press/v235/zeng24c.html)**\
  *ICML 2024* · Yongcheng Zeng, Guoqing Liu, Weiyu Ma, et al. · Institute of Automation, Chinese Academy of Sciences
- **[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)**\
  *NeurIPS 2023* · Rafael Rafailov, Archit Sharma, Eric Mitchell, et al. · Stanford University
- **[STEER: Unified Style Transfer with Expert Reinforcement](https://aclanthology.org/2023.findings-emnlp.506/)**\
  *Findings of EMNLP 2023* · Skyler Hallinan, Faeze Brahman, Ximing Lu, et al. · University of Washington
- **[Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)**\
  *arXiv 2022* · Yuntao Bai, Saurav Kadavath, Sandipan Kundu, et al. · Anthropic
- **[Efficient Reinforcement Learning for Unsupervised Controlled Text Generation](https://arxiv.org/abs/2204.07696)**\
  *arXiv 2022* · Bhargav Upadhyay, Akhilesh Sudhakar, Arjun Maheswaran · Agara Labs
- **[Training language models to follow instructions with human feedback](https://openreview.net/forum?id=TG8KACxEON)**\
  *NeurIPS 2022* · Long Ouyang, Jeffrey Wu, Xu Jiang, et al. · OpenAI
- **[A Distributional Approach to Controlled Text Generation](https://openreview.net/forum?id=jWkw45-9AbL)**\
  *ICLR 2021* · Muhammad Khalifa, Hady Elsahar, Marc Dymetman · Cairo University
- **[Learning to summarize with human feedback](https://proceedings.neurips.cc/paper/2020/hash/1f89885d556929e98d3ef9b86448f951-Abstract.html)**\
  *NeurIPS 2020* · Nisan Stiennon, Long Ouyang, Jeffrey Wu, et al. · OpenAI

### Inference Stage

#### Prompt Engineering

- **[Unlocking the Potential of Diffusion Language Models through Template Infilling](https://aclanthology.org/2026.acl-long.284/)**\
  *ACL 2026* · Junhoo Lee, Seungyeon Kim, Nojun Kwak · Seoul National University
- **[Unveiling the Potential of Diffusion Large Language Model in Controllable Generation](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6d716f78d14affd43a5ad5911599ef8e-Abstract-Conference.html)**\
  *ICLR 2026* · Zhen Xiong, Yujun Cai, Zhecheng Li, et al. · University of Southern California
- **[CAT-LLM: Style-enhanced Large Language Models with Text Style Definition for Chinese Article-style Transfer](https://doi.org/10.1145/3744250)**\
  *ACM TKDD 2025* · Zhen Tao, Dinghao Xi, Zhiyu Li, et al. · Renmin University of China
- **[From Sub-Ability Diagnosis to Human-Aligned Generation: Bridging the Gap for Text Length Control via MarkerGen](https://aclanthology.org/2025.acl-long.850/)**\
  *ACL 2025* · Peiwen Yuan, Chuyi Tan, Shaoxiong Feng, et al. · Beijing Institute of Technology
- **[Prompt Guided Diffusion for Controllable Text Generation](https://aclanthology.org/2025.wnut-1.9/)**\
  *WNUT 2025* · Mohaddeseh Mirbeygi, Hamid Beigy · Sharif University of Technology
- **[UCTG: A Unified Controllable Text Generation Framework for Query Auto-Completion](https://aclanthology.org/2025.coling-industry.57/)**\
  *COLING (Industry Track) 2025* · Zhipeng Li, Shuang Zheng, Jiaping Xiao, et al. · Dalian University of Technology
- **[GPT Understands, Too](https://doi.org/10.1016/j.aiopen.2023.08.012)**\
  *AI Open 2024* · Xiao Liu, Yanan Zheng, Zhengxiao Du, et al. · Tsinghua University
- **[InstructCMP: Length Control in Sentence Compression through Instruction-based Large Language Models](https://aclanthology.org/2024.findings-acl.532/)**\
  *Findings of ACL 2024* · Juseon-Do, Jingun Kwon, Hidetaka Kamigaito, et al. · Chungnam National University
- **[Plug and Play with Prompts: A Prompt Tuning Approach for Controlling Text Generation](https://arxiv.org/abs/2404.05143)**\
  *AAAI Workshop on Responsible Language Models 2024* · Rohan Deepak Ajwani, Zining Zhu, Jonathan Rose, et al. · University of Toronto
- **[TARA: Token-level Attribute Relation Adaptation for Multi-Attribute Controllable Text Generation](https://aclanthology.org/2024.findings-emnlp.734/)**\
  *Findings of EMNLP 2024* · Yilin Cao, Jiahao Zhao, Ruike Zhang, et al. · Institute of Automation, Chinese Academy of Sciences
- **[The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6bcbb4a501dbad0eba1b660c1a55318c-Abstract-Conference.html)**\
  *ICLR 2024* · Bill Yuchen Lin, Abhilasha Ravichander, Ximing Lu, et al. · Allen Institute for AI
- **[Topic-Oriented Controlled Text Generation for Social Networks](https://link.springer.com/article/10.1007/s11265-023-01907-2)**\
  *Journal of Signal Processing Systems 2024* · Zhian Yang, Hao Jiang, Aobo Deng, et al. · Wuhan University
- **[Translate-and-Revise: Boosting Large Language Models for Constrained Translation](https://aclanthology.org/2024.ccl-1.82/)**\
  *CCL 2024* · Pengcheng Huang, Yongyu Mu, Yuzhang Wu, et al. · Northeastern University
- **[TrustAgent: Towards Safe and Trustworthy LLM-based Agents](https://aclanthology.org/2024.findings-emnlp.585/)**\
  *Findings of EMNLP 2024* · Wenyue Hua, Xianjun Yang, Mingyu Jin, et al. · University of California, Santa Barbara
- **[An Extensible Plug-and-Play Method for Multi-Aspect Controllable Text Generation](https://aclanthology.org/2023.acl-long.849/)**\
  *ACL 2023* · Xuancheng Huang, Zijun Liu, Peng Li, et al. · Tsinghua University
- **[Controllable Generation of Dialogue Acts for Dialogue Systems via Few-Shot Response Generation and Ranking](https://aclanthology.org/2023.sigdial-1.32/)**\
  *SIGDIAL 2023* · Angela Ramirez, Kartik Aggarwal, Juraj Juraska, et al. · University of California Santa Cruz
- **[Harnessing the Plug-and-Play Controller by Prompting](https://aclanthology.org/2023.gem-1.14/)**\
  *GEM 2023* · Hao Wang, Lei Sha · Beihang University
- **[PCFG-based Natural Language Interface Improves Generalization for Controlled Text Generation](https://aclanthology.org/2023.starsem-1.27/)**\
  *SEM 2023* · Jingyu Zhang, James Glass, Tianxing He · Johns Hopkins University
- **[Seen to Unseen: Exploring Compositional Generalization of Multi-Attribute Controllable Dialogue Generation](https://aclanthology.org/2023.acl-long.793/)**\
  *ACL 2023* · Weihao Zeng, Lulu Zhao, Keqing He, et al. · Beijing University of Posts and Telecommunications
- **[Tailor: A Soft-Prompt-Based Approach to Attribute-Based Controlled Text Generation](https://aclanthology.org/2023.acl-long.25/)**\
  *ACL 2023* · Kexin Yang, Dayiheng Liu, Wenqiang Lei, et al. · Alibaba
- **[Controllable Natural Language Generation with Contrastive Prefixes](https://aclanthology.org/2022.findings-acl.229/)**\
  *Findings of ACL 2022* · Jing Qian, Li Dong, Yelong Shen, et al. · University of California, Santa Barbara
- **[Controlled Text Generation using T5 based Encoder-Decoder Soft Prompt Tuning and Analysis of the Utility of Generated Text in AI](https://arxiv.org/abs/2212.02924)**\
  *arXiv 2022* · Damith Chamalke Senadeera, Julia Ive · Queen Mary University of London
- **[DisCup: Discriminator Cooperative Unlikelihood Prompt-tuning for Controllable Text Generation](https://aclanthology.org/2022.emnlp-main.223/)**\
  *EMNLP 2022* · Hanqing Zhang, Dawei Song · Beijing Institute of Technology
- **[P-Tuning: Prompt Tuning Can Be Comparable to Fine-tuning Across Scales and Tasks](https://aclanthology.org/2022.acl-short.8/)**\
  *ACL 2022* · Xiao Liu, Kaixuan Ji, Yicheng Fu, et al. · Tsinghua University
- **[Attribute Alignment: Controlling Text Generation from Pre-trained Language Models](https://aclanthology.org/2021.findings-emnlp.194/)**\
  *Findings of EMNLP 2021* · Dian Yu, Zhou Yu, Kenji Sagae · University of California, Davis
- **[Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://aclanthology.org/2021.acl-long.353/)**\
  *ACL 2021* · Xiang Lisa Li, Percy Liang · Stanford University
- **[The Power of Scale for Parameter-Efficient Prompt Tuning](https://aclanthology.org/2021.emnlp-main.243/)**\
  *EMNLP 2021* · Brian Lester, Rami Al-Rfou, Noah Constant · Google
- **[AutoPrompt: Eliciting Knowledge from Language Models with Automatically Generated Prompts](https://aclanthology.org/2020.emnlp-main.346/)**\
  *EMNLP 2020* · Taylor Shin, Yasaman Razeghi, Robert L. Logan IV, et al. · University of California, Irvine

#### Latent Space Manipulation

- **[Activation Steering with a Feedback Controller](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa5617c176e76fee83f3f9947fdf9f3f-Abstract-Conference.html)**\
  *ICLR 2026* · Dung Viet Nguyen, Yen Pham, Hieu Vu, et al. · National University of Singapore
- **[AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2b6a012bf448722524531421ff76b31f-Abstract-Conference.html)**\
  *ICLR 2026* · Leheng Sheng, Changshuo Shen, Weixiang Zhao, et al. · National University of Singapore
- **[Causal Activation Steering via Sparse Mediation](https://aclanthology.org/2026.findings-eacl.57/)**\
  *Findings of EACL 2026* · Toan Doan, Uyen Le, Thin Nguyen · Deakin University
- **[Contrastive Covariance Subspaces for Activation Steering](https://arxiv.org/abs/2610.14025)**\
  *arXiv 2026* · Alexandros Xenos, Manos Plitsis, Niki Foteinopoulou, et al. · Tavus.io
- **[Model Directions, Not Words: Mechanistic Topic Models Using Sparse Autoencoders](https://aclanthology.org/2026.tacl-1.99/)**\
  *TACL 2026* · Carolina Zheng, Nicolas Beltran-Velez, Sweta Karlekar, et al. · Columbia University
- **[Want Better Synthetic Data? Steer It: Activation Steering for Low-Resource Language Generation](https://aclanthology.org/2026.emnlp-main.1290/)**\
  *EMNLP 2026* · Jan Cegin, Daniil Gurgurov, Yusser Al Ghussin, et al. · Kempelen Institute of Intelligent Technologies
- **[EdiText: Controllable Coarse-to-Fine Text Editing with Diffusion Language Models](https://aclanthology.org/2025.acl-long.1111/)**\
  *ACL 2025* · Che Hyun Lee, Heeseung Kim, Jiheum Yeom, et al. · Seoul National University
- **[Improving Instruction-Following in Language Models through Activation Steering](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8c3262a4c965ba9888f120d4f9e13478-Abstract-Conference.html)**\
  *ICLR 2025* · Alessandro Stolfo, Vidhisha Balachandran, Safoora Yousefi, et al. · ETH Zürich
- **[JAM: Controllable and Responsible Text Generation via Causal Reasoning and Latent Vector Manipulation](https://arxiv.org/abs/2502.20684)**\
  *arXiv 2025* · Yingbing Huang, Deming Chen, Abhishek K. Umrawal · University of Illinois Urbana-Champaign
- **[LaPA²: Length-Aware Prefix and Prompt Attention Augmentation for Long-Form Controllable Text Generation](https://arxiv.org/abs/2508.04047)**\
  *arXiv 2025* · Jiabing Yang, Yixiang Chen, Zichen Wen, et al. · University of Chinese Academy of Sciences
- **[Painless Activation Steering: An Automated, Lightweight Approach for Post-Training Large Language Models](https://arxiv.org/abs/2509.22739)**\
  *arXiv 2025* · Sasha Cui, Zhongren Chen · Yale University
- **[Programming Refusal with Conditional Activation Steering](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e2dd53601de57c773343a7cdf09fae1c-Abstract-Conference.html)**\
  *ICLR 2025* · Bruce W. Lee, Inkit Padhi, Karthikeyan Natesan Ramamurthy, et al. · University of Pennsylvania
- **[Steering When Necessary: Flexible Steering Large Language Models with Backtracking](https://papers.nips.cc/paper_files/paper/2025/hash/0c6c92a0c5237761168eafd4549f1584-Abstract-Conference.html)**\
  *NeurIPS 2025* · Zifeng Cheng, Jinwei Gan, Zhiwei Jiang, et al. · Nanjing University
- **[TWDT: Training-free word-level controllable diffusion model for text generation](https://doi.org/10.1016/j.knosys.2025.114437)**\
  *Knowledge-Based Systems 2025* · Nan Gao, Yangjie Lu, Peng Chen, et al.
- **[DESTEIN: Navigating Detoxification of Language Models via Universal Steering Pairs and Head-wise Activation Fusion](https://openreview.net/forum?id=jq2kNXigPP)**\
  *COLM 2024* · Yu Li, Han Jiang, Chuanyang Gong, et al. · Tongji University
- **[Diffusion Guided Language Modeling](https://aclanthology.org/2024.findings-acl.887/)**\
  *Findings of ACL 2024* · Justin Lovelace, Varsha Kishore, Yiwei Chen, et al. · Cornell University
- **[FreeCtrl: Constructing Control Centers with Feedforward Layers for Learning-Free Controllable Text Generation](https://aclanthology.org/2024.acl-long.412/)**\
  *ACL 2024* · Zijian Feng, Hanzhang Zhou, Zixiao Zhu, et al. · Nanyang Technological University
- **[Identifying and Manipulating Personality Traits in LLMs Through Activation Engineering](https://arxiv.org/abs/2412.10427)**\
  *arXiv 2024* · Rumi Allbert, James K. Wiles, Vlad Grankovsky · Wolfram Institute
- **[In-context Vectors: Making In Context Learning More Effective and Controllable Through Latent Space Steering](https://proceedings.mlr.press/v235/liu24bx.html)**\
  *ICML 2024* · Sheng Liu, Haotian Ye, Lei Xing, et al. · Stanford University
- **[InferAligner: Inference-Time Alignment for Harmlessness through Cross-Model Guidance](https://aclanthology.org/2024.emnlp-main.585/)**\
  *EMNLP 2024* · Pengyu Wang, Dong Zhang, Linyang Li, et al. · Fudan University
- **[Multi-Aspect Controllable Text Generation with Disentangled Counterfactual Augmentation](https://aclanthology.org/2024.acl-long.500/)**\
  *ACL 2024* · Yi Liu, Xiangyu Liu, Xiangrong Zhu, et al. · Nanjing University
- **[ParaGuide: Guided Diffusion Paraphrasers for Plug-and-Play Textual Style Transfer](https://ojs.aaai.org/index.php/AAAI/article/view/29780)**\
  *AAAI 2024* · Zachary Horvitz, Ajay Patel, Chris Callison-Burch, et al. · Columbia University
- **[ReFT: Representation Finetuning for Language Models](https://papers.nips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html)**\
  *NeurIPS 2024* · Zhengxuan Wu, Aryaman Arora, Zheng Wang, et al. · Stanford University
- **[Refusal in Language Models Is Mediated by a Single Direction](https://papers.nips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract-Conference.html)**\
  *NeurIPS 2024* · Andy Arditi, Oscar Obeso, Aaquib Syed, et al. · Independent Researchers
- **[Steering Llama 2 via Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/)**\
  *ACL 2024* · Nina Rimsky, Nick Gabrieli, Julian Schulz, et al. · Anthropic
- **[Style Vectors for Steering Generative Large Language Models](https://aclanthology.org/2024.findings-eacl.52/)**\
  *Findings of EACL 2024* · Kai Konen, Sophie Jentzsch, Diaoulé Diallo, et al. · German Aerospace Center (DLR)
- **[Controllable Text Generation via Probability Density Estimation in the Latent Space](https://aclanthology.org/2023.acl-long.704/)**\
  *ACL 2023* · Yuxuan Gu, Xiaocheng Feng, Sicheng Ma, et al. · Harbin Institute of Technology
- **[Controlled Text Generation with Hidden Representation Transformations](https://aclanthology.org/2023.findings-acl.602/)**\
  *Findings of ACL 2023* · Vaibhav Kumar, Hana Koorehdavoudi, Masud Moshtaghi, et al. · University of California, Los Angeles
- **[MacLaSa: Multi-Aspect Controllable Text Generation via Efficient Sampling from Compact Latent Space](https://aclanthology.org/2023.findings-emnlp.292/)**\
  *Findings of EMNLP 2023* · Hanxing Ding, Liang Pang, Zihao Wei, et al. · Institute of Computing Technology, Chinese Academy of Sciences
- **[Miracle: Towards Personalized Dialogue Generation with Latent-Space Multiple Personal Attribute Control](https://aclanthology.org/2023.findings-emnlp.395/)**\
  *Findings of EMNLP 2023* · Zhenyi Lu, Wei Wei, Xiaoye Qu, et al. · Huazhong University of Science and Technology
- **[Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405)**\
  *arXiv 2023* · Andy Zou, Long Phan, Sarah Chen, et al. · Center for AI Safety
- **[Self-Detoxifying Language Models via Toxification Reversal](https://aclanthology.org/2023.emnlp-main.269/)**\
  *EMNLP 2023* · Chak Tou Leong, Yi Cheng, Jiashuo Wang, et al. · The Hong Kong Polytechnic University
- **[Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248)**\
  *arXiv 2023* · Alexander Matt Turner, Lisa Thiergart, Gavin Leech, et al. · Independent researcher
- **[A Distributional Lens for Multi-Aspect Controllable Text Generation](https://aclanthology.org/2022.emnlp-main.67/)**\
  *EMNLP (Oral) 2022* · Yuxuan Gu, Xiaocheng Feng, Sicheng Ma, et al. · Harbin Institute of Technology
- **[Diffusion-LM Improves Controllable Text Generation](https://papers.nips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract-Conference.html)**\
  *NeurIPS 2022* · Xiang Lisa Li, John Thickstun, Ishaan Gulrajani, et al. · Stanford University
- **[Extracting Latent Steering Vectors from Pretrained Language Models](https://aclanthology.org/2022.findings-acl.48/)**\
  *Findings of ACL 2022* · Nishant Subramani, Nivedita Suresh, Matthew E. Peters · Allen Institute for Artificial Intelligence
- **[Deep Extrapolation for Attribute-Enhanced Generation](https://openreview.net/forum?id=NCDMYD2y5kK)**\
  *NeurIPS 2021* · Alvin Chan, Ali Madani, Ben Krause, et al. · Salesforce Research
- **[Plug and Play Language Models: A Simple Approach to Controlled Text Generation](https://openreview.net/forum?id=H1edEyBKDS)**\
  *ICLR 2020* · Sumanth Dathathri, Andrea Madotto, Janice Lan, et al. · California Institute of Technology

#### Decoding-time Intervention

- **[Accelerating Constrained Decoding with Token Space Compression](https://aclanthology.org/2026.emnlp-main.749/)**\
  *EMNLP 2026* · Michael Sullivan, Alexander Koller · Saarland University
- **[Constrained Decoding for Diffusion Language Models via Efficient Inference over Finite Automata](https://arxiv.org/abs/2607.07026)**\
  *arXiv 2026* · Meihua Dang, Stefano Ermon · Stanford University
- **[Constrained Decoding of Diffusion LLMs with Context-Free Grammars](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a1622fc2f8e37ea5fc696d1c13861c36-Abstract-Conference.html)**\
  *ICLR 2026* · Niels Mündler, Jasper Dekoninck, Martin Vechev · ETH Zürich
- **[C³TG: Conflict-aware, Composite, and Collaborative Controlled Text Generation](https://ojs.aaai.org/index.php/AAAI/article/view/40452)**\
  *AAAI 2026* · Yu Li, Zhe Yang, Yi Huang, et al. · Southeast University
- **[DConstrain: Compiling Context-Parameterized Transitions for Diffusion Language Model Constrained Decoding](https://arxiv.org/abs/2610.30920)**\
  *arXiv 2026* · Shidong Cao, Jing Ma, Wenhao Chai, et al. · Hong Kong Baptist University
- **[Gram2Token: Enabling Run-time GPU-Native Grammar-Constrained Decoding for LLMs](https://proceedings.mlr.press/v306/hua26b.html)**\
  *ICML 2026* · Hantao Hua, Jiming Su, Hao Tang, et al. · National University of Defense Technology
- **[Limits of n-gram Style Control for LLMs via Logit-Space Injection](https://arxiv.org/abs/2601.16224)**\
  *arXiv 2026* · Sami-ul Ahmed · University of Colorado Boulder
- **[The Hidden Cost of Structured Generation in LLMs: Draft-Conditioned Constrained Decoding](https://proceedings.mlr.press/v306/reddy26a.html)**\
  *ICML 2026* · Avinash Reddy, Thayne T. Walker, Jaime S. Ide, et al. · University of Central Florida
- **[XGrammar-2: Dynamic and Efficient Structured Generation Engine for Agentic LLMs](https://doi.org/10.1145/3786335.3813124)**\
  *ACM CAIS 2026* · Linzhang Li, Yixin Dong, Guanjie Wang, et al. · Shanghai Jiao Tong University
- **[CtrlDiff: Boosting Large Diffusion Language Models with Dynamic Block Prediction and Controllable Generation](https://arxiv.org/abs/2505.14455)**\
  *arXiv 2025* · Chihan Huang, Hao Tang · Nanjing University of Science and Technology
- **[Decider: A Dual-System Rule-Controllable Decoding Framework for Language Generation](https://doi.org/10.1109/TKDE.2025.3554819)**\
  *IEEE TKDE 2025* · Chen Xu, Tian Lan, Yu Ji, et al. · Beijing Institute of Technology
- **[ECO Decoding: Entropy-Based Control for Controllability and Fluency in Controllable Dialogue Generation](https://aclanthology.org/2025.emnlp-main.1437/)**\
  *EMNLP 2025* · Seungmin Shin, Dooyoung Kim, Youngjoong Ko · Sungkyunkwan University
- **[Grammar-Constrained Decoding Makes Large Language Models Better Logical Parsers](https://aclanthology.org/2025.acl-industry.34/)**\
  *ACL (Industry Track) 2025* · Federico Raspanti, Tanir Ozcelebi, Mike Holenderski · Eindhoven University of Technology
- **[Logically Constrained Decoding](https://aclanthology.org/2025.mathnlp-main.11/)**\
  *MathNLP 2025* · Franklin Ma, Alan J. Hu · University of British Columbia
- **[SynCode: LLM Generation with Grammar Augmentation](https://openreview.net/forum?id=HiUZtgAPoH)**\
  *TMLR 2025* · Shubham Ugare, Tarun Suresh, Hangoo Kang, et al. · University of Illinois Urbana-Champaign
- **[XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://proceedings.mlsys.org/paper_files/paper/2025/hash/5c20ca4b0b20b0bd2f1d839dc605e70f-Abstract-Conference.html)**\
  *MLSys 2025* · Yixin Dong, Charlie F. Ruan, Yaxing Cai, et al. · Carnegie Mellon University
- **[COLD-Attack: Jailbreaking LLMs with Stealthiness and Controllability](https://proceedings.mlr.press/v235/guo24i.html)**\
  *ICML 2024* · Xingang Guo, Fangxu Yu, Huan Zhang, et al. · University of Illinois Urbana-Champaign
- **[Controllable Story Generation Based on Perplexity Minimization](https://doi.org/10.1007/978-3-031-54534-4_11)**\
  *AIST 2024* · Sergey Vychegzhanin, Anastasia Kotelnikova, Alexander Sergeev, et al. · Vyatka State University
- **[Controlled Decoding from Language Models](https://proceedings.mlr.press/v235/mudgal24a.html)**\
  *ICML 2024* · Sidharth Mudgal, Jong Lee, Harish Ganapathy, et al. · Google
- **[Controlled Text Generation for Black-box Language Models via Score-based Progressive Editor](https://aclanthology.org/2024.acl-long.767/)**\
  *ACL 2024* · Sangwon Yu, Changmin Lee, Hojin Lee, et al. · Seoul National University
- **[Controlled Text Generation for Large Language Model with Dynamic Attribute Graphs](https://aclanthology.org/2024.findings-acl.345/)**\
  *Findings of ACL 2024* · Xun Liang, Hanyu Wang, Shichao Song, et al. · Renmin University of China
- **[Controlled Text Generation via Language Model Arithmetic](https://openreview.net/forum?id=SLw9fp4yI6)**\
  *ICLR (Spotlight) 2024* · Jasper Dekoninck, Marc Fischer, Luca Beurer-Kellner, et al. · ETH Zürich
- **[Grammar-Aligned Decoding](https://papers.nips.cc/paper_files/paper/2024/hash/2bdc2267c3d7d01523e2e17ac0a754f3-Abstract-Conference.html)**\
  *NeurIPS 2024* · Kanghee Park, Jiayu Wang, Taylor Berg-Kirkpatrick, et al. · University of Wisconsin–Madison
- **[Guiding LLMs The Right Way: Fast, Non-Invasive Constrained Generation](https://proceedings.mlr.press/v235/beurer-kellner24a.html)**\
  *ICML 2024* · Luca Beurer-Kellner, Marc Fischer, Martin Vechev · ETH Zürich
- **[RAIN: Your Language Models Can Align Themselves without Finetuning](https://openreview.net/forum?id=pETSfWMUzy)**\
  *ICLR 2024* · Yuhui Li, Fangyun Wei, Jinjing Zhao, et al. · Peking University
- **[ROSE Doesn′t Do That: Boosting the Safety of Instruction-Tuned Large Language Models with Reverse Prompt Contrastive Decoding](https://aclanthology.org/2024.findings-acl.814/)**\
  *Findings of ACL 2024* · Qihuang Zhong, Liang Ding, Juhua Liu, et al. · Wuhan University
- **[RSA-Control: A Pragmatics-Grounded Lightweight Controllable Text Generation Framework](https://aclanthology.org/2024.emnlp-main.318/)**\
  *EMNLP 2024* · Yifan Wang, Vera Demberg · Saarland University
- **[Successor Features for Efficient Multi-Subject Controlled Text Generation](https://proceedings.mlr.press/v235/cao24a.html)**\
  *ICML 2024* · Meng Cao, Mehdi Fatemi, Jackie Ck Cheung, et al. · Microsoft
- **[Uncertainty is Fragile: Manipulating Uncertainty in Large Language Models](https://arxiv.org/abs/2407.11282)**\
  *arXiv 2024* · Qingcheng Zeng, Mingyu Jin, Qinkai Yu, et al. · Rutgers University
- **[A Block Metropolis-Hastings Sampler for Controllable Energy-based Text Generation](https://aclanthology.org/2023.conll-1.26/)**\
  *CoNLL 2023* · Jarad Forristal, Niloofar Mireshghallah, Greg Durrett, et al. · University of California, San Diego
- **[Air-Decoding: Attribute Distribution Reconstruction for Decoding-Time Controllable Text Generation](https://aclanthology.org/2023.emnlp-main.512/)**\
  *EMNLP 2023* · Tianqi Zhong, Quan Wang, Jingxuan Han, et al. · University of Science and Technology of China
- **[An Invariant Learning Characterization of Controlled Text Generation](https://aclanthology.org/2023.acl-long.179/)**\
  *ACL 2023* · Carolina Zheng, Claudia Shi, Keyon Vafa, et al. · Columbia University
- **[BOLT: Fast Energy-based Controlled Text Generation with Tunable Biases](https://aclanthology.org/2023.acl-short.18/)**\
  *ACL (Short Papers) 2023* · Xin Liu, Muhammad Khalifa, Lu Wang · University of Michigan
- **[Critic-Guided Decoding for Controlled Text Generation](https://aclanthology.org/2023.findings-acl.281/)**\
  *Findings of ACL 2023* · Minbeom Kim, Hwanhee Lee, Kang Min Yoo, et al. · Seoul National University
- **[Detoxifying Text with MaRCo: Controllable Revision with Experts and Anti-Experts](https://aclanthology.org/2023.acl-short.21/)**\
  *ACL (Short Papers) 2023* · Skyler Hallinan, Alisa Liu, Yejin Choi, et al. · University of Washington
- **[Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)**\
  *arXiv 2023* · Brandon T. Willard, Rémi Louf · Normal Computing
- **[Focused Prefix Tuning for Controllable Text Generation](https://aclanthology.org/2023.acl-short.96/)**\
  *ACL (Short Papers) 2023* · Congda Ma, Tianyu Zhao, Makoto Shing, et al. · Tokyo Institute of Technology
- **[Goodtriever: Adaptive Toxicity Mitigation with Retrieval-augmented Models](https://aclanthology.org/2023.findings-emnlp.339/)**\
  *Findings of EMNLP 2023* · Luiza Pozzobon, Beyza Ermis, Patrick Lewis, et al. · Cohere for AI
- **[GRACE: Gradient-guided Controllable Retrieval for Augmenting Attribute-based Text Generation](https://aclanthology.org/2023.findings-acl.530/)**\
  *Findings of ACL 2023* · Zhihua Wen, Zhiliang Tian, Zhen Huang, et al. · National University of Defense Technology
- **[Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning](https://aclanthology.org/2023.emnlp-main.674/)**\
  *EMNLP 2023* · Saibo Geng, Martin Josifoski, Maxime Peyrard, et al. · EPFL
- **[MIL-Decoding: Detoxifying Language Models at Token-Level via Multiple Instance Learning](https://aclanthology.org/2023.acl-long.11/)**\
  *ACL 2023* · Xu Zhang, Xiaojun Wan · Peking University
- **[PREADD: Prefix-Adaptive Decoding for Controlled Text Generation](https://aclanthology.org/2023.findings-acl.636/)**\
  *Findings of ACL 2023* · Jonathan Pei, Kevin Yang, Dan Klein · University of California, Berkeley
- **[Reward-Augmented Decoding: Efficient Controlled Text Generation With a Unidirectional Reward Model](https://aclanthology.org/2023.emnlp-main.721/)**\
  *EMNLP (Short Papers) 2023* · Haikang Deng, Colin Raffel · University of North Carolina at Chapel Hill
- **[Semantic Space Grounded Weighted Decoding for Multi-Attribute Controllable Dialogue Generation](https://aclanthology.org/2023.emnlp-main.817/)**\
  *EMNLP 2023* · Zhiling Zhang, Mengyue Wu, Kenny Zhu · Shanghai Jiao Tong University
- **[SSD-LM: Semi-autoregressive Simplex-based Diffusion Language Model for Text Generation and Modular Control](https://aclanthology.org/2023.acl-long.647/)**\
  *ACL 2023* · Xiaochuang Han, Sachin Kumar, Yulia Tsvetkov · University of Washington
- **[Style Locality for Controllable Generation with kNN Language Models](https://aclanthology.org/2023.tllm-1.7/)**\
  *SIGDIAL TamingLLM Workshop 2023* · Gilles Nawezi, Lucie Flek, Charles Welch · University of Marburg
- **[BeamR: Beam Reweighing with Attribute Discriminators for Controllable Text Generation](https://aclanthology.org/2022.findings-aacl.40/)**\
  *Findings of AACL 2022* · David Landsman, Jerry Zikun Chen, Hussain Zaidi · Vanguard
- **[Bridging the Gap Between Training and Inference of Bayesian Controllable Language Models](https://arxiv.org/abs/2206.05519v1)**\
  *arXiv 2022* · Han Liu, Bingning Wang, Ting Yao, et al. · Tsinghua University
- **[Classifiers are Better Experts for Controllable Text Generation](https://neurips.cc/virtual/2022/56576)**\
  *NeurIPS Workshop Transfer Learning for Natural Language Processing 2022* · Askhat Sitdikov, Nikita Balagansky, Daniil Gavrilov, et al. · Tinkoff
- **[COLD Decoding: Energy-based Constrained Text Generation with Langevin Dynamics](https://papers.nips.cc/paper_files/paper/2022/hash/3e25d1aff47964c8409fd5c8dc0438d7-Abstract-Conference.html)**\
  *NeurIPS 2022* · Lianhui Qin, Sean Welleck, Daniel Khashabi, et al. · University of Washington
- **[Collocation2Text: Controllable Text Generation from Guide Phrases in Russian](https://www.dialog-21.ru/media/5794/vychegzhaninsvpluskotelnikovev076.pdf)**\
  *Dialogue 2022* · S. V. Vychegzhanin, E. V. Kotelnikov · Vyatka State University
- **[Controllable Text Generation for All Ages: Evaluating a Plug-and-Play Approach to Age-Adapted Dialogue](https://aclanthology.org/2022.gem-1.14/)**\
  *GEM 2022* · Lennert Jansen, Štěpán Lars Laichter, Arabella Sinclair, et al. · University of Amsterdam
- **[Controllable Text Generation with Language Constraints](https://arxiv.org/abs/2212.10466)**\
  *arXiv 2022* · Howard Chen, Huihan Li, Danqi Chen, et al. · Princeton University
- **[Controllable Text Generation with Neurally-Decomposed Oracle](https://papers.nips.cc/paper_files/paper/2022/hash/b40d5797756800c97f3d525c2e4c8357-Abstract-Conference.html)**\
  *NeurIPS 2022* · Tao Meng, Sidi Lu, Nanyun Peng, et al. · University of California, Los Angeles
- **[CounterGeDi: A Controllable Approach to Generate Polite, Detoxified and Emotional Counterspeech](https://www.ijcai.org/proceedings/2022/716)**\
  *IJCAI 2022* · Punyajoy Saha, Kanishk Singh, Adarsh Kumar, et al. · Indian Institute of Technology
- **[Gradient-based Constrained Sampling from Language Models](https://aclanthology.org/2022.emnlp-main.144/)**\
  *EMNLP 2022* · Sachin Kumar, Biswajit Paria, Yulia Tsvetkov · Carnegie Mellon University
- **[Improving Controllable Text Generation with Position-Aware Weighted Decoding](https://aclanthology.org/2022.findings-acl.272/)**\
  *Findings of ACL 2022* · Yuxuan Gu, Xiaocheng Feng, Sicheng Ma, et al. · Harbin Institute of Technology
- **[Mix and Match: Learning-free Controllable Text Generation using Energy Language Models](https://aclanthology.org/2022.acl-long.31/)**\
  *ACL 2022* · Fatemehsadat Mireshghallah, Kartik Goyal, Taylor Berg-Kirkpatrick · University of California, San Diego
- **[Nearest Neighbor Language Models for Stylistic Controllable Generation](https://aclanthology.org/2022.gem-1.25/)**\
  *GEM 2022* · Severino Trotta, Lucie Flek, Charles Welch · University of Marburg
- **[NeuroLogic A\*esque Decoding: Constrained Text Generation with Lookahead Heuristics](https://aclanthology.org/2022.naacl-main.57/)**\
  *NAACL 2022* · Ximing Lu, Sean Welleck, Peter West, et al. · Allen Institute for Artificial Intelligence
- **[Plug-and-Play Recipe Generation with Content Planning](https://aclanthology.org/2022.gem-1.19/)**\
  *EMNLP GEM Workshop 2022* · Yinhong Liu, Yixuan Su, Ehsan Shareghi, et al. · University of Cambridge
- **[Sequentially Controlled Text Generation](https://aclanthology.org/2022.findings-emnlp.509/)**\
  *Findings of EMNLP 2022* · Alexander Spangher, Xinyu Hua, Yao Ming, et al. · University of Southern California
- **[A Causal Lens for Controllable Text Generation](https://openreview.net/forum?id=kAm9By0R5ME)**\
  *NeurIPS 2021* · Zhiting Hu, Li Erran Li · University of California, San Diego
- **[A Plug-and-Play Method for Controlled Text Generation](https://aclanthology.org/2021.findings-emnlp.334/)**\
  *Findings of EMNLP 2021* · Damian Pascual, Beni Egressy, Clara Meister, et al. · ETH Zürich
- **[Controllable Generation from Pre-trained Language Models via Inverse Prompting](https://dl.acm.org/doi/10.1145/3447548.3467418)**\
  *KDD 2021* · Xu Zou, Da Yin, Qingyang Zhong, et al. · Tsinghua University
- **[Controlled Text Generation as Continuous Optimization with Multiple Constraints](https://openreview.net/forum?id=kTy7bbm-4I4)**\
  *NeurIPS 2021* · Sachin Kumar, Eric Malmi, Aliaksei Severyn, et al. · Carnegie Mellon University
- **[DExperts: Decoding-Time Controlled Text Generation with Experts and Anti-Experts](https://aclanthology.org/2021.acl-long.522/)**\
  *ACL 2021* · Alisa Liu, Maarten Sap, Ximing Lu, et al. · University of Washington
- **[FUDGE: Controlled Text Generation With Future Discriminators](https://aclanthology.org/2021.naacl-main.276/)**\
  *NAACL 2021* · Kevin Yang, Dan Klein · University of California, Berkeley
- **[GeDi: Generative Discriminator Guided Sequence Generation](https://aclanthology.org/2021.findings-emnlp.424/)**\
  *Findings of EMNLP 2021* · Ben Krause, Akhilesh Deepak Gotmare, Bryan McCann, et al. · Salesforce Research
- **[NeuroLogic Decoding: (Un)supervised Neural Text Generation with Predicate Logic Constraints](https://aclanthology.org/2021.naacl-main.339/)**\
  *NAACL 2021* · Ximing Lu, Peter West, Rowan Zellers, et al. · Allen Institute for Artificial Intelligence
- **[Plug-and-Blend: A Framework for Controllable Story Generation with Blended Control Codes](https://aclanthology.org/2021.nuse-1.7/)**\
  *Workshop on Narrative Understanding 2021* · Zhiyu Lin, Mark O. Riedl · Georgia Institute of Technology
- **[Self-Diagnosis and Self-Debiasing: A Proposal for Reducing Corpus-Based Bias in NLP](https://aclanthology.org/2021.tacl-1.84/)**\
  *TACL 2021* · Timo Schick, Sahana Udupa, Hinrich Schütze · LMU Munich
- **[Generalization through Memorization: Nearest Neighbor Language Models](https://openreview.net/forum?id=HklBjCEKvH)**\
  *ICLR 2020* · Urvashi Khandelwal, Omer Levy, Dan Jurafsky, et al. · Stanford University
- **[MEGATRON-CNTRL: Controllable Story Generation with External Knowledge Using Large-Scale Language Models](https://aclanthology.org/2020.emnlp-main.226/)**\
  *EMNLP 2020* · Peng Xu, Mostofa Patwary, Mohammad Shoeybi, et al. · The Hong Kong University of Science and Technology
- **[Plug-and-Play Conversational Models](https://aclanthology.org/2020.findings-emnlp.219/)**\
  *Findings of EMNLP 2020* · Andrea Madotto, Etsuko Ishii, Zhaojiang Lin, et al. · The Hong Kong University of Science and Technology
- **[Fast Lexically Constrained Decoding with Dynamic Beam Allocation for Neural Machine Translation](https://aclanthology.org/N18-1119/)**\
  *NAACL 2018* · Matt Post, David Vilar · Amazon Research
- **[Lexically Constrained Decoding for Sequence Generation Using Grid Beam Search](https://aclanthology.org/P17-1141/)**\
  *ACL 2017* · Chris Hokamp, Qun Liu · Dublin City University

### Evaluation

#### Evaluation and Benchmarks

- **[Analysing the Safety Pitfalls of Steering Vectors](https://aclanthology.org/2026.findings-acl.544/)**\
  *Findings of ACL 2026* · Yuxiao Li, Alina Fastowski, Efstratios Zaradoukas, et al. · Technical University of Munich
- **[Beyond Multiple Choice: Evaluating Steering Vectors for Summarization](https://aclanthology.org/2026.findings-eacl.200/)**\
  *Findings of EACL 2026* · Joschka Braun, Carsten Eickhoff, Seyed Ali Bahrainian · Health NLP Lab Tübingen
- **[Constrained Decoding Can Reverse Which Inputs Look Uncertain](https://aclanthology.org/2026.uncertainlp-main.26/)**\
  *UncertaiNLP 2026* · Mayur Parvatikar · R.V. College of Engineering
- **[Constrained Decoding: Harmful or Beneficial? Revisiting Its Impact on LLM Performance](https://arxiv.org/abs/2610.35328)**\
  *arXiv 2026* · Ngoc Trinh Hung Nguyen, Alonso Silva, Armen Aghasaryan, et al. · Télécom Paris, Institut Polytechnique de Paris
- **[Contextual Diversity Measure (CDM) for Controllable Story Generation in Large Language Models](https://aclanthology.org/2026.acl-srw.98/)**\
  *ACL (Student Research Workshop) 2026* · Richard Susilo, Hanna Suominen, Patrik Haslum · Australian National University
- **[Deconstructing Instruction-Following: A New Benchmark for Granular Evaluation of Large Language Model Instruction Compliance Abilities](https://aclanthology.org/2026.eacl-long.62/)**\
  *EACL 2026* · Alberto Purpura, Li Wang, Sahil Badyal, et al. · Capital One
- **[FairJudge: An Adaptive, Debiased, and Consistent LLM-as-a-Judge](https://proceedings.mlr.press/v306/yang26n.html)**\
  *ICML 2026* · Bo Yang, Lanfei Feng, Yunkui Chen, et al. · Zhejiang University
- **[How Controllable Are Large Language Models? A Unified Evaluation across Behavioral Granularities](https://aclanthology.org/2026.acl-long.1443/)**\
  *ACL 2026* · Ziwen Xu, Kewei Xu, Haoming Xu, et al. · Zhejiang University
- **[IF-RewardBench: Benchmarking Judge Models for Instruction-Following Evaluation](https://aclanthology.org/2026.acl-long.1092/)**\
  *ACL 2026* · Bosi Wen, Yilin Niu, Cunxiang Wang, et al. · Tsinghua University
- **[IFMTBench: A Comprehensive Benchmark for Multilingual Translation Instruction Following](https://aclanthology.org/2026.findings-emnlp.1016/)**\
  *Findings of EMNLP 2026* · Mingrui Sun, Mao Zheng, Zheng Li, et al. · Tencent
- **[Inference-Time Feedback for Reasoning Controllability in Diffusion Language Models](https://aclanthology.org/2026.acl-srw.61/)**\
  *ACL (Student Research Workshop) 2026* · Clovis Barbour, Huixin Zhan · New Mexico Institute of Mining and Technology
- **[Knowing but Not Doing: Discourse-level Constraints Adherence of Large Language Models](https://aclanthology.org/2026.findings-emnlp.1083/)**\
  *Findings of EMNLP 2026* · Zhonghua Hong, Sihang Jiang, Keyi Wang, et al. · Fudan University
- **[LIFT: Scoped Constraints for Evaluating and Training Instruction Following](https://arxiv.org/abs/2610.28819)**\
  *arXiv 2026* · Eran Goldstein, Yuval Belfer, Yonatan Belinkov, et al. · AI21 Labs
- **[Meeseeks-Multilingual: A Multi-Turn, Multi-Constraint Benchmark evaluating Multilingual Instruction-Following and Self-Correction](https://aclanthology.org/2026.findings-emnlp.2349/)**\
  *Findings of EMNLP 2026* · Jiaming Wang, Hefei Chen, Zhe Tang, et al. · Meituan
- **[Meeseeks: A Feedback-Driven, Iterative Self-Correction Benchmark evaluating LLMs' Instruction Following Capability](https://aclanthology.org/2026.findings-acl.725/)**\
  *Findings of ACL 2026* · Jiaming Wang, Yunke Zhao, Peng Ding, et al. · Meituan
- **[MulDimIF: A Multi-Dimensional Constraint Framework for Evaluating and Improving Instruction Following in Large Language Models](https://aclanthology.org/2026.findings-acl.99/)**\
  *Findings of ACL 2026* · Junjie Ye, Caishuang Huang, Zhuohan Chen, et al. · Fudan University
- **[Noisy but Valid: Robust Statistical Evaluation of LLMs with Imperfect Judges](https://proceedings.iclr.cc/paper_files/paper/2026/hash/08a67eb74bfb9ded9e949dd52973e997-Abstract-Conference.html)**\
  *ICLR 2026* · Chen Feng, Minghe Shen, Ananth Balashankar, et al. · Queen's University Belfast
- **[Steering Vectors are an Adversarial Attack Surface](https://aclanthology.org/2026.findings-emnlp.2040/)**\
  *Findings of EMNLP 2026* · Abzal Aidakhmetov, Donato Crisostomi, Tommaso Mencattini, et al. · Sapienza University of Rome
- **[CFBench: A Comprehensive Constraints-Following Benchmark for LLMs](https://aclanthology.org/2025.acl-long.1581/)**\
  *ACL 2025* · Tao Zhang, Chenglin Zhu, Yanjun Shen, et al. · Baichuan Inc.
- **[Evaluating Text Style Transfer Evaluation: Are There Any Reliable Metrics?](https://aclanthology.org/2025.naacl-srw.41/)**\
  *NAACL (Student Research Workshop) 2025* · Sourabrata Mukherjee, Atul Kr. Ojha, John P. McCrae, et al. · Charles University
- **[Generalizing Verifiable Instruction Following](https://papers.nips.cc/paper_files/paper/2025/hash/46499a0622ecf568b72d17b61e45dbd5-Abstract-Datasets_and_Benchmarks_Track.html)**\
  *NeurIPS (Datasets and Benchmarks) 2025* · Valentina Pyatkin, Saumya Malik, Victoria Graf, et al. · Allen Institute for AI
- **[Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge](https://aclanthology.org/2025.ijcnlp-long.18/)**\
  *IJCNLP-AACL 2025* · Lin Shi, Chiyu Ma, Wenhua Liang, et al. · Dartmouth College
- **[Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges](https://aclanthology.org/2025.gem-1.33/)**\
  *GEM 2025* · Aman Singh Thakur, Kartik Choudhary, Venkat Srinik Ramayapally, et al. · University of Massachusetts Amherst
- **[Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge](https://proceedings.iclr.cc/paper_files/paper/2025/hash/fdca08d371e4b6c031397909e20043bd-Abstract-Conference.html)**\
  *ICLR 2025* · Jiayi Ye, Yanbo Wang, Yue Huang, et al. · Independent Researchers
- **[Knowledge Graph Guided Evaluation of Abstention Techniques](https://aclanthology.org/2025.naacl-long.353/)**\
  *NAACL 2025* · Kinshuk Vasisht, Navreet Kaur, Danish Pruthi · Indian Institute of Science
- **[MultiChallenge: A Realistic Multi-Turn Conversation Evaluation Benchmark Challenging to Frontier LLMs](https://aclanthology.org/2025.findings-acl.958/)**\
  *Findings of ACL 2025* · Ved Sirdeshmukh, Kaustubh Deshpande, Johannes Mols, et al. · Scale AI
- **[The Effectiveness of Style Vectors for Steering Large Language Models: A Human Evaluation](https://doi.org/10.1109/ACCESS.2025.3628500)**\
  *IEEE Access 2025* · Diaoulé Diallo, Katharina Dworatzyk, Sophie F. Jentzsch, et al. · German Aerospace Center (DLR), Institute of Software Technology
- **[The Hidden Cost of Structure: How Constrained Decoding Affects Language Model Performance](https://aclanthology.org/2025.ranlp-1.124/)**\
  *RANLP 2025* · Maximilian Schall, Gerard de Melo · Hasso Plattner Institute
- **[ULTRABENCH: Benchmarking LLMs under Extreme Fine-grained Text Generation](https://aclanthology.org/2025.findings-emnlp.835/)**\
  *Findings of EMNLP 2025* · Longfei Yun, Letian Peng, Jingbo Shang · University of California, San Diego
- **[Benchmarking and Improving Compositional Generalization of Multi-aspect Controllable Text Generation](https://aclanthology.org/2024.acl-long.351/)**\
  *ACL 2024* · Tianqi Zhong, Zhaoyi Li, Quan Wang, et al. · University of Science and Technology of China
- **[Benchmarking Complex Instruction-Following with Multiple Constraints Composition](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f8c24b08b96a08ec7a7a975feea7777e-Abstract-Datasets_and_Benchmarks_Track.html)**\
  *NeurIPS (Datasets and Benchmarks) 2024* · Bosi Wen, Pei Ke, Xiaotao Gu, et al. · Tsinghua University
- **[Benchmarking Large Language Models on Controllable Generation under Diversified Instructions](https://ojs.aaai.org/index.php/AAAI/article/view/29734)**\
  *AAAI 2024* · Yihan Chen, Benfeng Xu, Quan Wang, et al. · University of Science and Technology of China
- **[COLLIE: Systematic Construction of Constrained Text Generation Tasks](https://proceedings.iclr.cc/paper_files/paper/2024/hash/a77eadda332b6d4a9ae1e0e4024555f2-Abstract-Conference.html)**\
  *ICLR 2024* · Shunyu Yao, Howard Chen, Austin W. Hanjie, et al. · Princeton University
- **[Controllable Text Generation in the Instruction-Tuning Era](https://arxiv.org/abs/2405.01490)**\
  *arXiv 2024* · Dhananjay Ashok, Barnabas Poczos · Carnegie Mellon University
- **[FOFO: A Benchmark to Evaluate LLMs' Format-Following Capability](https://aclanthology.org/2024.acl-long.40/)**\
  *ACL 2024* · Congying Xia, Chen Xing, Jiangshu Du, et al. · Salesforce Research
- **[FollowBench: A Multi-level Fine-grained Constraints Following Benchmark for Large Language Models](https://aclanthology.org/2024.acl-long.257/)**\
  *ACL 2024* · Yuxin Jiang, Yufei Wang, Xingshan Zeng, et al. · The Hong Kong University of Science and Technology (Guangzhou)
- **[InFoBench: Evaluating Instruction Following Ability in Large Language Models](https://aclanthology.org/2024.findings-acl.772/)**\
  *ACL Findings 2024* · Yiwei Qin, Kaiqiang Song, Yebowen Hu, et al. · Tencent AI Lab
- **[Multi-IF: Benchmarking LLMs on Multi-Turn and Multilingual Instructions Following](https://arxiv.org/abs/2410.15553)**\
  *arXiv 2024* · Yun He, Di Jin, Chaoqi Wang, et al. · Meta GenAI
- **[Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models](https://aclanthology.org/2024.emnlp-main.248/)**\
  *EMNLP 2024* · Seungone Kim, Juyoung Suk, Shayne Longpre, et al. · KAIST
- **[Reproducing the Metric-Based Evaluation of a Set of Controllable Text Generation Techniques](https://aclanthology.org/2024.humeval-1.12/)**\
  *HumEval 2024* · Michela Lorandi, Anya Belz · ADAPT Centre, Dublin City University
- **[UHGEval: Benchmarking the Hallucination of Chinese Large Language Models via Unconstrained Generation](https://aclanthology.org/2024.acl-long.288/)**\
  *ACL 2024* · Xun Liang, Shichao Song, Simin Niu, et al. · Renmin University of China
- **[Evaluating, Understanding, and Improving Constrained Text Generation for Large Language Models](https://arxiv.org/abs/2310.16343)**\
  *arXiv 2023* · Xiang Chen, Xiaojun Wan · Peking University
- **[G-Eval: NLG Evaluation using Gpt-4 with Better Human Alignment](https://aclanthology.org/2023.emnlp-main.153/)**\
  *EMNLP 2023* · Yang Liu, Dan Iter, Yichong Xu, et al. · Microsoft Azure AI
- **[Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911)**\
  *arXiv 2023* · Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, et al. · Google
- **[Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://papers.nips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)**\
  *NeurIPS (Datasets and Benchmarks) 2023* · Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, et al. · University of California, Berkeley
- **[CTRLEval: An Unsupervised Reference-Free Metric for Evaluating Controlled Text Generation](https://aclanthology.org/2022.acl-long.164/)**\
  *ACL 2022* · Pei Ke, Hao Zhou, Yankai Lin, et al. · Tsinghua University

#### Evaluation Metrics

- **[BERTScore: Evaluating Text Generation with BERT](https://openreview.net/forum?id=SkeHuCVFDr)**\
  *ICLR 2020* · Tianyi Zhang, Varsha Kishore, Felix Wu, et al. · Cornell University
- **[BLEURT: Learning Robust Metrics for Text Generation](https://aclanthology.org/2020.acl-main.704/)**\
  *ACL 2020* · Thibault Sellam, Dipanjan Das, Ankur P. Parikh · Google Research
- **[Long and Diverse Text Generation with Planning-based Hierarchical Variational Model](https://doi.org/10.18653/v1/D19-1321)**\
  *EMNLP-IJCNLP 2019* · Zhihong Shao, Minlie Huang, Jiangtao Wen, et al. · Tsinghua University
- **[MoverScore: Text Generation Evaluating with Contextualized Embeddings and Earth Mover Distance](https://aclanthology.org/D19-1053/)**\
  *EMNLP-IJCNLP 2019* · Wei Zhao, Maxime Peyrard, Fei Liu, et al. · Technical University of Darmstadt
- **[Texygen: A benchmarking platform for text generation models](https://doi.org/10.1145/3209978.3210080)**\
  *SIGIR 2018* · Yaoming Zhu, Sidi Lu, Lei Zheng, et al. · Shanghai Jiao Tong University
- **[A Diversity-Promoting Objective Function for Neural Conversation Models](https://aclanthology.org/N16-1014/)**\
  *NAACL 2016* · Jiwei Li, Michel Galley, Chris Brockett, et al. · Stanford University
- **[SPICE: Semantic Propositional Image Caption Evaluation](https://doi.org/10.1007/978-3-319-46454-1_24)**\
  *ECCV 2016* · Peter Anderson, Basura Fernando, Mark Johnson, et al. · Australian National University
- **[CIDEr: Consensus-Based Image Description Evaluation](https://doi.org/10.1109/CVPR.2015.7299087)**\
  *CVPR 2015* · Ramakrishna Vedantam, C. Lawrence Zitnick, Devi Parikh · Virginia Tech
- **[A Study of Translation Edit Rate with Targeted Human Annotation](https://aclanthology.org/2006.amta-papers.25/)**\
  *AMTA 2006* · Matthew Snover, Bonnie Dorr, Richard Schwartz, et al. · University of Maryland
- **[METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments](https://aclanthology.org/W05-0909/)**\
  *ACL Workshop 2005* · Satanjeev Banerjee, Alon Lavie · Carnegie Mellon University
- **[ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/)**\
  *ACL Workshop 2004* · Chin-Yew Lin · University of Southern California
- **[Automatic evaluation of machine translation quality using n-gram co-occurrence statistics](https://doi.org/10.3115/1289189.1289273)**\
  *HLT 2002* · George Doddington · National Institute of Standards and Technology
- **[Bleu: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/)**\
  *ACL 2002* · Kishore Papineni, Salim Roukos, Todd Ward, et al. · IBM Research

#### Datasets

- **[RealToxicityPrompts: Evaluating Neural Toxic Degeneration in Language Models](https://aclanthology.org/2020.findings-emnlp.301/)**\
  *Findings of EMNLP 2020* · Samuel Gehman, Suchin Gururangan, Maarten Sap, et al. · University of Washington
- **[TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification](https://aclanthology.org/2020.findings-emnlp.148/)**\
  *Findings of EMNLP 2020* · Francesco Barbieri, Jose Camacho-Collados, Leonardo Neves, et al. · Snap Inc.
- **[DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset](https://aclanthology.org/I17-1099/)**\
  *IJCNLP 2017* · Yanran Li, Hui Su, Xiaoyu Shen, et al. · Hong Kong Polytechnic University
- **[Toxic Comment Classification Challenge](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge)**\
  *Kaggle 2017* · cjadams, Jeffrey Sorensen, Julia Elliott, et al. · Jigsaw
- **[Character-level Convolutional Networks for Text Classification](https://proceedings.neurips.cc/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html)**\
  *NeurIPS 2015* · Xiang Zhang, Junbo Zhao, Yann LeCun · New York University
- **[Hidden factors and hidden topics: understanding rating dimensions with review text](https://doi.org/10.1145/2507157.2507163)**\
  *RecSys 2013* · Julian McAuley, Jure Leskovec · Stanford University
- **[Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank](https://aclanthology.org/D13-1170/)**\
  *EMNLP 2013* · Richard Socher, Alex Perelygin, Jean Y. Wu, et al. · Stanford University
- **[Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/)**\
  *ACL 2011* · Andrew L. Maas, Raymond E. Daly, Peter T. Pham, et al. · Stanford University

### Surveys

- **[A Survey of Large Language Models](https://doi.org/10.1007/s11704-026-60308-3)**\
  *Frontiers of Computer Science 2026* · Wayne Xin Zhao, Kun Zhou, Junyi Li, et al. · Renmin University of China
- **[Locate, Steer, and Improve: A Practical Survey of Actionable Mechanistic Interpretability in Large Language Models](https://aclanthology.org/2026.findings-acl.502/)**\
  *Findings of ACL 2026* · Hengyuan Zhang, Zhihao Zhang, Ercong Nie, et al. · The University of Hong Kong
- **[A recent survey on controllable text generation: A causal perspective](https://doi.org/10.1016/j.fmre.2024.01.001)**\
  *Fundamental Research 2025* · Junli Wang, Chenyang Zhang, Dongyu Zhang, et al. · Tongji University
- **[A Survey of Controllable Text Generation Using Transformer-based Pre-trained Language Models](https://doi.org/10.1145/3617680)**\
  *ACM Computing Surveys 2024* · Hanqing Zhang, Haolin Song, Shaoyu Li, et al. · Beijing Institute of Technology
- **[A Survey of Large Language Models in Finance (FinLLMs)](https://arxiv.org/abs/2402.02315)**\
  *arXiv 2024* · Jean Lee, Nicholas Stevens, Soyeon Caren Han, et al. · University of Sydney
- **[A Survey on LLM-as-a-Judge](https://arxiv.org/abs/2411.15594)**\
  *arXiv 2024* · Jiawei Gu, Xuhui Jiang, Zhichao Shi, et al. · International Digital Economy Academy
- **[Controllable Text Summarization: Unraveling Challenges, Approaches, and Prospects - A Survey](https://aclanthology.org/2024.findings-acl.93/)**\
  *Findings of ACL 2024* · Ashok Urlana, Pruthwik Mishra, Tathagato Roy, et al. · TCS Research
- **[Efficient Large Language Models: A Survey](https://openreview.net/forum?id=bsCCJHbO8A)**\
  *TMLR 2024* · Zhongwei Wan, Xin Wang, Che Liu, et al. · The Ohio State University
- **[Internal Consistency and Self-Feedback in Large Language Models: A Survey](https://arxiv.org/abs/2407.14507)**\
  *arXiv 2024* · Xun Liang, Shichao Song, Zifan Zheng, et al. · Renmin University of China
- **[How to Control Sentiment in Text Generation: A Survey of the State-of-the-Art in Sentiment-Control Techniques](https://aclanthology.org/2023.wassa-1.30/)**\
  *WASSA 2023* · Michela Lorandi, Anya Belz · Dublin City University
- **[Deep Learning for Text Style Transfer: A Survey](https://aclanthology.org/2022.cl-1.6/)**\
  *Computational Linguistics 2022* · Di Jin, Zhijing Jin, Zhiting Hu, et al. · Amazon
- **[Conditional Text Generation for Harmonious Human-Machine Interaction](https://doi.org/10.1145/3439816)**\
  *TIST 2021* · Bin Guo, Hao Wang, Yasan Ding, et al. · Northwestern Polytechnical University
- **[Exploring Controllable Text Generation Techniques](https://aclanthology.org/2020.coling-main.1/)**\
  *COLING 2020* · Shrimai Prabhumoye, Alan W Black, Ruslan Salakhutdinov · Carnegie Mellon University

### Background

- **[LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)**\
  *arXiv 2023* · Hugo Touvron, Thibaut Lavril, Gautier Izacard, et al. · Meta AI
- **[DeBERTa: Decoding-Enhanced BERT with Disentangled Attention](https://openreview.net/forum?id=XPZIaotutsD)**\
  *ICLR 2021* · Pengcheng He, Xiaodong Liu, Jianfeng Gao, et al. · Microsoft
- **[On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?](https://doi.org/10.1145/3442188.3445922)**\
  *FAccT 2021* · Emily M Bender, Timnit Gebru, Angelina McMillan-Major, et al. · University of Washington
- **[Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping](https://arxiv.org/abs/2002.06305)**\
  *arXiv 2020* · Jesse Dodge, Gabriel Ilharco, Roy Schwartz, et al. · Carnegie Mellon University
- **[Language Models are Few-Shot Learners](https://proceedings.neurips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html)**\
  *NeurIPS 2020* · Tom B. Brown, Benjamin Mann, Nick Ryder, et al. · OpenAI
- **[Revisiting Pre-Trained Models for Chinese Natural Language Processing](https://aclanthology.org/2020.findings-emnlp.58/)**\
  *Findings of EMNLP 2020* · Yiming Cui, Wanxiang Che, Ting Liu, et al. · Harbin Institute of Technology
- **[BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)**\
  *NAACL 2019* · Jacob Devlin, Ming-Wei Chang, Kenton Lee, et al. · Google
- **[DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108)**\
  *arXiv 2019* · Victor Sanh, Lysandre Debut, Julien Chaumond, et al. · Hugging Face
- **[Parameter-Efficient Transfer Learning for NLP](https://proceedings.mlr.press/v97/houlsby19a.html)**\
  *ICML 2019* · Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, et al. · Google Research
- **[RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)**\
  *arXiv 2019* · Yinhan Liu, Myle Ott, Naman Goyal, et al. · University of Washington
- **[Attention is All you Need](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)**\
  *NeurIPS 2017* · Ashish Vaswani, Noam Shazeer, Niki Parmar, et al. · Google
- **[SeqGAN: Sequence Generative Adversarial Nets with Policy Gradient](https://doi.org/10.1609/aaai.v31i1.10804)**\
  *AAAI 2017* · Lantao Yu, Weinan Zhang, Jun Wang, et al. · Shanghai Jiao Tong University
- **[Exploring the limits of language modeling](https://arxiv.org/abs/1602.02410)**\
  *arXiv 2016* · Rafal Jozefowicz, Oriol Vinyals, Mike Schuster, et al. · Google Brain
- **[Sequence Level Training with Recurrent Neural Networks](https://arxiv.org/abs/1511.06732)**\
  *ICLR 2016* · Marc'Aurelio Ranzato, Sumit Chopra, Michael Auli, et al. · Facebook AI Research
- **[Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434)**\
  *ICLR 2016* · Alec Radford, Luke Metz, Soumith Chintala · indico Research
- **[Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)**\
  *ICLR 2014* · Diederik P Kingma, Max Welling · University of Amsterdam
- **[Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://proceedings.neurips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)**\
  *NeurIPS 1999* · Richard S. Sutton, David McAllester, Satinder Singh, et al. · AT&T Labs
- **[Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735)**\
  *Neural Computation 1997* · Sepp Hochreiter, Jürgen Schmidhuber · Technical University of Munich
- **[Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0)**\
  *Nature 1986* · David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams · University of California, San Diego

<!-- PAPER_INDEX_END -->
