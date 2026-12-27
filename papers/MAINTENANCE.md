# 文献目录维护说明

本目录从原 README 整理而来。论文标题沿用英文，分类页面用于阅读，`catalog.csv` 用于维护；各页面由同一份目录生成。

## 新增与修改

1. 在 `catalog.csv` 中新增或修改一行。通过论文标题和链接查找已有记录，避免重复收录。
2. 对照论文官网、会议论文集、出版社页面或 arXiv 核对标题、作者、机构、年份、发表渠道和链接。机构使用论文署名时的单位，优先保留论文介绍页链接。
3. 选择一个主要类别；跨类别的任务和方法特点用 `tags` 补充，以分号分隔。
4. 在仓库根目录运行下列命令，更新分类页以及[英文首页](../README.md)和[中文首页](../README_zh.md)的完整文献列表。

```bash
python3 papers/build_index.py
python3 papers/build_index.py --check
```

CSV 使用 UTF-8 编码。包含逗号的字段需要双引号包裹；用电子表格软件编辑时应保持列名和字段顺序不变。生成的页面应通过修改目录后重新生成来更新。

生成脚本只替换两个首页中 `PAPER_INDEX_START` 与 `PAPER_INDEX_END` 之间的内容。类别页和首页共用一份目录。正文书目、检索基线、历次筛选记录和阅读目录一起接受检查。新增扩展阅读不需要改写正文书目。手动添加的 BibTeX 条目应当放在 `papers/references.bib`，并在总表中填入相同的引用键。

如果正式发表版本的标题和链接都发生变化，在 `notes` 中保留 `Previously listed at` 和原链接，便于检查原始清单。正文引用键沿用论文中的写法。

## 目录字段

| 字段 | 用途 |
| --- | --- |
| `title` | 论文完整标题。 |
| `authors` | 按论文署名顺序保存作者完整姓名，以英文分号分隔；页面展示前三位，超过三位时以 et al. 省略后续作者。 |
| `year` | 对应当前发表版本的四位年份；仅有预印本时使用首版年份。 |
| `venue` | 会议、期刊、工作坊或 arXiv；年份单独保存在 `year`。 |
| `category` | 下表中的一个主要类别。 |
| `affiliation` | 论文的主要参与机构，优先使用全称；多机构以英文分号分隔。首页显示首个机构，分类页保留全部已录入机构。 |
| `paper_url` | 与当前标题和发表版本对应的论文介绍页链接。 |
| `bibtex_key` | 与本仓库 `latex/bib/` 或 `papers/references.bib` 对应的引用键；尚未匹配时留空。 |
| `tags` | 可选的任务或机制标签，以分号分隔，如 `style;multi-attribute`。 |
| `verification_status` | `imported` 或 `checked`。 |
| `verified_on` | 核对日期，采用 `YYYY-MM-DD`；`checked` 必填。 |
| `authors_source` | 作者名单来源，可为本地 BibTeX 文件及引用键，或官方论文页面链接。 |
| `affiliation_source` | 机构信息来源；沿用原清单的记录指向存档，重新核实的记录指向论文首页或官方作者机构页面。 |
| `notes` | 分类理由、版本说明、尚待核对的事项或阅读备注。 |

`checked` 表示已核对标题、年份、发表渠道和论文链接，`imported` 表示沿用原清单的元数据。作者与机构的具体依据分别保存在 `authors_source` 和 `affiliation_source`；机构仍源于原清单的记录保留其来源，后续核实后更新。实质性更正同时记入 [CHANGELOG.md](CHANGELOG.md)，附上依据。

## 分类规则

| `category` 值 | 分类 |
| --- | --- |
| `training/retraining` | 重新训练与模型架构改造 |
| `training/fine-tuning` | 微调与控制目标适配 |
| `training/reinforcement-learning` | 强化学习与偏好优化 |
| `inference/prompt-engineering` | 提示工程与提示调优 |
| `inference/latent-space` | 隐空间操控与激活引导 |
| `inference/decoding-time` | 解码时干预 |
| `evaluation` | 评估研究与基准 |
| `metrics` | 正文评估指标及其出处 |
| `datasets` | 评测与训练数据集 |
| `surveys` | 综述 |
| `background` | 基础模型、学习算法及相关背景研究 |

主分类延续论文的干预位置框架。将方法归入推理阶段，并不表示其准备过程无需训练，例如软提示和辅助控制器。包含方法和评估两方面贡献的论文，按主要贡献选择一个类别，其他方面写入标签或备注。

内容控制与属性控制可作为任务标签；约束的严格程度另行说明，避免将其与 hard/soft 的不同用法混为一谈。任务标签应有论文内容依据。

扩散语言模型使用 `diffusion` 标签，按控制信号的实际介入机制归入上述六类；与综述的具体对应关系见 [FRAMEWORK.md](FRAMEWORK.md)。不要因为使用了扩散架构，就将一篇论文直接归为重新训练；也不要将一般扩散预训练或推理提分自动视为可控生成研究。

## 与正文和后续文献检索的关系

文献目录通过 `bibtex_key` 对应正文引用键。新增键沿用 `首作者姓_渠道缩写+两位年份_方法或主题名`，例如 `lee_acl25_EdiText`。已有引用键保持稳定，版本更新时通过[映射表](sources/bibtex-2026-11-04/key-map.csv)追溯来源。

[排版书目](../latex/bib/)供两个语言版本共同使用。[完整书目](searches/references.bib)提供正文全部引文的完整作者名单。[目录增补书目](references.bib)保留检索时的导出记录。这三处有重复的引用键，编译时只加载排版书目。

BibTeX 的 `year` 保留导出原值，新 key 中的年份与之对应。阅读目录仅有预印本时仍记录首发年份，因此部分 arXiv 修订版存在年份差异；两种年份均在来源记录中保留。

2026 年 11 月这次增补的实际检索、筛选及版本合并依据见 [检索记录](searches/2026-11-04/protocol.md)，纳入截止日为 **2026-11-04**。后续更新应保留当轮基线、检索日期、检索式和纳入排除决定。原 README 的导入清单可以作为检索起点，不能据此补写未发生过的检索过程。

同一研究的预印本与正式出版版本合并维护；标题改名记录别名。共享方法或数据的研究论文与演示报告如需分别保留，应在 `notes` 中交代关系，避免在正文统计中将它们视为独立的方法贡献。机构资料缺失时留空并写明依据，不能根据邮箱域名或作者当前主页推断投稿时的单位。

## 原始资料

- [原 README 文献清单](sources/readme-paper-list-original.md)
- [原语雀文献表](https://www.yuque.com/matong-an7ob/qf04ed/yzs6n19swv6pipri)

## 基准和综述补录

补入 COLLIE、InFoBench、CFBench、Multi-IF。四条均采用官方导出，引用键与正文一致。原始导出与出处见 [复核补充记录](sources/bibtex-2026-11-04-followup/README.txt)，纳入依据见 [补充筛选记录](searches/2026-11-04-followup/protocol.txt)。

文本风格迁移综述的补录记录见[相关综述导出清单](sources/bibtex-2026-11-06-surveys/manifest.csv)。各阶段的检索与核对资料见[检索记录总表](searches/README.md)。
