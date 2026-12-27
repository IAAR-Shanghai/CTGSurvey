# BibTeX 来源与引用键同步

[返回维护说明](../../MAINTENANCE.md)

本轮将已纳入的 114 条阅读目录记录及 Residual Memory Transformer 的正式版本，整理到用户工作稿 `CTG_Survey__CSUR_/bib/`。该目录位于本仓库之外；按原八个分类文件新增 107 条、原位更新 8 条，保留已有正文 key。

- [manifest.csv](manifest.csv)：115 条引文的官方、DBLP 或 Crossref 导出地址、所选年份、目标文件和来源摘要值。
- [key-map.csv](key-map.csv)：之前的阅读目录 key 与当前工作稿 key 的对应。
- [validation.json](validation.json)：来源、键、原正文引用与参考文献编译检查。

新增 key 使用 `首作者姓_渠道缩写+两位年份_方法或主题名`，年份取导出条目的 `year`。目录中的预印本年份仍指首发年，两者的差异保存在 `catalog_year` 和 `citation_year`。

正文工作稿中的来源快照保留原始导出 key，位于 `bib/sources/2026-11-04/exports/`。本仓库 [references.bib](../../references.bib) 保留原 `latex/bib/` 尚无的引用键，使用与工作稿一致的导出条目。
