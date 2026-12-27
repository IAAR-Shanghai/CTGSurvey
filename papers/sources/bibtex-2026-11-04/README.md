# BibTeX 来源与引用键同步

[返回维护说明](../../MAINTENANCE.md)

本次核对覆盖 114 条目录记录和 Residual Memory Transformer 的正式版本。[八个分类文件](../../../latex/bib/)共新增 107 条，原位更新 8 条，保留已有正文引用键。

- [manifest.csv](manifest.csv)：115 条引文的官方、DBLP 或 Crossref 导出地址、所选年份、目标文件和来源摘要值。
- [key-map.csv](key-map.csv)：之前的阅读目录 key 与正文 key 的对应。
- [validation.json](validation.json)：来源、键、原正文引用与参考文献编译检查。

新增 key 使用 `首作者姓_渠道缩写+两位年份_方法或主题名`，年份取导出条目的 `year`。目录中的预印本年份仍指首发年，两者的差异保存在 `catalog_year` 和 `citation_year`。

[目录增补书目](../../references.bib)保留检索时导出的条目。引用综述中的文献时，可使用[完整书目](../../searches/references.bib)。
