# T236 · 设计章已合并

[正式 PDF 第 3 页](../../../paper/main.pdf#page=3) · [设计章源码](../../../paper/sections/design.tex) · [实际源码变更](applied.patch) · [主稿校验](merged.sha256) · [任务记录](../../../tasks/T236.yaml)

作者要求把概览放在设计章的第一节并更新主稿。2026-12-29 UTC 以 T233 当前工作副本为底稿，采用 [T235 完整预览](../fast28-design-20261229/preview.pdf)的正文，包含 §3.3 两句衔接。T235 的两章预览及双语稿作为历史记录保留，后续修改以 paper/main.tex 和 main.pdf 为准。

| T235 位置 | 主稿位置 | 起始页 |
|---|---|---|
| §4 | [§4.1 System Overview](../../../paper/sections/design.tex#L1) | 3 |
| §5.1 | [§4.2 Overlapping Reads with GPU Scoring](../../../paper/sections/design.tex#L69) | 4 |
| §5.2 | [§4.3 Limiting Delays from Read Refresh](../../../paper/sections/design.tex#L143) | 4 |

[main.tex](../../../paper/main.tex#L35) 设置唯一的 §4 Design。三个小节共用一个源文件，Makefile 已添加依赖。图 2 仍是第 4 页的双槽示意占位。更新了两处中文引用和论文 README 的目录，作者补充保持原样。

Writer 合并后，Reviewer 对照旧稿、过渡、编译入口、交叉引用和渲染页复核通过。技术内容与[前一轮评分](../fast28-design-20261229/review.md)一致。按新意呈现、技术可靠性、清晰度、准确性、一致性、可读性排列，§3.3 和 §4.1 为 8/9/9/9/9/9，§4.2 和 §4.3 为 8/9/9/9/9/8。

正式目录 make verify 通过，引用、书签和编号正确，未出现越界框。全稿 6 页，第 3–5 页与审阅稿渲染一致。文献从第 6 页开始。没有新增性能实验或技术结论。下次先完善图 2，标明 A 页到齐、评分结束、C 发令和整块刷新结束之间的关系。
