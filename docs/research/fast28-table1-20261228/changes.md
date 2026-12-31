# 表 1 与引言的逐句修改 · V3

[中英审阅版](review.pdf) · [双栏预览](preview.pdf) · [完整 LaTeX 补丁](proposal.patch) · [数值依据](audit.md) · [审阅记录](review.md)

**等作者确认。** 原稿的研究问题、系统假设、贡献边界和已批准结果保持不变。下文新增一组独立实验，说明在给定预算下为什么值得研究 HBF。未改动引言或背景中的 27 对中英句。

## 引言新增 6 句

位置在 [introduction.tex 第 23–24 行](../../../paper/sections/introduction.tex#L23)之后、下一节之前。原处没有这段比较，以下均为新增，无删改。上文首次定义 HBF 并说明并行读取，保留为衔接句。

```tex
High-bandwidth flash (HBF) can store the original vectors and deliver them over parallel channels when the GPU can request many pages at once~\cite{ocphbf}.
% 高带宽闪存（HBF）可以存储原始向量，并在 GPU 能够同时请求大量页面时，通过多个通道并行传回这些向量。
```

### P1 · 判定范围

```tex
In a separate experiment with 30 million vectors, only the configuration with simulated HBF reads met our completion rate target and the 10~ms limit on mean response time (\mbox{Table~\ref{tab:storage}}).
% 在另一项包含 3,000 万条向量的实验中，只有模拟 HBF 读取的配置同时满足完成速率要求和 10 ms 的平均响应时间上限（表 1）。
```

先说清表中哪种配置在 30M 时达标。将判断限定在这次实验，给出均值要求，防止读者把它和前一段的带宽模拟或首段的尾延迟目标混为一谈。

### P2 · 达标工作点

```tex
It completed 720 queries per second with a mean response time of 9.11~ms.
% 该配置每秒完成 720 条查询，平均响应时间为 9.11 ms。
```

给出同时满足两项要求的工作点。完成速率和平均响应时间来自同一配置的两次复核。

### P3 · 原向量占用

```tex
The original vectors alone fit in host DRAM, occupying 28.61 of the machine’s 31.08~GiB.
% 原始向量占 28.61 GiB，单独存放时能装入这台机器的 31.08 GiB 主机 DRAM。
```

把原始向量占用与主机物理容量并列。否则读者按每条 1,024 字节计算，会质疑表中主存不足的判断。

### P4 · 索引占用

```tex
Even if the entire 7~GiB GPU memory budget went to the index, the vectors and the rest of the index would require at least 34.80~GiB of host DRAM.
% 即使将全部 7 GiB 显存配额用于索引，向量和剩余索引仍至少需要 34.80 GiB 主机 DRAM。
```

计入未能放进显存的索引。这里给出对主存方案最有利的容量下界，避免把理论分配写成实际分配。

### P5 · NVMe 的限制

```tex
The NVMe SSD could store the data, but no tested load met both requirements in both trials.
% NVMe SSD 能存下这些数据，但没有一个已测负载能在两次试验中都满足这两项要求。
```

分别交代能否存下和能否按时返回。限定在实测负载，保留 NVMe 能容纳数据的事实。

### P6 · 小规模反例

```tex
At 1 and 10 million vectors, the highest completion rates came from GPU memory alone and host DRAM with CPU reranking, respectively.
% 在 100 万和 1,000 万条向量时，每秒完成查询数最高的配置分别为仅用 GPU 显存和使用主机 DRAM 由 CPU 精排。
```

交代更小规模下吞吐最高的配置以及 DRAM 路径的精排位置，避免把大规模的结论推广到 1M、10M。

## 新增表 1

原稿没有实验表。新段之后插入 `\input{tables/storage}`。[完整表格源码](tables/storage.tex)保留截图的横向比较和规模顺序，把 QPS 和 ms 分列。加粗只表示各行达标配置中的最高吞吐。容量不足和未通过复核分开显示。数据与截图的三处差异见[数据核对](audit.md)。

### C1–C3 · 表题

```tex
\caption{Storage configurations on nested samples of LAION-400M~\cite{laion400m}.
Each pair reports completed queries per second (QPS) and mean end-to-end response time in milliseconds, both averaged over two trials.
Bold marks the highest qualifying QPS at each scale.}
% LAION-400M 嵌套样本上的存储配置对照。
% 每对数字依次表示每秒完成的查询数（QPS）和以毫秒计的平均端到端响应时间，两项均取两次试验的平均值。
% 粗体标出各规模下达标配置中最高的 QPS。
```

依次说明数据集、统计口径和粗体含义。数据集引用仅用于交代样本来源。

### N1–N6 · 表注

**N1**　保留同一规模内、同一查询的候选集合，排除未运行的配置。

```tex
At each scale, every run reranked the same 256 candidates per query from the IVF--RaBitQ index~\cite{exrabitq}.
% 在每个规模下，每次运行都对 IVF–RaBitQ 索引为每条查询选出的同一组 256 个候选进行精排。
```

**N2**　交代真实 GPU 及显存上限。

```tex
We limited GPU memory to 7~GiB on an RTX 4060 Laptop GPU.
% 我们将 RTX 4060 Laptop GPU 的显存配额设为 7 GiB。
```

**N3**　限定 HBF 读取模型和在途微批数，和背景的接收缓冲区案例分开。

```tex
The HBF configuration simulated reads without refresh and allowed up to two microbatches in flight.
% HBF 配置模拟读取时关闭刷新，最多允许两个微批同时在途。
```

**N4**　交代独立负载、时长及预热处理。

```tex
We discarded the first 20\% of each of two independent 8~s Poisson arrival traces.
% 我们使用两条独立的 8 秒泊松到达轨迹，每条轨迹均去掉开头的 20%。
```

**N5**　区分实际到达速率、完成速率和两个窗口的响应时间要求。

```tex
Each trial required a completion rate of at least 97.5\% of the observed arrival rate and a mean response time of at most 10~ms over both the measurement interval and its second half.
% 每次试验的完成速率须至少达到实际到达速率的 97.5%，且整个测量时段和后半段的平均响应时间均须不超过 10 ms。
```

**N6**　定义两种无数字结果，防止被理解为零吞吐。

```tex
\emph{No fit} indicates insufficient memory for the vectors and index, and \emph{No pass} indicates that no tested load qualified in both trials.
% No fit 表示相应内存放不下向量和索引，No pass 表示没有已测负载能在两次试验中都达标。
```

## 排版和引用的关联修改

- [引言增量](sections/insert.tex)和[表格](tables/storage.tex)是全部正文改动。[补丁](proposal.patch)列出五个拟改文件的逐行差异。背景、参考文献原条目、独立证据页均保留。
- [新增两条书目](additions.bib)对应 [LAION-400M](https://arxiv.org/abs/2111.02114) 和 [多比特 RaBitQ](https://arxiv.org/abs/2409.09913)。前者标注数据集，后者标注检索方法。表中性能均来自项目内的实验。
- 预览把新表加入 `paper/Makefile` 的主 PDF 依赖。取消 `paper/main.tex` 参考文献前的手动换页，以便跨栏表、背景末段和参考文献共用第 2 页。该排版调整包含在待确认补丁中。

```diff
-main.pdf: sections/introduction.tex sections/background.tex
+main.pdf: sections/introduction.tex sections/background.tex tables/storage.tex
```

```diff
-  \clearpage % Keep references separate while reviewing the opening sections.
```

引言新增约 14 个排版行。表题 3 行、两行表头、3 行数据、表注 7 行。双栏预览仍为两页，标题一行，参考文献在第 2 页开始，条目由 7 条增至 9 条。原稿尚无结论节或附录。
