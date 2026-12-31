# 观察 1 · T213 V3.1 中英逐句稿

[论文双栏预览](preview.pdf) · [中英对照 PDF](review.pdf) · [LaTeX 插入段](observation.tex) · [完整补丁](proposal.patch) · [审稿记录](review.md) · [数据](../metrics.csv)

**待作者确认。** 作者已选“能否持续供数”为主线。独审已通过下列确切版本。提议在 [§2.1 末尾](../../../../paper/sections/background.tex#L18) 的 HAVEN 句后、§2.2 之前新增 12 句正文、图表和 4 句图表说明。这个位置原来留空，原文与原译均无删改。表号随主稿自动生成。

在图中各方法达到 Recall@10 至少 95% 的最快合格配置上，HBF 回传数据的时间最多占 41.23%。先把这个时间和 QPS 联系起来，再用一句 RUMMY 与 SPANN 的对照说明每条查询的数据量也影响吞吐。读刷新继续放在 §2.3。

## D3 · 在现有两小节之间插入图、表和正文

**INSERT · 新段落，范围 L4。** §2.1 已交代依赖与接收空间的限制，尚无横向测量。图只展示召回和吞吐，无法单独给出供数时间或有效带宽。表将它们放在同一组配置上，正文定义指标、说明适用范围并引向 §2.2。下列编号沿用初稿，按修订后的阅读顺序排列。

### 第一段 · 有多少时间在供数

**O1**　把读取与计算不重叠的条件写在首句，防止把原版流水系统和适配版混为一谈。五行供数占比均低于 50%。

~~~tex
\noindent\textbf{Observation 1.} In our simulations without overlap between HBF reads and GPU computation, all five adaptations received data for less than half the execution time at the settings in Table~\ref{tab:hbf-transfer}.
% 观察 1。在 HBF 读取与 GPU 计算不重叠的模拟中，按表中各自的配置，五种适配方法接收数据的时间均不足总执行时间的一半。
~~~

**O7**　用任一通道回传的时段并集定义分子。16 通道来自 E057，多个通道同时回传只计一次。

~~~tex
We counted an interval as HBF transfer time whenever at least one of the 16 channels returned data.
% 只要 16 个通道中至少有一个在回传数据，我们就将这段时间计入 HBF 供数时间。
~~~

**O8a**　直接给出表中最高值。SPANN 在 38.344 ms 中回传约 15.809 ms。

~~~tex
SPANN had the highest share at 41.23\% of total execution time.
% SPANN 的供数时间占比最高，为总执行时间的 41.23\%。
~~~

**O8b**　三者分别为 0.69%、1.45%、1.07%。RUMMY 的 29.66% 单列于表中。

~~~tex
For BANG, IVF--RaBitQ~\cite{exrabitq}, and FusionANNS~\cite{fusionanns}, the share was at most 1.45\%.
% BANG、IVF–RaBitQ 和 FusionANNS 的供数时间占比均不超过 1.45\%。
~~~

**O8c**　将时间占比接回每秒完成的查询数。一次一批时，传输间隔也计入端到端总时长。这是对计时方式的解释。

~~~tex
With one batch in flight, QPS depends on both transfer speed and the time between transfers.
% 一次只处理一批查询时，QPS 既取决于数据传输速度，也取决于传输之间的时间间隔。
~~~


### 第二段 · 这些数字适用于哪种执行方式

**O2**　交代同一批查询与平均延迟筛选条件。E057 按查询数加权，含尾批，未测在线组批或尾延迟达标情况。

~~~tex
Figure~\ref{fig:recall-qps} compares the methods on the same 1,024 queries with a 10~ms limit on query-weighted mean latency.
% 图中各方法使用相同的 1,024 条查询，按查询数加权的平均延迟上限为 10 ms。
~~~

**O3**　把 7 GiB 的实验配额和 3 TB/s 的接收上限限定在模拟配置内。

~~~tex
We simulated an H200-class GPU with a 7~GiB HBM limit and a 3~TB/s limit on incoming HBF data.
% 我们模拟了 H200 级 GPU，将 HBM 用量限制为 7 GiB，HBF 数据接收速率上限为 3 TB/s。
~~~

**O4**　单批在途，逐查询发读，关闭刷新。引言 B128 合并同页请求的测量另有配置。

~~~tex
We processed one batch at a time with refresh disabled and issued separate read requests for each query.
% 我们关闭刷新，一次处理一批查询，并为每条查询单独发起读请求。
~~~

**O5**　明确只移植分组策略和精排停止规则，避免把表中结果归给原论文系统。

~~~tex
We used only RUMMY's grouping strategy and only FusionANNS's stopping rule for reranking.
% 我们仅采用了 RUMMY 的分组策略和 FusionANNS 的精排停止规则。
~~~


### 第三段 · 有效带宽如何对应 QPS

**O9**　只计参与评分的原始向量，批内按 ID 去重后除以端到端总时长。引言的整页回传带宽口径不同。

~~~tex
Effective bandwidth measures the bytes of original vectors scored per second, counting each vector ID once per batch.
% 有效带宽衡量平均每秒参与评分的原始向量字节数，同一向量 ID 在每批内只计一次。
~~~

**O10**　用一句对照把有效带宽、每条查询的数据量和 QPS 关联起来。基于未舍入值，三个比值依次为 0.888268、9.002703 和 0.098667。

~~~tex
RUMMY achieved 89\% of SPANN's effective bandwidth but scored $9.0\times$ as much vector data per query, yielding only 9.9\% of SPANN's throughput.
% RUMMY 的有效带宽达到 SPANN 的 89\%，但每条查询参与评分的向量数据量是 SPANN 的 9.0 倍，因此吞吐量只有 SPANN 的 9.9\%。
~~~

**O11**　回扣 §2.1 的读依赖和接收空间，衔接 §2.2 的 HBM 分配。这里仅指出两个必要条件。

~~~tex
To sustain parallel transfers, the GPU needs independent reads ready to issue and free HBM to receive the pages.
% 为了持续并行传输，GPU 需要有可立即发起的独立读请求，还需要有空闲 HBM 来接收页面。
~~~


### 插图和表格 · 两者在源码中位于正文前

**F1–F2**　[原图](../../../../paper/figures/recall-qps/recall-qps.pdf)保持不变。图注明确召回由实际答案算得，吞吐来自模拟。LAION-30M 是项目从 LAION-400M 取出的子集。说明折线和空心点，避免读者把连线当作额外测点。

~~~tex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/recall-qps/recall-qps.pdf}
  \caption{Measured Recall@10 and simulated throughput in queries per second (QPS) for five HBF adaptations on LAION-30M, a subset of 30 million vectors from LAION-400M~\cite{laion400m}.
  Lines connect Pareto-optimal settings for each method, and open markers show other feasible settings.}
  % 五种 HBF 适配方法在 LAION-30M 上实测的 Recall@10 和模拟的每秒查询数（QPS）。LAION-30M 是从 LAION-400M 中选取的 3,000 万条向量组成的子集。
  % 折线连接各方法的帕累托最优配置，空心标记表示其他可行配置。
  \label{fig:recall-qps}
\end{figure}
~~~

**T1、O6a**　表题明示下限和批宽选择。先按 7 GiB 和 10 ms 均值限制筛选，再取各方法过召回门槛的最高模拟 QPS。图中 BANG 固定批宽 160，SPANN 的 160 来自独立调优。

~~~tex
\begin{table}[!t]
  \centering
  \caption{Each method's fastest tested setting at or above the 95\% Recall@10 threshold in Figure~\ref{fig:recall-qps}.
  We fixed BANG's batch size at 160 and tuned the batch size for each search setting of the other methods.}
  % 图中各方法达到或超过 95\% Recall@10 门槛时最快的已测配置。
  % 我们将 BANG 的批宽固定为 160，为其他方法的每个搜索配置分别调节批宽。
  \label{tab:hbf-transfer}
  \small
  \setlength{\tabcolsep}{3pt}
  \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}
    \toprule
    Method & Batch & QPS & \shortstack[r]{Effective\\bandwidth\\(GB/s)} & \shortstack[r]{HBF\\transfer\\time (\%)}\\
    % 方法、批宽、每秒完成的查询数、有效带宽（GB/s）、HBF 供数时间占比。
    \midrule
    SPANN       & 160 & 26,706 & 836.03 & 41.23\\
    BANG        & 160 & 25,474 &   2.25 &  0.69\\
    IVF--RaBitQ & 120 & 11,879 &   3.11 &  1.45\\
    FusionANNS  &  96 & 10,703 &   1.05 &  1.07\\
    RUMMY       &  16 &  2,635 & 742.62 & 29.66\\
    \bottomrule
  \end{tabular*}
\end{table}
~~~

## 其余改动与保留项

**D1 · L1 REPLACE**　[main.tex 第 3 行](../../../../paper/main.tex#L3) 为原图导入提供 graphicx。原行和新行依次如下。

~~~tex
\usepackage{booktabs,amsmath}
~~~

~~~tex
\usepackage{booktabs,amsmath,graphicx}
~~~

**D2 · L1 REPLACE**　[Makefile 第 11 行](../../../../paper/Makefile#L11) 将原图列入正文依赖。改图后执行 make 即可更新正文。原行和新行依次如下。

~~~makefile
             sections/introduction.tex sections/background.tex
~~~

~~~makefile
             sections/introduction.tex sections/background.tex figures/recall-qps/recall-qps.pdf
~~~

**D4 · INSERT**　[references.bib 末尾](../../../../paper/references.bib#L74)原无这两个条目，追加 [laion400m 和 exrabitq](additions.bib)。两条均与 T201 的待确认稿相同，未来合并时只保留一份。其余引文复用已有条目。

**KEEP · L0**　原 T199.01–16、标题、图文件、数据、绘图脚本、插图示例、独立证据页源文件及现有参考文献均保留。不合并另一项待确认的引言提案 T201。独审只覆盖这次新增文字和配套改动。主文从 1 页增至 2 页，参考文献独立排在第 3 页。
