# 背景与研究动机拆章对照

[正式论文](../../../paper/main.pdf) · [双语校读](bilingual.pdf) · [审阅记录](README.md) · [完整补丁](applied.patch) · [更改前备份](before.tar.gz)

按读者第一次遇到概念的顺序对照。原稿为 T228，现稿为 T229。以旧稿和两个新文件的实际行号为准，中文随英文保留。每组均已通过独立复核。

## S0 · L5 拆章与编译依赖

原文件把两项观察放在同一个小节，并用第三小节列出两项挑战。按作者要求将背景和研究动机分成独立章节。保留背景标签，增加动机标签和构建依赖。引言、表 1、参考文献库、版式与独立证据页保持原样。

原稿 main.tex L29–30

~~~tex
  \section{Background and Motivation}\label{sec:background}
  \input{sections/background}
~~~

[现稿 main.tex L29–34](../../../paper/main.tex#L29)

~~~tex
  \section{Background}\label{sec:background}
  % 背景
  \input{sections/background}
  \section{Motivation}\label{sec:motivation}
  % 研究动机
  \input{sections/motivation}
~~~

原稿 Makefile L10–12

~~~makefile
MAIN_SRC  := Makefile main.tex usenix.sty references.bib \
             sections/introduction.tex sections/background.tex \
             tables/storage.tex figures/recall-qps/recall-qps.pdf
~~~

[现稿 Makefile L10–12](../../../paper/Makefile#L10)

~~~makefile
MAIN_SRC  := Makefile main.tex usenix.sty references.bib \
             sections/introduction.tex sections/background.tex sections/motivation.tex \
             tables/storage.tex figures/recall-qps/recall-qps.pdf
~~~

## B1 · L4 先解释 GPU 近似检索，再限定本文的存放方式

补上候选筛选可能遗漏真实近邻与 GPU 并行精排的关系。把召回指标放在返回结果旁边。说明图检索和列表检索何时能确定页地址。参考 [BANG §IV.H](https://arxiv.org/pdf/2401.11324#page=8) 以及 [SPANN §3](https://proceedings.neurips.cc/paper_files/paper/2021/file/299dc35e747eb77177d9cea10a802da2-Paper.pdf#page=4)。

原稿 sections/background.tex L1–20

~~~tex
% Chinese translations are author notes.
\subsection{Background}
% 背景
\noindent\textbf{From a query to page reads.}
% 从查询到读页。
In the GPU reranking path we study, HBF stores the original vectors in pages, and HBM holds an index for selecting candidates.
% 在本文研究的 GPU 精排路径中，HBF 按页存放原始向量，HBM 存放用于筛选候选的索引。
The GPU fetches candidate vectors into HBM, computes their distances to the query, and returns the ten closest candidates.
% GPU 把候选向量取回 HBM，计算它们与查询向量的距离，返回距离最近的十个候选。
Recall@10 measures the fraction of the ten true nearest neighbors that the search returns, averaged over queries.
% Recall@10 衡量检索结果覆盖十个真实最近邻的比例，并在所有查询上取平均。

The index determines when the GPU can identify the pages it needs.
% 索引决定了 GPU 何时能确定所需页面。
In graph search, the GPU often needs the neighbors on one page to decide which pages to fetch next~\cite{bang}.
% 图检索时，GPU 往往要先读出一页中的邻居，才能决定接下来要取哪些页。
In list search, the GPU selects clusters by comparing the query with their representative vectors, or cluster heads~\cite{spann}.
% 在列表检索中，GPU 通过比较查询向量和各簇的代表向量（聚类中心）来选出要检索的簇。
It can then request many pages from the selected lists at once.
% 此后，GPU 可以一次请求所选列表中的许多页面。
~~~

[现稿 sections/background.tex L1–22](../../../paper/sections/background.tex#L1)

~~~tex
% Chinese translations are author notes.
\subsection{Approximate Vector Search on GPUs}
% GPU 上的近似向量检索
An ANNS index selects candidates for each query but can miss true neighbors.
% 近似最近邻检索索引为每条查询筛选候选，但可能遗漏真实最近邻。
A GPU can rerank candidates in parallel using distances from the query to their original vectors~\cite{bang}.
% GPU 可以依据查询向量与各候选原始向量之间的距离，并行对候选进行精排。
We return the ten closest candidates.
% 我们的检索服务返回距离最近的十个候选。
Recall@10 is the fraction of the ten true nearest neighbors returned, averaged over queries.
% Recall@10 衡量返回结果覆盖十个真实最近邻的比例，并在所有查询上取平均。

In our setting, HBM holds the index and receives pages of original vectors from HBF.
% 在本文研究的场景中，HBM 存放索引并接收从 HBF 传回的原始向量页。
The index determines which pages the GPU can request together.
% 索引决定了 GPU 能同时请求哪些页面。
Graph search often needs neighbor IDs from one page to select the next pages~\cite{bang}.
% 图检索往往需要先读出一页中的邻居 ID，才能确定接下来要读哪些页。
List search compares the query with cluster heads, the vectors representing the lists~\cite{spann}.
% 列表检索将查询向量与各列表的代表向量（聚类中心）比较。
The GPU can request many pages from the selected lists at once.
% GPU 可以一次请求所选列表中的许多页面。
~~~

## B2 · L1 高带宽闪存独立成节

将原先的段首标题提升到与 GPU 检索同级。正文原 L24–38 与现 L26–40 逐字相同，完整保留感测前提和整页例子。

原稿 sections/background.tex L22–23

~~~tex
\noindent\textbf{Parallel reads.}
% 并行读取。
~~~

[现稿 sections/background.tex L24–25](../../../paper/sections/background.tex#L24)

~~~tex
\subsection{High-Bandwidth Flash}
% 高带宽闪存
~~~

## B3 · L4 把刷新约束与已有方法放在同一小节

先交代读干扰和主机发令限制，再说明 FLINT 和 HBFresh 的处理方式，避免问题定义被文献介绍打断。压缩复制示例与引文衔接，让两项工作都能完整放在背景页。

原稿 sections/background.tex L40–51

~~~tex
\noindent\textbf{Read refresh.}
% 读刷新。
Each die contains many blocks of flash pages.
% 每个裸片包含多个闪存块，每块由多个页面组成。
Repeated reads of popular vectors can cause errors in other pages of the same block, an effect called read disturb~\cite{readdisturb}.
% 反复读取热门向量可能使同一块中的其他页面出错，这种现象称为读干扰。
To protect the data, a refresh can copy the block's valid data to a new block~\cite{readdisturb}.
% 为了保护数据，刷新时可以将该块的有效数据复制到新块。
Under the Open Compute Project's HBF specification v0.7.0, the host schedules refreshes based on a device-specific read threshold for each block~\cite{ocphbf}.
% 根据开放计算项目的 HBF 规范 v0.7.0，主机依据设备规定的块读取次数阈值安排刷新。
The host must avoid issuing refresh and read commands to the same die at the same time.
% 主机不得同时向同一裸片发出刷新和读取命令。
~~~

原稿 sections/background.tex L232–235

~~~tex
To reduce refresh interference during inference, FLINT adds a plane to each die to handle refresh writes~\cite{flint}.
% 为减少刷新对推理的干扰，FLINT 为每个裸片增加一个平面，用于执行刷新写入。
HBFresh selectively rewrites pages, schedules garbage collection, and spreads writes across dies to preserve read parallelism~\cite{hbfresh}.
% HBFresh 选择性地重写页面，安排垃圾回收，并将写入分散到多个裸片，以保留读取并行性。
~~~

[现稿 sections/background.tex L42–60](../../../paper/sections/background.tex#L42)

~~~tex
\subsection{Read Disturb and Refresh}
% 读干扰与读刷新
Each die contains many blocks of flash pages.
% 每个裸片包含多个闪存块，每块由多个页面组成。
Repeated reads of popular vectors can cause errors in other pages of the same block, an effect called read disturb~\cite{readdisturb}.
% 反复读取热门向量可能使同一块中的其他页面出错，这种现象称为读干扰。
A refresh can protect valid data by copying it to a new block~\cite{readdisturb}.
% 刷新可以将有效数据复制到新块以保护数据。
Under the Open Compute Project's HBF specification v0.7.0, the host schedules refreshes based on a device-specific read threshold for each block~\cite{ocphbf}.
% 根据开放计算项目的 HBF 规范 v0.7.0，主机依据设备规定的块读取次数阈值安排刷新。
The host must avoid issuing refresh and read commands to the same die at the same time.
% 主机不得同时向同一裸片发出刷新和读取命令。

\begin{samepage}
For inference, FLINT adds a plane to each die for refresh writes~\cite{flint}.
% 在推理场景中，FLINT 为每个裸片增加一个平面来承接刷新写入。
HBFresh selectively rewrites pages, schedules garbage collection, and spreads writes across dies to preserve read parallelism~\cite{hbfresh}.
% HBFresh 选择性地重写页面，安排垃圾回收，并将写入分散到多个裸片，以保留读取并行性。
\par\end{samepage}
~~~

## M1 · L4 把观察 1 及其证据独立成节

新标题直接指出单看带宽的不足。图 1 和表 2 连同图注与标签从原 L56–87 原样移至新 L5–36。既有工作、方法范围、条件和观测句保持原文。将两种仅采用部分机制的适配另起一段，避免跨栏截断。

原稿 sections/background.tex L53–54

~~~tex
\subsection{Motivation}
% 研究动机
~~~

[现稿 sections/motivation.tex L1–3](../../../paper/sections/motivation.tex#L1)

~~~tex
% Chinese translations are author notes.
\subsection{Why Bandwidth Alone Is Insufficient}
% 为什么仅靠带宽还不够
~~~

原稿 sections/background.tex L89–135

~~~tex
Ko et al.\ studied how read dependencies and batching affect retrieval on HBF~\cite{retrieval}.
% Ko 等人研究了读取依赖和组批如何影响 HBF 上的检索。
HAVEN moves reranking near HBF to avoid sending the original vectors back to HBM~\cite{haven}.
% HAVEN 将精排移到 HBF 附近，从而省去将原始向量传回 HBM 的开销。
When the GPU reranks candidates, what fraction of time does HBF spend returning data, and how much vector data does the GPU score per query?
% 当 GPU 负责精排时，HBF 回传数据的时间占比有多大，GPU 每条查询需要为多少向量数据评分？

Figure~\ref{fig:recall-qps} compares five HBF adaptations using the same 1,024 held-out queries against LAION-30M.
% 图中使用同一组 1,024 条留出查询，比较五种 HBF 适配方法在 LAION-30M 上的表现。
BANG follows a graph, while SPANN reads selected lists.
% BANG 沿图检索，SPANN 读取选中的列表。
IVF--RaBitQ filters candidates using compressed codes~\cite{exrabitq}.
% IVF–RaBitQ 使用压缩码筛选候选。
We also tested IVF--RaBitQ with only the stopping rule for reranking from FusionANNS~\cite{fusionanns}.
% 我们还测试了一种 IVF–RaBitQ 变体，其中只引入了 FusionANNS 的精排停止规则。
RUMMY overlaps transfers from host memory with GPU scoring~\cite{rummy}, and our HBF adaptation retains only its grouping strategy.
% RUMMY 让从主存传输数据与 GPU 评分重叠进行，我们的 HBF 适配版仅保留其分组策略。

We simulated an H200-class GPU with a 7~GiB HBM budget and an HBF page sensing time of $2\,\mu$s.
% 我们模拟了 H200 级 GPU，将 HBM 配额设为 7 GiB，HBF 每页感测时间设为 2 微秒。
The GPU could receive up to 3~TB/s from HBF.
% GPU 从 HBF 接收数据的速率上限为 3 TB/s。
We processed one batch at a time, issued separate reads for each query, and disabled refresh.
% 我们一次处理一批查询，为每条查询单独发起读取，并关闭刷新。

We computed throughput in queries per second (QPS) over the full run and kept settings with a query-weighted mean batch service time of at most 10~ms.
% 我们按整次运行计算每秒完成的查询数（QPS），保留按查询数加权的平均批次服务时间不超过 10 ms 的配置。
Table~\ref{tab:hbf-transfer} reports each method's highest QPS at or above 95\% Recall@10.
% 表中列出各方法在 Recall@10 至少为 95\% 时达到的最高 QPS。

\noindent\textbf{Observation 1.} Without overlap between HBF reads and GPU computation, HBF returned data for less than half the execution time in all five cases.
% 观察 1。在 HBF 读取与 GPU 计算不重叠的条件下，表中五种配置的 HBF 供数时间均不到总执行时间的一半。
We counted an interval as HBF transfer time whenever at least one of the 16 channels returned data.
% 只要 16 个通道中至少有一个在回传数据，我们就将这段时间计入 HBF 供数时间。
SPANN had the highest share at 41.23\% of total execution time.
% SPANN 的供数时间占比最高，为总执行时间的 41.23\%。
For BANG, IVF--RaBitQ, and FusionANNS, the share was at most 1.45\%.
% BANG、IVF–RaBitQ 和 FusionANNS 的供数时间占比均不超过 1.45\%。
With one batch in flight, QPS depends on both transfer speed and the time between transfers.
% 一次只处理一批查询时，QPS 既取决于数据传输速度，也取决于传输之间的时间间隔。

Throughput also depends on how much vector data the GPU scores per query.
% 吞吐量还取决于 GPU 为每条查询评分的向量数据量。
Effective bandwidth measures the bytes of original vectors scored per second, counting each vector ID once per batch.
% 有效带宽衡量平均每秒参与评分的原始向量字节数，同一向量 ID 在每批内只计一次。
RUMMY achieved 89\% of SPANN's effective bandwidth but scored $9.0\times$ as much vector data per query, yielding only 9.9\% of SPANN's throughput.
% RUMMY 的有效带宽达到 SPANN 的 89\%，但每条查询参与评分的向量数据量是 SPANN 的 9.0 倍，因此吞吐量只有 SPANN 的 9.9\%。
~~~

[现稿 sections/motivation.tex L38–87](../../../paper/sections/motivation.tex#L38)

~~~tex
Ko et al.\ studied how read dependencies and batching affect retrieval on HBF~\cite{retrieval}.
% Ko 等人研究了读取依赖和组批如何影响 HBF 上的检索。
HAVEN moves reranking near HBF to avoid sending the original vectors back to HBM~\cite{haven}.
% HAVEN 将精排移到 HBF 附近，从而省去将原始向量传回 HBM 的开销。
When the GPU reranks candidates, what fraction of time does HBF spend returning data, and how much vector data does the GPU score per query?
% 当 GPU 负责精排时，HBF 回传数据的时间占比有多大，GPU 每条查询需要为多少向量数据评分？

Figure~\ref{fig:recall-qps} compares five HBF adaptations using the same 1,024 held-out queries against LAION-30M.
% 图中使用同一组 1,024 条留出查询，比较五种 HBF 适配方法在 LAION-30M 上的表现。
BANG follows a graph, while SPANN reads selected lists.
% BANG 沿图检索，SPANN 读取选中的列表。
IVF--RaBitQ filters candidates using compressed codes~\cite{exrabitq}.
% IVF–RaBitQ 使用压缩码筛选候选。

We also tested IVF--RaBitQ with only the stopping rule for reranking from FusionANNS~\cite{fusionanns}.
% 我们还测试了一种 IVF–RaBitQ 变体，其中只引入了 FusionANNS 的精排停止规则。
RUMMY overlaps transfers from host memory with GPU scoring~\cite{rummy}, and our HBF adaptation retains only its grouping strategy.
% RUMMY 让从主存传输数据与 GPU 评分重叠进行，我们的 HBF 适配版仅保留其分组策略。

We simulated an H200-class GPU with a 7~GiB HBM budget and an HBF page sensing time of $2\,\mu$s.
% 我们模拟了 H200 级 GPU，将 HBM 配额设为 7 GiB，HBF 每页感测时间设为 2 微秒。
The GPU could receive up to 3~TB/s from HBF.
% GPU 从 HBF 接收数据的速率上限为 3 TB/s。
We processed one batch at a time, issued separate reads for each query, and disabled refresh.
% 我们一次处理一批查询，为每条查询单独发起读取，并关闭刷新。

We computed throughput in queries per second (QPS) over the full run and kept settings with a query-weighted mean batch service time of at most 10~ms.
% 我们按整次运行计算每秒完成的查询数（QPS），保留按查询数加权的平均批次服务时间不超过 10 ms 的配置。
Table~\ref{tab:hbf-transfer} reports each method's highest QPS at or above 95\% Recall@10.
% 表中列出各方法在 Recall@10 至少为 95\% 时达到的最高 QPS。

\begin{samepage}
\noindent\textbf{Observation 1.} Without overlap between HBF reads and GPU computation, HBF returned data for less than half the execution time in all five cases.
% 观察 1。在 HBF 读取与 GPU 计算不重叠的条件下，表中五种配置的 HBF 供数时间均不到总执行时间的一半。
We counted an interval as HBF transfer time whenever at least one of the 16 channels returned data.
% 只要 16 个通道中至少有一个在回传数据，我们就将这段时间计入 HBF 供数时间。
SPANN had the highest share at 41.23\% of total execution time.
% SPANN 的供数时间占比最高，为总执行时间的 41.23\%。
For BANG, IVF--RaBitQ, and FusionANNS, the share was at most 1.45\%.
% BANG、IVF–RaBitQ 和 FusionANNS 的供数时间占比均不超过 1.45\%。
With one batch in flight, QPS depends on both transfer speed and the time between transfers.
% 一次只处理一批查询时，QPS 既取决于数据传输速度，也取决于传输之间的时间间隔。
\par\end{samepage}

Throughput also depends on how much vector data the GPU scores per query.
% 吞吐量还取决于 GPU 为每条查询评分的向量数据量。
Effective bandwidth measures the bytes of original vectors scored per second, counting each vector ID once per batch.
% 有效带宽衡量平均每秒参与评分的原始向量字节数，同一向量 ID 在每批内只计一次。
RUMMY achieved 89\% of SPANN's effective bandwidth but scored $9.0\times$ as much vector data per query, yielding only 9.9\% of SPANN's throughput.
% RUMMY 的有效带宽达到 SPANN 的 89\%，但每条查询参与评分的向量数据量是 SPANN 的 9.0 倍，因此吞吐量只有 SPANN 的 9.9\%。
~~~

## M2 · L4 把观察 2 及其证据独立成节

标题强调读刷新影响精排。先定义本次 SPANN 模拟需要等到齐的候选页，再给出观察和表 3。调整浮动位置，避免表 3 插入观察 1。除了段落控制命令，原表体、统计口径和测量句保持原文。

原稿 sections/background.tex L137–155

~~~tex
\begin{samepage}
Even while HBF returns data, the GPU may still be waiting for a particular page.
% 即便 HBF 正在回传数据，GPU 仍可能在等待某一页。
To examine how refresh affects this wait, we ran a separate SPANN simulation on LAION-30M.
% 为考察刷新对这种等待的影响，我们在 LAION-30M 上单独模拟了 SPANN。
\par\end{samepage}

In this experiment, each batch's candidate pages form groups that the GPU scores separately.
% 在该实验中，每批查询的候选页分成若干组，GPU 分组评分。
In our SPANN implementation, the GPU starts scoring a group only after its last page arrives.
% 在我们的 SPANN 实现中，一组候选的最后一页到达后，GPU 才能开始给这组候选打分。

\noindent\textbf{Observation 2.} In this search, a refresh on one die can delay scoring for an entire group.
% 观察 2。在这条检索路径上，一个裸片上的刷新就可能推迟整组候选的评分。
If a refresh blocks the read for the last missing page, the group must wait even as other dies return data.
% 如果刷新阻止了对最后一页的读取，其他裸片即使仍在回传数据，这一组也得等待。
All 64 groups needed pages from all 64 simulated dies.
% 64 个精排组中的每一组都需要从全部 64 个模拟裸片读取页面。

~~~

[现稿 sections/motivation.tex L89–107](../../../paper/sections/motivation.tex#L89)

~~~tex
\subsection{Read Refresh Can Delay Reranking}
% 读刷新可能延迟精排
Even while HBF returns data, the GPU may still be waiting for a particular page.
% 即便 HBF 正在回传数据，GPU 仍可能在等待某一页。
To examine how refresh affects this wait, we ran a separate SPANN simulation on LAION-30M.
% 为考察刷新对这种等待的影响，我们在 LAION-30M 上单独模拟了 SPANN。

In this experiment, each batch's candidate pages form groups that the GPU scores separately.
% 在该实验中，每批查询的候选页分成若干组，GPU 分组评分。
In our SPANN implementation, the GPU starts scoring a group only after its last page arrives.
% 在我们的 SPANN 实现中，一组候选的最后一页到达后，GPU 才能开始给这组候选打分。

\noindent\textbf{Observation 2.} In this search, a refresh on one die can delay scoring for an entire group.
% 观察 2。在这条检索路径上，一个裸片上的刷新就可能推迟整组候选的评分。
If a refresh blocks the read for the last missing page, the group must wait even as other dies return data.
% 如果刷新阻止了对最后一页的读取，其他裸片即使仍在回传数据，这一组也得等待。
All 64 groups needed pages from all 64 simulated dies.
% 64 个精排组中的每一组都需要从全部 64 个模拟裸片读取页面。

~~~

原稿 sections/background.tex L156–156

~~~tex
\begin{table}[t]
~~~

[现稿 sections/motivation.tex L108–108](../../../paper/sections/motivation.tex#L108)

~~~tex
\begin{table}[ht]
~~~

表 3 的其余内容从原 L157–182 原样移至新 L109–134。原 L184–204 的控制条件和结果移至新 L136–158，只增加同页排版设置。

原稿 sections/background.tex L195–204

~~~tex
With 2~ms pauses, the 256 batch instances took 716.61~ms in total.
% 每次暂停 2 ms 时，累计重放的 256 批查询共用时 716.61 ms。
The 237 pauses totaled 474~ms across dies, just 1.03\% of the 64 dies' combined time.
% 237 个暂停时段共计 474 ms，仅占 64 个裸片累计时间的 1.03\%。
Compared with refresh disabled, GPU wait rose from 0.104 to 1.148~ms per batch and throughput fell by 35.22\%.
% 与关闭刷新时相比，GPU 每批平均等页时间从 0.104 ms 增至 1.148 ms，吞吐量下降了 35.22\%。
Of the 95 batch instances that triggered no refresh, 45 took over 1~ms longer than their counterparts with refresh disabled.
% 在自身未触发刷新的 95 批查询中，45 批相较关闭刷新时对应批次的延迟增幅超过 1 ms。
With a 4~ms pause, mean query latency was 7.65~ms and the 99th percentile reached 12.40~ms.
% 每次暂停 4 ms 时，查询延迟均值为 7.65 ms，第 99 百分位达到 12.40 ms。
~~~

[现稿 sections/motivation.tex L147–158](../../../paper/sections/motivation.tex#L147)

~~~tex
\begin{samepage}
With 2~ms pauses, the 256 batch instances took 716.61~ms in total.
% 每次暂停 2 ms 时，累计重放的 256 批查询共用时 716.61 ms。
The 237 pauses totaled 474~ms across dies, just 1.03\% of the 64 dies' combined time.
% 237 个暂停时段共计 474 ms，仅占 64 个裸片累计时间的 1.03\%。
Compared with refresh disabled, GPU wait rose from 0.104 to 1.148~ms per batch and throughput fell by 35.22\%.
% 与关闭刷新时相比，GPU 每批平均等页时间从 0.104 ms 增至 1.148 ms，吞吐量下降了 35.22\%。
Of the 95 batch instances that triggered no refresh, 45 took over 1~ms longer than their counterparts with refresh disabled.
% 在自身未触发刷新的 95 批查询中，45 批相较关闭刷新时对应批次的延迟增幅超过 1 ms。
With a 4~ms pause, mean query latency was 7.65~ms and the 99th percentile reached 12.40~ms.
% 每次暂停 4 ms 时，查询延迟均值为 7.65 ms，第 99 百分位达到 12.40 ms。
\par\end{samepage}
~~~

## P1 · L4 以两项观察说明同一个受约束的服务问题

原末节分别提问，缺少对持续吞吐目标和全部约束的集中说明。新稿明确 HBM 总预算、Recall@10 下限、尾延迟上限和完成必要刷新的要求。保留联合调优与分别调优的比较，以及何时安排刷新的问题。末句分别解释接收空间容量和复用时机。

原稿 sections/background.tex L206–231

~~~tex
\begin{samepage}
\subsection{Challenges}
% 挑战
Sustaining throughput under recall and tail latency constraints requires both parallel reads and timely delivery of the pages needed for reranking.
% 要在召回率和尾延迟约束下维持吞吐，系统既要并行读取，也要及时交付精排所需的页面。

\noindent\textbf{Challenge 1. Balance read parallelism and work per query.}
% 挑战 1。权衡读取并行度与单条查询的工作量。
Reading more lists exposes more pages at once, but the GPU may have to score more vectors per query.
% 读取更多列表能一次确定更多页面，但也可能增加每条查询需要评分的向量数。
A larger batch offers independent reads across queries without widening each search.
% 扩大批量可以利用查询间相互独立的读取，无需扩大单条查询的检索范围。
The returning pages compete for HBM space with the filtering index.
% 回传的页面与筛选索引争用 HBM 空间。
A larger index can reduce the number of pages to fetch at the cost of less space to receive them in parallel.
% 扩大索引可能减少需要取回的页数，代价是可用于并行接收页面的空间变少。
With the same HBM limit, recall target, and tail latency limit, can tuning index size and read concurrency together sustain higher throughput than tuning them separately?
% 在相同的 HBM 配额、召回率目标和尾延迟上限下，联合调优索引大小与读取并发度能否比分别调优获得更高的持续吞吐？
\par\end{samepage}

\noindent\textbf{Challenge 2. Limit reranking delays during refresh.}
% 挑战 2。减少刷新期间的精排等待。
For GPU reranking, the cost of a pause depends on which page it delays.
% 对 GPU 精排而言，暂停的代价取决于它延迟了哪一页。
While a group waits for its last page, the pages already in HBM still occupy space that other queries could use.
% 当一组候选等待最后一页时，已到达 HBM 的页面仍占用其他查询可以使用的空间。
~~~

原稿 sections/background.tex L236–237

~~~tex
For ANNS, how can the host complete every required refresh while minimizing the time the GPU waits for the last page of each group?
% 在 ANNS 中，主机如何在完成所有必要刷新的同时，尽量缩短 GPU 等待每组最后一页的时间？
~~~

[现稿 sections/motivation.tex L160–185](../../../paper/sections/motivation.tex#L160)

~~~tex
\subsection{Problem Formulation and Motivation}
% 问题定义与研究动机
Our goal is to maximize sustained QPS for a fixed HBM budget while meeting a minimum Recall@10 and an upper bound on tail latency.
% 我们的目标是在给定 HBM 配额、Recall@10 下限和尾延迟上限的条件下，最大化持续吞吐量。
The service must also complete every required refresh.
% 检索服务还必须完成所有必要的刷新。

Similar effective bandwidth can yield very different QPS when searches score different amounts of vector data per query (Observation~1).
% 在有效带宽相近时，若每条查询参与评分的向量数据量不同，吞吐量仍可能相差很大（观察 1）。
Reading more lists exposes more pages at once, but the GPU may have to score more vectors per query.
% 读取更多列表能一次确定更多页面，但也可能增加每条查询需要评分的向量数。
A larger batch offers independent reads across queries without widening each search.
% 扩大批量可以利用查询间相互独立的读取，无需扩大单条查询的检索范围。
The returning pages compete for HBM space with the filtering index.
% 回传的页面与筛选索引争用 HBM 空间。
A larger index can reduce the number of pages to fetch at the cost of less space to receive them in parallel.
% 扩大索引可能减少需要取回的页数，代价是可用于并行接收页面的空间变少。
Can tuning index size and read concurrency together sustain higher QPS than tuning them separately under these constraints?
% 在这些约束下，联合调优索引大小与读取并发度能否比分别调优获得更高的持续吞吐量？

The host must also decide when to refresh each block to limit the wait for the last page of a group (Observation~2).
% 主机还需决定何时刷新各个块，以缩短等待每组最后一页的时间（观察 2）。
While a group waits for its last page, the pages already in HBM still occupy space that other queries could use.
% 当一组候选等待最后一页时，已到达 HBM 的页面仍占用其他查询可以使用的空间。
Index size limits how many pages fit in HBM at once, and refresh timing can affect how soon the GPU can reuse that space for new reads.
% 索引大小限制了 HBM 一次能容纳多少页，而刷新时机可能影响 GPU 多快能复用这些空间来接收新页面。
~~~
