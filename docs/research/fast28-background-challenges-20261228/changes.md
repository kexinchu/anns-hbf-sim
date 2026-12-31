# 第二节双语修改对照

[主稿](../../../paper/main.pdf) · [校读 PDF](bilingual.pdf) · [独立审阅与证据](README.md) · [完整补丁](applied.patch) · [原稿备份](before.tar.gz)

**S0 · L5 结构调整。** T224 的旧 §2.1 与 §2.3 各有一个实验，解释前提分散在结果旁边。旧 §2.2 插入了如何管理缓冲区的方案。局部润色不能让读者在第一次遇到术语时就理解两个实验，也不能把两项挑战并列。T228 按作者要求重排为背景、动机、挑战。以下各项均已通过独立终审。原稿和现稿行号均指各版 sections/background.tex。

**D1 · 移出实现内容。** 原 L95–109 的整批容量、候选分组、双缓冲与 21.69% 结果已收入[设计材料及原文](design-notes.md)。正文不预设选择哪套缓冲机制。

### A1 · 一次查询何时能确定要读哪些页面 · L4 重排、扩写

原文直接从并行通道切入，尚未说明 GPU 取回什么、按什么标准评价检索质量。先交代存放位置、候选评分和 Recall@10，再比较图遍历和列表检索，给聚类中心下定义。依据为引言、BANG、SPANN 与 [E057](../../../experiments/E057_tuned-recall/README.md)。

原稿 L1–9

~~~tex
% Chinese translations are author notes.
\subsection{Limits on Parallel Reads}
% 并行读取的限制
To use HBF's parallel channels, the GPU needs many independent page addresses and space in HBM for the returning data.
% 要利用 HBF 的并行通道，GPU 需要同时知道许多可独立读取的页地址，还要在 HBM 中留出接收数据的空间。
In graph search, the GPU often needs the neighbors on one page to decide which pages to fetch next~\cite{bang}.
% 图检索时，GPU 往往要先读出一页中的邻居，才能决定接下来要取哪些页。
List search exposes many addresses at once~\cite{spann}, but the selected lists can fill the available buffers.
% 列表检索能一次确定许多页地址，但选中的列表可能占满可用缓冲区。
~~~

[现稿 L1–20](../../../paper/sections/background.tex#L1)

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

### A2 · 区分感测、回传与评分 · L4 新增

原文把页面和评分数据当作已知概念。解释 HBF 多通道、未命中页缓冲时的感测、不同裸片可以重叠工作。用 512 维 FP16 的整页例子说明三种计量单位的关系。引用已有的 ocphbf 和 hbfsim 书目。

原稿无此段。

[现稿 L22–38](../../../paper/sections/background.tex#L22)

~~~tex
\noindent\textbf{Parallel reads.}
% 并行读取。
HBF stacks NAND dies and gives each channel access to a separate set of dies~\cite{ocphbf}.
% HBF 堆叠多颗 NAND 裸片，每个通道可访问其中一组独立的裸片。
If a requested page is absent from the die's page buffer, the die must sense the page to read its contents from the flash cells~\cite{hbfsim}.
% 若请求的页面不在裸片的页缓冲区中，裸片就需要感测该页，从闪存单元中读出内容。
The channel then transfers the requested data to the GPU.
% 随后，通道将请求的数据传给 GPU。
With enough independent requests, HBF can return data on several channels while other dies sense pages.
% 当独立请求足够多时，HBF 可以在多个通道上回传数据，同时由其他裸片感测页面。

The GPU may score only some vectors on a page.
% GPU 可能只为一页中的部分向量评分。
A 4~KiB page can hold four 512-dimensional FP16 vectors.
% 4 KiB 的页面能容纳四条 512 维 FP16 向量。
A full-page read transfers 4~KiB even if the GPU scores just one 1~KiB candidate.
% 即使 GPU 只给其中一条 1 KiB 的候选向量评分，整页读取仍需传输 4 KiB。
~~~

### A3 · 先解释读干扰和刷新 · L4 移动、补定义

原先的观察先说刷新会延迟评分，读者随后才知道什么是刷新。把读干扰、迁写示例和命令发出限制提到背景。保留由设备确定阈值和主机调度的限定。[原文定位](README.md#背景依据)

原稿 L120–130

~~~tex
Each die contains many blocks of flash pages.
% 每个裸片包含多个闪存块，每块由多个页面组成。
Repeated reads of popular vectors can cause errors in other pages of the same block, an effect called read disturb~\cite{readdisturb}.
% 反复读取热门向量可能使同一块中的其他页面出错，这种现象称为读干扰。

\begin{samepage}
Under the Open Compute Project's HBF specification v0.7.0, the host schedules refreshes based on a device-specific read threshold for each block~\cite{ocphbf}.
% 根据开放计算项目的 HBF 规范 v0.7.0，主机依据设备规定的块读取次数阈值安排刷新。
The host must avoid issuing refresh and read commands to the same die at the same time.
% 主机不得同时向同一裸片发出刷新和读取命令。
\par\end{samepage}
~~~

[现稿 L40–51](../../../paper/sections/background.tex#L40)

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

### K1 · 图 1、表 2 和表 3

图 1 原 L15–23 移到 L56–64。表 2 原 L25–46 移到 L66–87，浮动参数由 [!t] 改为 [t]，使它能与图 1 并列。表 3 原 L137–163 移到 L156–182。图像、表文、数据、编号、图注和表注均保留。

原 L25

~~~tex
\begin{table}[!t]
~~~

现 L66

~~~tex
\begin{table}[t]
~~~

**M0 · L5 新标题。** 取代原来分别以实验现象命名的两个小节。

~~~tex
\subsection{Motivation}
% 研究动机
~~~

### B1 · 为何要一起看供数时间和每条查询的评分量 · L4 重排、L2 补充指标

将已有工作接到实际要测的两个量。两种适配只采用原系统的部分策略，保留各自适用边界和单批模拟条件。在正文首次使用处解释 QPS。

原稿 L10–13、L48–71

~~~tex
Ko et al.\ studied how read dependencies and batching affect retrieval on HBF~\cite{retrieval}.
% Ko 等人研究了读取依赖和组批如何影响 HBF 上的检索。
HAVEN moves reranking near HBF to avoid sending the original vectors back to HBM~\cite{haven}.
% HAVEN 将精排移到 HBF 附近，从而省去将原始向量传回 HBM 的开销。
When the GPU reranks candidates, what fraction of execution time does HBF spend returning data?
% 当 GPU 负责精排时，HBF 回传数据的时间占总执行时间的多大比例？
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
We computed QPS over the full run and kept settings with a query-weighted mean batch service time of at most 10~ms.
% 我们按整次运行的总时长计算 QPS，保留按查询数加权的平均批次服务时间不超过 10 ms 的配置。
Table~\ref{tab:hbf-transfer} reports each method's highest QPS at or above 95\% Recall@10.
% 表中列出各方法在 Recall@10 至少为 95\% 时达到的最高 QPS。
~~~

[现稿 L89–117](../../../paper/sections/background.tex#L89)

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
~~~

### B2 · 观察 1 保留原证据 · L0 保留

供数定义、论断、89%、9.0 倍和 9.9% 均沿用。机器比对通过。

原稿 L73–89 与下文逐字一致。

[现稿 L119–135](../../../paper/sections/background.tex#L119)

~~~tex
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

### B3 · 观察 2 的依赖和适用范围 · L4 重排、限定

由仍在供数时 GPU 也会等页引出独立的 SPANN 实验。移走旧 §2.2 后，在此直接定义精排组。先说本实现何时评分，再说末页为何影响整组。64 组均跨 64 个模拟裸片。已回传页面占用 HBM 的后果保留在 C2。

原稿 L116–119、L132–135、L169–170

~~~tex
\subsection{Read Refresh and Query Latency}
% 读刷新与查询延迟
\noindent\textbf{Observation 2.} A refresh on one NAND die can delay scoring for an entire group and keep its HBM buffer occupied.
% 观察 2。单个 NAND 裸片上的刷新就可能延迟整组候选的评分，使其继续占用 HBM 缓冲区。
In our SPANN implementation, the GPU starts scoring a group only after its last page arrives.
% 在我们的 SPANN 实现中，一组候选的最后一页到达后，GPU 才能开始给这组候选打分。
If a refresh blocks the read for that page, the group must wait even as other dies return data.
% 如果刷新阻止了对最后一页的读取，其他裸片即使仍在回传数据，这一组也得等待。
All 64 groups needed pages from all 64 simulated dies.
% 64 个精排组中的每一组都需要从全部 64 个模拟裸片读取页面。
~~~

[现稿 L137–154](../../../paper/sections/background.tex#L137)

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

### B4 · 读刷新对照的条件和结果 · L3 拆分、L0 保留

数据集及单独模拟的说明提前到 B3。保留每批 64 条、最多两批、20 微秒和前台感测计数等条件，保证两个实验的吞吐不能混算。结果与 T224 一致。

原稿 L165–168、L172–188

~~~tex
We tested this dependency in a separate SPANN simulation on LAION-30M with up to 35 cluster heads per query and at most two batches of 64 queries in flight.
% 我们在另一项 LAION-30M 的 SPANN 模拟中检验这一依赖，每条查询最多探测 35 个聚类中心，允许最多两批查询同时在途，每批 64 条。
We modeled a $20\,\mu$s page sensing time and replayed 1,024 queries twice at 95.068\% Recall@10.
% 模型将每页感测时间设为 20 微秒，同一组 1,024 条查询重放两遍，Recall@10 为 95.068\%。
In this model, a physical block triggers refresh after $10^6$ foreground page reads, counted once per NAND sensing operation.
% 在这一模型中，每个物理块每累计 $10^6$ 次前台页面读取就触发一次刷新，每次 NAND 感测只计一次。
Each refresh blocks new reads on the affected die until the write finishes.
% 每次刷新都会阻止该裸片发起新的读取，直至刷新写入结束。
For each nonzero pause in Table~\ref{tab:refresh}, we pooled runs with eight random initializations of the block counters.
% 对表中每种非零暂停时长，我们合并了八组随机初始化块读计数的结果。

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

[现稿 L184–204](../../../paper/sections/background.tex#L184)

~~~tex
We probed up to 35 cluster heads per query and kept at most two batches of 64 queries in flight.
% 我们每条查询最多探测 35 个聚类中心，最多同时处理两批查询，每批 64 条。
We modeled a $20\,\mu$s page sensing time and replayed 1,024 queries twice at 95.068\% Recall@10.
% 模型将每页感测时间设为 20 微秒，同一组 1,024 条查询重放两遍，Recall@10 为 95.068\%。
In this model, a physical block triggers refresh after $10^6$ foreground page reads, counted once per NAND sensing operation.
% 在这一模型中，每个物理块每累计 $10^6$ 次前台页面读取就触发一次刷新，每次 NAND 感测只计一次。
Each refresh blocks new reads on the affected die until the write finishes.
% 每次刷新都会阻止该裸片发起新的读取，直至刷新写入结束。
For each nonzero pause in Table~\ref{tab:refresh}, we pooled runs with eight random initializations of the block counters.
% 对表中每种非零暂停时长，我们合并了八组随机初始化块读计数的结果。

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

### C1 · 怎样扩大有用的读取并行度 · L4 合并、重写

从扩大单条查询的搜索范围与增加批内查询数两种做法，说明评分量和 HBM 开销为何不同。保留给定 HBM、召回率、尾延迟约束下联合调优能否胜过单独调优的问题。

原稿 L91–94、L111–114

~~~tex
\subsection{Index Size and Read Concurrency}
% 索引大小与读取并发度
A larger filtering index can reduce the number of pages the GPU needs to read, but it leaves less HBM to receive pages in parallel.
% 扩大筛选索引可能减少 GPU 所需读取的页面数，但也会挤占并行接收页面所需的 HBM 空间。
The system must decide how much HBM to allocate to the filtering index and how many pages to read in parallel.
% 系统需要决定为筛选索引分配多少 HBM，以及同时读取多少页。
With the same HBM budget and the same recall and tail latency targets, can tuning these decisions together sustain higher throughput than tuning them separately?
% 在相同的 HBM 配额、召回率目标和尾延迟上限下，联合调优这两项决策能否比分别调优获得更高的持续吞吐？
~~~

[现稿 L206–224](../../../paper/sections/background.tex#L206)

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
~~~

### C2 · 如何在完成刷新时限制精排等待 · L4 移动、重写

先说明最后一页迟到时已到达页面仍占用 HBM，由此接回挑战 1。保留 FLINT 与 HBFresh 的工作范围。以完成必要维护且缩短等待的开放问题收束。

原稿 L190–195

~~~tex
To reduce refresh interference during inference, FLINT adds a plane to each die to handle refresh writes~\cite{flint}.
% 为减少刷新对推理的干扰，FLINT 为每个裸片增加一个平面，用于执行刷新写入。
HBFresh selectively rewrites pages, schedules garbage collection, and spreads writes across dies to preserve read parallelism~\cite{hbfresh}.
% HBFresh 选择性地重写页面，安排垃圾回收，并将写入分散到多个裸片，以保留读取并行性。
For ANNS, how can the host complete every required refresh while delivering each group's pages in time for the GPU to score its candidates and reuse the HBM buffer?
% 在 ANNS 中，主机如何在完成所有必要刷新的同时，及时交付每组页面，让 GPU 为该组候选打分并复用 HBM 缓冲区？
~~~

[现稿 L226–237](../../../paper/sections/background.tex#L226)

~~~tex
\noindent\textbf{Challenge 2. Limit reranking delays during refresh.}
% 挑战 2。减少刷新期间的精排等待。
For GPU reranking, the cost of a pause depends on which page it delays.
% 对 GPU 精排而言，暂停的代价取决于它延迟了哪一页。
While a group waits for its last page, the pages already in HBM still occupy space that other queries could use.
% 当一组候选等待最后一页时，已到达 HBM 的页面仍占用其他查询可以使用的空间。
To reduce refresh interference during inference, FLINT adds a plane to each die to handle refresh writes~\cite{flint}.
% 为减少刷新对推理的干扰，FLINT 为每个裸片增加一个平面，用于执行刷新写入。
HBFresh selectively rewrites pages, schedules garbage collection, and spreads writes across dies to preserve read parallelism~\cite{hbfresh}.
% HBFresh 选择性地重写页面，安排垃圾回收，并将写入分散到多个裸片，以保留读取并行性。
For ANNS, how can the host complete every required refresh while minimizing the time the GPU waits for the last page of each group?
% 在 ANNS 中，主机如何在完成所有必要刷新的同时，尽量缩短 GPU 等待每组最后一页的时间？
~~~
