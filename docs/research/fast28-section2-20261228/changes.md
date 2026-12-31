# 第二节中英逐句修改记录

[主稿](../../../paper/main.pdf) · [双语校读 PDF](bilingual.pdf) · [原版备份](before.tar.gz) · [完整补丁](applied.patch) · [独审意见与各轮评分](README.md#独立审阅)

原稿为 T214 合并后的正式工作稿，现稿为已同步的 T224 第三版。按段落和论证功能对应，代码块保留英文原文及中文注释。开头的数字是各版 LaTeX 行号，跨段移动按目的地列示。各组均已通过独立复核。

### A1 · 并行读取需要哪些条件 · 重排、改写

先交代可发出的请求与接收空间，再解释图检索和列表检索各自受什么限制。相关工作保留在问题旁边。原稿中的容量例子移到 B1，RUMMY 移到 A2。

原稿 L1–8、L15–18、L77–78

~~~tex
% T199, approved for the internal draft. Chinese translations are author notes.
\subsection{Limits on Parallel Reads}
% T199.06
Graph search can limit parallel reads because the GPU often needs the neighbors on one page to decide which pages to fetch next~\cite{bang}.
% 图检索中，GPU 往往要先读出一页中的邻居，才能决定接下来要取哪些页，这限制了可并行发起的读取数量。
% T199.07
List search~\cite{spann} exposes many page addresses at once, but buffering a whole batch in HBM can limit the batch size.
% 列表检索可以一次确定许多页的地址，但如果要在 HBM 中缓存整批返回的页面，接收空间就会限制批量大小。
Ko et al.\ studied how read dependencies and query batching affect retrieval on HBF~\cite{retrieval}.
% Ko 等人研究了读取依赖和查询组批如何影响 HBF 上的检索。
HAVEN moves reranking near HBF to avoid sending the original vectors back to HBM~\cite{haven}.
% HAVEN 将精排移到 HBF 附近，从而省去将原始向量传回 HBM 的开销。
To sustain parallel transfers, the GPU needs independent reads ready to issue and free HBM to receive the pages.
% 为了持续并行传输，GPU 需要有可立即发起的独立读请求，还需要有空闲 HBM 来接收页面。
~~~

[现稿 L1–13](../../../paper/sections/background.tex#L1)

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
Ko et al.\ studied how read dependencies and batching affect retrieval on HBF~\cite{retrieval}.
% Ko 等人研究了读取依赖和组批如何影响 HBF 上的检索。
HAVEN moves reranking near HBF to avoid sending the original vectors back to HBM~\cite{haven}.
% HAVEN 将精排移到 HBF 附近，从而省去将原始向量传回 HBM 的开销。
~~~

### K1 · 图 1 与表 2 · 保留

原 L20–51 与[现 L15–46](../../../paper/sections/background.tex#L15)逐字节一致，作者提供的 PDF、图注、表注和全部数值均保留。引言、表 1、两处既有小节标题与主文件的排版参数不变。

### A2 · 如何比较五种方法 · 重排、补充条件

将实验条件移到观察之前。区分留出查询和索引库，明确 2 µs、10 ms 约束、无刷新及单批。解释 FusionANNS 和 RUMMY 的适配范围，避免把简化版本当作完整系统。[E057](../../../experiments/E057_tuned-recall/README.md)

原稿 L12–14、L64–71

~~~tex
% T199.08
RUMMY transfers data from host memory in groups so that the GPU can process one group while the next arrives~\cite{rummy}.
% RUMMY 分组传输主存中的数据，让 GPU 在处理一组数据时接收下一组。
Figure~\ref{fig:recall-qps} compares the methods on the same 1,024 queries with a 10~ms limit on query-weighted mean latency.
% 图中各方法使用相同的 1,024 条查询，按查询数加权的平均延迟上限为 10 ms。
We simulated an H200-class GPU with a 7~GiB HBM limit and a 3~TB/s limit on incoming HBF data.
% 我们模拟了 H200 级 GPU，将 HBM 用量限制为 7 GiB，HBF 数据接收速率上限为 3 TB/s。
We processed one batch at a time with refresh disabled and issued separate read requests for each query.
% 我们关闭刷新，一次处理一批查询，并为每条查询单独发起读请求。
We used only RUMMY's grouping strategy and only FusionANNS's stopping rule for reranking.
% 我们仅采用了 RUMMY 的分组策略和 FusionANNS 的精排停止规则。
~~~

[现稿 L48–71](../../../paper/sections/background.tex#L48)

~~~tex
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

### A3 · 观察 1 的比较对象 · 局部改写

先说清楚读和计算不重叠。把供数时间定义为至少一条通道回传数据的时间并集，保留三种方法不超过 1.45% 和 SPANN 的 41.23%。[五个选点](../fast28-obs1-20261228/metrics.csv)

原稿 L53–62

~~~tex
\noindent\textbf{Observation 1.} In our simulations without overlap between HBF reads and GPU computation, all five adaptations received data for less than half the execution time at the settings in Table~\ref{tab:hbf-transfer}.
% 观察 1。在 HBF 读取与 GPU 计算不重叠的模拟中，按表中各自的配置，五种适配方法接收数据的时间均不足总执行时间的一半。
We counted an interval as HBF transfer time whenever at least one of the 16 channels returned data.
% 只要 16 个通道中至少有一个在回传数据，我们就将这段时间计入 HBF 供数时间。
SPANN had the highest share at 41.23\% of total execution time.
% SPANN 的供数时间占比最高，为总执行时间的 41.23\%。
For BANG, IVF--RaBitQ~\cite{exrabitq}, and FusionANNS~\cite{fusionanns}, the share was at most 1.45\%.
% BANG、IVF–RaBitQ 和 FusionANNS 的供数时间占比均不超过 1.45\%。
With one batch in flight, QPS depends on both transfer speed and the time between transfers.
% 一次只处理一批查询时，QPS 既取决于数据传输速度，也取决于传输之间的时间间隔。
~~~

[现稿 L73–82](../../../paper/sections/background.tex#L73)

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
~~~

### A4 · 有效带宽为何不能单独解释吞吐 · 补过渡，保留定义与比较

从供数时长转到每条查询需要评分的数据量。保留同一批内去重的定义与 89%、9.0 倍、9.9% 的对照。

原稿 L73–76

~~~tex
Effective bandwidth measures the bytes of original vectors scored per second, counting each vector ID once per batch.
% 有效带宽衡量平均每秒参与评分的原始向量字节数，同一向量 ID 在每批内只计一次。
RUMMY achieved 89\% of SPANN's effective bandwidth but scored $9.0\times$ as much vector data per query, yielding only 9.9\% of SPANN's throughput.
% RUMMY 的有效带宽达到 SPANN 的 89\%，但每条查询参与评分的向量数据量是 SPANN 的 9.0 倍，因此吞吐量只有 SPANN 的 9.9\%。
~~~

[现稿 L84–89](../../../paper/sections/background.tex#L84)

~~~tex
Throughput also depends on how much vector data the GPU scores per query.
% 吞吐量还取决于 GPU 为每条查询评分的向量数据量。
Effective bandwidth measures the bytes of original vectors scored per second, counting each vector ID once per batch.
% 有效带宽衡量平均每秒参与评分的原始向量字节数，同一向量 ID 在每批内只计一次。
RUMMY achieved 89\% of SPANN's effective bandwidth but scored $9.0\times$ as much vector data per query, yielding only 9.9\% of SPANN's throughput.
% RUMMY 的有效带宽达到 SPANN 的 89\%，但每条查询参与评分的向量数据量是 SPANN 的 9.0 倍，因此吞吐量只有 SPANN 的 9.9\%。
~~~

### B1 · 容量例子的适用条件 · 移动、改写

把 9.56 GiB 放回合并同页请求的 35 头 SPANN 配置。与表 2 无跨查询合并的配置分开。[E050](../../../experiments/E050_serial-sharing/README.md)

原稿 L9–10、L80–83

~~~tex
For 256 queries, our list implementation would need 9.56~GiB of HBM in total, exceeding the 7~GiB budget.
% 每批 256 条查询时，我们的列表检索实现总共需要 9.56 GiB 的 HBM，超过了 7 GiB 的配额。
\subsection{Index Size and Read Concurrency}
% T199.09
When the GPU reranks candidates, a larger filtering index can reduce page reads but leaves less HBM to receive the remaining pages.
% 由 GPU 精排时，扩大筛选索引有机会减少读页数，也会挤占接收其余页面所需的 HBM 空间。
~~~

[现稿 L91–98](../../../paper/sections/background.tex#L91)

~~~tex
\subsection{Index Size and Read Concurrency}
% 索引大小与读取并发度
A larger filtering index can reduce the number of pages the GPU needs to read, but it leaves less HBM to receive pages in parallel.
% 扩大筛选索引可能减少 GPU 所需读取的页面数，但也会挤占并行接收页面所需的 HBM 空间。
Consider a separate SPANN configuration that probes up to 35 cluster heads per query and combines requests for the same page across queries in a batch.
% 另一个 SPANN 配置每条查询最多探测 35 个聚类中心，并在批内合并不同查询对同一页的请求。
Even with this sharing, buffering all the pages for a batch of 256 queries would bring total HBM use to 9.56~GiB, above our 7~GiB budget.
% 即使有这种共享机制，若一次缓存 256 条查询所需的全部页面，HBM 总用量仍会达到 9.56 GiB，超过 7 GiB 的配额。
~~~

### B2 · 为什么知道地址后仍不能发读 · 改写

分组对象是候选页。具体说明何时申请和释放 HBM，两块缓冲均被占用时 GPU 仍在评分。21.69% 的分母是总执行时间。[E039 批间空档](../../../experiments/E039_gpu-ftl-sg3/analysis/slot-gaps.md)

原稿 L84–93

~~~tex
% T199.10
In our design, the GPU reserves a buffer before issuing a read and can reuse it only after scoring finishes for every query that uses the data.
% 在我们的设计中，GPU 要在发起读取前预留接收缓冲区，直到所有用到这批数据的查询都完成相应评分，才能复用该缓冲区。

% T199.11
HBF channels can remain idle even when the GPU knows which pages to read next but has no free buffer.
% 即使 GPU 已经知道下一步要读哪些页，如果没有空闲缓冲区，HBF 通道仍可能闲置。
% T199.12
In a separate simulation with two receive buffers, waiting for the GPU to finish scoring and free a buffer accounted for 21.69\% of total execution time.
% 在另一组使用两个接收缓冲区的模拟中，等待 GPU 完成评分并释放缓冲区的时间占总执行时间的 21.69%。
~~~

[现稿 L100–109](../../../paper/sections/background.tex#L100)

~~~tex
Grouping the pages that hold a batch's candidates lets the GPU score one group while HBF delivers the next.
% 将一批查询的候选向量所在的页面分组后，GPU 可以为一组候选打分，同时由 HBF 传回下一组页面。
The GPU reserves an HBM buffer before requesting a group and releases it only after scoring its candidates for every query that needs them.
% GPU 请求一组页面前先预留一块 HBM 缓冲区，直到为所有相关查询完成该组候选的评分后才释放。
In a separate simulation of list search on LAION-30M, we used two 2~GiB buffers and kept up to two batches of 64 queries in flight.
% 在另一项 LAION-30M 列表检索模拟中，我们使用两个各 2 GiB 的缓冲区，最多同时处理两批查询，每批 64 条。
Between batches, the GPU had already identified the next pages, yet both buffers remained occupied while it scored the previous batch.
% 在批次之间，GPU 已确定接下来要读取的页面，但上一批的评分仍在进行，两个缓冲区都被占用。
These gaps in HBF transfers accounted for 21.69\% of total execution time.
% 这些 HBF 供数空档占总执行时间的 21.69\%。
~~~

### B3 · 联合调优能否提高持续吞吐 · 保留

保留 HBM、召回率和尾延迟约束下的开放问题。仅移除历史编号注释。

原稿 L95–99

~~~tex
% T199.13
The system must decide how much HBM to allocate to the filtering index and how many pages to read in parallel.
% 系统需要决定为筛选索引分配多少 HBM，以及同时读取多少页。
With the same HBM budget and the same recall and tail latency targets, can tuning these decisions together sustain higher throughput than tuning them separately?
% 在相同的 HBM 配额、召回率目标和尾延迟上限下，联合调优这两项决策能否比分别调优获得更高的持续吞吐？
~~~

[现稿 L111–114](../../../paper/sections/background.tex#L111)

~~~tex
The system must decide how much HBM to allocate to the filtering index and how many pages to read in parallel.
% 系统需要决定为筛选索引分配多少 HBM，以及同时读取多少页。
With the same HBM budget and the same recall and tail latency targets, can tuning these decisions together sustain higher throughput than tuning them separately?
% 在相同的 HBM 配额、召回率目标和尾延迟上限下，联合调优这两项决策能否比分别调优获得更高的持续吞吐？
~~~

### C1 · 观察 2 与等待最后一页的条件 · 改标题、重排、补充机制

从精排组和缓冲区讲起，解释读干扰与同一裸片的发令约束。主机根据设备阈值安排刷新，模拟中指定的连续暂停时长单列。[规范与读刷新对照](../fast28-refresh-20261228/README.md)

原稿 L101–106、L113–117

~~~tex
\subsection{Query Reads During Refresh}
% T199.14
Repeated reads of popular vectors can cause errors in the same NAND block even in a read-only service~\cite{readdisturb}.
% 即使检索服务只读，反复读取热门向量也可能使同一 NAND 块中的数据出错。
To protect against this read disturb, the host must schedule a refresh as the block approaches the device’s read limit~\cite{ocphbf}.
% 为防止这种读干扰损坏数据，主机需要在该块的读取次数接近设备规定的上限时安排刷新。
% T199.16
The Open Compute Project’s HBF specification v0.7.0 prohibits the host from issuing refresh and read commands to the same NAND die at the same time~\cite{ocphbf}.
% 开放计算项目的 HBF 规范 v0.7.0 禁止主机同时向同一颗 NAND 裸片发出刷新命令和读取命令。
Issuing a refresh command can therefore delay a query read on that die.
% 因此，刷新命令可能让访问同一颗裸片的查询多等一段时间。
~~~

[现稿 L116–135](../../../paper/sections/background.tex#L116)

~~~tex
\subsection{Read Refresh and Query Latency}
% 读刷新与查询延迟
\noindent\textbf{Observation 2.} A refresh on one NAND die can delay scoring for an entire group and keep its HBM buffer occupied.
% 观察 2。单个 NAND 裸片上的刷新就可能延迟整组候选的评分，使其继续占用 HBM 缓冲区。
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

In our SPANN implementation, the GPU starts scoring a group only after its last page arrives.
% 在我们的 SPANN 实现中，一组候选的最后一页到达后，GPU 才能开始给这组候选打分。
If a refresh blocks the read for that page, the group must wait even as other dies return data.
% 如果刷新阻止了对最后一页的读取，其他裸片即使仍在回传数据，这一组也得等待。
~~~

### C2 · 暂停时长、等页时间与查询延迟 · 新增表格和文字

在 E033 内对照关闭、1、2、4 ms。披露感测时间、并发、触发计数、随机初值及统计单位。237 个暂停时段按裸片累计，45/95 是配对描述。[汇总](../../../experiments/E033_spann-refresh/analysis/closed.csv) · [配对](../fast28-refresh-20261228/paired.csv)

原稿无此段。

[现稿 L137–188](../../../paper/sections/background.tex#L137)

~~~tex
\begin{table}[t]
  \centering
  \caption{Simulated SPANN performance as we vary how long each refresh blocks new reads on one die.
  We time the pause only after all reads in progress on that die finish sensing.
  GPU wait is the average time per batch that the GPU spends idle waiting for pages.
  Query latency runs from batch admission to result delivery.}
  % 每次刷新在单个裸片上阻止新读取的时长不同时，SPANN 的模拟表现。
  % 我们从该裸片上所有在途读取完成感测后开始计算暂停时长。
  % GPU 等待时间为平均每批中 GPU 因等页而空闲的时间。
  % 查询延迟从批次准入计至结果返回。
  \label{tab:refresh}
  \small
  \setlength{\tabcolsep}{3pt}
  \begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}
    \toprule
    & & & \multicolumn{2}{c@{}}{Query latency (ms)}\\
    \cmidrule(l){4-5}
    Pause (ms) & GPU wait (ms) & QPS & Mean & P99 \\
    % 禁读时间、GPU 等待时间、每秒完成的查询数、查询延迟均值及第 99 百分位。
    \midrule
    Off & 0.104 & 35,295 & 3.53 & 4.66 \\
    1 & 0.566 & 28,726 & 4.34 & 6.28 \\
    2 & 1.148 & 22,863 & 5.45 & 8.40 \\
    4 & 2.282 & 16,270 & 7.65 & 12.40 \\
    \bottomrule
  \end{tabular*}
\end{table}

We tested this dependency in a separate SPANN simulation on LAION-30M with up to 35 cluster heads per query and at most two batches of 64 queries in flight.
% 我们在另一项 LAION-30M 的 SPANN 模拟中检验这一依赖，每条查询最多探测 35 个聚类中心，允许最多两批查询同时在途，每批 64 条。
We modeled a $20\,\mu$s page sensing time and replayed 1,024 queries twice at 95.068\% Recall@10.
% 模型将每页感测时间设为 20 微秒，同一组 1,024 条查询重放两遍，Recall@10 为 95.068\%。
All 64 groups needed pages from all 64 simulated dies.
% 64 个精排组中的每一组都需要从全部 64 个模拟裸片读取页面。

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

### C3 · 推理系统如何处理刷新 · 新增文献定位

交代 FLINT 的额外平面和 HBFresh 的页选择、回收和落位，避免把维护与并发本身写成本文首创。[原文定位](README.md#证据与边界)

原稿无此段。

[现稿 L190–193](../../../paper/sections/background.tex#L190)

~~~tex
To reduce refresh interference during inference, FLINT adds a plane to each die to handle refresh writes~\cite{flint}.
% 为减少刷新对推理的干扰，FLINT 为每个裸片增加一个平面，用于执行刷新写入。
HBFresh selectively rewrites pages, schedules garbage collection, and spreads writes across dies to preserve read parallelism~\cite{hbfresh}.
% HBFresh 选择性地重写页面，安排垃圾回收，并将写入分散到多个裸片，以保留读取并行性。
~~~

### C4 · 如何完成维护并及时交付候选页 · 缩小结论范围

回到全文的检索服务问题。迁移也消耗源块剩余读额度属于单独的系统模型假设，留在设计材料中。E033 仅计前台感测，无法据此推导安全预算或调度收益。[设计材料](../../../paper/refresh.md)

原稿 L107–112、L118–119

~~~tex
% T199.15
In our model, the host refreshes a block by reading its valid pages and copying them to a new block.
% 在我们的模型中，主机通过读出一个块中的有效页并将其复制到新块来刷新数据。
If the host serves a query from that same block first, it may have too few reads left to finish the move.
% 如果先从同一个块读取查询所需的页面，该块剩余的可读次数就可能不足以完成迁移。

How can the host deliver the requested pages promptly while reserving enough reads to finish the move?
% 主机如何在为迁移留足读取次数的同时，尽快交付查询所需的页面？
~~~

[现稿 L194–195](../../../paper/sections/background.tex#L194)

~~~tex
For ANNS, how can the host complete every required refresh while delivering each group's pages in time for the GPU to score its candidates and reuse the HBM buffer?
% 在 ANNS 中，主机如何在完成所有必要刷新的同时，及时交付每组页面，让 GPU 为该组候选打分并复用 HBM 缓冲区？
~~~

### D1 · 两篇论文的书目 · 新增

原稿未收录这两篇文献。旧条目保持原样，[在 L90–102 增加两条 BibTeX](../../../paper/references.bib#L90)。

~~~bibtex
@misc{flint,
  author = {Geraldo F. Oliveira and Arash Tavakkol and Xiangyu Zhu and Ahmet Caner Y{\"u}z{\"u}g{\"u}ler and Vamanan Arulchelvan and Lukas Cavigelli and Renzo Andri and Mohammad Sadrosadati and Jia Xinglei and Onur Mutlu and Zhou Ke and Shai Bergman and Ji Zhang},
  title = {{FLINT}: Efficiently Leveraging High Bandwidth Flash for Capacity-Scalable {LLM} Inference Acceleration},
  howpublished = {\href{https://arxiv.org/abs/2608.25062v1}{arXiv:2608.25062v1}},
  year = {2026}
}

@misc{hbfresh,
  author = {Yuanwu Zhu and Yanpeng Hu and Jingwei Sun and Guangzhong Sun},
  title = {{HBFresh}: Selective Refresh Management for {LLM} Inference on High-Bandwidth Flash},
  howpublished = {\href{https://arxiv.org/abs/2611.36929v1}{arXiv:2611.36929v1}},
  year = {2026}
}
~~~
