~~~tex
\subsection{High-Bandwidth Flash}
% 高带宽闪存
HBF stacks NAND dies and gives each channel access to a separate set of dies~\cite{ocphbf}.
% HBF 堆叠多颗 NAND 裸片，每个通道可访问其中一组独立的裸片。
If a requested page is absent from the die's page buffer, the die must sense the page to read its contents from the flash cells~\cite{hbfsim}.
% 若请求的页面不在裸片的页缓冲区中，裸片就需要感测该页，从闪存单元中读出内容。
The channel can send the GPU 64~B to 4~KiB per read, all from one page~\cite{ocphbf}.
% 每次读取时，通道可向 GPU 回传 64 B 至 4 KiB 的数据，且不能跨页。
The starting address and length must both be multiples of 64~B.
% 起始地址和读取长度都必须是 64 B 的整数倍。
With enough independent requests, HBF can return data on several channels while other dies sense pages.
% 当独立请求足够多时，HBF 可以在多个通道上回传数据，同时由其他裸片感测页面。

The GPU may score only some vectors on a page.
% GPU 可能只为一页中的部分向量评分。
A 4~KiB page can hold four 512-dimensional FP16 vectors.
% 4 KiB 的页面能容纳四条 512 维 FP16 向量。
A full-page read transfers 4~KiB even if the GPU scores just one 1~KiB candidate.
% 即使 GPU 只给其中一条 1 KiB 的候选向量评分，整页读取仍需传输 4 KiB。
~~~

~~~tex
% Chinese translations are author notes.
\subsection{Why Bandwidth Alone Is Insufficient}
% 为什么仅靠带宽还不够

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/recall-qps/recall-qps.pdf}
  \caption{Measured Recall@10 and simulated throughput in queries per second (QPS) for five HBF adaptations on LAION-30M, a subset of 30 million vectors from LAION-400M~\cite{laion400m}.
  Lines connect Pareto-optimal settings for each method, and open markers show other feasible settings.}
  % 五种 HBF 适配方法在 LAION-30M 上实测的 Recall@10 和模拟的每秒查询数（QPS）。LAION-30M 是从 LAION-400M 中选取的 3,000 万条向量组成的子集。
  % 折线连接各方法的帕累托最优配置，空心标记表示其他可行配置。
  \label{fig:recall-qps}
\end{figure}

\begin{table}[t]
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
We modeled 16 HBF channels at 192~GB/s each and capped the GPU's aggregate receive rate at 3~TB/s.
% 我们模拟了 16 条 HBF 通道，每条为 192 GB/s，并将 GPU 的总接收速率限制为 3 TB/s。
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
