# 留给 Design 的两组证据

[第二节现稿](../../../paper/sections/background.tex#L207)保留了索引和并行读共用 HBM 的约束。以下两组实验的前提不同，适合在后文介绍相关设计时分别使用。这里保存旧稿，尚未写入正式设计章节。

| 后文要回答的问题 | 可用证据 | 适用条件 |
|---|---|---|
| 为什么不能总把整批需要的页面都留在 HBM？ | [E050](../../../experiments/E050_serial-sharing/README.md) 中整批落位需要 9.56 GiB，超过 7 GiB。 | 每批 256 条查询，每条最多探测 35 个聚类中心，批内合并同一页请求。表 2 的 SPANN 逐查询发读，不可套用这个数。 |
| 知道下一页地址后，还要等什么？ | [E039](../../../experiments/E039_gpu-ftl-sg3/analysis/slot-gaps.md) 的 30 个批间供数空档占总执行时间 21.69%。 | 每批 64 条，最多两批在途，两个 2 GiB 接收缓冲区均被占用，GPU 仍在评分。该比例衡量没有回传的时间，无法直接折算为优化收益。 |

建议等 Design 交代候选页如何组织、数据由谁使用、何时允许覆盖，再用这两组结果分别解释容量和生命周期的影响。联合调优仍需在相同内存预算、召回率和尾延迟目标下验证。

## 旧 §2.2 逐字存档

T224 的 sections/background.tex 第 91–114 行。末尾的研究问题已在新版[挑战 1](../../../paper/sections/background.tex#L212)保留。

~~~tex
\subsection{Index Size and Read Concurrency}
% 索引大小与读取并发度
A larger filtering index can reduce the number of pages the GPU needs to read, but it leaves less HBM to receive pages in parallel.
% 扩大筛选索引可能减少 GPU 所需读取的页面数，但也会挤占并行接收页面所需的 HBM 空间。
Consider a separate SPANN configuration that probes up to 35 cluster heads per query and combines requests for the same page across queries in a batch.
% 另一个 SPANN 配置每条查询最多探测 35 个聚类中心，并在批内合并不同查询对同一页的请求。
Even with this sharing, buffering all the pages for a batch of 256 queries would bring total HBM use to 9.56~GiB, above our 7~GiB budget.
% 即使有这种共享机制，若一次缓存 256 条查询所需的全部页面，HBM 总用量仍会达到 9.56 GiB，超过 7 GiB 的配额。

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

The system must decide how much HBM to allocate to the filtering index and how many pages to read in parallel.
% 系统需要决定为筛选索引分配多少 HBM，以及同时读取多少页。
With the same HBM budget and the same recall and tail latency targets, can tuning these decisions together sustain higher throughput than tuning them separately?
% 在相同的 HBM 配额、召回率目标和尾延迟上限下，联合调优这两项决策能否比分别调优获得更高的持续吞吐？
~~~
