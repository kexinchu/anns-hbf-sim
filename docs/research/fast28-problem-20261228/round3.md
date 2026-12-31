# 第三轮逐句提案

T199 · writter · 仅供逐条审议。研究目标、模型和实验结论沿用原工作页。第 13 条是待检验的问题。

## 为什么考虑 HBF

### 01 · 检索目标

We study GPU-based approximate nearest neighbor search (ANNS) when the original vectors exceed the available high-bandwidth memory (HBM).
我们研究原始向量库超出可用高带宽内存（HBM）容量时的 GPU 近似最近邻检索（ANNS）。
How can the service maximize sustained throughput while meeting its recall and tail latency targets?
在满足召回率和尾延迟要求的前提下，检索服务如何实现最高的持续吞吐？

### 02 · 容量算例

A billion 512-dimensional FP16 vectors alone would take 1.024 TB.
仅十亿条 512 维 FP16 向量就需要 1.024 TB。

### 03 · 检索路径

The GPU first filters candidates using an index in HBM and then reranks the remaining candidates using their original vectors.
GPU 先用 HBM 中的索引筛选候选，再用原始向量对保留的候选进行精排。

### 04 · 传输需求

Our list search simulation combined requests for the same 4 KiB page within each batch of 128 queries.
在列表检索模拟中，我们将每批 128 条查询中对同一 4 KiB 页的读取请求合并。
Full-page transfers averaged 38.8 MB per query, or 1.02 TB/s at 26,399 queries per second.
按整页回传计算，平均每条查询传输 38.8 MB，在每秒完成 26,399 条查询时，平均回传带宽为 1.02 TB/s。

### 05 · HBF 的适用条件

High-bandwidth flash (HBF) can store the original vectors and deliver them over parallel channels when the GPU can request many pages at once.
高带宽闪存（HBF）可以存储原始向量，并在 GPU 能够同时请求大量页面时，通过多个通道并行传回这些向量。

## 现有方法受什么限制

### 06 · 图遍历

Graph search can limit parallel reads because the GPU often needs the neighbors on one page to decide which pages to fetch next.
图检索中，GPU 往往要先读出一页中的邻居，才能决定接下来要取哪些页，这限制了可并行发起的读取数量。

### 07 · 列表取页

List search exposes many page addresses at once, but buffering a whole batch in HBM can limit the batch size.
列表检索可以一次确定许多页的地址，但如果要在 HBM 中缓存整批返回的页面，接收空间就会限制批量大小。
For 256 queries, our list implementation would need 9.56 GiB of HBM in total, exceeding the 7 GiB budget.
每批 256 条查询时，我们的列表检索实现总共需要 9.56 GiB 的 HBM，超过了 7 GiB 的配额。

### 08 · 已有的分组流水和 HBF 研究

RUMMY transfers data from host memory in groups so that the GPU can process one group while the next arrives.
RUMMY 分组传输主存中的数据，让 GPU 在处理一组数据时接收下一组。
Ko et al. studied how read dependencies and query batching affect retrieval on HBF.
Ko 等人研究了读取依赖和查询组批如何影响 HBF 上的检索。
HAVEN moves reranking near HBF to avoid sending the original vectors back to HBM.
HAVEN 将精排移到 HBF 附近，从而省去将原始向量传回 HBM 的开销。

## 怎样利用带宽并处理读刷新

### 09 · GPU 精排的空间代价

When the GPU reranks candidates, a larger filtering index can reduce page reads but leaves less HBM to receive the remaining pages.
由 GPU 精排时，较大的筛选索引可以减少读页数，却也会挤占接收其余页面所需的 HBM 空间。

### 10 · 何时才能发起下一次读取

In our design, the GPU reserves a buffer before issuing a read and can reuse it only after scoring finishes for every query that uses the data.
在我们的设计中，GPU 要在发起读取前预留接收缓冲区，直到所有用到这批数据的查询都完成相应评分，才能复用该缓冲区。

### 11 · 已知地址仍要等待

Even when the GPU knows which pages to fetch next, it can leave HBF channels idle while it waits for a free buffer.
即使 GPU 已经知道下一步要取哪些页，也可能因为等待空闲缓冲区而让 HBF 通道闲置。

### 12 · 独立的流水模拟

In a separate simulation with two receive buffers, waiting for the GPU to finish scoring and free a buffer accounted for 21.69% of total execution time.
在另一组使用两个接收缓冲区的模拟中，等待 GPU 完成评分并释放缓冲区的时间占总执行时间的 21.69%。

### 13 · 待验证的创新问题

With the same HBM budget, recall target, and tail latency limit, can we sustain higher throughput by jointly tuning index size and the number of concurrent page reads than by tuning them separately?
在相同的 HBM 配额、召回率目标和尾延迟上限下，联合调优筛选索引的大小和并行读页数，能否比分别调优获得更高的持续吞吐？

### 14 · 只读负载也要刷新

Even in a read-only service, repeatedly reading popular vectors can corrupt data in the same NAND block through read disturb.
即使服务只执行读取，反复读取热门向量也可能通过读干扰损坏同一 NAND 块中的数据。
To protect the data, the host must schedule a refresh as the block approaches the device’s read limit.
为了保护数据，主机需要在该块的读取次数接近设备规定的上限时安排刷新。

### 15 · 刷新本身也要读取

In our model, the host refreshes a block by reading its valid pages and copying them to a new block.
在我们的模型中，主机通过读出一个块中的有效页并将其复制到新块来刷新数据。
Serving a query first can leave too few reads to finish the move.
如果先满足查询请求，剩余的可读次数就可能不足以完成迁移。

### 16 · 查询与刷新争用

The OCP HBF specification v0.7.0 prohibits the host from issuing refresh and read commands to the same NAND die at the same time.
OCP 的 HBF 规范 v0.7.0 禁止主机同时向同一颗 NAND 芯片发出刷新命令和读取命令。
Issuing a refresh command can therefore delay a query read on that die.
因此，刷新命令可能让访问同一颗芯片的查询多等一段时间。
How can the host deliver the requested pages promptly while reserving enough reads to finish the move?
主机如何在为迁移留足读取次数的同时，尽快交付查询所需的页面？
