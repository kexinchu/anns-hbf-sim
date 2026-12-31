# 第一轮逐句提案

T199 · writter · 仅用于审阅。原工作页中的 A、B 和 C 分别为同批对照、调批对照和独立流水案例。采用工作页的模拟条件。初版问题及处置见[评审记录](review.md)。

### 01 · 检索目标

How can a GPU sustain the highest query rate for approximate nearest neighbor search (ANNS) when the vectors exceed its high-bandwidth memory (HBM) budget and queries must meet recall and tail latency targets?
当向量库超过 GPU 的高带宽内存（HBM）配额时，如何在满足召回率和尾延迟要求的前提下，让 GPU 持续处理尽可能多的近似最近邻检索（ANNS）查询？

### 02 · 容量算例

A billion 512-dimensional FP16 vectors alone would take 1.024 TB.
仅十亿条 512 维 FP16 向量就需要 1.024 TB。

### 03 · 高带宽闪存

High-bandwidth flash (HBF) can store the original vectors and use parallel channels to deliver many candidates at once for GPU reranking.
高带宽闪存（HBF）可以存放原始向量，并通过多个通道并行传回大量候选向量，供 GPU 精排。

### 04 · 按工作页 A 和 B 同批列表行换算

In our simulated list search with 128 queries per batch, returning 38.8 MB per query at 26,399 queries per second requires 1.02 TB/s on average.
在每批 128 条查询的列表检索模拟中，平均每条查询回传 38.8 MB，每秒完成 26,399 条查询，所需的平均回传带宽为 1.02 TB/s。

### 05 · 图遍历

During graph search, the GPU may need the neighbors from one read to decide which page to fetch next.
图检索中，GPU 可能要先读出邻居，才能决定下一步读取哪一页。

### 06 · 列表取页

A list search can request many pages as soon as it selects the lists, but fetching a whole batch at once requires room for every page it returns.
列表检索一旦选定列表就可以并行请求许多页，但一次取回整批数据需要为所有返回页预留空间。

### 07 · 已有工作

HAVEN ranks candidates near HBF, whereas our question is how to supply a GPU that ranks the candidates itself.
HAVEN 在 HBF 附近为候选排序，我们研究的是如何为自行给候选排序的 GPU 提供数据。

### 08 · 索引和接收区

How much HBM should the GPU spend on filtering out candidates if each extra byte of index space leaves one less byte for incoming vectors?
索引每多占一个字节，接收向量就少一个字节，GPU 应该把多少 HBM 用于筛除候选？

### 09 · 请求时机

Even when the next page address is known, the GPU can issue the read only if it has a free buffer to receive the page.
即使已经知道下一页的地址，GPU 也要等到有空闲缓冲区接收这一页时才能发起读取。

### 10 · 单独的流水模拟

In a separate simulation with two receive buffers, waiting for the GPU to finish scoring and free a buffer accounted for 21.69% of total execution time.
在另一组使用两个接收缓冲区的模拟中，等待 GPU 完成评分并释放缓冲区的时间占总执行时间的 21.69%。

### 11 · 读干扰

Even a read-only search service must refresh a NAND block when repeated reads reach the device’s read-disturb threshold.
即使检索服务只读，反复读取一个 NAND 块达到设备的读干扰阈值时，也必须刷新该块。

### 12 · 迁移中的查询

How can the system serve a query that needs just two pages while reserving enough reads to move all valid pages out of the block?
当查询只需两页时，系统如何在为迁走该块全部有效页留足读取次数的同时，及时交付这两页？
