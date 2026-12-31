# 中英逐句修改对照 · 待作者确认

[五页 PDF](review.pdf) · [只看改后句](candidate.md) · [审稿意见和评分](review.md) · [量纲与依据](README.md)

每组按工作页或研究笔记的原句、表项或原始问题定位。英文建议下一行是对应中文。部分条目把表格数据写成句子，或补入文献依据。项目里还没有作者完成的引言和背景正文。

## 为什么向量检索需要高带宽

向量库的大小决定需要多少容量。每次查询搬运的数据量和每秒查询数决定带宽需求。

### 01 · 检索目标

原文摘录 · [paper/notes.tex 第 18 行](../../../paper/notes.tex#L18)

```text
How many queries per second can a GPU sustain at a target recall and response time when the vectors exceed its HBM budget?
```

修改建议

```text
We study GPU-based approximate nearest neighbor search (ANNS) when the original vectors exceed the available high-bandwidth memory (HBM).
我们研究原始向量库超出可用高带宽内存（HBM）容量时的 GPU 近似最近邻检索（ANNS）。
How can the service maximize sustained throughput while meeting its recall and tail latency targets?
在满足召回率和尾延迟要求的前提下，检索服务如何实现最高的持续吞吐？
```

把召回和尾延迟放在服务层面。用稳定吞吐定义目标。 [服务目标与口径](../../../paper/writing.md#L33-L36)

### 02 · 容量算例

原文摘录 · [paper/notes.tex 第 28 行](../../../paper/notes.tex#L28)

```text
One billion vectors (projection) & 1.024 TB
```

修改建议

```text
A billion 512-dimensional FP16 vectors alone would take 1.024 TB.
仅十亿条 512 维 FP16 向量就需要 1.024 TB。
```

补齐维数和精度，用容量算例说明规模。 [容量表](../../../paper/notes.tex#L23-L34)

### 03 · 检索路径

原文摘录 · [paper/writing.md 第 26 行](../../../paper/writing.md#L26)

```text
本文先研究候选筛选后用原向量评分的路径。
```

修改建议

```text
The GPU first filters candidates using an index in HBM and then reranks the remaining candidates using their original vectors.
GPU 先用 HBM 中的索引筛选候选，再用原始向量对保留的候选进行精排。
```

先说明谁做精排，读者才知道为什么要传回原向量。 [精排路径](../../../paper/README.md#L67-L70)

### 04 · 传输需求

原文摘录 · [paper/README.md 第 68 行](../../../paper/README.md#L68)

```text
同批多个查询共享一页时，只发一次请求并保留查询归属。
```

修改建议

```text
In our simulation, the GPU fetched the lists of vectors that the index selected for each query.
在模拟中，GPU 读取索引为每条查询选出的向量列表。
Within each batch of 128 queries, we combined requests for the same 4 KiB page.
每批有 128 条查询，我们合并了批内对同一 4 KiB 页的读取请求。
Full-page transfers averaged 38.8 MB per query, or 1.02 TB/s at 26,399 queries per second.
按整页回传计算，平均每条查询传输 38.8 MB，在每秒完成 26,399 条查询时，平均回传带宽为 1.02 TB/s。
```

按同一配置折算整页回传量，让读者看见传输需求。 [工作页 A、B](../../../paper/working.pdf#page=2) · [同批表和单位](../../../paper/figures/motivation.tex)

> 工作页 A、B  ·  1,024 条闭环请求，召回率门槛 95%。9,465.1 页/查询 × 4,096 字节/页 × 26,399 查询/秒 ≈ 1.02 TB/s。这是模拟中的整页回传带宽。

## 图检索和列表检索各受什么限制

图遍历可能还不知道下一页的地址。列表检索能早些确定地址，却需要接收空间。

### 05 · HBF 的适用条件

原文摘录 · [paper/notes.tex 第 66 行](../../../paper/notes.tex#L66)

```text
A stack of NAND dies with a base die that exposes parallel channels
```

修改建议

```text
High-bandwidth flash (HBF) can store the original vectors and deliver them over parallel channels when the GPU can request many pages at once.
高带宽闪存（HBF）可以存储原始向量，并在 GPU 能够同时请求大量页面时，通过多个通道并行传回这些向量。
```

说明何种请求能利用并行通道，避免从容量直接推断吞吐。 [OCP §4.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=15) · [并行通道](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=17)

### 06 · 图遍历

原文摘录 · [paper/notes.tex 第 86 行](../../../paper/notes.tex#L86)

```text
Read a frontier, inspect neighbors, then choose the next frontier.
```

修改建议

```text
Graph search can limit parallel reads because the GPU often needs the neighbors on one page to decide which pages to fetch next.
图检索中，GPU 往往要先读出一页中的邻居，才能决定接下来要取哪些页，这限制了可并行发起的读取数量。
```

直说下次读什么依赖上次读到了什么。 [BANG 算法 2](https://arxiv.org/pdf/2401.11324#page=6)

### 07 · 列表取页

原文摘录 · [paper/notes.tex 第 91 行](../../../paper/notes.tex#L91)

```text
How much space must the GPU reserve to accept the selected pages?
```

修改建议

```text
List search exposes many page addresses at once, but buffering a whole batch in HBM can limit the batch size.
列表检索可以一次确定许多页的地址，但如果要在 HBM 中缓存整批返回的页面，接收空间就会限制批量大小。
For 256 queries, our list implementation would need 9.56 GiB of HBM in total, exceeding the 7 GiB budget.
每批 256 条查询时，我们的列表检索实现总共需要 9.56 GiB 的 HBM，超过了 7 GiB 的配额。
```

说明整批接收的空间代价，9.56 GiB 是该实现的总需求。 [SPANN §3](https://proceedings.neurips.cc/paper_files/paper/2021/file/299dc35e747eb77177d9cea10a802da2-Paper.pdf#page=3) · [工作页 A](../../../paper/working.pdf#page=2)

> 对照范围  ·  BANG 和 SPANN 提供两类访问方式。显存数字来自项目的列表实现。整批接收 256 条查询超出配额，因此这个配置没有吞吐数据。

## GPU 精排为何改变了显存分配

索引可以帮 GPU 少取一些页。取回的页还要保留到最后一次评分结束。

### 08 · 已有的分组流水和 HBF 研究

原文摘录 · [paper/writing.md 第 65 行](../../../paper/writing.md#L65)

```text
已研究 HBF 向量检索，在靠近 HBF 处精排
```

修改建议

```text
RUMMY transfers data from host memory in groups so that the GPU can process one group while the next arrives.
RUMMY 分组传输主存中的数据，让 GPU 在处理一组数据时接收下一组。
Ko et al. studied how read dependencies and query batching affect retrieval on HBF.
Ko 等人研究了读取依赖和查询组批如何影响 HBF 上的检索。
HAVEN moves reranking near HBF to avoid sending the original vectors back to HBM.
HAVEN 将精排移到 HBF 附近，从而省去将原始向量传回 HBM 的开销。
```

交代已有成果，明确哪些技术已有先例。 [RUMMY §4.3.3](https://www.usenix.org/system/files/nsdi24-zhang-zili-pipelining.pdf#page=9) · [Ko 等 §IV–VIII](https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf#page=6) · [HAVEN §3.1](https://arxiv.org/html/2603.01175v1#S3.SS1)

### 09 · GPU 精排的空间代价

原文摘录 · [paper/notes.tex 第 61 行](../../../paper/notes.tex#L61)

```text
A larger index leaves less room for incoming pages at the same memory budget.
```

修改建议

```text
When the GPU reranks candidates, a larger filtering index can reduce page reads but leaves less HBM to receive the remaining pages.
由 GPU 精排时，扩大筛选索引有机会减少读页数，也会挤占接收其余页面所需的 HBM 空间。
```

把少读页的好处与空间代价放在一起。 [显存分配问题](../../../paper/writing.md#L11-L19)

### 10 · 何时才能发起下一次读取

原文摘录 · [paper/writing.md 第 44 行](../../../paper/writing.md#L44)

```text
最后一个使用者读完后才能覆盖这块空间。
```

修改建议

```text
In our design, the GPU reserves a buffer before issuing a read and can reuse it only after scoring finishes for every query that uses the data.
在我们的设计中，GPU 要在发起读取前预留接收缓冲区，直到所有用到这批数据的查询都完成相应评分，才能复用该缓冲区。
```

从提交讲到最后一次评分，明确安全复用的条件。 [提交与回收](../../../paper/README.md#L69)

> 既有研究  ·  RUMMY §4.3.3、Ko 等 §IV–VII、HAVEN §3.1。对照的是分组、读取依赖与精排位置。文献及引用位置见逐句对照表。

## 哪些决策值得一起调优

发起一次读取前，GPU 需要知道下一页在哪里，也要为返回的数据留出空间。

### 11 · 已知地址仍要等待

原文摘录 · [paper/notes.tex 第 113 行](../../../paper/notes.tex#L113)

```text
How long are reads blocked by live data in the return buffers?
```

修改建议

```text
HBF channels can remain idle even when the GPU knows which pages to read next but has no free buffer.
即使 GPU 已经知道下一步要读哪些页，如果没有空闲缓冲区，HBF 通道仍可能闲置。
```

说明即使地址已知，接收空间也可能限制并行读取。 [批间空档](../../../paper/evidence.md#L26)

### 12 · 独立的流水模拟

原文摘录 · [paper/README.md 第 21 行](../../../paper/README.md#L21)

```text
等槽占无载荷回传时间的 81.30%，占总时间的 21.69%
```

修改建议

```text
In a separate simulation with two receive buffers, waiting for the GPU to finish scoring and free a buffer accounted for 21.69% of total execution time.
在另一组使用两个接收缓冲区的模拟中，等待 GPU 完成评分并释放缓冲区的时间占总执行时间的 21.69%。
```

保留一个分母，写明来自另一组流水模拟。 [工作页 C](../../../paper/working.pdf#page=2) · [时间分母](../../../paper/evidence.md#L26)

### 13 · 待验证的创新问题

原文摘录 · [paper/writing.md 第 19 行](../../../paper/writing.md#L19)

```text
显存受限时，按查询完成时间联合分配索引和接收区、决定发页时机，有机会优于分别追求最少读页或最高设备带宽。
```

修改建议

```text
The system must decide how much HBM to allocate to the filtering index and how many pages to read in parallel.
系统需要决定为筛选索引分配多少 HBM，以及同时读取多少页。
With the same HBM budget and the same recall and tail latency targets, can tuning these decisions together sustain higher throughput than tuning them separately?
在相同的 HBM 配额、召回率目标和尾延迟上限下，联合调优这两项决策能否比分别调优获得更高的持续吞吐？
```

把创新主张收敛为两个可调决策，比较联合与分别调优。 [原假设](../../../paper/writing.md#L19) · [对照缺口](review.md)

> 工作页 C  ·  相同的 1,024 条请求重放两遍，共 32 批、30 个批间间隔。等缓冲区释放共 11.405 ms，占 52.573 ms 总时间的 21.69%。这段时间不能直接折算为加速。

## 读刷新怎样影响正在执行的查询

即使应用只读，闪存也可能需要维护。主机要在保护数据的同时，尽快把所需页面交给 GPU。

### 14 · 只读负载也要刷新

原文摘录 · [paper/README.md 第 71 行](../../../paper/README.md#L71)

```text
存储管理负责读计数、刷新迁移、版本切换与旧块回收。
```

修改建议

```text
Repeated reads of popular vectors can cause errors in the same NAND block even in a read-only service.
即使检索服务只读，反复读取热门向量也可能使同一 NAND 块中的数据出错。
To protect against this read disturb, the host must schedule a refresh as the block approaches the device’s read limit.
为防止这种读干扰损坏数据，主机需要在该块的读取次数接近设备规定的上限时安排刷新。
```

先交代读干扰风险和刷新目的，避免读者把刷新理解为更新索引。 [读干扰机理 §2.1](https://arxiv.org/pdf/1805.03283#page=2) · [OCP §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118)

### 15 · 刷新本身也要读取

原文摘录 · [paper/refresh.md 第 27 行](../../../paper/refresh.md#L27)

```text
每代读额度须覆盖未确认读、本批新读和迁出源读。
```

修改建议

```text
In our model, the host refreshes a block by reading its valid pages and copying them to a new block.
在我们的模型中，主机通过读出一个块中的有效页并将其复制到新块来刷新数据。
If the host serves a query from that same block first, it may have too few reads left to finish the move.
如果先从同一个块读取查询所需的页面，该块剩余的可读次数就可能不足以完成迁移。
```

说明模型为何要在到达阈值前为迁移预留读取次数。 [第 107 批算例](../../../paper/refresh.md#L11-L13) · [有效页迁出约束](../../../paper/refresh.md#L27)

### 16 · 查询与刷新争用

原文摘录 · [paper/refresh.md 第 11 行](../../../paper/refresh.md#L11)

```text
简单地给前台读更高优先级，解决不了这个冲突。
```

修改建议

```text
The Open Compute Project’s HBF specification v0.7.0 prohibits the host from issuing refresh and read commands to the same NAND die at the same time.
开放计算项目的 HBF 规范 v0.7.0 禁止主机同时向同一颗 NAND 裸片发出刷新命令和读取命令。
Issuing a refresh command can therefore delay a query read on that die.
因此，刷新命令可能让访问同一颗裸片的查询多等一段时间。
How can the host deliver the requested pages promptly while reserving enough reads to finish the move?
主机如何在为迁移留足读取次数的同时，尽快交付查询所需的页面？
```

把同一裸片的发令限制与查询等待联系起来。 [OCP §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118) · [调度问题](../../../paper/refresh.md#L27-L29)

> 规范与模型  ·  OCP v0.7.0 §11.5 规定主机的刷新责任和同一裸片的发令限制。迁移及读取次数的核算属于本项目模型。读刷新只占存储管理的一部分。
