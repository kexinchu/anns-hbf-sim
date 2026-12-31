# T235 · 逐句对照与接入位置

[完整预览](preview.pdf) · [中英逐句校读](bilingual.pdf) · [审阅和依据](review.md)

## §§4–5 新增正文

原稿在 §3.3 后直接进入参考文献，两节原文均为空。下列代码是完整新增内容，每行英文后的注释给出中文。页码和字号以预览 PDF 为准。

### §4 System Overview 与图 2

新增 [sections/overview.tex](sections/overview.tex)。

```latex
\section{System Overview}\label{sec:overview}
% 系统概览

To keep HBF supplying candidate pages, we fetch one group while the GPU scores another.
% 为使 HBF 持续供应候选页，我们在 GPU 为一组候选评分时取回另一组候选页。
Each group occupies a buffer in HBM, called a \emph{slot}, from its first read until scoring finishes.
% 每组候选从发出首次读取请求到评分结束都占用一块 HBM 缓冲区，称为接收槽。
A refresh that delays the last page of a group can therefore delay both scoring and the next read into that slot.
% 因此，如果读刷新延误了一组的最后一页，整组评分和下一次向该槽读入数据都可能推迟。

Figure~\ref{fig:group-overview} shows three steps for a batch of queries.
% 图 2 展示一批查询的三个处理步骤。
\textbf{1.~Select.} The GPU uses the index in HBM to select lists, combines requests for the same page, and divides the pages into groups.
% 1. 选择。GPU 利用 HBM 中的索引选择列表，合并同页请求，并将页面分组。
\textbf{2.~Fetch.} The GPU reserves a slot for each group before requesting its pages from HBF.
% 2. 取页。GPU 在向 HBF 请求每组页面前，先为该组预留一个接收槽。
\textbf{3.~Score.} The GPU scores groups in order, starting each only after all its pages arrive and the GPU finishes updating the results for the preceding group (Section~\ref{sec:supply}).
% 3. 评分。GPU 依次为各组评分，只有本组页面全部到齐且前一组结果更新完毕后，才能开始为本组评分（第 5.1 节）。
The GPU uses each group's scores to update the candidate set it initialized during list selection.
% GPU 用各组分数更新选择列表时建立的初始候选集。
It returns the ten closest candidates with distinct IDs for each query.
% GPU 为每条查询返回最近的十个 ID 各不相同的候选。

\begin{figure}[!htb]
  \centering
  \fbox{\begin{minipage}{0.94\columnwidth}
    \small
    \centering
    \textbf{Two slots for three groups (placeholder)}\\[3pt]
    % 三组候选共用两个接收槽（占位图）
    \textbf{1.~Select.} GPU identifies pages for A, B, and C\\[2pt]
    % 1. 选择。GPU 确定 A、B 和 C 所需的页
    \textbf{2.~Fetch.} A lacks one page while B holds a slot\\[3pt]
    % 2. 取页。A 还缺一页，此时 B 仍占用一个槽
    \begin{tabular*}{0.99\linewidth}{@{\extracolsep{\fill}}ll@{}}
      \toprule
      Path & Source of A's last page\\
      % 路径、A 最后一页的来源
      \midrule
      Normal read & Original page in HBF\\
      % 正常读取，取自 HBF 中的原页
      Read after rewrite & Rewritten page in HBF\\
      % 写回后重读，取自 HBF 中已写回的页
      Direct delivery & Copy in the refresh buffer\\
      % 直接交付，取自刷新暂存区中的副本
      \bottomrule
    \end{tabular*}\\[4pt]
    \textbf{3.~Score.} Score A $\rightarrow$ release A's slot for C
    % 3. 评分。A 评分结束后，释放接收槽供 C 使用
  \end{minipage}}
  \caption{Direct delivery lets A receive its last page before the controller writes that page back to HBF.}
  % 直接交付让 A 在控制器将最后一页写回 HBF 之前就能拿到该页。
  \label{fig:group-overview}
\end{figure}

\begin{samepage}
In this two-slot example, A lacks one page, B is still receiving pages, and the GPU already knows which pages to read for C.
% 在这个双槽示例中，A 只缺一页，B 仍在接收页面，GPU 已知道 C 需要读取哪些页。
If a refresh blocks the read for A's missing page, other dies can still serve B.
% 如果刷新阻塞了对 A 所缺页面的读取，其他裸片仍可为 B 供数。
As long as B occupies its slot, C must wait for the GPU to finish scoring A.
% 只要 B 仍占用自己的槽，C 就必须等 GPU 完成 A 的评分。
If the missing page belongs to the block undergoing refresh, the controller can deliver it directly from the refresh buffer.
% 如果所缺的页位于正在刷新的块内，控制器可以从刷新暂存区直接交付该页。
For a queued read from another block on the same die, the controller can briefly defer the next write (Section~\ref{sec:refresh}).
% 若排队的读请求指向同一裸片上的另一个块，控制器可短暂推迟下一次写入（第 5.2 节）。
\par\end{samepage}
```

### §5 Design

新增 [sections/design.tex](sections/design.tex)。

```latex
\section{Design}\label{sec:design}
% 系统设计

\subsection{Overlapping Reads with GPU Scoring}\label{sec:supply}
% 让读页与 GPU 评分重叠

Even when HBF transfers data quickly, gaps between transfers can limit QPS (Observation~1).
% 即使 HBF 回传数据很快，传输之间的空档仍可能限制吞吐量（观察 1）。
To shorten these gaps, we schedule reads across groups and batches once the GPU has selected the lists for each query.
% 为缩短传输空档，GPU 为每条查询选定列表后，我们就跨组、跨批调度这些列表的读取请求。

\noindent\textbf{Placing vectors on pages.}
% 将向量放入页面。
Following SPANN~\cite{spann}, we use cluster heads to select lists and replicate some vectors near cluster boundaries.
% 我们沿用 SPANN 的思路，根据聚类中心选择列表，并为部分位于聚类边界附近的向量保留副本。
We store the replicas in auxiliary lists so that the GPU can read a primary list without also fetching its associated replicas.
% 我们将副本存放在辅助列表中，使 GPU 可以只读主列表，无需同时读取对应的副本。
The GPU ranks the cluster heads in HBM by distance to the query.
% GPU 按照聚类中心与查询的距离，对 HBM 中的聚类中心排序。
In one configuration, it fetches primary lists for the 93 closest heads and auxiliary lists for the closest 38.
% 在一种配置中，GPU 读取最近的 93 个聚类中心对应的主列表，以及最近的 38 个聚类中心对应的辅助列表。
Skipping auxiliary lists saves reads but can reduce recall when a neighbor appears only in a skipped list among the selected clusters.
% 跳过辅助列表可以减少读取，但当某个近邻在选中的簇里仅出现在被跳过的列表中时，召回率可能降低。

We pack each list into consecutive logical pages and stripe the pages across HBF channels and dies.
% 我们将每个列表装入逻辑上连续的页面，再把这些页条带化分布到 HBF 的各个通道和裸片。
The GPU reads entire lists, so one 4~KiB page can supply four 1~KiB candidates for the same query.
% GPU 读取整个列表，因此一个 4 KiB 页可以为同一查询提供四个各占 1 KiB 的候选向量。
The average number of distinct candidates per page falls when we read padding at list boundaries or multiple copies of the same vector.
% 如果读到了列表末尾的填充或同一向量的多个副本，每页平均提供的不同候选数就会减少。

\noindent\textbf{Sharing reads within a batch.}
% 在批内共享读取。
The GPU records which queries selected each list in a bitmap.
% GPU 用位图记录每个列表由哪些查询选中。
It walks the selected lists in directory order and requests each page once for the batch.
% GPU 按目录顺序遍历选中的列表，整批只向每个所需页面发出一次读取请求。
The bitmap identifies the queries for which the GPU must compute distances on that page.
% GPU 根据位图确定需要为哪些查询计算该页上的向量距离。

\noindent\textbf{Reusing slots.}
% 复用接收槽。
The pages of an entire batch may exceed the HBM space left after reserving memory for the index, queues, scoring, and refresh.
% 为索引、队列、评分和刷新预留显存后，剩余 HBM 空间可能放不下一整批页面。
We divide that space into slots and split the page sequence into groups that each fit in one slot.
% 我们将剩余空间划分成接收槽，并把页序列划为若干组，每组都能放入一个槽。
The GPU assigns a slot only if it is free and the number of active groups is below a configured limit.
% 只有在有空槽且活动组数低于预设上限时，GPU 才为新组分配接收槽。
Each reuse advances the slot's generation number.
% 每次复用接收槽时，其代次号递增。
The GPU maps each page to a channel and an address within that channel, then queues a read with the destination and slot generation.
% GPU 将每页映射到一个通道及通道内地址，再将携带目标位置和接收槽代次的读取请求放入队列。
Each read consumes one request credit at issue, limiting the number of outstanding page reads.
% 每发出一次读取消耗一个请求额度，由此限制在途页读数。
The GPU returns the credit only after the page arrives and the completion record confirms success at the expected destination and generation.
% 只有页面到达且完成通知确认该页成功落在预期代次和目标位置时，GPU 才归还请求额度。
After updating the top ten candidates for every query that uses the group, the GPU releases its slot without waiting for the entire batch.
% GPU 为使用该组的所有查询更新前十名候选后即可释放该槽，无需等到整批结束。

\noindent\textbf{Preparing the next batch.}
% 提前准备下一批。
A slot can sit idle while the GPU selects the next batch's lists.
% GPU 为下一批选择列表时，接收槽可能闲置。
We admit up to two batches at a time.
% 我们最多允许两批查询同时在途。
When the GPU can either select lists for an admitted batch or start scoring a ready group, it selects the lists first.
% 当 GPU 既可以为已准入的批次选择列表，又可以为已就绪的组开始评分时，优先选择列表。
The GPU can then issue reads for the next batch while scoring the current one.
% 这样，GPU 就可以在为当前批评分时发出下一批的读取请求。

A large first group delays the start of scoring, whereas small groups require more submissions and scoring passes.
% 首组过大会推迟首次评分，组过小又会增加提交和评分的次数。
Prefetching too many groups can also slow scoring because returning pages compete with the GPU for HBM bandwidth.
% 预取过多组也会拖慢评分，因为回传页的写入与 GPU 评分争用 HBM 带宽。
We can therefore limit prefetching independently of slot capacity, for example by allowing only three active groups in a pool of four slots.
% 因此，我们可以独立于接收槽池的容量限制预取，例如在四个接收槽中最多允许三组同时活动。

\subsection{Limiting Delays from Read Refresh}\label{sec:refresh}
% 减少读刷新带来的延误

A refresh on one die can stall an entire group (Observation~2).
% 一颗裸片上的刷新可能阻塞整组候选的评分（观察 2）。
If the missing page belongs to the block undergoing refresh, the refresh itself reads that page.
% 如果所缺的页属于正在刷新的块，刷新本身就会读取这一页。
If it belongs to another block on the same die, the query may have to wait for an erase or a page program.
% 如果该页属于同一裸片上的另一个块，查询可能需要等待擦除或页编程操作完成。

\noindent\textbf{Reserving reads for refresh.}
% 为刷新预留读取次数。
Our model assumes immutable vectors, correctable reads, and uninterrupted power.
% 我们的模型假设向量内容不变、读出的数据可以纠错且供电不中断。
The host schedules reads and refreshes through a controller that enforces the same-die command restriction~\cite{ocphbf}.
% 主机通过控制器安排读取和刷新，控制器执行同一裸片上的命令互斥要求。
We model an in-place refresh that reads a whole block into a separate HBM buffer, erases the block, and programs every page back in order.
% 我们模拟原址刷新，将整块读入独立的 HBM 暂存区，擦除该块，再按顺序写回每一页。
For a 1~MiB block, the controller sets aside 256 of the reads allowed by the block's threshold, one per page.
% 对于 1 MiB 的块，控制器在块读阈值内为每页预留一次读取，共预留 256 次。
It checks each foreground request as it enters the queue, accounting for reads already admitted but still in flight.
% 控制器在每个前台请求到队时检查剩余读取次数，并计入已经获准但仍在途的读取。
If another foreground read would consume the reserve, the controller starts a refresh and stops admitting reads of the old block contents.
% 如果再发一次前台读会占用预留次数，控制器就启动刷新，并停止批准新的旧块读取。

\noindent\textbf{Serving queries from the refresh buffer.}
% 从刷新暂存区向查询供数。
Before copying the block, the controller waits for all reads of the old version to finish.
% 复制该块前，控制器等待所有读取旧版本的请求完成。
It copies pages with queued requests first.
% 控制器优先复制已有请求在队列中等待的页。
Once a requested page passes error correction and reaches the refresh buffer, the controller can copy it into the waiting group's slot.
% 所需页通过纠错并到达刷新暂存区后，控制器即可将其复制到等待该页的组所占的接收槽。
It acknowledges the request only after the copy reaches the designated slot position.
% 控制器仅在副本到达指定槽内位置后才确认请求完成。
This costs an extra HBM copy but avoids waiting for the page to be programmed and read again.
% 这需要额外执行一次 HBM 内复制，却省去了等待该页写回和重读的时间。
The controller retains the refresh buffer until HBF acknowledges every page write and all copies to query slots finish.
% 只有当 HBF 确认所有页面均已写回，且所有向查询接收槽的复制均已完成时，控制器才释放刷新暂存区。

\noindent\textbf{Making room for reads on the same die.}
% 为同一裸片上的读取留出时间。
Our model treats the erase and first page program as one uninterrupted step.
% 在模型中，擦除与第一页编程是一个不可中断的步骤。
Each subsequent page program is a separate step.
% 此后，每页编程各占一步。
Between maintenance steps, the controller can issue up to 256 queued foreground reads to that die.
% 在两个维护步骤之间，控制器最多可以向该裸片发出 256 个已排队的前台读请求。
If reads remain queued, it can grant one additional time window before the next write step to serve more of those reads.
% 若队列中仍有读请求，控制器可在下一步擦写前额外让出一个时间窗口，继续服务其中的读请求。
Our model caps these extra windows at a total of 6.4~ms per block.
% 模型将每块所有额外窗口的总时长限制在 6.4 ms 以内。
With or without the extra window, the controller stops issuing foreground reads to the die and drains outstanding reads before each maintenance step.
% 无论是否额外让行，控制器都会在每个维护步骤前停止向该裸片发出前台读，等待在途读取结束。
It then executes the step without interruption.
% 随后控制器执行该步骤直至完成。
The cap excludes the time to drain outstanding reads.
% 这项上限不包括等待在途读取结束的时间。

Refresh buffers compete with query slots for HBM capacity.
% 刷新暂存区和查询接收槽共用有限的 HBM 容量。
When all refresh buffers are in use, the controller pauses new submissions while outstanding reads and refreshes continue.
% 当所有刷新暂存区均被占用时，控制器暂停接收新提交的请求，已在途的读取和刷新仍继续执行。
It resumes submissions when buffer occupancy reaches a lower threshold.
% 暂存区占用数降至较低的阈值后，控制器恢复接收新请求。
In Figure~\ref{fig:group-overview}, direct delivery supplies A's last page, but C can reuse A's slot only after the GPU finishes scoring A.
% 在图 2 中，直接交付使 A 的页面到齐，但 C 只有在 GPU 完成 A 的评分后才能复用该槽。
The controller may still be writing back the rest of the block.
% 此时控制器可能仍在写回该块的其他页。
```

## §3.3 可独立采用的两句过渡

两项均已放入完整预览，分别对应 sections/motivation.tex 的第 177 和 180 行。[过渡补丁](transition.patch)可以单独审阅。其余句子原样保留。

### 第 177 行

把第一个问题落在供数与评分如何重叠。前一句已交代索引和接收区争用空间，保留这层取舍。

原文

```latex
Can tuning index size and read concurrency together sustain higher QPS than tuning them separately under these constraints?
% 在这些约束下，联合调优索引大小与读取并发度能否比分别调优获得更高的持续吞吐量？
```

拟改

```latex
Once the GPU has selected the candidates for each query, how can HBF supply one group of pages while the GPU scores another?
% GPU 为每条查询选出候选后，怎样才能在 GPU 为一组候选评分时让 HBF 供应另一组候选页？
```

### 第 180 行

与第一问平行，同时交代完成刷新和缩短等待两项要求。

原文

```latex
The host must also decide when to refresh each block to limit the wait for the last page of a group (Observation~2).
% 主机还需决定何时刷新各个块，以缩短等待每组最后一页的时间（观察 2）。
```

拟改

```latex
How can the host complete each refresh while limiting the wait for the last page of a group (Observation~2)?
% 主机怎样在完成每次刷新的同时，缩短等待每组最后一页的时间（观察 2）？
```

## 编译入口

[设计补丁](design.patch)还包含以下两处接入改动。在主稿分支中依次读入概览和设计，并把两个新文件加入 MAIN_SRC 以便编辑后自动重编。保留单独排参考文献的设置和独立工作表。

### main.tex

```diff
--- a/main.tex
+++ b/main.tex
@@ -32,7 +32,9 @@
   \section{Motivation}\label{sec:motivation}
   % 研究动机
   \input{sections/motivation}
-  \clearpage % Keep references separate while reviewing the opening sections.
+  \input{sections/overview}
+  \input{sections/design}
+  \clearpage % Keep references separate while reviewing the draft.
 \fi
 \bibliographystyle{unsrt}
 \bibliography{references}
```

### Makefile

```diff
--- a/Makefile
+++ b/Makefile
@@ -9,6 +9,7 @@
 TEXMF     := $(BUILD)/texmf
 MAIN_SRC  := Makefile main.tex usenix.sty references.bib \
              sections/introduction.tex sections/background.tex sections/motivation.tex \
+             sections/overview.tex sections/design.tex \
              tables/storage.tex figures/recall-qps/recall-qps.pdf
 WORK_SRC  := Makefile main.tex usenix.sty references.bib \
              notes.tex figures/motivation.tex
```

