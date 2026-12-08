# GPU 常驻单 query 路径：完整 10M 后端实测

本次把页服务、FP16 整理、评分、候选维护和下一轮请求推进接入同一个 cooperative CUDA kernel。A-demand / A-cache / B / C 共用该实现，保留普通 FP16 和真实 Tensor Core 两种评分方式。逐轮正确性通过后，再运行独立计时和 profiler。

结论：逐批 CPU 控制与同步已经移除；当前 Tensor Core 路径仍慢约 5.8%–6.8%。B/C 在此保留样本上有较低的完整 GPU query 时间，但这些是显存页后端的物理 GPU 测量，不能称作真实 HBF query 延迟。

## 实现和资源合同

`resident.cu`：1 个控制 CTA + 8 个工作 CTA，每 CTA 256线程，通过 cooperative launch 保证可驻留执行。每工作 CTA 持有最多4页，合计32个页信用。工作 CTA 完成整块处理后再取得下一块，是4页融合的 coupled 执行；本轮未重做 split 对比。

设备内流程：

1. 控制 CTA 从 top-L 取至多16个未展开节点，从**已到达缓存页**读取64条邻接边；去重并发布本轮页任务。
2. 工作 CTA 领取任务后才开始读原始4KiB页。缓存命中不重新读后端；缺页或容量超限显式返回错误，不截断搜索。
3. 到达页原地转换 FP32 向量为 FP16。所有原始float读取在覆盖写之前完成；邻接表保持原位。没有额外持久化FP16副本。
4. A-demand只评分需求节点；A-cache在新页到达时评分整页，但只将需求节点加入导航；B/C将新页节点也加入导航。评分缓存、discovered、expanded状态全在GPU。
5. 普通FP16对照使用FP16输入转FP32 SIMT乘加及warp归约，并非half2低精度输出算术；Tensor路径把至多12个节点整理为16×208矩阵，用WMMA FP16乘法、FP32累加。每个工作CTA的整理、同步和矩阵填充都包含在时间内。
6. 控制 CTA 合并新候选和旧top-L，确定下一轮父节点，再发布请求；无逐轮host决策或读回。

top-L代替旧host frontier堆的理由：相同score/id全序下，top-L阈值单调变紧；被排出top-L的旧候选不会重新合格。从top-L中取未展开节点，等价于旧堆跳过已展开节点并在低于阈值处停止。这个转换还通过了逐轮父节点、候选、top-L和读页集合验证。

所有方案使用相同资源：64MiB活动页缓存、相同状态/队列容量、32页信用、width16。L保持已有冻结值：A/Ac=154、B=99、C=86，没有用本次test latency重新选L。非后端设备live allocation约230.68MB（含状态、映射、分数及校验缓冲），不能只把64MiB当作总显存开销。

先使用有缺页检查的查询夹具验证，再构建完整10M后端：3,333,334个4KiB页，13,653,336,064字节，包含完整FP32向量、neighbors和页尾空闲区内的节点ID。**最终结果没有使用“只放已知会访问页”的地址空间**；完整后端可响应任意合法页。图布局用于A/Ac/B，训练布局用于C。总device pool live/reserved约13.884/13.937GB，设置16GiB上限。

原始数据沿用现有200D inner-product、degree64的10M图；向量是已归档25M前缀中的first10M，查询来自既有冻结followup集合。本轮未重新构图或认证查询分布，不能称作新建官方CAGRA benchmark。

## 正确性和质量门槛

- 4方案 × 8个保留query × 2评分路径 = 64个逐轮配置；夹具和完整10M后端各验证一遍，全部通过。
- 对每一轮验证父节点顺序、新导航候选集合、top-L顺序、新读页集合；另验证最终答案、累计评分数、页数和轮数。
- 普通FP16与Tensor路径全部匹配同一FP16 host参考，平均recall@10均为 **97.5%**。8个query才是独立样本，不把4方案或7次计时重复当成更多独立query。
- 并列分数、重复邻接/自环、尾页和缺页失败路径，共24项边界配置通过。Compute Sanitizer memcheck及synccheck均报告0 errors。
- 设备时间戳检查读取→到达→转换→评分顺序；所有工作完成后才合并候选，下一轮发布晚于前一轮合并。
- 上一轮FP32为98.75%的质量差距**尚未恢复**。本次同召回比较成立于共同FP16语义下，不是FP32↔FP16同召回加速。

完整后端访问统计（两评分路径相同）：

|方案|平均页数|平均评分数|平均搜索wave数|recall@10|
|---|---:|---:|---:|---:|
|A-demand|7432.125|9335.375|18|97.5%|
|A-cache|7432.125|22296.375|18|97.5%|
|B|5394.750|16184.250|11.875|97.5%|
|C|5173.500|15520.500|10.625|97.5%|

## 真实 GPU query 时间

完整后端预先装入GPU；每次query清空查询状态和活动页映射，缓存按逻辑冷启动。保留分配，不依赖前一query的逻辑缓存命中。后端L1/L2硬件缓存未在正常计时中强制冲刷，也没有锁定时钟。

每配置7次，先取每query中位数，再对8个query求平均。CUDA Graph内显式external timing events覆盖状态重置和整个resident kernel。结果如下，单位ms：

|方案|普通FP16：设备query含reset|Tensor：设备query含reset|普通FP16：CPU收到结果|Tensor：CPU收到结果|
|---|---:|---:|---:|---:|
|A-demand|4.072|4.308|4.329|4.567|
|A-cache|4.098|4.378|4.350|4.630|
|B|2.837|3.021|3.090|3.276|
|C|2.671|2.847|2.919|3.100|

GPU resident主体分别为SIMT 3.955/3.982/2.721/2.555ms，Tensor 4.191/4.261/2.905/2.731ms。每query约0.117ms的设备状态重置已计入主表，没有隐藏在准备阶段。

CPU响应列包含graph提交、一次最终等待和top10结果读回；**query向量已经在GPU**，不包含query输入上传、编码或RPC。后端初次装载（每布局约22秒）也不属于逐query时间。不能用这些数和旧Python驱动器130ms左右的wall time直接相除，宣称等比例系统加速：后端驻留和host数据准备边界已改变。

Tensor相对SIMT主表慢5.79% / 6.82% / 6.47% / 6.57%。基于8个配对query的bootstrap区间见`paired_analysis.json`，只描述当前样本；固定SIMT先、Tensor后的运行顺序以及DVFS扰动仍是限制。

C相对B的SIMT设备时间均值降低5.86%，但不是每个query都赢：7/8变快，query6反而慢3.62%。这是当前小样本的结果，不证明训练布局普遍优越。

## 下一轮请求发出时间

同时记录“任务描述发布”和“工作CTA实际开始读页”。整轮发布不等于所有页同时开始读取：只有32个信用。`request_times_full.csv`保留完整逐query、逐wave曲线。

从resident入口到下一次实际读页的时间，单位μs；wave0为entry points，wave1是第一轮邻接扩展：

|方案|wave1 SIMT|wave1 Tensor|wave5 SIMT|wave5 Tensor|
|---|---:|---:|---:|---:|
|A-demand|51.072|52.224|1129.344|1203.328|
|A-cache|51.200|52.224|1148.672|1234.176|
|B|61.440|62.464|1377.152|1477.504|
|C|60.416|61.696|1431.424|1536.768|

同方案内，Tensor没有提前这些关键请求；到wave5延迟已累计约74–105μs。第一轮约1μs差异接近此平台globaltimer观察到的时间粒度，不应单独夸大。不同布局同编号wave完成的搜索工作不同，不能把C的wave5较晚解释成C整体较慢。

![完整后端query时间与实际请求推进](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/trace-page-layout-10m-2026-12-03/single-query-resident-20261207/resident_latency.png)

## Profiler：CPU空档消失后，瓶颈在哪里

Nsight Systems在B/query0上观察到每个query仅一个`resident`搜索kernel。kernel执行期间host只发出一次最终`cudaDeviceSynchronize`等待；没有逐批launch、候选读回或逐轮CPU控制。其前的状态清理是同一query的设备工作。常驻kernel一直存在不等于SM一直有效计算，内部仍可能等待页任务或合并。

完整13.65GB后端，NCU冷缓存控制、kernel replay 14 passes；计数器实测：

|B/query0|普通FP16|Tensor|
|---|---:|---:|
|profiler kernel duration|2.334ms|2.483ms|
|DRAM总带宽|17.38GB/s|16.28GB/s|
|DRAM读|20.58MB|20.43MB|
|DRAM写|19.98MB|19.99MB|
|L1 aggregate hit|29.57%|27.92%|
|L2 aggregate hit|66.66%|66.70%|
|long-scoreboard / active warp cycles|32.14%|31.58%|
|short-scoreboard / active warp cycles|5.57%|5.12%|
|HMMA指令|0|29822|
|Tensor管线 / elapsed cycles|0|0.0303%|

NCU时间与主表是不同运行/时钟状态，不混算加速比例。聚合计数包含控制CTA和工作CTA，不能直接归因到某一个阶段，也不能把warp等待百分比当作可相减的query时间。

普通FP16完整query平均阶段窗口：

|方案|页服务/评分等待窗口|候选合并|需求生成/任务发布|
|---|---:|---:|---:|
|A-demand|2.873ms|0.644ms|0.159ms|
|A-cache|2.898ms|0.645ms|0.159ms|
|B|2.042ms|0.439ms|0.107ms|
|C|1.955ms|0.394ms|0.095ms|

这些是控制器边界定义的阶段窗口，不是“纯读”“纯乘法”时间。余量包括入口、父节点选择、轮次交接和退出。主要观察：

- 页服务窗口约占resident主体73%–77%，GPU带宽仍远未饱和。当前只有8个工作CTA、32页信用，复制、格式整理、metadata访问及同步共同构成服务时间；不能把它全部归因为HBF或MMU。
- 候选合并约占15%–16%。当前控制CTA每轮用4096项容量的CUB radix sort合并至多3072新节点和L≤154旧候选，小轮次也付固定整理代价。
- 同一个runtime分支kernel共用静态资源，NCU报告92 registers/thread、49.504KB shared/block。Tensor/SIMT不是分别高度特化的性能上限实现；后续可拆分控制/工作资源或专门编译两个评分版本。
- Tensor在每4页块内最多得到12个候选，仍补为16行、16列输出，仅使用一列；需求评分A还可能有更少有效行。虽然确实执行HMMA，矩阵填充和整理没有换来更早发出的请求。

读算确有跨工作CTA重叠。B/query0详细校验pass按时间区间并集计算：SIMT读取阶段窗口并集1.401ms，评分阶段窗口并集0.897ms，交集0.621ms；Tensor对应1.469/1.145/0.779ms。阶段窗口含屏障和等待，不等于纯硬件单元busy时间，也不是物理HBF DMA。**Tensor交叠更多，但query仍更慢**，说明不能用重叠比例替代响应时间。

未得到专用MMU/TLB计数器；完整地址空间测试消除了小夹具的地址跨度限制，但不能由此断言TLB不是瓶颈。A6000使用GDDR6，本轮没有物理HBM/HBF、NVMe doorbell或外部I/O完成通知。后续接实际HBF后端仍需校准服务、system-scope可见性和读算争用；旧26.25%或split残余比例不能直接移植到这里。

## 下一步应针对的实现成本

先优化页服务窗口及候选合并：减少每页重复metadata访问，把连续页/候选整理合并到唯一消费处；按本轮有效候选数缩小排序规模；分开控制和工作资源，避免所有CTA继承最大shared/register占用。保留Tensor路径并测更合适的MMA tile，但不靠等待更多未来页凑大矩阵来推迟关键请求。所有改动继续用相同逐轮门槛和真实请求时间验证。

本轮已经完成用户要求的常驻路径和实测比较；尚未解决FP32质量差距、真实HBF服务或超64MiB活动页缓存的驱逐。超过容量显式失败，不当成已支持的out-of-core serving。

## 证据与复现

- 实现：`resident.cu`、`run.py`；参考夹具：`prepare.py`；分析与图：`analyze.py`、`plot.py`。
- 完整后端结果：`gates_full.json`（64项）、`timing_full.json`（448次）、`analysis_full.json`、`request_times_full.csv`。
- 边界：`edge_gates.json`、`memcheck.log`、`synccheck.log`。
- 原始profiler：`resident_counters_full.ncu-rep`、`counters_full.csv`、`resident_timeline_full.nsys-rep/.sqlite`。
- 两布局完整后端SHA256见`backend_full.json`；完整可下载证据归档带逐文件校验。派生的大页payload不重复下载，远端保留，可从既有输入和prepare脚本重建。
- 服务器只使用空闲GPU0，CPU单线程/低优先级分块装载；GPU1未用于实验。未改全局时钟、驱动或其他任务。所有GPU实验已结束，最后检查无compute PID。
