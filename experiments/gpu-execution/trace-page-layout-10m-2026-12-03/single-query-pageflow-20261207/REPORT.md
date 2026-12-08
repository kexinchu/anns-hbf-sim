# 单 query 页组与页级流水实验

**结果：页流FFMA在本次测试的六条路径中绝对时延最低，A-demand/A-cache/B/C相对原FFMA分别降低15.51%/14.79%/12.84%/13.16%。但C相对同样优化后的A-cache的优势从34.78%缩小到33.53%；C/B从5.83%增至6.17%。因此本轮证明了实现加速，没有证明总方案优势扩大。**

若在本轮A-demand/A-cache中选择实际更快的A-demand作强基线，C的收益为 **32.67%**，原FFMA下相同口径为34.50%。因此33.53%是指定A-cache分母的结果，不能称为相对所有A对照中最强者的收益。

页组FFMA再改为逐页复用信用，独立节省约7.34%/8.51%/2.46%/2.62%。批末汇合版本的C/A-cache比例更大（37.55%），但双方绝对时延都更差，不能为了比例选择较弱实现。

最终结果仅使用 final/ 下的修正版。根目录保留初版源码、192组正确性门控和被主动终止的部分计时；初版TC没有跳过空评分页，不能作为最终TC对照，不与最终数据合并。

## 设计和合法性

此前每个256-thread worker将4页绑在一起：共同读页、逐页转换、整批评分，阶段之间CTA同步。split4只缩短评分内部K链，并未解除页间同步。

本轮每个worker拆成4个64-thread页组，每组拥有1个信用。组内使用专属的64-thread named barrier；原有CTA barrier 0保留作epoch汇合。

- 页组（page_batch）：4页并行读页、转换、评分，但仍在四页批末汇合，再共同领取下一批。
- 页流（page_flow）：每组完成后以atomicAdd领取下一页，立即复用自己的信用；不等同CTA内其他页组。依靠不同页组处于不同阶段实现页间流水，没有额外双缓冲。
- 两种调度都提供FP16输入/FP32累加FFMA和Tensor Core路径。TC用register MMA，不增加packing；没有待评分节点的页跳过MMA。FFMA每组两个warp分配三个向量，保持此前FFMA累加/归约顺序。
- FFMA原强基线和split4也在同一最终二进制重新计时。所有路径都用于A-demand/A-cache/B/C。
- 没有推测性读页或新候选；候选入队、分数提交完成后才释放组信用；整个epoch仍等待8个worker完成。下一轮不能越过未完成评分。
- 页组转换使用每向量先读完FP32、组内同步、再原地写FP16，防止覆盖尚未读取的原值。初版tmp[10]导致spill，改为每向量tmp[4]后消除；初版编译日志保留。

## 相同资源和计时边界

单query；9 CTA×256线程（1协调CTA、8worker）、32页信用、64MiB活动页缓存、同图/布局/query/L及共同终局重评分。最终所有路径共享92 registers/thread、45,472B shared/CTA、24B stack、零spill loads/stores；不超过此前92寄存器、49,504B共享内存预算。没有通过增加线程数、额外页帧或额外GPU换取加速。

13,653,336,064B原始页后端在RTX A6000 GDDR6中。下文为该实现的真实GPU时延，**不是物理HBF、HBM或已校准HBF端到端收益**。每配置预热后9次，轮换执行顺序；每query先取重复中位数，再对8query取均值。计入GPU reset、常驻搜索、FP16转换、调度/同步、候选维护和共同终局重评分/排序；不含输入传输、后端构建、网络和结果下载。

## 正确性

页组小测60组，memcheck、synccheck、racecheck通过。最终192组全搜索门控（4方案×8query×6路径）通过独立CPU逐轮重建、数值和完成顺序检查；各路径最终答案一致，平均recall@10=97.5%。FFMA页组/页流评分要求与CPU仿真逐值相等，TC在容差内；终局统一FP16输入/FP32 FFMA重评分。

160个相对FFMA的canonical trace比较中156个完全一致；4个差异仅出现在A/A-cache的query4、第6轮TC best候选顺序，集合和展开/读页不变，FFMA页组/页流轨迹均一致。

这些是此前8个query的探索性结果，不是新的独立大样本质量验证。trace_audit.json另外记录相对FFMA的逐轮父节点、候选/页集合和best顺序差异；浮点归约不同不自动视为逐比特等价。

## 实际 query latency

单位µs，含GPU reset。正百分比代表相对同模式FFMA更慢。

|模式|FFMA|split4|页组FFMA|页组TC|页流FFMA|页流TC|
|---|---:|---:|---:|---:|---:|---:|
|A|4145.73|4216.32|3780.30|4326.21|3502.74|4088.96|
|Ac|4163.67|4171.72|3877.72|4406.05|3547.89|3995.23|
|B|2883.56|2878.39|2576.51|2925.14|2513.25|2835.86|
|C|2715.52|2712.24|2421.72|2755.08|2358.28|2667.00|

|模式|split4变化|页组FFMA变化|页组TC变化|页流FFMA变化|页流TC变化|
|---|---:|---:|---:|---:|---:|
|A|+1.70%|-8.81%|+4.35%|-15.51%|-1.37%|
|Ac|+0.19%|-6.87%|+5.82%|-14.79%|-4.05%|
|B|-0.18%|-10.65%|+1.44%|-12.84%|-1.65%|
|C|-0.12%|-10.82%|+1.46%|-13.16%|-1.79%|

![普通计时](final/latency.png)

## 下一轮请求发布

以下为平均相邻epoch请求列表发布间隔µs。publish_us在GPU EPOCH release之前打点，不是物理HBF发令；first_read_us是slot分配/服务开始标记，不是DRAM事务。逐轮原值见request_times.csv。

|模式|FFMA|split4|页组FFMA|页组TC|页流FFMA|页流TC|
|---|---:|---:|---:|---:|---:|---:|
|A|228.085|232.147|206.727|238.404|190.633|224.592|
|Ac|229.264|229.700|212.485|243.206|193.456|219.512|
|B|240.856|240.419|213.365|244.522|207.567|236.468|
|C|253.935|253.639|224.443|257.812|218.109|249.127|

## 优化比例是否扩大

这里在相同执行路径下比较方案，避免用未优化基线对优化后的C。原来的约26.25%（旧报告26.23%）来自另一套8-query并发条件HBF模型，不能直接与本表相减。

|执行路径|B相对A-cache降低|C相对A-cache降低|C相对B降低|
|---|---:|---:|---:|
|FFMA|30.745%|34.780%|5.827%|
|split4|31.002%|34.985%|5.772%|
|页组FFMA|33.556%|37.548%|6.008%|
|页组TC|33.611%|37.470%|5.814%|
|页流FFMA|29.162%|33.530%|6.166%|
|页流TC|29.019%|33.245%|5.954%|

对相同query联合重采样，C/A-cache比例变化的95% bootstrap区间为[-1.488,-1.008]个百分点，C/B为[0.094,0.563]个百分点。它们不覆盖跨运行系统性误差或未见query，详见ratio_changes.json。

相对比例变大不自动意味着C变快：也可能基线变慢。必须同时看绝对latency表，不能以更慢TC路径下较大的C/A比例选择实现。配对query bootstrap区间在summary.csv，只覆盖这8query的重采样，不涵盖跨运行系统性误差和未见query。

## 源码级 profile

Nsight Systems原始NVTX/CUPTI时间线与Nsight Compute源级报告都保留。NCU使用SourceCounters、WarpStateStats、MemoryWorkloadAnalysis、LaunchStats、Occupancy及HMMA/DRAM/Tensor指标，kernel replay、clock-control none、cache-control all、import-source yes。12次调用：0–5为A-cache/query0，6–11为B/query0；各组顺序为本报告表头六路径。NCU重放时延不能替代普通计时。profile仅覆盖Ac/B的query0，普通计时覆盖全部4模式。

![原始CUPTI事件导出](final/timeline.png)

以下为B/query0的动态指令与采样。HMMA/BAR.SYNC按warp指令计数；barrier样本不是微秒，不可和其他CTA工作相加。ATOM/RED包含整个kernel的操作，不能全部归因于新队列。

|路径|HMMA|BAR.SYNC|ATOM|RED|总PC样本|barrier样本|long-scoreboard样本|
|---|---:|---:|---:|---:|---:|---:|---:|
|ffma|0|170328|6055|2294|39415|19060|11947|
|split4|14911|179504|6052|2294|39389|19739|12032|
|page_batch_ffma|0|152574|16265|9142|35368|16208|13980|
|page_batch_tc|59423|152574|16265|9142|40071|19397|14364|
|page_flow_ffma|0|143364|19975|9142|34409|15275|14087|
|page_flow_tc|59423|143364|19975|9142|38857|18296|14394|

|路径|DRAM读MB|DRAM写MB|整kernel GB/s|L1命中%|L2命中%|
|---|---:|---:|---:|---:|---:|
|ffma|20.440|19.971|17.115|26.993|65.344|
|split4|20.430|19.961|17.131|30.742|65.073|
|page_batch_ffma|20.452|19.974|19.119|27.011|65.628|
|page_batch_tc|20.396|19.944|16.830|30.693|65.683|
|page_flow_ffma|20.584|19.991|19.701|27.194|65.422|
|page_flow_tc|20.442|19.980|17.400|31.045|65.410|

按CUDA源行定位队列领取：resident.cu:140（原基线）和:122（页组批次）各执行1,243次原子领取；:126（页流）执行4,955次，包含末尾空领取。详见queue_source_costs.json。页流并非免队列开销。B/query0的整kernel BAR.SYNC warp执行数从170,328降到143,364，但不能将减少的次数直接换算为节省时间。

TC页流HMMA数59,423=4,571个评分页×13步，split4为14,911；逐页评分把有效候选从每tile最多12降至每页3，矩阵指令总量接近四倍，尽管已跳过空评分页。FFMA更适合本次微小候选组。

逐页阶段标记显示，B的8query平均读取窗口与评分提交窗口的交集由761.856µs增至923.520µs；这只证明阶段窗口交错增加，不代表隐藏了161.664µs硬件服务。globaltimer阶段差值常以1.024µs量级出现，不作亚微秒阶段归因。详见phase_overlap.csv，来自详细正确性运行，不与普通时延混用。

上述整kernel带宽包含等待，不能用它反推读页阶段的瞬时带宽；PC采样不能逐项转换成模块wall time。shared barrier计数下降/上升也不直接等于同步时延下降/上升。没有独立MMU/TLB计数器，不作MMU瓶颈结论。

源码查看：resident.cu中的page_sync为64-thread named barrier；page_work包含原始页copy、逐向量FP16转换、FFMA或MMA评分、结果提交；tensor>=6分支区分page-batch与page-flow领取逻辑。score.cuh保留基线和split4评分实现。源码随NCU报告嵌入，hotspots.csv提供最高采样PC/SASS，source_pc.json保留所有导出PC。

## 工件与隔离

- final/scorepaths_source.ncu-rep、scorepaths_timeline.nsys-rep：可用对应NVIDIA GUI直接打开。
- final/source_metrics.csv、source_pc.json、resident.sass、profile_costs.csv：原始导出与成本表。
- final/results/、gates_before_timing.json、gates_full.json、page_probe.json、*check.log：正确性证据。
- final/timing_full.json、request_times.csv、summary.csv、per_query.csv：普通计时原值与汇总。
- final/resident.cu、score.cuh、resident.cubin、compile.log：最终源码和二进制。
- 根目录初版部分计时明确排除；主动停止只匹配本实验cwd与run.py进程，没有停止其他任务。
- GPU0空闲检查在分配/用例组前执行；GPU1未使用，无时钟/驱动/全局设置改动，CPU/I/O采用低优先级。

完整工件以MANIFEST.sha256校验并打包evidence.tgz。数据集本身不重复归档，保留输入路径、查询夹具和原始页后端指纹。
