# 单 query 多 warp 评分实验（2026-12-07）

实现、正确性门控、普通计时和 NVIDIA 源码级 profile 已完成。最终采用 specialized/ 下的编译期映射版本；根目录通用运行时映射的结果完整保留，但不混入最终统计。

4-warp split-K 基本追回单 warp Tensor Core 路径与 FFMA 的差距，尚未获得有明显幅度的普遍收益。B/C 上快约 0.16%/0.19%，A-demand/A-cache 上慢约 1.66%/0.13%。2-warp 和两页一组候选拆分均慢于 FFMA。

## 实现与资源合同

- FFMA：FP16 输入，FP32 FMA 和 warp 归约，保留既有强基线算术和加载主体；以同一最终二进制的新计时为基准。
- 单 warp MMA：register MMA，FP16 输入、FP32 累加。
- split2：K=[0,112)、[112,208)；split4：K=[0,64)、[64,112)、[112,160)、[160,208)。200 维以外补零。
- 两页一组候选拆分：warp0 处理页0/1的最多6个向量，warp1处理页2/3的最多6个向量；空组跳过，各组仍需完整13步K循环。
- split-K 的 warp0 保留自身部分和，其他 warp 写共享 partial[48]；全部256线程参加新增 CTA 屏障，再由 warp0 做 FP32 加法归约。没有全局 partial 缓冲或原子归约。候选拆分没有新增跨 warp 归约。
- 五条路径使用相同9 CTA ×256线程、8 worker ×4页信用、64 MiB活动页缓存和完整10M原始页后端。相同图、布局、查询和既有L。
- 同一 kernel 编译结果：92 registers/thread、44,448 B shared/CTA、24 B stack、零 spill loads/stores；保持此前92寄存器/49,504 B共享内存预算内，所有路径分配一致。
- 保留各路径共用的终局缓存候选 FFMA 重评分与排序，耗时计入总时延。没有以省略终局精度成本换取加速。

## 正确性

数值探针每条路径1141个有效评分，覆盖空tile、空组、稀疏候选、非连续cache slot、零/抵消/大值/随机输入。对FP64最大绝对误差：FFMA 4.16e-7、单warp MMA 3.04e-6、split2 1.23e-6、split4 1.13e-6、候选拆分3.04e-6。memcheck/synccheck各60个边界case通过，racecheck通过。

160组全路径验证（4模式×8query×5路径）全部通过逐轮CPU重建检查。每个query的最终答案和recall一致，平均 recall@10=97.5%。128个相对FFMA的canonical trace比较中122个完全一致；其余6个仅在A/A-cache的query4、第6轮best列表中两个候选交换次序，best集合、parents顺序、nav/task集合和后续轮次一致。不能把浮点归约顺序变化称为逐比特等价，但未改变此次读取/评分工作量和结果。详见 trace_differences.json。

这是8个此前已检查query的实现验证和探索性性能结果，不是新增独立大规模测试集上的质量保证。

## 普通计时（不使用 NCU replay 时延）

每配置预热后9次，路径顺序轮转；共1440个观测。下表先取每query的重复中位数，再对8query取均值。单位µs，包含GPU reset、常驻搜索、终局重评分/排序；不含输入传输、后端构建、网络与结果下载。host_response_us字段只代表host提交至同步返回，不是完整服务响应。

|模式|FFMA|单warp MMA|split2|split4|两页候选拆分|
|---|---:|---:|---:|---:|---:|
|A-demand|4137.26|4862.45|4450.08|4205.77|4782.49|
|A-cache|4160.40|4735.35|4378.60|4165.78|4640.13|
|B|2880.94|3246.65|3013.62|2876.26|3176.49|
|C|2712.46|3062.45|2837.30|2707.29|2996.43|

相对FFMA变化，正值代表更慢：

|模式|单warp MMA|split2|split4|两页候选拆分|
|---|---:|---:|---:|---:|
|A-demand|+17.528%|+7.561%|+1.656%|+15.596%|
|A-cache|+13.819%|+5.245%|+0.129%|+11.531%|
|B|+12.694%|+4.606%|-0.162%|+10.259%|
|C|+12.903%|+4.602%|-0.191%|+10.469%|

B/C的split4仅省4.68/5.17µs，不能据此认定稳健提升。8query配对bootstrap区间虽不跨零，但不能覆盖跨运行时钟漂移、系统性误差或未见query；完整区间在summary.csv。

![普通计时](specialized/latency.png)

## 下一轮请求推进

publish时间戳位于GPU EPOCH release之前，代表请求列表发布；不是物理HBF发令时刻。first_read是page slot分配/服务启动标记，也不是DRAM事务时间。逐query、重复、轮次原值在request_times.csv。

|模式|FFMA平均发布间隔µs|split2|split4|两页候选拆分|
|---|---:|---:|---:|---:|
|A-demand|227.623|245.738|231.568|265.016|
|A-cache|228.955|241.629|229.287|256.879|
|B|240.484|252.250|239.991|266.849|
|C|253.779|266.353|253.286|282.224|

B/C的split4平均发布间隔各缩短约0.493µs；A-demand延长3.945µs，A-cache延长0.331µs。不是每轮固定节约这些时间。候选合并窗口基本不变，变化主要落在worker窗口；其包含读页、FP16转换、评分与同步，不能当作纯矩阵计算时间。

## NVIDIA 原始 profile 与 SASS 成本

Nsight Systems记录10次常驻调用（Ac/query0与B/query0，各五路径）；Nsight Compute以SourceCounters、WarpStateStats、MemoryWorkloadAnalysis、LaunchStats、Occupancy和额外HMMA/DRAM/Tensor计数器采集，每调用13 passes，import-source开启，clock-control none、cache-control all。NCU replay数据解释指令/访存与停顿，不替代上面的普通时延。10个action的PC采样dropped bytes均为0。

打开 scorepaths_source.ncu-rep 的 Source 页面可切CUDA/SASS，源码随报告嵌入。调用0–4为Ac/query0，5–9为B/query0；组内顺序FFMA、MMA、split2、split4、candidate2。scorepaths_timeline.nsys-rep可在Nsight Systems查看NVTX和kernel时间线。JSON/CSV是原始报告的离线导出，并保留逐PC明细，非仅手工打点。

![Nsight时间线导出](specialized/timeline.png)

B/query0的逐PC动态指令核实如下（shared字节是执行线程的标量payload，不是DRAM字节；BAR.SYNC是warp级执行次数，不是等待时间）：

|路径|HMMA次数|partial写/读字节（各）|新增FP32 FADD线程次数|新增BAR.SYNC warp次数|partial共享wavefront 实际/理想|
|---|---:|---:|---:|---:|---:|
|ffma|0|0/0|0|0|0/0|
|mma|14911|0/0|0|0|0/0|
|split2|14911|54852/54852|13713|9176|4574/4574|
|split4|14911|164556/164556|41139|9176|13722/13722|
|candidate2|29731|0/0|0|0|0/0|

B/query0有13,713个导航评分、1,147个有效tile。split2/split4均维持14,911条HMMA，但每warp的依赖循环由13步缩短到最长7/4步。split4多出的41,139次标量加法、329,112 B共享读写和1,147次CTA屏障仍需支付；9,176=1,147×8是warp级屏障计数。shared实际wavefront等于理想值，未发现这些partial访问的额外bank-conflict wavefront。两页候选拆分HMMA达到29,731，接近两倍；没有额外归约也不足以抵消矩阵tile利用率下降与两条完整K链的代价。

source.cuh（实际文件名score.cuh）中inline mma落到HMMA；partial存储/载入对应STS/LDS，归约对应FADD，新增屏障位于score.cuh:45的BAR.SYNC。精确PC与源码映射见extra_cost_pcs.json。FFMA分支HMMA为0。这里验证的是FP16输入/FP32累加的Tensor Core指令，不是half2 HFMA2路径；后者本轮未评估。

B/query0主要采样位置：

|位置|FFMA样本|split4样本|含义|
|---|---:|---:|---|
|resident.cu:92|12420|12406|原始页从VRAM复制到活动cache|
|resident.cu:85|10832|10780|worker等待新epoch后的CTA屏障|
|resident.cu:43|3046|3047|协调CTA等worker完成后的屏障|
|resident.cu:95|2322|2296|FP32页数据原地转换FP16|

这些是warp状态采样，不是各模块可相加的wall-clock时间。等待worker的协调CTA、等待epoch的worker可与其他CTA工作重叠，不能把全部barrier样本当作新增串行耗时。页复制处long-scoreboard样本突出，说明存储依赖等待仍存在；不能从这一点推导VRAM带宽已饱和或MMU受限。

B/query0五路径DRAM读取约20.38–20.47 MB、写入19.97–19.99 MB；FFMA/split4整kernel DRAM吞吐分别约17.20/17.14 GB/s，L1命中29.26%/32.71%、L2命中66.70%/66.66%。这些是NCU replay整kernel统计，包含等待；没有出现split-K引起的大量额外全局流量。新增主要是共享归约、线程调度和同步。没有采集可单独归因MMU/TLB miss的证据，因此不作MMU瓶颈结论。9 CTA的小并行预算也不能据整卡利用率低推断算术实现无效。

Ac/query0不同路径的动态tile调度有少量差别（HMMA约25,116–25,168），因此不要强行要求该组HMMA完全相等。最终正确性trace中的搜索工作量相同，并不要求运行时worker tile分配相同。

## 适用边界与工件

实际设备为RTX A6000；13,653,336,064 B原始页后端位于GDDR6。测得的是这个GPU常驻实现的真实时延，**不是物理HBF时延，也不是已校准HBF系统加速比**。没有把round乘以固定延迟。保持单query、资源预算和最终召回率；profile只覆盖Ac/B的query0，正常计时覆盖四模式。

本次只使用空闲GPU0并在运行组前检查占用，使用低CPU/I/O优先级；未使用GPU1或修改时钟/驱动/他人进程。任务结束检查未发现残留compute进程。

- specialized/resident.cu、score.cuh：最终实现；根目录版本作为通用映射中间证据保留。
- specialized/gates_full.json、results/、numeric.json、*check.log：正确性原值。
- specialized/timing_full.json、request_times.csv、summary.csv：普通计时及请求时间。
- specialized/scorepaths_source.ncu-rep：Nsight Compute源级原始报告。
- specialized/scorepaths_timeline.nsys-rep：Nsight Systems原始报告。
- specialized/source_pc.json、source_metrics.csv、extra_costs.json：逐PC/计数器/新增成本。
- evidence.tgz与归档内MANIFEST.sha256：源码、日志、二进制、原始报告、最终分析的完整证据；不包括可再生成的编译cache。

当前保留FFMA作为默认强基线；split4可作为接近持平的Tensor对照，不宣布替代FFMA。两页候选拆分在这组尺寸下没有净收益。
