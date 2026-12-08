# 如何亲自查看这次 GPU profile

这里同时提供 NVIDIA 原始报告、官方导出文本和一个离线事件查看器。离线查看器是转绘，不冒充 NVIDIA GUI；设备打点与 NVIDIA 数据来自不同运行，始终分开。

## 先打开哪一个

|文件|工具/形式|实际包含的内容|
|---|---|---|
|`../resident_timeline_full.nsys-rep`|NVIDIA Nsight Systems GUI|完整10M后端准备、CUDA API、GPU kernels、memcpy、NVTX query范围|
|`../resident_counters_full.ncu-rep`|NVIDIA Nsight Compute GUI|原始kernel级计数器、内存层级、warp调度/等待、occupancy、Tensor指令计数|
|`resident_source.ncu-rep`|NVIDIA Nsight Compute GUI|**本次新增**SourceCounters，嵌入CUDA源码，SASS关联、指令执行和PC/warp状态采样|
|`index.html`|普通浏览器，离线|原始CUPTI query事件的可缩放转绘；单独提供设备打点视图|
|`source_cuda_sass.txt`|文本编辑器|NCU官方全列源码/SASS关联导出；很宽，建议关闭自动换行|
|`source_waits.txt`|文本编辑器|NCU官方精简导出：只显示long-scoreboard和barrier采样，便于阅读|
|`../resident_timeline_full.sqlite`|SQLite|Nsight官方数据库导出，供独立核查起止时间|
|`source_metrics.csv`|CSV|新采样的kernel级聚合值与采样质量信息|

本次机器上未发现已安装的Nsight GUI，没有声称已在本机打开过其界面。macOS可以安装Host版查看报告，不要求本机有NVIDIA GPU：[官方工具下载](https://developer.nvidia.com/tools-downloads/)。采集端版本是Nsight Systems **2023.4.4.54**、Nsight Compute **2024.1.1.0**；可优先使用对应版本，使用新GUI时以其报告兼容提示为准。

## Nsight Systems 中怎么看

1. File → Open，打开 `.nsys-rep`。
2. 查找NVTX范围 `B_0_simt` 与 `B_0_tensor`，展开CUDA HW/GPU kernel轨道，以及CPU线程的CUDA API轨道。
3. 放大 `resident` 条带，查看start/end/duration；同时看CPU的最终 `cudaDeviceSynchronize`。
4. 这两个范围是B方案的保留query0、两种评分路径。不是A/B/C所有query的平均值。文件前面还包含约22秒的完整页后端构建和上传，不要把这段纳入每query延迟。
5. CPU同步调用与GPU执行重叠，不应将两者的duration相加。NVTX只是人为命名范围，不是独立测量GPU内部模块的计时器。

原始CUPTI报告中每个query只有一个resident搜索kernel。我们将页处理、评分和候选控制融合了，因此在这张时间线上无法再看到独立的“score kernel”“merge kernel”。这不是工具没有测到整个kernel，而是其可观测对象本来就是一次kernel执行。

[官方Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/)

## Nsight Compute 中怎么看

先打开 `resident_counters_full.ncu-rep`：

- 两条调用的名字都叫 `resident`。脚本按 `tensor=0,1` 调用，因此第一条是普通FP16输入的SIMT对照，第二条是Tensor路径。
- Details / Memory Workload Analysis：看DRAM读写流量、L1/TEX、L2及内存层级图。
- Scheduler Statistics / Warp State Statistics：看eligible warps、issue activity、等待类型。
- Occupancy / Launch Statistics：看实际/理论occupancy、CTA数、寄存器和shared memory占用。
- 搜索 `sm__inst_executed_pipe_tensor_op_hmma.sum`：原始两条调用分别为 **0、29822**。这是动态执行计数；不能只凭同一个二进制里含HMMA就判定两个分支都用了Tensor Core。

再打开新增 `resident_source.ncu-rep`，选第二条调用，进入 **Source**：

- 选择CUDA-C与SASS并排视图，搜索 `resident.cu`、`wmma::mma_sync` 或 `HMMA.16816.F32`。
- 显示Instructions Executed、Warp Stall Sampling及各stall reason列。按采样或执行计数排序查看热点；也可检查CUB候选排序及控制器等待循环。
- 已用 `--import-source yes` 将关联源码放入报告，无需复现服务器的 `/dev/shm/...` 路径。若旧原始报告找不到源码，可手动定位上一目录的 `resident.cu`；优先看已嵌入源码的新报告。
- PC sampling会把等待记在等待依赖的consumer指令上；不能看到某一行long-scoreboard就断言那一行发起的load是唯一根因。

新增实采：每kernel总计11个profiler passes，其中warp sampling为2个passes；采样间隔 **1024 GPU cycles**；两条调用采样数 **38238、41302**；dropped bytes均为0。是实际取得采样数据，不只是打开了一个空Source页面。采样计数不是纳秒，也不是某个模块占query wall time的百分比。

完整采集命令在 `source_capture_command.txt`，日志在 `source_capture.log`。日志中的device memory备份到host警告属于profiler replay开销，不能当作应用正常query开销。

[官方Source页面说明](https://docs.nvidia.com/nsight-compute/NsightCompute/)、[采样及计数器解释](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 火焰图能不能做

传统CPU flame graph依赖调用栈采样。NVIDIA提供从Nsight Systems CPU samples生成FlameGraph的脚本，但**旧命令使用 `--sample=none --cpuctxsw=none`，没有收集这种调用栈**，不能从旧报告恢复CPU火焰图。

GPU的多CTA并发、内联代码和异步执行不等价于一棵串行CPU调用树。这里对应的官方观察方式是Systems时间线 + Compute源码/SASS热点及warp状态采样。离线HTML的条带是事件时间线，明确不称为调用栈采样火焰图。

[NVIDIA关于FlameGraph导出的说明](https://docs.nvidia.com/nsight-systems/UserGuide/#add-on-graphs-flame-graph)

## 哪些数值来自哪里，准确到什么边界

|观测|来源|不能据此声称什么|
|---|---|---|
|GPU kernel起止、CUDA API、memcpy|Nsight Systems / CUPTI|不能自动把融合kernel拆成算法模块|
|缓存/DRAM、Tensor指令、warp统计|Nsight Compute硬件计数与工具派生指标|不是整个系统无扰动的实时连续记录；部分指标跨replay passes|
|源码/SASS热点、warp stall位置|新增SourceCounters采样/计数|不是逐指令精确耗时；采样数不能直接换算模块wall time|
|页服务73%–77%、合并15%–16%|原实现的`%globaltimer`阶段打点|不是NVIDIA自动测出的“纯I/O/纯计算占比”|
|每query主表耗时|独立于NCU的CUDA Graph external timing events|不等于本次单个query的profile duration；主表含reset、取8query统计|

因此，上一轮把“页服务窗口占73%–77%”简写成瓶颈结论不够充分。其准确表述是：控制器等待页服务和评分完成的窗口；其中包含真实读取、转换、评分、队列及同步等待。它与候选合并窗口不是独立硬件单元的busy时间。新PC采样提供了不同观测角度，但仍不能将并发warp样本简单相加得到query关键路径。

本次没有专用MMU/TLB计数，没有物理HBF，只有A6000 GDDR6上的完整原始页后端。未改变算法、时钟或全局驱动配置；补采仅针对同一B/query0的两个分支，GPU实验已结束。
