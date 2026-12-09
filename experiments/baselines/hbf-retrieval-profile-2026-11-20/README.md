# A6000，B=2048：完整 retrieval profile

## 自己查看

打开同目录 `retrieval_profile.html`，无需联网或安装依赖。支持完整时间线、GPU 耗时火焰图和原生 CPU 栈火焰图；滚轮缩放时间线，拖动平移，点击事件看详情，双击事件放大。火焰图点击节点下钻，点击“复位”返回。

- `retrieval_b2048.nsys-rep`：用 NVIDIA Nsight Systems 打开原始 CUDA/NVTX/CPU 采样记录。
- `retrieval_b2048.trace.json`：在 https://ui.perfetto.dev 导入，观察 CUDA API 到 GPU kernel 的关联。
- `retrieval_b2048.speedscope.json`：在 https://www.speedscope.app 导入，选择 GPU duration、CPU samples 或 CPU NVTX 三个 profile。
- `gemm.ncu-rep`、`topk.ncu-rep`：用 Nsight Compute 查看硬件计数器；对应 `*-details.txt` 可直接阅读。

GPU 火焰图按实际 kernel/memcpy/memset 的时长累计，不是采样的 GPU 调用栈；跨 stream 重叠会重复累计。CPU 火焰图来自真实原生栈采样，宽度是样本数，不是 GPU 时间；未解析的符号保留地址与模块名。部分栈有 Nsight 标记的 `Broken backtraces`，因此不能用于精确 Python 函数级归因；主要阶段判断依赖完整 CUDA/NVTX 事件。CPU NVTX 区间代表提交与等待，不能拿它代替 GPU 执行耗时。

## 范围和结果

2026-11-20，在 cloudsys02 的物理 GPU 1（RTX A6000）远程执行。沿用 IVF4096、原始 FP32 full-list 扫描、相同独立测试集的 2048 条查询、CUTLASS cfg1 materialized GEMM + 1024 分块 top10。没有改变索引或召回约束。端点从 CPU 查询输入到 CPU top10 输出，包括路由、GPU 分组/打包、GEMM、选择与传输；不含索引构建、embedding、请求等待和验证脚本。当前不是 PQ 筛选后 rerank 的另一条路径。

采集 8 次相同查询批次的驻留检索，另采集 1 次完整索引 H2D 压力对照。recall@10 为 0.993798828125，与参考 top10 集合一致。共 495 条 GPU kernel 记录，驻留 endpoint 内 275 个主线程 CPU 栈样本，GPU endpoint 事件全部能够关联阶段。

|阶段|8 次驻留平均 GPU 执行时间 ms|占 endpoint 的近似比例|
|---|---:|---:|
|输入 H2D|0.081|0.15%|
|粗路由|1.182|2.1%|
|分组、打包与准备|0.986|1.8%|
|GEMM|34.079|61.3%|
|局部 top10|16.095|28.9%|
|最终合并|1.782|3.2%|
|结果 D2H|0.008|0.02%|

CPU endpoint 平均 **55.605 ms**，GPU 活跃区间取并集 **53.809 ms**，GPU 空档 **1.796 ms**。阶段累计值可能跨 stream 重叠，不能严格相加成 wall time。首批采集有额外开销（58.776 ms），后续七批约 54.38–55.71 ms；保留所有批次，默认展示 batch1。采集前、仍附着 profiler 的五次调用平均约 55.114 ms；这不是完全无 profiler 的开销测量。

CPU 时间线中很长的 `07_result_transfer` / `cudaMemcpyAsync` 包含等待前面 GPU 工作完成。真实 D2H 仅约 8 微秒，不能因此判断输出拷贝占了几十毫秒。

完整索引刷新压力对照 endpoint 为 386.038 ms，H2D 为 331.495 ms。它是 PCIe 全量搬运对照，不是按需读取方案，更不是 HBF 实测。本次不能推出瓶颈已经或尚未转回 HBF。

## 为什么有效吞吐仍远低于 38 TFLOP/s

该批有用距离计算约 475.681 GFLOP，以 endpoint 计约 **8.55 TFLOP/s**；与先前 8.67 的区别来自本次实际 profile 时间。仅以 GEMM 时间计约 **13.96 TFLOP/s**。边缘 tile 的实际运算量约 617.398 GFLOP（约多 29.8%），折算约 18.12 TFLOP/s。有效工作、实际发出运算和整条 retrieval 的吞吐必须分别报告。

38 TFLOP/s 是纯 FP32 运算的峰值参照，top-k 的整数/比较/归约、数据移动、路由等时间不会计入这里的有用距离 FLOPs。GPU 活跃 96.8% 也不等于 FP32 单元达到峰值。

本轮 Nsight Compute 单 kernel 重放结果：

|指标|GEMM|local top10|
|---|---:|---:|
|每线程寄存器|128|88|
|实际 occupancy|33.24%|40.19%|
|Issue slots busy|74.13%|63.18%|
|无 eligible warp 的周期比例|25.92%|36.82%|
|主要执行管线|FMA，53.3%|ALU，77.2%|
|DRAM 吞吐|400.20 GB/s，54.90%|301.29 GB/s，41.33%|
|L2 命中率|91.52%|21.49%|

NCU 重放下 GEMM 39.22 ms、top-k 16.74 ms，频率约 1.41 GHz；不可拿重放时长替换 Nsight Systems 的端到端分解。管线百分比也不是纯 FP32 FLOP 百分比。NCU 自动给出的 occupancy “潜在加速”不是实测收益。

## 优化顺序与可证伪测试

1. **GEMM 的寄存器、tile 和数据复用折中。** 当前 128 registers/thread 限制到每 SM 4 个 CTA，存在边缘 tile 无效运算及发射空档。优先对实际 list shape 分布测试形状分桶和 tile 配置，记录有用/执行 FLOPs、寄存器、spill、occupancy 与完整 endpoint。不能单纯追求 occupancy：小 tile 会降低复用、增加调度与访存。若更高 occupancy 没有降低实际 GEMM 和 endpoint，则否定该优化。
2. **局部 top10 的选择算法和中间分数读写。** 16.1 ms 是第二大项；ALU 比 DRAM 更繁忙，不能仅称之为带宽瓶颈。比较精确 top10 的分层/warp 选择与当前重复 max，实现相同输出。融合必须同时测 GEMM 寄存器代价、选择代价、分数写回减少量和全局合并；已有融合版本变慢，不能预设融合必胜。
3. **最后才是 launch/CPU 提交。** 把所有当前 GPU 空档完全抹去也只从 55.61 降到 53.81 ms，约 1.033×。CUDA Graph 可作为低开销基线，但不足以填补到 38 TFLOP/s 的差距。

以下均为固定其余成本的反事实上限，不是已实现收益：

|假设|估计 endpoint|估计有效吞吐|
|---|---:|---:|
|局部 top10 完全免费|39.51 ms|12.04 TFLOP/s|
|局部 top10 和最终 merge 都免费|37.73 ms|12.61 TFLOP/s|
|GEMM 无 padding 且有用计算达到 38 TFLOP/s，其余保持现状|34.04 ms|13.97 TFLOP/s|
|GEMM 达到上述理想状态，且两级选择都免费|16.17 ms|29.42 TFLOP/s|

要使整条 retrieval 有效吞吐接近 38 TFLOP/s，总时间需约 12.52 ms，单纯提高 GEMM 的 FP32 利用率不够。以上减法还忽略了优化之间的依赖与重叠变化，只用于定位优先级。

## 复现与来源

`profile_retrieval.py` 在 `/home/kec23008/hbf-cutlass-2026-11-19` 下运行，加载该目录 `bench_final.py`、`bench.py`、`libcutlass_occupancy.so` 和相同数据。固定 `CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8`。Python 为 `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`。

Nsight Systems 参数：`--trace=cuda,nvtx,osrt --sample=process-tree --backtrace=dwarf --cpuctxsw=process-tree --capture-range=cudaProfilerApi --capture-range-end=stop`，sudo 仅用于读取性能采样。随后导出 SQLite，`export_trace.py` 用 CUDA correlationId 关联 CPU 提交阶段与 GPU 事件，并生成离线可视化。原始时间与校验在 `measurements.json`、`trace_summary.json`。

Nsight Compute 使用 `profile_topk.py`，分别过滤 `regex:cutlass_grouped` 和 `regex:select_global`，`--launch-skip 1 --launch-count 1`，采集 SpeedOfLight、ComputeWorkloadAnalysis、MemoryWorkloadAnalysis、Occupancy、SchedulerStats、LaunchStats。源文件和库哈希见 `source_hashes.txt`。本轮计算、采集、统计和图像渲染均在远程完成，本地仅保留交付文件。
