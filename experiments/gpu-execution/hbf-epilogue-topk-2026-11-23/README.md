# GEMM epilogue 内精确局部 top-k：A6000 实测

本轮最佳融合为 `immediate`；端点 78.938 ms，冻结强串行基线 45.700 ms。未胜过基线，保留原串行实现。

## 实验约束

2026-11-23，全部编译、GPU 实验、分析和绘图在 cloudsys02 物理 GPU 0 RTX A6000 上完成。开始时原 GPU 1 有其他任务，未中断它。基线和所有候选均在 GPU 0 重测，不与之前 GPU 1 的绝对时间相减。

同一 Text2Image10M，D200，IVF4096，nprobe256，B2048，FP32 SIMT，TF32 关闭，k10；同索引成员、向量、候选和独立测试查询。32 GiB 内存预算，CuPy pool 上限30 GiB。端点 CPU query 输入到 CPU top10 输出，包括路由、分组/pack、内存分配、距离计算、选择及合并。索引构建、embedding、排队、HBF读取不在端点中。

冻结基线直接加载 libcache.so 的64×128 CTA/32×64 warp tile、carveout50，与官方cuVS distributed整list选择器组合。融合保留同一CUTLASS Mma主循环与累加映射，将每16行共享内存输出stripe内的选择替换为官方Faiss WarpSelect、cuVS distributed、cuVS immediate三种实现。最终仅输出每128候选的局部top10分数和ID，不物化完整分数矩阵。

分块top-k精确性：任一全局top-k元素必在其所属分块top-k内（并列分数按允许的top-k语义处理）。本数据最终逐query top10集合完全相同。边界检查另外验证短于k、N=127/128/129/257与M跨64边界的局部值和ID；直接与原GEMM生成的FP32分数逐值比较，避免CPU/GPU点积舍入差异。

## 正式结果

调参每候选预热2次、计时4次，按端点选择融合实现，再冻结做12轮交替顺序配对。性能统计针对固定测试batch重复运行，不代表跨数据集或未见shape泛化。

|路径|完整端点 ms|GEMM或融合 ms|独立局部选择 ms|最终合并 ms|有效TFLOP/s|
|---|---:|---:|---:|---:|---:|
|baseline|45.700|32.112|10.268|0.661|10.409|
|split128|91.552|32.201|46.153|10.546|5.196|
|immediate|78.938|65.965|0.000|10.288|6.026|

`split128` 用原GEMM写出分数，再用官方选择器按128候选分块选择，隔离细粒度选择与合并的成本。
融合相对冻结基线的配对节省为 -33.238 ms，近似95% t区间 [-33.77939384762236, -32.695843152377634]；相对split128节省 12.614 ms。负值表示变慢。

**融合kernel包含距离和选择，不将其全部耗时称作纯GEMM变慢。** 重编译但仍物化分数的独立8轮控制：{"baseline": {"wall_ms": 46.600143875, "gemm_ms": 32.68650770187378}, "recompiled": {"wall_ms": 46.785607875, "gemm_ms": 33.01461172103882}}。不同配对组不混算收益。

## 数据传递与新增工作

完整分数缓冲：4.757 GB → 0.000 GB。
局部top10中间输出（分数+ID）：0.063 GB → 1.146 GB。
函数内报告live GPU内存：13.367 GB → 9.711 GB。live不是驱动级峰值，pool保留不等于有效workspace。

NCU对距离/选择/两次合并这些核心kernel采集的实际DRAM流量（不含路由与pack）：

|路径|读取GB|写入GB|
|---|---:|---:|
|baseline|15.857|5.004|
|fused|10.370|1.389|

流量变化不等于端点收益：更细粒度的精确选择需要反复维护局部队列，并产生更多待合并候选。输出分数矩阵虽消失，新的候选与合并工作仍须计入。

## 寄存器与证据边界

build_*.log保存每种融合核寄存器与静态spill；metrics.json和baseline/fused_details.txt保存实际occupancy与流量。NCU replay时钟、耗时只作诊断，不替换正式无profiler结果。若融合与基线occupancy相同，则不能将全部负收益归因于occupancy下降；若出现少量spill，也不能据此将全部新增时间归因于spill。

最初真实查询检查通过，但短于k的tile测试暴露官方unsigned队列适配问题：dummy key不能直接当浮点分数，空队列初始索引也不能当有效ID。最终使用k=min(10,len)只输出有效候选，其余槽显式补(-inf,-1)，并保留dummy浮点转换。tile_checks.json是最终通过证据；pre_tail_fix与tile_checks_fixed.log保留失败记录，修复前计时不作为最终结论。一次尝试访问队列内部状态的方案编译失败，最终实现仅调用官方公开方法。非有限输入及固定ID tie-break不属于本轮新增保证。

## 查看与复现

- fusion_flamechart.html / fusion_overview.svg：完整端点GPU时间线，融合核单独标色；不是CPU调用栈采样。
- fusion.nsys-rep / fusion.sqlite / trace.json：原始时间线与Perfetto导出。
- baseline.ncu-rep / fused.ncu-rep：寄存器、occupancy、DRAM、FFMA计数器。
- results.json / tuning.json / recompile_control.json / tile_checks.json：计时、控制和正确性证据。
- build.py / fused.cu / bench_fusion.py / source_hashes.txt：实现与来源。

```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 /home/kec23008/miniconda3/envs/gpu-anns/bin/python /home/kec23008/hbf-epilogue-topk-2026-11-23/bench_fusion.py
```

## 本轮主核计数器结论

|指标|基线 GEMM|融合距离+选择|
|---|---:|---:|
|每线程寄存器|128|128|
|Achieved occupancy|33.24%|33.28%|
|实际 FFMA thread 指令数|308699136000|308699136000|

这次没有证据表明 occupancy 下降是主要原因：两者约33%，实际距离 FFMA 工作量相同。最佳融合核编译报告为8 bytes spill stores与8 bytes spill loads（静态报告，不是实际总流量）。融合包含更多队列操作，同时局部候选放大导致最终合并增加；不能将融合核全部新增时间称作纯GEMM算术变慢。
