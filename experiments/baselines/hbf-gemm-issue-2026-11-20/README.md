# A6000 GEMM：发射、依赖、访存与 padding 分解

2026-11-20。全部编译、实验、统计与图像渲染在 cloudsys02 的物理 GPU 1（RTX A6000）完成。本轮最终采用 **原固定 tile / 原索引布局 / 新精确 top-k，GEMM shared-memory carveout 从 100 调为 50**。它没有改变索引、候选集、精度、内存分配量或 top-k 算法。

## 最终部署验证：20 轮配对

固定 Text2Image10M、IVF4096、nprobe=256、D=200、B=2048，同一批独立测试查询，FP32 SIMT，TF32 关闭，32 GiB CuPy pool limit。对照是上一轮实际采用的动态库与新 top-k；本轮改动只调整 GEMM 的 L1/shared 配比。两条路径交替正反顺序执行，不切换索引布局。

|指标|上一轮采用路径|本轮采用路径|
|---|---:|---:|
|CPU query → CPU top10|49.802 ms|47.966 ms|
|GEMM|34.993 ms|32.719 ms|
|local top10|10.285 ms|10.612 ms|
|分组/准备|1.565 ms|1.595 ms|
|最终合并|1.799 ms|1.850 ms|
|有效端到端吞吐|9.551 TFLOP/s|9.917 TFLOP/s|
|GEMM 有效吞吐|13.594 TFLOP/s|14.538 TFLOP/s|
|CuPy live bytes|13,476,601,856|13,476,601,856|
|recall@10|0.993798828125|0.993798828125|
|参考 top10 集合一致率|100%|100%|

GEMM 减少 **2.274 ms，约 6.5%**；完整 endpoint 减少 **1.836 ms，约 3.7%**，吞吐增加约 3.8%。端到端配对节省的近似 95% t 区间为 **[1.510, 2.163] ms**。local top-k 的平均时间略增，因此不能把全部 GEMM 加速等额写成端到端收益。重复性统计针对固定查询批次，不是跨数据集/未见 shape 泛化结论。

## 距离 38.7 TFLOP/s 的差距在哪里

NVIDIA 的 RTX A6000 标称单精度峰值为 [38.7 TFLOP/s](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf)。它不是该不规则检索内核的保证吞吐，也不是整条检索吞吐。

基线 NCU 重放的 SM 频率约 **1.41 GHz**。按 84 SM、每 SM 128 FP32 lanes、FMA 计 2 FLOP，该时钟下算术上限为 **30.321 TFLOP/s**。不能拿 profiler 默认时钟下的结果直接除以标称 boost 峰值。正常运行的 clocks.csv 采样混合了计算、数据搬运和 CPU 间隙，未与 kernel 时间严格对齐，不用它宣称普通 endpoint 的精确时钟或热降频原因。

本轮直接采集的 SASS 动态计数：

- FFMA thread instructions：**308,699,136,000**，FADD/FMUL 均为 0。
- 对应真实发出计算：**617.398 GFLOP**，与 tile 几何推导完全一致。
- 实际需要的候选距离计算：**475.681 GFLOP**。
- 有效工作占实际发出工作 **77.046%**；换言之，22.954% 的已发出运算用于边缘 tile，无效开销相对有用工作为 29.79%。

原始计数器记录 13,722,566,113 条执行的 warp 指令。将上述 FFMA thread count 除以 32，得到 FFMA warp 指令占比 **70.299%**；其余约 29.7% 是非距离 FMA 的指令开销。这里不把所有非 FMA 指令都误称为整数计算或内存带宽。

同一次 NCU 基线中：发射槽利用率 **74.09%**，FMA 管线利用率约 **53.3%**。可核对的近似乘法分解是：

```text
标称峰值 38.7
  × 实际 NCU 时钟比例约 0.7835
  × 发射槽利用率约 0.7409
  × 距离 FFMA 指令占比约 0.7030
  × tile 有效工作比例约 0.7705
≈ 12.15 TFLOP/s 的有效 GEMM 吞吐
```

这与 NCU 实测 **475.681 GFLOP / 39.146 ms ≈ 12.15 TFLOP/s** 一致。FMA 比例来自另一次相同基线的直接指令计数，几何工作量完全匹配；它不是独立收益可相加的四段时间。正常运行的基线 GEMM 是 34.993 ms、13.594 TFLOP/s，不用重放耗时替代 endpoint。

主要差距是 **发射槽未被持续填满 + 非 FMA 指令占用发射资源 + tile 无效工作**，并非仅仅 FMA 算术依赖或 DRAM 带宽单一饱和。

## 访存与依赖证据

同频 NCU 对照：

|指标|原 carveout100|新 carveout50|
|---|---:|---:|
|NCU kernel duration|39.15 ms|36.26 ms|
|配置 shared memory|102.40 KB|65.54 KB|
|registers/thread|128|128|
|实际 occupancy|33.23%|33.21%|
|发射槽利用率|74.09%|79.94%|
|没有 eligible warp 的周期|25.91%|20.02%|
|FMA 管线利用率|53.28%|57.49%|
|long-scoreboard，每条 issue 对应 warp 周期|0.938|0.530|
|short-scoreboard，同单位|0.196|0.131|
|barrier，同单位|0.419|0.373|
|固定延迟执行依赖 wait，同单位|0.410|0.412|
|L1/TEX hit rate|14.18%|17.86%|
|L2 hit rate|91.50%|91.16%|
|DRAM 吞吐|400.75 GB/s|437.55 GB/s|

carveout=50 是 CUDA 的偏好参数，不是硬性分一半；本设备实际选择了 64 KiB shared 配置。原 kernel 的寄存器已把并发限制为每 SM 4 个 CTA，因此给 shared 留 100 KiB 没有提高并发；64 KiB 足以保持相同 occupancy，并给统一 L1/shared 区域的 L1 留出更多空间。工作量、tile、寄存器数和动态分配量不变，long-scoreboard 指标下降约 43%，issue 与 FMA 利用率随之上升。

基线 warp 状态统计中，long-scoreboard 约占聚合 active-warp 周期 17.4%，barrier 7.8%，固定延迟 wait 7.6%，short-scoreboard 3.6%；not-selected 约 29.9%。**这些不是 kernel wall time 比例，不能直接乘以毫秒，也不能把 not-selected 当成必须清零的浪费。** wait 也不专指 FMA，它涵盖固定延迟执行依赖。[Nsight Compute 指标解释](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

基线 excessive global sectors 约占 3%，excessive shared wavefronts 约占 3%。因此不能把主要问题归因于严重 bank conflict。DRAM 原来约 55% 利用率，L2 命中约 91.5%，更符合延迟隐藏/发射混合受限；本轮缓存对照提供了可以改善这一点的实测证据。

## 其他针对性优化及消融

测试了 list 内等字节转置布局、合并访问的查询转置打包，以及 K tile 8/16/32。转置只改变物理打包方向，不改变逻辑索引成员、向量值或候选集。它使用同一份 GPU 索引缓冲区，host 也逐 list 原位转换；离线 repack 不计查询 endpoint，与原来的离线索引打包口径一致，在线 query pack 全部计入。

12 轮冻结后的 2×2 消融：

|布局 / carveout|准备 ms|GEMM ms|local top10 ms|完整 endpoint ms|
|---|---:|---:|---:|---:|
|原布局 / 100|1.554|35.080|10.475|50.084|
|原布局 / 50|1.569|32.913|10.514|48.087|
|转置 / 100|2.003|33.711|10.072|48.702|
|转置 / 50|1.992|33.717|10.063|48.673|

转置候选采用 64×256 tile，issued FLOPs 增至 633.943 GFLOP，padding 比原 64×128 更高；少量 GEMM 收益被额外 query pack 部分抵消。它与缓存调整没有叠加收益，且仍不如无需改变布局的 carveout50，因此最终不采用转置。

原转置打包方案写入不合并，端到端约 58–72 ms；修复为 shared-memory 32×33 tile 转置后，才得到上面的结果。不能只报告转置 GEMM 而漏掉 query pack。K=16/32 没有改善完整 endpoint；K=32 的候选 GEMM 约 50–71 ms。原 RowMajor/ColumnMajor 的 CUTLASS SIMT K>8 配置还触发了 padding 静态断言，编译失败与后续合法布局下的负结果分别保留。

首轮 results.json 中 `optimized` 自动退回 baseline，因此其两组标签都执行原实现；不能把两组噪声当作优化。正式采用结论来自 deployment_results.json；四组机制消融来自 final_results.json。

## 当前剩余空间

采用后 GEMM 约占完整 endpoint 的 68%，有效 GEMM 吞吐 14.54 TFLOP/s，按 issued FLOPs 则约 18.87 TFLOP/s；整条检索有效吞吐 9.92 TFLOP/s。三种口径不能混用。

缓存优化没有改变 padding 和非 FMA 指令工作量。后续应优先检验能否减少主循环加载/寻址/同步指令，或在不 spill 的前提下提高访存与计算重叠；本轮不把这些尚未实现的设计计作收益。仅改变 tile 或强压寄存器，上一轮已有负证据。

反事实模型：即便把 GEMM 的全部有用计算以无 padding 的 38.7 TFLOP/s 完成，仍需约 12.29 ms；保留当前其余约 15.25 ms，完整 endpoint 约 27.54 ms，有效吞吐约 17.27 TFLOP/s。这不是实测预测，而是说明接近整条检索的 38.7 还必须继续降低选择、数据处理等成本。

## 查看与复现

- `profile/retrieval_profile.html`：最终路径的离线交互时间线和火焰图。
- `profile/retrieval_b2048.nsys-rep`：Nsight Systems 原始记录；另有 SQLite、Perfetto trace 与 Speedscope JSON。
- `base.ncu-rep` / `cache.ncu-rep`：相同指标集合、相同默认 profiler 时钟的前后对照。
- `fma_count.ncu-rep` / `fma_counts.json`：直接 FFMA/FADD/FMUL 计数。
- `deployment_results.json` / `deployment_summary.json`：最终 20 轮部署对照与阶段、召回、内存统计。
- `final_results.json` / `summary.json`：12 轮四组消融。
- `accepted.py` / `libcache.so`：最终采用入口；此前原库不覆盖。
- `source_hashes.txt`：代码、库、查询和依赖哈希。

交互图 GPU 火焰图按实际事件时长累计（重叠可重复累计），不是采样栈；CPU 火焰图是原生样本，可能含未解析符号和不完整回溯。CPU NVTX 范围是提交/等待，不能当作 GPU 阶段耗时。profile 采集结果与普通计时分开保存。

```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 \
  /home/kec23008/miniconda3/envs/gpu-anns/bin/python \
  /home/kec23008/hbf-gemm-issue-2026-11-20/accepted.py
```

该入口单次执行用于 correctness smoke；稳态配对复现用 deployment_run.py。索引构建、embedding 和请求队列不在当前 endpoint 内。没有真实 HBF 硬件，本轮不声称瓶颈转回 HBF。
