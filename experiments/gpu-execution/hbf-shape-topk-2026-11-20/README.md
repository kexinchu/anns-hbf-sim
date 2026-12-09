# B=2048 A6000：GEMM / 精确 top-k 优化结果

2026-11-20，所有构建、实验、统计和可视化渲染均在 cloudsys02 的物理 GPU 1（RTX A6000）完成。采用结果：**保持原来的固定 tile GEMM，替换为寄存器缓存局部最大值的精确 top-k**。端到端 55.37 → 49.20 ms，有效吞吐 8.59 → 9.67 TFLOP/s。当前 shape 分桶与强行降低 GEMM 寄存器上限均不采用。

## 最终配对消融

相同 Text2Image10M 数据、IVF4096 索引、nprobe=256、D=200、B=2048、独立测试集的同一批查询；FP32 SIMT、TF32 关闭。CPU 查询输入到 CPU top10 输出，包含路由、GPU 分组/打包、距离计算、选择和结果搬运。固定 GPU-resident 索引；不含 embedding、请求排队和索引构建。没有真实 HBF 读取。

以下是策略冻结后交替正反顺序测量的 12 次均值，非 profiler 重放耗时：

|方案|准备 ms|GEMM ms|local top10 ms|最终合并 ms|完整 endpoint ms|有效 TFLOP/s|
|---|---:|---:|---:|---:|---:|---:|
|原最强固定 CUTLASS 基线|1.546|34.687|16.234|1.785|55.368|8.591|
|只换新 top-k，最终采用|1.554|34.377|10.343|1.796|49.200|9.668|
|只按 shape 分桶选 tile|3.284|35.056|15.805|1.764|57.119|8.328|
|分桶 + 新 top-k|3.271|34.893|10.053|1.768|51.160|9.298|

所有方案 recall@10 **0.993798828125**，相对参考 top10 集合一致率 **100%**。获胜方案与基线的 CuPy live bytes 完全相同：13,476,601,856 bytes；pool limit 仍为 32 GiB。没有增加索引副本、额外分数矩阵或候选数量。分桶版本额外使用约 249 KB 元数据，仍在相同预算内。

新选择器节省 5.891 ms local top10（1.57×），端到端节省 6.168 ms（1.125×，延迟减少 11.1%，吞吐增加 12.5%）。配对差值的近似 95% t 区间为 [5.448, 6.888] ms。GEMM 的 0.310 ms 变化来自运行波动/交互，不能归因于一个不存在的 GEMM 优化。该区间描述固定查询批次的运行重复性，不代表跨查询、跨数据集泛化。

## 有效机制：精确 top-k 的局部状态留在寄存器

原选择器每个 warp 处理 1024 个分数，每线程持有 32 个值，反复扫描以生成 top10。新实现将每线程 32 个值划分为四组，每组缓存最大值与位置。每轮只比较四个组最大值，通过原生 warp max/min 归约确定全局胜者；只更新胜者所在的组。仍然执行精确选择，并按较小局部索引打破平局；signed zero 统一处理。

初版数组表达产生了 160-byte local stack，完整 top-k 反而约 26.49 ms。把状态展开为编译期明确的标量后消除了 local stack/spill，才实现 10.34 ms。它不是更换精度，也不是近似 top-k。

本轮 Nsight Compute 对获胜 kernel 的计数器，与前一轮同设备同 selector 分块基线对照：

|指标|旧选择器|新选择器|
|---|---:|---:|
|registers/thread|88|68|
|实测 occupancy|40.19%|55.74%|
|DRAM 吞吐|301.29 GB/s|469.83 GB/s|
|ALU 管线利用率|77.2%|83.4%|
|NCU 重放单核耗时|16.74 ms|10.73 ms|

NCU 重放不是端到端测量，也不是本轮交替配对的基线；它用于解释机制。更高的 ALU 百分比不表示总工作更多，kernel 已缩短。新 top-k 仍偏整数/逻辑执行受限，并未成为纯 FP32 FMA 工作。

132 组远程边界检查覆盖长度 1/9/10/31/32/33/100/1023/1024/1025/2049、随机有限 FP32 分数、相同分数、正负零、尾块和稳定平局顺序。原生归约、数组缓存、CUB 两种 block size 及最终标量缓存分别保留检查记录。NaN 输入语义不在该检索数据或本轮证明范围内。

## 无效改动及原因

**按 list shape 分桶。** 基于实际每个 list 的查询数 M 和向量数 N，以 M 边界 [16,32,64,128,256]、N 边界 [1024,2048,4096,8192] 划分 30 个桶。每桶对 10 种 CUTLASS SIMT tile 计时，每候选 5 次，冻结查表策略后再测完整 endpoint。运行时 GPU 分类、prefix sum、任务计数回传、额外 launch 全计入成本。

策略选择了多种 tile，但实际发出的 tile FLOPs 只从 617.398 降到 615.652 GFLOP，减少约 0.28%；有用工作始终是 475.681 GFLOP。准备成本却增加约 1.74 ms，GEMM 本身也未加速。因此它没有兑现收益，不能把逐桶小测试之和当作端到端加速。这里是同一 workload 的 timing-only 校准，不是训练查询上学习、未见 shape 上验证的结果。

**强制压低 GEMM 寄存器。** 对 10 种 tile 分别构建直接写回版本和更严格 launch bounds。64×128 tile 从原有 128 registers/thread 强压至 80 后，编译器报告 600-byte stack、824-byte spill stores、816-byte spill loads；GEMM 退化至约 991.90 ms。不能用更高理论 occupancy 换取大量 spill。

**去掉 shared-memory epilogue 中转。** 直接从累加器写全局分数矩阵也测试了 10 种 tile，未胜过固定基线；cfg1 首轮 endpoint 56.93 ms，对应基线 55.10 ms。这是负结果，不能在缺乏独立访存计数器时把原因完全归于某一种写回行为。

**其他 top-k 对照。** CUB BlockRadixSort 对全部 1024 个值排序后取 10，在 128/256-thread CTA 下约 71.92/94.80 ms；它排序了不需要的尾部，不能当作最优 radix-select 的上限。只替换 warp 归约而仍反复扫描局部值，local top10 为 17.98 ms，也比旧版慢。真正有效的是减少局部重复比较并保证状态留在寄存器，两者组合。

这些负结果保存在 tuning.json、refined_results.json、build_*.log；初版 experiment.py 的最终 jobs 有些退回相同基线实现，其标签之间的微小差异不是收益。正式结论只取 final_results.json 的四组消融。

## 优化后 profile 与剩余问题

打开 `profile/retrieval_profile.html` 可查看完整时间线、GPU 累计耗时火焰图和原生 CPU 样本火焰图。原始记录为 `profile/retrieval_b2048.nsys-rep`，另有 Perfetto Chrome Trace 和 Speedscope JSON。

新 Nsight Systems 捕获 8 次驻留检索平均 endpoint 50.585 ms，GPU busy union 48.718 ms，GPU 空档 1.867 ms；实际 GPU GEMM 34.736 ms，local top10 10.307 ms，最终合并 1.806 ms。495 条 GPU kernel 记录，251 个 endpoint 内主线程 CPU 样本，未关联 GPU 事件为 0。它含 profiler 扰动和首批激活开销，不能替代上表未采集 trace 的 49.200 ms。

GPU 火焰图按事件时长累计，跨 stream 重叠可重复计数；不是采样调用栈。CPU 原生栈可能有未解析符号和不完整回溯，宽度是样本数。CPU 的结果传输范围包含等待，真实 D2H 约 0.0085 ms。

当前瓶颈更集中在 GEMM：约占普通 endpoint 的 70%；local top10 约 21%。本轮 GEMM 没有实现收益，不能声称更接近其 FP32 峰值。有效吞吐的增长主要来自选择开销减少。后续若要继续改 GEMM，需要针对固定 tile 的指令与访存执行效率提出新机制；简单按 shape 换 tile、去除中转或强压寄存器这三项已经给出负证据。没有 HBF 实测，因此不声称瓶颈转回 HBF。

## 工件与调用

- `final_results.json` / `final_summary.json`：所有最终运行、阶段时间、召回、内存和配对统计。
- `shape_calibration.json`：逐 shape 逐 tile 校准明细和冻结 LUT。
- `scalar_correctness.json`：最终选择器边界检查。
- `selection_scalar.cu` / `libselection_scalar.so`：最终采用的选择器。
- `accepted.py`：可直接调用的 resident B2048 路径，保留原始固定 cfg1 GEMM。
- `scalar_topk.ncu-rep` / `scalar_topk-details.txt`：新选择器 NCU 数据。
- `source_hashes.txt`：源代码、动态库、测试查询和依赖哈希。

远程运行：

```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 \
  /home/kec23008/miniconda3/envs/gpu-anns/bin/python \
  /home/kec23008/hbf-shape-topk-2026-11-20/accepted.py
```

accepted.py 的直接执行是单次正确性 smoke，不用冷启动输出宣称稳态性能；配对复现用 final_run.py。构建使用 CUDA 12.4、sm_86 和 `/home/kec23008/third_party/cutlass-v3.9.2/include`。原固定实现和数据依赖继续位于 hbf-cutlass-2026-11-19，不覆盖之前的已验证版本。
