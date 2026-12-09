# 保留强 GEMM 的按 list 双缓冲流水：A6000 配对结果

**不替换完整串行基线。** 默认优先级几乎没有真实 kernel 重叠；高优先级选择器可重叠约 7.597 ms，但 GEMM 累计变慢约 7.004 ms，抵消大部分收益。高优先级四组流水节省内存，未获得端到端净加速。

## 冻结条件

所有 GPU 实验、统计、图生成在 cloudsys02 物理 GPU 1 RTX A6000 上完成。B=2048，Text2Image10M，D=200，IVF4096，nprobe256，k10，FP32 SIMT，TF32 关闭。同一索引/候选/查询/ground truth，CPU query 输入到 CPU top10 输出；包括路由、分组、query pack、动态分组规划、元数据传输、分配、GEMM、选择和合并。不含编码、建索引、batch 等待或 HBF 读取。

先对 original / cache100 / cache50 的 GEMM 配置做 8 轮正反序配对，均搭配同一官方 cuVS distributed whole-list top10，冻结 cache50。GEMM 仍为 64×128 CTA / 32×64 warp tile；直接加载原 libcache.so 与 libdirect.so，未重编译或修改 CUDA kernel。固定 32 GiB 预算，CuPy pool 上限 30 GiB；同组分组串行与流水使用完全相同的两个缓冲及元数据。

## 实现

按本批 query-list score 数动态划分连续 list 区间，整个 list 不拆开，保留 list 内跨 query 向量复用。规划读取 4097 项 prefix 元数据并构造各组 task/score prefix，其成本包含在 group_pack_prepare。两个 score buffer 轮转：producer 等待对应 buffer 的上一轮消费完成；consumer 等待本组 GEMM 完成；最终 merge 等待所有选择结束。各组仍写入原 query-list top10 输出位置。

基线使用完整分数矩阵。分组串行与双 stream 流水共享相同组边界、内核与双缓冲，仅调度依赖不同。分别测试 2/4/8/16/32 组；默认流水冻结 2 组，高优先级流水冻结 4 组。两次独立实验各做 12 轮正反顺序配对，不能跨实验组相减作为收益。调参只用时间，不用召回标签；结论仅针对这批固定独立测试查询，未证明新 shape 泛化。

## 无 profiler 正式结果

|路径|端点 ms|有效 TFLOP/s|score buffer GB|函数内 live GPU GB|
|---|---:|---:|---:|---:|
|monolithic|45.649|10.420|4.757|13.367|
|serial|46.697|10.186|4.760|13.370|
|overlap|47.377|10.040|4.760|13.370|
|priority_monolithic|45.794|10.387|4.757|13.367|
|priority_serial|47.006|10.120|2.381|10.991|
|overlap_high|47.160|10.087|2.381|10.991|

全部正式运行 recall@10=0.993798828125，逐 query top10 集合与参考完全一致。live 是函数内报告值，不是驱动级 high-water；pool 保留内存不等于有效 workspace。默认 2 组因边界向整 list 取整，两个等大 buffer 总量略大于完整分数矩阵，但两者仍满足相同预算。

默认流水比其完整串行慢 1.728 ms，配对节省量的近似 95% t 区间 [-2.074,-1.382] ms；比两组串行慢 0.680 ms。
高优先级流水比其完整串行慢 1.366 ms，配对节省量区间 [-1.739,-0.993] ms；比四组串行慢 0.154 ms，区间 [-0.482,+0.174] ms，不能宣称净收益。

## 真实重叠与争用

独立 Nsight Systems 的两次捕获平均值（不是无 profiler 端点）：

|路径|GEMM kernel 累计 ms|top-k kernel 累计 ms|真实 kernel 交集 ms|
|---|---:|---:|---:|
|serial|33.067|9.938|0.000|
|overlap|33.222|10.589|0.059|
|priority_serial|32.767|10.027|0.000|
|overlap_high|39.771|10.212|7.597|

高优先级相对同四组串行：重叠 7.597 ms；GEMM 累计延长 7.004 ms；top-k 累计延长 0.185 ms。因此仅从这两个 kernel 家族的区间并集看，净减少约 0.408 ms。这不是端点节省，还需算组间间隙、准备、调度及其他阶段，正式端点没有净收益。

**不能将 CUDA event 重叠当成真实计算重叠。** 默认流水事件交集约 16.60 ms、选择 event 累计约 27.12 ms，但 GPU kernel 真正重叠只有约 0.06 ms，选择 kernel 实际累计约 10.59 ms。事件间包含排队等待。高优先级调度改变了执行顺序，实际重叠显著增加，但 GEMM 也变慢；这是资源争用的直接对照证据，尚未进一步拆分 SM、寄存器、缓存与带宽各自的贡献。

## 结论与后续边界

冻结采用完整串行 cache50 + 官方整 list 选择器。当前实验否定“原 GEMM 不受影响就能免费隐藏 top-k”的假设，不否定所有融合/流水方式。后续若继续，应减少分数物化或明确划分计算资源，而不是继续只增加 stream/组数。四组双缓冲把分数缓冲减半、live GPU 减少约 2.38 GB，是独立于延迟的内存收益。

## 工件和复现

- pipeline_flamechart.html：真正按 CUDA stream 分轨的交互火焰时间线，点击 kernel 查看 launch 配置。
- pipeline.nsys-rep / pipeline.sqlite / trace.json：原始 profiler / SQL / Perfetto 时间线。
- freeze.json / tuning.json / priority_tuning.json：冻结与调参原始记录。
- results.json / priority_results.json / summary.json：正式配对结果。
- generated_pipeline.py：完整生成后的执行代码。
- accepted.py：继续采用的完整串行入口。

首次 profile.py 与依赖 experiment 模块重名导致导入失败，保留 profile.log；之后修正独立命名空间。initial_validation_in_range.nsys-rep 的 NVTX 范围包含验证开销，不用于最终端点时间线。最终 pipeline.nsys-rep 已将验证移出范围；范围仍略宽于内部 wall 计时（末尾工作量统计），图中明确是 profiler NVTX 范围，不替代正式计时。没有 CPU sampled stacks，图为 GPU flame timeline。

```sh
cd /home/kec23008/hbf-cutlass-2026-11-19
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 /home/kec23008/miniconda3/envs/gpu-anns/bin/python /home/kec23008/hbf-list-pipeline-2026-11-20/accepted.py
```
