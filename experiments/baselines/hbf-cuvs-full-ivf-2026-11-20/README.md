# 完整 cuVS IVF-Flat 与按 list 聚合 GEMM：A6000 实测

**在本轮固定 B=2048、高召回的 workload 上，cuVS 26.02 完整 IVF-Flat 检索为 1348.39 ms/批，当前组合路径为 48.09 ms/批，相差 28.04×。** 两者索引内容、nprobe 和召回一致。主要差异是跨查询的数据库向量复用：完整 IVF 的扫描 kernel 实测读取约 948.91 GB GPU DRAM，组合路径的 GEMM 和选择核心合计读取约 15.59 GB。

这不是“cuVS top-k 很慢”的证据。组合路径本身也使用 cuVS 官方 top-k；完整 cuVS 已将距离计算和局部选择融合，扫描却受显存带宽限制。这里的 DRAM 是 A6000 显存，**没有 HBF 实测**。

## 条件与公平性

- 2026-11-20，所有构建、数据处理、实验和统计在 cloudsys02 物理 GPU 1（RTX A6000）远程完成。开始前检查 GPU 空闲；归档阶段曾观察到一个短暂的其他进程，复查时已退出，GPU 1 利用率为 0%。未持续采样其他进程，因此不声称全程经过独占审计。12 次交替配对计时及独立 profiler 的延迟相符。
- 数据：Text2Image10M，10M×200 FP32；同一独立测试集 2048 条查询；同一 IVF4096 聚类中心、list 成员、向量和全局 ID；InnerProduct；nprobe=256；k=10；TF32 关闭。
- 使用 cuVS 26.02.00 预编译官方库，调用完整 `cuvs::neighbors::ivf_flat::search`。没有将官方搜索换成手写 scan，也没有用外部路由替代它的内部路由。
- 官方 helper 导入原 list，仅转换为 cuVS interleaved 存储。不是重新训练或重新分配向量。验证所有 10M 向量的 2B 个 FP32 分量逐 bit 相同、全部 ID/list sizes 相同，错误数 0。导入约 0.179 s 是已有 GPU 索引的布局转换，不能称作完整索引构建时间。
- 单独按版本匹配的官方 coarse-stage 源码重放 GEMM + select_k，与原 Faiss 路由比较：2048 条查询的探测 list 集合 **100% 一致**。这是独立中间阶段审计，不是截获计时中完整搜索的内部缓冲。完整搜索的最终 top10 另逐查询检查。
- 32 GiB GPU 内存预算；为了交替计时，两份不同布局索引共驻留。CuPy pool 硬上限 17 GiB，RMM pool 硬上限 12 GiB；实际两个 pool reserved 合计约 23.06 GB，留有其他 CUDA/Faiss 开销余量。没有超过预算。
- 端点：CPU 查询输入 → 完整检索 → CPU top10 ID 输出。包括 H2D/D2H、路由、分组/查询打包（组合路径）、计算、选择；排除 embedding、到达队列、索引加载/构建与验证代码。GPU-resident index，不是外存冷读取。

## 正式配对结果

每个实现先 warmup 3 次，再交替正反顺序做 12 轮配对；下表是没有 profiler 附着时的均值。

|指标|当前组合路径|cuVS 完整 IVF-Flat|
|---|---:|---:|
|B=2048 完整批延迟|48.093 ms|1348.394 ms|
|运行标准差|1.234 ms|1.335 ms|
|吞吐|42,584 query/s|1,519 query/s|
|有效距离计算吞吐|9.891 TFLOP/s|0.353 TFLOP/s|
|recall@10|0.993798828125|0.993798828125|
|参考 top10 集合一致率|100%|100%|

组合路径保持之前最强配置：固定 CUTLASS FP32 SIMT GEMM、按 list 聚合查询、cuVS distributed 整 list top10、最终合并。没有使用上一轮已被淘汰的弱选择器。

组合路径阶段均值：路由 0.820 ms，分组/准备 1.633 ms，GEMM 34.251 ms，局部选择 10.216 ms，最终合并 0.655 ms。完整 cuVS 的官方 search 调用为 1347.938 ms，传入与传出成本很小。

完整 cuVS 的 RMM 索引 live bytes 为 8,135,561,984，含搜索的 RMM high-water 为 8,177,513,216，约增加 42 MB；RMM reserved 9,680,453,632。组合路径会物化约 4.76 GB 分数矩阵，使用更多 workspace。预算相同不意味着两者实际内存占用相等。外层记录的 cupy_live 是函数返回、临时数组释放后的数值，不能误作组合路径的函数内峰值。

## Profiler 归因：不是 Python、路由或分配器拖慢

Nsight Systems 两次捕获的完整 cuVS endpoint 为 1350.02 / 1347.77 ms；其中单个 `interleaved_scan_kernel` 为 **1348.41 / 1346.67 ms**。coarse GEMM 约 0.19–0.20 ms，coarse select-k 约 0.28–0.30 ms，其他辅助 kernel 很小。

该 scan 的 grid 是 `(1,2048,1)`、block 是 `(128,1,1)`：本轮每个 query 一个 CTA，扫描被探测的 lists，融合距离计算与 top-k。批量路由虽然用 GEMM，主要向量扫描并没有像当前组合路径那样按 list 把多个 query 的距离计算组成矩阵乘。

Nsight Compute 对完整 scan 的实测：

|指标|数值|
|---|---:|
|DRAM read|948.91 GB|
|DRAM write|6.60 MB|
|DRAM throughput|701.60 GB/s|
|DRAM 吞吐利用率|96.25%|
|Compute (SM) throughput|4.88%|
|L2 hit rate|0.29%|

这是明确的 **GPU 显存带宽瓶颈**。NCU 的“compute throughput”并非纯 FP32 FMA 百分比；但结合接近峰值的 DRAM 利用率、极低 L2 命中和全部时间集中在 scan，足以支持此归因。

独立采集组合路径两个主要 kernel 的 DRAM 计数器：

|kernel|DRAM read|DRAM write|
|---|---:|---:|
|按 list 聚合 GEMM|10.75 GB|4.92 GB|
|cuVS 整 list 选择|4.84 GB|86.30 MB|
|两者合计|约 15.59 GB|约 5.01 GB|

这是两个核心 kernel 的流量，不冒充包含路由、分组、查询打包和结果拷贝的整条路径总流量。NCU 重放下 GEMM 39.14 ms、选择 10.53 ms，不替换正式端到端测量。日志中 profiling 引起的数百毫秒或数十秒 wall time 同样不计入性能结果。

## 为什么差距如此大

这批查询共探测 **524,288 个 query–list 对**，覆盖所有 4096 个 list，平均每个 list 对应 **128 个 query**，最多 758 个。总计计算 **1,189,203,722 个 query–vector 对**。

如果每个 query–vector 对分别读取 200 维 FP32 数据库向量，逻辑读取量为 **951.36 GB**，与完整 cuVS 实测的 **948.91 GB** 非常接近。硬件缓存没有自动兑现多少跨 query 复用。

组合路径显式按 list 聚合 query，GEMM tile 中多个 query 共用载入的数据库向量，因此大幅减少显存读取。它虽然写出了较大的分数矩阵，但在这组参数下，跨 query 的向量复用收益超过了分数写出与再次选择的代价。

因此，从完整 cuVS 到当前组合路径，瓶颈确实发生了变化：前者主要受 GPU DRAM 限制，后者更多时间花在 GEMM 的执行效率上。不能把这一观察直接换成“HBF 到 GPU 的瓶颈切换”；那需要外存读取链路的独立测量。

## 适用边界与后续基线

- 28× 是 **B=2048、nprobe=256、D=200、当前固定高召回索引和查询集、cuVS 26.02** 的结果，不是 cuVS 在所有批量、版本或 IVF 变体上都慢 28×。
- 小 batch、低 nprobe、较少 query–list 重叠时，显式聚合的复用机会会减少；本轮未测这些条件。
- 未测整个 cuVS 的 IVF-PQ、压缩搜索或不同召回目标，它们不属于本轮同 FP32 索引对照。
- 同批的 48 ms 是批检索执行时间；QPS 不包含等待攒齐 2048 条请求的时间。
- 按 list 聚合 GEMM 是已有的通用优化思路。本轮验证一个强工程对照和明确瓶颈差异，尚不构成独立 novelty 证明。
- 后续系统实验应保留两个参照：cuVS 完整 IVF-Flat 作为成熟端到端系统，当前分组 GEMM + 官方选择器作为该大批量场景的强组合基线。不能再只拿完整 cuVS 的慢 scan 来证明一个只优化 top-k 的机制。

## 查看与复现

- `results.json` / `summary.json`：全部正式运行与汇总。
- `index_audit.json` / `route_audit.json`：全索引逐 bit 校验及独立路由审计。
- `full_vs_composed.nsys-rep`：用 Nsight Systems 打开两条完整检索的时间线。
- `full_vs_composed.trace.json`：在 https://ui.perfetto.dev 导入查看 GPU kernel 与 endpoint。
- `trace_summary.json`：每个 endpoint 的 kernel 统计。
- `full_scan.ncu-rep` / `full_scan-details.txt`：完整 cuVS scan 的计数器。
- `composed_bytes.ncu-rep` / `composed_bytes-details.txt`：组合路径核心流量。
- `bridge.cu` / `bench.py`：导入官方索引并运行正式配对实验。
- `official_search_26_02.cuh`：版本匹配的官方搜索源码，仅解释与审计使用，不替代官方动态库。

远程从 `/home/kec23008/hbf-cutlass-2026-11-19` 执行：

```sh
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 \
 /home/kec23008/miniconda3/envs/gpu-anns/bin/python \
 /home/kec23008/hbf-cuvs-full-ivf-2026-11-20/bench.py
```

官方依据：[IVF-Flat API](https://docs.nvidia.com/cuvs/api-reference/cpp-api-neighbors-ivf-flat)、[v26.02.00 search 源码](https://github.com/rapidsai/cuvs/blob/v26.02.00/cpp/src/neighbors/ivf_flat/ivf_flat_search.cuh)。来源哈希见 source_hashes.txt。
