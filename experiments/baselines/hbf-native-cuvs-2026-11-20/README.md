# cuVS 原生 IVF-Flat 基线核验

2026-11-20，cloudsys02 物理 GPU 1 / RTX A6000。所有编译、实验、统计均远程执行。

**修正：先前约47–48 ms的实现只能称为自定义 grouped-GEMM 对照，不能称为最强已有检索实现。此前主循环消融证明的是特定实现之间的差异，不能直接上升为 ANNS 固有限制，也不能把距离38.7 TFLOP/s的差额全部算作可兑现优化空间。**

## 原生库测试

实际安装 cuVS 26.02.00。Faiss 1.14.1 虽暴露 use_cuvs 选项，但当前构建未链接 cuVS，最小接口检查明确报错；没有将 Faiss 路径冒充 cuVS。

native.cu 仅用官方 list resize、pack/unpack、recompute_internal_state 导入索引，并调用预编译 libcuvs.so 的 `cuvs::neighbors::ivf_flat::search`。没有重写距离或选择 kernel。保留原中心、4096个list的成员、原始FP32向量和ID；允许cuVS使用自身交错物理布局。全部10M向量和ID通过逐list导入后核验，无重新训练或重新分配list。

固定 Text2Image10M、D200、B2048、nprobe256、inner product、k10、TF32关闭；同一查询批次与GT。内存上限32 GiB，实际占用不同，不能表述为相同物理布局或相同实际内存占用。所有路径 recall@10=0.993798828125，最终top10集合一致率100%。内部路由集合没有单独导出做逐项比较；原生扫描的FFMA总数与原有效距离工作量一致。

## 结果

|路径|完整端到端 ms|内存记录|
|---|---:|---|
|原自定义 grouped GEMM + 缓存top-k|48.099|CuPy live 13,476,601,856 B|
|相同 grouped GEMM + 官方cuVS distributed整list top-k|46.729|CuPy live 13,366,530,560 B|
|cuVS 26.02 原生 IVF-Flat search|1349.217|RMM peak 8,177,513,216 B；CuPy reserved最多5,160,960 B|

原生库15次运行，前3次作为warmup，统计后12次。两条grouped路径另做12轮正反顺序配对；官方整list选择器节省1.370 ms，约2.85%，近似95%配对区间[0.601,2.139] ms。原生库与grouped对照不在同一配对序列，不给两者配对置信区间。它们的数量级差异不应被解释成新的算法贡献。

Endpoint为CPU query输入到CPU top10输出，包含H2D、检索与D2H；不含离线索引构建/导入、embedding、排队或HBF硬件读取。官方top-k对照同时放开选择粒度，不是只换函数名；其局部选择约10.40 ms，最终合并从1.827降至0.664 ms。

RMM/CuPy数值是各分配器记录，不包含所有CUDA上下文/第三方库开销；同时保存cudaMemGetInfo采样。内存预算匹配不是强制浪费空间来对齐实际占用。

## 原生 cuVS profiler

NCU在第二次search范围采集；profiling运行写入独立文件，不混入普通延迟统计。实际kernel包含cuBLAS中心打分、官方选择器、chunk索引、`interleaved_scan_kernel`和结果后处理。

原生扫描kernel：

- DRAM读取948.715229 **GB**，DRAM吞吐96.421949% peak。
- duration约1.349756 **s**，SM throughput约4.87%。
- FFMA thread count=237,840,744,400，即475.6814888 GFLOP有效距离工作，与此前有效工作量一致。

原始CSV采用自动单位：读取是Gbyte、写入是Mbyte、duration是second；summary.json同时保存单位，不把这些数字误读成byte或毫秒。

这证明该版本/配置的原生路径在此负载上是访存受限，而不是自写算子导致的低TFLOP/s。约949 GB接近按query独立扫描候选的逻辑输入量；跨query按list聚合的路径改变了数据复用。这个结果不能推广成“cuVS所有算法慢”，也不能证明当前自定义GEMM已达实现极限。

## 对后续研究的约束

1. 区分官方原生检索、官方组件组成的兼容路径与自定义算子；不以固定自定义分块/布局限制官方库。
2. 当前更强的可用组件组合是原grouped GEMM + 官方整list top-k；此前自定义选择器收益不能作为相对强已有组合的新颖性。
3. 仍需在原生/官方组件路径上验证剩余瓶颈；本轮没有证明grouped GEMM的约33 ms不可优化，也没有覆盖所有cuVS版本、Faiss GPU或最新批量IVF方案。
4. 使用端到端延迟、召回、资源和实际流量判断优化价值。TFLOP/s是诊断指标，不能单独设为研究目标。

官方接口说明：[cuVS IVF-Flat C++ API](https://docs.nvidia.com/cuvs/api-reference/cpp-api-neighbors-ivf-flat)。实际实验以已安装26.02头文件和预编译libcuvs为准，不把在线最新文档等同于已安装版本。

## 工件

- native.cu / run_native.py：同逻辑索引的原生库桥接和全量导入核验。
- index_audit.json / native_results.json / native_answers.npy：导入审计、普通计时和最终结果。
- run_grouped.py / grouped_results.json：官方整list top-k配对对照。
- native_profile.ncu-rep / native_raw.csv：可用Nsight Compute GUI查看的原生硬件证据。
- native_results_profile.json：单独保留的profiling慢计时，不能用于端到端收益。
- summary.json / source_hashes.txt：统计、单位和代码/库哈希。

远程运行：

```sh
cd /home/kec23008/hbf-native-cuvs-2026-11-20
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8 /home/kec23008/miniconda3/envs/gpu-anns/bin/python run_native.py
```

此前accepted文件和动态库保持不变，保留历史实验可复现性；不把本报告中的更强比较路径误写成已部署替换。
