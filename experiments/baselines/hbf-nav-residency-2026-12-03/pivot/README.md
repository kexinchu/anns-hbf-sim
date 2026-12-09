# 原生 GustANN pivot 入口基线准备

本目录仅准备原生 GustANN 的 sampled-pivot 入口对照。所有采样、Vamana 构建、文件审计在 cloudsys02 CPU 执行；本目录没有启动 GPU、没有产生搜索召回或端到端性能结果。

远程目录：`/home/kec23008/hbf-nav-residency-2026-12-03/pivot`。

## 核实的作者方法和格式

原作者源码位于 `/home/kec23008/hbf-diskann-2026-11-23/gustann`，revision `a4dd6296c360b487425609402fe19d488472d9d3`。`scripts/gen_pivot_graph.sh` 使用 `bin/gen_small_file.cpp`，随后调用 DiskANN 内存 Vamana builder，`R=32, Lbuild=50`。

- 作者 sampler 的 `std::mt19937(114514)` 随机打乱所有原始 ID，无放回取样，然后按原 ID 排序。直接编译原始源码，未自行实现另一个采样器。
- 当前可运行的 builder 是 `/home/kec23008/bc-native-closedloop-20261123/aisaq/build/apps/build_memory_index`。该 checkout 源修订为 `32881764fad3d2a56b337f17d26cbdd2dca4b554`；使用标准 DiskANN `MEMORY` graph/data、非动态、无标签、full-precision 构建路径。不是 AiSAQ 的 disk/PQ 构建路径，也不宣称与作者使用的旧版 DiskANN 二进制完全相同。
- 原 `/home/kec23008/DiskANN/build/tests/build_memory_index` 缺少 `libomp.so.5` 等运行时库，未用于本次构建。
- `nav_index`：标准 DiskANN 内存图，24-byte header `<uint64 bytes, uint32 max_degree, uint32 start, uint64 frozen_points>`；随后每节点 `uint32 degree` 与该数量的邻居 ID。
- `nav_index.data`：`uint32 N,D` 的 fbin header，随后逐行 float32 向量。
- `map.txt`：每行一个原数据 ID，将 pivot-local ID 映射回主图 ID。
- `nav_index.tags` 按作者额外工具生成，格式为 N×1 int32 bin。当前 native loader 不读取此文件。

数据为 LAION10M 的 `base.10M.fbin`，实际 N=10,004,480、D=512、原始 L2，不做归一化。准备 10K 与 100K 两个样本规模，不使用 query。全任务新 split 为训练 `[0,4096)`、校准 `[4096,4608)`、测试 `[4608,8704)`；不能与旧结果的 split 混用。

## 真实原生语义

`BC_NAV_PREFIX=<pivot目录>` 触发 `nav_graph.cu` 加载上述三个文件。`hyd_task_runner.cu` 仅在 query 初始化调用 `get_entry_kernel`，随后将 local ID 经 `mapping` 翻译成原图 ID，主图搜索继续走普通 native 路径。

当前编译分支 `impl/nav.cuh` 的 retained candidates **固定 L=4**、每节点最多检查 **前 28 条边**。虽然 caller 传入 `init_ef=min(search_L,5)`，该参数在此分支不使用。构建 R32 不代表入口核利用全部 32 条边。输出是 **一个入口**，不是多个候选填池，不是查询过程中持续运行的精简导航图，更不是 LAANN 的完整机制。

D512 超过入口核 shared query buffer 的 384 维界限，该核从 global memory 读取 query。入口 kernel 复用 request/neighbor 缓冲，没有额外独立的 query-global cudaMalloc；GPU 实测仍须计入入口执行和总体 workspace。

## 预算

loader 永久分配的 GPU payload 为 `samples * (512*4 + max_degree*4)`。R32 时，10K 为 21,760,000 B，100K 为 217,600,000 B；应从同一显存预算中扣除后再分配页缓存/邻接缓存，不能免费加在基线上。

loader 还保留同样大小的 CPU data/graph 副本和 `samples*4` B 的 CPU mapping（不含标准库对象开销）。实际 GPU allocator/context 增量必须由父实验的 ledger 验证，不能把这个静态字节公式当实测 peak。

## 执行和审计

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 10 /home/kec23008/miniconda3/envs/gpu-anns/bin/python prepare_pivot.py
```

脚本仅允许在 cloudsys02 执行；最多 8 个低优先级 CPU worker。若输出索引已存在，会拒绝覆盖。

`metadata.json` 检查：所有 map ID 唯一/有序/在界内；采样向量、原 base 对应行和 `nav_index.data` 逐样本 bit 一致；全部图邻居范围/度数、文件长度、frozen=0；入口在完整 R32 图和原生前28边图的可达数量。未对作者图进行连接修补。可达性不完整必须披露，并以独立校准召回决定是否保留配置。

`preparation_manifest.json` 保存源文件/工具/样本/索引 hashes、精确命令、CPU 构建耗时与状态。`source_evidence/` 保存实际读取的作者 loader/kernel 与 builder 源码片段文件。GPU integration 仍需父 agent 在空闲 GPU 上验证。

100K 作者 sampler 曾被随机文件读取阻塞；额外顺序预读 `base.10M.fbin` 到 CPU page cache，原 sampler 原进程继续执行，未更改 sample ID 或输出。命令是 `nice -n 10 dd if=<base> of=/dev/null bs=16M status=progress`，记录 `base_prefault.log`。该成本属于离线准备，不是服务性能。
