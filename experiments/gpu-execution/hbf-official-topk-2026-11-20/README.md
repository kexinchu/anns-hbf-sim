# A6000 GPU top-k 强基线对照：之前的收益是否来自弱基线？

结论：**固定 1024 分块时，自定义缓存 top-k 有真实的局部优势；允许官方实现选择更合适的粒度后，端到端优势消失。先前约 11% 的加速不能作为相对强已有方法的收益或新颖性证据。** 本轮采用 cuVS distributed 队列对整个 list 选择作为更强的后续基线。

全部构建、GPU 实验和统计于 2026-11-20 在 cloudsys02 物理 GPU 1（RTX A6000）远程完成。固定 B=2048、D=200、Text2Image10M、同一 IVF4096 索引、nprobe=256、同一独立测试查询、同一 FP32 GEMM 与候选集，TF32 关闭。内存预算仍为 32 GiB，没有增大候选数或降低召回。

## 比较了什么

1. 原自定义反复扫描选择器，以及上一轮的寄存器缓存选择器。
2. **Faiss v1.16.0 WarpSelect**：官方源码 commit `6ccfd5f9be2283ebc037564bb45c6ba63b71e96a`。直接实例化官方 `WarpSelect`，不改内部比较、队列或归约算法；适配 ragged list 寻址与最终 ID 映射。测试 warp queue 32、thread queue 2/4。
3. **cuVS/RAFT 26.02.00 device primitives**：filtered、distributed、immediate 队列，capacity 16/32，以及合法的 distributed block-wide 路径。按官方 kernel 的整数键变换比较浮点分数。直接接现有布局，不加全量分数打包。
4. **cuVS 26.02.00 公共 select_k API**：实测全部 9 个枚举分支，包含 Auto、三种 radix、warp Auto、immediate、filtered、distributed、distributed shared-memory。公共 API 需要稠密矩阵，额外打包和 ID 映射单独计时，不能把这一路的慢结果当成对 cuVS 最强实现的否定。

所有直接适配实现测试 512、1024、2048 和整个 list 四种选择粒度。每种配置 warmup 后测 3 次，冻结各家的最优配置，再交替正反顺序测 12 轮。保留固定 1024 的对照，分清算法替换和选择粒度两项因素。

这是明确版本和参数范围内的强基线实验，不声称覆盖所有 GPU top-k 文献或所有 cuVS 版本。参数只按性能选取，没有利用召回标签；同一 workload 上计时调优也不能证明未见 shape 的泛化。

官方来源：

- [Faiss WarpSelect 源码](https://github.com/facebookresearch/faiss/blob/v1.16.0/faiss/gpu/utils/Select.cuh)
- [Faiss 默认 k≤32 的队列配置](https://github.com/facebookresearch/faiss/blob/v1.16.0/faiss/gpu/utils/warpselect/WarpSelectFloat32.cu)
- [cuVS K-selection API](https://docs.nvidia.com/cuvs/user-guide/api-guides/other-ap-is/k-selection)

本机 cuVS 的 select_k 委托 RAFT selection 实现；实际编译使用的已安装 RAFT headers 包为 `26.02.00-cuda12_260204_c212ab9b`。源文件哈希保留在 source_hashes.txt。

## 最终直接适配结果

单位为 ms；12 次配对运行均值。选择时间是 endpoint 内 CUDA event 阶段时间，完整时间从 CPU 查询输入到 CPU top10 输出；包含路由、分组、打包查询、GEMM、选择和返回结果。索引驻留 GPU，不包含 HBF、embedding、排队或索引构建。

|实现|选择粒度|局部选择|最终合并|选择＋合并|完整 endpoint|有效 TFLOP/s|
|---|---|---:|---:|---:|---:|---:|
|旧自定义|1024|16.310|1.806|18.116|55.548|8.563|
|新自定义缓存|1024|10.397|1.817|12.215|49.567|9.597|
|Faiss WarpSelect，thread queue 2|1024|16.292|1.812|18.104|55.608|8.554|
|cuVS filtered，capacity 16|1024|12.752|1.808|14.560|52.038|9.141|
|Faiss WarpSelect，thread queue 2|整个 list|10.516|0.652|11.168|49.009|9.706|
|**cuVS distributed，capacity 32**|**整个 list**|**10.312**|**0.654**|**10.966**|**48.425**|**9.823**|

相对新自定义版本，cuVS 端到端节省 1.142 ms，约 2.3%，配对近似 95% 区间 [0.464, 1.820] ms。Faiss 节省 0.558 ms，区间 [-0.090, 1.206] ms，本轮不能认为它稳定显著更快。区间只描述固定查询批次的重复测量，不代表查询总体置信区间。

所有表中方案 recall@10 **0.993798828125**，相对同一参考 top10 集合一致率 **100%**。候选和距离计算没有变化。直接适配器另通过 **336 组**随机分数/平局、不同尾长、partial query group 和不同分块长度检查；平局按有效分数和 ID 对应关系判断，不强加库未保证的统一平局顺序。

## 为什么原收益消失了

固定 1024 分块时，新自定义的局部选择确实比 Faiss、cuVS 更快。这不是虚假的计时结果。

但每个 query 的同一 list 候选不必被切成多个 1024 块。官方队列直接扫描整个 list，也保持精确 top10；这样每个 query-list 只输出一份 top10。中间结果从 **171,019,080 bytes 降为 62,914,560 bytes**，最终合并从约 1.82 ms 降至 0.65 ms，局部选择也约 10.3 ms。

这属于标准精确 top-k 的合法粒度选择，不是改变 ANN 搜索候选或召回约束。局部 top-k 的并集包含全局 top-k（平局可任选同分元素）；本轮还逐查询核验最终集合与参考完全一致。

因此，原来的比较存在“固定某种分块组织”的限制。自定义实现对这一组织的优化有工程价值，但当前没有相对强官方组合的端到端残余优势。后续应使用 cuVS 整 list 路径，而不是继续以旧反复扫描选择器为主要基线。

## 公共 cuVS API：单列适配税

另一组 10 轮配对实验中，自定义参考为 48.734 ms；cuVS 公共 Auto 为 76.847 ms，调优后最佳分支 distributed shared-memory 为 76.389 ms。

|阶段|最佳公共 API，ms|
|---|---:|
|GEMM|33.718|
|分数矩阵重新打包|16.131|
|select_k 本身|21.003|
|输出 ID 映射|1.298|
|最终合并|1.634|

公共 API 的慢结果不能说明 cuVS 算法普遍慢；本轮主结论采用前面的零全量打包 device primitive 版本。API 实验保留给希望直接调用库接口的工程路径，未将其冒充最强基线。

公共 API 测试的 9 个分支全部通过召回与参考集合检查。RMM scratch 统一设置 8 GiB 硬上限，CuPy pool 设 23 GiB 上限，留出其他 CUDA/Faiss 开销；实测 pool reserved 19,376,433,152 bytes，RMM 累计峰值 114,012,720 bytes，显著低于总预算。该 scratch 数字是整次进程的累计高水位，不是每个算法或自定义调用各自的分配量。

主对照的 live bytes 为：自定义 13,476,601,856，整 list 官方实现 13,366,530,560。官方实现用了更少内存，没有通过额外索引副本获利。

## 剩余优化空间

最强实测路径的 GEMM **34.742 ms，占 endpoint 约 72%**；选择与合并 **10.966 ms，约 23%**。GEMM 没有因替换选择器而加速，剩余主要问题仍是 GEMM 执行效率。

获胜 cuVS 整 list kernel 的 NCU 独立重放为 10.54 ms：47 registers/thread、DRAM 467.59 GB/s（64.14%）、SM compute throughput 64.68%，每 scheduler 平均 9.55 个 active warp，但仅 1.17 个 eligible warp。它比此前自定义选择器的 ALU-heavy 状态更均衡；不能再把剩余选择时间主要解释为旧版重复比较。42.04% 周期无 eligible warp 是后续可检查的调度/依赖现象，尚未采集足够 stall 分类来确定具体原因。NCU 的自动潜在加速提示不是实测收益。

一个固定其余成本的反事实：即使把选择和合并完全消除，48.425 ms 也仅降到约 37.459 ms，有效吞吐约 12.70 TFLOP/s。这是减法上界，不是可实现收益；融合可能增加寄存器压力，不能当作选择免费。此前简单 shape 分桶、直接写回、强制压寄存器的负结果继续有效。

当前没有证据支持“自定义 top-k 比强已有实现快”的设计主张，也没有真实 HBF 读取证据。后续有价值的实验应在这条官方整 list 基线上，验证 GEMM 的实际算术/访存/调度瓶颈，或测试不会反过来拖慢 GEMM 的选择融合。

## 复现与工件

- `results.json`、`tuning.json`、`summary.json`：直接适配逐轮数据与汇总。
- `api_results.json`、`api_tuning.json`：公共 API 数据，打包成本单独记录。
- `adapter_checks.json`：336 组通过的适配检查。
- `select_direct.cu`：仅地址适配与官方 device primitive 调用。
- `cuvs_api.cu`、`pack.cu`：公共 API 与有内存上限的桥接。
- `accepted.py`：本轮更强基线入口，固定原 GEMM，cuVS distributed 整 list top10。
- `cuvs_whole.ncu-rep`、`cuvs_whole-details.txt`：获胜官方选择核心的独立计数器采集（不用于代替 endpoint 时间）。

远程目录 `/home/kec23008/hbf-official-topk-2026-11-20`；从 `/home/kec23008/hbf-cutlass-2026-11-19` 执行，使用 `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`，环境为 `CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8`。

第一次尝试的 distributed capacity16 子 warp 行映射违反了整 warp 共享缓冲语义，校验失败；已换成官方 block-wide API，重新完成全部调优和配对测量。失败日志与初版 float-key tuning 单独归档，不混入正式结果。Faiss 源码保留在远程 faiss-src；本地交付不复制整个第三方仓库。
