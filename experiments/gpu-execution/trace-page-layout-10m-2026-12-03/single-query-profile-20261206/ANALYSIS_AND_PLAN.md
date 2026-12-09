# 单 query GPU：profiler 证据与优化计划

日期：2026-12-06。目标是缩短同召回率、同资源预算下的查询时间，不以提高SM占用率、执行更多浮点操作或Tensor Core指令数本身为目标。本轮未更改搜索算法、未实现Tensor Core版本、未重跑大规模ANNS性能比较。

## 已有结果与本轮证据

最新依据是latency-v2，不再只看v1：v2已经加入A-cache，比较warp/thread评分和bitonic/CUB，并测试width4/16、页批次上限8/32。v2的C/A-cache约26.97%、C/B约9.09%仍是8查询条件模拟，不是原生GPU搜索实测。当前缺口不再是“尚未做A-cache”，而是完整动态GPU搜索、真实缓存/显存路径、fusion/persistent、partial top-L与Tensor Core。

本轮只用当时无其他计算进程的GPU0；GPU1上的进程不动。复用v2源码，sm86、FP32、--fmad=false、128线程。合成输入、单个200D query、1056B记录stride、40MB随机地址的距离状态；不是完整图搜索。10种评分/排序形状数值检查通过。Nsight Systems记录kernel启动形状、资源和时间线，非profiling单独运行提供CUDA Event阶段时间。GPU0与v2测量GPU1不同，不将本轮数值直接替换v2成本。

硬件查询：RTX A6000，84SM，L2=6MiB，可见全局内存约47.4GiB。VRAM容量是驱动可见值，不是可用带宽。不要把真实A6000显存与模拟器8GiB HBM预算混为一谈。

| 阶段 | n | 非profiling热Graph每次时间/us | Nsight记录grid×block | registers/thread |
|---|---:|---:|---|---:|
| warp评分 |24|1.760|6×128|24|
| warp评分 |96|1.882|24×128|24|
| warp评分 |512|2.528|128×128|24|
| warp评分 |4096|3.648|1024×128|24|
| bitonic |128|7.804|1×128|17|
| CUB radix |128|8.697|1×128|31|
| bitonic |512|33.272|1×128|17|
| CUB radix |512|10.976|1×128|40|
| bitonic |1024|73.664|1×128|17|
| CUB radix |1024|15.008|1×128|56|

这些是固定128线程的阶段探针，不是v2各内核族/线程配置的最优值。编译/启动资源报告local memory=0；这不是硬件stall分析，也不证明后续融合没有spill。

96向量只暴露24个CTA，在单kernel独占场景下最多覆盖24/84个SM；这是启动规模上界，不是实测SM利用率。合并阶段只有一个CTA，增加其他SM不能自动使它更快。优先解决小任务固定开销、就绪工作量及选择算法，再讨论是否需要更大占用率。

Nsight Compute本轮仍报ERR_NVGPUCTRPERM，无kernel计数器报告。**没有L1/L2命中率、DRAM实测字节、long-scoreboard、achieved occupancy、Tensor pipe利用率。**没有修改驱动权限、频率或其他任务。旧PQ/IVF路径的profiler不作为本图搜索的替代证据。

探针另有eviction-conditioned单次启动数值，但它与warm32-kernel Graph的启动边界不同，不能用两者之差估算cache miss惩罚，不用于本文性能归因。64MiB填充也不是所有缓存均已冷却的计数器证明。

## 计算与存储的约束

单query评分为s=Xq：X为N×200，q为200×1。忽略query复用、ID和状态开销，每向量约400FLOP/800B，即有用算术强度约0.5FLOP/B。冷向量流通常受供数限制；很小形状还可能由启动、指令/归约、控制主导，不能仅凭算术强度确认当前瓶颈。缓存命中时必须分别看L1/L2供数，不能仍套显存峰值。

- Registers：保存部分和与复用的query片段；测试--fmad=true的FP32对照，验证舍入误差、候选排序、闭环recall。先不改为--use_fast_math，因为它会同时改变更多语义。循环展开/多累加器只有在未增加spill且端到端受益时保留。
- Shared memory/L1：query仅800B，可在CTA内复用；frontier/top-L局部状态优先放shared/register。跨kernel或跨SM不能假定L1命中。顺序一次性向量流是否绕过L1，需要对照，而不是默认结论。shared carveout与L1容量互相影响。
- L2：优先让热点状态和就绪帧具有可复用地址，避免全局状态clear/大临时输出造成污染。40MB状态分配超过6MiB不等于每次都miss：活跃地址数、cache line利用率、重用距离才决定工作集。测一次完整query和页流，不能只反复读固定数组。
- VRAM：页缓冲、完整图/向量后备和状态保留在设备侧；避免每轮D2H/H2D、重复分配。HBF页到达后在有限缓冲内直接评分，只有复用足以抵消整理成本时才增加SoA/packed tile。真实HBF/DMA进入缓存的行为尚未测量，不预设数据已在L2。

GPU局部缓存和软件页缓存不是同一层：HBF→设备页缓冲（VRAM）→硬件L2/L1或显式shared→寄存器。一个字节可能在多层有副本；不能把各层容量直接相加当成可容纳的数据集大小。

每页3条完整记录可考虑将向量区与邻接区分开、仍保持4KiB页面及容量约束，便于评分读取。先测直接AoS评分，再测页到达时一次整理；不能只给Tensor Core路径计矩阵乘、不计整理和转换。

## 单query就绪量与帧生命周期

现有模型32个帧都持有到GPU评分结束，每页3向量，因而来自新页的就绪工作最多96向量。不能只把评分批大小参数调大，就宣称在同样预算下获得数千个就绪向量。可分别测试：一向量一warp与一向量一CTA，让96向量在不同分工下启动24或96个CTA；后者会增加归约/同步代价，不预设更快。

还应检查帧生命周期的兼容优化：HBF页若已写入具有独立生命周期的query cache，I/O信用能否在写入完成后归还，而GPU消费使用另一个有界就绪队列？这可能在仍限制32个在途HBF读取的情况下积累更多合法就绪工作。必须计入就绪描述符和驻留页空间、保证读写所有权与可见性、禁止覆盖GPU仍使用的数据，并给A-demand/A-cache/B/C相同策略。它是待验证的执行优化，不是已经实现的结果；不得偷偷增加HBM预算或提前暴露未来依赖。

## Tensor Core：单query为何困难，什么条件才值得做

X[N,200]×q[200,1]的N列（GEMM输出列维）只有1。将q复制到8列只产生8份相同结果，不带来8倍有用工作。也不能把未来尚未到达的query或未确定的图邻居当作免费矩阵列。

仍可做单query MMA试验：候选分成tile，q占一个有效输出列，其他列mask/填充，输出后只保留有效列并进行局部选择。但必须将空列、K填充、转换、pack和归约的代价计入。不要为了Tensor Core盲目把200D补到256D；按实际指令/精度粒度选择维度，并测对齐收益与额外工作。

FP32数据存储不意味着TF32/FP16/BF16计算仍等价于原来的FP32乘法。维持原算法语义的FP32 SIMT作为主线；低精度Tensor Core作为单独分支，记录召回和候选变化。仅最后FP32 rerank不能恢复早期导航已剪掉的正确候选；如需要保持决策，需要在候选准入/停止阈值处有足够保守的验证与重算，并计入成本。

判定条件：

T_pack + T_convert + T_MMA + T_reduce/select + T_precision_recheck < T_best_SIMT_score/select

还必须不推迟下一次依赖读取、保持相同内存/页读取预算与质量。输入已是紧凑tile、候选数量足够、整理可被复用时更有机会；只有几页的单query不应默认走Tensor Core。多query共享候选能形成真正的多列GEMM，但它是另一种批量场景，不是单query方案。

## 单query实施顺序

1. **冻结功能与测量边界。**取真实独立query的逐轮页到达、候选数、L、缓存命中路径；覆盖容易/中等/困难query。首次评分、候选提交、下一轮请求发出、最终top10分别标记NVTX。第一轮只改执行实现，不改已有导航轮次屏障。真实HBF缺失时分开报告GPU驻留trace-replay和条件I/O，不把它叫硬件端到端。
2. **先做SIMT和选择优化。**评分测试8/16/32-lane每向量、128/256线程、FMA开关，依据实际形状选择。query片段复用、评分后局部top-L/过滤融合；不要为每个很小tile输出L个冗余候选。先保持全局逻辑ID去重与expanded/unexpanded语义，再让每个分片保留至少全局所需L个（或分片全部），在统一score/ID全序下再全局合并才有保留全局top-L的保证；不能擅自只留最终top10。visited及导航准入语义另行保持。
3. **设备侧闭环。**有限producer/consumer页帧；页就绪→评分→局部选择，达到原有轮次提交条件后更新frontier、生成下一轮需求；最终结果才回CPU。Graph/persistent两条实现比较，不假设persistent必胜。persistent worker数量受实际占用约束，并为生产者/必要后续kernel留运行资源，避免所有CTA等待无法被调度的生产者；消费完成前不复用页帧。
4. **自适应规模，但不无效堆工作。**小frontier允许只占少量SM；目标是更早产生下一步决策。大frontier再使用多CTA和分层选择。扩大beam/页候选属于算法变化，要重新过同召回率门槛，不能混作kernel优化。双缓冲与cp.async只在搬运/计算有足够重叠且复用有价值时启用。
5. **最后引入Tensor分支。**用相同候选tile比较cuBLAS/cuBLASLt参照、SIMT融合和MMA分支，记录有用配对比例、额外计算、转换及数值重算。没有稳定的query latency收益就保留SIMT。预算中同时计packed tile、候选缓存、精度验证buffer。

## Profiler验收矩阵

| 层次 | 必须采集 | 用于判断 |
|---|---|---|
| Nsight Systems | query NVTX、每轮提交/完成、kernel空隙、同步、H2D/D2H、Graph node timeline | 主机闭环、等待与实际重叠；不能把kernel总时长当query latency |
| Launch/Occupancy | grid、waves/SM、寄存器、shared、local/spill、eligible/active warps | 工作不够，还是资源限制；使用硬件计数器后才下实测occupancy结论 |
| L1/L2/DRAM | 请求/sector/字节、命中率、吞吐、stall；同一真实页流 | 合并访存、随机状态、cache污染及实际显存供数 |
| Tensor | SASS的MMA/HMMA、Tensor指令/pipe、有效输出占比、pack/recheck成本 | 确实使用Tensor Core且产生有用加速 |
| 正确性/端到端 | FP32参考、tie/尾页/重复节点、recall、query时间、workspace峰值 | 保持语义/质量，收益是否保留到完整query |

缓存实验应先匹配相同单次kernel/Graph边界，再比较温热与压力条件；固定种子和布局。NCU replay默认缓存处理会改变状态，需明确application/range/kernel replay与cache-control策略。profiler时间和非profiling时间分开。共享服务器不改全局时钟/驱动权限；计数器权限缺口保持pending。

## 下一轮建议的验收目标

不预设26%或任意收益目标。首先验证：减少GPU控制/评分/选择开销后，单query的“下一轮需求可发出时刻”和最终response是否提前，额外页内评分是否仍值得。四方法A-demand/A-cache/B/C都得到相同的kernel候选和调参预算。资源占用率只是解释指标，最短query时间与相同质量才是选择标准。

## 参考与工件

- latency-v2/REPORT.md、kernels.cu、gpu_calibrate.py：已有阶段校准与模型边界。
- baseline.json：非profiling单query合成阶段测量；launch_resources.json：Nsight Systems启动资源。
- single_query*.nsys-rep/.sqlite、nsys*.csv：原始时间线与汇总；ncu.log：硬件计数器权限失败。
- probe.py、kernels.cu、compiler.log：源码与编译资源；未实现/测试Tensor Core加速。
- https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html ：shared/L1、异步拷贝与架构差异。
- https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html ：GEMV算术强度、矩阵形状和Tensor效率。
- https://docs.nvidia.com/nsight-compute/ProfilingGuide/ ：replay、缓存控制和计数器解释。
