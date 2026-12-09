# FP16 / Tensor Core 底层实测，2026-12-07

这次完成了实际 CUDA kernel、Nsight Compute 硬件计数器和 Nsight Systems 时间线测量。结果支持：当前小候选批次受访存等待、工作粒度和数据整理影响，远未达到整卡带宽或 Tensor Core 吞吐上限；不能用 Tensor Core 峰值替换评分成本，也不能由这些测量推出 HBF query 加速比例。

## 实测范围与公平性

- cloudsys02，GPU 0，RTX A6000 / sm86 / 84 SM。GPU 1 有其他任务，未在其上运行；每组检查 GPU 0 compute PID，最终已无本实验 GPU 进程。未改全局驱动、时钟、功率或其他任务。
- 普通用户 NCU 被计数器权限阻挡。本次用账户已具备的 sudo 权限，仅提升 profiler 进程，获得真实计数器；无须修改驱动选项。NCU 2024.1.1，`--clock-control none`，kernel replay，`--cache-control all`；主要 section 每 kernel 14 passes，stall 专项 4 passes。
- 这是 A6000 的 **GDDR6 VRAM**，不是 HBM/HBF。HBF 读延迟、MMU 代价没有被这次物理硬件实测覆盖。[NVIDIA 规格](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf)
- 10M 图、200D inner product、degree64。保持原来每页3节点、4KiB、每节点1056字节槽位；FP16向量400B置于原槽位，未利用空位增加节点数。评分 kernel 不读取 neighbors，因此不能把 VRAM 字节量解释为完整 HBF 页传输量。
- 微测实际样本：B 的保留查询0（query index1142），真实 wave 的前96个候选；工作集4573页 / 13719节点 / 每精度18,731,008字节。4096候选来自相同工作集的连续行，是扩展规模控制，**不是实际单轮96候选扩大后的同局部性对照**。
- 动态搜索 A / A-cache / B / C 各8个保留查询，固定各自已有 L 和 width16、32页评分分组、64MiB活动页预算。所有方案使用相同控制器；FP16、Tensor不强制沿FP32路径，也不局限于旧trace的驻留节点。
- 动态正确性驱动器 CPU 导航、按需将页装入GPU、评分后取回分数。本次没有实现完整 GPU-resident 导航、真实HBF或 coupled/split 队列，因此其 wall time **不能代表目标系统延迟**。FP32/FP16对照缓冲同时分配用于验证，但每次搜索只使用对应精度的64MiB，未借用另一缓冲作缓存。

## 真正执行的低精度路径

`fp16` 是 FP16 输入转FP32的普通SIMT对照，不属于 Tensor Core 加速。
`tensor_fused` / `tensor_staged` / `tensor_coop` / `tensor_packed` 均采用 WMMA FP16乘法、FP32累加。生成 SASS 与 HMMA 硬件计数均确认真实 Tensor Core 执行：96候选156条HMMA，4096候选6656条HMMA。

`tensor_fused` 每warp反复装16列小块；`tensor_staged` 每warp先装整块；最终 `tensor_coop` 用256线程协作装16行到共享内存，再由一个warp执行矩阵乘法，减少逐小块访存/同步。`tensor_packed` 要先执行独立 pack，报告包含这一步的组合时间。

单query矩阵原本是 N×200 乘200×1。当前 WMMA 以16列复制query，K补到208，只保留输出第0列；96和4096均整除16，因此有效数学工作占执行矩阵工作的200/(208×16)≈6.01%。没有把16个重复输出计作16个query。这是当前实现的结构性浪费，**不是所有Tensor实现的下界**。

## 底层计数器

下表来自冷缓存控制的 NCU，时间是 profiler kernel duration，不能与其他运行的 event 时间混算。

|96候选|kernel μs|DRAM读 KB（十进制）|DRAM总流量 GB/s|L1 hit|L2 hit|achieved occupancy|
|---|---:|---:|---:|---:|---:|---:|
|FP32 SIMT|3.264|81.920|25.29|39.79%|42.80%|8.22%|
|FP16 SIMT|3.104|45.184|14.76|40.42%|45.63%|8.20%|
|FP16 Tensor 初版融合|27.712|52.736|1.91|62.70%|98.83%|6.29%|
|FP16 Tensor 协作装载|7.008|55.040|7.95|34.73%|86.61%|13.54%|
|pack|2.784|43.904|15.86|36.78%|85.86%|16.27%|
|已pack的Tensor乘法|4.672|53.376|11.48|68.06%|37.74%|6.48%|

主要解释：

1. **小批次没有打满DRAM。** FP32/FP16带宽占当次NCU参考峰值约3.54%/2.04%；把读取字节减近一半，并未让小kernel时间减半。96候选SIMT只有24CTA，Tensor原版2CTA，协作版6CTA，都不足以覆盖84SM；协作版实测occupancy更高仍不能抵消整理成本。
2. **访存依赖确实存在。** 独立stall采样中，FP32 / FP16 / Tensor协作版的long-scoreboard占活跃warp周期约56.43% / 57.39% / 70.74%；eligible warps平均只有0.030 / 0.036 / 0.072每scheduler活跃周期。它们支持访存等待与缺少可运行工作，不能据此断言是TLB miss。
3. **缓存命中率不是速度排序。** 最慢Tensor初版L2命中率98.83%，但仍27.7μs。聚合hit rate混合query、IDs、向量等访问，包含kernel内部重用，不能当成向量首次读取命中率。重复读、地址生成、整理及13个K tile的依赖仍有成本。
4. **Tensor指令存在，但整卡Tensor利用很低。** 协作版96候选，按active-cycle归一的Tensor比例1.08%；按整卡elapsed归一只有0.0616%。两者分母不同，不得混用。4096控制中elapsed比例2.18%，仍未饱和。
5. **规模控制显示FP16的带宽收益。** 4096候选FP32：8.224μs、439.3GB/s、DRAM读3.298MB；FP16：6.496μs、274.3GB/s、读1.725MB。Tensor协作版8.640μs、207.5GB/s。这个规模已有更明显的字节削减收益，但不能把它外推成真实单query整体收益。
6. **MMU/TLB未测到。** 该设备当前可枚举指标未提供专用TLB/MMU/page-walk计数器。本实验用普通device allocation，不是Unified Memory迁移测试；无page fault记录不等于无地址翻译代价。本报告不声称MMU是或不是瓶颈。

完整单位、寄存器数、shared memory、stall等见 `cold_v2.csv`、`coop.csv`、`stalls.csv`。NCU跨pass与不同profile的比例有测量扰动，尤其小kernel；不能把各stall比例或pipeline活跃周期简单相加减成延迟分解。

## 独立计时与实际搜索时间线

`timing.json`：无NCU运行；CUDA Graph里用显式external event记录同一边界，31次中位数。32MiB eviction在start事件之前，非评分成本；动态时钟未锁定，所以warm/cold差值不是纯缓存惩罚。

|96候选，eviction-conditioned|GPU event μs|
|---|---:|
|FP16 SIMT|4.10|
|Tensor初版融合|29.70|
|Tensor整块单warp装载|16.38|
|Tensor协作装载融合|8.19|
|pack + Tensor完整组合|7.17|

协作装载较初版约缩短72.4%，说明初版包含很大的实现成本；但没有超过SIMT对照，不能宣称Tensor方案已经最优。组合时间直接测量，未用两个独立profile时间相加。

第一次host-record event计时混入CPU提交间隙，保存在 `timing_invalid_hostgap.json`，不用于结论。随后普通capture event不能用于elapsed时间，报错保存在`probe.log`；最终改为`cudaEventRecordWithFlags(..., cudaEventRecordExternal)`，通过66项数值检查。

Nsight Systems测得每query评分kernel总时间（8查询平均，不含CPU控制/拷贝）：

|方案|FP32 SIMT ms|FP16 SIMT ms|Tensor整块单warp ms|Tensor协作装载 ms|
|---|---:|---:|---:|---:|
|A|0.601|0.601|3.632|1.389|
|A-cache|0.529|0.527|3.445|1.260|
|B|0.377|0.379|2.499|0.909|
|C|0.362|0.363|2.406|0.875|

本次驱动器每query约167–278次小评分kernel，每次SIMT中位数约2.17μs、协作Tensor约5.09–5.26μs。CPU导航、内存准备、API调用和逐批同步造成很长的GPU空档：NVTX范围内超过95%的时间没有kernel或memcpy活动。`timeline_analysis.json`用kernel与memcpy区间并集计算busy，不重复累加重叠。

这个空档首先说明**本次验证驱动器不适合测目标系统的query latency**，不能据此宣称原生GPU搜索本身CPU-bound。Tensor协作版是后续单独profile pass，wall time还有运行顺序/主机状态影响，不能把wall差当优化收益。要比较下一轮请求发出时间及coupled/split，必须在原生常驻控制/队列路径补齐之后再测。

## 正确性与召回

- 66项评分检查覆盖n=1,3,15,16,17,63,64,65,96,193,4096，含尾块与不完整warp矩阵。FP16结果对FP16输入的FP64参考通过浮点误差界；Tensor协作版相对原FP32输入参考的最大绝对差约8.25e-5。该gate是有限形状/真实数据检查，不是所有输入的数值证明。
- 32个FP32动态搜索全部与已有trace的答案相同。
- A/A-cache/B/C各8查询的平均recall均为：FP32 **98.75%**；FP16 SIMT、Tensor staged、Tensor coop **97.5%**。
- 三种FP16实现在全部32个query×mode上路径与答案完全相同，可在这个有限样本上做同召回、同搜索工作比较。相对FP32，仅28/32的最终答案顺序相同，4/32完整路径相同。
- 页数：A/Ac平均7432.125不变；B从5395降为5394.75；C5173.5不变。轮次A/Ac18、B11.875、C10.625均不变。FP16没有在这里消除搜索依赖轮次。
- 因此**尚未通过FP32↔FP16同召回率门槛**，不能报相对FP32的同召回query加速。8个独立query也不足以代表测试总体；4种布局不是32个独立query。

## 基于证据的后续实现顺序

1. 将就绪候选、visited、评分缓存、top-L维护和下一轮issue放到设备常驻路径；保留用户要求的单query、相同页/队列预算。先用时间线验证减少launch/CPU同步间隙，而非只看SM占用率。
2. 保留FP16 Tensor路径，优先把FP16转化/矩阵布局整理融合到页到达后的唯一消费阶段，避免每次评分重新gather-pack。已经评分的节点不得为凑矩阵重复计算；ready批次只在依赖允许的范围内合并，不能等待未来候选延后关键请求。
3. 比较更窄的MMA输出tile、warp/CTA粒度和异步共享内存装载。当前16列复制损耗大；这些属于待实现候选，尚无收益数据。预先保存连续FP16 tile也可以减少pack，但必须计入存储、页组织和构建代价，不能视作免费预处理。
4. 精度先独立过门槛：检查top-k边界margin，探索小集合高精度校正；若需FP32原向量或额外HBF读，完整计入预算与延迟。只增L不一定能修复FP16最终排序误差。
5. 再将真实kernel曲线接回依赖模拟器；HBF、未实测MMU以及仍未校准的队列部分继续标为条件模拟。已有26.25%或split残余不是性能上限，也不能由本次kernel微测重算成新的整体加速数。

证据：`kernels.cu`、`probe.py`、`search_check.py`、`search_coop.py`、`analyze.py`、各JSON/CSV；完整原始 `.ncu-rep` / `.nsys-rep` / SQLite / 失败记录 / SASS在`evidence.tgz`。没有修改旧实验目录。

Profiler权限与计数器解释：[NVIDIA scoped sudo说明](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute)、[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)。
