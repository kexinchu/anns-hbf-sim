# 同代码跨卡复测与 A6000 FP8 归因

所有实验与统计在 kexin-server / cloudsys02 执行。按用户最新要求，只对 A6000 使用 profiler。

## 对照合同

B=64，K=16384，D=96；256 threads/block，每线程一个候选，AoS 候选布局，query 留 shared memory；FP32 subtraction + FMA。CPU NumPy RandomState 固定种子 20261119 生成同一输入。两端 benchmark 源码、生成 CUDA 核、FP32/BF16/FP8 候选与 query 全量 SHA256 均一致。每格式预热 10 次，3 轮轮换顺序，每轮 CUDA event 计时 30 次。数据编码与分配不计入核时间。

这保证同源码、同输入、同工作量；不等于完全相同软件环境或固定频率：两端 CuPy 分别 14.2.0 / 14.0.1，CUDA runtime 都是 12.9，驱动不同。未锁频。GPU 启动前无其它 compute context。不能把所有跨卡差异仅归因于芯片架构。

## 独立于 profiler 的计时

| 格式 | RTX 4060 Laptop ms | RTX A6000 ms |
|---|---:|---:|
| FP32 | 1.765708 | 1.403638 |
| BF16 | 1.066382 | 0.413286 |
| FP8 E4M3 | 0.521147 | 0.901203 |

A6000 默认 FP8 比 BF16 慢约 2.18 倍。4060 上顺序相反。不能把截图的旧数值与本轮结果混用。

## A6000 profiler

Nsight Compute 对 3 个核各执行 15-pass replay；计时不同于上表，不能用 profiler 时间替换正常运行时间。另采集 LUT 核。

| 指标 | BF16 | 默认 FP8 | FP8 LUT |
|---|---:|---:|---:|
| 动态 warp 指令数 | 14,340,096 | 99,022,202 | 17,694,720 |
| 每条指令平均 active threads | 32 | 23.95 | 32 |
| L1/TEX 吞吐占比（active） | 99.18% | 31.87% | 98.32% |
| DRAM 总吞吐 GB/s | 496.08 | 381.62 | 355.04 |
| SM 吞吐占比 | 12.95% | 22.64% | 40.61% |

BF16 和默认 FP8 均执行 3,145,728 条 warp FP32 FMA 和 3,145,728 条非融合 FP32 指令。主要距离运算没有减少或增多；默认 FP8 增加的是解码及相关控制、依赖成本。SM 吞吐不是 FP32 FLOP 利用率。

BF16 已接近 L1/TEX 路径吞吐上限，DRAM 约 68% 峰值，不能简单称为 DRAM 带宽完全饱和。默认 FP8 的 long-scoreboard stall 占平均发射间隔约 66.9%，同时出现较低 active-thread 数；这意味着解码/控制与访存依赖共同影响指令调度，并非纯粹算术吞吐瓶颈。原 AoS 映射中，同一 warp 每个维度访问的候选地址是跨步分布，也不等于理想连续扫描。

CUDA FP8 实现对 SM89 及以上提供原生 FP8→half 转换路径；SM86 的 A6000 使用软件 E4M3 解释、特殊值/非规格化数处理。此路径差异与计数器相符，但不依赖这一源码解释单独作因果结论。

## 保持数值语义的消融

仅把默认 FP8 解码换成 256 项 shared-memory 浮点查表。保持同一 FP8 字节、候选布局、FP32 query、距离算术与输出。全部 1,048,576 个输出与默认 FP8 逐值完全相等。

同一消融运行、轮换顺序、3×30 次：默认 FP8 **0.902030 ms**；LUT **0.236146 ms**。改善约 **3.82× / 73.8%**，并反超原 BF16。LUT 表生成在计时外，每 block 把表装入 shared memory 的开销在计时内。GPU-only 计时，不包括编码、数据传输或 ANNS 选择。

这证伪了“FP8 本身在 A6000 上必然更慢”：默认通用转换路径才是本实现的重要可消除成本。查表也改变调度和 shared-memory 访问，因此 0.666 ms 差值是整个解码机制替换的净收益，**不是可直接相加的纯转换时间**。不能把转换、访存和 FP32 计算各填一个毫秒数后相加；它们在 GPU 上重叠且相互影响。

## 工件

- `benchmark.py`：两机相同的基准源码。
- `ablation.py`：A6000 数值等价解码消融。
- `a6000/summary.json`：远程哈希核验、正常计时、带单位 profiler 汇总。
- `a6000/profile.ncu-rep`、`a6000/profile-lut.ncu-rep`：完整 profiler 原始报告。
- `a6000/profile-details.txt`、`a6000/profile-lut-details.txt`：可直接阅读的指标和诊断。
- `a6000/result.json`、`kexin/result.json`：原始 3 轮计时、全量输入哈希、环境及精度检查。

这些是随机数据距离微基准，不是 DEEP 数据召回或 HBF/ANNS 端到端收益。当前不对 4060 做 profiler 归因。
