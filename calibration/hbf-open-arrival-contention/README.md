# 真实 IVF 与图前沿在两种 HBF 模型中的开环读争用

在 LAION 1M 的 q0 上拿到一轮已经生成的候选后，继续提高发令速度，两个模型的页响应尾部分开。IVF 的 256 页同时发出时，EventLab 和 FlashLab 的单页 P99 分别为 27.325 和 22.383 µs。图的第一轮有 128 页，两者分别为 12.113 和 9.224 µs。在 4,096 ns 的逐页发令间隔下，两轮的 P99 都为 3.062 和 3.121 µs。这个差异改变了对高并发时排队代价的估算。

| 每页发令间隔，ns | IVF 页 P99，EventLab / FlashLab，µs | 图第一轮页 P99，EventLab / FlashLab，µs |
|---:|---:|---:|
| 4,096 | 3.062 / 3.121 | 3.062 / 3.121 |
| 512 | 3.062 / 3.121 | 3.062 / 3.121 |
| 256 | 4.961 / 4.412 | 3.062 / 3.121 |
| 128 | 9.346 / 8.026 | 3.318 / 3.121 |
| 64 | 15.308 / 12.497 | 5.077 / 4.000 |
| 0，整轮同时就绪 | 27.325 / 22.383 | 12.113 / 9.224 |

**同批页的落点影响争用。** IVF 的 256 个不同页落入 62 个 bank，最热的 bank 有 10 个冷页。即使所有链路和计算都免费，单感测单元也要 10 × 2.72 = 27.20 µs 完成该 bank。两模型最后一个请求实际在 32.182 / 27.699 µs 返回，这批数据的有效读率为 32.58 / 37.86 GB/s。图的 128 个不同页分散到 63 个 bank，最热的一个只有 4 页，纯感测下界为 10.88 µs。末页实际在 13.462 / 11.281 µs 返回。有限批的读率包含首尾延迟。

**同一段等待在两种模型里由不同资源承担。** 本地模型的 bank 从感测开始占用到 4 KiB 数据完成核心链路传输，在选定设置下单次传输服务时间为 256 ns。真正发起的 256 次 IVF 突发读，其核心链路平均等候 568 ns。FlashLab 有分立的 subarray 感测和 media lane 传输预约，且有自己的命令、解码和传输队列。它报告这些请求每页平均 scheduler 等待 6.299 µs。两个数字对应不同队列，不能直接相减解释 4.942 µs 的 P99 差。这组实验也没有把差异全部归因于一个资源。[本地核心链路规则](../../scripts/prepare_eventlab.py) · [FlashLab 感测和介质 lane 实现](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/src/host/hbf_controller.cpp#L10036-L10085)

OCP v0.7 规定 host channel 连接彼此独立的 die 集；给出一个 host channel 对接两个 core die channel 的示例。具体内部连接和调度取决于产品。作为常规 NAND 的独立物理参照，Jung 等用 NANDFlashSim 区分 die/plane 的并行操作和共享 I/O 总线的占用，第 VIII-G 节讨论多个 die 交错引起的总线冲突。该文的 NAND 接口与本实验的 HBF 堆栈不同，器件绝对延迟仍无来自这篇研究的标定。[OCP §4.2，第 17 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=17) · [OCP Core die 示例，第 23 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=23) · [NANDFlashSim，第 12 页](https://camelab.org/uploads/Main/MJ-NFS-MSST12.pdf#page=12)

## 口径与复算

- 来源为已由 CUDA 搜索提取、按原始 ID 核验过实际数据页的 q0 [IVF 轨迹](../laion-hbf-page-cross-model/ivf/page-pairs.csv.gz)和[图轨迹](../laion-hbf-page-cross-model/graph-exact/page-pairs.csv.gz)。本次采用每个方法完整的首轮，分别为 256 / 128 页。这两个前沿内的页可同时就绪。按原有页顺序，令第 i 个请求在 i × 间隔时发出。到达时间由实验设置给定，直接提供给两边原生 API，后一个请求无需等待前一个完成。实测到的 P99 是一轮内不同**页请求**的经验分位数，不能用于估计线上查询 P99、24 轮图搜索的服务时间、开放请求流的稳定吞吐或任何 HBF 产品的额定规格。
- 几何均为两个 host channel、每通道两颗 die、每 die 十六个 bank/plane、每 bank 64 个块、每块 256 页。选用 grade 1 和 2.72 µs 感测。EventLab 使用真实 incremental HostDriver、Burst4096 初始化、4 KiB 全页传输，两个核心链路/通道，各 16 B/ns。两边保留各自器件队列，关闭维护，排除 GPU 与主机 HBM。FlashLab 跑 `HBF_PHYSICAL`。记录所有完成时刻并检查每个请求对应一个真实冷读，FlashLab 无地址映射查找，本地数据返回由写入时的内容标识校验。
- 先在各 (channel, die, bank) 内对行号做一对一压实，以免重复预编程未访问的行。零间隔档在两边**再次用完整原始物理地址**运行，按请求 ID 逐个核对所有完成时刻。EventLab 完全相同，FlashLab 误差小于 0.00001 ns。[实验代码](replay.py) · [本地开环驱动](eventlab_arrivals.cpp) · [全部队列和时延数值](result.json)
- 复算需要项目已有的 EventLab 构建、NumPy 和固定版本 `8ab183cc511770649c084eb58b048aabfc60afbc` 的 FlashLab 源码及其 `build/hbfsim`。JSON 包含源码、输入轨迹及两个模拟器构建的 SHA-256。以下命令的触发计算都是 CPU 上的仿真。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/hbf-open-arrival-contention/replay.py \
  build/hbf-ftl-audit/release-build "$FLASHLAB_SRC" /tmp/hbf-contention.json --jobs 3
```

## 分开检验 bank 占用与链路带宽

将同样两轮、同一页序的到达时刻固定，分别修改本地 bank 释放时刻、本地每条核心链路的带宽，以及 FlashLab 的传输资源。下表是页响应 P99，单位 µs。提前释放时，本地在 NAND 感测完成后允许同 bank 处理下一个冷页，两个缓存槽继续受限。已感测、尚在传输的同页 64 B 片段在临时驱动中合并等待，数据仍在 4 KiB 链路传输完成后发布。所有物理页均恰好执行一次感测，每个返回片段也经过内容校验。两种释放时刻在单请求工况下逐个完成时刻完全相同，在理想核心链路下各到达工况也逐个完全相同。[原生驱动实验](bank_release_ab.py) · [36 次本地实验](bank-release.json)

| 到达工况 | 原生 16 B/ns | 提前释放 16 B/ns | 原生 32 B/ns | 提前释放 32 B/ns | 理想核心链路 | FlashLab 原配置 |
|---|---:|---:|---:|---:|---:|---:|
| 两前沿，间隔 4,096 ns | 3.062 | 3.062 | 2.934 | 2.934 | 2.806 | 3.121 |
| IVF，间隔 64 ns | 15.308 | 15.187 | 13.043 | 13.043 | 12.182 | 12.497 |
| IVF，零间隔 | 27.325 | 27.555 | 24.074 | 24.183 | 22.222 | 22.383 |
| 图第一轮，间隔 64 ns | 5.077 | 5.029 | 4.046 | 4.046 | 3.687 | 4.000 |
| 图第一轮，零间隔 | 12.113 | 12.113 | 9.782 | 9.782 | 8.906 | 9.224 |

在 IVF 突发工况，提前释放 bank 后核心链路的平均等待从 568 增至 610 ns，P99 增加 0.230 µs。该改动没有解释原始 4.942 µs 差距。在相同释放规则下把本地链路带宽翻倍则使差距缩小 3.251 µs，余下 1.691 µs；理想核心链路使两模型 P99 次序反转。3.251 µs 是给定轨迹上的带宽干预效应，涉及队列和下游完成次序变化。还需单独量测才能进一步划分剩余差异。[等待与完成时间](bank-release.json)

FlashLab 原配置为单堆栈共享 TSV 1,644 GB/s，每个 plane 的 media lane 2,048 GB/s。单独限制 TSV 或每条 lane 后，得到以下零间隔页 P99。将 TSV 限到 64 GB/s 恰好等于本地四条 16 B/ns 路径的数值总额；FlashLab 的单共享路径、总线开销和独立 plane lane 均有各自的实现。图第一轮对共享 TSV 特别敏感，两项都限制时两模型只差 0.081 µs，而同样配置在 IVF 上仍差 4.512 µs。两次搜索的物理落点可以帮助判断一次匹配能否推广。[FlashLab 原始配置](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/configs/systems/4hbm-4hbf.cfg#L39-L40) · [30 次 FlashLab 实验](flash-transfer.json) · [变参数脚本](flash_transfer_ab.py)

| 突发前沿 | 原配置 | 仅 TSV 128 GB/s | 仅 TSV 64 GB/s | 仅各 lane 16 GB/s | TSV 64 且各 lane 16 GB/s |
|---|---:|---:|---:|---:|---:|
| IVF 256 页 | 22.383 | 22.414 | 22.545 | 22.650 | 22.813 |
| 图 128 页 | 9.224 | 9.286 | 11.764 | 9.492 | 12.032 |

下列命令使用上一步记录的基线 JSON。第一条命令在临时目录编译驱动变体，第二条通过 FlashLab 的标准配置参数设置带宽。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/hbf-open-arrival-contention/bank_release_ab.py \
  build/hbf-ftl-audit/release-build /tmp/hbf-contention.json /tmp/bank-release.json --jobs 3
OPENBLAS_NUM_THREADS=1 .venv/bin/python calibration/hbf-open-arrival-contention/flash_transfer_ab.py \
  "$FLASHLAB_SRC" /tmp/hbf-contention.json /tmp/flash-transfer.json
```
