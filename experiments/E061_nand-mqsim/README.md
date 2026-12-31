# E061 · MQSim、NAND 读介质与 39k QPS

**固定 E039 的普通列表与 GPU 计费后，八路独立感测、tR = 2 µs 得到 39,824.50 模拟 QPS。** 两遍为 39,832.30 和 39,816.70，平均批次时延为 3.1253 和 3.1263 ms。12 个并行度与 tR 的交叉点中，只有这一点超过 39k。若八路仍等 Core 返回才释放，结果回到 39,461.79。本文采用的 39k 是有条件的短窗口结果。

[冻结协议](configs/protocol.md) · [实现与时序](implementation/README.md) · [独立审核](verification/review.md) · [每遍结果](analysis/matrix-001/windows.csv) · [合并结果](analysis/matrix-001/summary.csv) · [介质开销](implementation/media-001.csv)

![感测并行度、tR 与对照实验](analysis/matrix-001/sensitivity.svg)

## Objective

H091 检验共同命令语义下的逐事件一致性。H092 检验原 E039 普通列表在八路、2 µs 下两遍及合并是否仍达 39k，各遍平均时延不超过 10 ms。

## Setup

| 项目 | 实现和证据 | 能回答的问题 |
|---|---|---|
| P0-A | [读状态机](../../src/nand_read.hpp)和 [SG3 详细路径](../../src/anns_sg3_replay.cpp)共用 EventLab 的槽、票据、时钟与完成事件。每 plane 两个 latch，区分无效、感测中和有效，同页等待合并，命中更新 LRU。每次返回仍占 Core、ECC 和链路，槽保护延续到出口缓冲接手。 | 提前释放感测资源会不会覆盖仍在传输的数据，命中会不会漏掉下游流量。 |
| P0-B | [第三方适配](../../src/mqsim_nand.cpp)调用上游 Flash_Chip 的读命令时延。传统多平面对照额外调用 TSU_Base 的候选选择，同 die、不同物理 plane、同 PageID，只考虑已到达且有可用槽的请求。独立模式不经过 SSD 的串行 die 规则。 | 共享一次感测的成组命令与独立发令能否提供相同并行度。 |
| P0-C | [原生 MQSim 事件入口](../../src/mqsim_nand_probe.cpp)仅链接原库，使用原生 Engine、Flash_Chip、ready 回调与页元数据。[对照脚本](../../tests/mqsim_media.py)用独立构造的物理地址、绝对到达时刻和预期组驱动。逐 die 的先来先服务由探针管理。 | 在共同的命令边界下，发令、完成、宽度和可见状态是否一致。 |
| P0-D | [30 个完整窗口](results/matrix-001/run.json)和[独立重建](verification/matrix-001.json)。按 E039 的每遍归档收费重算发令、返回、ACK、评分和下一组准入。 | 相同工作量能否越过预登记 QPS 和时延门槛。 |

### 哪些行为来自论文或依赖

- [SK hynix 作者论文 §III-C、图 3 和表 III](https://arxiv.org/pdf/2612.04793v2#page=3)给出独立 plane、双 latch 和时序示例。按本项目的 SG3 映射，16 通道 × 4 die × 4 公开 bank × 8 plane，共 2,048 个感测位置、4,096 个槽。物理 lane 是 die 内 0–31 的编号。1/2/4 路仅改变仲裁共享，不改地址、容量或槽数。1 路未命中持有至 Core 返回，其余主网格在感测结束时释放。1 路与 2 路的差额同时包含释放点和并行度的影响。[OCP v0.7.0 §5.3.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=57)涉及同 bank 顺序，本实验保留严格对照，未验证完整协议合规性。
- [MQSim FAST ’18](https://www.usenix.org/system/files/conference/fast18/fast18-tavakkol.pdf)提供 SSD 建模背景。[固定源码](https://github.com/CMU-SAFARI/MQSim/tree/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16)作为[独立静态库](../../cmake/MQSim.cmake)构建，未修改上游。[读时延](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/nvm_chip/flash_memory/Flash_Chip.h#L85-L113)按单延迟档配置，SLC 枚举仅选择这一档，tR 是输入，ONFI R/B 附加项置零。[组命令逻辑](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/ssd/TSU_Base.cpp#L72-L145)检查 PageID，允许跨块。每 die 同时仅一条组命令，各页分别传输。独立模式由 HBF 调度 plane，主路径没有运行整套 MQSim SSD、NVMe、ONFI 或控制器 FTL。后者会重复计费或改变 GPU FTL 设计。
- [SK 示例复算](implementation/events-002/checks.json)的孤立冷读为 2.181397 µs，命中 181.397 ns，同 plane 后一页自其发出起 4.181394 µs。示例中的共享 Core 等待约 34 ns 和返回约 50 ns，本实现相应为 31.874 和 45.605 ns。这里 Core 传输占用 32 ns，另加可重叠传播 2 ns，返回链路按序列化和固定传播分别计费。保留差异，未拟合示例。
- [原生对照](results/micro-001/run.json)覆盖 2/3/4 µs，共 33 组、102 条操作。[逐事件复核](verification/native-001.json)中，21 组的 57 条可比冷读与原生引擎在发令、感测完成和组宽上完全一致。三组 21 条混合操作覆盖编程、读回、擦除、重写及跨 die 并行，已用[独立的可写 EventLab 介质](../../tests/nand_mixed_probe.cpp)核对状态和时间。100 µs 编程和 1 ms 擦除是测试输入。其余九组有预期差异，分别验证同页共享感测、跨 plane 重叠和严格仲裁额外持有 34 ns。独审从到达队列推导成组成员，禁止等待未来候选。
- 两条路径共享延迟设定及部分上游实现，原生对照验证事件集成与语义，无法独立标定 2 µs、八路并发、物理器件误差或 HBF 链路。没有把 SSD 的实机误差外推给 HBF。

## Dataset / workload

沿用 [E039 普通列表顺序审查](../E039_gpu-ftl-sg3/verification/order-review.md)、[归档 GPU 请求](../E039_gpu-ftl-sg3/results/order-gpu-001/raw/checks.json)和 [list_gemm 收费](../E039_gpu-ftl-sg3/results/order-clock-001/raw/list_gemm/fees.csv)。LAION-30M，512 维，主辅列表 93/38，按列表编号发页且仅在槽边界截断，B64/W2，两个 2 GiB 槽，7 GiB 预算，FP16 GEMM 头路由与 FP32 精排。每遍为相同的 1,024 次查询、1,023 个不同向量、16 批、32 组、11,559,448 页和 49,491,635 个评分对。原始 Recall@10 为 9,742/10,240，即 95.1367%。本次复用 GPU 生成的 SQ 和分项费用，未重新执行 GPU 评分或重新测召回。相同两遍不能用来推断总体置信区间或稳定 P99。

## Methodology

每组命令到达时刻由费用和流控重算。每遍 1,024 × 3×10¹² / wall_ticks，合并用 2,048 次查询除以两遍总时长，批次时延从 admit 到第二组 end。39k 门槛对两遍分别和合并检查，且每遍平均批次时延 ≤10 ms。单遍无预热或截尾。每个控制条件都独立冷启动并完整排空。

## Results

下表为两遍合并模拟 QPS。

| 每 bank 独立位置 | 2 µs | 3 µs | 4 µs |
|---|---:|---:|---:|
| 1，严格 | 10,800.66 | 7,253.21 | 5,459.88 |
| 2 | 20,638.13 | 13,811.06 | 10,377.99 |
| 4 | 31,415.08 | 23,793.63 | 18,062.41 |
| 8 | **39,824.50** | 31,720.87 | 26,324.87 |

## Analysis

**为何仍能过线。** 每次查询平均返回 11,288.52 页，按 39k 和 2 µs 计算，无命中时平均至少需要 880.50 个正在感测的 plane。八路实得 899.12，峰值 1,728。四路虽有 1,024 个位置，实际平均仅 709.26。严格模式总共 256 个位置，即使只计 2.034 µs 的最短持有时间，上界也仅约 11,149 QPS。2 µs 多平面对照的 92.26% 页进入多页命令，但每条命令平均仅 3.35 页，64 个 die 平均共感测 213.09 页，合并 9,438.44 QPS，平均 13.145 ms。

**新增机制的影响。** 旧路径和八路保守释放均为 39,461.79 QPS，逐遍时钟、门铃和 ACK 相同。新主配置每页等候感测从 1,138.11 ns 降为 1,076.46 ns，Core 等待从 21.90 ns 增为 27.40 ns。总吞吐增加 362.71 QPS（0.919%）。全矩阵零命中、零槽阻塞，收益来自释放时机。主配置实际返回 1.8414 TB/s，3.072 TB/s 是 16 × 192 GB/s 的配置预算。较慢一遍距离 39k 仅余约 0.539 ms/1,024 次请求。

## Conclusion

H091 和 H092 在冻结范围内得到支持。39k 的主要条件是独立感测资源和短 tR，保守释放同样能过线。

**限制。** 目标 GPU 时间沿用[原外推方法](../E039_gpu-ftl-sg3/configs/pricing.md)。本次 CPU 执行离散事件模拟，无新增在线 CPU 翻译。只读镜像未与动态刷新、重试、写擦、回收或热限速联跑，新入口拒绝混用。不得将 39k 称为长期稳态或真实硬件实测。下一步应在同一普通列表上接入刷新、读保护和重读，分别报告前台与维护排空，保留严格对照，继续 G3 HOLD。

## Reproduction

Linux x86-64，i7-12650H，GCC 13，Python 3.12.3。矩阵运行独占项目 CPU 锁，最多 6 个单线程进程。原始归档与可执行在本机 results 下，未纳入版本控制。两次运行的构建目标差别只涉及新增测试，SG3 二进制 SHA256 同为 `5b429857e82923ac2059098826a11d3aa26f9f37aed282daed9fb5df04f40868`。MQSim 使用进程级单例，重放进程间隔离。

在仓库根目录使用新运行编号。原 SQ 也可以从已保留的 `results/matrix-001/raw/input` 读取。完整复核还需要 E039 数据归档。只运行合成测试不需要 LAION、GPU 或归档。

```sh
E=experiments/E061_nand-mqsim
python3 bootstrap.py
cmake -S . -B build-e061 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-e061 -j4
ctest --test-dir build-e061 --output-on-failure -R 'nand_read|mqsim_media|sg3'
python3 -B "$E/code/micro.py" micro-002 build-e061
python3 -B "$E/code/matrix.py" matrix-002 build-e061 /data/anns-hbf-e039-order/order-gpu-001
python3 -B "$E/code/summary.py" matrix-002
python3 -B "$E/verification/matrix_review.py" "$E/results/matrix-002"
```

## Verification

[T226 独立审核](verification/review.md)通过，审查了 346,783,440 个页请求及其 ACK、1,354,890 个门铃和 960 组时钟。[逐表对照](verification/tables-001.json)确认全部数值与原始运行一致。[全仓 151 项回归](analysis/ctest-001.txt)全部通过。[独审反例](verification/negative-001.json)拒绝 10 项错误记录。开发中可写探针首次编译遇到 Op 名称冲突，已改名。初版热读间隔超出 1 µs 输入上限，改为每 1 µs 一次并保留同刻边界。A 的[第一次合成检查](implementation/events-001/)缺第二遍费用，保留失败后另建 [events-002](implementation/events-002/)。完整生产矩阵无失败或剔除窗口。
