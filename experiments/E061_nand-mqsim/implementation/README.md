# T225 · NAND 读介质实现与核验

适用于 [E061 的冻结方案](../configs/protocol.md)，范围是已映射、只读、不可变的 4 KiB GPU SQ。独立复核由 [T226](../verification/) 负责，原生 MQSim 事件对照与完整 ANNS 结果由 [E061](../README.md) 汇总。

## 旧路径的问题和这次改动

旧 E039 读调度在 Core 返回时才完成填充并释放仲裁。命中后跳过 Core，按写入先后淘汰两槽。把同一 plane 上紧邻的两次未命中都串行到前一次 Core 返回，会把第二次感测推迟至少 34 ns。若在感测结束时直接释放并继续沿用旧命中逻辑，又可能对正在返回的同页重复感测，或让命中无代价地穿过 TSV。此次分开了感测器、锁存槽和返回链路的持有时间。

- [SG3 主调度](../../../src/anns_sg3_replay.cpp)沿用 EventLab 事件队列、介质数据标记、BankCache 槽和租约、仲裁票据、Core 排队、解码、UCIe、GPU 流控与 ACK。无 `--nand` 的旧入口供 E039 复跑。新入口仅接受 `--limits ... --gpu-sq`，拒绝与刷新、邮箱或实际载荷服务混用。
- [读状态及检查](../../../src/nand_read.hpp)按物理地址追踪 16 个通道、每通道 4 个 die、每 die 4 个公开 bank、每 bank 8 个 plane。每个 plane 的两个槽由 EventLab 选择和保护，HBF 读状态核对同一槽编号、代次、块、行与用户计数。空闲、感测中、有效三态分别对应 Fig. 3 的 INVALID、SENSING、VALID。完成感测时即标记有效，唤醒同页等待者。每个等待者与后续命中都单独消耗 TSV、ECC 和主机响应资源。槽保持引用直到数据写入有界出口缓冲，此后由出口缓冲持有到主机交付。只有无用户且未在填充的槽才可按 LRU 替换。
- [固定的 MQSim 桥](../../../src/mqsim_nand.cpp)为每条命令调用上游 [Flash_Chip 的命令延迟查询](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/nvm_chip/flash_memory/Flash_Chip.h#L85-L113)，传统多平面方式还调用上游 [TSU_Base 的组命令选择](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/ssd/TSU_Base.cpp#L72-L115)。生产读路径的事件由 HBF 调度。MQSim 采用单一读时延等级，输入固定 2/3/4 µs，未把 [FAST ’18 表 3](https://www.usenix.org/system/files/conference/fast18/fast18-tavakkol.pdf#page=10) 的 SSD 介质和总线参数套入 HBF。组命令共享感测，各页独立传输。没有附加 NVMe、SSD FTL 或 ONFI 模拟开销，也没有从器件物理推导感测时间。

## 仲裁实验

| 参数 | 独立占用资源 | 冷读释放点 |
|---|---|---|
| `--nand independent --limits 1 ...`，STRICT=1 | 每公开 bank 一个，共 256 个 | 该冷读 Core 传输及传播完成 |
| `--nand independent --limits N ...`，N 取 2、4、8 | 每 bank 的 plane 按编号模 N 映射，共 512、1,024 或 2,048 个 | 感测完成 |
| `--nand conservative --limits 8 ...` | 2,048 个 | 该冷读 Core 传输及传播完成 |
| `--nand multiplane --limits 8 ...` | 每 die 同时一条命令，共 64 个命令位置 | 整组感测完成 |

两个条件改变了资源数和释放点，不能将 1 路到 2 路的差额全部归因于并行度。八路的 conservative 与 independent 可单独比较释放点。严格条件仅约束未命中间的仲裁。传统分组仅向 MQSim 提交同一 die 已接收且可占用锁存槽的请求。选择首个可发请求和不同物理 lane 且相同物理 PageID 的成员，单页不等未来成员。同 die 下有 32 个物理 lane，取值为 `4 × plane + floor(public_bank / 4)`。组内比较 `media_row`，不同块允许同页号。32 路是 SG3 的映射上限，未声称商用 NAND 支持这种组宽。

## 事件检查

[SK hynix 作者论文 §III-C 和 Fig. 3](https://arxiv.org/pdf/2612.04793v2#page=3)给出孤立冷读、命中和共享资源的示例。[检查脚本](sk_events.py)调用与矩阵相同的二进制，使用两组合成 SQ。第一组物理页来自逻辑页 0、16、256、2048，按 1 ps 间隔发出，请求端串行化使设备接收时间相隔 63 ps。第二组以 1 µs 间隔读取 0、0、1、0，覆盖等待中合并和随后有效命中。[时间检查结果](events-002/checks.json)可与[四读事件](events-002/four/trace.csv)、[四读介质](events-002/four/nand.csv)、[复用事件](events-002/reuse/trace.csv)及[复用介质](events-002/reuse/nand.csv)按 id 联结复算。

| 观测 | 本次模拟 | 论文示例 | 判断 |
|---|---:|---:|---|
| 孤立冷读，从 offer 到 done | 2,181.397 ns | 2,181.4 ns | 取整一致 |
| 有效命中，从 offer 到 done | 181.397 ns | 181 ns | 省去一次 2 µs 感测 |
| 同 plane 第二页，从其自身 offer 到 done | 4,181.394 ns | 约 4.18 µs | 第二次在第一次感测结束时开始 |
| 同 bank 异 plane，感测结束到 Core 开始 | 31.874 ns | 约 34 ns | 连续服务 32 ns，2 ns 传播可重叠，第三次请求晚到 126 ps |
| 另一 Core 的读，从 decode 到 done | 45.605 ns | 约 50 ns | 本模型串行传输 21.334 ns，再加 3 ns 可重叠传播，两次请求到达差 63 ps |

论文的两个共享资源数字有差距。这里核对的是阶段、排队方向与关键数值，尚未逐事件复现论文的链路调度。此处的冷读和命中时延使用相同的基础配置，不能将取整一致当作真实器件的预测误差。

[自动测试](../../../tests/nand_read.py)还核对了 2 µs 下的 1/2/4/8 路并发上限、八路下 2/3/4 µs 的双读时序、跨 die 共享或隔离 Core、同页合并、LRU、120 次请求使两个槽都受保护时的第三次填充、同页号跨块组命令、异页号和相同 lane 排除、非法模式与参数拒绝。每个有效案例检查每次传输、占用代次和排空守恒。[冻结构建日志](../results/matrix-001/raw/build.log)记录了通过结果。第一次额外的 SK 事件检查因合成输入缺少 rep 1 费用行被拒，[原始错误](events-001/reuse.log)和[原脚本](events-001/failing_fixture.py)保留，events-001 废止。补齐合成费用行后 events-002 通过，生产二进制未变。

## 复现与字段

在仓库根目录使用空的输出目录名，示例中的 events-local 不能复用。完整重放另见 [matrix.py](../code/matrix.py)。

```sh
e=experiments/E061_nand-mqsim
sim=$e/results/matrix-001/raw/anns_sg3_replay
python3 -B tests/nand_read.py "$sim"
python3 -B "$e"/implementation/sk_events.py "$sim" "$e"/implementation/events-local
python3 -B "$e"/implementation/media_breakdown.py "$e"/results/matrix-001/raw "$e"/implementation/media-local.csv
```

前缀模式的 trace.csv 与 nand.csv 各行通过 id 关联，时间戳为 ps。miss 记录自身的 sense、media、arb_release；join 和 hit 三项为零，valid、command、width、latch、generation 指向原始填充。core_start、core_end 只计传输，finish 含传播，unpin 与 egress 同时。统计中的 senses 是感测页数，nand_commands 是物理命令数，nand_grouped_pages 只统计组宽大于一的所有成员。cache_hits 等于 nand_latch_joins 加 nand_latch_hits。nand_peak_sensing 只计感测中的 plane，peak_arb 还可能包括等待 Core 或传播的仲裁票据，nand_peak_latches 是同时被引用的物理槽数。nand_drained 核对命令、页数、传输、引用和占用释放，允许无引用的有效缓存继续存在。

## 相同 ANNS 设计下的介质归因

[完整输入和命令](../results/matrix-001/run.json)固定 E039 普通列表、GPU FTL 的两份 SQ、按遍计价的费用及每遍 1,024 次查询。两遍用了相同查询，合并时按总查询除以总墙钟时间。主配置的完整窗口如下。

| 指标 | r0 | r1 |
|---|---:|---:|
| [八路 2 µs](../results/matrix-001/raw/p8-t2-r0/stats.json) 的墙钟 ticks，每 tick 为 1/3 ps | 77,123,335,745 | [77,153,547,826](../results/matrix-001/raw/p8-t2-r1/stats.json) |
| 模拟 QPS | 39,832.30 | 39,816.70 |
| 各遍 16 批的平均时延 | 3.1253 ms | 3.1263 ms |

合并为 **39,824.50 QPS**，返回 1.841397 TB/s。两遍分别和合并都超过 39k，两遍的平均批时延也在 10 ms 内。每遍 11,559,448 次读全部重新感测，无锁存命中和槽不足停顿。每问平均返回 46,237,792 B。按这个读量、零命中和 2 µs 感测，39k 需要平均至少 880.50 个 plane 正在感测。主配置测得 899.12 个，峰值 1,728 个。这里计算的是感测占用，不能用持票峰值代替。

[八路、保守释放](../results/matrix-001/raw/conservative-t2-r0/stats.json)和[原入口](../results/matrix-001/raw/legacy-t2-r0/stats.json)合并均为 39,461.79 QPS。每遍的 ack.u32、bells.csv、groups.csv 逐字节相同。在本轨迹中，改变锁存替换与命中处理没有直接收益。提前到感测结束释放后，每页从设备接收到感测开始的平均等待由 1,138.11 ns 减到 1,076.46 ns，Core 排队由 21.90 ns 增到 27.40 ns，合并吞吐增加 362.71 QPS（0.92%）。队列等待跨页重叠，不能把各阶段的累计等待直接相加得到端到端墙钟。

[传统组命令](../results/matrix-001/raw/multi-t2-r0/stats.json)每遍 3,451,261 条，其中 2,557,038 条为多平面命令。92.26% 的页参加分组，但含单页在内平均每命令只有 3.35 页，64 个 die 平均同时感测 213.09 页，合并仅 9,438.44 QPS。这里的瓶颈是每 die 同时仅一组和页号约束。由平均组宽可知，即使其他命令都只含一页，32 页满组的命令占比也不超过 7.58%。这一对照有相同的 HBF 链路、解码及 GPU 费用，不能当作真实 SSD 或 HBF 实测。

[介质复算表](media-001.csv)从 30 份窗口统计及每遍 32 行组账本计算，[代码](media_breakdown.py)同时核对完整读量、命令和代次守恒、旧入口与保守组的时钟和 ACK。[主结果表](../analysis/matrix-001/summary.csv)独立汇总了应用指标。下表为两遍合并 QPS，四舍五入到个位。

| 每公开 bank 仲裁位置 | 2 µs | 3 µs | 4 µs |
|---|---:|---:|---:|
| 1，严格 | 10,801 | 7,253 | 5,460 |
| 2 | 20,638 | 13,811 | 10,378 |
| 4 | 31,415 | 23,794 | 18,062 |
| 8 | 39,825 | 31,721 | 26,325 |

这 12 个配置中，仅八路 2 µs 同时通过两遍及合并的 39k 要求。严格 2 µs 平均有 243.85 个 plane 同时感测，接近 256 个位置的上限。四路 2 µs 虽有 1,024 个位置，实际平均仅 709.26 个，低于 39k 所需的 880.50 个。八路延长至 3 和 4 µs 后，平均同时感测数上升至 1,074.25 和 1,188.68，仍分别低于所需的 1,320.76 和 1,761.01。由此不能把 39k 推广到严格 bank、其他时序或传统 die 命令组织。即使主情景成立，应用返回带宽也不等于器件峰值带宽。

[完整回归](../analysis/ctest-001.txt)通过 151/151。[独立审核](../verification/README.md)另行核查了 32 路满组、最大地址、同刻命中和异常输入。T225 范围内的失败仅有上述 events-001 合成费用缺行。后续优先核验共享 Core 与 UCIe 的传播重叠和排队口径，校准厂商未公开的并行度与感测时间分布；引入重读、写擦干扰或更新时需单独计价和检验。这里沿用 E039 的 GPU 费用和打分证据，没有在本轮重新执行 GPU 评分。
