# E037　详细 HBF 读路径能否达到 3 TB/s

[结论与证据摘要](coordinator/README.md) · [带宽和降配图](coordinator/comparison.svg) · [可离线核验的数据包](coordinator/e037-read-checks.zip) · [独立审核](verification/review.md)

## Objective

T132，P0-A/B/C，2026-12-23 至 24 UTC。**按 SK hynix America 论文的乐观并发假设，详细读路径可以超过 3 TB/s。** 16 个通道实际同时运行，每模块 32 MiB、整栈 512 MiB 的连续冷整页读，在 192 GB/s 档从第一条请求到最后一拍为 **3.034400 TB/s**。同窗口换用 188 GB/s 档为 **2.971928 TB/s**，读到每模块 160 MiB 时达到 **3.000631 TB/s**。若同 bank 的 8 个 plane 必须共用一个感测资源，即便允许 192 GB/s，1→2 MiB/模块的增量吞吐也只有 **0.515524 TB/s**。决定结论的首先是独立感测资源、tR、在途请求及 Core 总线，其次是链路预算和测量窗。

这里的 TB/s 用十进制，数据量的 MiB、GiB 用二进制。本项目主组数值来自详细读路径或据其输出做的算术。公开值、异源模拟器值及单模块外推另列。没有 HBF 真机，结果不足以给出设备预测误差、持续功耗可行性或 ANNS 查询吞吐。

## Hypothesis & falsification

[原计划](../../docs/research/hbf-external-calibration-20261223/README.md)与[首轮登记](configs/protocol-before-review.md)把公开论文数字列为开发参照。随后按审核意见补了[同地址单 plane 与 8 路冲突](configs/protocol.md)、[冷页打包配对](configs/coldpack.md)、[整窗阈值的相邻页](configs/threshold.md)和[资源安排](configs/resources.md)。以上追加结果均按开发数据报告。另有审核方在正式采集前[封存的输入](verification/sealed.json)。

| 问题 | 可被拒绝的条件 | 本轮证据 |
|---|---|---|
| H053　固容与独立位置 | 容量或地址越界、映射导致额外容量、仲裁门改变标签或缓存量、峰值超过资源数 | 固容、顺序与计数通过。物理映射和同 bank 8 路并行仍是假设 |
| H054　整窗超过 3.000 TB/s | 只看差分、单模块外推或热缓存不算整栈冷读通过。任何字节、ID、信用、资源重叠或排空错误均拒收 | 192 档在 32 MiB/模块实跑通过。16 MiB/模块只有 2.997801 TB/s |
| H055　外部机制核对 | 串行 tR 增量相差超过一个共同时间刻度及 1%，资源缩减后未出现相应的并发或排队变化 | 公开 8+9 组与 SK 三个降配支持所查机制。独立 FlashLab 对照仍有超线，见下文 |

## Setup

[原有详细入口](../../src/hbf_detailed_read.cpp)调用同一套 EventLab HostDriver、DeviceDriver、EventQueue。[构建脚本](../../scripts/prepare_eventlab.py)只在构建目录[注入必要扩展](../../scripts/sg3_read_overlay.py)。保留 E036 的默认 188 GB/s、原有分片及其他旧参数。全部新增开关都在详细路径上生效，无 ANNS 快模型、无直接填充读缓存、无预先算好完成时间的旁路。顺序初始化和预热用真实写、读请求，并在计时前排空。大窗只省略逐事件日志，仍逐拍验证地址令牌和返回顺序。

- Linux 6.8.0-147-generic，Core i7-12650H，Python 3.12.3，GCC 13.3，CMake 4.5.1，Release，CPU 独占项目锁。每条确定性输入独立运行一次，单进程 240 秒时限。hot32 与 long 同锁并行两个单线程子进程，其余 A 组一次一个。无 GPU。吞吐一律按模拟时钟计算。
- 项目基线 `c58dd196480cca6343c08d92487a59fa3953a584` 加工作区代码，EventLab `be69dfa0d7e297e7081ad4d68b900bd9ca62dab5`。正式二进制 SHA-256 为 `0ad9cc87f50207a5a970bd024c006cba031f90d747551cae3b28a05ba39c04a4`。每轮 run.json 登记源码指纹、依赖、环境、命令和原始产物。以当轮归档的配置与代码为准。
- 证据入口包括[参数来源及 PDF 指纹](../../docs/research/hbf-external-calibration-20261223/sources.md)、[本地公开数据与发布清单](coordinator/public/)以及[审核计划](verification/plan.md)。外部论文的 75% 链路效率、2 µs 感测和总线宽度均作为输入，不能用同一论文的峰值反向证明其准确性。

## Dataset / workload

[输入生成器](code/run.py)从零开始生成确定性逻辑页流。16 模块下全局顺序页号 i 的主机通道为 i mod 16，本地 DLU 为 x = floor(i/16)。冷页均为互异的整页，热页循环读取每个独立位置的一页，预热通过一次真实 64 B 读取将整页留在 Base 缓存。热、冷组保持命令大小、通道分布、请求数和计时端点相同。每次 4 KiB 页内 burst 返回 64 个 64 B 拍，能力开关显式开启。全局滚动 QD 为模块数 × 128，各模块配置一个虚拟 AXI 端口、128 个读 ID，另设每通道 MOCS 为 4096。128 是本项目的供给假设。两个约束分别检查。出口每通道最多 8 项和 32 KiB。定向分片、介质饱和与外部对照的参数例外见对应组。

所有合成实验排除预编程、预热、主机计算和 GPU 时间。汇总里 `wire_GBps` 为主机**有效返回字节**除以完整时间，不包含物理线上的额外字节。`array_GBps` 为感测次数 × 4096 B 除以同一完整时间。只对整页冷读，二者相同。每个原始输入与输出在各组 raw/ 内以压缩 TSV 和 JSONL 保留。cases.jsonl 记录未压缩内容指纹、命令行、退出码与宿主耗时。数据是公开表格与合成请求，无私有硬件轨迹。公开数字只做数值对照，不再分作盲测，也未重新执行 GPU 或 MQSim 工件。

## Baselines

### P0-A　先把容量、地址和独立资源分开

[OCP HBF v0.7.0 表 3](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=16)与[§4.6 的示例](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=22)给出不同抽象。下列各组都以 4 KiB 页、每块 256 页、无备块、每模块 32 GiB、16 模块共 512 GiB 为约束。各配置使用同一逻辑 DLU 顺序，按其几何分别编码。每个独立地址位置留两个 4 KiB 缓存槽。表中是每模块 1 MiB、整栈 16 MiB 的冷读完整窗口。

| 组 | 每模块逻辑 die × 每 die 的 bank × plane | 每位置块数 | 整栈双页缓存 | 整栈感测峰值 | B/T，TB/s |
|---|---:|---:|---:|---:|---:|
| 表 3 的直接解释，1 路 Core | 1 × 16 × 1 | 2048 | 2 MiB | 256 | 0.505774 |
| §4.6 示例，2 路 Core | 4 × 16 × 1 | 512 | 8 MiB | 1024 | 1.742333 |
| SK 独立 plane | 4 × 4 × 8 | 256 | 16 MiB | 2048 | 2.201282 |
| SK 同 bank 串行，保留所有标签 | 4 × 4 × 8 | 256 | 16 MiB | 256 | 0.508225 |
| SK 单 plane，保留 die 交错 | 4 × 4 × 1 | 2048 | 2 MiB | 256 | 0.508225 |
| 旧内部资源的负对照 | 4 × 16 × 1 | 512 | 8 MiB | 1024 | 0.172651 |

前两行同时改变几何和缓存容量。最后一行使用 20 µs、1 × 16 GB/s Core、188 GB/s 主机预算及旧固定延迟，但与 E036 默认入口相比改变了 burst、QD、端口窗口和 MOCS，不能将其当成 E036 原始结果。原始基线见 [E036](../E036_detailed-hbf-p0/README.md)。[small-001](results/small-001/run.json)与[contrast-001](results/contrast-001/run.json)保留所用配置。

[Zhang、Min、Kim §III-A](https://arxiv.org/pdf/2612.04793v2#page=2)给出 bank = x mod 16，本项目取 plane = floor(x/16) mod 8。映到四个逻辑 die 时令 die = bank mod 4，每 die 的位置号为 floor(bank/4) + 4 × plane。两路 Core 按 die mod 2 选择。输入解码前将 x 置换为 128 × floor(x/128) + 32 × die + 位置号。命令行的 `--banks 32` 表示每 die 的可寻址位置，配合 `--planes 8` 才是每 die 四个逻辑 bank。实际 16 die 如何跨模块连接，公开资料不足以确定。该变换既不扩容也不复制数据。

[OCP §5.3.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=57)关于同 bank 前次读完成的要求与论文同 bank 多个 plane 可重叠的解释存在张力。因果对照只切换 `--serial-bank`，共享门从感测发起占到 Core 搬运及传播完成，保留 plane 缓存、路由和地址。单模块 DLU 0、16、…、112 落在同 bank 的 8 个不同 plane，映为 0、4、…、28。开放并发时峰值 8、整窗 2.405397 µs，串行时峰值 1、整窗 16.419397 µs。此对照检验资源互斥，不能证明所有 OCP 同 bank 命令规则均已实现。论文假设只作为乐观变体。

## Methodology

### P0-B　完整窗口和差分分开核算

[OCP 表 2/4](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=16)给出单模块 256 GB/s 原始预算，按 75% 得 192 GB/s，16 路共 3.072 TB/s。[§5.1.2.3](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=35)另列 188 GB/s，合计 3.008 TB/s。两档分别使用，不重复扣减效率。每命令返回占用 ceil(返回字节 × 1000 / 档位) ps，4 KiB 页分别 21,334 和 21,788 ps。序列化不允许同通道重叠。命令固定 23 ns 加控制字传输 63 ps，感测 2 µs，每条 TSV 128 GB/s，搬运 4 KiB 用 32 ns，传播 2 ns，流水 ECC 100 ns，返回固定 3 ns。固定分解依据[论文 §III-C](https://arxiv.org/pdf/2612.04793v2#page=3)的近似值构造。ECC 模型只增加延迟，无独立有限吞吐瓶颈，不模拟纠错失败或重试。

一次 B/T 以读段首次提交至最后一拍返回并排空为窗。差分 (B₂−B₁)/(T₂−T₁) 去掉共同的管线填充。对均衡主组检查最早 response-issue 到最后返回所需时间是否等于每通道序列化总和再加返回固定项。冷页固定开销 2,160,063 ps，Base 缓存热读为 126,163 ps。两项均不含第一条响应的序列化。全程无间隙时差分可以很高，同时短窗的 B/T 仍会显著偏低。

[独立打包程序](code/packing.py)按 [AoU v0.8 HBF Profile，表 33/41](https://cdn.sanity.io/files/jpb4ed5r/production/25de1707769f21e4a3916103371d1fb419cadac0.pdf#page=66)逐请求和逐拍计数。每个 ReadReq 占 3 个 40 bit 单元，每个 ReadData512 占 14 个，每 flit 可用 48 个。允许连续跨 flit，按各通道独立向上取整。一次 1、3、64 个完整页分别至少 19、56、1195 个响应 flit，split 和 burst 相同。对应请求 flit 下界分别为 4、12、256 和 1、1、4。另核对 64 B、1、2 KiB，覆盖冷热各 24 例。此组使用 188 GB/s、QD 4、4096 个可用 ID、旧固定阶段与实际缓存事件。见[热页](analysis/packing.csv)与[冷页](analysis/packing-cold.csv)。

[论文式 (1)](https://arxiv.org/pdf/2612.04793v2#page=3)代入整页 w(4096,5) 得 4386.133 B，按 64 个消息合计 64 × w(64,5) 得 5461.333 B，最后向上取整才对应文中 5462 B。此划分是对口径的解释。AoU 连续紧密打包的上限约 85.71%，未加入控制竞争、空泡或重传。详细路径使用有效载荷计费，独立打包只是一条字节下界。[现有 wire 检查](../../src/aou_hbf_wire.hpp)固定 RLAST，不足以证明多拍 flit 打包或链路级流控合规。

## Results

### 16 通道真实执行的整窗读结果

| 每模块量 | 188 冷 B/T | 188 热 B/T | 192 冷 B/T | 192 热 B/T |
|---|---:|---:|---:|---:|
| 1 MiB | 2.168218 | 2.941363 | 2.201282 | 3.002544 |
| 2 MiB | 2.519949 | 2.974257 | 2.564721 | 3.036828 |
| 16 MiB | 2.936811 | 3.003648 | 2.997801 | 3.067475 |
| 32 MiB | 2.971928 | 3.005770 | 3.034400 | 3.069688 |
| 1→2 及 16→32 MiB 差分 | 3.007894 | 3.007894 | 3.071904 | 3.071904 |

单位 TB/s。表内每个点都实际模拟了 16 个通道。32 MiB/模块冷读共 131,072 次感测和 Core 搬运，536,870,912 个有效字节。188 和 192 的整窗分别 180.647359 和 176.928191 µs。两者相对 3.000 的余量分别为 −28.072、+34.400 GB/s，相对 3.008 的余量分别为 −36.072、+26.400 GB/s。热读在所有测量窗中均为零次感测、零次 Core 搬运。1 MiB 和 2 MiB 的结果见 [cube-001](results/cube-001/run.json)，大窗见 [cold16](results/cold16-001/run.json)、[cold32](results/cold32-001/run.json)、[hot16](results/hot16-001/run.json)、[hot32](results/hot32-001/run.json)。[所有点及间隙](analysis/verified/windows.csv)逐项列出对 3.000、3.008、3.072 的带符号差。

[阈值追加测试](results/threshold-001/run.json)先观察无空隙的开发样本，再按共同填充开销算出条件阈值，用相邻页验证。192 档实际 16 路每模块 4224→4225 页，整窗从 2.999993790 到 3.000010412 TB/s。188 档在**单模块**的 37,675→37,676 页实验中，以对称 16 倍推演得到 2.999999892→3.000000101 TB/s。此处只核对当前均匀请求流和取整规则，无法外推到随机热点、其他 QD 或真实硬件。

[单模块配对](results/module-001/run.json)在同等每模块供给和 1、2、16、32 MiB 窗口下，16 个冷热对照的单模块耗时与实跑整栈相同。整栈的感测数、Core 总忙时、响应总忙时、返回字节和拍数均为对应单模块的 16 倍，热组感测及 Core 均为零。[long-001](results/long-001/run.json)的 128 MiB 和 256 MiB 是单模块实验。188 档两次冷读为 187.426/187.709 GB/s，192 档为 191.403/191.698 GB/s。windows.csv 中这两种长窗的 actual_window_TBps 是单模块 B/T，而 signed_vs_* 三列仅是单模块乘 16 后相对整栈阈值的差。

[协调者另行登记](coordinator/full188.md)后，按 188 档补做了两次**16 模块整栈仿真**。[full188-002](results/full188-002/run.json)与 cold-188-32 的地址规则和全部选项一致，只延长流。逐页核对全部 1,179,648 个输入地址，两次均无缓存命中，每页一次感测和整页 Core 搬运。128 MiB/模块的整栈时间与早先单模块完全一致。两窗的差分为 3.007894 TB/s，见[长窗独立复核](verification/full188-independent.json)。

| 每模块 | 整栈字节 | 整窗 µs | B/T，TB/s | 相对 3.000 余量，GB/s | 相对 3.008 余量，GB/s |
|---|---:|---:|---:|---:|---:|
| 128 MiB | 2,147,483,648 | 716.109247 | 2.998821 | −1.179 | −9.179 |
| 160 MiB | 2,684,354,560 | 894.596543 | 3.000631 | +0.631 | −7.369 |

160 MiB 的余量很小。全窗口还能容纳约 188 ns 的额外停顿，再多就会跌破 3.000 TB/s。把该结果推广到不均衡、混合读写或带重试的业务流会高估持续带宽。

[单模块热分片](results/split-001/run.json)用 1→2 MiB 求增量，188/192 档分别为 187.683/191.617 GB/s。每条 64 B 命令分别占 341/334 ps。仅在负载均衡且保持这些间隙条件时，乘 16 对应 3.002933/3.065868 TB/s。此组单独使用 QD 4、4096 个可用 ID、旧固定延迟，测量分片对有效链路的持续供给。64 页 × 4 KiB 全事件样本中冷热 split 均用满 8 项出口容量，等待期间保持数据和 ID，最终排空。不能将此组同主组作只改命令大小的因果比较。

### P0-C　外部参照

[Li 等 §5.3](https://arxiv.org/pdf/2609.29246v1#page=8)的[公开工件](https://github.com/jager197/accel-sim-hbf/tree/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/reference)中两份表已按发布清单校验。[串行组](analysis/verified/service.csv)各读 64 个唯一整页、总计 256 KiB，1 或 4 通道、每通道 1 个感测位置。10 ns 间隔下，tR 从 1 变到 15 µs，完成窗分别增加 896、224 µs。50 µs 间隔下两组均增加 14 µs。增量与公开 HBF-Sim 一致，与 MQSim 的差在舍入量级。绝对整窗相对 HBF-Sim 最大偏差 +2.116%，相对 MQSim 在最大绝对偏差点为 −23.188%，均出现在单通道、1 µs、10 ns 间隔点。本模型每次感测后仍占用该位置直到整页 Core 完成，接口截距和 NVMe 端点不同。未消除这些差异。

[9 个饱和点](analysis/verified/media.csv)每页只发一条 64 B 读，外部 GPU 参考为 32 B。按 tid + k × producers 发唯一页，每生产者等前次完成后才发下一次。首批同刻就绪，不模拟 GPU warp 发布。每次感测及 Core 搬运 4096 B。对比从入口到末次完成的介质字节率，单列主机返回带宽。9 组感测数与并发峰值一致，介质率的最大绝对相对差为 1.927%。每通道 32 个位置，1→16 通道时介质率从 8.714 增至 136.602 GB/s。若 16 通道合计只有 32 个位置，则为 8.725 GB/s。16 通道、512 个位置时，256/512/1024 个生产者分别得到 69.433、136.599、136.602 GB/s，公开值为 69.032、138.291、139.285 GB/s。只验证饱和方向和位置数，不比较 32 B 与 64 B 的返回吞吐。

## Analysis

### SK hynix 的三项降配能否解释峰值

[Zhang 等表 III](https://arxiv.org/pdf/2612.04793v2#page=4)区分规范参数与产品假设。[表 IV 和 §IV-A](https://arxiv.org/pdf/2612.04793v2#page=5)中 191.38 GB/s 指单模块一次传输，3.0719 TB/s 指整栈差分。本项目 192 档单模块冷读的 1 MiB 和 256 MiB 两个整窗相对 192 GB/s 分别低 28.344% 和 0.157%，论文描述为约 28% 和 0.17%。两者体现相同的填充效应。公开文中没有将表 IV 的 191.38 唯一指定到此处某个窗口，三项降配也缺少逐条命令和完整计时定义。下表同时报告 2 MiB/模块的一次传输和 1→2 MiB/模块差分。误差只按本项目差分除以论文数字再减一计算，不能解读为实物误差。

| 16 通道配置 | B₂/T₂，TB/s | ΔB/ΔT，TB/s | 论文，TB/s | 差分相对论文 | 2 MiB/模块的资源观测 |
|---|---:|---:|---:|---:|---|
| 基线 192 | 2.564721 | 3.071904 | 3.0719 | +0.00013% | 2048 次并行感测，响应序列化无空隙 |
| 每端口最多 16 ID | 0.478497 | 0.480690 | 0.478 | +0.563% | 端口峰值 16，整栈仅 256 次并行感测 |
| 每 bank 单 plane、同 die 交错 | 0.511848 | 0.515524 | 0.524 | −1.618% | 整栈 256 次并行感测 |
| 两条 TSV 各降至 32 GB/s | 0.960379 | 1.024000 | 1.006 | +1.789% | 每页平均 Core 等待由 231.710 增至 5415.685 ns |
| 8 plane 保留缓存，仅同 bank 互斥 | 0.511848 | 0.515524 | — | — | 整栈峰值 256，缓存仍为 16 MiB |

- 端口限制与 MOCS 独立。128 个 ID 减到 16 个，后者低于满载所需的在途量。按 187.5 GB/s 与最低冷读 2181.397 ns 估算，每端口需约 100 个在途整页请求，排队会继续增加所需数目。
- 256 个位置各只占 2000 ns，感测上限为 0.524288 TB/s。本路径保留整个位置直到额外 32 ns 的 Core 和 2 ns 传播结束。按 2034 ns 的最短周期，上限为 0.515524 TB/s，与观测差分一致。不能据此推断原作者所有仲裁细节。初审发现原 one 组把每个 die 的四个 bank 连排，改变了路由顺序，已保留作敏感性数据。主比较改用 [contrast-001](results/contrast-001/run.json) 的 aligned，保持 die = x mod 4。两者差分相同但 2 MiB 每页平均 Core 等待为 3.489 和 3.486 ns。
- TSV 降速后，32 条总线的整窗平均利用率由 62.615% 增至 93.787%，相邻两个窗口的增量忙时达到 100%。每通道合计 64 GB/s，整栈上限 1.024 TB/s。有限窗口、端口数和共享总线的服务纪律都可能产生相对论文的残差。保留基线与降配原始记录，未据此调整任何延迟。详见 [sk-001](results/sk-001/run.json)、[完整计数](analysis/verified/cases.csv)与[28 对窗口](analysis/verified/pairs.csv)。

[定向冷、热页](results/small-001/raw/)在 192 档单页分别为 **2181.397 ns** 与 **147.497 ns**。冷读约等于论文的 2181.4 ns，因为固定分解来自该文。论文的 latch 命中约 181 ns，仍要经过 TSV。本项目热命中发生在 Base 缓存，缓存访问时间 100 ps，绕过 TSV。热组只用来检验供给和链路，不能作为 latch 时延定标。[审核方四请求样本](verification/four-001.json)显示另一路 TSV 的请求没有 Core 排队，出口阶段约 45.605 ns。同 bank 异 plane 的 TSV 等待 31.874 ns。同 plane 的后继页 4.215397 µs 完成，与论文约 4.18 µs 作方向性对照。

### tR、功耗与独立控制器的反例

[慢感测补测](results/slow-001/run.json)保持通道数、地址、每通道 128 个独立位置、端口和两路 Core 不变。tR 为 3、4、20 µs 时，1→2 MiB/模块差分分别为 2.636769、2.006174、0.415660 TB/s。相应纯感测上限为 2.796203、2.097152、0.419430 TB/s。若想在 20 µs 达到 3.000 TB/s，光是持续搬运互异整页就要求每通道平均 915.53 个感测并发，至少要有 916 个位置。若要求 192 GB/s，则至少 938 个。实际还要容纳 Core、命令和返回等待。最初配置图中的 1250 个对应每通道 256 GB/s 原始速率，与 3 TB/s 有效载荷的口径不同。

3 TB/s 下每秒约 7.324 亿次整页感测。未得到每 die 激活上限、每次感测的能耗、温度和热降速数据。即便数字上达到目标，也无法确认功耗下的长期可持续性。

[另一实现的开放到达实验](coordinator/design.md)由协调者执行。每种模式 5 个种子、每次 512 个冷整页、16 通道共 256 个独立位置，EventLab 与 FlashLabAE/HBFSim 各自接收相同外部到达。[初始结果](coordinator/paired.csv)中，均衡突发吞吐相对 FlashLab 的差值中位数 **+16.512%**，5/5 超出事前 10% 诊断线。15 个场景的 P50 也全部超出 10%。统一部分阶段后的[事后诊断](coordinator/aligned.csv)仍有 3/5 个均衡突发吞吐超线。FlashLab 有整栈共享入口。本项目是各通道独立入口。将两侧外部发令间隔共同改成 2 ns 后，[5 个诊断点](coordinator/ingress.json)的 FlashLab 平均入口等待从 511 ns 降至 0，吞吐差中位数为 −0.387%。同时下游竞争也改变了。不能把改善全归于单一阶段，更不能替换原始失败结果。

## Reproduction

从仓库根目录执行。先离线核对归档，无需重新模拟。使用新的输出目录，不能覆盖已有结果。项目默认忽略 results/，复验已归档运行需要同时保留该目录。[主组文件指纹](analysis/primary.sha256)覆盖 A 的 15 组原始文件及元数据、配置、生成器、分析程序、测试记录与表格，共 590 个文件。独立审核及协调者的补充组另行登记。

```bash
E=experiments/E037_hbf-sg3-validation
D=$(mktemp -d)
(cd "$E" && sha256sum --check --quiet analysis/primary.sha256)
python3 -B "$E/code/analyze.py" "$D/check"
diff -r "$D/check" "$E/analysis/verified"
python3 -B "$E/code/packing.py" "$D/warm.csv" warm
python3 -B "$E/code/packing.py" "$D/cold.csv" cold
cmp "$D/warm.csv" "$E/analysis/packing.csv"
cmp "$D/cold.csv" "$E/analysis/packing-cold.csv"
```

如要复建详细程序和两项契约测试，使用新构建目录。三套索引模式对同十个完整事件流执行逐字节复核。

```bash
export PATH="$PWD/.venv/bin:$PATH"
E=experiments/E037_hbf-sg3-validation
D=$(mktemp -d)
for m in ON CHECK OFF; do
  cmake -S . -B "$D/$m" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DANNS_BUILD_EXAMPLES=OFF -DANNS_CUDA_VALIDATION=OFF \
    -DANNS_FCFS_INDEX="$m" -DANNS_DEVICE_INDEX="$m" -DANNS_PAGE_INDEX="$m"
  cmake --build "$D/$m" --target hbf_detailed_read --parallel 2
  ctest --test-dir "$D/$m" -R '^(detailed_read_contract|sg3_read_contract)$' --output-on-failure
done
python3 -B "$E/code/differential.py" "$D"/{ON,CHECK,OFF}/hbf_detailed_read \
  | diff - "$E/analysis/tests/differential.json"
```

在预约的 CPU 预算内，如需完整复采 A 的 15 组，沿用上述构建目录。采集器自行持有项目 CPU 独占锁。后缀须未被使用。正式组后缀为 001。协调者的独立组按相应 run.json 和 coordinator 内脚本另行复核。

```bash
tag=$(date -u +%Y%m%d%H%M%S)
for s in small coldpack contrast service media cube module sk split cold16 cold32 hot16 hot32 long threshold; do
  python3 -B "$E/code/run.py" "$s-$tag" "$s" "$D/ON/hbf_detailed_read" || exit 1
done
python3 -B "$E/code/analyze.py" "$D/replayed" --suffix "$tag"
diff -r "$D/replayed" "$E/analysis/verified"
```

## Verification

A 的 15 组共 **139** 个确定性用例通过离线复算，含 71 个全事件用例和 68 个汇总用例。对后者，保留输入、程序、配置和统计，无法离线逐条重建未保留的事件。现场仍检查 64 B 符号、命令完成、信用、重叠、缓存与排空。未模拟真实数据位翻转。每点只跑一次，误差是确定性的场景差异，不构造抽样置信区间。

- [原有](../../tests/detailed_read_contract.py)和[新增](../../tests/sg3_read_contract.py)契约测试在 [ON](analysis/tests/ON.txt)、[CHECK](analysis/tests/CHECK.txt)、[OFF](analysis/tests/OFF.txt) 均通过。十条全事件流跨三套索引模式[完全一致](analysis/tests/differential.json)。[协调者独立构建和 CPU 集成测试](coordinator/tests/README.md)为 144/144 通过，二进制指纹一致。
- [独立复审](verification/review.md)从原始数据重建了地址、资源、时序和对照指标。首次审核退回的单 plane 路由问题已改用同路由组，原组可追溯。另检验 16 个合法样本、10 个非法输入与 7 个审计反例，见[归档](verification/round-1-final.json)。
- 失败均保留。[首次 FlashLab 启动](results/pilot-flashlab-001/run.json)缺少控制器依赖的 HBM，修正为 [002](results/pilot-flashlab-002/run.json)。[首次 188 大窗启动](results/full188-001/run.json)在执行前遇到地址空间资源限制，修正继承上限后另建[第二轮](results/full188-002/run.json)。A 的 sk-001 提前独立入队，原队列稍后再次尝试创建同名目录时[被拒绝](analysis/tests/duplicate-sk-rejected.txt)，未启动重名仿真或覆盖原始数据。

## Conclusion

| 证据范围 | 本轮判断 |
|---|---|
| 首轮 P0-A/B/C | F335 支持固定容量下区分 bank、独立 plane 及双页缓存。F336 核对冷热读字节和打包下界。F337 在均衡长窗和乐观并发下达到 3 TB/s。F338、F339 说明受限端口、单 plane、慢 Core 或慢感测均会改变结论。F340、F341 支持两份公开表中可比的页服务与饱和机制。以上限定命题已通过本轮检查 |
| 额外的控制器交叉核对 | F342 在独立实现的同时到达对照中仍超线。后续诊断不能将该项判为通过，尚未完成全 QD 和全留出集验证 |
| 真实 HBF 预测 | 缺少同设备独立测量。现有实验无法量化硬件预测准确率、长期功耗或应用有效带宽 |

## Next steps

优先核对 FlashLab 共享接纳、控制器队列和 ECC/TSV 交界的时间戳。固定双方可比的入口后，在未使用的 QD、热点和抖动到达上复验吞吐及分位时延，分开报告未形成平台和超过诊断线的情况。随后索取独立器件的同 bank 冲突、不同 plane 重叠、TSV 带宽和功耗曲线。得到这类数据前，对 2 µs、每 bank 8 路及链路效率都保留敏感性边界。
