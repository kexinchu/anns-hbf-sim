# HBF 外部证据目录与使用规则

2026-12-23 UTC · [回到配置诊断与验证计划](README.md) · [已核对的数据表指纹与增量](external.json)

**截至本轮检索，未找到带有可复核读模式、队列深度、冷热状态和时间边界的同配置 HBF 整栈实测曲线。** 文献给出的实物 NAND 时间可以约束介质量级。不同作者的控制器可检验队列和共享资源的预测。两者都无法单独测出目标 HBF 整机的误差。

检索覆盖 OCP、Open Chiplet Atlas、厂商新闻及投资者资料、ISSCC 会议资料、PVLDB、RETRIEVE、arXiv 与作者代码库。预印本按下列版本使用，论文里的仿真结果与器件测量分列。下列证据已经阅读，全部视为开发材料。待审预测应封存后再由独立人员生成或索取新参考结果。缺少原始记录的数字只作为文献对照。

## 1　规范和厂商，到底承诺了什么

| 来源与定位 | 能约束的量 | 边界与用法 |
|---|---|---|
| [OCP 工作组](https://www.opencompute.org/projects/semi-private-workstreams/high-bandwidth-flash/)与 [HBF v0.7.0，2026-08-03，pp.15–18](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=16) | 表 2 读向 16 × 256 GB/s 原始，75% 后 3,072 GB/s。表 3 单栈 512 GiB、16 die、16 banks/channel。表 4 SG1/2/3 最大用户带宽 0.384/1.536/3.072 TB/s | 规范是接口与协议依据。表中没有定义保证这个吞吐的冷随机访问模式、tR、功耗与队列曲线。工作组未将厂商私有 NAND 工艺和设计细节纳入范围 |
| [§4.6 pp.22–23](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=22)、[§5.1.2.3 p.35](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=35)、[§5.3.1 pp.56–57](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=56)、[§5.9.2 pp.70–72](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=70) | 4 KiB DLU，示例每通道 2 个 Core 通道、每路 2 die，每 die 16 bank。SG3 的 188 GB/s/模块。单页 64 条独立 64 B 命令或产品支持时 1–64 拍 burst。两页缓存、同 bank 感测顺序、每通道 outstanding 档位 | 分开验证示例地址、设备能力与已选配置。逻辑 bank、物理 die 和独立感测器不可无条件等同。§11.1.1 p.112、§13.1.1 p.125 用 N 表示可并行的 bank 或 plane |
| [OCP 第 6 章 p.78](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=78)引用的 [AoU v0.8，2026-07-09，§4.4、附录 D 表 41](https://cdn.sanity.io/files/jpb4ed5r/production/25de1707769f21e4a3916103371d1fb419cadac0.pdf#page=66) | 以 PDF 第 66 页、印刷页 63 的 HBF ReadData512 为准。每个 64 B 响应占 14 个 5 B 单元，每个 256 B flit 有 48 个单元，允许连续跨 flit。理想紧密打包上限 64×48/(14×256) ≈85.71% | 独立字节核算依据。在同一个模块中仅算读响应且不夹杂同步、信用等其他消息，N 页最少 ceil(N × 64 × 14 / 48) 个 flit。它是字节下界，不能当系统效率。E036 没有显式 flit 事件，目前无法声称逐 flit 符合 |
| [SK hynix，2026-08-04](https://news.skhynix.com/en/hbf-at-fms-2026/) | 描述联合发布的 512 GB、约 0.4–3 TB/s 等级与 UCIe | 与 OCP 同一规格发布。SK hynix 与 Sandisk 的转述不能作为两组独立测量 |
| [Sandisk 2025-07 技术简报 pp.2–3](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/collateral/company/Sandisk-HBF-Fact-Sheet.pdf#page=2)及 [FQ1’27 业绩资料 p.5](https://investor.sandisk.com/static-files/4ca97b6e-7da4-4d52-b4ac-0e80f462716f#page=5) | 早期 Gen1 每 16 die 栈 512 GB、1.6 TB/s，Gen2/Gen3 展望 >2 / >3.2 TB/s。其后披露首颗 HBF memory die 流片和次年送样预期 | 路线图、时间点与接口档位分开。简报中 LLM 比较含内部仿真。流片不能替代带 QD 及时间戳的堆栈实测。保留原资料 GB 与规范 GiB 的区别 |

已核对的 OCP PDF SHA-256 为 `307531eb8053f00cbeccbc907ddff0a9c4fe6f9d0066a077ce33b0ac99312da3`，AoU PDF 为 `f017227aa2d0324ac8ef1ff01f8387fa93c52f00d829f2196d303a2ebdec0c25`。AoU 为开发中版本，OCP 明确指定了此版本和 HBF Profile。核算打包时同时保留 188 与 192 两种来源，不从二者选择最接近期望结果的一项。

## 2　有物理测量支撑的邻近器件

| 来源 | 直接信息 | 对本项目有价值的检查 |
|---|---|---|
| [Kouchi 等，ISSCC 2020，13.5，会议资料 pp.52–53](https://static1.squarespace.com/static/6130ef779c7a2574bd4b8888/t/6148cdd35c041a37fce15718/1632161241557/2020%2BPress%2BKit.pdf#page=53) | KIOXIA 的 128 Gb、96 层字线、1 bit/cell 3D Flash，tR = 4 µs，tPROG = 75 µs | 4 µs 有低延迟 NAND 器件先例。可选择该点做介质敏感性分析，不能据此固定 HBF 栈并发或 P99 |
| [Choi 等，ISSCC 2018，20.2，会议资料 pp.67–68](https://static1.squarespace.com/static/6130ef779c7a2574bd4b8888/t/6148f579afc6e0429ddf0786/1632171394971/2018%2BPress%2BKit.pdf#page=68) | Samsung 3D NAND 读 3 µs，SSD 级 15 µs | 独立厂商的器件与控制器分层例证。不能把 15 µs 全加给感测 |
| [KIOXIA，2026-11-25，脚注 1](https://europe.kioxia.com/en-mea/business/news/2026/20261125-1.html) | XL-FLASH Gen3 原型平均读 3 µs，厂商披露对比 BiCS8 1 Tb TLC 的内部测量 | 低时延产品可行量级。缺少可比的时序边界、分位数和多通道曲线。文中 512 B 用于能效对比，不能套到这次读延迟 |
| [Suzuki 等，PVLDB 2021，p.1314](https://vldb.org/pvldb/vol14/p1311-suzuki.pdf#page=4) | XL-FLASH + FPGA 原型，物理寻址，4 KB 页，tR <5 µs。CPU 发 64 B 读约 9 µs，多 die、短于 64 B 的读达 11 MIOPS/板，PCIe Gen3 ×4 | 优先用于检查“感测一页、只返回部分”的字节与延迟边界。其控制器可只取所需片段。OCP §4.6 的 Base–Core DLU 为 4 KiB，不能直接移植该行为。XL-FLASH 系列相关，不能按文献数累计为多块 HBF 实测 |

这些资料能帮助判断 2–5 µs 是否值得探索，但产品、制程、页面、温度、接口和 ECC 不同。只有裸片单点时无法估计 tR 分布、Core 共享系数、热降频及重试尾部。输入一个已知的 tR 后测回原值，只能证明程序使用了该参数。

## 3　真正可操作的控制器对照

### 第一优先级　能复算的数值和失败案例

**Li 等，HBF-Sim，Accel-Sim 路径。** [论文 §5.2–5.4、表 4](https://arxiv.org/pdf/2609.29246v1#page=8)与[固定版本工件说明](https://github.com/jager197/accel-sim-hbf/blob/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/ARTIFACT_EVALUATION.md)。本次仅取公开表格，6 张表的 SHA-256 与[发布清单](https://github.com/jager197/accel-sim-hbf/blob/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/reference/manifest.json)一致，行数与本地登记值一致。文件核验不代表已复现实验。已知点的用途如下。

- [external_summary.csv](https://github.com/jager197/accel-sim-hbf/blob/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/reference/external_summary.csv)有 8 组。64 个唯一 4 KiB 页，每通道一个串行资源，关闭缓存，带宽设为 192 GB/s。到达间隔 10 ns、tR = 1 → 15 µs 时，HBF-Sim 的单通道完成窗 64.032 → 960.032 µs，四通道 16.080 → 240.080 µs。MQSim 对应 85.126 → 981.126、21.316 → 245.316 µs。[独立复算](external.json)的增量均为 896、224 µs，等于 64 × 14 µs / 通道数。50 µs 间隔下完成窗只增加 14 µs。两端接口有固有差异，不能按某个 tR 下的百分比替整个模型背书。
- [media_saturation.csv](https://github.com/jager197/accel-sim-hbf/blob/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/reference/media_saturation.csv)有 9 组。16 通道固定总计 32 个活跃位置为 8.738 GB/s。每通道 32 个、生产者从 256 到 512 再到 1,024 时为 69.032、138.291 和 139.285 GB/s。只比较 `array_bandwidth_gbs` 对应的介质页率，另有 returned 和 useful 字段。
- [gain_summary.csv](https://github.com/jager197/accel-sim-hbf/blob/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/reference/gain_summary.csv)和[热点数据](https://github.com/jager197/accel-sim-hbf/blob/4aa3cf469a154e4fe7ba02737a98d58eb419081a/artifact/reference/hotspots.csv)用于选择拥塞和闭环用例。GPU 的 32 B 扇区、128 B 合并项、HBF 的 64 B 命令以及 NVMe 请求均需先转换到共同页边界。不得把该论文的合并收益当成本项目 burst 的目标值。

**Zhang、Min、Kim，SK hynix America。** [2026 年预印本，§III–IV、表 III–IV](https://arxiv.org/pdf/2612.04793v2#page=4)。其 2 µs tR、每 bank 8 个 plane、每 plane 两个 latch、2 × 128 GB/s TSV、100 ns ECC 均标为假设。作者按两次不同大小传输的 ΔB/ΔT 去掉填充开销，SG3 为 3.0719 TB/s，75% 效率已作为输入。应优先复核下列能暴露错误的测试。

| 只改变的资源 | 论文的单栈结果 | 本项目如何使用 |
|---|---:|---|
| 每 AXI 端口仅 16 条 outstanding | 0.478 TB/s | 在途供给不足测试。每端口 ID 限额与每通道 MOCS 分开 |
| 每 bank 仅 1 个 plane | 0.524 TB/s | 检查感测饱和与 bank 释放。先查 OCP bank 与论文 plane 的映射 |
| TSV 降至 32 GB/s 一档 | 1.006 TB/s | 检查 Core 忙时比例和排队增长，核实每路与聚合口径 |

其冷页 2,181.4 ns、锁存命中约 181 ns、同 plane 后继约 4.18 µs 可用于核对阶段分解。只有在 ECC、路由、命令、缓存与时钟均对应时才做点对点比较。当前缺少足以确定完全一致配置和重放输入的已核实原始记录。论文作者的行业背景不改变其模拟结果的性质。

**FlashLabAE 的 HBFSim。** [论文 §3.5 表 1](https://arxiv.org/pdf/2610.23503v1#page=5)、[项目既有对照所锁定的代码](https://github.com/FlashLabAE/HBFSim/tree/8ab183cc511770649c084eb58b048aabfc60afbc)。4 µs 和并行度在论文中属于可替换假设。与 EventLab 代码不同，适合做同到达、同映射下的独立控制器交叉检验。先核对代码版本与论文工件是否一致。

- [历史微测试](../../../calibration/hbf-read-cross-model/README.md)在特定 SG1 配置、tR = 4 µs 下，两侧首次冷页 4.342 / 4.401 µs，四页同 bank 17.110 / 16.401 µs。
- [历史 LAION 对照](../hbf-accuracy-20261223/README.md#3-外部证据究竟支持多大范围)中，复用本地发令时间时页均绝对相对差约 2%。[同批同时就绪](../../../calibration/hbf-open-arrival-contention/README.md)时，IVF 与图首轮的页 P99 差异变为 +22.08% 和 +31.31%。这些试验的参数和样本范围与 E036 不同。它们说明只报低并发点很容易误导，不能作为新的独立留出集。

### 第二优先级　组件、软件端和同源对照

| 候选 | 适合回答的问题 | 应排除的推断 |
|---|---|---|
| [NANDFlashSim，作者项目](https://camelab.org/nfs/) | 已有原型验证的常规 NAND 模型，可对照 die/plane、共享总线、cache 模式及数据搬运 | 原型与 HBF 栈不同，历史校准精度不能直接传递 |
| [MQSim，FAST 2018](https://www.usenix.org/conference/fast18/presentation/tavakkol)与[源码](https://github.com/CMU-SAFARI/MQSim) | 经 SSD 验证，可按 Li 等的方法只比较串行页服务、并发斜率 | PCIe、NVMe、FTL、GC 和软件时间要剥离或分项显示，不能由 SSD 误差外推 HBF |
| [SlugLab HBFSim](https://arxiv.org/pdf/2609.09800v3#page=9)与[源码](https://github.com/SlugLab/HBFSim) | 真实 GPU 上的软件并发与延迟注入。用来检验开放到达是否遗漏反馈，已有[本地 SIFT 对照](../../../calibration/slug-hbf-anns/README.md) | 介质复用 MQSim。与 Li 等所用的 MQSim 对照有共同来源。GPU 是实机，HBF 时钟仍为模拟 |
| [HBF-EventLab](https://arxiv.org/pdf/2611.19861v1#page=13)与[原仓库](https://github.com/sjtu-epcc/HBF-EventLab) | 和 E036 做回归、覆盖及改动归因 | 本项目沿用其内核，论文也声明尚无硬件定标。同源回归不算独立验证 |
| [Tenstorrent AoU RTL/UVM](https://github.com/tenstorrent/tt-oca-harness-aou) | 可在审查后核对通用打包、跨 flit 和流控 | 公开说明为开发中 Basic Profile。先确认 HBF 扩展和各字段差异，不直接充当 HBF Profile 或硬件参考 |
| [HBXim/HBFSim](https://github.com/HBXim/HBFSim) | 异构内存架构候选，留待完成依赖、时序和原始输出审计 | 目前不计入独立数值证据 |

## 4　可以借鉴的 HBF 应用论文

| 来源 | 适用范围 | 不能这么用 |
|---|---|---|
| [Ko 等，Characterizing and Exploiting Dense Retrieval on High Bandwidth Flash，§IV-C 表 II](https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf#page=4) | 512 GiB、16×4×16、两页缓存，检索场景的顺序、随机、依赖链和页利用率。2.72 µs 是按 SG2 饱和反推的名义值 | 用它调 tR 又拿 SG2 峰值验收会循环论证。不能当独立器件测量 |
| [HAVEN，Fig.8(d) 与 §4](https://arxiv.org/pdf/2603.01175v1#page=5) | 面向 ANN 的子阵列、功耗和近存重排设计。30 W/栈、HBM2E 兼容的 460 GB/s/栈为设计假设 | 不能把另一种封装的峰值与 OCP SG3 做同配置绝对误差，也不能把 30 W 当成 HBF 额定功耗 |
| [SlipStream，§II、表 I](https://arxiv.org/pdf/2611.14776v1#page=3) | 20 µs 是 SM 发起到使用的延迟，包含感测、控制器和纠错，适合计算系统在途数据 | 不能将它直接当作纯 NAND tR，再另加相同控制器与 ECC 费用。此处仅为同数值异口径的例子，不推断项目旧常量的历史出处 |

## 5　结论如何表述

建议把三层结果分栏发表。第一栏给出规范要求、通过的正常读用例和明确未覆盖的事件。第二栏分别量化跨实现偏差、假设变化造成的瓶颈切换与已知不一致。第三栏列出邻近器件实测及实际适用范围。只有取得同配置 HBF 整栈的独立数据后才加入第四栏“物理预测误差”。多篇论文共享峰值、时序输入或后端时，在表中标注同一来源。
