# MQSim 与当前 HBF 模拟器的 NAND 建模范围

2026-12-28 UTC · T222 · [离线复核](check.py) · [原始统计复算值](checked.txt)

**论文主路径使用 HBF-EventLab 和项目的 SG3 整页调度。** MQSim 曾经通过 SlugLab 适配器独立运行。两者都在命令、资源和事件层面模拟 NAND。当前论文读路径给定基本感测时间，从访问地址和有限资源计算等待、并发及交付时间。它没有从电荷、阈值电压、磨损或原始误码推导一次读的耗时。

## 哪条路径实际运行

[版本](../../../pins.json)固定 HBF-EventLab be69dfa，构建时由[主工程](../../../CMakeLists.txt#L20)生成协议扩展，旧 ANNS 快速模型只保留为可选示例。[E039 当次的调度源码](../../../experiments/E039_gpu-ftl-sg3/results/stable-001/raw/source/src/anns_sg3_replay.cpp#L118)负责整页快速路径，复用 EventLab 的事件队列、地址与资源、缓存和传输。该专用路径合并整页的拍事件，另有自己的队列调度，与通用协议实现的逐事件一致性只在抽样上验证。[E038 对照](../../../experiments/E038_anns-sg3-replay/README.md)

后续 [E046](../../../experiments/E046_motivation-sg3/code/build.py#L2)从归档设备源码增加计数，[E047](../../../experiments/E047_h200-comparison/code/build47.py#L3)保留设备段并更换应用调度。[E050](../../../experiments/E050_serial-sharing/code/clock.py#L16)、[E055](../../../experiments/E055_recall-h200/code/replay.py#L4) 和 [E057](../../../experiments/E057_tuned-recall/code/replay.py#L4)使用 E047 二进制。[E053](../../../experiments/E053_slot-flow/code/replay.py#L22)、[E054](../../../experiments/E054_subslots/code/build.py#L4)、[E056](../../../experiments/E056_phase-prefetch/code/build.py#L4)也沿用该 SG3 读设备，调整批次或接收槽。不能把不同应用路径的 QPS 混作同条件对照。

| 层次 | 我们已模拟的行为 | 证据边界 |
|---|---|---|
| 地址和并发 | [SG3 地址译码](../../../src/sg3_profile.hpp#L9)将 16 通道 × 4 die × 4 公开 bank 映射到 256 个公开 bank。每个 bank 进一步拆到 8 个 plane，物理键含块和行。 | 八路条件允许最多 2,048 个独立占用位置。严格条件合并为 256 个仲裁位置。两种配置共用物理页映射。 |
| 冷读、热读和返回 | [读调度](../../../src/anns_sg3_replay.cpp#L110)先查缓存，未命中申请填充槽及仲裁资源，经历感测、共享 Core 链路排队、传输及传播，再释放资源。之后解码、出口排队、链路回传、回收读 ID。 | [参数](../../../src/sg3_profile.hpp#L37)中感测和解码时间外部指定。2 µs 是主情景，ECC 用 100 ns 解码时延表示。未按错误位数执行纠错和重读。 |
| 可写介质与静态索引 | [通用介质](../../../vendor/EventLab/src/runtime/nand_media_state.cpp#L9)记录页、擦除次数、块内顺序编程和不可用块。 | [SG3 静态映像](../../../scripts/sg3_read_overlay.py#L102)按地址生成页数据标记，禁止直接编程和擦除。真实向量、距离和有序答案有[独立核验](../../../experiments/E039_gpu-ftl-sg3/verification/review.md)。 |
| 维护与可靠性 | [E040](../../../experiments/E040_sg3-sustain/README.md)另由[迁写事件](../../../src/sg3_refresh.hpp#L96)模拟 die 排空、读源页、共享 Core、100 µs 编程、切换、等待旧引用释放和 1 ms 擦除。另有[定向故障、重试和保持期选项](../../../src/rolling_page_server.cpp#L205)。 | E040 为指定刷新情景，一颗 die 至多接一项任务。触发阈值、排他性、并行写擦均有假设。未在上述只读 QPS 中运行完整 GC、磨损均衡、持续更新和自然故障过程。另一工作树的 E058–059 使用更新的 EventLab R2 维护模型，不能反推本树读路径已启用该模型。 |

## MQSim 论文与代码实际覆盖什么

[FAST ’18 原论文 §4 和附录 A.2](https://www.usenix.org/system/files/conference/fast18/fast18-tavakkol.pdf)研究多队列 SSD，重点包括 NVMe/SATA、稳态预处理、缓存、FTL、GC、磨损均衡和端到端响应。四款实机 SSD 在论文真实负载上的平均响应时间误差分别为 8%、6%、18%、14%。这些数据没有验证 HBF。论文 PDF SHA-256 为 `6af7582801be37c91448df2fd032876209cf99e4ea10ab5e06998b3e1a2dbc99`。

核对官方源码 [51f0f2d](https://github.com/CMU-SAFARI/MQSim/tree/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16)，与本项目固定的 SlugLab 子模块一致。

- [Flash_Chip.h](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/nvm_chip/flash_memory/Flash_Chip.h#L85-L113)按闪存种类、页号和命令查表，附加就绪信号延迟。[Flash_Chip.cpp](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/nvm_chip/flash_memory/Flash_Chip.cpp#L114-L185)占用 die 并登记完成事件，读写擦更新[页逻辑地址元数据](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/nvm_chip/flash_memory/Page.h#L10-L36)。读时延取决于输入时序参数。
- [ONFI 接口](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/ssd/NVM_PHY_ONFI_NVDDR2.cpp#L189-L308)处理命令、数据与总线状态。[多平面组命令](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/ssd/TSU_Base.cpp#L72-L115)在同一 die 上按不同 plane 和 PageID 约束合并。它与 HBF 同 bank 下不同地址独立感测的语义不同。
- [SlugLab 几何](https://github.com/SlugLab/HBFSim/blob/696cc8418e2d2375cdfd249ca5833dfd97e1e0f2/src/ucie/bank_layout.cpp#L27-L45)将一个 HBF bank 映射为一颗单 die 单 plane 的 MQSim chip。[适配器](https://github.com/SlugLab/HBFSim/blob/696cc8418e2d2375cdfd249ca5833dfd97e1e0f2/src/mqsim_adapter/mqsim_online.cpp#L116-L164)启用理想映射并关闭预处理。仅提高 MQSim 总线速率还受原版[整数时钟换算](https://github.com/CMU-SAFARI/MQSim/blob/51f0f2d3fed92d88ef4a0fa61a38024b07bf9d16/src/exec/SSD_Device.cpp#L95-L97)限制。不能据此验证八路并行或 3 TB/s。

## 39k 读路径到底用了多少 NAND 并发

[列表顺序 GEMM](../../../experiments/E039_gpu-ftl-sg3/analysis/order-001/summary.csv)两遍各 1,024 个请求，每遍 11,559,448 页，感测次数与页数相同，缓存零命中。按两遍总时间得到 39,461.79 QPS，每问 46,237,792 B，物理返回 1.824626 TB/s。按感测、Core 排队、32 ns 传输和 2 ns 传播的累计占用时间除以总时长，平均占用 915.83 个仲裁位置，峰值 1,758。该值含等待及传输，不能按同时感测数或硬件实测值解读。

[E040 的并行敏感性](../../../experiments/E040_sg3-sustain/analysis/result-002/summary.csv)采用 E039 原无侧表的 **100 页轮转**，与上述普通顺序分列。每组固定 2 µs、相同读量、无维护，只改仲裁。

| 每个公开 bank 的独立位置 | 总位置 | 模拟 QPS | 物理返回 TB/s |
|---:|---:|---:|---:|
| 8 | 2,048 | 38,506 | 1.780 |
| 4 | 1,024 | 30,313 | 1.402 |
| 2 | 512 | 19,825 | 0.917 |
| 1 | 256 | 10,682 | 0.494 |

零命中且每页至少占用 2.034 µs 时，严格仲裁上限为 256 × 4,096 B ÷ 2.034 µs = 0.515524 TB/s。按相同读量最多 11,149 QPS。38k 需要 1.757 TB/s 和平均至少 872.51 个位置，持续 3 TB/s 至少需要 1,489.75 个。该必要条件不保证实际吞吐。未将严格条件下的轮转实测当作普通列表重跑结果。

[SK hynix 作者论文 §III-C 与表 III](https://arxiv.org/pdf/2612.04793v2#page=4)给出了独立 plane、双 latch、2 µs 与 TSV 配置，并标明假设。[OCP v0.7.0 §5.3.1 第 57 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=57)规定了同 bank 未命中与先前读的关系及感测顺序。要声称八路符合具体实现，需要交代公开 bank 与内部资源的关系、先前读的完成点、缓存槽数量和释放时机。严格对照也仅检验该项约束。

## 已有外部对照和下一步

1. [旧 SIFT1M 适配器运行](../../../calibration/slug-hbf-anns/README.md)在串行时两端每次感测随 tR 增加的幅度一致。窗口 64、tR 2.720 µs 时，8 个 IVF 查询分别耗时 0.535 和 0.299 ms，图查询耗时 1.695 和 1.044 ms。缓存命中行为、传输与终点不同。这些差距不能直接解释成硬件预测误差。[另一次维护对照](../../../calibration/slug-hbf-maintenance/README.md)表明发布与源擦除结束也必须分开比较。
2. [E037 公开数据复算](../../../experiments/E037_hbf-sg3-validation/analysis/verified/service.csv)的 8 个页服务点来自另一组对照。与公开 MQSim 表格相比，改变感测时延后的时间增量吻合，绝对窗口最大相对差 23.188%。[SK hynix 降配对照](../../../experiments/E037_hbf-sg3-validation/coordinator/README.md#L51)在读 ID、单 plane、TSV 限制下能跟随瓶颈变化。均属模型间一致性证据。
3. 优先用相同物理地址、到达时间和完成定义对齐单位置冷读、同页热读、同 die 不同 plane 同页号及异页号、跨 die 共享链路和读写擦冲突。分别记录命令到达、感测、数据输出、释放与主机可见时间。外部模型不支持的条件独立列出。然后在新的普通列表基线上交叉验证 1/2/4/8 路与 2/3/4 µs，加入时延分布、重读与维护排空。当前不建议替换 HBF 协议后端。

本次只核阅源码、文献和已归档计数。未执行 MQSim、未新增性能运行、未修改主稿或模拟器。运行 `python3 -B -S docs/research/mqsim-nand-20261228/check.py` 可从项目根目录复算数字。
