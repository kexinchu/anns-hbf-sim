# 硬件参数与证据边界

2026-12-24 UTC 查阅公开材料。核对以下命题时，区分作者配置、规范语义、厂商产品口径及实测。没有找到这组 512 GiB 单栈 SG3 在给定请求流、端口与调度下的完整芯片曲线。

| 证据 | 本轮用途 | 不能推出的结论 |
|---|---|---|
| SK hynix 作者 Zhang、Min、Kim，[论文 v2 §III-C](https://arxiv.org/pdf/2612.04793v2#page=3) 和 [Table III](https://arxiv.org/pdf/2612.04793v2#page=4) | 同 bank 不同 plane 的感测重叠，TSV 仍会排队。论文将 8 plane、每 plane 双 latch、2 µs 感测、100 µs 编程、1 ms 擦除与 TSV 参数列入假设。对应 8 路及写擦敏感性 | 没有提供这些参数的独立芯片标定。读并行不保证写擦也能 8 路并行 |
| [OCP HBF v0.7.0 §5.3.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=57) 和 [§5.4.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=58) | 同 bank 缺失有在先读约束。1 路保留原 E039 严格仲裁实现。规范把写第 0 页与自动擦除联系起来，因此单列目标组自动擦除压力项 | 1 路仅测试该项约束。本文的 8 MiB 回收组来自本仓库几何，不能解释为规范固定擦除粒度 |
| [OCP §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118) | 刷新与读不得同时向同 die 发令。模型排空该 die 上已发读并在本轮复制时禁止新读，保留通道 FIFO | 整轮排他、交错时间、读数阈值和片上拷贝代价均为情景条件。厂商尚未确认这套实现 |
| [SK hynix 发布说明](https://news.skhynix.com/en/hbf-at-fms-2026/) 与 [Sandisk HBF Fact Sheet 第 2 页](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/collateral/company/Sandisk-HBF-Fact-Sheet.pdf#page=2) | 前者描述开放规格最高 3 TB/s，后者给出首代 16 die 堆栈 1.6 TB/s 的读带宽口径。用后者作不同产品预算下的必要界 | 两条记录的目标配置不同，均不能验证当前 ANNS 性能。没有把两者平均或视为误差 |
| [HBFSim §性能敏感性与图 9](https://arxiv.org/pdf/2610.23503#page=9) | 另一套模拟器在 256 plane、4 µs 下出现约 0.26 TB/s 的介质上限。只对照 256 × 4,096 B / 4 µs = 0.262144 TB/s 的量纲 | 不同工作负载、几何和调度，无法据此拟合本模型的 8 路参数或直接为 38k 背书 |

E039 每个窗口的 1,024 个请求共有 47,347,499,008 B 载荷。单栈 38k 要求 1.757036096 TB/s。若按 1.6 TB/s 且没有任何损耗，至多 34,603.73 QPS。达到 38k 至少需把载荷削减 8.94%，且这只是必要条件。首代产品预算和论文 SG3 架构应始终分开。

要把以上条件结果变成硬件预测，应让同一控制器依次做同 plane、同 bank 不同 plane、跨 bank 和跨 die 的冷读，固定通道和缓存，记录从首条命令到每条末拍的分布。独立记录 SQ/CQ 在 1 和 10 µs 滑窗内的吞吐与信用回收，变更 QD 和 HBM 并发评分。最后在同 die 注入已知数量的写擦，核对整组排空、暂停开销、介质错误及最后一次返回。保留独立查询窗口做盲测。
