# E053 · 改变 SPANN 双槽分界和下一批路由时机

**两块同样大小的接收区，先填满一块再填另一块，会让第一组到得太晚。** 保留两个 2 GiB 槽，按列表顺序把首组定为 327,680 或 393,216 页，剩余页进入第二槽。允许已准入的下一批优先做路由。配合同名单的 GEMM 头搜索与 FP32 短名单复排，1.25 GiB 首组主计价得到 **43,055 QPS、1,924.59 GB/s 有效带宽、81.19% 供数时间**，1.50 GiB 也达到 42,974 QPS。两者差距仅 0.19%。固定普通 FP32 路由，在 1.50 GiB 上联合调整分界与调度得到 39,528 QPS。基线为 38,955 QPS。

[中文报告](analysis/report.md) · [全部配置](analysis/main.csv) · [两遍结果](analysis/passes.csv) · [GPU 配对](analysis/gpu-cost.csv) · [逐组空档](analysis/gaps.csv) · [计价上界](analysis/bound.csv) · [运行清单](analysis/runs.csv)

配对 GPU 计时保留更高的每批费用后，1.25 GiB 为 **43,040 QPS、1,923.90 GB/s**，1.50 GiB 为 **42,966 QPS、1,920.59 GB/s**。每组额外控制费从 2 提至 20 µs，两组仍在 42k QPS 以上。

## Objective

T194，回应 [E039 的 F409](../E039_gpu-ftl-sg3/analysis/slot-gaps.md)。等槽占原无回传时间的 81.30%。检验提前完成首组精排何时能缩短总时间，并检查精排与 HBM 写入争用会抵消多少收益。

## Hypothesis & falsification

[H083 主方案](configs/protocol.md)以两遍合并 QPS 和有效带宽均超过 38,955.22 与 1,741.31 GB/s 为准，同时要求 7 GiB、平均响应不超过 10 ms、完整有序 Top-10 不变。2 TB/s 单列为附加目标。固定每问有效字节后 QPS 与带宽成正比，不能当作两份独立证据。初次分界扫描出现路由被推迟后，增加[路由时机消融](configs/admission.md)和[补点](configs/front-extra.md)，均在同一有限轨迹上选参。

## Setup

目标为 H200 级计算计价与 SG3 只读 HBF 模拟。16 × 192 GB/s，2 µs sense，独立 plane，GPU 接收 3 TB/s，HBM 4.8 TB/s，4 KiB 整页，滚动 QD 20,000，GPU 读侧 FTL。两个接收槽各 2 GiB。W2 闭环，单条 GPU 计算流，独立提交与回传。无选择性返回，无刷新、故障和外部排队。运行在 Linux、Python 3.12.3、CUDA 12.9、CuPy 13.6、RTX 4060 Laptop、驱动 595.99.02 上。目标 GPU 与 HBF 的端到端结果均为模拟。GPU 实测只验证发布、精排、增量定价和答案。硬件运行前分别获取 E031 CPU 锁或 30M GPU 锁，外部源文件与编译依赖见每次运行 SHA-256 清单。

## Dataset / workload

LAION 30M，512 维 FP16。每遍原 [E038 输入](../E038_anns-sg3-replay/input/contract.json)的 1,024 条固定查询，共 16 批，每批 64 条。沿用预先选定的 93/38 主辅列表，原始种子与全库真值不变。每遍 11,559,448 页、49,491,635 个查询和记录的评分对、45,773,152,256 B 有效向量，Recall@10 为 9,742/10,240。两遍使用同一查询流，不能视作独立样本。未分发原向量。来源与限制沿用项目内归档。

## Baselines

[E039 普通 FP32 和 GEMM](../E039_gpu-ftl-sg3/analysis/order-method.md)均按列表顺序。普通和 GEMM 的 93 个主头、38 个辅助头、种子及物理页完全相同。单换 GEMM 的历史对照为 39,461.79 QPS。本轮 [base-002](results/base-002/raw/console.log)两种路由各跑两遍，与原门铃、ACK 顺序、组时钟逐字节一致。控制组的前端已在最早时刻启动，改优先级不会生效。

## Methodology

- [GPU 分界实现](code/gpu_cut.py)在原区间截取核里改分界及落位偏移。物理页不变，第二段第一个落位为槽 B 的第零页。两个槽仍须按世代独占，收齐后才能精排，精排完成后才能重用。
- [完整协议重放](code/replay.py)只去掉首段必须等于槽容量的检查。其余逐页时序来自 E046 完整 EventLab 时钟。[路由优先](code/admit.py)只在 W2 窗口有已准入而未规划的批时先处理该批，不读取未来事件。
- [计费](configs/pricing.md)保持原每批的评分、CQ、归并、发页与通知费用总和，按原首段移动的页数重分组，改变分界后每组加 2 µs 串行控制费。按写入与评分实际重叠计算争用。[GPU 配对校准](configs/calibration.md)另查增量收费和 10 倍控制费。HBM 忙态参数是目标模型假设。
- [真实 GPU 核查](results/score-003/raw/stats.json)使用 E039 冻结 CUDA 代码和 LAION 实载荷，执行 4 个分界、两遍全部查询，重算 81,920 个有序结果键，逐项比对 ID 和分数。GPU 评分夹具的设备峰值为 6.163 GiB，原在线驻留估算 6.091 GiB，仍在 7 GiB 内。计时区间不含离线载荷准备。
- QPS 取 2,048 除以合并墙钟秒数，乘每问 44,700,344 B 得有效带宽。有效字节按每批实际参与打分的不同向量 ID 计。所有物理回传均按 4 KiB 页计。任一通道供数为发送时间并集占墙钟比例。通道平均占用除以 16 倍墙钟。平均和 P99 由每批准入至最后一组结束计算，32 批的经验 P99 等于最大值。

## Reproduction

已有归档从仓库根目录按以下顺序复算，前四行不运行硬件测试。制图使用本机已有绘图依赖。完整运行的输入、环境、锁和依赖见 [运行清单](analysis/runs.csv) 和各次 run.json。重测请使用新的运行编号和未占用的外部输出目录，并同步更新分析与校准代码中明确依赖的编号。命令行中的 {raw} 由记录器替换。需要 GPU 时先加载 E047 的环境。

```bash
E=experiments/E053_slot-flow
.venv/bin/python -B "$E/code/summarize.py"
.venv/bin/python -B "$E/code/paired_cost.py"
.venv/bin/python -B "$E/code/bound.py"
.venv/bin/python -B "$E/code/paired_plot.py"
```

GPU 和 CPU 独立留档。先执行 gpu-cut 和 score，再执行 base、split、edges、plan、cross 和使用实测数据的 calibrated、priority、[small](configs/small-fit.md)。CPU 重放以确定性方式重建输入并对照 GPU 命令完整哈希，未把离线准备时间计入在线阶段。原始命令、门铃、ACK 在各组 config.json 的 external 路径，指纹见同组逐遍 receipt.json。早期 [screen.py](code/screen.py) 是仅用于试探分界的近似估算，没有参与任何表格、选优阈值或正式结论。

## Results

[全部结果和失败记录](analysis/report.md)提供逐项对照。原路由单改为 393,216 页分界使吞吐降至 37,687 QPS。加路由优先才恢复至 39,528 QPS。GEMM 相同两种调度得到 40,616 和 42,974 QPS。进一步改变到 327,680 页主档得到 43,055 QPS。

## Analysis

原策略在就绪精排队列非空时推迟下一批前端。分界前移让第二组更大，前一批精排更可能跨过下一批首组到齐时刻，形成新的空档。把已获准入的前端及时排进同一计算流后，GPU 显式等待减少，同时精排与回写的 HBM 争用变重。两类开销分别见 [GPU 与链路账单](analysis/main.csv)。最小首组 1.25 GiB 的调度对照中，GPU 显式等待均为 19.53 µs/批，争用费从 506.44 降至 422.43 µs/批，解释全部约 84 µs 的净收益。模型仅对精排核心与回写重叠收取 HBM 争用费，未另收前端路由与回写争用。

## Conclusion

在该只读模拟和固定查询上，FP32 联合改变分界与路由优先级可小幅越过原基线，GEMM 联动效果更大。2 TB/s 目标未达。仅改两段执行顺序仍受现有回写竞争和冷启动的共同约束，不能直接外推为实物 H200 的吞吐上限。

## Verification

T195 由 reviewer 单独核查输入、控制、命令、完成、质量、时钟和计费上界。见[独立复核](verification/review.md)。

## Next steps

需要独立查询集和更长流量窗口检查对切分点的敏感性。若继续追求 2 TB/s，优先验证改变精排读取或回写竞争模型后的净收益。维持主模拟器、已有实验和 G3 状态不变。
