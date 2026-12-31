# GPU + VRAM + HBF 上的近似最近邻检索

## Current State

2026-12-31 UTC。已提交模拟器源码、实验登记和论文设计章。`results/` 改为只跟踪小型 provenance；大数组留在本地，清单见 [experiment-raw-local.md](manifests/experiment-raw-local.md)。导航仍见 [地图](docs/MAP.md)。未改实验结论。G3 HOLD。

2026-12-31 UTC。仓库导航已补：[地图](docs/MAP.md)、[设计谱系](docs/DESIGN_LINEAGE.md)、[src 分类](src/README.md)。实验目录、冻结源码和原始运行保持原位。主检出与 2b70 从 E028 起编号重叠，引用须写完整路径。未改模拟器、论文或实验结论。G3 HOLD。

2026-12-29 UTC。[T237 设计细化计划](docs/research/fast28-design-details-20261229/README.md) 经 Designer 推演、Reviewer 三轮独审通过。沿 T236 三小节细化供数、刷新与回收。[两页示例](docs/research/fast28-design-details-20261229/walkthrough.pdf)已复算，未改正式稿。新联合对照、跨代安全与稳态服务尚待验证。G3 HOLD。

2026-12-29 UTC。[T236](docs/research/fast28-design-merged-20261229/README.md) 已将设计合为第 4 章并同步到[主稿](paper/main.pdf#page=3)。§4.1 系统概览、§4.2 读取与评分重叠、§4.3 读刷新干扰。图 2 暂时占位。正式目录验证通过，G3 HOLD。

2026-12-29 UTC。[T235 设计稿](docs/research/fast28-design-20261229/README.md) 已按 T234 的两项挑战完成 §4、图 2 占位和 §5。[整稿预览](docs/research/fast28-design-20261229/preview.pdf)含 §3.3 两句可选过渡，另有[只新增设计的版本](docs/research/fast28-design-20261229/design-only.pdf)。独审通过，两个版本均通过构建和归档检查。正式稿仍为 T233，待作者审定。无新性能结果，G3 HOLD。

2026-12-29 UTC。[T234 论文设计计划](docs/research/fast28-two-challenges-20261229/README.md) 已完成独立调研与两轮审阅。按作者意见，主线为如何将 HBF 的带宽转化为 ANNS 持续服务能力。两项挑战是带宽利用和读刷新干扰。索引与并发取舍归入第一项。仅制订计划，论文未改，无新性能运行。G3 HOLD。

2026-12-29 UTC。[T233](docs/research/fast28-a1-a2-20261229/README.md) 已将作者确认的两处补充同步到[正式稿](paper/main.pdf)。§2.2 说明页内读取范围和对齐要求，§3.1 补充模拟通道速率和 GPU 总接收上限。独审、构建和渲染核对通过。无新实验，G3 HOLD。

2026-12-29 UTC。[T232 论文修改计划](docs/research/fast28-revision-plan-20261229/README.md) 已根据[作者补充](paper/README.md#补充信息)梳理现有证据。建议在 §2.2 和 §3.1 分别明确读取粒度和模拟速率，后续验证 HBM 配额下索引与并发的联合选择。仅作计划，论文工作副本未改，无新性能运行。G3 HOLD。

2026-12-29 UTC。[E062](experiments/E062_fine-prefetch/README.md) 完成并通过[独立核验](experiments/E062_fine-prefetch/verification/review.md)。64 MiB 分块时，按下一块就绪调节预取由固定深度已测峰值 39,196 提高到 41,020 QPS。保留折算开销、去掉每新增块 2 µs 的保守下限时为 42,073，仍低于原 1 GiB 的 43,205。G3 HOLD。

2026-12-28 UTC。[论文目录](paper/README.md)已与 [HBF-ANNS-FAST28](https://github.com/kexinchu/HBF-ANNS-FAST28) 对齐。以当前 `paper/` 为准，GitHub 只含论文源码、图表和 PDF。研究笔记留在本仓库。G3 HOLD。

2026-12-28 UTC。[T229](docs/research/fast28-split-20261228/README.md) 已将[主稿](paper/main.pdf)拆为第 2 章背景和第 3 章研究动机。两项观察各占一节，§3.3 连接索引所占容量与刷新影响下的复用时机。独审、构建依赖和四页渲染比对通过。无新性能运行，G3 HOLD。

2026-12-28 UTC。[T228](docs/research/fast28-background-challenges-20261228/README.md) 已按背景、动机、挑战重排[主稿](paper/main.pdf)第二节。两项观察与图表保留，旧 §2.2 的双缓冲与独立实验移入设计材料。独审和四页渲染比对通过。未启动性能测试，G3 HOLD。

2026-12-28 UTC。[E061](experiments/E061_nand-mqsim/README.md) 接入 MQSim。E039 普通列表与计价不变，八路 2 µs 合并 39,824.50 模拟 QPS，严格同 bank 10,800.66，传统多平面 9,438.44。[独审](experiments/E061_nand-mqsim/verification/review.md)通过，未标定硬件或长期维护，G3 HOLD。

2026-12-28 UTC。[T224 第二节](docs/research/fast28-section2-20261228/README.md)已写入[主稿](paper/main.pdf)。保留图 1 与表 1、表 2，新增表 3 和观察 2，区分候选页到齐、GPU 评分与缓冲区复用。独审、存量复算及四页渲染比对通过。无新性能运行，G3 HOLD。

2026-12-28 UTC。[T223 刷新讨论](docs/research/fast28-refresh-20261228/README.md)核对 FLINT、HBFresh 和 E033。截图匹配每物理块百万次前台感测，十万档单列。配对分析通过独立复核。主稿不变，无新性能运行，G3 HOLD。

2026-12-28 UTC。[T222 核查 MQSim 与 SG3 的 NAND 建模范围](docs/research/mqsim-nand-20261228/README.md)。主时钟使用 HBF-EventLab，MQSim 为独立对照。E039 普通顺序平均占用 915.83 个仲裁位置。严格同 bank 在相同无命中读量下的模型上限约 11,149 QPS。后续在普通顺序下交叉核对并行度与 tR。未改论文、模拟器或实验记录。

2026-12-28 UTC。**论文基线为 [paper/main.pdf](paper/main.pdf) 对应的 [LaTeX 源码](paper/main.tex)及当前引用文件。** [T214](tasks/T214.yaml) 已按作者授权将 T201 引言和表 1、T213 图 1 和表 2 及 Observation 1 [合并并复核](docs/research/fast28-sync-20261228/README.md)。后续先检查作者在主稿上的新改动，完成后重建主 PDF。保留两份单项预览供追溯，G3 HOLD。

2026-12-28 UTC。[T213 第一条观察](docs/research/fast28-obs1-20261228/v3/changes.md)以持续供数为主，独立审阅通过。[双栏稿](docs/research/fast28-obs1-20261228/v3/preview.pdf)在 §2.1 对照五种串行适配的同组指标，供数时间占比最高为 41.23%。待作者确认逐句稿。未修改 paper/、实验记录或 G3 HOLD。

2026-12-28 UTC。[E057](experiments/E057_tuned-recall/README.md) 独立调批已完成并通过[独审](experiments/E057_tuned-recall/verification/review.md)。按用户要求更新[主图](experiments/E055_recall-h200/figures/recall-qps.pdf)，[原图](experiments/E055_recall-h200/figures/recall-qps-b4.pdf)保留。BANG 全部 B160，其余逐搜索配置选批宽。7 GiB、L0/W1、均值 ≤10 ms、实得召回 ≥95% 时，CAGRA-style 34,963、SPANN 26,706、BANG 25,474 模拟 QPS。完整[阈值表](experiments/E057_tuned-recall/analysis/at95.csv)。应用费用来自模型，未改论文。

2026-12-28 UTC。[E056](experiments/E056_phase-prefetch/README.md) 完成并通过[独立核验](experiments/E056_phase-prefetch/verification/review.md)。四槽限三组固定全速 43,205 QPS。预设 2 µs/组的动态保护仅多 3.43 QPS，逐组计入本机控制开销后，简单调速和水位保护分别为 43,165 和 42,998 QPS。保留固定方案。无新增调度成本的模拟上界为 1,991.27 有效 GB/s。G3 HOLD。

2026-12-28 UTC。[E055](experiments/E055_recall-h200/README.md) 完成并通过[独立核验](experiments/E055_recall-h200/verification/review.md)。LAION-30M 六种方法共 116 个配置，固定 B4/W1、7 GiB、H200 级与 SG3 只读模型。实得 Recall@10 ≥95% 时 SPANN 34 头为 4,959 QPS。[曲线](experiments/E055_recall-h200/figures/recall-qps-b4.pdf)未同步到论文。T201 保持待确认，G3 HOLD。

2026-12-28 UTC。[T201 表 1 提案](docs/research/fast28-table1-20261228/README.md)已通过独立复核，待作者确认。[预览](docs/research/fast28-table1-20261228/preview.pdf)保留原稿，在引言末尾说明 30M 时显存与主存的总容量限制及实测 NVMe 未达标的情况。模拟 HBF 读取为 720 QPS、均值 9.11 ms。[三处截图差异](docs/research/fast28-table1-20261228/audit.md)已记录。未改 paper/，无新实验，G3 HOLD。

2026-12-28 UTC。用户确认 T199。[T200](tasks/T200.yaml) 已将 16 组逐句稿同步至[论文工作稿](paper/main.pdf)。保留独立[证据页](paper/working.pdf)，未改变实验结论或 G3 HOLD。下一步由作者完善正文，联合调优的性能收益仍待验证。

2026-12-28 UTC。[T199 中英逐句提案](docs/research/fast28-problem-20261228/changes.md)和[评审记录](docs/research/fast28-problem-20261228/review.md)待作者确认。开篇聚焦 HBF 的适用条件、筛选索引与并行读页对 HBM 的共同需求。读刷新属于持续服务约束。未改 paper/，没有新实验，G3 HOLD。

2026-12-28 UTC。[T198 写作材料](paper/writing.md)与[英文工作页](paper/working.pdf)已整理。FAST ’28 引言从显存配额、读依赖和接收空间切入，E050 同批与各自调批并列，E039 单列流水的等槽证据。闭环模拟未证明在线稳定到达率。按初版 CFP 保留作者正文入口，后续先完成引言和背景原稿，再补同预算的后端对照。未改 G3 HOLD。

2026-12-27 UTC。[E054 多槽回收](experiments/E054_subslots/analysis/report.md)完成，[T197 审核](experiments/E054_subslots/verification/review.md)通过。与 E053 两槽相比，4 个 1 GiB 槽限 3 组同时活动，43,205 QPS、1,931.26 GB/s、81.42%，仅快 0.38%，P99 略高。8 槽限 3 组为 43,101 QPS，P99 为 3.335 ms。性能测量仍预留 4 GiB，缩池只验证落位。G3 HOLD。

2026-12-25 UTC。[E053](experiments/E053_slot-flow/README.md) 由 designer 完成并通过 [reviewer 独立核验](experiments/E053_slot-flow/verification/review.md)。B64/W2 只读模拟，快速路由、1.25 GiB 首组和下一批路由优先，附加 GPU 校准后由 38,955 提高至 43,040 QPS，供数从 73.32% 提高至 81.16%。保持 95.137% 召回和 7 GiB，有效带宽 1,923.90 GB/s，未达 2 TB/s。G3 HOLD。

2026-12-25 UTC。[E039 供数空档复算](experiments/E039_gpu-ftl-sg3/analysis/slot-gaps.md)通过[T191 独审](experiments/E039_gpu-ftl-sg3/verification/slot-gap-review.md)。双槽 B64/W2 的无回传时间中，81.30% 在等 GPU 释放整槽。复用既有只读时钟，未改模拟器，G3 HOLD。

2026-12-25 UTC。[E052](experiments/E052_bang-b160/README.md) 已完成并通过[独立复核](experiments/E052_bang-b160/verification/review.md)。同为 B160/W1，BANG 的 L0、L1 为 25,474、24,553 QPS，E050 SPANN 为 26,191、27,127。仅看六个完整批次，L0 排名受标定波动影响，L1 仍由 SPANN 领先。

2026-12-25 UTC。[E050](experiments/E050_serial-sharing/README.md) 已完成，[独立核验](experiments/E050_serial-sharing/verification/review.md)通过。统一 H200 级与 SG3，LAION 30M 固定 1,024 个请求，W1、无流水，7 GiB、95% 召回门槛和平均 ≤10 ms。在线目录计费后 BANG 在各自选优时仍领先，L0/L1 分别为 38,721/36,842 QPS，SPANN 为 26,191/27,127 QPS。固定 B128 两级都由 SPANN 领先。动机图使用此版本，G3 维持 HOLD。

2026-12-24 UTC。按用户定义更正强基线。[E049 无流水对照](experiments/E049_original-serial/README.md)通过[独立核验](experiments/E049_original-serial/verification/review.md)。LAION 30M、H200 级 + SG3、7 GiB、同一 95% 召回门槛，W1 且不重叠取页与应用计算。10 ms 平均内原始 SPANN B160 为 27,127 QPS、867.28 GB/s、实际回传时间占 41.52%，固定 B64 为 21,647 QPS。E039 的 38,955 QPS 是项目优化版。G3 维持 HOLD。

2026-12-24 UTC。[E047](experiments/E047_h200-comparison/README.md) 已完成并通过[独立复核](experiments/E047_h200-comparison/verification/review.md)。H200 级 + SG3 同硬件，7 GiB，LAION 30M，1,024 条固定查询，Recall@10 95%–95.3%，10 ms 闭环均值下 BANG B448/W1 为 41,887 QPS，原始 SPANN B80/W2 为 30,146 QPS、1,016.82 GB/s、供数 47.75%。E039 SPANN 优化版 B64/W2 复测为 38,955 QPS、1,741.31 GB/s、73.32%。不同的响应约束会改变排序。BANG 只有三个批次观测。G3 维持 HOLD。

2026-12-24 UTC。[E046](experiments/E046_motivation-sg3/README.md) 复测原图 84 档并通过[独立复核](experiments/E046_motivation-sg3/verification/review.md)。在 95% 门槛下，B4/W1 SPANN 1,794 QPS、63.89 GB/s，有通道回传时间占 14.39%。E039 普通列表 B64/W2 同口径 38,955 QPS、1.741 TB/s、73.32%。GPU、布局和并发均有差异。保持 G3 HOLD。

2026-12-24 UTC。按用户明确的目标，更新 [FAST 2028 论文主线](paper/README.md)。论文围绕高效可用的 GPU–HBM–HBF ANNS 系统，联合考察索引驻留、按页取数、GPU 流水和有界服务。[读刷新](paper/refresh.md)归入存储管理。先核对 E046 供数定义与现有实现边界，再考虑同预算的后端比较。本次仅整理材料，E046 进度及 G3 HOLD 不变。

2026-12-24 UTC。E046 重新核对截图与 SG3 GPU FTL 优化版的有效带宽和回传时间。暂停设计推进。

2026-12-24 UTC。首轮写作记录 T163 提出的刷新问题已收录在[存储管理笔记](paper/refresh.md)。主检出 E039–E040 和另一个工作树 2b70 的 E041–E045 分列。缓存对照及独立长流仍需验证。

2026-12-24 UTC。E039 [T150 流水归因](experiments/E039_gpu-ftl-sg3/analysis/pipeline.md)与 [T151 独审](experiments/E039_gpu-ftl-sg3/verification/pipeline-review.md)完成。FP32 同一路径的单批单活跃组、单批两槽、两批两槽为 25,519.52、27,871.62、38,955.22 QPS。38,506 轮转版不含刷新。另一检出 E041 精排空档下 38,257 前台、19,169 含排空，尚未证明可持续。

2026-12-24 UTC。E039 [T148 归因补测](experiments/E039_gpu-ftl-sg3/analysis/order-method.md)与 [T149 独立复核](experiments/E039_gpu-ftl-sg3/verification/order-review.md)完成。2 µs 八路、无维护，项目 SPANN 式优化版（FP32 路由、列表顺序、GPU FTL）38,955.22 QPS，GEMM 列表顺序 39,461.79，原 GEMM 轮转 38,506.04。原轮转在当前 SG3 上有负收益。未修改模拟器默认策略。

2026-12-24 UTC。[E040](experiments/E040_sg3-sustain/README.md) 已完成，[独立复核通过](experiments/E040_sg3-sustain/verification/review.md)。原设计只增加 GPU 读保护与控制费用为 38,262.98 / 38,250.09 QPS。四路感测、每页发令 2 ns 和四种刷新压力均有未达标结果。按 8 页让读，前台合并 25,768.81 QPS，计至全部后台排空 15,911.46。当前证据只支持有条件的只读结论。

2026-12-24 UTC。[E039](experiments/E039_gpu-ftl-sg3/README.md) 的 P0-A 至 D 已完成，[独立复核通过](experiments/E039_gpu-ftl-sg3/verification/review.md)。在线只读 FTL 在 GPU 上生成和确认页请求，连续 16 批无需 CPU 回读计数。原设计无侧表、独立 plane、2 µs 时两遍 38,513.61 / 38,498.47 QPS。固定原序严格同 bank 的 2 µs 合并为 10,681.04 QPS。吞吐由实测 GPU 分项与详细协议时钟估算。CPU 仍模拟虚拟设备。动态维护与目标硬件标定留待下一阶段。

2026-12-24 UTC。T139–141 完成 [GPU 读请求与 FTL 复盘](docs/research/hbf-gpu-ftl-audit-20261224/README.md)。E038 是静态整页和归档 GPU 计费，未验证连续 GPU 发布与动态维护。旧 38k 生产者在批内回读计数，准入及完成部分另沿用 E021/E018 费用。按[复算](docs/research/hbf-gpu-ftl-audit-20261224/evidence.json)，每遍 239,378/242,413 个范围跨通道，38k 需约 4.29 亿次页读/秒。下一步先固定原页序验证 GPU 常驻映射、提交、确认、评分与槽回收，统一 SG3 和 FTL 地址后再加入维护。本次没有改动模型或性能结论。

2026-12-24 UTC。[E038 完成](experiments/E038_anns-sg3-replay/README.md)，[独立审查通过](experiments/E038_anns-sg3-replay/verification/review.md)，H056 被否决。旧 LAION 30M 的整段精排设计换成 SG3 的 2 µs 独立 plane 假设，两遍为 37,927.70 / 38,041.01 QPS，合并 37,984.27。第一遍距离 38k 的完成时限差 51.37 µs。H057 六种设定共 12 遍已跑完。严格同 bank 的 2 µs 结果为 10,649.05 / 10,654.51 QPS。GPU 费用、发布序及有序答案来自原样本，未实测目标硬件。

2026-12-24 UTC。[E037](experiments/E037_hbf-sg3-validation/coordinator/README.md) 的 P0-A/B/C 主体已由 [T133](experiments/E037_hbf-sg3-validation/verification/review.md) 独立复审。A 的 15 组、139 个用例全部完成。192 GB/s 档 32 MiB/模块均衡冷整页完整窗口达到 3.034400 TB/s，188 GB/s 档同窗 2.971928 TB/s。严格同 bank 仲裁仅 0.515524 TB/s 增量。188 档 16 通道实跑，每模块 128/160 MiB 分别为 2.998821/3.000631 TB/s。D027 接受条件可达性。FlashLab 突发诊断仍未通过，保留 D026 硬件预测限制。

### 配置诊断与详细读基线

2026-12-23 UTC。按用户要求启动 [E037](experiments/E037_hbf-sg3-validation/README.md)，执行 P0-A 512 GiB 几何与映射、P0-B 详细读链路、P0-C 外部介质与降配对照。T132 实施，T133 独立审核，T134 协调与外部证据。先以 H053–055 核对正常读和 3 TB/s 的成立条件。

2026-12-23 UTC。T128–131 完成[单栈 3 TB/s 的配置诊断与外部校准计划](docs/research/hbf-external-calibration-20261223/README.md)。当前 SG3 读向预算为 3.008 TB/s，E036 在全冷、无复用整页和充分供给下受 bank 约束至多 207.06 GB/s。E032 原布局要回传 3 TB/s 的范围数据，每范围一次整页冷搬运时需要至少 5.396 TB/s Core。已核对[外部资料与公开对照表](docs/research/hbf-external-calibration-20261223/sources.md)。尚无可比的实物整栈曲线。下一项拟冻结容量、映射和盲测清单，先验链路与外部控制器。未改时序、未启动新实验，沿用 D026。

2026-12-23 UTC。D025 将 ANNS 快速性能模型降为 [Example](examples/anns-fast/README.md)，默认构建仅保留 EventLab 详细协议时钟。[E036](experiments/E036_detailed-hbf-p0/README.md) 的 H051、H052 已通过[独立复审](experiments/E036_detailed-hbf-p0/verification/review.md)。E032 首 20,000 个页范围，每通道 256 命令时，独立 64 B 与页内 burst 均返回 45,975,552 B，末次完成为 3.649 和 0.657 ms。两者峰值各 4,096 条命令，峰值感测数分别为 175 和 1,012。[补充核对](experiments/E036_detailed-hbf-p0/pressure/README.md)将每通道名额提高到 1,024 时，两臂用时比从 5.55 变为 1.69。该比值只适用于这里的正常冷读窗口。

按 1,024 个 bank、tR 20 µs、每通道一条 16 GB/s Core、每范围一次冷感测与批内同步假设，完整 E032 地址计数给出 3,215.12 QPS 上限和 21.075 ms 平均时延下限。详见[条件分区图](experiments/E036_detailed-hbf-p0/figures/necessary-region.svg)。模型内部验证通过，硬件性能预测和论文 G3 的原有门槛仍保留。下一步需要同配置器件或独立控制器的留出曲线。

### 早期工作快照

以下记录中的快速时钟、默认配置、QPS 与 P99 保持当时的实验口径。E035 保留登记时的未验证状态，后续工作以 E036、E037 的分项结论为准。

2026-12-23 UTC。T121–124 完成[模拟器准确性复盘](docs/research/hbf-accuracy-20261223/README.md)。固定 E032 分段输入，同 bank 感测互斥开关使两种时钟相差 11.23 倍。由原始地址独立算出的 FIFO 吞吐上界为 3,256.27 QPS，回放 3,241.47 QPS。该检查解释模型内的瓶颈，实物时序仍未验收。优先核对同一地址流在页级和命令级的背压与完成次序。未启动新性能实验，E035 登记状态保留。

E035 进行中，固定 SPANN 的每次刷新总工作量，扫描页间穿插、写擦挂起和切换开销。[登记](experiments/E035_refresh-slicing/README.md)

2026-12-22 UTC。E034 完成（T113–116）。LAION 30M 两遍全部距离和有序 Top-10 一致。在 E032 bank FIFO 中，只到发令点查表零命中。确认轮段发布时查到固定批对直接覆盖机会的 23.29%，全相邻边界减少 581,586 次感测（1.87%）。平均每个延长源多占槽 22.28 ms，QPS 3,241.47 → 3,300.50，P99 42.15000 → 42.06981 ms。新增查表和间接寻址尚未计费。[主表](experiments/E034_bounded-page-reuse/README.md) · [独立复核](experiments/E034_bounded-page-reuse/handoff-review.md)

2026-12-22 UTC。E033 完成（T109–112，五次成功、一次失败保留）。在 E031 的 35,295 QPS 路径上隔离 HBF 读干扰刷新。每块百万次读触发时，同域连续排他 0.1、0.25、0.35、1 ms 分别为 35,178、34,475、33,773、28,726 QPS。1 ms 时准入后 P99 从 4.66 增到 6.28 ms，定速输入 34k 时积压，64 批内到达至返回 P99 为 24.50 ms。未模拟寿命。数值为条件重放，尚缺器件时序。[主表](experiments/E033_spann-refresh/README.md) · [独立复核](experiments/E033_spann-refresh/verification/review.md)

2026-12-21 UTC。E032 完成（T105–108，19 次归档）。GPU 发送通道/本地地址，Base Die 解码 1,024 个独立感测资源。两种粒度 80,870,579 个候选距离与全部有序 Top-10 相同。bank FIFO 将确认轮分段的周期收益从 6.05 减到 2.29 µs/批，QPS 3,241.10 → 3,241.47，P99 42.18954 → 42.15000 ms。两种 FIFO 方案平均约 38.36 ms，超过项目 10 ms 目标。两轮实际 CUDA 前端与另一进程共卡，介质为条件模拟。[结果](experiments/E032_ocp-bank-submit/README.md) · [独立复核](experiments/E032_ocp-bank-submit/handoff-review.md)

2026-12-21 UTC。T001–104，31 组实验，169 次归档。E031 在 E030 静态索引上实现按有序前缀发页。262,144 页/段在等价即时发布协议下确认轮 35,281.07 → 35,295.09 QPS（+0.040%），P99 4.69375 → 4.65961 ms。首段在 4060 提前 153.95 µs，模型首次实发仅早 2.28 µs。每种方式重算 80,870,579 个候选距离并通过有序 Top-10 验证。H045 在固定时钟下通过。[设计与量化结果](experiments/E031_spann-segment-submit/README.md) · [独立复核](experiments/E031_spann-segment-submit/verification/review.md)

2026-12-21 UTC。T001–100，30 组实验，148 次归档。E030 完成。静态 SPANN 库可用 GPU 行位图与离线字索引融合生成物理页、槽、范围与命令。RTX 4060 建表 467.0 → 313.2 µs/批；保持相同的 31,143,678 个页读，H200 + HBF 确认轮从 34,942 至 35,237 QPS（+0.84%），P99 4.760 → 4.730 ms，5.412 GiB。普通融合为 35,104 QPS、5.198 GiB。H044 通过。[实现与复现](experiments/E030_spann-fused-submit/README.md) · [独立复核](experiments/E030_spann-fused-submit/verification/review.md)

2026-12-21 UTC。T001–096，29 组实验，131 次归档运行。E029 在 LAION 30M IVF–RaBitQ p350/B4/W1 实现冷长码与原向量两级 GPU 发页。默认点 NumPy 904.42、预分配 C++ 984.81、GPU 整页 1,008.38 QPS；95.3027% Recall@10，显存采样峰值 6.427 GiB。整页相对同轮 C++ 两遍均获益，合计 +2.39%。GPU 区间版少传 82.62% 字节，QPS −0.86%。SPANN（E021）和 BIGANN 的结论各自保留。[E029 设计与结果](experiments/E029_ivf-device-pages/README.md) · [九点敏感性](experiments/E029_ivf-device-pages/analysis/tables.md) · [独立复核](experiments/E029_ivf-device-pages/verification/review.md)

2026-12-18 UTC。T001–092，28 组实验，122 次归档运行。固定 LAION 30M、SPANN p35 单份库、B64/W2、7 GiB 和 Recall@10 95.0684%。实机 RTX 4060 Laptop 标定，H200 + HBF 条件模拟。G3 保留。

[优化效果总表](docs/anns-optimizations/README.md) · [E028 双页缓存与 64 B 回传](experiments/E028_bank-feedback/README.md) · [扫描图](experiments/E028_bank-feedback/figures/feedback.png) · [详细表](experiments/E028_bank-feedback/analysis/tables.md) · [独立复核](experiments/E028_bank-feedback/verification/handoff-review.md)

E028 完成，H041 成立，H042 未通过。35 个点中 28 个达标。双槽补读最高命中 1.76%。计费后最快 960 B/65,536 页，25,812 QPS、825.5 GB/s，较一次连续范围 −26.13%、−30.52%。维持 34,942 QPS 和 1,188.2 GB/s 的默认方案。需先降低逐维判定成本。

[GPU 发页代码、已有工作与研究问题](experiments/E027_bandwidth-accounting/analysis/research_questions.md)。E021 旧版已用 GPU 合并并构造队列，新版消除路由后主机往返，设备执行仍由模型承担。双页缓存的首轮验证见 E028，其他设计仍属假设。

[有效优化复盘](experiments/E027_bandwidth-accounting/analysis/retrospective.md) · [每批净节省图](experiments/E027_bandwidth-accounting/figures/effects.pdf) · [连续五个配置](experiments/E027_bandwidth-accounting/analysis/sequence.csv)。确认轮从整页旧前端到默认并行分段共省 845.45 µs/批，其中 GPU 发布省 732.95 µs。

E027 已汇总前 26 组对照，H039 和 H040 在当前模型下成立。列表归属去重确认轮为 35,165 QPS、1,195.8 GB/s，约为链路峰值的 38.93%。同一页序连续供页为 1.365 TB/s。现有串行 GPU 服务去掉等待与 HBM 争用后上限为 1.378 TB/s。两者分别低于目标。默认维持仅并行分段 34,942 QPS、1,188.2 GB/s。

[本轮实验](experiments/E027_bandwidth-accounting/README.md) · [各项优化](experiments/E027_bandwidth-accounting/analysis/methods.md) · [带宽分解图](experiments/E027_bandwidth-accounting/figures/limits.png) · [目标条件](experiments/E027_bandwidth-accounting/analysis/limits.csv) · [交接](experiments/E027_bandwidth-accounting/handoff.md) · [独立复核](experiments/E027_bandwidth-accounting/verification/review.md)

E026 路由后按需判定完成，H037 成立，H038 未通过。普通查询中 95.11% 能绕过附加判断，但仍有 30/32 批需要处理。半径区间和逐行投影只少读 0.00567% 和 0.03632% 的物理页。初始阈值下，逐表证明全部成员超过阈值的理想省页率为 0.2035%。本轮仅复算工作量，未测 GPU 吞吐。

[E026 实验](experiments/E026_route-gate/README.md) · [触发与上限](experiments/E026_route-gate/figures/route.png) · [主表](experiments/E026_route-gate/analysis/gates.csv) · [交接](experiments/E026_route-gate/handoff.md) · [独立复核](experiments/E026_route-gate/verification/review.md)

E025 按物理页共享判定已完成。H035 通过，H036 未通过。普通记录单独合并后，页区间少读 0.0229%，四行码少读 0.2223%。完整轨迹的零阈值记录分别贡献 89.37% 和 46.37% 的省页量。仅并行分段 34,942 QPS、1,188.2 GB/s，计费后区间为 28,842、978.3，四行码为 27,591、933.4。维持原基线。

[E025 实验](experiments/E025_shared-page/README.md) · [省页与吞吐](experiments/E025_shared-page/figures/shared.png) · [分层选择率](experiments/E025_shared-page/analysis/selectivity.csv) · [主表](experiments/E025_shared-page/analysis/sweep.csv) · [交接](experiments/E025_shared-page/handoff.md) · [独立复核](experiments/E025_shared-page/verification/review.md)

E024 单份页重排与块级联合下界已完成。H033 在总页数上成立，重排本身最多多省 1.081 页/查询。H034 未通过。重排后 1 页块少读 0.2094%，其中 89.28% 的节省与同一零阈值向量的两条记录有关。64 页块的 34,334 QPS 和 1,166.1 GB/s 仍低于仅并行分段。

[E024 实验](experiments/E024_block-layout/README.md) · [块大小与吞吐](experiments/E024_block-layout/figures/blocks.png) · [主表](experiments/E024_block-layout/analysis/sweep.csv) · [交接](experiments/E024_block-layout/handoff.md) · [独立复核](experiments/E024_block-layout/verification/review.md)

E023 发页前剪枝已完成，H031、H032 均未通过。连续范围回传的仅并行分段为 34,942 QPS、1,188.2 GB/s。投影反馈每查询少读 351.7 页、少算 1,112.5 次距离，完整计费后为 27,551 QPS、909.4 GB/s。仅推迟第二段也会损失 9.82% 吞吐。保留并行分段。

[E023 实验](experiments/E023_page-prune/README.md) · [时间分解](experiments/E023_page-prune/figures/pruning.png) · [主表](experiments/E023_page-prune/analysis/primary.csv) · [交接](experiments/E023_page-prune/handoff.md) · [独立复核](experiments/E023_page-prune/verification/review.md)

E022 页表融合去重已完成，固定有序结果，主假设 H030 未通过。9,397,576 次重复计分全部去掉，逐行原子归属的范围吞吐两轮下降 2.30% / 2.32%。第二轮按列表归属达到 35,165 QPS、1,195.8 GB/s、均值 3.546 ms。仅并行分段保留所有评分已达 34,942 QPS。列表归属仅再增加 0.64%，固定 HBM 忙期下界后变为 −0.26%。

[E022 实验](experiments/E022_fused-pairs/README.md) · [归属与吞吐](experiments/E022_fused-pairs/figures/pairs.png) · [配对](experiments/E022_fused-pairs/analysis/paired.csv) · [与并行分段比较](experiments/E022_fused-pairs/analysis/vs_parallel.csv) · [交接](experiments/E022_fused-pairs/handoff.md) · [独立复核](experiments/E022_fused-pairs/verification/review.md)

E021 纯软件供页已完成。GPU 整理列表、生成页表并发布，两块 2 GiB 缓冲组滚动供给。B64/W2 整页落 HBM 为 32,629 QPS、1,109.5 GB/s、均值 3.837 ms，连续范围为 34,108 QPS、1,159.8 GB/s、3.660 ms。范围 W3 达 34,362 QPS、1,168.4 GB/s，均值 5.318 ms。主表保持冻结有序答案，实时路由另列。前端实测、H200 投影与模拟 HBF 分开归因。未增设评分或直通硬件。

[E021 实验](experiments/E021_software-feed/README.md) · [利用率和时间分解](experiments/E021_software-feed/figures/software.png) · [两轮配对](experiments/E021_software-feed/analysis/anchors.csv) · [124 个点](experiments/E021_software-feed/analysis/sweep.csv) · [交接](experiments/E021_software-feed/handoff.md) · [独立复核](experiments/E021_software-feed/verification/review.md)

E020 回传和精排已完成。整页落位 25,242 QPS、858.3 GB/s，选择性落位 25,770 QPS、876.3 GB/s，直通共享算力细扫 26,373 QPS、896.8 GB/s。均值 4.73–4.99 ms。固定相同逐页去重评分器时，落 HBM 再读和直通时序一致。组合压力下，另加独立 0.7× 评分器和 48 MiB 片上队列可达 32,484 QPS、1,104.6 GB/s。额外评分资源和片上接收均为假设。10 次运行归档，首个 CUDA 热缓存代理有无效行，保留并弃用，正式标定和模拟使用 gpu-002。

[E020 实验](experiments/E020_return-path/README.md) · [回传与精排图](experiments/E020_return-path/figures/paths.png) · [配对](experiments/E020_return-path/analysis/selection.csv) · [硬件条件](experiments/E020_return-path/hardware.md) · [组合压力](experiments/E020_return-path/results/joint-001/raw/joint.csv) · [独立验证](experiments/E020_return-path/verification/review.md)

按到达分组、逐页占槽的主网格 B48/W2 与 B64/W2 各为 19,234 和 23,849 QPS，有效 664.0 和 811.0 GB/s，相对 E018 −3.61% / −5.01%。B48 加密池提高到 19,284 QPS。B64 显式等页降至零，分派和 HBM 争用使每批净多 134.4 µs。辅助消融保留整组预留和原段消费、只取消段间排空，B64 达 25,242 QPS 和 858.3 GB/s，比 E018 高 0.54%，差异不足以确认实机收益。

[E019 实验](experiments/E019_continuous-feed/README.md) · [供页与分派](experiments/E019_continuous-feed/figures/continuous.png) · [同池比较](experiments/E019_continuous-feed/analysis/same_pool.csv) · [双因素对照](experiments/E019_continuous-feed/analysis/factor.csv) · [300 个主点](experiments/E019_continuous-feed/analysis/primary.csv)

两块 2 GiB 全局共享段让 B48/W2、B64/W2 均进入预算。B64/W2 达到 25,106 QPS、853.7 GB/s 有效带宽，平均 5.003 ms。B48/W2 达到 19,954 QPS、688.9 GB/s，平均 4.688 ms。无须分段、只共享整批池也能进入 7 GiB。对相同 4 GiB 池，B64 流式快 10.57%，B48 慢 1.26% 但 P99 低 10.47%。两种原始计时分别比较。

[前轮实验](experiments/E018_streaming-slots/README.md) · [页槽与并发](experiments/E018_streaming-slots/figures/slots.png) · [同池配对](experiments/E018_streaming-slots/analysis/paired.csv) · [全部主点](experiments/E018_streaming-slots/analysis/primary.csv) · [H200 建模](experiments/E017_accelerator-scaling/README.md) · [4060 基线](experiments/E016_batch-flow/README.md) · [选择性回传](experiments/E013_selective-return/figures/selective.png)

## Objective & constraints
LAION 30M，512 维 FP16 数据库，平方 L2，同一组 1,024 条查询，早期以 4 条一批、1 批在途为基线，E016 扫描 B1–64、W1–16，单 GPU 显存上限 7 GiB，Recall@10 ≥ 95%。另有独立的 256 条校准查询。历史 Example 的 HBF 假设为 16 通道，每通道 1,250 等效读单元与 192 GB/s，4 KiB 页，sense 20 µs，QD 20,000。GPU 实机和 HBF 时序重放分别归因。首轮并行任务使用本机现有环境，每个 CPU 工作者限两线程，协调者持独占锁使用 GPU，详见任务单。

## Existing work & baselines
[原有研究资产](docs/RESEARCH_ASSETS.md) · [最近一次 30M 实验](experiments/laion-ivf-rabitq/tier-frontier/30m-method.md) · [53 个测点](experiments/laion-ivf-rabitq/tier-frontier/figure/30m-recall-qps.csv)。历史 95% 门槛下最高吞吐点为 SPANN GPU 移植版 35 列表，95.068% 和 2,330 QPS。IVF–RaBitQ 固定 Top-256 为 95.293% 和 1,025 QPS。BANG PQ128 L76 为 95.000% 和 824 QPS。均是历史混合测量，代码与数据保留原位。E001 核对 SPANN 和 IVF 的关键点，BANG 作为历史参照。E003 之后改变软件路径，跨轮的绝对 QPS 不直接用于归因。

[先例、源码版本与复现差距](history/survey/README.md) 覆盖 HBF 规范、HAVEN、Ko 等、DiskANN、Starling、SPANN、BANG、RUMMY、GPU 图与量化索引等。已有 HBF 近存精排、存储并行性与列表自适应的直接先例。

## Hypotheses

- H087 在 L0/W1 及 7 GiB、平均 ≤10 ms 条件下，五个原配置可重现，六条曲线各至少三个不同召回值且能达到 95%。[通过](experiments/E057_tuned-recall/verification/review.md)。
- H001 受限队列深度或带宽能使 SPANN 与 IVF 的吞吐排序改变。若指定硬件扫描内均无交叉则否定该范围内的假设。
- H002 只使用在线路由可见信号，自适应扫描能在 95% 召回下相对最小达标固定预算降低至少 10% 物理读页。未达召回或未达节省则不通过。
- H003 在同路由、同页、同精排结果下，优化 GPU 列表打分使配对的模拟端到端 QPS 提升至少 10%，以两遍、每遍相同 1,024 条为检验。
- H004 同样的有序结果与取页，精简小数组排序发布使 QPS 至少提高 10%。
- H005 保存所有逻辑归属，完整向量占用 ≤ 原始库的 1.05 倍，固定计算成本下保留 90% 吞吐。
- H006 实际在线执行冻结策略，在 95% 召回下，相对原设定 34 上限降低 10% 物理页且吞吐提高 5%。
- H007 相同归档路由上，调优原生距离比与深度后，冻结策略仍能节省物理页。
- H008 实际执行 H007 强对照，在同一 95% 门槛下吞吐仍能提高至少 5%。
- H009 单份布局实测描述符生成和间接精排，保持有序 Top-10 且保留 90% 组合吞吐。
- H010 多副本也移出 ID 并对齐，重复 H009 主检验。H005、H009、H010 主点均为 QD 20,000。
- H011 在同样额外 10% 容量下，原列表仅使用一行的页优先复制可比单份少读至少 5%，且优于两组同成本前缀复制。
- H012 单份计入收发后在 QD 20,000 达到全副本 90% QPS。H013 不超过 20% 额外空间的部分复制可以追平全副本。
- H014 不计接收端限制时，单份双缓冲吞吐增加至少 10%。
- H015 有条件地让一个页命令只返回所需行，单份路径吞吐超过整页单份且至少为全副本 90%。
- H016 共享带宽、GPU 阶段时间固定、路由占用 25% 时，整页单份 W2 的 QPS 提升至少 10%。
- H017 在本机 GPU 同时施加接收写入与下一批真实头检索压力，组合吞吐增幅 ≥10%。

- H018。固定整页单份和 3,000 GB/s 接收，10 ms 与 7 GiB 内，跨批预取最优 QPS 比整批串行最优提高至少 10%。H019。两组查询分次路由及去重发布在相同约束下比跨批整批发布最优再提高至少 5%。

- H020 跨批最佳吞吐较同轮整批最佳提升至少 10%。H021 分组发页较跨批最佳提升至少 5%。两轮均须通过。

- H022 流式增量精排按真实物理页分块，B48/W2 与 B64/W2 均能满足 7 GiB、10 ms 与有序结果一致。H023 两轮各自达标最优吞吐和有效带宽均较 E017 同轮最优至少提高 10%。

- H024 7 GiB、平均 10 ms 内，两组 W2 按实际完成顺序消费调优后，相对同批 E018 4 GiB 最优分段均增吞吐至少 5%。H025 至少一组达到 1,000 GB/s 有效带宽。

- H026 掩码落位比连续整组预留快至少 5%。H027 共享 GPU 算力的直接精排计费后有效带宽超过 1,000 GB/s。两者均须满足 B64/W2、7 GiB、10 ms 和同答案。

- H028 固定 B64/W2 和整页落位，只优化 GPU 前端即能得到超过 1 TB/s 有效带宽。H029 在相同查询和算力下调优软件分段后，连续子范围落位也能超过 1 TB/s。均要求 7 GiB 内、两遍各自均值不超过 10 ms 且有效带宽都过线、同有序结果。

- H030 在 GPU 页表阶段合并每一物理行的 64 位查询归属，精排每个查询与向量只评分一次，完整计费后相对 E021 在 B64/W2 连续范围模式提升 QPS。整页为额外对照。两轮均须净增，7 GiB 内、每遍均值 ≤10 ms、同有序 Top-10，检查是否仍然每遍超过 1 TB/s。只减少工作量不判作性能通过。

- H031 发页前用路由头的当前第十名距离和保守距离下界，可以在两遍平均延迟各不超过 10 ms、相同有序 Top-10、7 GiB 内提高连续范围回传的 QPS 和实际有效带宽。H032 等第一段精排后更新第二段阈值，计入反馈引起的发布延迟与判断成本后能进一步提高 QPS。分别检验，漏掉候选改变答案则判失败。
- H033 按共同访问关系与距离重排物理页，至少一个固定块大小在同一块级界下较旧布局少发页。H034 新布局联合剪枝计入元数据和 GPU 判断后至少有一个固定块大小在两套前端下都比对应仅并行分段提高 QPS 与实际有效带宽。任何有序答案变化、超出 7 GiB、任一遍平均延迟超过 10 ms 的点均不通过。

- H035 至少一种共享界在阈值大于零的查询上减少批内合并后的物理页数。H036 至少一种全量共享判定在两套前端下均提高 QPS 和实际有效带宽，保持有序 Top-10、7 GiB、每遍平均延迟不超过 10 ms。

- H037 在 90% 以上普通请求绕过附加判定时，至少一套安全策略可排除部分普通物理页且保持相同有序 Top-10。H038 同一条件下，路由与整列表或半径区间能省至少 1% 的普通物理页。

- H039 在当前每页有效字节数、物理页序和 QD 下，取消供页和槽位限制，单独的范围读取仍达不到 2 TB/s 有效带宽。H040 保留当前串行 GPU 服务，即使等页和 HBM 争用为零也达不到 2 TB/s。

- H041 在相同工作量下，至少一个计费的分段配置让部分补读命中双页缓存并避免重复感测。H042 至少一个方案在相同有序 Top-10、7 GiB 内、两遍各自平均延迟 ≤10 ms 的条件下同时优于同控制器连续范围的 QPS 和实际有效带宽。以所有计费点为准，免判断费和额外硬件假设不能用于通过。报告失败点与分遍结果。

- H043 在 LAION 30M IVF–RaBitQ p350/B4/W1 上，将冷长码和原向量两级发页移到 GPU 后，两遍同候选、同结果、同感测工作量的端到端 QPS 各自改善且满足 7 GiB 与 95% 约束。

- H044 同一 LAION 30M SPANN p35 B64/W2 路由、页序、回传与打分下，融合按行标记、页表与 SQ 发布可比 E022 默认路径降低两遍的 GPU 时间并提高两遍模型 QPS，在 7 GiB 以内。
- H045 在同一静态 SPANN 页索引和双批窗口中，按就绪前缀分段发布可使至少一档发布粒度在两遍查询、两次独立采集均提高 QPS 并降低 P99。

- H046 显式 bank 串行感测会缩小分段相对整批的批周期或 P99 收益，逐指标配对判定。
- H047 在每块一百万次读、每次连续排他 1 ms 的假设下，带随机初始读计数的配对实验会降低 QPS 并抬高 P99。逐指标检查相对零刷新差值，另报不同初相位范围。H048 短时间的同 die 排他，可能在 GPU 及其他 die 工作中隐去。以 100 µs 时 QPS 损失是否小于 5% 为判据。阈值和时长仅供敏感性分析。
- H049 覆盖范围且仍在途或驻留的跨批复用，在两组 E032 计时上均减少 NAND 感测、提高 QPS 并降低 P99。

- H050 固定每次 20.92 或 31.72 ms 的读写擦工作量后，分页或可挂起策略能否在刷新队列稳定且保持召回时达到 34k QPS。按两档分别判定。

- H051 固定请求范围后，单 bank 的 miss 感测串行，不同 bank 可并行，完整页面经有限共享 Core 后才可返回。联合改变 bank 数、tR 与 Core 带宽应服从逐资源时间下界。
- H052 同一范围的 64 B 与已声明支持的页内 burst 必须交付完全相同的扇区。每通道在途命令受 MOCS 限制，页数另受页窗口限制。尾拍返回前禁止提前回收相应信用。

- H053 固定 512 GiB 和页字节，区分每通道 16 个严格 bank、局部解码和论文独立 plane。每组资源数、缓存与并发都须可审计。
- H054 以相同规模的热命中与冷整页检验单向读 3.000 TB/s。报告整窗和增量，严格与 plane 两种规则分别判定。
- H055 开放到达冷页的 tR 斜率、固定和扩展槽位以及三个降配对照应由对应资源解释。与公开模拟数据的差异单列。

- H056 原 38k 的完整消费方式在 E037 SG3 2 µs 独立 plane 下仍能两遍均 ≥38,000 QPS。
- H057 固定相同请求、上层和地址，仅改变 bank 仲裁与 tR，分别检验吞吐、平均和尾批对假设的敏感性。

- H058 GPU 读侧 FTL 逐页重建、跨批回收与答案一致。
- H059 替换为 GPU 发布和确认计费后原设计逐遍通过 38k 和质量、延迟、显存条件。
- H060 SG3 只读 FTL 与详细协议在关闭维护时等价。
- H061 原设计对同 bank 有限并行度仍可逐遍达到 38k。
- H062 接口供给与争用变化下仍可逐遍达到 38k。
- H063 完整动态迁写下可持续达到 38k。

- H064 在普通列表与 FP32 路由下，双槽、跨批流水分别提升合并吞吐。
- H065 两套 SPANN 只读基线至少一个通道响应的时间均低于端到端的 90%。
- H066 同一 H200 级配置下原始 SPANN 在五条路径中吞吐最高。
- H067 其 B4/W1 供数时间与调参最优点相差不超过 10 个百分点。
- H076 只限制一批在途足以消除影响吞吐的计算与读取流水。
- H080 无流水且补收在线组页费用后，BANG 在 L0 和 L1 两组均比同级 SPANN 吞吐高。
- H082 同一 B160 的 BANG 在 L0 与 L1 均快于同级 SPANN。
- H083 固定 B64/W2、7 GiB、SG3 的两遍与相同有序结果，计入新增开销，改善接收槽调度可以同时超过 38,955.22 QPS 和 1,741.31 GB/s，平均响应不超过 10 ms。
- H084 在同一 B64/W2、7 GiB、LAION 30M、有序结果和读侧 SG3 条件下，多小槽计入新增控制、归并及回写争用后，合并吞吐和有效带宽均超过 E053 fit320 且平均响应不超过 10 ms。
- H086 在 E054 四槽限三组的同一查询、B64/W2、7 GiB 和 SG3 只读条件下，动态发页计入调度后，既降低 HBM 争用又提高吞吐及有效带宽，均值 ≤10 ms。单列 2 TB/s。

- H085 在 LAION-30M 固定 B4/W1 条件下，六种适配器各有三个以上不同实得召回值，且至少一档达到 95%。[主网格](experiments/E055_recall-h200/analysis/thresholds_primary.csv)支持。
- H091 与 MQSim 共用的冷读语义逐事件一致。H092 E039 普通列表八路 2 µs 双遍与合并达到 39k，均值不超过 10 ms。
- H093 在 E054/E056 的 LAION 30M，7 GiB、B64/W2、同召回下，64 MiB 分块搭配动态预取，计入控制和评分成本后能同时超过固定四槽限三组与 64 MiB 最优固定深度的 QPS，并减少 HBM 争用，平均响应不超过 10 ms。2 TB/s 另判。

## Experiment registry
| ID | 问题 | 状态 | 结论 | 入口 |
|---|---|---|---|---|
| E001 | HBF 并发与带宽交叉 | completed | supported | [实验](experiments/E001_media-crossover/README.md) |
| E002 | 按查询自适应读列表 | completed | supported | [实验](experiments/E002_adaptive-postings/README.md) |
| E003 | 同批配对 GPU 扫描优化 | completed | rejected | [实验](experiments/E003_gpu-list-scan/README.md) |
| E004 | 同一 SPANN 路由下的单副本布局 | completed | supported | [实验](experiments/E004_single-copy-layout/README.md) |
| E005 | 冻结自适应策略的真实 GPU 服务 | completed | supported | [实验](experiments/E005_online-budget/README.md) |
| E006 | 强化原有距离比裁剪 | completed | supported | [实验](experiments/E006_tuned-pruning/README.md) |
| E007 | 强化原生剪枝后的配对 GPU 实测 | completed | rejected | [实验](experiments/E007_tuned-online/README.md) |
| E008 | 单副本发布和间接打分 | completed | supported | [实验](experiments/E008_gpu-single-copy/README.md) |
| E009 | 对齐、ID 分离的强副本对照 | completed | supported | [实验](experiments/E009_aligned-replica/README.md) |
| E010 | 部分复制策略、页数与物理时序 | completed | supported | [实验](experiments/E010_partial-layout/README.md) |
| E011 | CUDA 发页、通知与数据落位 | completed | rejected | [实验](experiments/E011_gpu-delivery/README.md) |
| E012 | 带宽与滚动预取 | completed | supported | [实验](experiments/E012_bandwidth-prefetch/README.md) |
| E013 | 一次感测，选择性回传 | completed | supported | [实验](experiments/E013_selective-return/README.md) |
| E014 | 计入接收与共享带宽的预取 | completed | supported | [实验](experiments/E014_delivery-prefetch/README.md) |
| E015 | GPU 实际双流收端压力 | completed | rejected | [实验](experiments/E015_gpu-overlap/README.md) |
| E016 | 接收 3 TB/s 时批大小和发布依赖 | completed | rejected | [实验](experiments/E016_batch-flow/README.md) |
| E017 | 先进 GPU 算力和 HBM 对预取的影响 | completed | rejected | [实验](experiments/E017_accelerator-scaling/README.md) |
| E018 | 流式精排及动态页槽回收 | completed | supported | [实验](experiments/E018_streaming-slots/README.md) |
| E019 | 连续供页与到达驱动精排 | completed | rejected | [实验](experiments/E019_continuous-feed/README.md) |
| E020 | 回传路径与 HBM 流量 | completed | rejected | [实验](experiments/E020_return-path/README.md) |
| E021 | 纯软件供页和精排 | completed | supported | [实验](experiments/E021_software-feed/README.md) |
| E022 | 页表融合去重 | completed | rejected | [实验](experiments/E022_fused-pairs/README.md) |
| E023 | 发页前保守剪枝 | completed | rejected | [实验](experiments/E023_page-prune/README.md) |
| E024 | 物理布局与块级界 | completed | rejected | [实验](experiments/E024_block-layout/README.md) |
| E025 | 按物理页共享判定 | completed | rejected | [实验](experiments/E025_shared-page/README.md) |
| E026 | 路由后按需判定 | completed | rejected | [实验](experiments/E026_route-gate/README.md) |
| E027 | 优化回顾与带宽分解 | completed | supported | [实验](experiments/E027_bandwidth-accounting/README.md) |
| E028 | HBF 双页缓存与 GPU 分阶段精排反馈 | completed | rejected | [实验](experiments/E028_bank-feedback/README.md) |
| E029 | IVF–RaBitQ GPU 双阶段发页 | completed | supported | [实验](experiments/E029_ivf-device-pages/README.md) |

| E030 | SPANN GPU 行位图与发页融合 | completed | supported | [实验](experiments/E030_spann-fused-submit/README.md) |
| E031 | 静态索引分段发页 | completed | supported | [实验](experiments/E031_spann-segment-submit/README.md) |
| E032 | 通道寻址与 Base Die bank 排队 | completed | inconclusive（周期支持，P99 相反） | [实验](experiments/E032_ocp-bank-submit/README.md) |
| E033 | SPANN 读干扰与排他刷新 | completed | supported | [实验](experiments/E033_spann-refresh/README.md) |
| E034 | 跨批同页覆盖复用 | completed | rejected（发令点零命中，门铃增补支持） | [实验](experiments/E034_bounded-page-reuse/README.md) |
| E035 | 保持总工作量的 HBF 读刷新 | running | untested | [实验](experiments/E035_refresh-slicing/README.md) |
| E036 | 唯一详细 HBF 读模型与两项 P0 | completed | supported | [实验](experiments/E036_detailed-hbf-p0/README.md) |
| E037 | SG3 单栈可达性与外部核验 | completed | supported | [实验](experiments/E037_hbf-sg3-validation/README.md) |
| E038 | SG3 上的原 38k ANNS 双遍复测 | completed | rejected | [实验](experiments/E038_anns-sg3-replay/README.md) |
| E039 | 原设计 GPU 读侧 FTL、SG3 双遍与列表顺序对照 | completed | supported | [实验](experiments/E039_gpu-ftl-sg3/README.md) |
| E040 | SG3 持续服务与硬件约束 | completed | rejected | [实验](experiments/E040_sg3-sustain/README.md) |
| E046 | 只读检索动机与供数时间 | completed | supported | [实验](experiments/E046_motivation-sg3/README.md) |
| E047 | H200 统一配置的五方法对照 | completed | rejected | [实验](experiments/E047_h200-comparison/README.md) |
| E049 | 单批、无取页和计算流水的五方法对照 | completed | rejected | [实验](experiments/E049_original-serial/README.md) |
| E050 | 原始方法逐查询与批内共享对比 | completed | supported | [实验](experiments/E050_serial-sharing/README.md) |
| E052 | BANG B160 与同宽 SPANN | completed | rejected | [实验](experiments/E052_bang-b160/README.md) |
| E053 | 提高 SPANN 回传与精排的并行效率 | completed | supported | [实验](experiments/E053_slot-flow/README.md) |
| E054 | 多槽分块回收与精排 | completed | supported | [实验](experiments/E054_subslots/README.md) |
| E055 | LAION-30M 六方法召回与吞吐扫描 | completed | supported | [实验](experiments/E055_recall-h200/README.md) |
| E057 | L0 六种方法逐点独立选批宽，BANG B160 | completed | supported | [实验](experiments/E057_tuned-recall/README.md) |
| E056 | GPU 阶段感知的 HBF 发页速率 | completed | supported | [实验](experiments/E056_phase-prefetch/README.md) |
| E061 | NAND 读介质、MQSim 与 39k | completed | supported | [实验](experiments/E061_nand-mqsim/README.md) |
| E062 | 64 MiB 分块与控制预取 | completed | rejected | [实验](experiments/E062_fine-prefetch/README.md) |

## Task queue

[T237](tasks/T237.yaml) 已完成[设计细节计划](docs/research/fast28-design-details-20261229/plan.pdf)与[审稿交接](docs/research/fast28-design-details-20261229/review.md)。后续按作者确认范围补图 2 和机制说明，核实刷新版本切换和同刻请求处理。

[T236](tasks/T236.yaml) 已完成[设计章合并与核验](docs/research/fast28-design-merged-20261229/README.md)。后续在正式稿完善图 2。

[T235](tasks/T235.yaml) 已交付[双语设计稿](docs/research/fast28-design-20261229/bilingual.pdf)和[复审记录](docs/research/fast28-design-20261229/review.md)。作者确认后再按所选范围同步并替换图 2 示意占位。九组对照和长流验证待做。

[T234](tasks/T234.yaml) 已完成[报告](docs/research/fast28-two-challenges-20261229/research.md)及[复审](docs/research/fast28-two-challenges-20261229/review.md)。后续以 T233 主稿为准，待确认后收束 §3.3 的两项挑战，安排 §4 同一组候选页的示意图与系统概览。九组配对是实验建议。

[T232](tasks/T232.yaml) 已完成[修改计划](docs/research/fast28-revision-plan-20261229/README.md)和[审阅](docs/research/fast28-revision-plan-20261229/review.md)。作者确认的[两处提案](docs/research/fast28-revision-plan-20261229/changes.md)已由 [T233](tasks/T233.yaml) 同步。后续以最新主稿为准，先说明设计选择规则和验证方式。

[T229](tasks/T229.yaml) 已完成。后续基于[背景](paper/sections/background.tex)和[动机](paper/sections/motivation.tex)修订，沿用[已有设计材料](docs/research/fast28-background-challenges-20261228/design-notes.md)。

[T228](tasks/T228.yaml) 已完成。[设计材料](docs/research/fast28-background-challenges-20261228/design-notes.md)保留整批容量与双缓冲空档的适用条件。下一步在 Design 说明候选页组织与复用规则。

[T224](tasks/T224.yaml) 已完成[第二节重写](docs/research/fast28-section2-20261228/changes.md)。后续从主稿继续，系统模型单列迁出读额度。

[T223](tasks/T223.yaml) 已完成 E033 存量数据配对。下一步在相同维护量和安全约束下比较通用让读和按评分依赖调度。

[T214](tasks/T214.yaml) 已将 [T201](tasks/T201.yaml) 和 [T213](tasks/T213.yaml) 写入主稿，后续以 [paper/](paper/README.md) 为准。

[T202](tasks/T202.yaml) E055 完成。[T203](tasks/T203.yaml) CAGRA、[T204](tasks/T204.yaml) IVF 与 Fusion、[T205](tasks/T205.yaml) SPANN 与 RUMMY，协调者负责 BANG、公共时钟和汇总，audit55 复核通过。
[任务单 T001–096](tasks) 记录依赖、写范围、资源、交付和失败处理。交接保留于任务所属目录的 handoff.md 及 verification/review.md。单 GPU 在同一文件锁下串行执行，文献、离线重放与审阅并行。

| 任务 | 执行 | 独立复核 |
|---|---|---|
| [T001 文献与源码](history/survey/handoff.md) | source_scout | 文献证据与复现结论单独记录 |
| E001，E002 | T002 media_sweep，T003 adaptive_budget | T005 adaptive_budget，T006 media_sweep |
| E003，E004，E005 | T004、T008、T009 协调者 | T007 source_scout，T010 media_sweep，T011 source_scout |
| E006，E007 | T012 adaptive_budget，T014 协调者 | T013 协调者，T015 source_scout |
| E008，E009 | T016 协调者与 T017 adaptive_budget，T019 协调者 | T018 media_sweep，T020 source_scout |
| E010，E011，E012 | T021 adaptive_budget，T022 协调者，T023 media_sweep | T026 协调者，T025 source_scout，T027 adaptive_budget |
| T024 [硬件语义与先例](history/transport/README.md) | source_scout | 原文、实验和推导分列 |
| E013，E014，E015 | T028、T030、T032 协调者 | T029 media_sweep，T031 adaptive_budget，T033 source_scout |
| E016 | T034 source_scout，T035 media_sweep，T037 协调者 | T036 adaptive_budget、T038 source_scout |
| E017 | T039 source_scout、T040 media_sweep、T042 协调者 | T041 adaptive_budget、T040 追加核验逐页积分 |
| E018 | T043 media_sweep、T044 source_scout、T046 协调者 | T045 adaptive_budget |
| E019 | T047 media_sweep、T048 source_scout、T050 协调者 | T049 adaptive_budget |
| E020 | T051 media_sweep、T052 source_scout、T054 协调者 | T053 adaptive_budget |
| E021 | T055 front_audit、T056 service、T058 协调者 | T057 verify_sw |
| E022 | T059 pairs、T060 replay、T062 协调者 | T061 verify_pairs |
| E023 | T063 bounds、T064 gate、T066 协调者 | T065 check_prune |
| E024 | T067 layout24、T068 cpu24、T070 协调者 | T069 review24 |
| E025 | T071 index25、T072 ref25、T074 协调者 | T073 audit25 |
| E026 | T075 oracle26、T077 协调者 | T076 review26 |
| E027 | T078 history27、T079 limits27、T081 协调者 | T080 audit27 |
| E027 补充复盘 | T082 review_ivf_history、T084 协调者 | T083 review_effects 核查既有配对 |
| E027 设计审查 | T088 协调者 | T085 check_submission、T086 check_novelty、T087 check_bank_model |
| E028 | T089 bank28、T090 gpu28、T092 协调者 | T091 verify28 |
| E029 | T093 实时查询、T094 介质回放、T096 GPU 发页与配对采集 | T095 独立复算 |

| E030 | T097 主持与离线索引、T098 GPU、T099 回放 | T100 独立复核 |
| E031 | T101 GPU、T102 回放、T104 协调与评分 | T103 独立复核 |
| E032 | T105 GPU、T106 介质时钟、T108 分析和登记 | T107 独立复核 |
| E033 | T109 参数、T110 时钟检查、T112 模型与重放已完成 | [T111 PASS](experiments/E033_spann-refresh/verification/review.md) |
| E034 | T113 在线复用、T114 载荷核验、T116 调度与分析完成 | [T115 PASS](experiments/E034_bounded-page-reuse/handoff-review.md) |
| E035 | T117 容量界、T118 成本、T120 时钟与分析 | T119 核算 |
| 准确性复盘 | T124 汇总原文、原始记录与[复算](docs/research/hbf-accuracy-20261223/audit.py) | T121 跨模型、T122 轨迹与上界、T123 协议和曲线，均为只读复核 |
| E036 | T125 A 实施、测试及报告，T127 协调者调整全局入口和集成 | T126 Reviewer 独立复算、反例与复审 |
| 带宽与外部验证计划 | T131 汇总[配置复算](docs/research/hbf-external-calibration-20261223/budget.json)及[验证计划](docs/research/hbf-external-calibration-20261223/README.md) | T128 资源与地址，T129 规范与厂商，T130 控制器文献与[工件核验](docs/research/hbf-external-calibration-20261223/external.json) |
| E037 | T132 A 实施与报告，T134 调研和集成 | T133 独立复核、反例和迭代审核完成 |
| E038 | T135 详细引擎，T137 冻结输入，T138 集成、回放与报告 | T136 独立复核 |
| GPU 读路径与 FTL 复盘 | T141 [费用与发令需求复算](docs/research/hbf-gpu-ftl-audit-20261224/audit.py) | T139 FTL 维护路径，T140 GPU 临界路径、跨通道数与计费复算 |
| E039 | T142 GPU 发布，T144 集成与复测，T148 路由与页序归因，T150 流水，T190 空档分解 | T143、T149、T151、T191 独立复核 |
| E040 | T145 GPU 维护与实测，T147 协议和重放 | T146 独立审核 |
| FAST 2028 思路 | [T163](tasks/T163.yaml) 协调者整理两处实验，未新增运行 | 只读核对先例、维护时钟、重复流容量与[写作边界](paper/evidence.md) |
| E046 | T164 图，T165 倒排，T166 SPANN，T167 SG3 复测 | T168 独立审核 |
| FAST 2028 系统提纲 | [T169](tasks/T169.yaml) 更新系统目标、架构和评价问题 | [E039 流水、2b70 E043 筛选及原型边界](paper/evidence.md) |
| E047 | T170 倒排、T171 图、T172 列表、T173 统一时钟 | T174 独立复核通过 |
| E049 | T178 单批串行重放与口径更正 | T179 独立复核通过 |
| E050 | T180 图、T181 列表、T182 倒排、T183 统一重放 | T184 独立复核通过 |
| E052 | T187 B160 补点 | T188 独审通过 |
| E053 | T194 designer 设计、实现、实验、汇总、报告 | T195 reviewer 独立复核通过 |
| E054 | T196 designer 设计、实现、实验和报告 | T197 reviewer 独立审核通过 |
| [FAST ’28 写作](paper/README.md) | [T198](tasks/T198.yaml) 协调者，问题与背景、动机和匿名排版 | 只读核查，复算记录见[证据索引](paper/evidence.md) |
| [FAST ’28 问题表述](docs/research/fast28-problem-20261228/README.md) | [T199](tasks/T199.yaml) writter 提案与协调者核对 | reviewer 三轮审稿和最终验收，作者已确认 |
| [论文同步](paper/main.pdf) | [T200](tasks/T200.yaml) 协调者 | reviewer 核对引用，正文及中英注释已逐句核对 |
| [表 1 与适用条件](docs/research/fast28-table1-20261228/changes.md) | [T201](tasks/T201.yaml) 协调者 | 三轮评阅后由 T214 合并到主稿 |
| E057 | T208–210 三组轨迹，T211 协调与时钟已完成 | T212 独立核验通过 |
| E056 | T206 designer 设计、实验和报告 | T207 reviewer 独立审核通过 |
| [第二节与表 3](docs/research/fast28-section2-20261228/README.md) | [T224](tasks/T224.yaml) 协调者、独立写作者 | 三轮审阅，正式 PDF 与终审稿逐页一致 |
| E061 | T225 A 实现与测试，T227 协调、依赖与重跑完成 | T226 独立审核通过 |
| [第二节结构调整](docs/research/fast28-background-challenges-20261228/changes.md) | [T228](tasks/T228.yaml) 协调者、独立写作者 | 独审通过，82 组中英文及 4 页主稿核验 |
| [背景与动机拆章](docs/research/fast28-split-20261228/changes.md) | [T229](tasks/T229.yaml) 协调者、独立写作者 | 两章、四个论证单元独审通过 |
| E062 | T230 designer，协调者负责 GPU 配对校准 | T231 reviewer 独立复核通过 |

## Findings & evidence index

F433 · [E061 原生 MQSim 对照](experiments/E061_nand-mqsim/verification/native-001.json)。33 组，57 条兼容冷读和 21 条混合操作对齐，九组为预期差异。共享延迟输入。

F434 · [完整窗口](experiments/E061_nand-mqsim/results/matrix-001/run.json)。30 窗口，346,783,440 页。八路 2 µs 两遍为 77,123,335,745 和 77,153,547,826 ticks。

F435 · [逐遍与合并复算](experiments/E061_nand-mqsim/analysis/matrix-001/summary.csv)。普通列表八路 2 µs 合并 39,824.50 QPS，保守口径 39,461.79，严格 10,800.66，传统组命令 9,438.44。

F432 · [E033 配对结果](docs/research/fast28-refresh-20261228/paired.csv)。2 ms 模拟下，未触发的 95 个批次实例中 45 个比对应无刷新批次慢超过 1 ms。不能据此单独归因于某页或某次刷新。

F418–420 · [E055 全部点](experiments/E055_recall-h200/analysis/points.csv)覆盖 83 个主配置和 33 个补充配置。[95% 门槛](experiments/E055_recall-h200/analysis/at95.csv)下 SPANN 4,959、IVF–RaBitQ 3,338、Fusion 停排 2,470、RUMMY-style 2,361、CAGRA-style 2,329、BANG 925 QPS。CAGRA 的 42 轮来自补充网格，原网格 48 轮为 2,057 QPS。
[历史主对照](experiments/laion-ivf-rabitq/tier-frontier/figure/30m-at95.md)。每个新证据 ID 在实验 experiment.json 中映射到运行文件、脚本与数据。文献条目以综述中的原文链接为准。

| 证据 | 本轮结果 | 来源 | 独审 |
|---|---|---|---|
| F001–003 | 历史 SPANN p35 与 IVF p350 在 QD 320–336 或 66–68 GB/s 之间出现点估计交叉。临界区间含统计波动 | [重放](experiments/E001_media-crossover/README.md) | T005 PASS |
| F010–012 | 冻结决策在 p64 路由上覆盖 95.215%，节页 21.67%，批均等待省 17.53 µs | [推导](experiments/E002_adaptive-postings/README.md) | T006 PASS |
| F020–022 | 同批 CUDA 归并 1.0015×，主机排序加发布 1.2137× | [实测分段和组合](experiments/E003_gpu-list-scan/README.md) | T007 PASS |
| F030–039 | HBF 排序与近存精排、列表剪枝和自适应分区已有先例 | [论文与源码](history/survey/README.md) | 文献归纳 |
| F040–041 | 按归属元组单副本 28.61 GiB，固定计算下保留 94.01%，额外预算 81.41 µs/批 | [条件重放](experiments/E004_single-copy-layout/README.md) | T010 PASS |
| F050–052 | 与原始前缀配对，节页 21.64%，吞吐增 7.66%，尾部点估计略升 | [GPU 与时序](experiments/E005_online-budget/README.md) | T011 PASS |
| F060–062 | 两个独立网格各 73,088 档，调优原生剪枝后节页差额降到 13.36% | [强基线](experiments/E006_tuned-pruning/README.md) | T013 PASS |
| F070–072 | 对调优后的 40 上限，吞吐只增 1.76%，配对区间跨零，QD 512 增 8.35% | [配对与重放](experiments/E007_tuned-online/README.md) | T015 PASS |
| F080–081 | 实测 GPU 页描述符与单份打分，QD 20,000 保留 94.51% 吞吐 | [核与分解](experiments/E008_gpu-single-copy/README.md) | T018 PASS |
| F090–092 | 对齐副本后容量下降 63.72%，保留 94.73%，P99 增 0.162 ms | [强对照](experiments/E009_aligned-replica/README.md) | T020 PASS |
| F100–102 | 额外 10% 空间优先复制离散行，节页 10.97%，但只省了 17.49 µs/批原始等待 | [离线布局](experiments/E010_partial-layout/README.md) | T026 PASS |
| F110–114 | 直接落位时单份保留 84.11%，额外 20% 保留 91.24%，都没有追平全副本 | [收发实测与条件模型](experiments/E011_gpu-delivery/README.md) | T025 PASS |
| F120–124 | 不计接收限制时，预取增加 14.98% QPS，分层发页仅省约 0.38 µs | [介质上界](experiments/E012_bandwidth-prefetch/README.md) | T027 PASS |
| F130–139 | 规范未保证每页掩码或硬件门铃，实机写端与 HBF 主机接口带宽须分开核算 | [协议调研](history/transport/README.md) | 原文与推导 |
| F140–142 | 同一页一次感测、按掩码回传时，单份减少 47.53% 回传量，两轮同批吞吐追平全副本 | [主测及复测](experiments/E013_selective-return/README.md) | T029 PASS |
| F150–151 | 25% 路由带宽情景提高 39.31%，仅让接收减速 | [模型](experiments/E014_delivery-prefetch/README.md) | T031 PASS |
| F160–161 | 两流写入与路由并发压力复测仅提高 2.46% 和 2.53% | [实机分段](experiments/E015_gpu-overlap/README.md) | T033 PASS |
| F170–173 | 3,000 GB/s 接收的等比扫描，跨批预取相对调优整批提高 2.72%，分组即时发布未超越跨批预取 | [批大小和延迟](experiments/E016_batch-flow/analysis/grid.md) | T036 PASS |
| F174–175 | 边界轮整批 B44/W1 为 4,353 QPS，余 20 µs，B20/W2 隐藏暴露等待 | [加密扫描](experiments/E016_batch-flow/analysis/border.md) | T036 主点 PASS |
| F180–182 | 4060 Laptop 校准、H200 规格及 158 旧点重现 | [硬件](experiments/E017_accelerator-scaling/hardware.md) · [标定](experiments/E017_accelerator-scaling/verification/review.md) | T041 PASS |
| F183–189 | 强 GPU 逐页写回模拟，B44/W2 为 17,791 QPS、612.2 GB/s，直接等待为零，核外残差与控制占 54.54% | [完整扫描](experiments/E017_accelerator-scaling/analysis/tables.md) · [逐页复核](experiments/E017_accelerator-scaling/verification/ticks_review.md) | T040、T041 PASS |
| F190–191 | 按真实页序生成逻辑记录，两个目标的 6 个分段大小和整批结果逐查询一致 | [GPU 测量](experiments/E018_streaming-slots/results/gpu-001/run.json) · [重复 ID](experiments/E018_streaming-slots/handoff-work.md) | [T045 PASS](experiments/E018_streaming-slots/verification/review.md) |
| F192–199 | 两轮分别达到历史提升门槛。和调优后的 4 GiB 整批池比较，B64/W2 吞吐 +10.57%，B48/W2 −1.26% | [配对结果](experiments/E018_streaming-slots/analysis/paired.csv) · [逐批时间](experiments/E018_streaming-slots/analysis/costs.csv) | [T045 PASS](experiments/E018_streaming-slots/verification/review.md) |
| F200–201 | 真实 FP16 标定 532 组有序答案一致，闭环变化与锚点 56 批重算匹配 | [标定](experiments/E019_continuous-feed/results/gpu-001/run.json) · [动态复算](experiments/E019_continuous-feed/results/verify-001/run.json) | [T049 PASS](experiments/E019_continuous-feed/verification/review.md) |
| F202–209 | 取消排空仅小幅获益，逐页占槽和落位分组未提高端到端吞吐，B64 分派与 HBM 竞争超过隐藏的 18.4 µs | [配对](experiments/E019_continuous-feed/analysis/deltas.csv) · [上限](experiments/E019_continuous-feed/analysis/ceilings.csv) · [消融](experiments/E019_continuous-feed/analysis/factor.csv) | [T049 PASS](experiments/E019_continuous-feed/verification/review.md) |
| F210–211 | 物理页、查询归属和批内去重重建，gpu-002 共 20,480 条有序 Top-10 一致 | [输入](experiments/E020_return-path/results/owners-001/raw/summary.json) · [实机](experiments/E020_return-path/results/gpu-002/run.json) | [T053 PASS](experiments/E020_return-path/verification/review.md) |
| F212–217 | 掩码落位少写 45.41%，QPS +2.09%。直通共享算力最高 896.8 GB/s，同一评分器落位也能达到主点吞吐 | [配对](experiments/E020_return-path/analysis/selection.csv) · [推导](experiments/E020_return-path/verification/static_bound.txt) | [T053 PASS](experiments/E020_return-path/verification/review.md) |
| F218–219 | 额外评分器能越过 1 TB/s，容许的派发时间和片上容量均有约束 | [派发](experiments/E020_return-path/results/fee-001/raw/fees.csv) · [联合压力](experiments/E020_return-path/results/joint-001/raw/joint.csv) | [T053 PASS](experiments/E020_return-path/verification/review.md) |
| F220–222 | 固定 34.004 MB/查询，需越过 29,408 QPS。实机前端从本轮 1,923 降到 1,058 µs，冻结有序结果一致 | [预算](experiments/E021_software-feed/analysis/diagnosis_budget.csv) · [实测](experiments/E021_software-feed/results/gpu-001/raw/timing.csv) | [T057 PASS](experiments/E021_software-feed/verification/review.md) |
| F223–226 | 整页和范围 W2 均超过 1 TB/s。W3 范围增益不到 1%，增加 400 µs 两路均不过线 | [配对](experiments/E021_software-feed/analysis/anchors.csv) · [压力](experiments/E021_software-feed/results/stress-001/raw/grid.csv) | [T057 PASS](experiments/E021_software-feed/verification/review.md) |
| F227–229 | 实时头另核验召回 95.14648%。按 bank 轮转整组描述符计费后无净收益 | [在线](experiments/E021_software-feed/results/online-replay-001/raw/online.csv) · [轮转](experiments/E021_software-feed/results/bank-replay-001/raw/bank.csv) | [T057 PASS](experiments/E021_software-feed/verification/review.md) |
| F230–233 | 11.62% 重复评分可全部消除，归档 28,672 条有序答案，热核约快 11%，冷读仅快约 0.23% | [归属](experiments/E022_fused-pairs/analysis/pairs.csv) · [实测](experiments/E022_fused-pairs/analysis/gpu.csv) | [T061 PASS](experiments/E022_fused-pairs/verification/review.md) |
| F234–237 | 原子归属两轮下降，静态列表归属提高到 35,165 QPS，额外占用约 387 MiB | [两轮](experiments/E022_fused-pairs/analysis/paired.csv) · [静态索引](experiments/E022_fused-pairs/code/previous.py) | [T061 PASS](experiments/E022_fused-pairs/verification/review.md) |
| F238–239 | 只并行分段可得 34,942 QPS，列表归属额外增益不足 1%，受 HBM 忙期假设影响 | [实测](experiments/E022_fused-pairs/results/split-001/raw/split.csv) · [相对变化](experiments/E022_fused-pairs/analysis/vs_parallel.csv) | [T061 PASS](experiments/E022_fused-pairs/verification/review.md) |
| F240–243 | 两种下界保持全部有序键一致，投影反馈少读 2.31% 页和少算 2.82% 完整距离 | [选择率](experiments/E023_page-prune/analysis/selectivity.csv) · [GPU](experiments/E023_page-prune/analysis/gpu.csv) | [T065 PASS](experiments/E023_page-prune/verification/review.md) |
| F244–247 | 投影反馈 QPS 下降 21.15%，只延迟发布也下降 9.82% | [配对](experiments/E023_page-prune/analysis/paired.csv) · [重放](experiments/E023_page-prune/results/sim-001/raw/grid.csv) | [T065 PASS](experiments/E023_page-prune/verification/review.md) |
| F248–249 | 最终阈值提前已知时投影也只能少读 6.44%，另一套标定与整页路径均无净收益 | [诊断](experiments/E023_page-prune/verification/counts.csv) · [主表](experiments/E023_page-prune/analysis/primary.csv) | [T065 PASS](experiments/E023_page-prune/verification/review.md) |
| F250–253 | 重排使 31.70% 页的成员改变。联合界至多少读 0.2094% 页，绝大部分节省集中在相同向量的两条记录 | [选择率](experiments/E024_block-layout/analysis/selectivity.csv) · [反事实](experiments/E024_block-layout/verification/duplicate.csv) | [T069 PASS](experiments/E024_block-layout/verification/review.md) |
| F254–256 | 新布局每次判断只覆盖 1.99 至 3.97 条本列表引用，1 页块平均多花 61.58 µs/批控制成本 | [逻辑访问](experiments/E024_block-layout/analysis/traffic.csv) · [GPU](experiments/E024_block-layout/analysis/gpu.csv) | [T069 PASS](experiments/E024_block-layout/verification/review.md) |
| F257–259 | 重排剪枝最高 34,334 QPS、1,166.1 GB/s，两套标定均落后于仅并行分段 | [主表](experiments/E024_block-layout/analysis/sweep.csv) · [46 点](experiments/E024_block-layout/analysis/all.csv) | [T069 PASS](experiments/E024_block-layout/verification/review.md) |
| F260–263 | 全库两种共享表示，普通记录最多少读 0.2223%。四行码全量省页中 46.37% 来源于两条相同的零阈值输入 | [选择率](experiments/E025_shared-page/analysis/selectivity.csv) · [分解](experiments/E025_shared-page/analysis/attribution.csv) | [T073 PASS](experiments/E025_shared-page/verification/review.md) |
| F264–266 | 全量仅 8.79% 的页服务多个查询，4060 仅归属路径增加约 1,098 µs/批 | [逻辑读取](experiments/E025_shared-page/analysis/traffic.csv) · [GPU](experiments/E025_shared-page/analysis/gpu.csv) · [Nsight](experiments/E025_shared-page/analysis/kernels.csv) | [T073 PASS](experiments/E025_shared-page/verification/review.md) |
| F267–269 | 四行码免判断费时节省 3.33 µs/批，计费后净增 488.03 µs/批。主对照与普通批子集均落后 | [两套标定](experiments/E025_shared-page/analysis/calibrations.csv) · [普通批](experiments/E025_shared-page/analysis/clean.csv) | [T073 PASS](experiments/E025_shared-page/verification/review.md) |
| F270–272 | 普通查询中 95.11% 可绕过，前置筛选最多省 0.03632%。静态半径收紧后省 0.01057% | [触发与页数](experiments/E026_route-gate/analysis/gates.csv) | [T076 PASS](experiments/E026_route-gate/verification/review.md) |
| F273–275 | 硬截断存在漏解，要求保留阈值内每个引用时，初始阈值整表排除的省页上限仅 0.2035% | [反例](experiments/E026_route-gate/results/oracle-001/raw/examples.json) · [三种阈值](experiments/E026_route-gate/analysis/thresholds.csv) | [T076 PASS](experiments/E026_route-gate/verification/review.md) |
| F276–278 | 列表归属确认轮 1,195.8 GB/s，平均 17,407 个请求在途，其中 10,695 个在感测。平均同读单元排队 12.30 µs | [分解](experiments/E027_bandwidth-accounting/results/replay-001/raw/grid.csv) | [T080 PASS](experiments/E027_bandwidth-accounting/verification/review.md) |
| F279–281 | 同页序连续供页 1,365.3 GB/s，GPU 无等待、无争用上限 1,378.1 GB/s。无读单元排队且计算控制时间减半的端到端对照 1,799.5 GB/s | [系统和介质诊断](experiments/E027_bandwidth-accounting/analysis/comparison.csv) · [服务时间](experiments/E027_bandwidth-accounting/analysis/stages.csv) | [T080 PASS](experiments/E027_bandwidth-accounting/verification/review.md) |
| F282–283 | 2 TB/s 需每秒完成 8.94 亿页、周期降到 1,088 µs/批。复核 11 配置和 5 条原时间线 | [必要条件](experiments/E027_bandwidth-accounting/analysis/limits.csv) | [T080 PASS](experiments/E027_bandwidth-accounting/verification/review.md) |
| F284 | 确认轮 23,907 → 32,920 → 34,462 → 34,942 QPS，按该顺序首步占三步所省周期的 86.69% | [配对表](experiments/E027_bandwidth-accounting/analysis/sequence.csv) | [来源复核与复算范围](experiments/E027_bandwidth-accounting/handoff.md) |
| F285–286 | 前端实测降幅的 96.3% 对应核外残差。若固定每次先传半页，整份补读率须低于 11.2% 才省链路数据 | [推导与前提](experiments/E027_bandwidth-accounting/analysis/research_questions.md) | [核查范围](experiments/E027_bandwidth-accounting/handoff.md) |
| F287–289 | 连续范围回归、两遍有序键一致，所有 P 的热集判断约 7.04–7.08 ms/批 | [实机阶段](experiments/E028_bank-feedback/handoff-gpu.md) | [T091 PASS](experiments/E028_bank-feedback/verification/handoff-review.md) |
| F290–292 | 512 B 减少 40.16% 链路字节。最快 960 B/65,536 页补读命中 1.423%，25,812 QPS、825.5 GB/s | [扫描表](experiments/E028_bank-feedback/analysis/sweep.csv) | [T091 PASS](experiments/E028_bank-feedback/verification/handoff-review.md) |
| F293–294 | 最快点补读必命中为 25,753 QPS，免费反馈为 36,204 QPS。只清零等待、组调度和争用的串行上限为 26,523 QPS | [消融和预算](experiments/E028_bank-feedback/analysis/tables.md) | [T091 PASS](experiments/E028_bank-feedback/verification/handoff-review.md) |
| F295–296 | 同轮 2,048 次查询四臂候选距离及有序答案一致。GPU 整页比 NumPy 快 11.50%，比预分配 C++ 快 2.39% | [原始结果与差值](experiments/E029_ivf-device-pages/results/replay-001/raw/pairs.csv) | [T095 PASS](experiments/E029_ivf-device-pages/verification/review.md) |
| F297–298 | 连续区间少传 82.62% 字节，固定软件每批仅省 0.097 µs；九个全页参数点 GPU 相对 C++ 收益 1.69%–2.44% | [阶段和扫描](experiments/E029_ivf-device-pages/analysis/tables.md) | [T095 PASS](experiments/E029_ivf-device-pages/verification/review.md) |
| F299–301 | 发布描述符全量一致，四条查询逐候选距离一致；静态索引融合确认轮 +0.84% QPS，六项 GPU 核零费用反事实 +2.29% | [原始钟表](experiments/E030_spann-fused-submit/results/confirm-indexed-001/raw/passes.csv) | [独立复核](experiments/E030_spann-fused-submit/verification/review.md) |
| F302–305 | 全轨迹逐候选距离和有序键一致；262,144 页一段相对公平整批的确认轮 +14.02 QPS、P99 −34.14 µs；评分受回传写多耗 170.60 µs/批 | [原始回放](experiments/E031_spann-segment-submit/results/replay-confirm-001/raw/passes.csv) | [独立复核](experiments/E031_spann-segment-submit/verification/review.md) |
| F306–308 | 显式通道寻址全量正确，bank 串行消耗 62.2% 的分段周期收益，两模型的尾批身份不同 | [新实验](experiments/E032_ocp-bank-submit/README.md) | [复核](experiments/E032_ocp-bank-submit/handoff-review.md) |
| F309–311 | 固定 E031 与读计数阈值百万，0.1 ms 损失 0.33%，1 ms 损失 18.61%，后者写时仅占 0.649% | [假设](experiments/E033_spann-refresh/handoff-sources.md) · [闭环](experiments/E033_spann-refresh/analysis/closed.csv) | [T111 PASS](experiments/E033_spann-refresh/verification/review.md) |
| F312–314 | 每个精排段覆盖所有域。1 ms 排他下定速输入 34k，平均服务 4.325 ms，排队 8.634 ms，过载 | [范围](experiments/E033_spann-refresh/analysis/scope.csv) · [开放到达](experiments/E033_spann-refresh/analysis/open.csv) | [T111 PASS](experiments/E033_spann-refresh/verification/review.md) |
| F315–317 | 同一批 LAION 查询全量结果一致。发令时复用无收益，段门铃时少感测 1.87%，QPS +1.82%，P99 −80.19 µs。延长源平均占槽 22.28 ms | [主表](experiments/E034_bounded-page-reuse/analysis/paired.csv) · [载荷](experiments/E034_bounded-page-reuse/results/scores-002/raw/scores.json) | [独立复核](experiments/E034_bounded-page-reuse/handoff-review.md) |
| F318–319 | NVMe 读回收干扰读峰值 2.5 ms，按两套 HBF 参数估算 256 页串行读写擦工作量为 20.92 或 31.72 ms。两者均不能直接用作同 die 连续停读时间 | [文献与换算](experiments/E033_spann-refresh/analysis/refresh-latency.md) | 原文核对与算式复查 |
| F306–308 事后复核 | E032 两遍最忙 bank 分别读 15,725、15,722 页。若第一遍最初 20,000 个页范围全部拆为独立 64 B 读，共 718,368 条命令，不能同时放进各通道信用窗口 | [分析与假设](docs/research/hbf-accuracy-20261223/README.md) · [派生结果](docs/research/hbf-accuracy-20261223/derived.json) | T122 从 E025 独立重建，T123 复核命令口径 |
| F325–328 | 详细协议的 bank、有限 Core、64 B 分片、burst、末拍回收与独立信用。92 正例和 10 个预期拒绝 | [E036](experiments/E036_detailed-hbf-p0/README.md) | [T126 PASS](experiments/E036_detailed-hbf-p0/verification/detailed-001.json) |
| F329–330 | 31,143,678 个 E032 范围与 E025 逐条一致。324 组冷读必要条件，204 组排除两目标，84 组只排除 34k，36 组未排除 | [上界与下界](experiments/E036_detailed-hbf-p0/analysis/bounds.csv) | [T126 PASS](experiments/E036_detailed-hbf-p0/verification/review.md) |
| F334 | 20,000 页两种模式的窗口用时比为 5.55（256 条信用）和 1.69（1,024 条）。16,384 档 split 超时，未用于统计 | [窗口事件复算](experiments/E036_detailed-hbf-p0/pressure/README.md) | [T126 PASS](experiments/E036_detailed-hbf-p0/verification/review.md) |
| F335 | 512 GiB 固容。在相同映射、缓存和路由下，同 bank 八页窗口仅改仲裁门从 2.405397 增到 16.419397 µs | [同路由对照](experiments/E037_hbf-sg3-validation/results/contrast-001/run.json) | [T133 PASS](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F336 | 48 个打包样本。连续 1、3、64 个整页的响应至少 19、56、1195 个 flit。热读段感测与 Core 均为零 | [打包及事件](experiments/E037_hbf-sg3-validation/README.md#methodology) | [T133 PASS](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F337 | 每模块 32 MiB，16 通道 192/188 档冷读整窗为 3.034400/2.971928 TB/s，16→32 MiB 增量为 3.071904/3.007894。188 档 128/160 MiB 为 2.998821/3.000631 | [完整窗口](experiments/E037_hbf-sg3-validation/coordinator/README.md) | [T133 PASS](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F338 | 按论文假设限制端口、plane、TSV，1→2 MiB 增量分别为 0.480690、0.515524、1.024000 TB/s。保留缓存但同 bank 串行同样只有 0.515524 | [降配对照](experiments/E037_hbf-sg3-validation/analysis/verified/pairs.csv) | [T133 PASS](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F339 | 固定并发、地址和 192 档，tR 为 3、4、20 µs 时，增量只有 2.636769、2.006174、0.415660 TB/s | [感测反例](experiments/E037_hbf-sg3-validation/verification/slow-independent.json) | [T133 PASS](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F340 | Li 等 8 个开发点的成对增量为 896、224、14、14 µs，绝对完成窗相对 HBF-Sim 最大差 2.116% | [页服务](experiments/E037_hbf-sg3-validation/analysis/verified/service.csv) | [T133 PASS](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F341 | Li 等 9 个介质饱和点的感测量和峰值并行度匹配，介质带宽最大绝对相对差 1.927% | [介质饱和](experiments/E037_hbf-sg3-validation/analysis/verified/media.csv) | [T133 PASS](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F342 | 相对 FlashLab 的均衡突发吞吐中位差 +16.512%，阶段对照后 +10.097%。到达改为 2 ns 一页后 −0.387%，不覆盖原超线 | [独立控制器诊断](experiments/E037_hbf-sg3-validation/coordinator/README.md) | [T133 复算通过，原诊断未通过](experiments/E037_hbf-sg3-validation/verification/review.md) |
| F343 | 原 38k 设计每遍 11,559,448 页，原答案 9,742/10,240 命中，计费与地址按两遍各自冻结。 | [输入与质量](experiments/E038_anns-sg3-replay/input/README.md) | [T136 通过](experiments/E038_anns-sg3-replay/verification/selection-002.json) |
| F344 | 静态整页执行与普通详细路径的 14 组 31,812 读和独立 10 组 1,808 读在抽样中相符。 | [受限正常读差分](experiments/E038_anns-sg3-replay/driver/parity-receipt-001.json) | [T136 通过](experiments/E038_anns-sg3-replay/verification/parity-001.json) |
| F345 | 2 µs 独立 plane 两遍为 37,927.70 / 38,041.01 QPS。合并 37,984.27，逐遍门槛未通过。 | [闭环主实验](experiments/E038_anns-sg3-replay/analysis/matrix-001/summary.csv) | [T136 通过](experiments/E038_anns-sg3-replay/verification/matrix.json) |
| F346 | 独立 plane 的 3/4 µs 合并为 30,333.25 / 25,135.38 QPS。 | [感测时间敏感性](experiments/E038_anns-sg3-replay/analysis/matrix-001/sensitivity.svg) | [T136 通过](experiments/E038_anns-sg3-replay/verification/matrix.json) |
| F347 | 严格同 bank 的 2/3/4 µs 合并为 10,651.78 / 7,160.16 / 5,392.52 QPS，均超过 10 ms 平均延迟。 | [同路由仲裁](experiments/E038_anns-sg3-replay/analysis/matrix-001/summary.csv) | [T136 通过](experiments/E038_anns-sg3-replay/verification/matrix.json) |
| F348 | 最忙 bank 首次读 22,818 页，即使后续完美复用，2 µs 严格仲裁下也至多 22,438.43 QPS。 | [解析上界与缓存](experiments/E038_anns-sg3-replay/verification/historical.json) | [T136 通过](experiments/E038_anns-sg3-replay/verification/residency.json) |
| F349 | 主实验两遍相对旧完成窗增加 210.261 / 278.933 µs。其中接收与评分争用罚时增加 314.733 / 242.500 µs。 | [旧目标 GPU 条件费用](experiments/E038_anns-sg3-replay/input/historical.json) | [T136 通过](experiments/E038_anns-sg3-replay/verification/matrix.json) |
| F350 | GPU 从排名和目录生成逐页请求。常驻 Graph 的批内计数同步从 16 次降为 0。 | [设备测量](experiments/E039_gpu-ftl-sg3/gpu/README.md) | [T143 通过](experiments/E039_gpu-ftl-sg3/verification/production-001.json) |
| F351 | 原序和无侧表各重算 20,480 个有序结果，逐键一致，每遍命中 9,742/10,240。 | [原序答案](experiments/E039_gpu-ftl-sg3/verification/score-003.json) | [T143 通过](experiments/E039_gpu-ftl-sg3/verification/score-004.json) |
| F352 | 固定原序、2 µs、独立 plane 下分别为 38,540.71 / 38,530.66 QPS。采用实测分项外推。 | [逐遍账单](experiments/E039_gpu-ftl-sg3/analysis/result-001/summary.csv) | [T143 通过](experiments/E039_gpu-ftl-sg3/verification/matrix-001.json) |
| F353 | 无侧表 38,513.61 / 38,498.47 QPS。另保留旧准入残差和返回费用得 38,162.45 / 38,171.87。 | [旧开销对照](experiments/E039_gpu-ftl-sg3/verification/residual-001.json) | [T143 通过](experiments/E039_gpu-ftl-sg3/verification/stable-ledger-001.json) |
| F354 | 原序六种场景共 138,713,376 页。严格同 bank 下 2 µs 合并 10,681.04 QPS，三个档位的平均响应均超过 10 ms。 | [合并结果](experiments/E039_gpu-ftl-sg3/analysis/result-001/pooled.json) | [T143 通过](experiments/E039_gpu-ftl-sg3/verification/matrix-001.json) |
| F355 | SG3 无维护时的三入口差分核对 942 条读和 60,288 个符号扇区。控制联调第一遍时钟复现 E038。 | [设备地址和事件](experiments/E039_gpu-ftl-sg3/verification/micro-003/review.json) | [T143 通过](experiments/E039_gpu-ftl-sg3/verification/live-003.json) |
| F356 | 三次联调各由 GPU 接收 47,347,499,008 B。冻结两遍与 E038 一致，无侧表第一遍与新矩阵一致。 | [联调与答案记录](experiments/E039_gpu-ftl-sg3/analysis/closure-001.zip) | [T143 通过](experiments/E039_gpu-ftl-sg3/verification/review.md) |
| F357 | SK hynix 的八路与 2 µs 为论文假设。换用首代 1.6 TB/s 预算，同载荷无损上限 34,604 QPS。 | [E040](experiments/E040_sg3-sustain/configs/sources.md) | [T146](experiments/E040_sg3-sustain/verification/review.md) |
| F358 | 1/2/4/8 路合并分别约 10,682、19,825、30,313、38,506 QPS，四路乐观逐遍上界也低于 38k。 | [E040](experiments/E040_sg3-sustain/analysis/result-002/summary.csv) | [T146](experiments/E040_sg3-sustain/verification/envelope-001.json) |
| F359 | 1.5 ns/条仍过线，2 ns/条降至合并 35,419 QPS。基线 10 µs 滑窗内峰值 10,000 条。 | [E040](experiments/E040_sg3-sustain/analysis/result-002/pooled.json) | [T146](experiments/E040_sg3-sustain/verification/sweep-001.json) |
| F360 | GPU 动态元数据串行验证本地约 1,950 M页/s，映射主存约 369 M页/s。单组评分与控制压力联合运行未证明能隐藏争用。 | [E040](experiments/E040_sg3-sustain/gpu/accounting-002.json) | [T146](experiments/E040_sg3-sustain/verification/gpu-002.json) |
| F361 | 八个动态窗口 GPU 复核 92,475,584 条 ACK 和 27,884 条变址读。每遍相同的 80 MiB 迁写源内容已独立复核。 | [E040](experiments/E040_sg3-sustain/gpu/handoff-001.json) | [T146](experiments/E040_sg3-sustain/verification/media-002.json) |
| F362 | 只加 GPU 读保护与控制费用为 38,262.98 / 38,250.09 QPS。 | [E040](experiments/E040_sg3-sustain/analysis/result-002/summary.csv) | [T146](experiments/E040_sg3-sustain/verification/refresh-001.json) |
| F363 | 四种迁写策略均未达 38k。每八页让读的前台合并 25,768.81 QPS，计至维护排空为 15,911.46。 | [E040](experiments/E040_sg3-sustain/analysis/result-002/pooled.json) | [T146](experiments/E040_sg3-sustain/verification/refresh-001.json) |
| F364 | 两种页序的读页与归属一致。批内同列表合并减少 6.95% 页请求，未单测其 QPS。 | [GPU 对照](experiments/E039_gpu-ftl-sg3/results/order-gpu-001/raw/checks.json) · [计数](experiments/E039_gpu-ftl-sg3/analysis/order-context.json) | [T149](experiments/E039_gpu-ftl-sg3/verification/order-precheck.md) |
| F365 | SG3 同一只读 FTL 下，FP32 普通列表 38,955.22，GEMM 普通列表 39,461.79，GEMM 轮转 38,506.04 QPS。 | [配对时钟](experiments/E039_gpu-ftl-sg3/analysis/order-001/summary.csv) | [T149 通过](experiments/E039_gpu-ftl-sg3/verification/order-review.md) |
| F366–367 | 固定命令与收费，双槽、跨批分别增加 2,352 与 11,084 QPS | [逐遍](experiments/E039_gpu-ftl-sg3/analysis/pipeline-001/clock.csv) | [T151 通过](experiments/E039_gpu-ftl-sg3/verification/pipeline-review.md) |
| F368 | 只读和有刷新分列，明确前台响应与后台排空口径 | [数据](experiments/E039_gpu-ftl-sg3/analysis/pipeline-001/maintenance.csv) | E040 与 2b70 已有复核，补充汇总自查 |
| F369 | 截图 84 档逐批或逐组计费 | [主图](experiments/E046_motivation-sg3/figures/recall-qps.png) | [达标点](experiments/E046_motivation-sg3/analysis/main/targets.csv) |
| F370–371 | B4、B64 有效字节与回传时间分列 | [主表](experiments/E046_motivation-sg3/analysis/main/all.csv) | [复核](experiments/E046_motivation-sg3/verification/review.md) |
| F372 | H200 + SG3 478 个配置，95% 质量门槛与 10 ms 均值下五法各自调参 | [最优点](experiments/E047_h200-comparison/analysis/main/best.csv) | [独审](experiments/E047_h200-comparison/verification/review.md) |
| F373–374 | B4/W1 到原始 SPANN 最优点，供数增加 39.67 个百分点。BANG 及 IVF 对尾批和标定费用敏感 | [供数](experiments/E047_h200-comparison/analysis/main/delivery.csv) · [尾批](experiments/E047_h200-comparison/analysis/main/tails.csv) | [独审](experiments/E047_h200-comparison/verification/run.log) |
| F394 | W1 仍可重叠，关闭后 BANG 和 RUMMY 吞吐各降 4.04% 和 30.38% | [逐点核对](experiments/E049_original-serial/analysis/grid.csv) | [独审](experiments/E049_original-serial/verification/review.md) |
| F395 | 无流水原始 SPANN B160 为 27,127 QPS，867.28 GB/s，供数时间 41.52% | [最优点](experiments/E049_original-serial/analysis/best.csv) | [SPANN 对照](experiments/E049_original-serial/analysis/spann_paths.csv) |
| F396 | E050 补齐在线目录价格，146 个主配置，107 个达标 | [十个最优点](experiments/E050_serial-sharing/analysis/best.csv) | [独审](experiments/E050_serial-sharing/verification/review.md) |
| F397–398 | BANG B384 的合并节省 8.47 µs，增加 302 µs 规划。整批约束下仍领先，固定 B128 则 SPANN 更快 | [同宽](experiments/E050_serial-sharing/analysis/paired.csv) | [完整批](experiments/E050_serial-sharing/analysis/full_fit.csv) |
| F406–407 | B160 全程 SPANN 在 L0、L1 分别快 2.81%、10.48%。BANG 合并后少发 2,048 页，少 36 次感测 | [主表](experiments/E052_bang-b160/analysis/main.csv) | [独审](experiments/E052_bang-b160/verification/review.md) |
| F409 | 双槽两批的 30 个边界均已完成前端，等槽占墙钟 21.69% | [时间拆分](experiments/E039_gpu-ftl-sg3/analysis/slot-gaps.md) | [T191 独审](experiments/E039_gpu-ftl-sg3/verification/slot-gap-review.md) |
| F412–414 | 固定两槽与读取量，调整首组、路由和执行顺序，校准后 43,040 QPS，1,923.90 GB/s。冷启动同费用上界 1,991.96 GB/s | [主表](experiments/E053_slot-flow/analysis/main.csv) | [T195 独审](experiments/E053_slot-flow/verification/review.md) |
| F415–417 | 26 档。四槽限三组主价略胜双槽，计入高价后反转。按实际占用缩池的 GPU 落位检查通过 | [主表](experiments/E054_subslots/analysis/main.csv) | [T197](experiments/E054_subslots/verification/review.md) |
| F426–428 | 32 档。调速降低了精排争用，逐组计入调度开销后均未超过固定 K4/L3。当前计时和工作量下无法达到 2 TB/s 有效带宽 | [主表](experiments/E056_phase-prefetch/analysis/main.csv) | [T207](experiments/E056_phase-prefetch/verification/review.md) |
| F429–431 | 六方法独立调批，960 组，34 个历史配置精确复现。BANG 仅 B160 | [选优](experiments/E057_tuned-recall/analysis/at95.csv) | [T212](experiments/E057_tuned-recall/verification/review.md) |
| F436–438 | 同 3 GiB 活动上限下，64 MiB 固定深度让数据到齐后平均等 1,529 µs。按下一块就绪调节降到 77 µs。计入额外成本后吞吐仍低于原 1 GiB 分块 | [占槽与回写](experiments/E062_fine-prefetch/cal/priced.png) | [T231](experiments/E062_fine-prefetch/verification/review.md) |

## Decisions

D051 2026-12-28，F433–435。H091、H092 仅限冻结范围支持。采用 MQSim 命令时延与组选择，保留 HBF 的独立 plane、GPU FTL 和详细协议时钟。八路只作条件点，继续 G3 HOLD。

E055 只用于同批曲线。跨批宽峰值另测，不用单批模拟推断在线持续能力。T201 原稿保持不变，G3 HOLD。
D001 2026-12-16，按本机现存真实数据和用户此前约束选择 30M SPANN、IVF 与 BANG 为恢复点，先在 G2 区分并发、流量、计算和控制路径，再讨论方向。

D002 2026-12-16，G2 的容量机会 GO，仅针对本地 SPANN p35。F040–041、F080–081 和 F090–092 经 T010、T018、T020 交叉复核。保持 82,527,928 个逻辑归属，只存 30M 份原向量。GPU 用按页位图去重，生成升序地址并直接按返回页槽打分。单份每查询多读 68% 页，默认 HBF 每批仅多等 111.24 µs。扣除共同的历史路由后仍保留 91.13%，但 QD 4096 同口径降到 87.02%。目前只在一套数据和固定路由下检验容量权衡，不能据此宣称普遍提速。

D003 2026-12-16，面向论文的 G3 结论 HOLD。F030–039 说明已有 HBF 检索和近存重排研究。特别是 [FusionANNS §3.1–3.2](https://www.usenix.org/system/files/fast25-tian-bing.pdf#page=7) 已保留列表 ID 的多重归属、单独存放原始向量，先用 GPU PQ 过滤以减少 SSD 精排 I/O。单独提出拆分存储或去重不足以支撑创新。待检验的区别是高并发时对多个重叠列表一次发布大量完整向量页，直接精确扫描，决定在何种读并发、GPU 代价与容量预算下值得少复制。仍需与已有过滤路径、部分复制及真实 DRAM 与 NVMe 的实测服务曲线同条件比对。带宽扫描不能替代设备实验。

D004 2026-12-16，F110–114 和 T025 更新 D002 的适用边界。94.73% 只用于 E009 的原始介质对照。纳入接收时新增收发相对成本 237.55 µs/批，超过原有 97.31 µs，拒绝 H012、H013。QD 4096 后优先减少回传量，QD 512 时优先减少感测次数。

D005 2026-12-16，G2 有条件 GO。H015 在 F140–142 的协议假设下通过，T029 对主测和确认轮独立复算。G3 HOLD。控制器命令语义、相对更强全副本的增益以及相对已有方法的新颖性仍须分别验证，参见 F130–139。

D006 2026-12-16，F170–175 记录用户指定的 3 TB/s 接收情景。H018、H019 均拒绝。固定 B 时跨批流水有效，优化各自 B 后没有稳定优胜者。接下来优先分离精排核与主机耗时。原容量布局、掩码协议问题保留。

D007 2026-12-16，F180–189。H020、H021 拒绝。固定 B 的跨批收益明显，但两轮分别调优后未稳定达到门槛。采用逐页写入时间核算共享 HBM，保留窗口持续预留模型。优先将路由后的控制工作留在 GPU，并测试分段页槽回收。实机 H200 校准待具备设备时再做。

D008 2026-12-16，F190–199。E018 的 H022、H023 在 E017 基线下通过。增加按实际批大小分配的整批共享池为强对照。B64 分段，B48 依据吞吐和 P99 目标选择整批或分段，保留原控制路径问题，等待更强的独立工作负载检查。

D009 2026-12-16，F200–209。H024、H025 均未达。保留原顺序整组预留，连续供页作为加强对照。到达分组仅作为降低 B64 P99 的可选项，后续检验只处理跨界页和减少前端同步的价值。

D010 2026-12-16，F210–219。H026、H027 均未达。连续范围与任意掩码的吞吐差低于 0.1%，保留连续范围和同评分器先落位为工程对照。额外评分器过线仅用于设定硬件工作点。

D011 2026-12-16，F220–229。H028、H029 在固定模型中通过。GO 以 GPU 端生成页请求、B64/W2、两块 2 GiB 为软件基线，支持单命令连续子范围时优先按范围落位。HOLD 真实设备 1 TB/s 主张，先验证目标设备投影。D010 的独立评分器结果限定于旧前端。

D012 2026-12-17，F230–239。H030 未通过。GO 保留并行分段作为不合并的对照，要求每个查询对每个向量仅评分一次时使用列表归属。HOLD 稳定吞吐提升的主张，需验证真实缓存与外部写入竞争。

D013 2026-12-17，F240–249。H031、H032 均未通过。保留无等待的仅并行分段。新界先评估真实阈值下的免判断费收益，再决定是否实现。

D014 2026-12-17，F250–259。H033 的省页量不足以支持 H034。保留仅并行分段，不采用当前联合界。G3 保持。后续先用按批配对的实际省页量及成本上限评估共享判断。

D015 2026-12-17，F260–269。H035 成立，H036 未通过。按物理页共享表示仍需逐个查询判断。当前两套界的省页量无法覆盖归属与判断成本，维持仅并行分段及 G3。

D016 2026-12-17，F270–275。触发开关可以放在路由阶段。维持仅并行分段及 G3。下一步先检验能否在发页前显著降低第十名上界，并控制实现代价。

D017 2026-12-17，F276–283。保留 G3 和仅并行分段，列表归属可选。下一轮按读单元有效并发与 GPU 服务周期共同验收。所有地址同时已知、无冲突及费率减半只用于归因。

D018 2026-12-18，F287–294。保留 G3 和仅并行分段的一次范围回传。全量前缀判断未达吞吐目标。若继续这个方向，先把端到端模型内的每批判断和发布费降到 990.3 µs 以内，再检验驻留期内的反馈。

D019 2026-12-21，F295–298。IVF–RaBitQ p350/B4/W1 保留两级 GPU 整页发布作为本轮基线。固定同一软件，媒体等待清零最多提高约 2.67% 的吞吐。后续优先考察占时较多的初筛、长码解码和跨批重叠。该决策限于 IVF 读路径。

D020 2026-12-21，F299–301。将 E030 索引融合作为只读静态 SPANN 的后续实验对照，普通融合作为低显存对照。E022 可选列表归属需同轮实测才能区分约 0.20% 的差距。[实验](experiments/E030_spann-fused-submit/README.md)

D021 2026-12-21，F302–305。静态 SPANN 的目标卡验证先取 262,144 页/段，对照同样可在评分准备前发读的整批。保留 E030 历史计费口径。该点吞吐余量仅 0.72 µs/批，尚需校准真实目标的门铃和额外前端争用。[比较](experiments/E031_spann-segment-submit/analysis/model_grid.csv)

D022 2026-12-21，F306–308。按工作负载的真实 GPU SQ 做分段对照。此 1,024-bank 单感测模型中分段主要影响尾批，吞吐改善很小；优先标定目标 bank 并发度。[归因](experiments/E032_ocp-bank-submit/analysis/ablation.csv)

D023 2026-12-22，F309–314。保留 35k 基线和分散读计数，器件外推待定。若验证刷新隔离，固定后台工作量和触发页，对照等整段就绪与先评分已到页再合并。百万次参考下，250 µs 为八组均过 34k 的已测最长连续阻塞。[分组](experiments/E033_spann-refresh/analysis/phases.csv)

D024 2026-12-22，F315–317。发令点错过全部已释放源。门铃时登记存活且完整覆盖的页在当前有限槽模型中可行。平均每 B64 的额外关键路径成本预算 353.13 µs，尚待实测后判断设备吞吐。[报告](experiments/E034_bounded-page-reuse/README.md)

D025 2026-12-23，按用户指定的范围，将历史快速页时钟与等效读单元模型统一归为 Example。保留既有代码、GPU 实测与原始运行。全局仅以 EventLab Host/Device 详细协议路径产生新的 HBF 时序证据，独立裁判和解析界用于核验。旧 QPS、P99、优化排序均不可直接转用。

D026 2026-12-23，F325–330、F334。T126 对 H051/H052 的正常读子集复审通过，支持该配置内的机制与资源约束分析。未验收完整 AXI/UCIe、目标硬件绝对精度、功耗可行性、生产查询 P99 或历史优化的端到端排序。设备预测保持 HOLD。[证据与边界](docs/ACCEPTANCE.md)

D027 2026-12-24，F335–342。仅将 [E037](experiments/E037_hbf-sg3-validation/coordinator/README.md) 接受为公开架构假设下的条件可达性与瓶颈核验。保留一个 EventLab 详细时钟与旧默认值。论文应并报两档整窗、增量、严格同 bank 的失败点和异源控制器差异。仅把额定有效带宽作为输入。尚未达到设备精度、长期功耗和应用性能的验收条件。

D028 2026-12-24，F343–349。采用 E037 的 SK hynix 论文架构作为 ANNS 条件主实验，保留严格同 bank 和 2/3/4 µs 完整交叉。准许报告原设计“约 3.8 万 QPS”，必须并列两遍和前提，拒绝“两遍均 ≥38k”。不回调参数。通用详细入口与整页执行共享 EventLab 资源，逐事件对照限于抽样，硬件与目标 GPU 预测保持 HOLD。

D029 2026-12-24，F350–356。H058、H059、H060 在已登记的只读和目标时钟前提下得到支持。报告原序配对、无侧表主张和保留旧开销的独立对照，保留严格同 bank 与 2/3/4 µs 的完整原序矩阵。无侧表较慢一遍高出门槛 1.31%，前端吞吐及接收争用仍待硬件约束。不得把条件模拟结果称作 HBF 实测或将全部差额归于消除 CPU。

D030 2026-12-24，F357–363。H061–063 的普遍 38k 表述均有反例。保留 D029 在 E039 无维护时的条件判据，新增 E040 分组、接口与维护对照。动态维护允许报告已核验的 GPU 版本和回收功能。长期吞吐和实物硬件标定维持 HOLD。

D031 2026-12-24，F364–365。论文归因区分原 SPANN、已含固定 93/38 和批内合并的项目基线、同一 GPU FTL 的路由和排序增量。将 GEMM 普通列表列为强对照。保留原 100 页轮转作历史重放，不把旧模型的排序收益迁移到 SG3。

D032 2026-12-24，F366–368。主窗口报告流水归因时保留已合并的 B64 及 1.25 倍容量。跨批流水增益包含路由和发页提前。独立报告未清迁写量，不宣称刷新下可持续 38k。

D033 2026-12-24，F369–371。供数按实际响应序列化区间并集，平均通道占用、GPU 落位忙碌与有效带宽分列。维护与只读、B4 与 B64 的分母严格分开。

D034 2026-12-24，F372–374。动机图采用统一设备及各自可行的批宽和并发，另示同形状 SPANN。以[时延预算](experiments/E047_h200-comparison/figures/latency.pdf)表达排序的变化。有效带宽与单位查询工作量一起报告。保留 E046 作为历史 4060 对照。

D037 2026-12-24，F394–395。按用户指定定义，动机基线使用同一模拟器、GPU FTL 和原始适配器，允许调批宽，禁用软件双槽、应用计算和取页重叠、E039 主辅布局与选择性回传，保留各自移植时的页面封装和批内合并。E047 允许流水的调参结果及 E039 优化版单列。

D038 2026-12-25，F396–398。动机数据采用 E050 无流水 L0 与 L1，在相同质量门槛下保留各自调批和同批对照。E049 的离线图页规划仅用于估计补收成本前的差异。主结论限于本次具体适配器与同一模拟器。

D040 2026-12-25，F406–407。固定 B160 时引用 E052，并列全程与完整批结果。各自选优仍引用 E050。

D042 2026-12-25，F409。SPANN 五组拆成原始与主辅两套执行路径。区分供数占比、通道平均占用和有效带宽占峰值，另列 GPU 显式等待。

D045 2026-12-25，F412–414。保留 E039 FP32 和 GEMM 双基线。在 E053 的同任务模拟中并列 1.25 和 1.50 GiB 首组及准入后路由优先，两者校准后吞吐仅差 0.17%，独立列出计费敏感性。未更改生产默认或 G3 状态。

D046 2026-12-27，F415–417。E054 达到主计价下的数值判据。延续 E053 作为基线，四槽限三组列为吞吐对照，八槽限三组列为延迟对照。鉴于差距小、调整费用后反转，保留原默认实现。

D049 2026-12-28，F426–428。H086 仅按预设 2 µs/组的合并结果达到数值门槛。逐组计费结果反转，继续以固定 K4/L3 作为该组对照，不更改原默认。

D050 2026-12-28，F429–431。采用 E057 作为用户指定的独立调批图，保留 E055 作 B4/L1 对照。G3 HOLD。

D052 2026-12-29，F436–438。H093 的联合判据未满足。以原 K4/L3 保持吞吐参照，小块方案保留为 P99、活动槽容量和预取反馈对照。未改变默认实现或论文，G3 HOLD。

## Negative knowledge

- E061 的 3/4 µs 八路及 2 µs 四路均低于 38k。每 die 一条多平面命令即使有 92.26% 的页参与成组，平均仅 3.35 页/命令，不能替代独立感测。

E057 使用同一查询集选批并报告吞吐。CAGRA 应用计时依赖合成微基准，IVF B120 全批均值为 10.046 ms。不能解释为线上延迟保证。

E055 的 RUMMY-style 与 CAGRA-style 在 95% 门槛下差约 1.4%。应用计时模型不同且敏感性范围重叠，不据此判断稳定快慢。
- E039 吞吐和响应可同向增加。比较两批与一批的平均响应时应同时给完成间隔。另一工作树 E041 有同名空闲调度的 10 次、11 次触发两组，制图已按运行 ID 划分，避免混淆。

- E039 在同样的 GEMM、半精度头搜索上启用旧 200 桶轮转，合并吞吐分别下降 2.42%、2.41%。未做等效 CPU FTL 替换，不能给出纯卸载加速。

- E040 只看前台会把每页让读约 25.86k 误作高效持续策略，实有每遍 19,373 个待写页，计至排空约 4.03k。单组评分和控制核的区间重合也不等于节省并发时间。

- E039 的旧回读控制与 Graph 的整遍差不能都算在 8 B 计数回读上。同卡对照中约 95% 的控制回环差额来自发核方式。GPU 轮询桥只验证依赖关系，不能把它当作每秒 4.29 亿请求的物理控制器。

- RTX 4060 上同时启动两个流未必发生核重叠。E039 在首轮排队后改为低占用写入并记录 GPU 内部窗口。目标 HBM 并发带宽仍待独立测量。

- 用相同主机峰值、感测与传输假设复现 3.0719 TB/s 增量，不能证明硬件预测精度。打印到三位小数还会把 2.999993790 和 3.000010412 都写为 3.000。正式判定直接比较字节和皮秒。
- 关闭同 bank 的 plane 并行时要固定路由和缓存。单 plane 拓扑会同时缩小缓存，原始线性地址还改变了 die 和 TSV 路由。E037 保留原组，另加同路由与只切换仲裁的对照。

- 以 20 µs 除以 16 ns 得到的 1,250 对应 256 GB/s 原始线速的在途页数。只改 E036 的 bank 数还会改变容量、地址映射和缓存，无法据此校准单栈物理并行度。由峰值反推感测时间后，不能再用同一峰值证明预测精度。

- E036 中的 64 条请求前缀两臂只差 36 ps，扩到 20,000 页且每通道 256 条时相差 5.55 倍。不能从短样本外推饱和行为，也不能从命令数的减少倍数直接推断吞吐。单通道确实能用满 16,384 个命令名额，尚不能据此补齐多通道整窗的缺失时长。

- E034 的 3.85% 对应固定 16 个批对的静态覆盖机会。延续宽范围根页和全部 30 个相邻边界的命中有不同的分母。
- E033 读计数全零时短轨迹没有刷新。没有使用历史的初值会掩盖影响。平均写占比也无法预测等最后一页的段级停顿。缩短单次排他时长的扫描不能证明将等量刷新拆分后的收益。
- E032 不能把 20,000 个等效读单元的 E031 QPS 外推到 1,024 个独立 bank。每页累计等待也不能直接当成端到端损失。
- 65,536 页的首段最快，整图额外生产费用和背压使模型 QPS 下降。不能从首段就绪时间直接预测端到端吞吐。
- 对默认 SPANN，页获取与评分部分重叠。索引融合提前发布 33.39 µs/批，批周期只净省 15.33 µs。
- E029 的 1,344,942 个感测页在四种策略中相同。跨两波大幅删减链路字节对默认模型关键路径的作用不到 0.1 µs/批；在途占比随更长的感测时间上升也可能伴随 QPS 下降。
- E028 将单槽改为双槽，在最快点多省 22,720 次感测，吞吐近乎相同。已覆盖的感测不能按次数乘 20 µs 计作净省时。
- E027 的 QD 满并不保证 20,000 个读单元同时感测。同页序只消除供页依赖无法达到 2 TB/s，减少回传字节也不会减少 4 KiB 感测次数。

E026 不宜把查询绕过率等同于批次绕过率。第十头之后仍可能出现更近的成员。零阈值记录存在按 ID 决胜的并列情况，不能直接返回头部候选。

E025 跨列表合并能少做 15.95% 的重复查询页判断，但平均每页只有 1.095 个不同查询。普通查询的四行摘要逻辑读取量是所省回传的 42.45 倍。不要把两条重复输入的约 95.5% 单组剪枝率外推到一般查询。

SPANN 34 列表的单档文件供数与预备载荷结果为 1,123 和 2,545 QPS，HBF 等待都约 0.139 ms。复现需配对控制。BANG L76 有一遍召回低于 95%，稳健比较可用 L77。

- F020–022 的 warp 归并主假设失败。主机小数组整理带来的 21.37% 提升只属于当前控制路径，不能归给 HBF，也不能与其他轮次提速直接相乘。
- F060–072 的原生裁剪在单独校准后仅覆盖 94.60%。强化基线利用测试样本事后选点，有利于原生方法。相对该对照自适应节页 13.35%，默认 QPS 提升 1.76%，不支持 H008 要求的 5% 提升。只有较低 QD 才见较大平均收益。
- E009 里 249/256 个批号单份更慢，峰值并发改变可承受的读放大。GPU 算法、物理容量、逻辑归属必须分别列出。
- H014、H016 的预取收益成立于未限接收或固定 GPU 算时的模型。在本机真实双流写入和路由压力下，F160–161 的组合吞吐仅增 2.46% 和 2.53%，尾延迟上升，拒绝 H017。
- F140–142 的平均领先可复测，主测 P99 差的置信区间跨零。两轮查询及顺序相同，尚无法推断其他查询的尾延迟。
- F170–175 中跨批预取的零暴露等待不表示实际存储时间为零。两次调用分组结果不能代表单核内部的增量发布。

- F183–189 中显式等待为零仍有写入竞争。核外残差混合了主机、传输、同步和拟合误差。7 GiB 为人为预算，30M 裸库可放入实际 H200，不能据此断言必须使用 HBF。

- F190–199 中共享池与分段精排是两个机制。整批池扩大有时造成落位和精排相互争用。重复 ID 跨列表出现时先截断再去重会损失真实 Top-10。段间排空模型会放大小段代价。

- F200–209 中，满 QD 约束与全程有 20,000 页在途不同。B64 显式等页为零仍只有 62.04% 的时间存在未完成的 HBF 请求。直接等页、页池占满、写入争用不能重复扣除。B64 有效向量字节只占整页回传的 54.59%。

- F212–219 中，整页物理载荷已超过 1 TB/s，去重有效字节仍然不足。仅消除库向量落位不能消除查询归属、原子 Top-10 和路由费用。现有 GPU 及 HBF 规范不能证明片上直通、单命令任意掩码或独立评分端口已经可用。

- F220–229 中，峰值 QD 不代表持续供给，旧整页即使同时免去争用和等页也无法过线。组内按 bank 重排计费后慢 1.24% 至 2.25%。仅把在途批次提高至 3 也只能换取低于 1% 的范围吞吐改善，且均值增加约 1.65 ms。

- F230–239 中，同查询重复评分减少 11.62% 不改变 HBF 请求和有效载荷。按列表分段的准备费可独立优化，不能全归于去重。若旧重复读命中缓存，按计分条数削减 HBM 费用会高估性能收益。

- F240–249 中，投影下界在第二段可少读 4.54% 页，但为更新阈值延迟发布会破坏原有重叠。新增工作可能覆盖 HBF 等待，单看等待下降容易高估收益。

- F250–259 中，整页重排并不保证每个活跃倒排列表的块交集变大。1 页扩至 64 页，每次判定平均覆盖的引用数不到 4。含零阈值重复输入的均值显著高估普通批次的省页比例。

- E047 在单遍闭环上用不足整批的尾批降低平均时延，IVF B120 整批 10.069 ms、含尾批 9.804 ms。约 1 TB/s 的 SPANN 有效带宽对主机剩余时间的计价敏感。
- E049 仅设置 W1 会遗漏轮内排序和跨组双缓冲。E039 即使只留一个活动槽，仍含 93/38 主辅布局。
- E050 在硬件已有命中时减少请求数并不等于同比减少 sense。有效向量吞吐高也不保证 QPS 高。

- E052 的 64 条尾批使 L0 中位标定的排名反转。全程 QPS 与按查询数加权的平均延迟不能直接用 160 相除换算。

- F409 的两种等待从不同设备观察。整槽晚释放造成 HBF 无回传时，GPU 还在评分，两项不能直接累加。

- E053 的提前切换单独使用会使 FP32 退化至 37,687 QPS。更早释放槽会增加回写争用，也可能使精排延迟下一批路由。

- E054 单独把槽拆小并放开发布没有提升吞吐。限制在途组后仍有主动停发区间。无物理等槽和无 GPU 等页均不能代表 HBF 持续满载。

- E056 的 75% 到页保护少了 11.444 µs/批的争用，其中仅 4.110 µs 来自等控制费下的调速，其余源于额外控制期间仍有数据回写。更严限速使 GPU 等页增加，争用下降本身不代表吞吐上升。

- E062 拆成每批约 45 块降低了单块取数时间。过多预取让回写抢占精排，过少又会断供。更复杂的回写比例判断相对只看后继就绪，按 50 ns 同价和按本机增量计价时先后反转，差距不足 0.12%。

## Open questions & risks

- E061 的 tR 和同时独立感测数缺少物理实测。先验证实际并行边界与共享 TSV 占用，再同口径纳入读保护、刷新、重读和排空。

- [系统评价](paper/README.md#怎样证明高效且可用)需要同预算、同质量的主存和 SSD 对照，区分 HBF 的独立收益与 GPU 筛选、流水的收益。拟先固定请求隔离后端，再让各后端等预算调参。

- [2b70 的缓存反例](paper/evidence.md#缓存反例)。普通 R128 的重复窗口只有约 425 MiB 不同逻辑页载荷，低于现有估计余量。应先在同显存、独立长流和多个初始读计数下核对缓存与逐页刷新的交互，再判断适用范围。

- E039 归因复核后，下一项是将 GEMM 普通列表作为等费强对照，扩展新留出窗口、严格同 bank、3/4 µs 和完整刷新负载。复算先按[步骤](experiments/E039_gpu-ftl-sg3/code/README.md#t148-普通列表与-100-页轮转的配对复算)读取 order-clock-001。

- E040 下一步固定同一 GPU 告警序列，对比允许绕过忙 die 与通道 FIFO，扩展多任务、跨窗口连续计数、备用空间压力和时限。外部先核对同 bank 重叠、端口突发、实际写擦与 HBM 争用。

- E039 的无侧表结果仍假定 GPU 生产、设备发令和接收可按目标速率重叠。优先用独立数据验证每秒 4.29 亿页及突发期发令上界、目标 HBM 接收与精排争用和独立查询的尾延迟。之后再做 P1 例外映射、在途版本及刷新。

- E038 首遍仅差 51.37 µs。优先在目标 GPU 实测接收写与精排并发的额外耗时，检查联合显存峰值和独立查询集尾延迟。需要独立确认 2 µs 下同 bank 不同 plane 的并行度、热限制和功耗。

- E037 尚需厂商确认每个 OCP bank 的未命中顺序与独立 plane 的对应关系，以及全栈同发条件下的 tR、TSV、功耗和降频。FlashLab 同时到达的偏差仍超线。下一轮先固定按栈或按通道的入口接纳能力，再由独立审核者封存新的 QD 和地址曲线。

- 3 TB/s 的链路、冷页与 ANNS 载荷分开验收。协议表 3、§4.6 示例、厂商论文的 plane 并行和本地 bank 顺序仍需物理映射说明。优先锁定新输入、前后端点与留出策略，已查看的 8 个页服务、9 个介质饱和及 3 个降配结果作开发对照。见[分阶段计划](docs/research/hbf-external-calibration-20261223/README.md)。

- E036 优先取得同配置的冷未命中、热命中、同 bank 冲突、跨 bank 共享 Core 以及信用扫点数据，先固定参数与容差，再测未参与拟合的深队列轨迹。硬件缺失时只发布假设、独立核验和资源界。后续若重评原 ANNS 优化，需要在详细时钟中接回真实发布、消费和槽位回收依赖。

- 准确性复盘。D025 后以 E032 同源范围流检验详细模型的分片、每通道名额、缓存、Core 搬运与 bank 释放。旧跨模型桥接任务由 E036 取代。此前不将跨模型差异、通过的测试或距解析上界的差距标为硬件预测误差。[验证次序与复算](docs/research/hbf-accuracy-20261223/README.md)

- E034 需测目标设备的门铃时查表、引用维护和评分间接寻址关键路径。观测到的最慢批仅省 80.19 µs，更多独立查询批次才可检验 P99 泛化。
- E033 需查明产品物理块阈值、排他域、实际连续挡读时长及可挂起能力，再用更长独立查询流测 P99。当前开放到达的 30k 与 34k 在 1 ms 假设下积压，不能作稳态数值。
- E032 仍缺目标 HBF 单 bank 感测并行度/延迟、实际单卡门铃与开放负载 P99；本次 CUDA 共驻测量不能确立 0.012% 的实机吞吐差。
- E031 目标机待标定分段门铃、接收写对页构建阶段的额外影响，并用非重复查询和开放流量估计尾延迟。当前每遍 16 个固定 B64。
- E030 的收益依赖目标 GPU 的原子及显存成本。下一步用目标板卡配对三臂，测分段首批可发布时刻、回传与评分的显存争用及真实队列可见性。
- E029 用单流、单批和本地队列代理，真实设备仍需验证跨端点发布顺序、按 64 B/burst 计费、队列信用与完成重排。按固定批次报告的服务 P99 尚未含到达和凑批排队。
- E028 的 GPU 逐组并行度、H200 位运算吞吐和真实 bank 的命令、FIFO、端口等均未实机标定。按组均摊可能高估小组吞吐。
- E027 补充。优先检查部分返回后的 GPU 决策能否赶在同 bank 缓存被驱逐前完成，以及可省回传量。用相同软件栈的主存、SSD 与关闭缓存的 HBF 对照。方向待验证，不改变 D017。
- E027 后续要检查少量前瞻下的 bank 选择能否覆盖调度和局部性代价，同时压缩 GPU 非评分路径。HBM 缓存复用、单条范围回传能力和读单元映射均需验证。

E026 已检查低阈值触发和单个静态半径收紧。需要更紧的上界和低成本下界，离线的首段与最终阈值不能提前用于在线判定。


E025 已在完整驻留表示上测试跨列表、跨查询共享。下一步可检查路由已知的极低阈值能否预先选出值得投入判定的稀疏子集，需用独立查询验证，避免依赖同一重复向量。两份前端标定使用同一组 GPU 新增计时。


E023 先评估更紧的块级联合界和只对未发页机会式更新阈值。现有模型未单独核算端点槽位重映射。需用新查询、目标设备和开放到达确认，现有批次 P99 只作描述。

E022 优先在目标 GPU 测并行分段与按列表归属的 HBM 实际读写和 L2 命中，核实 11.62 µs/批的增量优势。对新查询、更多副本或不同列表长度另行检验。

E021 首轮实机计时在解释器退出时提示异常，调整释放顺序后独立复测无告警。在线质量核验在输出完成后发生二次关闭，修复后未重跑全量读取，结果已独立复核。需要在目标设备验证前端速度、实际落位与评分重叠，新增每批 300–400 µs 可改变结论。按新查询开放到达测量批填充和队列尾部。SPANN 的结果不外推到固定 Top-256 的 IVF。

E020 待核实同一评分器在真实写入负载下的读口吞吐、派发和可见性开销。优先检查按页复用、归属合并和前端同步，再验证独立近端评分器的所需处理率、面积与功耗。
硬件参数为情景假设。GPU 软件路径、跨批排队、数据规模与复制容量可能改变结论。测试集曾用于历史选点，本轮推断仅限此工作负载。

优先交错复测同一轮的 B48、B64 和新查询，按路由后已知页数判断是否值得分段。E019 已验证允许跨段保留介质信用，优先独立测量只修正跨界页、去掉 CAGRA 后主机整理与同步的价值。另保留 E013 的协议问题，验证非连续行能否按一个命令、一次感测和一个 QD 信用回传，扫描拆分子请求、额外感测、地址收集与写回成本，核对是否仍在 84–86 µs/批内。同时给全副本加入跨列表相同向量去重和掩码回传，使用新查询配对验证。仍需实机控制器或公开协议确认，本地 GPU 写入代理无法校验外部 DMA。

- E047 的窄召回匹配和尾批结果仅限于本次固定决策、只读查询。若扩大到长期目标，须在独立长流和实际到达下复核在线排名、排队与维护。
- E049 的 BANG B448、IVF B120 依赖短尾批使查询加权均值过线。完整批均值也需过线时保留 [B384、B112](experiments/E049_original-serial/analysis/full_fit.csv)。
- E050 仍有四条历史短码归属不确定，L0 最多可能少计 84 个冷页。BANG 在 B384/B448 受尾批影响，RUMMY B8/B16 对标定敏感。

- E052 沿用 E050 SPANN 标定。三次应用计时只反映 BANG 的短流波动，持续吞吐需更长的查询流。

- F409 不能保证释放子槽后吞吐增加，需要同时核算进一步重叠对评分的竞争与调度费用。

- E053 在同一轨迹上选择分界，需在独立且更长的请求流评估。固定费用的两段上界不能推广到硬件、稳态和不同评分实现。

- E054 只读封闭短流，32 批的经验 P99 是样本最大值。缩小缓冲池没有重测完整评分与吞吐。不同的回写干扰和独立查询仍需另证。

- E056 在本机 4060 使用已有状态快照标定，尚未测量 H200 持续轮询和路由互扰。闭环 32 批的 P99 等于最大值。两种后端有一次不同通道同刻到达、同组相邻两页 ACK 顺序互换，时刻序列、调度和总指标一致，见[审核说明](experiments/E056_phase-prefetch/verification/review.md)。

- E062 保守定价的 2 µs/额外块为假设。4060 快照时价未测实时计数器采集，写核同时占用 SM。32 批闭环 P99 等于最大值。另一个独立工作树使用了同编号，引用此处证据请使用完整路径 E062_fine-prefetch。

## Recovery

[E061 运行与审查说明](experiments/E061_nand-mqsim/README.md)。完成 bootstrap 后可用 `ctest --test-dir build-e061 -R "nand_read|mqsim_media" --output-on-failure` 检查原生对照。完整矩阵使用保留的 E039 SQ，须新编号。

E057 在仓库根目录运行 `.venv/bin/python -B experiments/E057_tuned-recall/verification/verify.py`。后续如需估计线上能力，另用独立查询验证批宽和组批开销。[运行索引](experiments/E057_tuned-recall/analysis/runs.csv)

从 [E040 复算说明](experiments/E040_sg3-sustain/code/README.md)恢复 26 个窗口，GPU 采样与状态复核使用 [T145 离线包](experiments/E040_sg3-sustain/gpu/receipts-002.zip)。

E039 可从[账单复算](experiments/E039_gpu-ftl-sg3/code/README.md)恢复 12 遍主矩阵与两组增补。实机 CUDA 环境先加载仓库 graph30/env.sh，保留 7 GiB、GPU 锁与 CPU 锁。

[E037 审稿复算](experiments/E037_hbf-sg3-validation/coordinator/README.md)从 `python3 -B -S experiments/E037_hbf-sg3-validation/coordinator/check.py` 开始。重建和全量实验另见 [A 的复现步骤](experiments/E037_hbf-sg3-validation/README.md#reproduction)，独立检查见 [T133 审核](experiments/E037_hbf-sg3-validation/verification/review.md)。性能复跑须预约同一把 CPU 排他锁并新建运行编号。

单栈预算复算用 `python3 -B -S docs/research/hbf-external-calibration-20261223/budget.py`。外部表格核验需要联网，详见[复算与范围](docs/research/hbf-external-calibration-20261223/README.md#复算与范围)。

当前正式路径见 [E036 复现步骤](experiments/E036_detailed-hbf-p0/README.md)。结构检查分别运行 `python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py validate .` 和同命令加 `--experiment E036 --strict`。全库严格检查还包含未完成的 E035，不能以旧实验的状态替代本轮验证。

### 历史归档的复算命令
从项目根目录执行以下命令。第一条核查全部元数据和本地指针，其余命令从归档数据复算主对照与确认轮。正式实验均须新建 run ID。当前工作区保留既有未提交的源文件与 build 目录，数据哈希、路径、GPU 版本及命令由各 run.json 记录。文件范围为 AGENTS.md、PROJECT.md、tasks/、history/ 和 experiments/E001 至 E034。仅有仓库提交号不足以重放本轮。

```sh
python3 /home/kexin/DAC-2027/System/shared/research-project-manager/scripts/research.py validate . --strict
for script in coverage report phases figure; do
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "experiments/E033_spann-refresh/analysis/$script.py"
done
for script in report tables figure; do
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "experiments/E028_bank-feedback/analysis/$script.py"
done
.venv/bin/python -B experiments/E028_bank-feedback/verification/provenance.py
python3 -B experiments/E027_bandwidth-accounting/analysis/submission_audit.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E027_bandwidth-accounting/analysis/report.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E027_bandwidth-accounting/analysis/figure.py
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B experiments/E027_bandwidth-accounting/analysis/effects.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E026_route-gate/analysis/report.py
for script in report profile clean figure; do
    env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "experiments/E025_shared-page/analysis/$script.py"
done
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E024_block-layout/analysis/report.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E024_block-layout/analysis/figure.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E023_page-prune/analysis/report.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E023_page-prune/analysis/figure.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E022_fused-pairs/analysis/report.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E022_fused-pairs/analysis/figure.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E022_fused-pairs/verification/provenance.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E021_software-feed/analysis/diagnosis.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E021_software-feed/analysis/report.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E021_software-feed/analysis/figure.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E020_return-path/analysis/metadata.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python -B experiments/E020_return-path/analysis/report.py
.venv/bin/python -B experiments/E020_return-path/analysis/figure.py
.venv/bin/python -B experiments/E020_return-path/verification/decision.py
.venv/bin/python -B experiments/E019_continuous-feed/analysis/ordering.py
.venv/bin/python -B experiments/E019_continuous-feed/analysis/factor.py
.venv/bin/python -B experiments/E019_continuous-feed/analysis/report.py
.venv/bin/python -B experiments/E019_continuous-feed/analysis/figure.py
.venv/bin/python -B experiments/E018_streaming-slots/analysis/report.py
.venv/bin/python -B experiments/E018_streaming-slots/analysis/paired.py
.venv/bin/python -B experiments/E018_streaming-slots/analysis/figure.py
.venv/bin/python -B experiments/E017_accelerator-scaling/analysis/report.py
.venv/bin/python -B experiments/E017_accelerator-scaling/analysis/sanity.py
.venv/bin/python -B experiments/E017_accelerator-scaling/analysis/figure.py
.venv/bin/python experiments/E016_batch-flow/analysis/tables.py
.venv/bin/python experiments/E016_batch-flow/analysis/border.py
.venv/bin/python experiments/E016_batch-flow/analysis/frontier.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E011_gpu-delivery/analysis/summarize.py
env OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E013_selective-return/analysis/summarize.py paired-001
env OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E013_selective-return/analysis/summarize.py confirm-001
```

[恢复 E047](experiments/E047_h200-comparison/analysis/README.md) 使用相同 SG3 口径、统一主表和原始凭据，无需重做其他实验。

[恢复 E049](experiments/E049_original-serial/README.md) 用 `.venv/bin/python -B experiments/E049_original-serial/code/analyze.py serial-001`。下一项仅在需要持续服务结论时复核长流。

[恢复 E050](experiments/E050_serial-sharing/analysis/README.md) 可用 `.venv/bin/python -B experiments/E050_serial-sharing/verification/audit.py` 复查主表。若扩展到服务负载须另核实际到达、长流和目标 GPU。

[恢复 E052](experiments/E052_bang-b160/README.md) 可用 `.venv/bin/python -B experiments/E052_bang-b160/code/compare.py` 复算。保留六次运行与独审记录，重新标定请新建运行编号。

[E039 空档复算](experiments/E039_gpu-ftl-sg3/analysis/slot-gaps.md)使用 `.venv/bin/python -B experiments/E039_gpu-ftl-sg3/code/slot_gaps.py`。

[恢复 E053](experiments/E053_slot-flow/README.md) 可先运行 `.venv/bin/python -B experiments/E053_slot-flow/code/paired_plot.py --check-only`，保留已有原始运行。

[E054 复现](experiments/E054_subslots/README.md)先使用 `.venv/bin/python -B experiments/E054_subslots/verification/tables_review.py --final` 复核归档。后续若验证缩池，保持 K8/L2、K4/L3 的粒度和有序答案，重新计足完整评分与回写。

[恢复 E056](experiments/E056_phase-prefetch/README.md) 从 16 份运行记录复算主表，按[独立核验](experiments/E056_phase-prefetch/verification/review.md)检查时钟和配对计费。下一步若重启该方向，先测真实路由和回写互扰及异步控制开销，保留等费用全速对照。

[恢复 E062](experiments/E062_fine-prefetch/README.md) 使用 `.venv/bin/python -B experiments/E062_fine-prefetch/verification/price62.py` 核验逐组时价和上界。若延续小块方案，先检验拆开 64 MiB 就绪管理与 GPU 批量任务提交，需保持每组结果、落位与释放时序。

## Session history (append only)
- S001 2026-12-16 UTC 恢复 c58dd196480cca6343c08d92487a59fa3953a584 及已有未提交实验。用本机 research-project-manager 接入项目，登记 E001–E003。新材料与历史数据分目录。
- S002 2026-12-16 04:12 UTC，T001–004 并行。E003 预注册 H003 与辅助 H004，后者检验缩短 4×35 个头的发布排序能否提升至少 10% QPS。分别判定。
- S003 2026-12-16 04:14 UTC，E003 冒烟通过，正式两遍已启动。补登记 T008/E004，H005 检验保留逻辑副本、单份完整向量能否把 HBF 空间降至原始的 1.05 倍以内，同时使模拟服务吞吐下界目标达到完整列表的 90%。使用固定计算成本的条件模型，单列 GPU 重排成本的可用预算。
- S004 2026-12-16 04:15 UTC，T003 冻结校准策略在 64 头历史路由初步节省 21.7% 物理页。启动 E005 实际在线配对，H006 要求保持召回、至少降页 10% 且计入预测成本后 QPS 增加 5%。E004/E005 分配 F040–049/F050–059。
- S005 2026-12-16 04:16 UTC，E003 paired-001 两遍均完成。初步 H003 提升约 0.15%，H004 提升约 21%，E005 采用简化发布配合原始打分核，补充直接 34、35 头对照。T011 改由 source_scout 独立复核。
- S006 2026-12-16 04:20 UTC，E001/E002/E003 执行完成，待独立复核。E005 冒烟 40 次观测通过，online-001 在运行中。E004 layout-001 排在同一硬件锁后，避开 GPU 测量。
- S007 2026-12-16 04:20 UTC，T005–T007 限定范围通过。真实 GPU 与 HBF 模型的口径分开记录；E003 分段测试反驳 H003，支持辅助 H004。
- S008 2026-12-16 04:23 UTC，E001–003 通过逐项 CLI 严格结构校验。E002 已比较固定前缀和固定页预算。新增 T012/E006，F060–069，H007 要求价格策略相对调优的 SPANN 原生距离比阈值与深度网格仍有节页收益。T013 协调者独立复核。
- S009 2026-12-16 04:26 UTC，E004/E005 完成计算，E005 初步达成 H006，E006 强对照得到测试集最优的比值 1.418、深度 40。启动 T014/E007 加入冻结策略与事后强点的同批比较，H008 保持相对吞吐至少 +5%，证据 F070–079。独立审阅 T015。
- S010 2026-12-16 04:31 UTC，E004–006 通过独立复核。保留硬件能力、计算预算和强基线调参对结论的限制。E007 执行中。
- S011 2026-12-16 04:34 UTC，E007 两遍已结束，主对照吞吐 +1.76% 未达 H008。继续在 G2 测最有区分度的成本。E008，H009 真实 GPU 生成去重有序页描述符及单份打分后能保留同批副本 ≥90% 吞吐并复现相同 Top-10，证据 F080–089。T016 协调者，T017 adaptive_budget 负责 CUDA 核，T018 media_sweep 独审。
- S012 2026-12-16 04:36 UTC，T015 对 E007 原始结果与 5 档重放有限定地通过。E008 CUDA 冒烟 16 组的地址、槽和有序 Top-10 全部吻合，开始 paired-001 两遍。
- S013 2026-12-16 04:38 UTC，E008 保留 94.51%，单份发布加打分略快，但存在 ID 嵌入导致不对齐的混淆。登记 E009，T019 协调者，T020 source_scout 独审。H010 将原列表 ID 移到显存，向量对齐到 1024 字节重新配对，仍要求同结果与 ≥90% 吞吐，F090–099。
- S014 2026-12-16 04:39 UTC，E009 冒烟通过，真实地址与返回核验无差异，启动 paired-001。该对照单独重建副本页号和时序。
- S015 2026-12-16 04:43 UTC，E008 和 E009 先后收到 T018 和 T020 限定 PASS。登记 F080–081、F090–092 以及 D002、D003。所有原始运行归档，完整项目严格结构校验通过，G3 仍需复核真实设备命令与已有工作差异。
- S016 2026-12-16 00:01 ET，用户明确要求验证提交、落位和通知、部分复制与带宽预取。E010 H011/F100–109 部分复制，E011 H012–013/F110–119 GPU 开销与 90% 保留、100% 追平，E012 H014/F120–129 预取与发页顺序。T024 F130–139 先例核查。按本机设备条件区分实测与推导，禁止以本机显存搬运冒充 HBF。
- S017 2026-12-16 00:03 ET，T021–024 并行。E011 预注册主模型为计入单次写入的流式接收，另列无落位下界及二次搬运，物理 HBF 提交开销不确定。
- S018 2026-12-16 00:06 ET，E011 冒烟 40 条观测通过。正式运行前消除全副本在归档路由中已经计入的槽位前缀和重复计时，提交时合并范围与页数上传。保留冒烟版本运行指纹。
- S019 2026-12-16 00:08 ET，E010 结构复制初步减少取页，E011 观察到单写端口可能成为主要开销。增加 E013 H015/F140–149、T028/029，按页掩码回传选中的 1 KiB，检验是否优于整页单份并保留 90% 全副本吞吐。E014 H016/F150–159、T030/031 用实测计算和完整收发模拟预取，主要检验 W2 相对 W1 ≥10% 吞吐。T024 已完成。
- S020 2026-12-16 00:10 ET，E011 完成 2,560 组批观测，含一次接收的默认布局单份约 1,406 QPS，对齐全副本约 1,671 QPS。E013 冒烟 40 条全部匹配，启动同组正式测量。E010 和 E012 验证中。
- S021 2026-12-16 00:14 ET，T026、T027 通过。主开销比较中 E011 将旧预算折算为 237.55 µs，超过 97.31 µs。E014 按登记的显存争用比例做模型。另设 E015 H017/F160–169 T032–033 以实机 GPU 双流同时运行下一批头路由和上一批等载荷写入，验证重叠收益是否达到 10%，避免只报假设比例。
- S022 2026-12-16 00:16 ET，E011 经 T025 复核，H012、H013 拒绝。E012 H014 在未计收端的模型内通过，T027 独审。E013 等待完成，E015 在项目锁后排队。E014 对 E011 子集通过 W1 和无竞争时间线核查。
- S023 2026-12-16 00:18 ET，E013 初测单份掩码相对同轮全副本 +3.49%，但跨轮全副本漂移超过两者差额。登记一次相同源码、种子、全量两遍和全部路径的独立进程 confirm-001 复跑，以限制外推。E014 共享模型 +39.31%，E015 上一批写入核与真实路由并发仅 +2.46%，第二次结果约 +2.53%。将二者分列。
- S024 2026-12-16 00:21 ET，T031、T033 限定 PASS，另补 F114 事后写入端口敏感性。E015 首次测完后解释器异常提示被记录，保留原脚本，显式资源清理后复跑通过。E013 确认进程未结束时的严格检查显示 E013 尚未归档。
- S025 2026-12-16 00:25 ET，T029 对 E013 两轮复核通过，确认轮独立比对 2,560 条路径、510 道时钟及 1,265 个统计值。H015 在单命令回传有效行的条件下成立，默认点领先 84.05 µs/批。T021–033 交付完成，项目严格校验通过。下一步核查控制器和更强全副本对照。
- S026 2026-12-16 13:14 ET，按用户指定核算 3,000 GB/s 接收，E016 T034–038。项目兼容库恢复 CUDA。GPU 和重放冒烟、gpu-001 及 flow-001 均完成。104 个主点中 37 个达标，T036 重建全部地址和时钟。H018、H019 在等比网格被拒绝，补测 10 ms 附近的边界配置。
- S027 2026-12-16 13:27 ET，补测 9 个边界批大小，edge-001 和 edge-flow-001 正常退出。T036 对 54 个加密主点、尾批和有序结果通过。158 主点合计 54 达标。快速接收下主要限制为 GPU 执行与控制。锚点跨轮变化，保留各轮结果和超限点。
- S028 2026-12-16 14:11 ET，E017 七次运行，probe-001 缺少插桩模块失败，补全后 probe-002、profile-001/002、cache-001、sweep-001、ticks-001 成功。两份 Nsight 记录校准 H200 条件模型，逐页积分复核后 96/158 个主点达标，T041 及 T040 追加核验通过。固定 B44 跨批提速 40.93%，跨轮最优收益不稳定，保留两轮和全部超限结果。
- S029 2026-12-16 15:23 ET，E018 七次运行退出 0。GPU 700 组、34,216 条输出匹配，模拟 4,019 点，追加 1,810 个整批容量阈值。T045 独审通过。静态峰值分配换为共享池让 B48/W2 与 B64/W2 均合格。同池 B64 分段提升 10.57%，B48 的 P99 改善而吞吐略降。预登记 H022、H023 通过，保留强调优整批对照。
- S030 2026-12-16 UTC，E019 H024、H025，T047–050，F200–209。沿用 E016 两轮页序和 E017/E018 GPU 时间，增加落位事件驱动的流式精排与页级信用控制。
- S031 2026-12-16 UTC，E019 主网格 300 点、辅助加密 108 点、敏感性 8 点、双因素消融 8 点完成。gpu-001 532 组输出核对一致，末尾有无堆栈的异常钩子提示。完成单独逐页重放，verify-001 在复算分组变化批次，待独立审计。
- S032 2026-12-16 UTC，E019 12 次运行完成。verify-001 56 批、2,976 条有序 Top-10 一致。复核退出 0 且无标定时的异常钩子提示。T049 独立验证逐页时钟、配对、409 个内容哈希和动态成员。H024/H025 均拒绝，按 7 GiB 和 10 ms 下的同批对照收尾。
- S033 2026-12-16 UTC，E020 H026–027、T051–054、F210–219。预登记整页、1 KiB 掩码和有界直接流式精排三种路径。聚焦 B64/W2 的 1 TB/s 门槛。
- S034 2026-12-16 UTC，E020 控制器通过 28 组差分。gpu-001 热缓存地址可能命中无效行，保留原数据。gpu-002 修正并验证 320 组有序答案一致，后续模拟只采用该次计时。
- S035 2026-12-16 UTC，E020 完成 31 主点、62 补充、3 个免掩码费用、25 个独立端口、16 个派发费及 20 个联合压力点。T053 独立核对 10 次运行、259 个文件哈希和抽样逐页时钟。H026、H027 均未达，追加硬件探索见 F218–219。
- S036 2026-12-16 UTC，登记 E021、T055–058、H028–029、F220–229，纯软件保留 HBM 落位和现有 H200 模型。
- S037 2026-12-16 UTC，E021 归档 13 次运行，保留预检、两轮前端与 Nsight、主网格、窗口、压力、在线与按 bank 轮转的全部结果。记录退出清理提示、修复与复测范围。
- S038 2026-12-16 UTC，T055–058 完成。T057 独立核实 124 个固定点与 16 个补充点，抽查 685,194,312 次页事件。F220–229 和 D011 登记，H028、H029 在目标模型中通过。
- S039 2026-12-17 UTC，登记 E022、H030、T059–062、F230–239，验证相同有序答案下的归属开销和端到端收益。
- S040 2026-12-17 UTC，T059 核对 64 段有 9,397,576 次重复。smoke-001 页偏移类型问题留档，smoke-002 六路首批核验通过。预检后增加静态列表归属为补充实验，不改变 H030 主口径。
- S041 2026-12-17 UTC，gpu-001 与 main-001 配对完成。首轮保守口径连续范围 QPS 下降 2.30%，热代理快 11.13%，实载荷仅快 0.24%。增加只并行分段边界的同评分控制，分离原分段准备的开销。
- S042 2026-12-17 UTC，gpu-002、split-001、confirm-001、repeat-001 和 parallel-001 已完成。10 次归档包含一项失败预检。T061 独立复核 74 行、4,736 项分段账单和 373,724,136 次页事件，T059–062 完成。F230–239、D012 登记。
- S043 2026-12-17 UTC，E023、T063–066、H031–032、F240–249。保持路由与并行分段对照，评估读前距离界和阶段反馈。
- S044 2026-12-17 UTC，T063 索引构建前两次分别遇到状态和矩阵切片错误，保留失败版本与运行。index-003、T064 控制器四组基线及 17 项合成检查通过。
- S045 2026-12-17 UTC，smoke-001、gpu-001、sim-001 通过。T065 独立复核 307,200 个键、1,856 行账单和 897,292,110 次发页。T063–066 完成，登记 F240–249 与 D013，H031、H032 均拒绝。
- S046 2026-12-17 UTC，登记 E024、H033–034、F250–259 和 T067–070，旧新布局配对扫七档物理块。
- S047 2026-12-17 UTC，T067 全库布局与 T068 免费筛查完成，七档新布局少读页，最多比同界旧布局多省 1.081 页/查询。GPU 首批 16 组有序答案、32 段掩码及引用通过 CPU 对照，启动 gpu-001。
- S048 2026-12-17 UTC，E024 五次运行正常结束。T069 复核 983,040 个排名键、2,944 行账单、46 组双遍的 1,430,301,180 次发页和六张分析表。T067–070、F250–259 与 D014 已登记。H033 通过，H034 拒绝。

- S049 2026-12-17 UTC，登记 E025、H035–036、T071–074 和 F260–269，分层比较共享页判定与仅并行分段。
- S050 2026-12-17 UTC，E025 六次运行均退出 0。T073 独立核对 368,640 个有序键、186,862,068 组逐槽掩码和引用数、1,088 行费用、17 个主点和 6 个补充点。T071–074、F260–269 和 D015 已登记。
- S051 2026-12-17 UTC，E026 登记 H037–038，T075–077 与 F270–275，建页表前路由判定可行性。
- S052 2026-12-17 UTC，E026 四次归档退出 0。独立核验 1,824 行批次统计、63 个主表点、20,480 个答案的最早覆盖与阈值上限。T075–077、F270–275、D016 已登记。
- S053 2026-12-17 UTC，E027 登记 H039–040、T078–081 和 F276–283，回顾方法，分解带宽。
- S054 2026-12-17 UTC，E027 replay-001 退出 0。11 个配置的 342,580,458 次请求、归档时钟和三张分析表通过独立复核。T078–081、F276–283、D017 已登记。
- S055 2026-12-17 UTC，E027 资料整理补充 T082–084，按对照范围复核原始数值，无新性能实验。
- S056 2026-12-17 UTC，T082–084 完成。F284 对齐原实验确认轮与 11 对归档数据。单列容量、取页和吞吐，在复盘中补入早期 IVF 证据。维持 D017。
- S057 2026-12-17 UTC，T085–088 核对 GPU 发布的新旧实现、论文先例与程序可见的 HBF 约束。仅做资料和模型审查。
- S058 2026-12-17 UTC，T085–088 审查完成，F285–286 为已有计时和条件推导。原始运行数不变，保留 D017。
- S059 2026-12-17 UTC，E028 登记 T089–092、H041–042 和 F287–294，检验双页缓存、64 B 回传、前缀和反馈分组。
- S060 2026-12-18 UTC，E028 完成 T089–092。11 次新运行含两次预检失败。T091 对正式 70 配置和 2,240 批复核通过。登记 F287–294、D018。总览见 docs/anns-optimizations/README.md。

- S061 2026-12-21 UTC，登记 E029、T093–096、H043。启用 7 GiB 限额和 30M 项目 GPU 锁，沿用原生 IVF p350。
- S062 2026-12-21 UTC，E029 完成 9 次归档（8 完成，1 次因离线装页推进慢主动停止），GPU 子进程累计 15.49 分钟，限额 30 分钟。F295–298、D019。默认四臂 2,048 条批记录与九点 13,824 条整页批记录通过独立复核。

- S063 2026-12-21 UTC，E030 启动。F299–301 预留。比较实时行位图融合和按倒排列表预合并的字标记，相同映射、输出及双槽上限。

- S064 2026-12-21 UTC，E030 完成 17 次运行，6 次 GPU 预约总计 137.53 秒。两批实时路由、32 批全量命令、4 查打分、两轮 CUDA 计时和独立介质时钟已核验。登记 F299–301、D020。

- S065 2026-12-21 UTC，E031 启动。F302–305 预留。区分发页粒度和固定评分粒度，配对轨迹中实测首段和总建表时间；提前提交继续受 QD、槽信用和 HBM 争用约束。

- S066 2026-12-21 UTC，E031 完成 21 次归档（20 完成、1 次预检时间戳失败）；8 次持 GPU 锁共 596.35 秒。F302–305、D021；两轮配对、完整距离、独立实发事件堆与本地并发验证完成。

- S067 2026-12-21 UTC，E032 正式登记 H046、T105–108 和 F306–308，按相同 OCP 命令和实测 GPU 门铃做配对对照。

- S068 2026-12-21 UTC，E032 完成 19 次归档（18 完成、1 次独占入场失败）；T105–108、F306–308、D022。实际 CUDA 与独立 CPU 逐候选核对，确认轮四臂的 124,574,712 次读经独立堆复查。H046 分指标，周期收益变小，P99 收益变大。

- S069 2026-12-22 UTC，登记 E033、T109–112、H047–048、F309–314。固定 E031 确认轮 262,144 页，分离读刷新和并发几何改变。

- E034 开始，2026-12-22 UTC。预留 T113–116、H049 和 F315–317。分别核算固定相邻对与所有相邻边界，冻结两组 E032 段发布时间。

- S070 2026-12-22 UTC，E033 完成，T109–112、H047–048、F309–314、D023。保留 sweep-001 断言失败，修正排队检查后重跑。151 个配置行、5,472 批、6,893 事件和独立微测试通过。E033 严格校验通过。全库校验时并行 E034 在运行，未更改其工作区。下一步见 [交接](experiments/E033_spann-refresh/handoff.md)。

- S071 2026-12-22 UTC，补查 E033 单次刷新时延，F318–319。区分受影响前台读、维护总工作量和查询响应。未重跑实验，下一次比较须保留总刷新工作量。

- S072 2026-12-22 UTC，E034 完成，T113–116、H049、F315–317、D024。保留原零命中及空文件收据的失败运行，完整载荷校验后重放两轮三臂。独立堆复核 186,862,068 次逻辑请求。[交接](experiments/E034_bounded-page-reuse/handoff.md)

- S073 2026-12-22 UTC，登记 E035、H050、T117–120、F320–324。以 E033 原始 SPANN 页序和 64 排他域为基线。

- S074 2026-12-23 UTC，T121–124 完成[准确性复盘与交接](docs/research/hbf-accuracy-20261223/README.md)。重读 OCP v0.7.0 和论文，复核 E032 四臂逐批时间、地址与命令数、跨模型差异和缺失的外部对照。只读归档，新文件见报告目录及任务单，根 README 补入口。G3 与硬件校准门保持原状，无新增运行，未修改 E035。

- S075 2026-12-23 UTC，登记 D025、E036、H051–052、T125–127，预留 F325–333。A 和 Reviewer 分别实施与独立复审，由协调者整合。

- S076 2026-12-23 UTC，T125–127 完成 E036、H051–052、F325–330 与 F334，D026。快速模型移至可选 Example，主路径为 EventLab 详细读。初审拒收后修正接收事件与 ID 分配，第三轮及满窗补测通过。20,000 页在每通道 256 / 1,024 下时间比为 5.55 / 1.69。1,024 档首次超时后延长主机限时复测，16,384 档 split 仍无全窗时间。[集成验收与离线复核包](docs/research/hbf-accuracy-20261223/integration.md) · [独审](experiments/E036_detailed-hbf-p0/verification/review.md) · [下一步](experiments/E036_detailed-hbf-p0/README.md#next-steps)。默认 CPU 143 项、额外 Example 自检与 E036 严格结构检查通过，硬件性能预测仍关闭。

- S077 2026-12-23 UTC，T128–131 复核 OCP/AoU、器件和控制器证据，完成[单栈诊断及外部校准计划](docs/research/hbf-external-calibration-20261223/README.md)。核验 E032、E036 既有计数及公开工件 6 份表格指纹。未执行第三方代码或新性能运行。未取得同配置硬件曲线，未推进 G3。

- S078 2026-12-23 UTC，启动 E037、H053–055、T132–134，预留 F335–342。保留 E036 原始记录与旧默认。验收以审计后的实际结果为准，3 TB/s 结论按端点和假设分开。

- S079 2026-12-24 UTC，E037 首审退回的单 plane 路由问题已修复，15 组、139 个主用例和 144 项 CPU 回归通过。独立控制器首次突发仍超线，新增阶段及入口诊断单列。188 GB/s 整栈补充首轮在进程资源设置时失败，保持原预算和输入，另开 full188-002。

- S080 2026-12-24 UTC，E037 完成。T133 复审通过 P0-A/B/C 的首轮命题和 188 档 16 通道扩窗。登记 F335–342、D027。FlashLab 原突发验收未通过，硬件预测继续 HOLD。审稿复核包已异目录复算及负例验证。

- S081 2026-12-24 UTC，启动 E038，分配 T135–138，H056–057，预留 F343–349。检测到 GPU 内核和用户态库不匹配，采用原始 GPU 归档保证与 38k 相同计价。

- S082 2026-12-24 UTC，T135–138 完成 E038，F343–349、D028。按原 38k 设计冻结 2b70 工作树两遍输入及费用，六组 12 遍 138,713,376 次页读。保留候选归属首次核查失败及修复证据。145 项 CPU 回归和独立账本复核通过，H056 否决，H057 支持。

- S083 2026-12-24 UTC，E038 补做单通道 21,504 页的信用复用和 AXI ID 回绕。通用端预登记 20,000 条在 180 s 内未完成。保留失败，在通用端预登记 256 条、应用端 20,000 页情形通过逐请求对照。主实验与结论未变。[记录](experiments/E038_anns-sg3-replay/analysis/deep-002/check.json)

- S084 2026-12-24 UTC，T139–141。核对 32 批及 64 组费用，记录通用事件回放 CPU、线上控制和离线校验的区别。历史准入两遍均值差 46.78 µs/批，口径含不可识别残差，不能归为可消除 CPU 成本。保留 D028。NVML 版本不匹配仍阻止 GPU 计时。本次仅复盘和制定修改顺序，无新性能运行。

- S085 2026-12-24 UTC。登记 E039，T142–144，H058–060。默认 NVML 不兼容，仓库已有 595.99.02 兼容库在预约下通过 CUDA 求和测试。

- S086 2026-12-24 UTC。E039 完成 [12 遍矩阵](experiments/E039_gpu-ftl-sg3/verification/matrix-001.json)、无侧表双遍和旧开销双遍。147 项 CPU 回归通过。A 与审核者已复核控制和定价，正在做真实媒体与评分联合闭环。

- S087 2026-12-24 UTC。T142–144 完成 E039，H058–060、F350–356、D029。三次实载荷联调通过。冻结双遍匹配旧模型，无侧表第一遍匹配新计费。A 与独立审核者修正边界和计费检查并复审，147 项回归通过。保留失败记录与[离线复现入口](experiments/E039_gpu-ftl-sg3/code/README.md)。

- S088 2026-12-24 UTC。登记 E040、T145–147 和 H061–063。按公开块与物理擦除组的映射冻结维护和接口对照。

- S089 2026-12-24 UTC。T145–147 完成 E040，H061–063、F357–363、D030。保存时钟与 GPU 核验包。修复发布前快照、异常门铃、版本退役与数值别名，独立审核和 149 项回归通过。四种迁写压力均未达标。

- S090 2026-12-24 UTC。登记 E039 补充 T148、T149。按[只读归因方案](experiments/E039_gpu-ftl-sg3/configs/list-order.md)分开路由、按列表发页和 100 页轮转，独立复核。沿用原判据。

- S091 2026-12-24 UTC。T148–149 完成 E039 补测。order-gpu-001、order-clock-001 和原 stable-001 共六组双遍，全部窗口排空，确认 F364–365、D031。原始大文件索引及指纹见对应 GPU 与协议运行。

- S092 2026-12-24 UTC。登记主检出 E039 补充 H064、T150–151、F366–368。冻结 list_fp32 的时价与命令，分离流水层次，与另一检出的维护结果分开。

- S093 2026-12-24 UTC，E039 补测 T150–151、H064、F366–368、D032 完成。三臂六遍均排空，双批组逐字节复现时间、ACK 与门铃，H064 成立。[资料、边界和下一项](experiments/E039_gpu-ftl-sg3/analysis/pipeline.md)

- S094 2026-12-24 UTC，T163 完成 [FAST 2028 写作提纲](paper/README.md)。按 2b70 的 E044/E045 原始记录复算六组双遍，保留查询响应与后台排空的区别。[证据、来源及待补对照](paper/evidence.md)记录重复流缓存反例和另一工作树早期档案缺口。无新性能运行，实验登记和研究决策未变。

- S095 2026-12-24 UTC，T169 按用户指定的 GPU–HBM–HBF ANNS 系统目标重排[论文提纲](paper/README.md)，保留[读刷新证据](paper/refresh.md)。复算 E039 三组流水、2b70 E043 六组筛选，核对 128 对提交文件。未启动性能实验或调整模拟器。

- S096 2026-12-24 UTC，E046，T164–168，H065，F369–371，D033。84 个设置和两种分段对照已复核。4 次早期失败及退出警告见[复现说明](experiments/E046_motivation-sg3/analysis/README.md)。只核对动机，未推进设计。

- S097 2026-12-24 UTC，E047，T170–174，H066 和 H067 在本范围均被否决，F372–374，D034。54 次运行含 5 次失败，均保留和重试。[清单](experiments/E047_h200-comparison/analysis/runs.csv)。五个最优点整段输出与原 SG3 时钟逐字节一致，未改模拟器默认策略。

- S111 E049，2026-12-24 UTC，T178–179，H076 否决，F394–395，D037。serial-001 重放 25 点，复核复用 43 点，5 点显存超限。独审通过。更新 E046、E047 的优化版标签及 E047 派生图，保留历史文件和原始运行。

- S112 E049，2026-12-24 UTC。补充[无流水基线适配说明](experiments/E049_original-serial/README.md)和[按同一查询轨迹复算的页数](experiments/E049_original-serial/analysis/adapter_pages.csv)。BANG B448 批内复用减少 2.80% 的页，在线页目录查询与去重成本未独立实测。保留原始结果。后续若要归因于复用，需要单独关闭合并并计时。没有新增硬件运行。

- S113 E050，2026-12-24 至 25 UTC。T180–184，H080 在固定范围内支持，F396–398，D038。35 次运行含受干扰的配对复核和隔离重测。主表 146 点和发页顺序补充 20 点，独立检查 GPU 地址、目录及计时。已保留原始结果、两张图、主表及敏感性结果。

- S115 E052，2026-12-25 UTC，T187–188，H082 否决，F406–407，D040。[BANG B160 补测](experiments/E052_bang-b160/README.md)完成，六次运行，双后端及独立复算通过。

- S117 2026-12-25 UTC，E039 T190–191，F409，D042。[五组 SPANN 计时与空档](experiments/E039_gpu-ftl-sg3/analysis/slot-gaps.md)完成，增加图、复算程序、时间拆分、独审报告与任务记录，无新增硬件运行。

- S120 2026-12-25 UTC，E053 H083 启动，T194–195。E039 F409 提供整槽等待的动机。以普通列表 FP32 和相同资源为主对照，保留费用和争用。

- S121 2026-12-25 UTC，E053 H083 支持，T194–195，F412–414，D045。保存[设计报告和代码](experiments/E053_slot-flow/README.md)、[对照图](experiments/E053_slot-flow/figures/paired.png)、运行与独立核查，三次失败已留档。未改主模拟器。

- S122 2026-12-27 UTC，E054 H084 开始，T196–197。继承 E053 的已校准快速路由和两槽对照，检验更小粒度独立回收是否还能提高带宽和吞吐。

- S123 2026-12-27 UTC，E054 H084 在预登记主价和固定查询下支持，T196–197，F415–417，D046。13 次运行完成，1 次启动失败保留。新增[报告](experiments/E054_subslots/analysis/report.md)、[图](experiments/E054_subslots/figures/subslots.png)、原始档案及[审核记录](experiments/E054_subslots/verification/review.md)，未改默认模拟器。

- S124 2026-12-28 UTC，T198。新增[问题和背景依据](paper/writing.md)、[匿名 LaTeX 入口](paper/main.tex)、[英文工作页](paper/working.pdf)和[图表复算](paper/exhibits.py)。E050 的 146 行网格与 E039 的 30 个批间空档已核对。保留 2b70 旧指纹和 E045 的历史计时，注明 E051 新口径。无新硬件运行或研究结论。

- S125 2026-12-28 UTC，T199。安装指定版本的学术写作技能，保存[中英待议稿](docs/research/fast28-problem-20261228/review.pdf)及逐句来源。问题陈述复审通过。论文目录 22 个文件校验一致。下一步等待作者确认，尚无联合调优的性能结论。

- S126 2026-12-28 UTC，T200。按确认稿同步[引言](paper/sections/introduction.tex)和[背景与动机](paper/sections/background.tex)，设置正文与工作页独立构建。27 对中英句核对通过，正文 1 页、参考文献 1 页，无新实验。
- S127 2026-12-28 UTC，T201。写作技能更新至 f4be505e。复用 [scale256](experiments/laion-ivf-rabitq/scale256/figure/strong_method.md)，生成[表 1 和中英审阅稿](docs/research/fast28-table1-20261228/review.pdf)。核对 12 个配置格与 3 个召回率，区分未通过复核和容量不足。仅在临时副本试编译，保留 T200 正文及全部实验记录。
- S128 2026-12-28 UTC，T202–205。E055 H085 预登记六条曲线的固定批宽和验收条件。保留现有原始记录。

- S130 2026-12-28 UTC，E056 H086 启动，T206–207。重放固定 K4/L3，对比按阶段发页、回写争用与新增等待。保留 E055 并行工作的项目记录。
- S131 2026-12-28 UTC，E055 H085、T202–205、F418–420。完成[六种方法](experiments/E055_recall-h200/README.md)同批测试，116 个点独立复算通过，五个 E050 锚点逐批一致。保留四次中断及失败记录。若后续比较峰值，须按相同延迟要求另扫批宽和并发度。
- S132 2026-12-28 UTC，E056 H086、T206–207、F426–428、D049。完成四槽限三组下的[动态预取](experiments/E056_phase-prefetch/analysis/report.md)与独立复算。按 GPU 分组增量计费后无吞吐净收益。未修改论文或默认路径，G3 HOLD。

- S133 2026-12-28 UTC，E057 H087、T208–212。按用户要求固定 BANG 批宽 160，保留旧版并重测其余五种方法的批宽。

- S134 2026-12-28 UTC，T208–212、E057 H087、F429–431、D050。完成 960 组显存筛查和 752 组重放。保留三次短码标定中止记录。独立复算 114 档、98 个前沿点和 34 组原始对照。已更新指定路径 PDF、PNG，保留旧版，未同步论文。

- S135 2026-12-28 UTC。交付 [E057 可编辑绘图脚本、数据和 LaTeX 示例](paper/figures/recall-qps/README.md)。原版三个视图均复现，另有单栏和跨双栏 PDF，未写入正文。

- S136 2026-12-28 UTC，T213。对作者提供的五方法曲线，重新计算 SPANN 34 头、B160 的有效带宽 836.03 GB/s，供数占比 41.23%。[试排](docs/research/fast28-obs1-20261228/preview.pdf)通过独立排版与数值复核。论证顺序待确认，未改 paper/。

- S137 2026-12-28 UTC，T213。作者选择以能否持续供数为主。完成[中英逐句稿与独审](docs/research/fast28-obs1-20261228/v3/review.md)，隔离重建的图表和正文一致。待作者确认 V3.1 后同步，保留 T199 及作者原图。

- S138 2026-12-28 UTC，T214。核对旧主稿并按作者要求合并 [T201 和 T213](docs/research/fast28-sync-20261228/README.md)，更新 [paper/main.pdf](paper/main.pdf)。独审、数据复算和逐页渲染比对通过。未启动性能测试。

- S139 2026-12-28 UTC，T222。复核 FAST ’18、官方 MQSim 51f0f2d、本地 SG3 设备路径及异源对照。[离线复算](docs/research/mqsim-nand-20261228/checked.txt)与独立审核一致。并行度、感测时延和写擦条件仍需硬件证据。

- S140 2026-12-28 UTC。T223，F432。[读刷新文献和配对图](docs/research/fast28-refresh-20261228/README.md)。核实 E033 截图阈值，区分额外 plane、选择性迁写及精排等待。论文工作稿未变。

- S141 2026-12-28 UTC。T224，基于 T214 合并稿和 T223 配对分析同步第二节。[中英逐句校读](docs/research/fast28-section2-20261228/bilingual.pdf)与[修改记录](docs/research/fast28-section2-20261228/changes.md)可追溯到正式 LaTeX。未运行新实验。

- S142 2026-12-28 UTC。E061 注册 H091–092，冻结 30 个完整窗口，独审已重建 E039 两遍请求。

- S143 2026-12-28 UTC。T228 [背景、动机和挑战](docs/research/fast28-background-challenges-20261228/README.md)已写入正式工作稿。保留 T224 备份与图表，分开记录设计选项及实验范围。归档时避开 E061 已占用的任务号。

- S144 2026-12-28 UTC。E061，T225–227，H091–092，F433–435，D051。[结果与复现](experiments/E061_nand-mqsim/README.md)。第三方 MQSim 接入，33 个对照和 30 个完整窗口已独审，151 项回归通过。合成输入失败留档，生产无剔除。

- S145 2026-12-28 UTC。T229 将背景、研究动机分章并[同步正式工作稿](paper/main.pdf)。保留实验图表与模型约束，新增[双语逐句校读](docs/research/fast28-split-20261228/bilingual.pdf)。

- S146 2026-12-28 UTC。将 [paper/](paper/README.md) 设为 [HBF-ANNS-FAST28](https://github.com/kexinchu/HBF-ANNS-FAST28) 的独立工作副本。以当前论文和图表为准，不把实验笔记或 `build/` 放入该仓库。

- S147 2026-12-29 UTC，E062 H093，T230–231。预登记按相同 3 GiB 上限与选优深度对照。固定门铃及 SQ 页序，GPU 配对校准。

- S148 2026-12-29 UTC，E062 H093、T230–231、F436–438、D052。完成 GPU 实载和控制校准，51 档[模拟与归因](experiments/E062_fine-prefetch/analysis/report.md)通过独立核验。下一组就绪控制对小块有效，仍未超过原 K4/L3。

- S149 2026-12-29 UTC，T232。整理[数据与文献取舍](docs/research/fast28-revision-plan-20261229/evidence.md)，区分单批对照、流水、固定暂停与计入维护排空的实验。两处逐句提案通过独审及隔离试排，未同步到论文。

- S150 2026-12-29 UTC，T233。完成 [A1、A2 同步](docs/research/fast28-a1-a2-20261229/README.md)。正式稿四页渲染与审阅版一致，作者补充和图表保持原样。

- S151 2026-12-29 UTC，T234。保留作者关于带宽利用与刷新干扰的论文主线。[第二版计划](docs/research/fast28-two-challenges-20261229/README.md)通过独审。记录 2b70 的 E064 地址预告对照与 E065 布局代价，未合并跨模型收益，未修改论文。
- S152 2026-12-29 UTC，T235。按 T234 写成[设计稿](docs/research/fast28-design-20261229/README.md)。区分单页额度、接收槽与刷新暂存区的回收，保留模拟假设。两轮独审后修正图 2 位置和跨页孤行。两份补丁已在副本验证，正式稿及实验记录未改。
- S153 2026-12-29 UTC，T236。沿用 T235 两句衔接，合并概览和设计为[第 4 章](paper/sections/design.tex)。独审和 make verify 通过，正式 PDF 的第 3–5 页与审阅版渲染一致。未运行实验。
- S154 2026-12-29 UTC，T237。交付[第三版设计细化计划](docs/research/fast28-design-details-20261229/README.md)，核对批内合并与逐页额度反例、暂存交付及限时窗口。独审通过，T236 保持原样。未运行性能实验。
- S155 2026-12-31 UTC。补仓库导航：[docs/MAP.md](docs/MAP.md)、[docs/DESIGN_LINEAGE.md](docs/DESIGN_LINEAGE.md)、[src/README.md](src/README.md)。标明当前模拟器、主检出设计版本、2b70 刷新旁支和编号冲突。未移动实验目录或冻结源码，未改论文与实验结论。
- S156 2026-12-31 UTC。提交模拟器与实验登记；论文设计章提交到独立仓库。`results/` 取消全局忽略，只跟踪小型 provenance，大文件写入 [本地清单](manifests/experiment-raw-local.jsonl)。
