# A/B/C × IVF / graph：第一轮执行记录

状态：模型自检、六格主运行、控制/profile、三个原生基线和最终独立复核全部完成，GPU 已释放。未完成的完整矩阵不包含在本轮完成声明中。

本轮回答三个具体问题：A 的规则消费能否减少计算和控制；B 的区域内推进能否减少外部依赖且值得其读算放大；C 的反馈能否省下足够工作来抵偿重复筛选。没有预设赢家、论文主旨或 controller 改动。

## 口径

- 同一 LAION10M 全库：10,004,480 × 512 FP32，squared L2；canonical GT v3。
- tune q0:512；正式时间片 q4608:4736，128 queries，ready=32，4 个窗口，主条件各 3 次。较大的 q4608:8704 质量集共 4096 queries，与 tune 分离但包含这 128 条时间片；不是两套统计独立的评估样本。CPU 功能结果不称 GPU 实测。
- 共同可行质量门槛 recall@10 ≥ .96；并非各方法实际 recall 完全相同。保留质量超额及低成本失败点，不在正式时间片上重新选参。
- 同一 GPU0 RTX A6000，8 GiB 逻辑显存上限，包含常驻结构、pool reserved、缓存、workspace、元数据和 64 MiB receiver；HBF 存储上限为 raw 的两倍。A6000 使用 GDDR6，未测量目标 HBM GPU。
- 真实缓存每次 repetition 冷启动、跨窗口保留；原生常驻索引按同预算合法预加载。首窗口与后续窗口分别报告，不能将冷启动差异称为组织的不可避免开销。
- L3/P3 的外部链路均为十进制 3e12 B/s。L3 为带宽参考；P3 加入 1024 banks、4 KiB sense 页、3 μs sense、双 buffer、有限 Core 与接收区。本地写带宽 3e12 B/s 也是条件假设。

以下三种时间不能互换：

1. **真实 GPU phase envelope**：CUDA events 测量，可能包含发射空隙，不等于纯 kernel 时间或 SM 利用率。
2. **条件完成时钟**：真实 GPU phase 成本驱动的 L3/P3 模拟；其增量包含 sense、排队、Core、链路和本地写入，不能称真实 HBF 延迟。
3. **harness wall / functional H2D、D2H**：取得真实 payload 和运行 Python 模拟器所需时间，单独保存；不能计成 3 TB/s HBF 服务。

当前执行器是串行阶段参考，原生控制成本也尚未标定。因此本轮得到的是闭环答案、实际 GPU 工作和条件读路径分解，不是物理 GPU+HBF 端到端吞吐预测。普通异步、raw/page cache 尚未穷尽。

逐运行审核的时钟恒等式为 `T_conditional = sum(GPU phase envelopes) + sum(read_visible - read_submit)`，包含明确的整数 ps 取整。只对本串行执行器成立；不能把它当最优流水线的通用公式。Graph 的 L3/P3 共用一次真实 GPU 执行的阶段成本，IVF 两模式分别实测，故比较媒体影响时应比较各自读路径增量，而不是直接相减两次总时间。汇总脚本保留逐 repetition 数据，表内中位数也不是独立新 query 样本。

## 已通过的验证

- 原有 C++ 模型的独立构建：41/41 CTests。
- 新 range-level L3/P3 adapter：13/13 tests；独立事件审计能拒绝故意少计链路服务的错误 trace。该 adapter 未继承整个 C++ 时序引擎；原模拟器 `performance_ready=false` 保留。
- L3 稳态自检 2.9985 TB/s，差异来自整数 ps 向上取整。P3 默认冷页供给约 1.379 TB/s，低于 `1024×4096/3μs = 1.398 TB/s` 的宽松上限；不为了达到链路峰值反推 sense 参数。
- GT v1 不一致保留为失败记录；v2/v3 经全库 FP64 距离与 tie 边界检查。首次 128 条和 tune 区间不受 v3 tie 修正影响。
- IVF 的标量/原生候选对照、实际 cache/grouped 与参考路径对照，以及正式运行输出对照已执行；GPU 数值边界差异与最终答案一致性分开报告。
- Graph 的独立 CPU/GPU 状态机对照、出口保留、cache 实际 payload 生命周期检查已执行。基础 fixture 通过不替代 LAION 正式查询的质量检查。

详见 [模型检查](model/MODEL_CHECK.md)、[执行协议](FIRST_ROUND.md)、[证据边界](EVIDENCE_BOUNDARIES.md)。

## 正式比较

以下均为完整 **128 queries 的 3 次 repetition 中位数**，不是单 query 延迟。GPU 列取 P3 配套的实测阶段；两个增量列只含对应模拟读路径。各列分别取中位数；Graph 共用一次 GPU 执行的成本，IVF 则分别运行两个模型条件。交付与 sense 使用十进制 GB。

| 单元 | 实际 recall@10 | GPU phase ms | L3 读路径 ms | P3 读路径 ms | 交付 GB | P3 sense GB |
|---|---:|---:|---:|---:|---:|---:|
| A-IVF | .969531 | 1588.109 | .576 | 4.451 | 1.728 | 2.266 |
| B-IVF | .980469 | 2296.818 | .636 | 4.132 | 1.906 | 2.440 |
| C-IVF | .980469 | 4395.492 | .597 | 5.136 | 1.789 | 2.332 |
| A-graph | .971875 | 10277.418 | .760 | 4.235 | 2.277 | 2.325 |
| B-graph | .977344 | 75713.406 | 1.496 | 17.084 | 4.481 | 6.886 |
| C-graph | .974219 | 31929.148 | .183 | 26.625 | .543 | 7.924 |

**这些是可重放参考实现的成本，不是六种算法的成熟性能前沿。** 尤其 graph 的逐阶段 CuPy 操作与同步远慢于原生 CAGRA；不能将表里的 GPU 数字称为不可消除的算法成本或硬件瓶颈，也不能仅按此表选组织。保存的 GPU 输出、真实地址、缓存状态和条件媒体计数仍可用于检查具体机制。

较大质量集的覆盖如下。它与 tune 分离，但包含上述 128 条时间片；只以共享门槛比较，未将实际质量差异隐去。

| 路径 | 4096-query recall | 实际执行与限制 |
|---|---:|---|
| A-IVF | .973242 | GPU functional；不是 4096 条 HBF 闭环计时 |
| B-IVF | .976538 | GPU functional |
| C-IVF | .981177 | GPU functional |
| A-graph | 未运行 | GPU tune512 为 .973438，正式 GPU128 为 .971875；不冒称完成大质量集 |
| B-graph | .977515 | CPU functional；GPU128 有序答案与其切片一致 |
| C-graph | .974219 | CPU functional；GPU128 有序答案与其切片一致 |
| native CAGRA | .967578 | 实际 GPU4096 + P3 条件闭环 |
| native IVF-PQ | .973242 | GPU functional；正式计时另为 128×3 |
| native 9-bit IVF-RaBitQ | .974365 | 实际 GPU4096；无外部读取 |

原始输出、Nsight profile 和 source snapshot 保存在各族的 `formal-*`、`profiles-*`、`revisions/` 或 `runtime-*` 目录。统一统计由 `summarize_round.py` 从已保存结果生成，未完成工件会使脚本停止，不填估计值。

### 已核实的 IVF 归因

**A 当前较低的成本主要表现为 GPU 阶段和工作量差异。** A1408 与 B/C 的实际质量不同；尚未形成同 recall、同候选的单因素归因，不能把相互时长比当作同答案加速。相同 PQ128/probes1408/R2048 的原生 IVF-PQ 控制将 GPU 阶段中位数从 1588.109 降到 1304.039 ms/128 queries，约减少 17.9%；这一配对在正式查询上的最终 IDs 与 FP32 距离完全一致，但 R2048 候选不保证逐项一致。并非所有 IVF 成本差距都已被这次库替换消除，也不是 native IVF-PQ 已达到理论下界。

**B 的包读取和缓存要分开。** 当前 parent64/child56 在首窗口取齐全部 4096 lists 的码与子中心，首窗口交付 1.503 GB，随后每窗口 134.218 MB，全部是 raw rerank。它是实际普通缓存的行为，不能称为新区域组织所独有的读取节省。这四个窗口使用不同 queries，并非同 query 冷/热配对实验。

**C 有真实的需求削减，但大部分没有转化为外部流量削减。** 在同一正式 128-query 集上，C 相比 C-fixed2048 的逐 query 逻辑需求为 61.604 vs 81.168 GB，减少约 24.1%；实际交付为 1.789 vs 1.845 GB，只减少约 3.08%。跨 query 联合读取和持久码缓存已吸收大量重复需求；本实现固定 R2048、逐 query 未去重且未缓存 raw 的读取量仍为 0.537 GB，并非所有兼容实现的不可消除下限。C 实际平均 probes 为 1586.5，非所有 query 都触及最大值。

C 的 P3 GPU envelope 中位数为 4395.492 ms/128 queries，C-fixed 的单次控制为 1916.441 ms；两者实际 recall 为 .980469/.987500。首 32-query profile 的 C kernel union 约 999 ms，其中约 841 ms 属于 LUT/ADC 后的 top-R 合并排序。当前每波的 dense masked score 物化、完整排序和 LUT 重建足以解释大量额外开销；停止判断本身仅约 .128 ms。不能据此推导反馈搜索固有昂贵。普通部分选择、按有效配对组织计算及异步发行仍需作为软件优化空间保留。

IVF 首窗口的完整模型事件已逐 barrier 独立审核；80 个保存窗口的输出、R2048 候选和 FP32 距离与冻结的 functional 结果逐项一致。详见 [IVF 结果](ivf/RESULTS.md) 和 [独立审核](ivf/REVIEW.md)。

### 已核实的 graph 归因

**A 将地址暴露和消费切片分开了。** 每 query 平均约 95.4 次 generator read/yield，但 trace 只记录 2 个不同地址产生阶段：选定区域，以及产生 raw rerank 候选。不能把 tile/read 次数写成 95 轮真正未知地址依赖。以直接 centroid 路由替代小图路由的单次控制同样获得 .971875 recall，GPU envelope 10188.425 ms/128，处在 A 三次主运行的时间范围内；本轮没有证明小图路由的总体优势。

**B 少外层依赖不等于净收益。** B vs C4 的交付量是 4.481 vs .543 GB，sense 总量却是 6.886 vs 7.924 GB。B 的不同地址产生阶段约 208.9/query，C4 约 396.4；其中仍发生实际 cache miss 的阶段约 113.2 vs 392.9。它展示区域读取、缓存、页激活和依赖之间的取舍，但 B 的局部推进实现很昂贵。这里的阶段计数是实际执行 trace 的来源阶段，不是证明过的不可约最短依赖链；读取、页利用和 bank 排队也尚未通过独立消融完全分离。

**C 必须先与普通宽展开比较。** width4→16 的单次控制保持本 128-query 集的 recall .974219，交付量 .543→.559 GB（+2.9%），sense 7.924→8.003 GB，而 GPU envelope 31929.148→9609.473 ms，P3 读路径 26.625→15.240 ms。少量多读换来更少波次，是兼容参数/执行选择的收益，不能记作新增 controller 能力。该控制仅 1 次，不称完全调优的最优 width。

B/C 全部三次 GPU128 的有序 top-10 与 CPU4096 对应切片逐项一致，距离最大差异 3.5763e-7。CPU4096 recall 分别 .977515/.974219，C16 为 .974756；这些是 CPU 功能质量，不能改写成 4096-query GPU 性能结果。A 的既有实际路由 CPU q0、正式 q4608/4609 同路由 CPU 对照和 formal128 的 GT/有效性检查分别保存；没有声称完成 A4096 或 A128 全路径 CPU replay。原生 resident CAGRA 的实测 GPU 阶段远短于这些原型；graph 的原型总 GPU 时间尚不能用于判定硬件瓶颈。

Graph 的四个诊断 profile 均保存原始 nsys/SQLite。首 32-query 的 compute NVTX / kernel union / 无记录 GPU activity 区间分别为：A 3.402/1.009/2.386 s，B 25.803/2.497/23.176 s，C4 10.951/.949/9.960 s，C16 3.321/.294/3.015 s。compute 区间还包含 memcpy 等活动，不能用 compute−kernel 直接替代无 GPU activity 区间。Profile 的 CUDA-event 包络比对应未 profile 首窗口慢约 28–33%，有序 top-10 不变；不能把这些空隙直接当作未 profile 运行的可消除 CPU 时间，也没有测得 SM 利用率。

## 原生兼容控制

原生 resident CAGRA 与 9-bit IVF-RaBitQ 均实际运行、保留逐查询答案和隔离监控。它们能在本轮 8 GiB 内合法驻留，必须正常参赛，不能人为制造外部索引读取。

| 原生控制，128-query 中位数 | 实际 recall | GPU phase ms | P3 读路径 ms | 交付 MB | GPU 账本峰值 GB |
|---|---:|---:|---:|---:|---:|
| resident CAGRA + raw rerank | .959375 | 15.157 | .098 | 33.501 | 5.248 |
| resident IVF-PQ + raw rerank | .969531 | 1304.039 | 3.126 | 536.871 | 2.207 |
| resident 9-bit IVF-RaBitQ | .976563 | 67.176 | 不需外部读取 | 0 | 6.115 |

这些控制使用同数据、同预算和同质量门槛，允许不同表示/参数；不是同候选的单因素比较。尤其 RaBitQ 使用更多合法驻留空间，免除 raw rerank；本轮不能强制给它增加 HBF 读取。CAGRA 小切片质量的解释见下。

**原生 IVF-PQ 与 RaBitQ 的差异也不能简单归因于少读。** 前者 1304.039 ms 的 GPU 阶段之外只有 3.126 ms 的 P3 读路径，后者 GPU 阶段为 67.176 ms。因此约 1237 ms 的阶段差距主要涉及所选表示、计算路径与更多驻留空间的使用，不能解释成消除了几毫秒的 HBF 等待。RaBitQ 的实际质量还略高，但其账本峰值也更大；这不是同内存占用、同候选的单因素实验，只是在共同 8 GiB 上限下的合法系统选择。更紧预算下是否成立尚未测量。

- CAGRA 4096 queries：recall .967578，GPU envelope 479.512 ms，P3 条件时钟 482.600 ms，读完成路径增量 3.088 ms，交付 1.073 GB。该增量是读路径整体，不是纯 NAND 服务。仅对此常驻、ready32、串行参考点，将读路径全部清零、固定其他工作时最多约 1.00644×。
- 9-bit IVF-RaBitQ 4096 queries：recall .974365，GPU event 2166.370 ms，host wall 2171.046 ms，外部读取 0。正式 128-query 的 3 次 GPU 时间中位数 67.176 ms，显存账本峰值 6.115 GB。
- CAGRA 在正式 128-query 小切片 recall 约 .9594–.9602；冻结配置在大 holdout 通过门槛，不能因这个小样本排除该强控制，也不在此切片重调参。
- native IVF-PQ 正式补测已完成 L3/P3 各 128×3，最终 IDs 与 FP32 距离的 768 次查询输出全部匹配冻结 functional 结果。R2048 候选集合有 10 处差异，集中在 q4671/q4699；独立 CPU FP64 重建证明变化的边界 IDs 严格等距。原过强候选 bitwise 断言失败已保留，未把它冒称全候选一致。较大 GPU functional 4096 的 recall 为 .973242；该质量运行的时间不充当正式计时。

统一数值在 [comparison.json](comparison.json)（23 个主/控制/基线条件，含每个完整 repetition）中，可运行 `python3 summarize_round.py` 从已保存文件重新生成。

## 独立复核与可复现工件

- [模型自检](model/MODEL_CHECK.md)：原 C++ 独立构建、adapter 单测、带宽/供给界与命令日志。
- [IVF 主实验审核](ivf/REVIEW.md)：8 个主/控制条件、所有保存答案与候选、资源和详细首窗口事件。
- [Native IVF 审核](ivf/NATIVE_REVIEW.md)：24 个窗口，最终 IDs/距离与 custom A 精确相同；两条 trace32 各 65,536 个请求，候选等分边界另列。
- [Graph 最终审核](graph/REVIEW.md)：18 个 GPU runs、6 条 L3/P3 详细 trace 共 4,492,878 个请求实例、4 份 profiler SQLite、CPU/GPU 输出和隔离监测；无待解决的 artifact blocker。
- [Native CAGRA 审计](shared/native-formal-v1/independent-audit.json) 与 [RaBitQ 审计](shared/rabitq/results/independent-audit.json)：逐查询质量/ID、资源与隔离记录。

这些复核没有把 trace32 扩充成 main128 的全请求日志，没有把 128×3 当成 384 条独立质量查询，也没有把 GPU event 包络当成纯 kernel 时间。大 backing/index 留在授权服务器原路径，结果目录保存其 hash、运行配置、冻结源码、原始日志和输出；没有将新模拟结果冒充真实 HBF 数据。

## 尚未覆盖

1/2 GiB 非驻留区间、ready1/256、第二数据集、完整带宽/sense 敏感性与异步最强实现均未完成。本轮不能据此证明 A/B/C 的普遍优劣、不可消除的 GPU 瓶颈、controller 的必要性或论文方向应当停止。
