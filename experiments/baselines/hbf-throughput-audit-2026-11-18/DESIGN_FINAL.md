# HBF–ANNS 有边界的软件基线与证伪设计

2026-11-18，作者 plan_independent，第二轮修订已获证据、新颖性与整体系统三位独立审稿人批准为有边界的诊断协议；论文机制和controller必要性未通过。本文件替代 DESIGN_DRAFT.md 的执行协议，不改变原始证据。设计作者只阅读审计、JSON 与一手文献，未运行新数值实验。后续数值实验均在远程执行。

## 1. 唯一问题与批准范围

唯一问题固定为：**原生强基线下，已知数据需求的服务与 GPU dispatch 是否仍有可观测、可低成本消除的残余？** 只考察一条真实原生路径中某一具体决策，不预设其来自 bank buffer、bank 冲突或 GPU 计算。供给时序改变有效 GPU 工作粒度已有 FlowANN/RUMMY 先例，观察本身不构成 novelty。

先实现可执行、容量有界、保留原生反馈的普通流水线，给已知方法合理配置。若它覆盖损失，停止新机制。当前建议只批准基线与证据计划，不批准显著可部署残余、controller 改造或 OSDI/VLDB 主张。

## 2. 证据及不可外推边界

|事实组|已审计内容|设计约束|
|---|---|---|
|硬件|OCP 两个 Base-die bank buffers、4 KiB NAND 页、64 B host unit；SSD 已有 cache-read overlap|topology、tR、实时 tag/pin/cancel、合法 overlap 仍需产品合同；不能把 OCP buffers 等同 FLINT plane latches|
|Graph|527 个已暴露 CPU-HNSW query；GPU primitive 曲线及设备共享模型|不是 GPU-native DAG；modeled GPU busy 100% 不是算力上限，平均 bank/link 忙率不能排除瞬时热点|
|IVF|64 个已暴露 native-candidate query；cold、all-ready、固定页/映射、full-page 输出服务约 194.213 us，对应下界约 194.141 us|约 0.072 us gap 仅约束该 full-page 合同；sector-only 约 193.982 us 属不同合同，不能套用该界|
|全系统|producer、虚拟新几何 I/O 与 consumer 尚未在同一闭环中测量|不能拼成实测 E2E，不能声称最强兼容组合已穷尽|

依据为 [HARDWARE.md](HARDWARE.md)、[GRAPH.md](GRAPH.md)、[IVF.md](IVF.md) 及对应 JSON。停止当前同布局、固定-ready、full-page IVF 附加调度主张。graph 负结论只针对当前 PQ 预测器及冻结模型中的 scorer 救援，不能否定其他原生 kernel、任务划分或搜索算法。

graph 的任务成本松界只覆盖固定经验查询混合与每查询 exact-task 数、一个串行 GPU 服务通道、既定允许 batch 与服务曲线，以及正任务固定 32 向量槽位的 fixture。它不约束改变 task 划分、跨步融合、实际 frontier 计费、多 stream/persistent 或新搜索路径。no-HBF 与未来 oracle 保留归因/witness 身份。

## 3. 先例与最早的杀手基线

|先例|必须明确覆盖或标记缺口的能力|
|---|---|
|[FlashANNS §4](https://arxiv.org/html/2507.10070)|依赖放松、query-grained 异步进展、计算/I/O degree 选择|
|[FlowANN §3、§6.2](https://www.usenix.org/system/files/osdi26-zhao.pdf)|节点 discovery–expansion window、异步 edge fetch、adaptive synchronization、cross-step balancing、等待时跨 query 进展|
|[Jasper](https://arxiv.org/abs/2601.07048)|原生 GPU 查询、控制状态/加载优化、RaBitQ；实现与论文版本须锁定，构建/更新章节不能当查询性能依据|
|[VeloANN §3–4](https://arxiv.org/html/2602.22805v1)|压缩与共置、record cache、异步预取、cache-aware beam|
|[RUMMY §4](https://www.usenix.org/system/files/nsdi24-zhang-zili-pipelining.pdf)、[RaBitQ-SSD §4](https://arxiv.org/html/2610.02652)|相容范围内的跨查询重排、缓存与有限在途/提交前重检|

只选一条原生 graph 路径，优先核验 [FlowANN](https://github.com/SJTU-IPADS/GPU-Graph-ANN) 的版本、依赖与现有小语料运行能力。最早对照必须保留原生 feedback、cross-step balancing、自适应同步和等待时其他 query 推进。分别关闭能力仅用于归因，不能拿关闭后的弱基线立题。若替代实现，逐项说明等价能力及缺口；只打开 async I/O 不算覆盖 FlowANN。

Jasper、FlashANNS、VeloANN 的表格用于能力审查，不要求首阶段新建三套大系统。FlowANN 无法运行则记录 native 门槛未完成；不无限追逐全部先例，也不以不可运行证明新方案价值。IVF physical parity 独立推进，不是 graph 立题前置条件，二者收益不得拼接。

## 4. 两条验收轨道

**执行等价轨道。** 固定 snapshot、已揭示请求、合法依赖、终止规则及 `(distance, ID)` tie 顺序。输出 ID 一致，距离采用预先固定的精度/容差合同。调度改变后重新执行反馈，或证明结果不依赖顺序。不得给原生可异步反馈的系统强加 wave barrier。固定 CPU-HNSW trace 只作受限归因，不代表原生全部动作。

**同质量轨道。** 编码、过滤、cache-aware beam、异步松弛可改变搜索路径；固定 corpus/query、质量判据、总内存/设备预算与 SLO，各算法独立在 validation 调到质量门槛，不要求逐查询同 ID。所有需求重新生成，fresh test 不选参。某优化不能保持旧 HNSW 路径不构成排除它的理由；其访问减少也不能冒充执行等价的纯调度收益。

## 5. 请求与预算状态机

页合并 key 为 `(storage_namespace, snapshot, representation_generation, physical_page)`，sector mask 不属于 key。分别保存每消费者 mask、pending mask、各 submitted operation 的 mask、returned-valid mask。图边、压缩码、raw 向量的 namespace/representation 分开。

只合并尚未提交的范围；提交后迟到消费者可复用已返回或在途覆盖的 sector。未覆盖范围必须另发合法追加读，收费传输、transaction 与可能的重 sense；不能追溯扩展已接受操作。完成只发布实际返回 sector，部分页不能标为全页 valid。

查询取消或阈值收紧只撤销该查询的引用。仍有其他消费者的操作继续；没有消费者的已接受操作只有在取消被确认后才能按取消完成回收，否则等真实完成。未知未来请求不是已知消费者，预测器仅产生收费推测动作。

状态为 pending、submitted、returned、published、reclaimable；目录、query 状态、cache、staging、scratch、在途 payload 均收费。DMA/GPU event 的最后实际引用结束才归还 allocation。逻辑 eviction 不消除 deferred-free 字节。失败、超时、取消均必须走终结与引用释放路径，记录未能回收的泄漏。

进展不变量是每个 active query 保留至少一个“最大原子 demand 单元”的 staging 额度，尺寸由该实现必须同时持有才能推进的最小合法单元确定并验证。若不存在有界单元，先显式界定/分块合法消费，不能假称进展。active-query 上限由总预算约束，speculation 不得占用需求保留额，且另有固定占用上限。需求与完成通知优先于推测。

无空间时在 host pending 队列背压，不先占 device/transaction credit 再等 staging。先回收无引用推测缓存，再停止推测、服务最老 demand；不可强收仍被 DMA/GPU 使用的空间。需求保留额之外的常驻 query 工作集预先收费。若消费者要等后续操作才能释放当前单元，必须证明这种依赖无环或保留其最大同时活跃额。

独立计数 active-query/window、page-operation credits、64 B AXI transaction IDs、device slots 与 staging bytes。一个页操作可产生多个 transaction。原模型 32 page credits 不等于 32 AXI IDs。实际 issue/完成速率与 transaction 限额未知时列为独立模型参数，不用零成本或 page 数替代。

copy publish 后，GPU 消费依赖 GPU allocation，不再占原 bank buffer；bank slot 只服从实际 sense/drain 合同。已知未 drain 数据、已复制记录和未知未来 sector 分开。OCP optional scratchpad 单独列容量/时序；无物理 tag/pin 接口就不用它作在线真值。

## 6. 有限、可执行的软件基线表

首阶段先运行原生默认与已知能力完整开启版本。接口支持时再冻结下面有限配置格，未支持项写 gap，不能静默模拟成已测能力。参数仅在 validation 选择，输出所有合法配置及排除理由，称“最强已测试配置”，不称全局最优。

|轴|冻结候选|实际在线输入|
|---|---|---|
|传输/缓存|64 B mask+record/sector cache；4 KiB+page cache|真实需求 mask、有效位、消费者、预算；NVMe 只能代理缓存，不能称支持 HBF sector 传输|
|请求 admission|oldest demand；最老 8 个 demand 内同页合并/局部性优先|pending key、mask、到达年龄、已提交完成记录；无隐藏 buffer tag|
|GPU dispatch/合批|原生立即进展；最多 8；最多 32 个已 ready 工作|原生可调度工作、deadline、query 年龄、实际 staging；不得凭空把 block 内任务变可调度|
|等待|立即；上限 `min(5 us, 0.01×SLO)`|入口 deadline、当前时钟；不足 batch 到上限即发|
|在途/缓存预算|原生合格限制；其一半（至少一个原子 demand 单元）|真实 credits 与字节；总 GPU/host 预算固定|

完整笛卡尔格最多 48 个配置，原生默认另留；明显不相容的组合在运行前排除。各轴组合运行而非分别挑局部最好后拼收益。已知预测器只使用原实现/已存在并冻结的一个版本，不新增训练项目。bank-load-aware 只在映射与 outstanding 可知时加入一次具名后续对照，使用可见未完成请求计数，不能称真实 sense 队列或驻留。

若候选后来需要动态切换，先给普通基线同一有限动作格、predictor、信息到达和增量状态，在每个完成事件选择 validation 标定的最短预计“下一个合法 query 进展”成本动作，ties 按 oldest demand；估计器只用上述输入与测得 stage/transfer 服务表，误差与决策成本另报。该后续选择器必须真正实现后才能当强基线，不能用其名字代替实验；首阶段无候选不实现它。

## 7. 最小执行与因果干预

1. 一个原生 graph、小语料、一个既有合格质量点，验证答案及 trace 扰动；尽早运行 FlowANN 能力开启与普通有限配置格。没有明显残余就停止这个范围，不扩大系统。
2. trace 记录 arrival、route、discovery、expansion eligibility/actual expansion、需求 key/masks ready、submit/accept/completion、copy publish、GPU consume、阈值更新与 done；同时记录 batch、stream、references、预算、ready queue 和等待原因。时钟域校准，模型 sense/buffer 字段与实测分开。
3. 有残余后，只选已知页 issue 顺序、结果 publish 顺序、GPU-ready 顺序中的一个干预点。以同一合法 checkpoint 恢复查询/cache/队列、在途操作及引用、GPU/CPU RNG。可排空 checkpoint 前在途操作时，明确只覆盖排空前缀。无法恢复精确状态就不称同前缀实验。
4. 两个合法动作使用相同在线信息，后续重跑 native feedback，不重用旧绝对 ready 时间或最终候选。相同历史分别预热不同算法属于同预算系统比较，不是精确同状态干预。未来 oracle 只供诊断。
5. IVF 独立完成物理重写 certificate、ID/record/mask parity 和 native 质量，再形成自身 producer–consumer 闭环。失败先修正确性，虚拟映射与旧 producer 不合成为新实测时延。
6. 只有具体残余未被已知机制覆盖，才封存独立查询/到达种子、扩展真实超 GPU 容量语料和开放负载。527/development64 均已暴露，循环与改名不产生 fresh test；无新测试则结论保留为开发集证据。

## 8. 可冻结的负载、冷暖状态与统计合同

后续开放负载前写 run manifest，固定 corpus/index/layout/表示/源代码哈希、质量与 SLO、到达过程、seed、所有预算、baseline 配置、测量窗口和终结状态。提供 pre-registered 行数及失败运行 ledger；未结束的 summary 不进入结果。

默认研究成功标准为至少 99.9% 到达请求正常返回符合返回合同的结果，且把失败视为无穷响应时间后的总体 P99 不超过冻结 SLO。P99 从入口 arrival 到完整结果；拒绝、超时、异常、未完成均保留在总到达分母。质量按全部测量到达 cohort 的既定 recall 判据另验，失败 recall 计零，不按事后低 recall 排除困难请求。若实际服务合同不同，在看候选结果前替换并冻结，不能事后调松。

稳态运行默认 30 s 固定训练/warmup 到达，随后 60 s 测量（6 个 10 s block），每配置至少 5 个独立运行并随机化顺序；这是实验协议而非已有测量。报告 measured-window 内成功完成数/60 s、全部 offered/accepted/failed 数，另完整 drain 测量窗到达 cohort并报告 cohort latency。不得用 drain 完成数直接除以60 s虚增窗口吞吐。

稳定性须同时满足上述成功/SLO、backlog 时间斜率的单侧95%上界不超过 offered rate 的0.1%、末尾 backlog 未比起点增加超过一个允许 active-query window。报告全 backlog 曲线与每 block 完成/到达量；临界配置加倍窗口复核。此为有限窗口稳定性合同，不证明无限时域稳态。固定24k到达下QPS不变不能否定容量改善，应扫 offered load找合格最大值。

稳态可预装共同索引/码/训练 pin 页，但记录加载字节/时间、依据、常驻容量与初始 cache 状态，禁止 test 专属免费预装。两边用相同可获得训练信息、warmup 到达与预算，不强制 cache 内容相同。每 run 默认重置 cache，不跨 run 继承；若重复527循环，记录 warmup轮数、测量遍数及循环位置，并限定经验混合范围。

冷启动另作独立轨道，从明示空 cache/未加载状态计初始化和首批响应，不将一次性加载重复收费每 query，也不漏计后宣称冷性能。layout训练/重写另报时间、空间和摊销条件。新混合至少声明只主张 cold 或 warm 中哪个，不能混用。统计按 run/time block，不把循环 query 当独立新样本。

## 9. 判决与收益归因

buffer 指标包含 sense、重复 sense、sector 有效字节、传输/缓存放大与释放事件；bank 指标必须时间分辨 ready demand、最忙资源及无合法工作的空闲；GPU 指标包含真实 kernel/dispatch/控制时间、task/batch 分布与关键路径。局部比例和分别移除资源的收益不能相加。

固定质量/SLO/预算下，最大稳定 QPS 净改善10%是项目投入筛选值，不是唯一研究价值标准，也不是OSDI/VLDB录取阈值。置信区间下限超过才通过该影响门槛，跨线未决。已知机制同成本重建则仍否决novelty。合法目标范围上界不足可判停，固定DAG界、no-HBF greedy replay与oracle witness不能外推原生系统。

无产品时序时，host/GPU实测、NVMe代理与HBF条件replay分报。replay固定 prior-read-done/slot-overlap 两分支与明确资源层次，虚拟AXI端口不增加物理带宽。无硬件/代码/trace是未完成，不是有或无论文空间的证明。当前尚无应改controller的具体实例。

## 审稿响应映射

|意见|已修改位置与实际响应|
|---|---|
|Evidence M1|§2显式限定IVF下界为cold/all-ready/固定页与映射/full-page，不约束sector arm|
|Evidence M2|§2写出固定task数量/查询混合、串行服务、允许batch/曲线及32槽fixture，不外推原生任务重构|
|Novelty M1/M4|§1统一为已知需求服务与dispatch残余；§2缩窄PQ scorer否定，不把观察或10%当原创性|
|Novelty M2/M3|§3/7一条FlowANN原生路径尽早运行cross-step/feedback/query进展杀手基线；IVF独立，不建三系统|
|System M1|§5稳定页key、四类mask、迟到sector追加读/重sense、共享引用取消与有效位发布|
|System M2|§6有限48配置格、可观测输入与缺口，后续动态选择器的触发/动作/成本定义|
|System M3|§5需求保留、推测上限、无空间背压、真实最后引用、无环进展及独立credit单位|
|System M4|§4执行等价/同质量双轨及原生反馈验收|
|System M5|§8arrival分母、失败、drain、P99、成功率、有限窗口backlog与重复合同|
|System M6|§7checkpoint；§8预装/冷暖/跨run状态与一次性摊销成本|

所有修改申请的是“可执行诊断协议通过”，不申请论文机制通过。新增18组 sensitivity 已完成，结果与合同见 [SENSITIVITY.md](SENSITIVITY.md)；独立证据审稿已复核完整性、逐run哈希、数值与范围。它们不改变这里对论文机制和controller必要性的限制。
