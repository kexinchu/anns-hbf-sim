# 最终结论边界：CPU/SIFT1M 原生闭环 B/C 复核

2026-11-23，独立结论审计。此文不修改冻结的实验契约、选择协议或运行配置，不发起新的跑分。协调者报告统一三轮 tuning 复测已启动；本文未读取其性能输出，也不预判最终胜者。后续五轮 test 和所选配置的 profile/counter 尚须按冻结协议完成。

依据：[原始 B/C 证据](../../hbf-three-residuals-2026-11-23/BC_EVIDENCE.md)、[本轮契约](../COMPARISON_CONTRACT.md)、[选择协议](../SELECTION_PROTOCOL.md)、[page 缓存交付与正确性](CACHE_READY.md)、[page 第二轮审计](SECOND_ROUND_AUDIT.md)、[Pipe 分支审计](../pipeann/INDEPENDENT_MATRIX_AUDIT.md)、[Pipe 执行范围](../pipeann/READY_RUN.md)、[AiSAQ 状态](../aisaq/STATUS.md)。较早审计中的后续建议不自动表示已实施；以最终冻结 matrix、fingerprints 和有效输出认定实际覆盖。

## 1. 这次实验的可检验对象

本轮衡量的是同一 SIFT1M FP32/d128 corpus、相同 1,024 个原始 query IDs、top-10/平方 L2、recall 阈值 .95/.99、总进程 RSS 256/512 MiB、并发 1/8 下，四个实际 CPU/NVMe 原生搜索家族的有效性能前沿。家族是 AiSAQ、Starling、Octopus C5 和当前 PipeANN；算法合法地拥有不同的 graph、layout、导航和量化状态。

这个定义允许以达到同一 recall 下限的不同搜索路径相互竞争。它不是完全相同 recall 或完全相同返回 ID 的跨家族实验，也不是只改变调度的因果实验。所用 1,024 条查询曾被研究过程暴露；本轮没有用它们进行参数选择，并不使其重新变成从未见过的科学 holdout。

旧 C 证据来自 HNSW M16/efSearch64、resident adjacency、8 个 512B 向量/抽象 4KiB 页的冻结轨迹。当前 page 原生索引包含图信息，现有 page 工件为每页 5 个节点；构图和搜索状态也已改变。同 corpus 和 query IDs 不等于同一因果轨迹。不能把旧 trace 的 702 次 compulsory pages 与新原生 index 的 reads 直接相减，宣称消除了同一类 I/O。

## 2. 命题与可否证范围

| 命题 | 本轮可提供的否证或支持 | 不允许的外推 |
|---|---|---|
| C：旧 top-8 lookahead 未覆盖下一波地址，所以普通方法无法解决，必须采用新 controller/FTL。 | 原命题的证据链本来就不成立。原生 neighbor-code 获取、page mates、导航、缓存、异步扩展会改变地址发现和访问路径；有效闭环组合能直接挑战“只能维持该冻结路径”的隐含限制。 | 不能仅因新方法 QPS 高就声称旧 qid3338 的信息依赖消失；若要断言该具体 witness 被消除，须重新对应完整查询的实际状态/地址发现事件。 |
| C：重复页读取是一个缓存无法消除的残余。 | 旧 ledger 已在其 4,100KiB 页缓存合同内几乎消除重复流量。当前同配置 full-page cache on/off 若保持输出一致，可测其对实际物理请求和吞吐的作用。 | 新 layout 的 compulsory set 不是旧 stream 的 OPT；静态 page cache 不是所有合法在线缓存策略的上界。剩余 misses 也不等于不可消除的 sense。 |
| C：存在显著的读取量、依赖推进和吞吐取舍。 | 所选闭环方法的实际 bytes、source-defined events、service latency 和重复 QPS 可以显示一个受范围约束的取舍。 | 跨家族 Pareto 差异不能单独证明信息论下界、统一 DAG 深度，或任何新设计相对最强基线的收益。 |
| C：已有某一种实现较慢，因此留下至少 10% 的创新空间。 | 如果已知合法组合在对应 cell 取代弱实现，则可以停止以弱实现为依据的性能动机。 | 现有 A 比现有 B 快 10% 是基线差异，不是新机制 headroom；现有 A/B 接近也不是所有新机制收益小于 10% 的上界。 |
| B：更规则的工作会胜过细粒度筛选，或更少读取必然更快。 | CPU page-mate/压缩/缓存家族只能提供同机 CPU 图搜索的局部实例，揭示多做工作与减少等待的实际取舍。 | 本轮没有同语义、同 GPU/HBM 预算的 coarse/regular scan 对 fine pruning 配对；不能确认或否定 B 的 GPU 命题。 |
| B：grouped GEMM padding、tile 利用率或 GPU 利用率是提高 HBF 带宽后的剩余瓶颈。 | 本轮没有直接证据。 | CPU 搜索耗时、page mates 数和 NVMe wait 都不能替代 GPU kernel、producer、top-k、传输和排队时间线。历史 T2I/CUTLASS 与 BIGANN shortlist 结果也不能拼成当前反例。 |
| HBF：sense 供给、bank 不均衡或 bank buffer 覆盖决定吞吐，因此需要改 FTL。 | 本轮可约束应用请求端的真实模式；它不能识别这些物理机制。 | NVMe 逻辑 offset 不揭示物理 bank/page 映射；4KiB host reads 不等于 NAND senses；主机普通缓存命中不等于 HBF bank-buffer 命中。 |

可以停止的是某条明确、有限的论证或拟议机制，例如“利用旧 top-8 未覆盖页面即可证明必须改 controller”。不能把“本轮没有证明残余”改写为“所有 B/C 问题已被证明没有空间”，也不能据此判定整个 HBF+ANNS 研究方向不能形成论文。

## 3. 最终报告必须出现的量化证据

1. **选择、范围与有效性。** 列出 32 个 family × concurrency × memory × recall cells 的 frozen config、实际 CLI/commit/patch/binary/adapter/index/nav/cache fingerprints；区分有效、质量失败、内存失败和运行失败。报告 tune admission .955/.9925 与 test 实际 recall，而非称为完全相同 recall。保存三轮 tune 选择来源，确认 test 无重新调参。
2. **所有最终重复，而非单个最佳值。** 每个所选配置的五轮 QPS、per-query mean/p99 service latency、每轮最大 RSS、实际 recall，以及 median/range。给出配对五个 ratio、冻结 bootstrap 95% interval 和各 block anchor。若任意相关 block 非平稳或存在未归属负载，按照协议不作确定的 10% 吞吐结论；不能只挑稳定子集成为主结论。无 flags 也不证明设备绝对稳定，anchor 不能作为时间归一化系数。
3. **资源账本。** 总 RSS 包含代码、依赖库、导航、resident PQ、cache payload/map、scratch、线程、查询和输出。列 requested 与 actual cache 数量、training/build 的 time/RSS 和 serving 的 time/RSS，注明预算为观测可行性而非强制 cgroup。报告 native 配置的磁盘占用；同 DRAM cap 不意味着复制/index 空间也相同。
4. **正确 I/O 量。** 将 logical requested bytes、真正 submitted miss bytes、successful completed bytes、cache hits 分开。AiSAQ PQ512B 与 Pipe variable-sized requests 使用真实长度；不能统一乘 4096。full-page cache 核对 logical = hits + misses、submitted = completed。若 unique/speculative/unconsumed 仅能从 profile32 得出，限定其样本，不能标成全部 1,024 查询的统计。
5. **有限但真实的依赖诊断。** 报告各自 graph/PQ barriers、page waves、Pipe issue/observed-complete/expand 语义。Page 每页重复记录的同一 wave timestamps 只计一次；wait interval 是 wait_end − compute_end。Pipe observed completion 不是硬件完成时刻。AiSAQ host call span 不自动等于纯 wait。所有重叠 span 不得相加充当 critical path。缺 query-begin 的 navigation 时间标记未测，wrapper 减去已测 span 的差值只能称 unclassified。
6. **正确性与 instrumentation 关系。** 为具体所选设置核对 timing/counter/profile IDs、distances、recall及 native completion guards；受限线程排序/随机性若导致不一致须解释。32-query profile 是局部诊断，不能代替完整 test1024 吞吐；instrumented QPS 不与 timing QPS 混合排名。对 full-page cache on/off 的同参数 ablation，要求完整输出一致并披露 parent inherited target/budget。
7. **设备状态。** 保留 before/after CPU、NVMe diskstats、可用温度和空间记录，注明当前 SSD 已出现阶段性降速，其根因尚未由主机侧证据唯一确定。用户态 wait 包含内核、设备、排队及线程调度影响；本轮没有新的内核/设备分离证据时，不能宣称已经找出降速根因或迁移到 HBF 后可消除的比例。

CPU query 至 top10 的闭环搜索包含本机导航、计算、I/O 和选择；它不包含 open-loop arrival queue、GPU execution，也不是从 index construction 开始的成本。报告中应使用“loaded-index search end-to-end”或等义限定，避免一个无范围的 E2E 标签。

## 4. 最强兼容基线：已补齐和仍需披露的边界

下列清单是结论约束，不是要求继续扩展跑分。最终实际覆盖由冻结清单证明；文档中的计划、编译成功或独立功能检查不能算性能比较。

| 分支 | 本轮有资格计入的加强项 | 仍然不能宣称已穷尽的部分 |
|---|---|---|
| Page search | Starling 与 C5 的导航/布局/page mates/动态宽度组合；修正训练计数、冻结 native training rank、修正重复 top-k；合法 node cache 与普通全 4KiB 静态缓存；按实际 RSS 分配不同 nav/cache。 | page-cache adapter 禁用 node cache；联合 node+page 配比、动态替换/准入策略未被该静态缓存覆盖。native rank 在 L15/W6/use_ratio1/memL16 训练，不等于每个 serving 参数下最优。有限 L/W/use_ratio/nav 网格和有限分配不证明全局最优。 |
| AiSAQ | resident-PQ 与 full/partial inline 合法模式、实际 cache policy 和 cache size、已修复初始化与 completion guards；最终 coverage 必须包括合法 auto-aisaq，而非将 auto-resident 当作等价。 | v3 unrearranged compact disk-PQ EOF 限制仍是实现范围，不得当成算法劣势。各 PQ/per-thread page cache/beam 配比只有明确运行过才可称测试过；未实施配比必须披露。 |
| PipeANN | 当前 guarded native pipe 与 same-framework beam、受预算约束的 PQ/RaBitQ/nav/width/polling。 | READ_ONLY_TESTS/NO_MAPPING 路径没有可用的 persistent read-cache 控制，另一家族有缓存不等于实现了 cached Pipe 组合。历史 dynamic-beam fork 仅编译而未完成同契约运行；NO_MAPPING 下 page control 不可运行。不可把它们列成被击败的 baseline。 |
| 全体 | 同数据/目标/内存/并发下，实际完成且合格配置构成一个有力的 empirical envelope。 | 不是所有兼容软件组件的笛卡尔积，也不是 GPU-native regular scans、不同 datasets/scale、在线更新或 open-loop 服务的前沿。 |

这些 gap 不要求无限调参才能停止当前拟议方案：如果原本的具体动机已被普通方法消除，停止它即可。但 gap 禁止使用“任何既有方法都无法消除”“已有最强组合之后必然剩下”这类更强断言。

## 5. 对 B 与 HBF 迁移只能保留什么

本轮可输出真实的应用侧需求实例：请求粒度、物理 host bytes、可见候选推进、CPU work 与 wait 的重叠，以及缓存改变请求量后的同配置效果。这些是未来设备研究的输入，不是 HBF 带宽/延迟测量。

不能从 NVMe 主机时间线判断 HBF 必须改 controller；需要处理的量也未必同源。若等待主要来自当前软件提交路径、SSD 长时间降速、host kernel 队列或 CPU 计算，提高 HBF 接口带宽不能直接说明收益。相反，即使 NVMe I/O 是当前最大 host span，也不能因此断言 HBF 中 sense 或 bank conflicts 主导。

原始 B 的核心比较仍是完整 pipeline 内“规则工作/较粗粒度搜索”与“更强筛选/较细粒度工作”的同质量、同资源取舍，包括 producer、GPU consumption、top-k、传输及排队。当前 CPU 图搜索比较不完成该门槛。GPU/HBF 的未测状态既不是反例，也不是反例不存在的证明。

## 6. 决策用语模板

- **普通组合解决了受测问题：**“在所列 CPU/SIFT1M/NVMe、质量和资源约束下，普通组合已解决 X 的具体弱基线问题；停止以 X 为依据推进新 controller/FTL。本轮没有建立 GPU/HBF 的不可消除残余。”
- **还有明显差异，但只有既有方法相互比较：**“观察到配置 A/B 的吞吐—读取量—搜索推进取舍；当前不能把它计为新机制收益，也不能证明所有普通组合已经耗尽。”
- **设备漂移/质量/预算/信息缺失妨碍判定：**“本轮对相应 cell 的 10% 判断不确定或该点不可行；保留数据，不把失败或缺测转写为方向的正面或负面结论。”
- **未找到合格完整反例：**“停止推广当前 B/C witness 及其 controller/FTL 方案；当前证据不足以支持它。是否有其他规模、GPU pipeline 或 HBF 特有矛盾仍未由本轮回答。”

这些结论只针对已经明确的提案与证据链。是否能形成 OSDI/VLDB 贡献还需区分新机制收益、可推广的解释与证据、适用边界；本轮结果本身不能替代整体论文判断。
