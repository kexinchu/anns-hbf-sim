# HBF–ANNS 八条路线：独立审核与综合判断

2026-11-23。状态：三份独立首轮审核及第二轮交叉审核已完成；综合报告的硬件/接口表述复核已关闭。未完成、也未声称完成性能验证或 novelty 证明。

这是用户授权的研究设想审核，不是投稿审稿决定，也不是实验验证。本轮没有运行 GPU、SSD 或 HBF 实验。具体场景均是拟议的验证场景，不冒充真实生产 trace 或测量结果。

## 判断口径

必须分开三件事：已有机制直接覆盖；现有机制可以组合但移植仍需工程；组合之后仍有无法消除的矛盾。八条路线按目前的宽泛表述，都存在相当强的已有机制覆盖；没有哪条已经证明 HBF 独有的新问题或系统收益。这不意味着八条都不值得研究，也不意味着不能形成系统论文。

“SSD 上也存在”只否定物理现象的独占性，不自动否定贡献。反过来，“HBF 有新接口”只说明实现契约不同，不自动产生新机制。特别有必要区分：

- **已有组合**：核心动作已经存在，例如分阶段精化、跨 query 合并、stable-ID 间接寻址、临时热副本。
- **HBF 改变权衡**：相同机制的最佳选择可能因供给/计算比例改变；需要匹配质量与预算的策略反转证据。
- **HBF 接口约束可能参与矛盾**：细粒度传输与 page sense、bank 内顺序与驻留、合法写入与回收可能构成冲突，尚需在同一配置下给出完整反例，并证明普通适配层不能解决。
- **尚不成立**：依赖未提供的 buffer lease、任意 bank steering、免费活数据迁移或未计入的备用容量。

三个 reviewer 都审核全部 A–H，首轮不互读；第二轮才交叉检查。角色分别侧重 prior art、硬件接口、最强兼容基线。原始报告保留，不能把相同判断当成独立实验验证。

## 硬件事实与归因边界

OCP HBF v0.7.0 §§5.3–5.4、11.3–11.5 给出的读写粒度、bank 顺序、缓冲和 host 管理义务，比“高带宽 SSD”更具体；但其 product-specific 部分必须单独确定。

1. 64B host transfer 与 4KiB Core logical unit、冷页 sense 不同；应分别统计传输请求、唯一冷页和重复 sense，不能给每个 64B 请求计一次 sense。bank 内 sense 有顺序约束，每 bank 有两个 cache buffer，可容纳至少两页。
2. batch hint 是调度提示，不是驻留租约；可选 host-managed scratchpad 是另一种资源，不能说所有 HBF 只有 bank buffer。
3. Core 写入以完整 4KiB 组织，受 local-address 顺序和 block 擦除约束；remap 不搬活数据，须先使相关数据失效并保证重写前不再读取。HBF 不提供活数据 GC/迁移；host 还须按 retention/read-disturb 要求安排 refresh，并处理 same-die refresh/read 冲突。
4. 不能由上述条款推导任意物理放置、可读的 buffer-residency 状态、任意抢占或免费复制。实际 address→resource 映射、可控制字段和可观测状态必须由具体产品/集成方式确认。

来源：[OCP HBF v0.7.0](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)。NAND 页供给、内部资源冲突及回收本身并非 HBF 独有；[NDSearch](https://arxiv.org/html/2312.03141v2) 已面向 NAND LUN 并行做布局和查询调度，[ZNS](https://www.usenix.org/conference/atc21/presentation/bjorling) 已重新分配 host/device 管理职责。

## 每条路线的具体场景、覆盖与基线

以下数字是场景参数示例而非测量。可以先用相同公开语料/查询构造多个规模点，实际可行性由完整索引与 workspace 字节账本决定。所有方法必须达到同一 recall/top-k、延迟约束、更新可见性及持久性契约。

### A — 按需读取精度

**具体场景。** 静态高维语料，粗码及路由能驻留 HBM，满足目标 recall 的完整精细表示不能驻留；低到中并发，查询难度不同。先检查 GPU IVF-RaBitQ 的全驻留表示是否已经达标，而不是从原始向量大小断言需要 HBF。

**直接覆盖。** [RaBitQ-SSD](https://arxiv.org/html/2610.02652v1) 已有 resident prefix、概率界筛选、外部精细码、页合并与异步读取；A 的宽泛机制直接重合。[GPU IVF-RaBitQ](https://arxiv.org/abs/2602.23999) 是压缩域融合搜索的强对照。概率界不能宣称绝对无误剪枝。

**最强兼容基线族。** (a) Split-RaBitQ 的单次精化、页合并、缓存和有界流水线，GPU/HBF 部分如需移植必须标成适配实现；(b) 更高精度的 resident codes，减少或去掉精化；(c) IVF-PQ + 最强专用 rerank。分别优化 code/cache/workspace 的 HBM 分配，不拼接互斥编码。

**可能残余。** 节省外部传输字节，却因分阶段决策产生重复 sense 或额外依赖轮次。HBF 可以使传输与 sense 的成本分离更重要，但 NAND SSD 也有此问题。

**必须击败的简单办法。** 一次读完该页并放入等预算软件 cache；已知请求按页合并；增强前级精度后一次精化。若都不输，停止把 progressive refinement 当成新机制。可能实现于 codec/layout/runtime，无须预设 FTL。

### B — 较粗筛选与规则扫描

**具体场景。** 外存分区中的压缩向量，批量可从单 query 到几十/数百，但受同一在线到达和 p99 预算约束；广泛匹配查询产生大量候选。比较减少搜索决策与增加规则扫描之间的权衡。

**直接覆盖。** [SPANN](https://www.microsoft.com/en-us/research/publication/spann-highly-efficient-billion-scale-approximate-nearest-neighbor-search/) 已做均衡 posting lists 与查询剪枝；[RUMMY](https://www.usenix.org/conference/nsdi24/presentation/zhang-zili-pipelining) 已做共享分区传输、GPU 计算组织和重排流水线。更规则地多算一些，不是新原则。

**最强兼容基线族。** 独立调优 IVF-PQ、GPU IVF-RaBitQ、SPANN 风格分区供给；各自加入适用的 fused selection、专用 distance kernel、异步供给及受延迟约束的 batching。图算法作为独立对照。RUMMY 原始 host-DRAM 路径不能免费变成 HBF 实测。

**可能残余。** 调优后的最优点随真实供给成本变化而反转：多读一些可减少稀疏 gather、控制轮次和 GPU 不规则工作。它首先是 HBF 相关的算法/硬件权衡，不是独有矛盾。

**判别。** 同质量闭环搜索，计入 routing、decode、top-k、padding、额外配对、读取及排队。只有 link bandwidth 增大而 sense 供给不变时是否仍反转？若普通 tuned IVF 已在性能前沿，保留解释结果，不把其换名为新索引。

### C — 围绕搜索推进组织数据

**具体场景。** 冷尾部图搜索、低并发、下一步依赖当前邻接与邻居估计；resident codes/topology 受限，复制容量有明确上限。

**直接覆盖。** [AiSAQ](https://arxiv.org/html/2404.06004v2) 已把邻居 PQ 信息放入存储节点记录；[DiskANN++](https://arxiv.org/abs/2310.00402)、[Starling](https://arxiv.org/abs/2401.02116) 已做图布局和 page/block search；[PipeANN](https://www.usenix.org/conference/osdi25/presentation/guo) 已调整 compute/I/O 跨步关系。近期 [HyperPage](https://arxiv.org/abs/2611.16149) 也覆盖利用已完成 traversal 日志学习页布局；它的固定 traversal 前提不能直接推广到依赖 page-mates 扩展的算法。

**最强兼容基线族。** AiSAQ 式邻居码记录；Starling/DiskANN++ 及各自合法 search；PipeANN 式跨步流水线。每个分支都可比较热节点 cache、普通条带化和无副本布局；训练布局必须测试未参与训练的 query。不能假设三种图算法拼起来仍保持原语义。

**可能残余。** 放在一起减少关键路径轮次，却让独立读集中到少数资源；散开增加并行性，却增加读取或依赖。NDSearch 已有物理/LUN 感知布局与调度，因此“bank-aware”本身也不新。

**判别。** 真实闭环搜索中，对比依赖轮次、bank 排队和 useful bytes；与简单 page packing + striping、额外 HBM cache 作等预算比较。若只有单 query 赢、高并发被普通并行掩盖，应明确适用边界。首先属于索引/布局问题。

### D — 调度已经就绪的工作

**具体场景。** 突发到达的多个查询；有些共享页、有些完全无复用；GPU 正在筛选/重排，外存请求持续生成。请求只能在真实依赖满足之后发出。

**直接覆盖。** RUMMY 覆盖分区复用和供给/计算重排；[FusionANNS](https://arxiv.org/abs/2409.16576) 覆盖协同过滤和 I/O 去重；PipeANN 覆盖图搜索流水线；NDSearch 已在定制近数据架构中按 LUN 合并跨 query 工作与推测搜索。官方 [CAGRA](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra) persistent search 也是 launch 管理对照，但其 resident 算法不能直接当外存 kernel。

**最强兼容基线族。** 所选索引的原生流水线 + 按 query/byte 的在途上限 + 同版本请求合并 + deadline-aware batching + 等预算多槽缓冲；再比较普通 bank-aware/age-aware 调度（只用双方同样可见的信息）。独立比较 page drain + software cache。NDSearch 是架构先例，不能免费借用其近数据计算面积。

**可能残余。** GPU 结果产生后续 sector 请求的时间，与 bank buffer 驻留/严格顺序相冲突；单纯请求数或字节数不能描述内部服务量。尚未证明普通 drain/cache/调度不能吸收。

**判别。** 先固定依赖 DAG 和输出隔离执行机制，再做在线闭环；计入批等待、吞吐、p99、无效预取、队列占用。若只赢强制串行或默认并发，退回工程优化。自然位置是 runtime。

### E — 稳定主体与增量区

**具体场景。** 大主体加连续插入/删除，更新有明确可见性时限；HBM delta 与空闲 flash reserve 有硬上限；运行多个 merge/cleaning 周期。

**直接覆盖。** FreshDiskANN 的主体/增量与合并、SPFresh 的局部分区维护、ZNS/FDP 的生命周期放置都构成强先例。它们是不同路线或不同层次，不可宣称已经有一个通吃实现。

**最强兼容基线族。** FreshDiskANN 式增量合并 + 生命周期分区 + paced maintenance + 安全版本回收；另以 SPFresh、OdinANN/LSM-Vec 作独立算法对照。HBF 上给每种算法同样合法的 append/cleaning substrate；SSD 部署再独立比较 ZNS/FDP 可行配置。

**可能残余。** 为索引局部性进行一次搬移，随后因物理回收再搬一次；同时共同访问的数据不一定共同失效。HBF 将活数据搬移责任暴露给 host，可能便于联合管理，但这并非新的物理现象。

**判别。** 普通 lifetime-aware allocator + 增量合并已经消除多少重复搬运？比较完整寿命内读取、写入、回收、查询尾延迟与新鲜度，不能将工作推迟到窗口外。若标准组合足够，必要的 HBF 适配不等于研究贡献。

### F — 稳定 ID 与细粒度逻辑更新

**具体场景。** 邻接变化频繁但向量内容稳定；大小不同的对象混合，读者并发，删除和更新确认语义明确。先确认全量 mapping 元数据可容纳。

**直接覆盖。** [OdinANN](https://www.usenix.org/system/files/fast26-guo.pdf) 已有 ID→位置映射、out-of-place records、空槽与记录并发；[LSM-Vec v3](https://arxiv.org/html/2505.17152v3) 已将 graph LSM 与 vector pages 分离并维护局部性。稳定 ID/间接映射不是新机制。

**最强兼容基线族。** OdinANN 式逻辑维护 + 合法 HBF append/cleaner；独立比较 LSM-Vec 图/向量分离；按相同 reserve、元数据、更新可见性与持久性计费。OdinANN 默认双倍逻辑空间不能直接放进仅有 20% reserve 的场景，必须重调或明确该配置不可行。其逻辑空槽复用不能直接等价为 HBF 物理覆写；logical GC-free 也不是 NAND GC-free。不要给新方法较弱一致性，或反向给基线强加全图原子快照。

**可能残余。** 细更新、合法成页写入、搜索局部性及有限清理预算互相冲突。先检验普通两层映射/append allocator 是否足够，再考虑联合分配。

**判别。** 多轮更新后，记录读放大、局部性衰退、映射开销、copy/erase 开销和 evolving recall。若标准 graph/vector split + segment cleaner 可解，停止宣称需要新 FTL。

### G — 稳定布局与多租户隔离

**具体场景。** 至少包含小请求低延迟租户、大扫描租户、偏斜图搜索租户、后台更新者；各自 recall、p99、最低服务和维护进度明确。

**直接覆盖。** [mClock](https://www.usenix.org/conference/osdi10/mclock-handling-throughput-variability-hypervisor-io-scheduling) 的 reservation/limit/share，[FLIN](https://people.inf.ethz.ch/~omutlu/pub/FLIN-fair-and-high-performance-NVMe-SSD-scheduling_isca18.pdf) 的内部干扰调度，以及 [FlashBlox](https://www.usenix.org/conference/fast17/technical-sessions/presentation/huang) 的隔离/磨损权衡，都否定“隔离资源即新机制”。

**最强兼容基线族。** cost-aware 公平准入 + cache quota/borrowing + maintenance tokens + GPU 时间及 buffer 限额；另外比较实际可实现的静态资源分区。固定布局下不能免费换布局以获得物理隔离；固件算法仅在双方都有该控制权时作可执行基线。

**可能残余。** 相同外部 bytes 对应不同 sense/GPU 服务量，且一个阶段的调度影响另一阶段的驻留。应对比 calibrated per-resource credits，不能只赢最弱 byte fairness。

**判别。** 比较相同请求负载、拒绝率、质量和维护进度下的全部租户 SLO。若没有可观测内部状态，不能承诺 bank 级硬隔离或抢占。这首先是服务 runtime 问题。

### H — 可撤销的临时副本

**具体场景。** 热集超过剩余 HBM cache、持续足够久且实际压在少数服务资源；其他资源有空闲；容量 reserve 与 copy/update 预算有限，热点会迁移。

**直接覆盖。** [MOST](https://www.usenix.org/conference/fast26/presentation/tu) 已动态镜像少量热数据并结合分层进行负载均衡；这覆盖“复制优于反复迁移”的宽泛主旨，但不意味着已解决 HBF 内部 bank 放置。

**最强兼容基线族。** 无复制 + 调度、固定条带化、等容量静态副本、普通动态热镜像 + 可用副本路由、迁移、等 HBM 的 adaptive cache。额外 HBF 容量不能免费换 HBM；必须固定资源向量或公开成本曲线。计入检测、复制、同步、refresh、读者退出和物理回收全过程。

**可能残余。** 只有能把副本放到真正独立的瓶颈资源，且全生命周期净收益为正，HBF 映射约束才有意义。跨 bank 的同一共享通道仍可能是瓶颈。

**判别。** 扫热集大小与寿命，比较总收益和对冷租户的干扰。单热页可完全 cache、striping 已均衡、无法选独立位置或热点先消失，都会消除所提残余。优先考虑 allocator/routing；无须先改 controller。

## 暂保留的三个问题族，而非选定设计

1. **A/D：追加信息的时机与 page 驻留的生命周期。** 先挑战 full-page drain、普通 cache、单次精化、原生流水线。没有残余就不设计 buffer lease。
2. **B/C：少读取、少依赖与多并行是否给出不同最优点。** 先挑战 tuned IVF、AiSAQ、page search、PipeANN 和合法物理映射；允许结果是适用边界，而非新 controller。
3. **E/F/H/G：索引维护/热点适应/隔离与物理维护是否重复工作。** 普通 ZNS/FDP 风格放置、动态镜像、公平调度是起点；不把所有机制混成一篇系统。

这些问题族对应不同时间尺度与工作负载。是否继续哪条应由完整反例及兼容基线决定，不能按 reviewer 票数或“更像 FTL”决定。

## 交叉审核与证据文件

- [统一中立任务](BRIEF.md)
- [Prior-art 首轮审核](REVIEW_PRIOR_ART.md)
- [Hardware 首轮审核](REVIEW_HARDWARE.md)
- [Baseline 首轮审核](REVIEW_BASELINES.md)
- [比较契约](COMPARISON_CONTRACT.md)
- [一手来源索引](SOURCES.md)

第二轮报告：[prior-art 交叉审核](CROSS_PRIOR_ART.md)、[baseline 交叉审核](CROSS_BASELINES.md)、[hardware 交叉审核](CROSS_HARDWARE.md)。

具体裁决：

- A 补齐 literal RaBitQ-SSD，保留其原生精细码重排；不能为了方便对照强迫基线读取 raw vectors。
- C 补齐 AiSAQ、PipeANN；D 补齐 NDSearch 的架构先例，但不给软件基线免费近数据硬件。组合可行性仍需实现审计。
- F 补齐 LSM-Vec v3；OdinANN logical/physical GC、默认 spare capacity 与一致性契约分别计费。
- H 补齐 MOST-style 动态镜像，明确其不等于现成的 intra-HBF bank placement。
- A/D 的完整页 drain + 等预算 software cache 成为必须挑战的基线。
- 规范表述只支持接口义务，所有性能放大和新冲突仍为假设。64B 请求、冷页与 sense 分别计数；remap 不是活数据搬迁。

没有按票数选择胜者。对“特有性”的措辞采用更保守的解释：generic tension with conditional HBF interface adaptation；只有将来同配置、等预算、闭环的反例才能进一步升级判断。未执行的新组合、假设性反例、需要新增硬件的扩展和现实设备测量必须继续分别标注。
