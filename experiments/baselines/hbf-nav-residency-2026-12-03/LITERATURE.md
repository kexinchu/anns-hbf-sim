# 压缩导航工作集：多 agent 文献审查

2026-12-03。结论：这是值得测量的显存分配问题，尚不是已证实的新机制。三位 agent 分别审查已有工作、实验协议/native代码、远程资产，互相交叉指出预算、终局精化与训练路径公平性问题。

| 已有工作 | 已覆盖能力 | 本轮必须保留的对照 |
|---|---|---|
| [DiskANN](https://papers.nips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf) | 内存PQ，查询频率或入口BFS节点缓存 | 热度、入口及结构扩展缓存 |
| [Starling](https://arxiv.org/html/2401.02116v2) | 内存导航图、块重排和块搜索 | 小导航图与剩余缓存组合 |
| [HM-ANN](https://www.microsoft.com/en-us/research/uploads/prod/2020/11/NeurIPS20_HM_ANN_camera_ready.pdf) | 异构内存分层，高度节点提升 | 不能把关键导航数据进入快内存当作新意 |
| [BANG](https://arxiv.org/html/2401.11324v4) | GPU PQ与容量层完整图协作 | 成熟GPU图控制与供数路径 |
| [GustANN](https://minhui-xie.github.io/papers/sigmod26-GustANN.pdf) | GPU PQ和pivot graph，外存完整向量/邻接，跨批流水线 | 本轮直接复用作者GPU引擎与pivot入口 |
| [LAANN](https://arxiv.org/html/2606.02784v1) | 轻量内存图，缓存节点优先、look-ahead与I/O计算流水线 | cache-first/look-ahead不能被重新命名成novelty |
| [GoVector](https://arxiv.org/html/2508.15694v1) | 静态入口/频繁邻居与动态局部性缓存 | 不能只击败缺少动态插入的静态页cache |
| [OctopusANN](https://arxiv.org/html/2602.21514v1) | MemGraph、PageShuffle/PageSearch和DynamicWidth组合 | 单一组件胜出不等于最强组合胜出 |
| [CAGRA](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra) | 完整压缩GPU导航，可配合host原向量 | 更低码精度、预算内全导航驻留必须允许获胜 |

## 目前唯一具体残余候选

固定单链路径、同尺寸邻接、统一miss成本时，期望缺页数是各节点访问频率乘以未缓存指示之和。给定缓存条数，按频率选择已最优；所谓“依赖关键度”在这里没有额外优化自由度。

只有出现非可加成本——batch尾部、bank争用、多个frontier、连续cache-hit在GPU内推进——关键度才可能与频率不同。候选反例必须来自真实未见query：等字节缓存A读取更少却完成更晚，缓存B读取稍多但缩短完成路径。训练代理的改善、命中率、手工DAG都不足以支持这一结论。

本轮试验训练代理是固定128-query组中最大uncached-hop的总和，保留频率初始化、每轮重评整个集合、仅选择训练更优集合。它不包含真实bank/launch/运行时，只是generic batch-tail cache heuristic，不是HBF oracle或新算法贡献。还需不同未见query分组与频率平局规则控制，防止训练尾部过拟合。

## 实现与证据边界

- 原生Gust pivot实现仅选择一个初始入口：kernel当前固定L4/R28，不是持续小图导航或LAANN完整候选池seeding。文件按作者R32构建，但kernel只看前28条边。
- 原native源码cache命中仍返回host。compact-adj减少外层数据供给，不自动消除GPU/host控制轮；logical expansions、外部依赖波次、host handoff必须分列。
- 三种显存分配均允许deferred raw refinement，不能强迫基线每展开一个节点就读/计算原向量。此前同图实验已证明该引擎的精确距离不驱动PQ frontier。
- 当前新增overlay的页cache是静态训练cache；动态LRU、保留刚读到的重排候选、cache-first多步GPU推进仍未完成。出现小幅提升时，必须补齐这些兼容强能力再谈机制。
- pivot改变实际训练路径，应重训其cache或保留该公平性缺口；不能用单入口排名人为削弱pivot组合。
- 不以旧Text2Image、LAION、CPU逻辑搜索或不同图/metric的数字拼成跨方案性能结果。
