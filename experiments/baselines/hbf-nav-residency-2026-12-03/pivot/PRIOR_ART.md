# 压缩导航工作集：已有能力与最小残余

2026-12-03，核验公开原论文/作者实现。这里只建立 prior-art 和实验边界，不宣称 HBF 性能或新机制成立。

| 工作 | 本轮必须承认的已有能力 |
|---|---|
| [DiskANN](https://papers.nips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf) | PQ 常驻；按查询频率或入口 BFS 层缓存图节点。 |
| [Starling](https://arxiv.org/html/2401.02116v2) | 内存 sampled navigation graph、局部性重排、块搜索。 |
| [HM-ANN](https://www.microsoft.com/en-us/research/uploads/prod/2020/11/NeurIPS20_HM_ANN_camera_ready.pdf) | 高度节点提升到快内存层；快/慢内存分层导航；迁移与查询状态占用预算。 |
| [BANG](https://arxiv.org/html/2401.11324v4) | GPU PQ、主机完整图、GPU 距离计算与跨层取图协作。 |
| [GustANN](https://minhui-xie.github.io/papers/sigmod26-GustANN.pdf) | GPU PQ 和 pivot graph；外存向量/邻接；入口分散缓解存储负载不均；跨 mini-batch 流水线。 |
| [LAANN](https://arxiv.org/html/2606.02784v1) | 页质心轻量图、近似距离填充候选池、先扩展缓存候选再发 I/O、等待时优先完成影响后续 I/O 的工作。 |
| [GoVector](https://arxiv.org/html/2508.15694v1) | 静态入口/频繁邻居缓存结合第二阶段动态局部性缓存。 |
| [OctopusANN](https://arxiv.org/html/2602.21514v1) | 组合 MemGraph、PageShuffle+PageSearch、DynamicWidth。 |
| [Graph-Abstraction ANNS](https://arxiv.org/html/2512.22838v3) | 内存图抽象承担逻辑跨分区连接；查询热度、簇优先级与调度。注意与旧 GPU GANNS 同名。 |
| [CAGRA-Q](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra) | GPU 常驻压缩导航，原向量可置于 host；若整个压缩索引能在预算内驻留，必须允许它正常竞争。 |

“压缩码＋小图＋热邻接”及其简单组合没有新的机制。GustANN 是原生 GPU 对照；LAANN 是 cache-first/look-ahead 机制对照；HM-ANN 已覆盖结构感知的快内存导航分配。上述方法组合兼容，不能强迫三者互斥来构造收益。

## 单链反例约束

如果每条查询是固定单链，cache hit 不改变搜索路径，每次 miss 具有相同成本，则平均 miss 数为 `sum_v frequency(v)*(1-cached(v))`。等长邻接的最优静态缓存就是频率排序。“关键邻接”在此情景没有另一个优化自由度，必须作为负控。

只有 batch straggler/barrier、bank 队列、多个 frontier，或连续 hit 的计算/控制合并，使目标不再可加时，依赖感知选择才可能不同。即使如此，它首先是一般的成本感知缓存实例，不自动构成 HBF novelty。

可测试的非 oracle 代理为：从训练查询真实路径构造固定 batch，优化 `sum_batch max_query uncached_hops(query)`；从频率缓存开始，对当前最长路径加权重排，逐轮测量完整训练目标，保留含初始频率解的最好配置。训练/校准/test 必须分离；训练中测试多个 batch 顺序，测试用未见查询和未见组合。它只能称 batch-tail proxy，不能称真实 HBF criticality，也不能把训练 trace 固定路径结果替代 closed-loop endpoint。

关键对照还包括同字节的 frequency-adjacency、BFS/degree-adjacency。若只对比 260B 邻接缓存与 4KiB 完整页缓存，收益可能全部来自缓存粒度，不来自关键性选择。Pivot+cache 组合应在其实际 pivot 训练路径上重训排名，不能沿用单入口路径故意削弱组合。

最低可接受结果是：在强组合、匹配召回/内存与未见查询上，按频率配置减少更多读取，但另一配置稳定减少实际依赖和完整请求延迟；且这种变化不能由免费导航数据、未计入的 GPU/CPU workspace、延迟重排或较低召回解释。目前没有这样的已验证结果。
