# HBF 能改变哪种向量检索决策

T001，2026-12-16 UTC。阅读原论文、规范、已有实验与本地上游代码后的研究判断。下文 F030–F039 为文献或明确注明的推导。数字沿用历史 30M 对照，未把论文在其他设备上的 QPS 换算成本机性能。

**当前最值得验证的是同样的逻辑召回，在什么并发、传输和容量条件下，直接读完整列表比先过滤再取少量原向量更快。** 既有工作已覆盖 HBF 加速近存重排、不同检索路径在 HBF 上的带宽利用率、按查询调探测深度和 GPU 端融合排序。我们可以进一步追问，当列表成员允许重复、完整向量只能有一份时，系统如何根据可同时发出的页和 GPU 处理成本，为同一组候选选择物理读法。后一问题仍属研究假设。

## 已有工作与直接重叠

| 证据 | 原文机制 | 对本项目的约束 |
|---|---|---|
| F030，硬件边界 | OCP v0.7.0 §4.1–4.2 表 2–4 给出 16 个主机通道、32 GT/s、每通道 8 B 和 75% 接口效率，最高档为 3,072 GB/s。宿主读可按 64 B 的倍数请求，NAND 页为 4 KiB。 | 分开报告主机有用字节、传输页和 sense。20 µs、1,250 等效读单元/通道、全局 QD 20,000 取自用户场景。接口峰值无法单独决定介质时延和可用队深。[OCP 规范，第 15–16 页](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=15) |
| F031，HBF 与排序 | HAVEN §3.1–3.2、§4.1 将 IVF-PQ 粗检放在 GPU 路径，把精确距离和排序下推至 HBF 附近，对 NAND 和计算单元建模。 | 原始向量放在 HBF 做 rerank 已有直接先例。本文的 GPU 精排需要支付 HBF→GPU 返回流量，近存精排基准要另算内部带宽和逻辑预算。[HAVEN](https://arxiv.org/html/2603.01175v1#S3.SS1) |
| F032，直接竞品 | Ko 等在 RETRIEVE 2026 §IV.C、§V.A–B 图 5–7 比较 ENNS、IVF、IVFPQ 和 HNSW，依赖阶段与页利用率共同决定吞吐。表 II 采用 16×4×16 个 bank，约 2.72 µs 由 SG2 满载带宽反推。 | 仅指出图跨轮依赖、列表连续读更易并行，或改变读延迟与 bank 数，已有先例。可以检验有限 QD、两级冷长码、SPANN 重叠列表与 GPU 实测开销如何共同改变排位。两种模型的绝对 QPS 不能互用。[论文](https://research.ece.cornell.edu/retrieve/camera-ready/retrieve26-final50.pdf#page=4) · [会议记录](https://research.ece.cornell.edu/retrieve/) |
| F033，CPU＋SSD 图 | DiskANN §3.1–3.4 用内存 PQ 导航、盘上向量邻接、并行束搜索和缓存。Starling §4.1、§5.1–5.2 让同页邻居参与搜索，在目标点确定后把下次 I/O 与余下距离计算重叠。 | BANG 每轮一个父节点是本次实现约束。外存图可调并行宽度、缓存及页内扩展，不能据其单点排名推断图路线的上限。[DiskANN](https://proceedings.neurips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf#page=6) · [Starling](https://arxiv.org/html/2401.02116v1#S5.SS1) |
| F034，CPU＋SSD 列表 | SPANN §3.2.1–3.2.3 限制列表长度，增补边界副本，并按到最近头的距离比裁剪。最近头距离相近时，实际读量更接近上限。 | 比较应保留原生距离比裁剪。硬上限 35 并不保证实际每查询都取 35 个列表，页数按批内地址并集算。单副本方案需仍能召回分配到多个头的对象。[SPANN](https://papers.nips.cc/paper_files/paper/2021/file/299dc35e747eb77177d9cea10a802da2-Paper.pdf#page=4) |
| F035，GPU＋主存 | BANG §4.3、§4.6 以 GPU PQ 配合主机图，先确定候选节点并与排序重叠。RUMMY §4.1–4.4 对批内相同簇合并传输，平衡簇并重排传输和计算。 | 图要保留原有重叠，不能简单将轮数乘以 sense 当作暴露等待。多批并发时，整列表读取至少要比对共享传输、双缓冲及批次重排。[BANG](https://arxiv.org/html/2401.11324v1#S4.SS6) · [RUMMY](https://www.usenix.org/system/files/nsdi24-zhang-zili-pipelining.pdf#page=6) |
| F036，GPU＋SSD | FusionANNS 正式版 §3.2–3.4、算法 1 做分层过滤、结果稳定性控制精排及去重。FlashANNS §3.1–3.3 放松图依赖、支持 warp 级异步 I/O 并匹配图度。GustANN §4.3–4.4、§5.1 以 CPU 辅助搬运和 GPU 常驻入口图减轻多 SSD 失衡，主实验用多并发微批。 | 应将反馈导致的串行轮数、搬运和计算开销都计入。B=4、W=1 的比较无法覆盖多微批并发、GPU 直发请求等收益。[FusionANNS](https://www.usenix.org/system/files/fast25-tian-bing.pdf#page=7) · [FlashANNS](https://arxiv.org/html/2507.10070v1#S3.SS1) · [GustANN](https://minhui-xie.github.io/papers/sigmod26-GustANN.pdf#page=13) |
| F037，按查询分配预算 | Li 等 §4.1 用查询、索引、搜索中的特征预测工作量。Quake §5 算法 1 先扫描首分区，再用当前第 k 名半径更新分区概率。LIRA §3.2–3.3 用查询和质心距离学习分区概率与冗余。 | 可在发页前估计收益，也可读完部分页再反馈。后一做法须付额外依赖轮次。E002 仅用发页前可见信号，检查能否在维持质量时削减真实物理页。[Learned Adaptive Early Termination](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/mod0246-liA.pdf#page=6) · [Quake](https://www.usenix.org/system/files/osdi25-mohoney.pdf#page=8) · [LIRA](https://zheng-kai.com/paper/2025_www_zeng.pdf#page=4) |
| F038，GPU 距离与选择 | Faiss §4.2、§5.1 的 WarpSelect 用寄存器维护候选并可与距离计算结合。GPU-native IVF–RaBitQ §3.3.3–3.4.3 对探测任务重排，并把单比特估值、筛选、长码估值和簇内选择融合。 | E003 中 warp 内归并、减少主机往返及内核启动是实现优化。HBF 贡献需要真实页流量或发页时序改变，另与匹配计算路径的对照比较。[Faiss](https://arxiv.org/pdf/1702.08734#page=5) · [GPU-Native IVF–RaBitQ](https://arxiv.org/html/2602.23999v1#S3.SS3) · [cuVS 26.08 发布说明](https://github.com/NVIDIA/cuvs/discussions/2525) |
| F039，复制与独立布局 | DecoupleVS §3.1 以图为对象拆分精确向量和辅助索引，讨论失去共置的 I/O 代价。Recast §3–4 在内存存 IVF 压缩码，按列表位置定位盘上精确记录，按候选不确定性决定精排。 | 仅把向量和索引拆开、调整精排规模已有先例。E004 应测多归属 SPANN 的逻辑副本如何共享一份完整向量，并计入 ID、页表、地址生成、读放大和 GPU gather。两篇均按预印本解读。[DecoupleVS](https://arxiv.org/html/2604.09173v1#S3.SS1) · [Recast](https://arxiv.org/html/2611.02765v1#S3.SS1) |

## 代码与复现差距

本地上游源码为可核验的版本点。构建环境、原作者在原设备上报告的数字和本项目迁移版的服务时间分别保留。源码检查为只读，没有下载或执行上游安装脚本。

| 版本与许可 | 实际检查位置 | 迁移边界 |
|---|---|---|
| [SPTAG 6529a77](https://github.com/microsoft/SPTAG/tree/6529a77c3875d325d55e6812f57ab5dd6116e49a)，MIT | `AnnService/inc/Core/SPANN/ExtraFullGraphSearcher.h` 349、372 行分配和选择，`AnnService/src/Core/SPANN/SPANNIndex.cpp` 162–166 行的距离裁剪。工作区只有 BKTree.h、ConcurrentSet.h 补 mutex、DiskIO.h 补 cstdint 三项头文件变动，diff SHA-256 为 `764bec21427cfec879fe6f5b5dc05d587a8f2f7afac55c969615585e2ab8b758`。 | 本地头图按 1M 分层样本选头，30M 全库分配。cuVS 走图和 GPU 原向量打分替代原 CPU 路径。截断并未从真值移除丢失 ID。[方法](../../experiments/laion-ivf-rabitq/tier-frontier/30m-method.md) |
| [BANG c0ac04c](https://github.com/karthik86248/BANG-Billion-Scale-ANN/tree/c0ac04c4596a4a189c96173b881596ad00193cbe/BANG_Base)，BANG_Base 为 Apache-2.0 | `BANG_Base/bang_search.cu` 776–781 行只允许一个父节点，917 行为 compute_parent2。上游工作区干净。 | 本地采用 ACE/CAGRA 图，FP16 节点与邻接表同页。需单独验证宽度、入口、原图替换和 GPU 控制开销。[图路径](../../experiments/laion-ivf-rabitq/tier-frontier/graph30/README.md) |
| [RUMMY accf7f8](https://github.com/pkusys/Rummy/tree/accf7f81996d67460654a7493183af952dc3ff28/faiss/pipe)，MIT | `faiss/pipe/PipeScheduler.cu`，`eval/overall_no_pipeline.cu` 与 `eval/overall_per_cluster_pipeline.cu`。上游工作区干净。 | 本地仅移植批内共享、连续簇和双缓冲；多批缓存、均衡和完整调度仍为差距。[适配器](../../experiments/laion-ivf-rabitq/tier-frontier/rummy_frontier.py) |
| [libcuvs-cu12 26.8.1](https://docs.nvidia.com/cuvs/api-reference/cpp-api-neighbors-ivf-rabitq)，包内 Apache-2.0 | 本机 C++ 头文件 `libcuvs/include/cuvs/neighbors/ivf_rabitq.hpp` SHA-256 为 `05288b6e715e49951ffff3a88f62ccc2d4fa26e2843c531424c8d875f72a3576`。包版本、头文件哈希可核验，未将其映射到未知源码提交。 | IVF 使用本地冷长码、INT8 DP4A 适配。SPANN 的 CAGRA 头图使用另一套 26.06 库。[IVF 路径](../../experiments/laion-ivf-rabitq/tier-frontier/ivf_method.md) |

## 能证伪的路线

1. **固定逻辑读集，改变介质可并发度。** E001 保留同样的实际地址和 GPU 阶段时间，分别扫 QD 和带宽。若全域排序都不变，则在该工作点否定 H001。理想满速所需独立在途页至少约为 3,072×10⁹ × 20×10⁻⁶ ÷ 4,096 = 15,000 页，忽略返回排队、同 bank 冲突与软件开销。历史 SPANN 35 个列表每批约 39,621 页可一次发布。IVF 两个依赖阶段各约 1,603 和 1,024 页，BANG 平均每轮约 3.7 个新页。单看每轮是否有足够地址只能判断峰值能否触及，不能预测总吞吐。计算基于 F030 和[原始对照](../../experiments/laion-ivf-rabitq/tier-frontier/figure/30m-at95.csv)、[阶段统计](../../experiments/laion-ivf-rabitq/tier-frontier/figure/30m-ivf-stage-audit.csv)。
2. **维持一轮发布，按物理页的边际收益分配预算。** E002 用独立 256 查询拟合，在固定 GPU 头排序上与相同距离裁剪的最省页达标前缀比较。若 Recall@10 低于 95% 或批内去重后节省不足 10%，则主策略未达目标。需披露精确头校准与近似头执行的差距。省页仅是机会量，须计入策略计算和真实发页次序再判断 QPS。后续与 Quake 式反馈比较时把二次发布列作独立代价。
3. **固定实际候选与地址，分离 GPU 工作和软件控制。** E003 按批次配对旧实现、warp 归并、主机小排序及组合。每个改动的门槛为精确有序 Top-10 相同且合并端到端 QPS 提升至少 10%。历史 SPANN 35 档等待占 0.141925 / 1.716817 ≈ 8.27%，在其余时长固定的加性模型中，即使消除全部 HBF 等待也只到 1.09 倍。该上界只适用相同读集及计算，不约束换布局和换索引。[阶段计时](../../experiments/laion-ivf-rabitq/tier-frontier/figure/30m-at95.csv)
4. **用并行度换容量。** E004 在相同多归属列表和相同召回下，按页重新归并单份原向量，比较容量、额外页、额外聚合与重排开销。若容量超出原始的 1.05 倍或固定计算成本时吞吐低于原布局 90%，该布局即未达到目标。即使模型过线，真实 GPU gather 也必须在剩余时间预算内才有系统收益。可进一步比较针对热门页的有限复制与等容量随机复制。

## 研究判断

最强的竞争解释是 GPU 软件实现差异。原来的 SPANN 与 IVF 的吞吐差距大部分落在 GPU 和控制时间，HBF 还使读量差十余倍的两种方案产生接近的介质等待。G2 可把“容量允许的复制率、实际同时就绪页数和 GPU 打分能力如何一起决定布局”设为待核验问题。要论证 HBF 专有收益，需要同一数据、同一 GPU 计算路径、同一召回下对比有实测服务曲线的 DRAM 和 NVMe，以及受设备几何约束的 HBF 情景。把模拟器带宽直接改成 PCIe 规格只能做敏感性分析。文献覆盖以公开可核实的工作为限，未对所有专利或未公开系统做排除证明。
