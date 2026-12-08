# B/C 原生闭环比较：已准备的基线与当前执行边界

2026-11-23。**原生实现、共同数据、索引和功能核验已准备；正式同质量/同预算 NVMe 吞吐比较尚未完成。当前不能据此判断存在显著残余，或判定方向没有空间。** cloudsys01 索引传输被自动审批拒绝，具体目的地授权问题已提交用户；没有绕过这次拒绝。

## 当前已经执行的工作

三条独立分支实际克隆、编译和运行原生代码，不是用论文数字或冻结 demand replay 代替闭环搜索。

| 分支 | 可执行基线与控制 | 已完成的功能证据 |
|---|---|---|
| AiSAQ | 当前官方实现；同一 Vamana 图的 full-inline、compact inline0、auto/rearranged 三种布局；resident PQ、static/dynamic PQ cache 和 node cache 作为合法预算选项 | 32 查询×3布局；control/metrics 输出 IDs 和距离完全一致，所有输出距离通过原始向量 FP64 直接计算核验；请求字节与分阶段事件匹配 |
| Page search | 官方 Starling；论文 artifact 中的 C5/OctopusANN = memory navigation＋page shuffle＋page search＋dynamic width；同一主图、PQ、partition 和初始导航图 | Starling/C5 各32查询；全部640个输出距离经FP64重算一致，原生与采样版本结果一致；实际读偏移、I/O批次、事件时间顺序核验通过；另建10%/25%导航图供预算调优 |
| PipeANN | 当前官方实现，保留 OSDI 历史版本身份；同框架 beam/pipe，动态 beam 对照；更大导航图、兼容量化码和 SQPOLL/非 SQPOLL 控制 | 实际32查询通过原生搜索、输出/请求完成核验；补充 CPU 轮询线程约束和逐请求因果事件，保留独立计时及详细追踪版本 |

原始构建、索引和功能检查在 cloudsys02 上执行；其根文件系统是 ST4000NM0115 机械盘。**该主机的搜索耗时不作为 SSD/HBF 性能证据。** 两台服务器的 CPU 均为 Xeon Gold6338；正式对照目标是 cloudsys01 的 SOLIDIGM SSDPFKNU010TZ NVMe，独立目录已准备，当前没有部署索引或开始正式比较。

具体原生版本、构建命令、patch 和功能日志见各分支 `STATUS.md`、`READY_RUN.md` 和审计工件。当前版本改动分清算法控制、驱动测量和错误检测；不声称所有改动都只是无开销计数。

## 同数据与同质量契约

共同语料 SIFT1M float32/128维，完整 payload hash 与此前 HDF5/真实 HNSW trace 所用语料一致。测试是相同1,024条原始 query；调参256条、缓存训练512条与测试互不相交。它们是已经使用过的研究数据，不声称新的未见 holdout。完整1M语料上的精确 top100 ground truth 已重新计算；metric 为 squared L2，明确 distance/ID tie-breaking。

[DATA_MANIFEST.json](DATA_MANIFEST.json) 固定输入、split、truth 和脚本哈希；[prepare_common_data.py](prepare_common_data.py) 可以复现。测试 recall 门槛为0.95和0.99，必须保留实际 recall；达不到测试门槛的调参结果不得悄悄使用测试数据重新选择。

初始共同主图构建参数 R64、Lbuild128、PQ32。原生导航、编码、cache 和动态执行选项可在同资源上比较；不能因初始设置相同就把默认值称为最强配置。更换布局/编码后的闭环需求由实际搜索产生，不沿用旧 top-8 demand trace。

## 已修正的比较陷阱

1. AiSAQ 的原生 hop 计数漏掉 PQ I/O阶段，PQ 请求并非全部4KiB；改为记录实际请求长度与分离的 graph/PQ 阶段。
2. Page search 的原生 `io_us/cpu_us` 在异步路径未维护，不能把零解释成无 I/O/CPU时间。新增真实 submit、overlapped-compute、completion-wait 时间线；检查每个4KiB请求的完成长度。
3. PipeANN 的原生 hop 为零不能解释成没有依赖。独立记录请求发出、观察到完成、展开与发现关系；发现链不等于完整 ranking/control DAG，保持范围限定。
4. PipeANN SQPOLL 会使用内核轮询线程；只对用户线程 taskset、只看 GNU time 会漏算 CPU。新增仅约束本程序新建 ring 的 affinity/off 控制，正式测试必须核对轮询线程也处于共同 CPU预算。
5. 较大 cache、resident PQ、导航图、scratch、线程池、库及输出都需计入内存。外部 monitor 记录高水位 RSS、采样 RSS/PSS 和设备状态；这是实测预算可行性检查，不冒充已实施 cgroup 硬限额。
6. 各方法统一 fresh process、单 L/config、相同512条合法 warmup；不让前一个 L 的测量查询偷偷为下一个 L 预热缓存。详细 trace 与正式计时分开，先核验输出和采样开销。

统一运行与停止口径见 [COMPARISON_CONTRACT.md](COMPARISON_CONTRACT.md)。资源 monitor、分支 adapter 和 tuning grid 已保存。所有正式测量使用同一 cooperative lock，禁止并发实验相互干扰；需要记录真实成功读取、CPU/设备活动及未通过预算/质量的案例。

## 一个真实诊断结果，但还不是残余结论

32条相同查询、L100、最大beam8、1%导航图/mem_L10、cache0：Starling平均86.53125页、11.46875个非空I/O批次；C5平均81.09375页、16.40625个批次。两者 native recall@10均0.99375。该结果来自实际原生闭环，不是重排同一固定 trace。

这说明已有动态宽度组合可以让页数减少、I/O批次增加；**不证明冲突不可消除**。应当继续调 Starling 的 beam、C5 的宽度/导航/页利用率，以及其他实现的同预算配置，再以 NVMe 端到端结果比较。HDD时间被明确排除，尚无正式 QPS/p99 胜负。

## 尚待执行的具体阶段

1. 用户明确授权后，把公开 SIFT 派生索引和隔离运行依赖复制到 cloudsys01；约8GB NVMe上限，同时保留至少5GB设备空闲，不改设备设置或已有文件。
2. 先验证实际 I/O backend、O_DIRECT/完成长度、运行库、CPU轮询线程约束与共同内存预算。256/512MiB是拟比较的预算点；不可行配置直接记为不可行，不能给单个基线放宽。
3. 用调参集选择满足 recall 门槛的原生配置；测试集运行前冻结选择。依次加入与预算相符的缓存、导航和编码选项，不能以弱默认值代表整个方法。
4. 串行、重复、交错执行各方法的1/8并发真实搜索；独立核对输出，记录读字节、算法特定 I/O等待阶段、原生整个查询 batch 的 wall QPS，以及32-query详细事件。
5. 只有在同质量/预算下通过重复对照，才判断是否存在显著空间。初始实用阈值为至少10%端到端吞吐差异且超出重复运行噪声；更少字节或 top-8覆盖不足均不能单独通过。

**当前不提交新的 FTL/controller 设计，也不发布“已有方法已被击败”或“方向不存在”的判断。** 等待的是具体 NVMe 部署授权，后续还必须真正执行调优和性能测试。

## Primary sources

- [官方 AiSAQ](https://github.com/kioxia-jp/aisaq-diskann)，pinned `32881764fad3d2a56b337f17d26cbdd2dca4b554`。
- [官方 PipeANN](https://github.com/thustorage/PipeANN)，current pinned `9fc73d09a1d6536ed4b6a58654c29225293b092d`；OSDI artifact tag0.1.0单独保留。
- [官方 Starling](https://github.com/zilliztech/starling)，pinned `17dc3e8a011533a62374445f53963e951b72883a`。
- [I/O design-space paper](https://arxiv.org/html/2602.21514v2) 及其 [artifact](https://github.com/LeonLee666/IObench4DiskANN)，C5代码 pinned `5940a781c27e27cb6e1762d70c7c1a4364dc151f`。
