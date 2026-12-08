# HNSW trace 与吞吐归因独立审计（2026-11-18）

当前证据支持的结论是：**在固定 CPU-HNSW 路径、32-active、现有 GPU 服务曲线和共享 HBF 模型内，数据就绪与 GPU 合批效率的耦合比全设备平均 sense 带宽耗尽更符合观测。** 当前 PQ 预取没有净吞吐收益；银行缓存扩容和新布局也未建立显著独立收益。不能据此认定真实 GPU ANNS 已受同一瓶颈限制，更不能推出必须改 controller 或整个 HBF+ANNS 研究已经没有空间。

本审计在 cloudsys01 对原 trace 和报告重新计算；本地只保存脚本和结果。没有运行新的 GPU 性能测试、没有修改原 trace、引擎或已有报告。复核程序见 [graph_audit.py](graph_audit.py)，完整结果见 [graph_audit.json](graph_audit.json)。

## 1. 真实的部分、模型的部分

当前共享负载使用 `/home/kec23008/hbf-pq-prefetch-remote/hnsw-cheap-prefetch/confirmation527_causal.json.gz`，527 个 SIFT1M query，HNSW M=16、efSearch=64。trace 元数据记录 recall@10=0.962619、与 native FAISS 搜索答案集合一致率 1.0。本次重新计算的 SHA256 与生成元数据相等：`f34844c23e84ba0175cc13306dccef9b93d8e49e4030090b28e3a52c1d7b61ed`。

每 query 的字段包括 `demands`、`predictions`、`queue`、`queue_scores`、`parents`、`compute_counts`、`frontier_nodes`、`frontier_predictions`、`answers`、`query_id`。demands 是按原搜索 wave 划分的向量 ID；已常驻的上层向量不进入 HBF demand，但共享模型另计上层精确计算。Gorder 使用 `hnsw-layout-diagnosis/objective_long_0.npy` 直接映射 vector→page；Porder 使用 `hnsw-layout-generalization/layouts/porder4096_strict.npy // 8`。两者均采用相应训练 bank mapping。

这是真实数据、真实 CPU-HNSW 搜索决策产生的访问路径；**不是实测 GPU-HNSW 的依赖 DAG 或完整服务 trace**。GPU 耗时来自 RTX A6000 的 gather+staging+exact、PQ 等 primitive fixtures，再输入事件模型。图邻接、heap、visited 和控制逻辑仍理想化。A6000 使用 GDDR6；逻辑 HBM 预算不代表在 HBF/HBM 实机运行。

527 查询最初由未使用的剩余查询保留，且没有参与本轮负载选参；但已经在先前单查询和负载研究中反复使用。因此本次重新分析不是一次全新盲测。每个到达种子用 527 warmup 加 4 遍随机顺序的 527 measured queries，共 2,108 arrivals；不是 2,108 个独立新查询。两个到达种子能检查固定经验混合下的有限窗口变化，不能覆盖 query 分布漂移。

来源：[METHOD](../hnsw-prefetch-load-results/METHOD.md)、[GPU scope](../hnsw-prefetch-load-results/SHARED_GPU_SCOPE.md)、[trace generator](../hnsw-prefetch/build_traces.py)。

## 2. 重新计算的访问结构

下表是 527-query trace 的静态统计，不含 host cache、预取或物理 sense replay。

|指标|Gorder|Porder|含义|
|---|---:|---:|---|
|每 query 非空 demand waves|65.37|65.37|固定搜索路径的依赖暴露粒度|
|每 query 需求向量数|992.94|992.94|每向量 512 B|
|每 query wave 内去重页数之和|903.22|896.02|同一页跨 wave 再出现会重复计数|
|每 query 全程唯一页数|690.91|702.78|假设全程不驱逐时的 compulsory pages|
|需求向量字节 / wave 整页输出字节|13.74%|13.85%|允许跨 wave 重复整页输出的描述值|
|唯一向量字节 / 全程唯一页字节|17.96%|17.66%|充分保留 whole-query 页时的另一口径|
|每非空 wave 活跃 banks|13.60|13.47|总共 256 banks，单 query 就绪宽度较窄|
|全 trace 页需求 bank 最大量 / 平均量|1.083|1.089|聚合 bank 分布较均匀；不排除瞬时热点|

两种页利用率不能互换，也不能称为共享负载的实际输出利用率。实际 host-cache 命中、跨 query 合并、预取和重读会改变分母。低页利用率说明按整页传输的字节放大，但不证明它位于吞吐关键路径；选择性输出/sector cache 应在保持 sense 粒度、目录成本、缓存生命周期和预算一致后再验证。

13.6 个 bank/wave 说明单 query 自身暴露的并行性有限；多个 query 可增加就绪请求。聚合的 1.083 skew 不能证明不需要 bank 调度，也不能作为 bank imbalance 导致主要吞吐损失的证据。需要时间分辨的 ready-demand、最忙 bank、无工作 bank、等待根因和对应消融。

## 3. 已有最强普通基线到底有多强

现有基线包含 Gorder/Porder、训练 bank mapping、共享原始页缓存与 pin/LRU、跨 query 在途合并、普通候选队列预取、demand priority、有限 bank slots/channel credits/speculative window、共享 GPU 即时合批、到达入口队列、当前 wave 原始页引用和 deferred-free 内存记账。不是裸 demand-only 对手。

主模型：256 banks、2 slots/bank、16 channels、32 credits/channel、24 GB/s/channel、4 KiB 页、sense=2.72 us，最多 32 active queries，全局 speculative window=512。原始页缓存、PQ code 和 scratch 共用一个 16 MiB 增量池：普通方法 3,958 页，PQ 方法 1,907 页；两者另计共同控制/staging 13,216,000 B，总计 29,993,216 B，再加相同图、上层向量和映射。当前 wave 源页保留至融合 GPU task 完成；逻辑驱逐后的实际分配继续收费。pin 采用稳态预装，不向每 query 收取加载成本。

普通配置通过独立 256-query validation、两个到达种子选择后冻结。主 dispatch 模式中 Gorder 三个负载锚点均 pin=0、queue_k=1、window=32；Porder 在 1k 使用 pin=.5，在 16k 使用 pin=0/window=32，在 24k 使用 pin=0/window=128。并非穷尽联合参数的全局最优。

准确名称应为“**固定 trace/model 内最强已测试普通基线**”。它没有证明组合了所有兼容的压缩、筛选和 GPU 算法：PQ 在这里仅预测预取，不裁剪实际搜索；未对比真正 GPU graph 的异步实现、其他合批/多流策略、sector/record cache、以及匹配 recall 的压缩搜索与后续精确复核。512 MB 的 SIFT1M 原始向量本来可装入 A6000，当前容量池用于研究受限缓存情形，尚未确立真实超 GPU 容量部署的必要性。

来源：[METHOD](../hnsw-prefetch-load-results/METHOD.md)、[shared model source](../hnsw-prefetch-load-results/source/concurrent_analysis/scenario_simulator.py)。

## 4. 共享负载结果不支持“GPU 忙就是计算硬上限”

以下均为两个到达种子均值；已从 per-seed 原始行重新计算并与 published aggregate 逐项断言相等。

|Gorder，主 dispatch 模型|普通 16k|普通 24k|PQ 24k|
|---|---:|---:|---:|
|完成 QPS|15,920.97|23,708.36|19,016.61|
|p99 response，ms|1.538|2.828|30.067|
|GPU modeled busy fraction|100%|100%|100%|
|平均 bank sense busy|13.06%|20.36%|23.11%|
|平均 link busy|13.11%|20.44%|23.21%|
|senses/query|771.56|808.07|1,142.44|
|globally unused speculative reads/query|23.83|30.44|297.61|
|平均 exact batch|15.19|22.49|26.80|

模型中 GPU 忙率表示单服务通道有任务在执行，不是实测 SM occupancy、带宽利用率或算力利用率。不同 batch 的固定成本摊销不同；100% busy 仍可能通过更好的数据就绪获得更高吞吐。24k 当前 ordinary 的平均物理资源占用约 20%，不支持“全设备 sense 供给已耗尽”；但平均量不能排除局部热点、依赖关键路径上的 sense 延迟和短时拥塞。

模型参数令理论全页 sense 供给 `256×4096/2.72us = 385.51 GB/s`，几乎等于 link 的 `16×24=384 GB/s`。因此 bank/link 平均利用率接近主要来自相同页流量和预设参数，不能视为两种独立实测证据。

## 5. 剩余空间和 oracle 的正确解释

closed loop 固定 32-active 只用于容量辅助判断，不能和 open-loop p99 混为一谈。下表来自已有 oracle study，数值重新提取和校对。

|Gorder closed loop 条件|kQPS|对 ordinary|平均 exact batch|
|---|---:|---:|---:|
|普通预取|24.785|—|23.40|
|实际 PQ 成本|19.047|−23.15%|26.75|
|真正即时免费、重调 PQ，保留 code|24.672|−0.46%|23.29|
|原 proposal 集内 next-use oracle，保留 code|25.522|+2.97%|24.08|
|真实未来两波 oracle，保留 code|29.252|+18.02%|27.59|
|未来 oracle，回收 code|30.439|+22.81%|28.77|
|无 HBF 供给成本的辅助 replay|33.539|+35.32%|31.66|

Porder 对应的免费重调、proposal oracle、两波保留 code 和 no-HBF 改善为 −0.12%、+4.23%、+18.61%、+35.16%。布局变化没有改变主要解释。

这些结果说明：当前 PQ 提案不够准确/完整，且额外计算和错误预取损失显著；只优化评分 kernel 不会自动获得高并发净收益。即使 GPU 全忙，数据更早就绪仍可增加 batch，从而提高单位 GPU 时间的完成量。**这是固定模型中的 readiness–batching 耦合，而不是实测 GPU dependency 瓶颈的定论。**

真实未来 oracle 同时改善正确目标覆盖、误预测和提前量。它是具有未来信息的某个具体调度 witness，不是最优调度上界，也不是可以部署的设计。no-HBF replay 同样不是一般严格上界：greedy 即时合批对任务就绪时序不单调。独立数学松界用每 query 平均 75.579 个 exact tasks、服务曲线最小 0.394323 us/task，得到 33.554 kQPS；本次重算一致。该界仅约束固定任务计数、单串行 GPU 服务通道、batch≤32、冻结的每task固定32向量槽 fixture 服务曲线。改变任务粒度、多流并行或原生 GPU 算法后，该界不再适用。

来源：[oracle contract](../hnsw-prefetch-oracle-stop-results/ORACLE_CONTRACT.md)、[oracle analysis](../hnsw-prefetch-oracle-stop-results/FINAL_ANALYSIS.md)。旧 free-score 仅把执行成本设零，却保留 queue/barrier；不能将其误引为即时信息实验。

## 6. 旧 bank-buffer/layout 结果的范围

较早 1,024-query cold layout 实验中，Gorder 2 slots 为 223.329 us，infinite bank buffer 为 220.870 us，仅下降 1.10%。该无限容量结果在固定 demand frontier、页布局、bank mapping、整页输出和无提前预取条件下匹配 compulsory bank/channel 下界；它不约束跨 wave 预取和多 query 调度。

后来独立 confirmation 中，refit Gorder 为 223.248 us，候选 frontier layout 为 223.654 us；差值 −0.406 us 的区间跨零。没有支持扩大 bank buffer 或新布局已经构成论文主机制的证据。来源：[buffer summary](../hnsw-layout-diagnosis/buffer_summary.json)、[confirmation](../hnsw-layout-diagnosis/confirmation_summary.json)。

## 7. 对整体 design 的审核意见

1. 暂不以 controller 为主张。现有结果首先支持进一步区分“有足够请求但供给不足”和“可执行任务暴露不足”；host 调度、GPU 搜索算法和缓存粒度都可能解决后者。
2. 对 sense/link/GPU 成本、sense/drain overlap、slots、缓存容量及 active-query 数做独立敏感性有价值，但固定策略结果不是重调后的最强 baseline。应同时记录 batch 分布与就绪队列，防止把 batching 改变误称为 sense 带宽收益。
3. 选择性输出应同时改变传输字节与 host cache 收纳方式，并保留全页 sense 成本；减少 bytes 不保证减少 senses，更不保证降低 p99。缓存较大、重复请求较多时可能存在反向权衡。
4. 当前没有证据支持扩大 bank buffer 为核心贡献；对本次固定 proposal、保留 code 预算的 PQ 预取，真正免费并重调仍未获净收益，因此仅加快该评分 kernel 不足以挽救该配置。此结论不排除一般 GPU kernel 优化、其他压缩搜索或更好预测器。具有真实可观测预测信号、正确资源账本和可收回生命周期的未来机制尚未建立；未来 oracle 尚未给出该信号。
5. 进入 OSDI/VLDB 设计阶段前，需要真正 GPU 搜索路径和超显存工作负载下的匹配召回强基线，或者明确将贡献收窄为经过硬件校准的模型与适用边界。现有证据尚不能声称最强兼容方法之后仍有一个不可替代的 controller 残余。
