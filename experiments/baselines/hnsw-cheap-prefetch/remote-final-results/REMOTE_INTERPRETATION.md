# 远端实验解读

结论：当前实现没有稳健兑现同总内存两跳 oracle 的剩余收益。16/32 MiB 的 PQ 点估计接近普通预取，所有对应配对 95% CI 均跨零；8 MiB 更慢。PCA 在所有预算均更慢。以下延迟是远端实测 GPU primitive 成本驱动的 HBF 调度回放，不是实测完整 HBF 系统端到端延迟。

主实验为 SIFT1M / HNSW M16、ef64、k10，50,000 数据向量训练 codes/PCA，原4096训练查询用于校准及热页，256验证后冻结，1024全新且内容独立测试。全部训练、benchmark、回放、统计和绘图在 cloudsys01 执行。详见 REMOTE_RESULTS.md 的参数与质量检查。

|布局|总增量MiB|普通预取us|PQus|PCAus|全pool两跳参考us|perfect-nextparent+queue8参考us|PQ条件cache参考us|PQ兑现比例|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|gorder|8|159.921|164.705|180.702|111.461|126.084|112.356|-9.87%|
|gorder|16|159.251|159.357|170.856|111.094|125.388|111.461|-0.22%|
|gorder|32|158.557|158.386|167.081|110.786|124.478|110.920|0.36%|
|porder|8|160.915|166.005|182.175|112.193|126.885|113.094|-10.45%|
|porder|16|160.187|160.172|171.915|111.530|126.202|111.961|0.03%|
|porder|32|159.550|159.218|167.902|111.156|125.254|111.331|0.69%|

Oracle 之所以是 oracle，是因为它在当前距离尚未计算时知道后续真实 parent/页用途与顺序，但只能使用当前已暴露的 queue/frontier 邻居地址，仍付相同 sense、整页传输、bank/channel/有限buffer与共同 exact-distance 工作。全pool版本把无需codes的空间还给raw cache；conditional版本保留被选PQ/PCA的codes占用及其cache分配。窗口/pin/早算exact选择只用验证集。它是有限策略搜索得到的可行 clairvoyant reference，不是全局最优证明；兑现比例为 (普通−实际方法)/(普通−该参考)，负数如实保留。

冻结的预测器实际是切换策略：非ready frontier只预取预测top2 parent邻居，全部raw已resident时跳过评分、改用普通queue8。不是始终只发两个parent。ready检测只读metadata，未读取未到达raw的真距离。校准PQ的旧queue分数在实际archive中已经是exact；16216验证波逐项一致，替换审计逐query延迟差为0。Raw PCA/PQ则在一致surrogate尺度比较。

同预算核算计入全库codes、codebook/投影/校准参数、query LUT与ranking scratch、500000B cache directory、每page16B metadata以及4096B raw page；普通预取可把省下的codes空间用于更大LRU/训练热页。共享graph/upper vectors/maps/search state为相同公共占用。并发为1；code与pin为warm持久数据，动态LRU每query冷启动。启动加载字节单列，不擅自按查询数摊销。

16 MiB / Gorder 的具体代价：

|指标/每query均值|普通|PQ8t (8B/vector)|PCA8|
|---|---:|---:|---:|
|sense次数|810.680|883.348|1044.271|
|错误预取页数|137.916|184.421|345.333|
|错误预取bytes|564904.000|755388.000|1414484.000|
|speculative bank阻塞us|2.705|4.181|5.232|
|speculative link阻塞us|1.643|0.934|0.947|
|prefetch引起bank驱逐次数|259.891|352.679|472.459|
|policy工作us（可与I/O重叠）|0.000|43.825|53.565|
|其中query prep us|0.000|5.482|3.060|
|ready跳过波数|0.000|42.259|39.682|

PQ8t占用codes 8,000,000B、assets 139,276B、query scratch 9,216B；raw cache由普通的3958页降至1976页，少1982页。ready跳过63.52%的全部波。bank/link阻塞指标不与驱逐次数混同，也不简单相加。

前256新测试查询的固定winner诊断（不是重新选参）：

|16 MiB Gorder|延迟us|非ready top1|非ready top2|
|---|---:|---:|---:|
|ordinary_main|160.025|—|—|
|pq_main|160.380|60.15%|78.97%|
|pq_free_approx|149.802|59.68%|78.54%|
|pq_upfront|162.096|60.16%|78.99%|
|pca_main|171.899|24.76%|40.30%|
|pca_free_approx|161.002|24.64%|40.08%|

同code占用而评分/prep成本为零时，PQ8t可省10.222us；付实测成本后损失10.578us，净收益-0.356us。零评分成本只兑现同256 query两跳参考剩余的21.06%，其余还包括候选宽度、时机、排序与资源竞争，不能全归为rank错误。upfront初始化比主deferred模型再慢1.716us，因此初始化重叠是明确的调度假设，未声称实测集成kernel。

实测评分以A6000 GPU1的stable warp top1/top2与可合法选择的prep实现为准；原serial top4 replay已排除。共同 exact-distance F(n)直接测量0..32，按剩余向量数收费，不使用cache-lookup slope充当共同distance。Early resident exact核仅自然观测到0..22及24，其余拟合/外推；主胜出ordinary/PQ/PCA均不使用early exact，固定winner诊断n>24外推调用为0。

冻结后仅验证集的补充审计：cached_exact+ready gate约176.3–176.7us，仍慢于普通约158.5–160.6us；两阶段queue先发+PQ后补在256验证上比冻结普通快0.244us，配对95%CI[-0.330,0.834]，无稳健胜出。其sense865.68 vs808.56、wrong pages170.00 vs139.67。它们未改主fresh选择，也没有被包装成独立测试收益。

结论范围：对这组固定HNSW搜索路径、资源与GPU成本，当前可兑现证据不足；不否定更便宜的预测硬件、其他调度，也不否定DiskANN式用PQ替代必要raw-distance/I/O。这里只有预取时机变化，结果与原HNSW一致。
