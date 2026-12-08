# A6000 完整 4096 查询实验：实测与 HBF 模型

> 2026-11-23 更正：本文 HBF 时间仅为不含 sense 的理想链路模型，不能据此否定真实 bank/sense 条件下的瓶颈切换。“移除 I/O 最多约 0.30%”也仅限该模型。包含 sense、bank 顺序、双缓冲及新 GPU 重测的结果见 [重测报告](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-sense-retest-2026-11-23/results/REPORT.md)。原始数据保留如下。

完成 508 个 batch 记录；两轮顺序相反的复测。保存输出独立核验 229,376 query-results（包含重复与两种核变体），唯一查询数 4096。Recall@10 = 0.959570313。

固定 BIGANN1B、MIQ 2×1024、nprobe=317、PQ8×8、R=20000。原始 uint8 向量 128 GB，远大于 GPU；GPU 原向量区域固定为 7 GiB 页缓存＋两块 512 MiB staging。全量 8 GB PQ code 常驻。32 GiB 总预算另行约束索引、元数据和工作区。

最大采样设备占用 23.594 GiB；不是分配事件级峰值证明。两种模式都使用同候选集合与相同精确 top10。query 模式为 GPU 去重＋受保护 FIFO；page 模式为整 batch 页聚合＋LRU。因此这是两种系统组合的比较，不是仅改变分组方式的单因素消融。

基线：原索引语义下的 cuVS float select + 边界并列修正、共享 LUT ADC、官方 RAFT/cuVS 分块精确 top-k。选择器及 ADC 配置先校准再冻结。ADC 及分页 gather 是适配实现；本结果不等同于证明完整原生 cuVS IVF-PQ 已达到最优。

## 实测阶段（每个 batch 的均值，毫秒）

|B|模式|CPU路由|候选GPU跨度|LUT|ADC|R选择|并列修正/输出|页分组|gather|独立距离|融合gather+距离|最终top-k|
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|64|query|5.319|14.018|2.820|3.599|3.268|4.332|0.891|0.673|0.318|0.564|0.057|
|64|page|5.328|14.150|2.828|3.601|3.292|4.429|2.266|0.754|0.499|0.665|0.057|
|128|query|5.489|25.237|5.527|7.044|5.712|6.955|1.781|1.345|0.636|1.108|0.087|
|128|page|5.609|25.399|5.535|7.044|5.744|7.077|3.314|1.500|1.005|1.326|0.087|
|256|query|5.761|47.291|10.913|13.877|10.510|11.991|3.615|2.692|1.271|2.215|0.141|
|256|page|5.863|47.693|10.939|13.876|10.590|12.289|5.910|2.979|2.004|2.631|0.141|
|512|query|10.661|90.597|21.671|27.506|20.107|21.314|7.087|5.383|2.544|4.449|0.249|
|512|page|10.872|90.786|21.678|27.507|20.157|21.443|11.291|5.906|3.983|5.212|0.249|
|1024|query|19.792|178.266|43.199|54.695|38.987|41.385|14.268|10.766|5.088|8.868|0.464|
|1024|page|19.494|178.285|43.191|54.697|39.009|41.389|21.601|11.666|7.878|10.290|0.464|
|2048|query|30.910|351.517|86.222|109.092|76.663|79.541|28.992|21.529|10.177|17.743|0.898|
|2048|page|31.634|352.149|86.298|109.085|76.838|79.928|40.469|22.852|15.485|20.187|0.898|
|4096|query|48.809|701.123|172.350|217.801|152.346|158.626|57.428|43.067|20.344|35.490|1.779|
|4096|page|47.601|701.406|172.359|217.765|152.341|158.941|78.391|44.395|30.318|39.287|1.778|

gather＋独立距离与融合版本是替代路径，不应相加。候选GPU跨度等于 LUT、ADC、R选择与修正/输出之和；CUDA event 包含启动间隙，不能解释为纯算术忙碌。分组另有 host wall、admission、key-pack、pin release，均记录在 CSV 并进入模型。

## 冷页与端到端模型（每 batch）

|B|模式|新增冷页|3 TB/s链路毫秒|无重叠模型ms|两缓冲屏障模型ms|候选重叠模型ms|移除I/O收益%|
|---:|:---|---:|---:|---:|---:|---:|---:|
|64|query|615370|0.840|24.935|24.130|24.130|0.145|
|64|page|608098|0.830|26.369|25.604|25.604|0.258|
|128|query|1230762|1.680|40.954|39.308|39.308|0.088|
|128|page|1203084|1.643|42.464|40.944|40.944|0.301|
|256|query|2461485|3.361|72.139|68.813|68.813|0.051|
|256|page|2351522|3.211|74.312|71.255|71.255|0.216|
|512|query|4922913|6.721|137.628|130.940|130.940|0.026|
|512|page|4492945|6.134|139.993|134.031|134.031|0.128|
|1024|query|9845815|13.443|269.115|255.698|255.698|0.010|
|1024|page|8207102|11.205|270.174|259.055|259.055|0.033|
|2048|query|19691790|26.886|521.512|494.643|494.643|0.004|
|2048|page|13843142|18.901|518.172|499.312|499.312|0.008|
|4096|query|39383768|53.772|1025.313|971.551|971.551|0.001|
|4096|page|20695095|28.256|999.236|971.000|971.000|0.002|

计数是 GPU 实际执行缓存目录/去重/替换得到的新增冷页，含跨页记录；不是候选数×向量字节，也不是设备 sense 次数。每种 B 从同一预热状态开始，4096 条查询按固定顺序消费，batch 间保留缓存；表中是两轮所有 batch 平均。

模型读取时间 = 新增冷页×4096 / (3×10^12) 秒。候选重叠模型按实测 producer group 顺序释放候选，页单元只有在所有相关查询就绪后才能分组；GPU侧任务串行，HBF链路串行且最多两块在途缓冲，计入填充/排空。跨外层 batch 的额外并行未建模。完整 batch 页聚合天然等待全部候选；query 小块可以提前读。

## 证据边界

- GPU/CPU stage durations are measured on A6000 server with real full1B PQ index and real candidate page addresses. CUDA event spans include host launch gaps; not exclusively SM-active execution.
- HBF reads are modeled at3e12 B/s, 4KiB per new cache page. No HBF hardware, bank/sense latency, protocol efficiency or A6000 ingress calibration.
- Two-slot schedule serializes GPU-side admission/grouping/consumer work and includes fill/drain. Candidate production is a batch barrier in this implemented policy; no claim of optimal producer/read overlap.
- CPU input-image reconstruction, validation, cache perturbation, dataset upload and startup are excluded from HBF serving model; their measured replay overhead is retained separately.
- Balance bandwidth is a resource-demand indicator using measured software stage spans, not a calibrated hardware crossover. GPU-side-halving is a hypothetical stage-speedup intervention, not doubling FP32 TFLOPS.
- Both query and page modes have actual8GiB raw cache+buffers and measured sampled device usage below32GiB. Sampling does not certify unobserved allocation peaks.
- Additional producer-overlap schedule preserves measured producer group order, waits for all queries required by a page unit, serializes GPU-side services, permits at most two pending HBF chunks, and includes fill/drain. This schedule is modeled, not executed on HBF hardware. It does not overlap separate outer batches.
- 页内容由保存的候选原始字节离线重建；只填充实际消费的字节。重建、验证、冷却与启动不算作 HBF 服务时间；replay_wall_ms 保留这些开销，因此也不是 HBF 实测延迟。
- 两种核变体及重放插入会改变实际缓存/时钟背景；阶段计时不是在真实 HBF 并发写入下测量。模型假定 HBF 可直接落到分配好的缓存页，没有额外 staging-to-cache 拷贝；未校准 GPU 入站、DRAM 写竞争、bank/sense、控制器效率。3 TB/s 仅为给定理论链路假设。
- 模型是所测阶段的合成延迟；未完整捕获页路径中各阶段之间的 Python 控制与临时分配开销，因此不能当作已实现在线 endpoint 的完整 wall-clock 测量。候选准备、路由、页分组 host envelope 则已经计入。
- 相同测试查询反复用于正确性校验和阶段测量，校准使用前 128 条；这不是独立测试集上的学习策略泛化结论。

复现：远程目录 `/home/kec23008/hbf-outofcore-2026-11-20/`；`full_driver_strong.py --repetitions 2`，随后 `analyze_integrated.py`、`report_integrated.py`。协议及 source SHA256 在 `integrated_strong/protocol.json`，全批次清单在 manifest，原始阶段记录与答案保留在服务器。

## 结果解释

B=4096 时，整批页聚合相对 query 流式去重少读 47.45% 冷页。3 TB/s 链路占用从 53.772 ms 降至 28.256 ms，但两缓冲端到端阶段模型仅从 971.551 ms 变为 971.000 ms，差约 0.057%，不足以作为稳定延迟收益；两次 page 模型结果分别落在 967.537–974.463 ms。

在所有 B 和两种模式中，进一步把 HBF 读取时间降为零，当前模型最大收益仅 0.301%。本实验没有支持‘固定 3 TB/s 时，仅扩大 batch 就使完整 retrieval 在计算和 HBF I/O 之间切换’。候选生成是最大的已测软件阶段，但这不能说明 GPU 的浮点计算单元已饱和。

B=4096 的候选阶段由 LUT/元数据约 172 ms、ADC 约 218 ms、cuVS R=20000 选择约 152 ms、并列边界处理与输出约 159 ms 构成。下一步若讨论优化，应优先解释这些阶段的访存、选择和启动成本，不能直接把它们归结为距离核 FLOPS 不够。

有效带宽敏感性分析保存在 bandwidth_sweep.csv。降低有效带宽会重新暴露 I/O，但这是不同硬件服务条件下的模型结果，不是本次实测的瓶颈切换。
