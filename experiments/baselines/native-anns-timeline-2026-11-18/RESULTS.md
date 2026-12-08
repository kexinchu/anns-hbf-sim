# 真实 GPU 原生 ANNS 端到端测量

2026-11-18。已完成：完整GPU+双NVMe路径、正确性、两codec配置筛选及反序复测、各1024-query质量、六个60秒开放到达窗口及完整排空、四个详细trace开关对照。所有结果均为实际执行，不是模型推测。

**当前实测指向存储访问路径，而非GPU候选计算或精排算力。** 这里指的是本次BIGANN-1B、RTX4060 Laptop GPU、两块实际NVMe与原生流水线。没有HBF模型时间，也不把NVMe结果外推为HBF的sense/bank瓶颈。

## 实际接通的执行路径

同一个请求依次实际执行：入口arrival → 有界准入 → 在线FAISS MIQ317路由 → 全1B压缩码GPU原生ADC/topR → 候选导出与物理页描述 → O_DIRECT读两盘 → native跨页record gather → pinned H2D → GPU整数L2/分层top10 → 返回结果。GPU工作使用既有优化producer和原生CUDA consumer；CPU负责路由及I/O提交，不能称GPU-initiated I/O。

原始raw记录文件分别在INTEL SSDPEKNU512GZ与ZHITAI Ti600 1TB，记录132B（ID+128维uint8）。读取4KiB页及合并extent，全部真实字节和gap过取计费。原始语料1B，两个raw文件合计约134GB，未装入GPU。6B/8B完整压缩码均在实际GPU内存中，metadata/workspace/raw staging计入CUDA账本。

普通基线包含：持久GPU workspace、精确topR选择、页去重、双盘交错、持久native I/O线程池、可变合页/并发、pinned staging、bounded cross-query pipeline、native有界LRU对照。GPU单scheduler串行保护共享状态，I/O真实重叠；每query保留独立host slot，consumer恢复自身查询。未更改controller。

## 正确性及证据范围

- Native I/O通过11项远程CPU测试：跨文件、跨页、gap字节、8caller并发、LRU、错误输入与EOF后drain/复用。
- 集成serial/pipeline各8query通过GPU输出与CPU整数rerank一致、抽样记录与原始语料一致。正确性检查会阻塞scheduler，其性能不用于结论。
- 两codec各9个初筛配置、各8个反序复测配置，独立审核确认同codec逐query候选hash、页hash、最终ID/距离一致。
- 0..63用于配置开发；2000..3023用于随后固定1024-query质量/服务测量。它们不是声称从未暴露的新测试，顺序和所有输出保存。
- 本次没有运行HBF模型。CuPy CUDA事件提供真实stream内时长，但producer事件也可包含host提交间隔；它不是纯kernel时间。主机timeline与CUDA duration分开。

## 1024-query完整路径实测

两条路径采用相同ordinary runtime：4 active queries、16 native I/O workers、gap≤8页、extent≤64页、无host页cache。每套driver为全部配置保留8个host slot，准入上限仍为4；source和容量上限有manifest。以下closed-loopQPS包含实际全部服务，不能直接当作满足某P99 SLO的开放服务容量。

|指标|6B/R50k|8B/R20k|
|---|---:|---:|
|实际Recall@10|0.959668|0.960547|
|query recall≥0.9比例|0.908203|0.909180|
|完整closed-loop QPS|18.754|24.558|
|平均response|212.108 ms|162.296 ms|
|p99 response|698.704 ms|442.811 ms|
|在线CPU路由|0.423 ms|0.500 ms|
|候选生成主机包络|0.881 ms|1.005 ms|
|候选导出|0.476 ms|0.261 ms|
|CPU页描述组装|6.198 ms|3.934 ms|
|真实I/O调用包络|198.743 ms|153.689 ms|
|native record gather|2.715 ms|1.305 ms|
|consumer-ready队列等待|1.054 ms|0.654 ms|
|完整GPU消费包络（含copy/返回）|1.352 ms|0.752 ms|
|H2D CUDA事件|1.123 ms|0.549 ms|
|GPU exact+top10 CUDA事件|0.0758 ms|0.0433 ms|

所有时间均来自各自同一次完整请求，不是拼接不同实验的中位数。表内GPU事件是相应包络的子区间，不能再次相加。I/O调用包络包含native队列、系统调用及内核/设备排队和输出页复制，不是NAND纯服务时间。精细拆分见后续trace审核。

8B增加候选生成成本，但减少raw候选与读取量，实际完整服务更快。这是实测计算—I/O取舍；它不是新算法贡献，也不证明所有压缩配置已穷尽。

## 普通兼容机制改变了多少

64条相同开发查询的有限screen中：6B serial/16workers/无gap为7.963QPS；4active/16workers/无gap为10.037；同配置gap2为16.656；gap8为18.997。8B相应serial为11.730，4active/无gap为13.748，gap8为24.900。候选和最终答案不变，变化来自实际访问执行。

单纯增加active数量不保证吞吐增加，会扩大队列和尾部。256MiB普通LRU在当前顺序没有明显吞吐优势。更大gap/extent会增加过取，反序复测没有显示不断增加合页必然更好。完整配置与重复保留，不只展示获胜行。

8B、4active、16workers的同答案干预进一步说明，不能将瓶颈简称为“总带宽不足”：

|允许合并的gap|实际QPS|平均读取MB/query|平均extent/query|
|---|---:|---:|---:|
|0页|13.748|41.06|4522.9|
|2页|21.140|52.79|2411.3|
|8页|24.900|77.99|1136.6|

候选、所需页集合与结果不变，gap8比gap0多读约90%字节，吞吐却提高约81%。请求粒度影响明显；但合页同时减少host Job构建、队列锁/唤醒、系统调用和设备请求，尚不能把收益唯一归因于NVMe或NAND。

1024-query的8B路径，每query候选record有效数据2.64MB，所需4KiB页约42.21MB，实际含gap读取约80.03MB。按候选record字节/实际读取字节计算，利用率约3.30%。这证实此物理布局存在明显读取放大；合页收益也表明，单独最小化读取字节不等于最小化服务时间。该利用率不是HBF页利用率，也不能证明读取放大不可通过已有布局方法改善。

一次8B/gap8反序实验中的有效慢运行完整保留：2.137QPS、p99 15.782s，延迟集中在storage-path包络。见 [INVALID_AND_OUTLIERS.md](INVALID_AND_OUTLIERS.md)。因此不能把约25QPS写成设备的无条件稳定容量，也不能声称尾部已经解决。

## 开放到达：服务容量与长时间降速

最终8B配置固定，两个独立Poisson到达种子，各测10/20/35 query/s的60秒窗口；第二轮反转负载顺序。每个窗口保留所有到达，停止到达后等待全部请求完成。完成QPS只计算60秒内完成的请求，p99覆盖全部到达的最终响应，因此包含排队和排空时间。Poisson实际到达数与名义速率允许有偏差。

|到达种子|名义query/s|60秒完成QPS|全到达p99|窗口末尚未完成|
|---|---:|---:|---:|---:|
|20261119|10|9.867|322.4 ms|1|
|20261119|20|20.167|629.6 ms|3|
|20261119|35|24.550|24.385 s|616|
|20261120|35|6.850|144.948 s|1720|
|20261120|20|6.950|148.534 s|759|
|20261120|10|9.717|243.6 ms|0|

第一轮35/s时平均准入等待12.668s；第二轮35/s和20/s分别106.830s和88.441s。它们不是GPU-ready队列等待，主要是在有界active槽之外等待，说明仅观察已提交任务会漏掉主要响应延迟。

独立审核将第二轮35/s逐请求时间与带时间戳iostat对齐：首10秒完成236条、10–20秒129条，随后20–120秒每10秒仅9–14条。同期nvme1的区间平均r_await约25.66–29.61ms、读吞吐约36–41MiB/s、aqu-sz约19–20，GPU利用率约0–0.2%。约150秒后，每10秒完成恢复到241–255条，nvme1约846–961MiB/s、r_await约0.36–0.38ms。最长单query native I/O包络约9.089s。遥测是相关的设备服务证据，不能据此命名GC、热降频或某个盘内故障。

**约25QPS是正常运行中的实测点，不是稳定服务保证；本次连20QPS也出现严重积压。** 两个10QPS窗口表现正常，但两个60秒窗口、每次仅两条启动warmup不足以证明长期稳定性，也没有声明满足某个生产SLO。

![真实开放到达积压与排空](load_queue.png)

## 细分I/O时间线与测量扰动

在四个64-query用例中按off/on、on/off运行详细trace。详细trace开/关的QPS比分别1.108和1.009，所有候选、页集合和输出一致。未观察到明显trace减速，但四个短样本且设备波动明显，不能给出严格的测量开销上界。两边仍有基本主机/CUDA计时；这不是与完全无instrumentation版本的比较。详细Python转码与文件写入放在请求全部结束之后。

两个trace-on用例分别保存前8请求的11947个真实extent事件。每extent平均native队列/提交背压等待约2.059/2.111ms，pread调用约0.462/0.463ms，输出页复制约0.0054/0.0060ms。前者包含等待有界队列credit，pread包含内核和设备排队；并发extent的时间不能求和后当query延迟。它们尚不能区分host每请求处理、内核调度、设备队列和NAND本身的贡献。

![真实请求时间线](timeline.png)

图显示同一批请求的真实主机时间区间；CUDA事件另存真实stream内duration，没有把不同钟域拼成假的GPU绝对时间线。Chrome trace JSON含host stage及native worker pread事件，保存在归档内的 `trace8_v1_trace1_pass0/timeline.json`。本机无nsys，本次未提供kernel级绝对时间轴或SM occupancy分析。

## 经独立复核后的结论

当前证据支持“**当前实现的I/O请求处理、服务和排队路径限制吞吐，GPU候选计算与精排不是主瓶颈**”。证据包括同答案I/O干预、同一完整请求的分段时间、持续到达下的积压，以及慢窗口中与设备服务降速对齐的完成速率。不能仅靠大I/O包络、低GPU利用率或Little’s law得出设备峰值结论。

这条路径中CPU路由/descriptor和GPU消费时间相对较小；但native I/O内的CPU Job构建、锁/唤醒、系统调用等没有被排除。普通合页改善了吞吐，存储长降速又破坏其稳定性。因此“GPU依赖不足”不是本次观察的主解释，“纯总带宽不足”也过于简化。

这是这条IVF原生路径的最强已测有限兼容组合，未穷尽所有ANN算法、所有codec或GPU-initiated I/O实现。4B/R200k未在本轮执行。CPU descriptor、单stream调度、跨query在途去重等普通改进不能宣称已穷尽。不能由本次数据证明物理SSD峰值、HBF sense供给/bank不均衡，或controller改造必要性；HBF论文方向尚不能据此判定通过。

机器可读汇总见 [FINAL_SUMMARY.json](FINAL_SUMMARY.json)。代码路径和解释边界见 [FINAL_PATH_REVIEW.md](FINAL_PATH_REVIEW.md)；测量、到达、队列和遥测独立审核见 [FINAL_MEASUREMENT_REVIEW.md](FINAL_MEASUREMENT_REVIEW.md)。原始逐query输出、hash、配置、source snapshot、设备遥测、有效慢运行及失败尝试保存在 `evidence.tgz`。
