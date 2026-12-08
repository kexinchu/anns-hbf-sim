# HBF + ANNS：事实、真实访问轨迹与残余空间审计

2026-11-18。事实/trace复核、新增18组配对敏感性及两轮独立审阅已完成。三位审稿人批准有边界的软件诊断协议；未批准论文机制或controller必要性。

**目前不能把新 controller 作为论文主旨。** 两类 trace 显示的是不同瓶颈：固定就绪的 IVF raw-page 阶段接近最忙 bank 的 sense 工作量下界；HNSW 共享服务模型显示数据就绪与 GPU 合批效率耦合。两者都没有证明“最强兼容软件系统之后仍存在必须修改 controller 才能解决的残余”。也不能推出所有 HBF+ANNS 研究均无价值。

本轮完成了公开原始文档复核、两个真实搜索 trace 的远程独立复算、输入哈希与原结果逐 query/逐 seed 一致性检查。没有物理 HBF 测量，没有新增 GPU 性能测试。已有实际 GPU stage 测量与 HBF 事件模型明确分开。原始访问来自真实搜索；到达过程、设备时序和部分 GPU 执行图仍是模型。

## 一、四组事实

|组|已核实|不能据此声称|
|---|---|---|
|buffer 与缓存层次|传统 NAND 有 page/cache registers；OCP v0.7 的 NCBB 将每 bank 两个 4 KiB buffer 定义在 Base die。SSD 的 controller DRAM 可用于映射、写缓存、读数据，功能取决于实现；HBF 另有可选 scratchpad，系统可配置 GPU 内存缓存。|不能用“SSD 有大 global data cache，HBF 只有 bank buffer”构造差异；也不能把 FLINT NAND plane latches 与 OCP Base-die buffers 当同一组织。|
|sense、传输与带宽|同 bank sense 有顺序约束；充分独立 bank 的供给可与传输重叠。达到接口峰值需要所有瓶颈输出通路有足够 ready bytes。|不是每个 bank 必须每时刻读，也不是发生一次 sense 就必然让总带宽下降；任意随机读的完全 overlap 未获保证。|
|拓扑、粒度与数值|规范有 4 KiB 页、64 B 读单位；grade1 为最多 8×48 GB/s system-bandwidth modules。|旧模型 256 banks、16×24 GB/s service queues、2.72 us sense 不是一款实机配置；16 virtual queues 不能叫16 physical UCIe links。|
|GPU—I/O 因果与生命周期|数据传入 GPU staging 后，后续 GPU 工作不再占用原 bank slot；仍需保留并计费 staging allocation。GPU busy 与有效吞吐不同。|不能把 GPU 等待时长算成 bank-buffer 生命周期；不能用100% busy认定达到算力上限；不能把候选最终集合当逐步暴露的 GPU trace。|

原始依据：[OCP v0.7](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf) §4–5、NCBB；[Micron NAND datasheet](https://www.mouser.com/datasheet/2/671/micron_technology_micts02805-1-1759154.pdf) pp19、79–84；[HMB 实证研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC7051071/)；[FLINT](https://arxiv.org/html/2608.25062) §2、4、5。细节、规格内部数值不一致与待实测项见 [HARDWARE.md](HARDWARE.md)。

条件模型中，若 N 个 bank 各以间隔 τ 产生一次 sense、每次输出 x 字节，则冷流输出上界不超过 min(B_link, Nx/τ)。有热点时必须按最忙 bank 的实际工作量约束；有依赖时还受可执行请求暴露限制。x 是输出字节，不是 ANNS 最终使用字节。此式是必要资源约束，不是吞吐预测器。

## 二、真实 trace 的归因

### IVF：页利用率低，最忙 bank 限制该读取阶段；普通批处理已经解决部分尾部不均衡

源为 BIGANN-1B、native 6B PQ/R50k 的候选输出，1917-query 训练后的64条已暴露开发查询，映射至拟议 geometry 地址空间。源文件和 masks 验证了8项哈希，逐 query 重现原 full-page 结果。真实的是候选选择；geometry 是虚拟物理映射；HBF 时间是模型。所有最终候选在 t=0 ready，没有 GPU stage、生产到达或 batch formation latency。

|同64 query 的受控比较|均值|判断|
|---|---:|---|
|旧布局 → 普通 geometry/co-order|238.493 → 194.213 us|先应用普通布局，已有44.28 us减少|
|当前 full-page 输出|58.697 MB/query、14,330.25 senses|6.4 MB向量载荷，约10.90% sensed-page利用率|
|仅输出所需 sector|8.849 MB、193.982 us|字节减少显著，sense不变，时间仅少0.231 us|
|无限输出带宽|193.970 us|该阶段紧贴最忙bank sense工作|
|sense成本归零|158.624 us|瓶颈转至输出；不能与其他消融差值相加|
|固定页、固定bank、full-page输出的资源下界|194.1407 us|该合同内额外调度仅剩0.0723 us的下界间隙；不约束sector输出或改布局|
|普通全ready batch 1/8/32/64|194.213 / 166.101 / 156.689 / 154.776 us/query|跨query池化已摊平部分bank尾部；不是可部署QPS|

最忙 bank sense 工作193.970 us，相比总工作/256的152.259 us更大。这是 sense工作与分布不均衡的组合，不宜强行分成相加的百分比。全64查询中重复页占 incidences 的1.70%，2/8/32 MiB全页LRU在该固定顺序的命中为0/0/0.01276%；不能推广为生产缓存命中率。

原始6B路径实际候选生成stage约714 us/query，但该时间与虚拟geometry不属于同一次系统执行，不能直接相加后称端到端时延。完整质量、压缩容量、4B/8B比较和限制见 [IVF.md](IVF.md)。6B/R50k通过现有经验质量门槛，裕量薄；完整1B压缩码GPU驻留不等于全部raw向量驻留。

### HNSW：依赖暴露较窄，GPU合批会随数据供给变化

527条实际 CPU-HNSW/SIFT1M 搜索路径，配置M16/ef64，记录recall@10约0.9626。它不是 GPU-native 搜索依赖图。共享模型采用32 active queries、16 MiB增量池、实测A6000 primitive服务曲线、理想化图控制。原始向量约512 MB，可放入A6000，因此此trace能诊断模型行为，不能证明超显存部署需求。

|证据|数值|判断|
|---|---:|---|
|每query非空wave、每wave活跃bank|65.37、13.60/256|单query就绪并行性窄；多query可以增加工作|
|全trace bank demand最大/平均|1.083|聚合较均匀，不能排除瞬时热点|
|wave整页 / whole-query唯一页利用率|13.74% / 17.96%|不同分母；均非共享负载实际输出利用率|
|24k到达时普通bank平均sense busy|20.36%|没有全设备sense供给已耗尽的证据|
|普通closed-loop模型|24.785 kQPS，平均batch23.40|固定32-active辅助容量结果|
|移除HBF供给成本辅助replay|33.539 kQPS，batch31.66|数据就绪改变GPU摊销，不能用GPUbusy100%否认空间|
|真实PQ预取 / 真正免费并重调|19.047 / 24.672 kQPS|当前PQ方案无高并发净收益|
|未来两wave先知策略，保留code预算|29.252 kQPS|+18.02%是未来信息witness，不是可实现收益或最优上界|

旧固定frontier cold模型中，2-slot→无限buffer仅降低1.10%等待；其范围不包括跨wave预取。新布局在独立查询未显著优于Gorder。详见 [GRAPH.md](GRAPH.md)。不能把旧 cold 下界、shared-load收益和先知策略拼成一个真实系统反例。

### 新增18组敏感性：确认参数依赖，不能外推硬件瓶颈

冻结同一ordinary策略与24k到达率，两个seed均完整完成baseline、strict时序、sense×0.25/×4、link×4、GPU服务×0.5、slots8、cache32MiB、credits8。每seed为527 warmup+1054 measured arrivals；输入/源哈希、18行完整性与strict不变量检查通过。不是新GPU实测，未进行confirmation调参。

|分支|两个seed的p99均值|
|---|---:|
|普通基线|2.188 ms|
|保守same-bank prior-read-done|2.285 ms|
|sense时间÷4|2.052 ms|
|输出带宽×4 / slots 2→8|2.195 / 2.199 ms|
|模型GPU服务时间÷2|0.825 ms|
|增量cache 16→32MiB|1.962 ms|
|sense时间×4|43.908 ms，两个seed均出现积压|

2.72us参数点下，单纯加link/slot帮助很小；10.88us sense则使完成率降至约14.606kQPS，且平均bank busy仍仅约50%，体现供给延迟、就绪与batch的交互。不能据此把平均bank不饱和解释为sense无关。GPU变快后平均batch变小且响应变好，也说明大batch不是目标本身。

这些是固定策略、有限窗口、非加法敏感性；多数分支改变资源预算。固定到达率下QPS不变不代表最大容量无空间，两个seed不支持生产P99置信保证。完整结果、统计口径及无效尝试见 [SENSITIVITY.md](SENSITIVITY.md)、[INVALID_RUNS.md](INVALID_RUNS.md)。

## 三、“最强兼容基线”验证到了哪里

已有基线远强于裸 demand-only，但 **完整最强兼容组合仍未验证完**。本轮不能把这个缺口隐藏成肯定或否定的论文结论。

|层面|已有可复核结果|尚缺|
|---|---|---|
|HNSW固定路径|Gorder/Porder、训练bank映射、pin/LRU、在途合并、普通队列预取、demand优先、有限credit/窗口、共享GPU合批、完整源页生命周期预算|GPU-native graph、同recall压缩搜索/筛选、record/sector cache、成熟异步运行时的完整同预算组合|
|IVF候选读取|真实6B候选、普通geometry/co-order、页去重、stripe/训练mapper、sector/full输出诊断、普通LRU与query池化|native physical-layout parity、实际coarse routing、质量合格的更强压缩、raw fetch/score、bounded asynchronous serving和同一到达过程|
|设备|公开规范和参数敏感性|具体产品geometry、sense initiation interval、合法overlap、credit/接口成本实测|

[FlashANNS](https://arxiv.org/html/2507.10070v1) 已包含依赖放松、并发I/O与计算/I/O平衡；[FlowANN](https://www.usenix.org/conference/osdi26/presentation/zhao) 将discovery与expansion拆开并异步获取边；[VeloANN](https://arxiv.org/html/2602.22805v1) 已有布局、压缩、record缓存和异步预取；[Jasper](https://arxiv.org/html/2601.07048v1) 明确优化GPU量化、占用率、访存与吞吐。因此“少sense、均匀bank、提高GPU利用率”只是目标，尚非novelty。不同算法/语义改变不能直接塞进冻结trace：需在同recall/资源预算轨道重新运行。

## 四、当前决策

1. **停止把扩大bank buffer、固定ready集合重排、普通PQ预取当作已成立核心机制。** 当前证据没有支持其论文级净收益。保留旧结果作为受限条件下的负结果。
2. **不启动controller设计。** 普通布局、query池化和GPU执行改进都尚未排除；规范也未验证runtime buffer pin/tag能力。
3. 保留唯一待证问题：在真实超显存、GPU-native、质量与预算匹配、已包含成熟跨步/跨查询同步和工作量平衡的软件基线下，数据供给与GPU dispatch是否仍留下同成本已有方法无法覆盖的残余？就绪时序影响合批本身不是新观察；FlowANN已包含相关优化。先用软件接口和因果日志回答。没有反例就停止机制探索；不能把未找到机制自动改称论文贡献。
4. 可观测解释或适用边界有潜在研究价值，但仍需跨工作负载、设备校准与预测验证；当前审计本身不足以承诺OSDI/VLDB。

## 五、独立设计和两轮审核结果

三条事实/trace审计分别由独立agent完成，另一个agent起草整体设计；再由证据、novelty、系统三位非作者审稿人审核。第一轮没有直接放行：修正了full-page下界的适用范围、GPU任务松界，以及请求身份/迟到sector/共享取消、有限基线集合、staging进展、语义双轨、QPS统计和冷暖状态合同。设计作者据此修订，三位审稿人进行了第二轮核对。

|审稿方向|二轮结果|未通过的主张|
|---|---|---|
|[证据审核](REVIEW_EVIDENCE.md)|通过已限定的审计与诊断协议；复核18组完整性、工件hash和数值引用|真实HBF瓶颈、最大稳定容量、完整最强组合已穷尽|
|[新颖性审核](REVIEW_NOVELTY.md)|通过有限原生基线诊断；四项修改关闭|论文novelty仍Reject；已有就绪/粒度优化不能改名立题|
|[整体系统审核](REVIEW_SYSTEM.md)|六项协议修改关闭；通过实施前需验证的生命周期/进展与测量合同|未实现系统的收益、controller必要性、OSDI/VLDB贡献|

[最终协议 DESIGN_FINAL.md](DESIGN_FINAL.md) 是本轮通过审核的交付。其主旨是：**先在一条原生GPU路径中保留已知异步、跨步平衡和跨query进展，用有限、同预算基线找出或排除一个真实决策残余。** 不是提交新controller方案。

具体先运行原生完整能力，再在实际接口允许时比较full-page/sector cache、两种admission、原生或有限GPU合批、等待上限和在途预算，最多48种相容配置；它是有限筛选，不是全局最优证明。若新候选使用额外动作/信息，基线也必须获得同等能力。IVF物理正确性与原生闭环独立推进，不与graph拼成反例。

只有明确同一真实前缀、相同在线信息与预算下，普通机制无法同成本消除的损失，才讨论新机制；涉及buffer pin/tag/cancel等新接口时再论证controller。找不到便停止该机制路线。当前论文门槛尚未通过，完整GPU-native最强兼容闭环仍是证据缺口。
