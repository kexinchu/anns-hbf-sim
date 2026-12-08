# HBF–ANNS 最小整体设计与实验草稿

2026-11-18，独立作者 plan_independent。状态为待审的基线与证伪设计，未形成通过 novelty 审核的新机制。本轮只阅读审计、JSON 和一手论文，未运行新数值实验。后续全部实验在远程执行。

## 1. 设计主旨及唯一保留的问题

先构建可独立推进、容量有界、保留原生反馈的 GPU 搜索–数据供给流水线，判断当前模型中的就绪时序与 GPU 工作粒度耦合，是否在强原生实现后仍存在显著残余。这条流水线由已知软件机制组成，不以其组合宣称原创性。

唯一候选问题是：**在相同质量与资源预算下，合法数据供给时序是否仍使 GPU 频繁执行低效率的小任务，而普通依赖放松、跨步/跨查询调度、缓存与有界异步无法以相近成本消除？** 当前只有固定模型中的线索，没有 GPU-native 残余证据。若普通方法覆盖，停止新机制立题。

这扣住三个角度，但不预设三项都是瓶颈。bank buffer 决定可复用字节，bank/channel 决定供给时间，GPU 原生依赖与执行粒度决定何时产生及消费需求。目标是同质量、P99 与预算下的稳定 QPS，不是同时最大化 buffer 命中率、bank 利用率与 GPU 忙率。

## 2. 四组事实对设计的约束

|事实组|审计支持|禁止据此推出|
|---|---|---|
|硬件与 SSD|OCP 两个 Base-die bank buffers、4 KiB sense 页、64 B host unit；SSD 早已有 cache-read overlap|所有 HBF 有相同 topology/tR；OCP buffers 等于 FLINT plane latches；SSD DRAM 都是全局数据 cache|
|Graph 路径|527 个已暴露 CPU-HNSW query；固定共享模型中普通 24k 负载 bank/link 平均约 20%，GPU modeled busy 100%；未来信息改变 batch 和完成率|物理 GPU 饱和、真实 graph 必须等完整 wave、未来 oracle 可部署、527 是 fresh test|
|IVF 路径|64 个已暴露 native-candidate query；固定模型普通服务约 194.213 us，固定布局下界约 194.141 us；sector-only 约 193.982 us|固定-ready 排序有显著空间；减少传输字节必然减少 sense 或端到端时延；64 是 fresh test|
|全系统成本|GPU producer、物理映射、cache/异步与 raw consumer 尚未在同一执行中闭合|将普通源布局 producer 加虚拟新布局 I/O 当作测得系统时延；宣称最强兼容组合已经穷尽|

证据见 [HARDWARE.md](HARDWARE.md)、[GRAPH.md](GRAPH.md)、[IVF.md](IVF.md) 与对应 JSON。现有 graph 的候选 PQ 预取无净收益，IVF 的同布局固定-ready buffer/scheduling 主张应停止。旧模型 256 banks/2.72 us/16×24 GB/s 只保留为具名敏感性点。

## 3. 先例边界必须进入基线

|工作|应赋予基线的能力|不能改名成新主旨|
|---|---|---|
|[FlashANNS §4](https://arxiv.org/html/2507.10070)|依赖放松、query-grained 异步进展、计算/I/O degree 选择|去掉全批 barrier、让另一查询推进、计算换 I/O|
|[FlowANN §3–6](https://www.usenix.org/system/files/osdi26-zhao.pdf)|discovery–expansion window、tiered edges、异步 edge fetch、adaptive synchronization、cross-step balancing|利用发现到展开的时间窗、推迟部分 discovery、调 GPU 工作量匹配硬件|
|[Jasper §4.1–4.4、§5](https://arxiv.org/html/2601.07048)|原生 GPU block-per-query、低状态开销、向量加载优化、RaBitQ|仅降低 CPU-HNSW fixture 的控制/距离计算成本，或只报告 GPU 忙率改善|
|[VeloANN §3–4](https://arxiv.org/html/2602.22805v1)|紧凑记录布局、record cache、异步预取、cache-aware beam search|将 sector/record cache 或 locality packing 单独当作新机制|
|[RaBitQ-SSD §4](https://arxiv.org/html/2610.02652)|IVF 分裂码、有限在途、按页合并、提交前阈值重检|延后未提交读决定、按新阈值取消无用页|

这些工作不必被硬拼进同一个索引。先选择一个可执行原生路径，在其合法语义内组合相容原语，另一条路径用于范围对照。FlowANN 利用节点 discovery–expansion 窗口安排部分边的异步获取，不能直接移植成原向量评分可任意延后的证明。

## 4. 最小软件系统合同

**查询状态。** 每查询独立保存索引版本、候选/beam、visited 或其合法替代、阈值、未完成操作与 deadline。保留原生允许的反馈顺序、异步发现与终止合同，不加 CPU-HNSW wave barrier 来制造等待。若改变查询路径，重新生成需求并逐查询评估质量；固定 trace 等价只用于不改变逻辑执行的归因。

**数据请求。** 使用 `(snapshot, object, physical_page, sector_mask)` 身份；同一页只对已到达消费者合并 exact mask OR。分别维护图边、压缩码与 raw 向量，不能混淆它们何时可知、何时必须可用。未知未来消费者不能加入 refcount。

**预算与生命周期。** 每次准入前保留真实 staging 容量，目录、图/PQ/RaBitQ、缓存、各 GPU query 状态、scratch 与在途数据全部进入同一预算。状态依次为待发、在途、已返回、已发布可消费、无引用可回收。只有实际取消确认或最后引用释放后才归还容量；逻辑驱逐仍有 DMA/GPU 引用则记 deferred-free。

**复制语义。** 数据复制至 GPU/HBM 并发布后，后续 GPU 消费不占用原 bank buffer。bank buffer 只受实际设备服务和传输规则约束。已知未 drain 请求、已复制记录、尚未知道的未来 sector 分开记账。OCP optional scratchpad 配置和所有新增接口单独列账，不默认为免费。

**执行。** 搜索持续产生合法请求；host/设备适配层做 dedup、有限 issue 和完成通知；GPU 原生 ready 工作按已知策略推进。基线允许立即执行、有限合批等待、多流或持久核中的可实现方式，所有等待计入 P99。先比较简单固定参数与现有自适应策略，再考虑新策略。

**数据供给基线。** 同预算比较按需 sector、已返回 record/sector cache、full-page copy/cache 与普通自适应粒度；比较条带、已验证有益的训练映射和已有 locality packing。以同信息通用联合成本规则选择复制粒度/时机、bank admission、GPU ready 顺序和有限等待，赋予同 predictor、同反馈时间及增量维护。若它覆盖候选，终止专用机制主张。

**设备边界。** 不要求新 controller。无 HBF 实物时保持 host/GPU 实测、存储代理与 HBF replay 三条证据线，禁止称为物理 HBF 吞吐。replay 同时保留 prior-read-done 与可用槽 overlap 两分支，明确 UCIe/core-channel/bank 资源图、slot 保护、transaction 与 page credit。NVMe timing 不能当 HBF timing。

## 5. 最小执行顺序与交付

1. **先关闭物理正确性缺口。** 对现有 IVF 1B 重写完成 independent physical certificate、ID/记录/sector-mask parity 和 native 输出质量检查。失败先修，不运行性能结论。已暴露 development64 只作调试与配对归因。
2. **选择一条原生 graph 路径补因果信息。** 优先核验 [FlowANN 开源实现](https://github.com/SJTU-IPADS/GPU-Graph-ANN) 的版本、硬件依赖和数据兼容性；在已有小语料上验证带 trace 与不带 trace 的答案和性能扰动。若不可运行，明确原生 graph 门槛未完成，可用 Jasper 核查计算边界，但不能声称替代复现 FlowANN。不同时建三套大索引。
3. **采完整 causal record。** arrival、route、node discovery、expansion eligibility、实际 expansion、候选/地址 ready、页 mask、submit/accept、completion、copy publish、GPU consume、阈值更新、query done；另记 stream、kernel/task 粒度、batch、引用计数、占用与释放、GPU ready queue 和等待原因。时钟域分离并校准，模型事件显式标记。
4. **先跑上述普通组合。** tune 仅用原有开发数据与独立 validation，固定一个质量主点、真实内存上限及一项 P99 目标。记录哪个原生先例能力未复现。缺失关键基线时只能报告 gap，不说剩余不可解决。
5. **只对一个残余做干预。** 在同一真实执行前缀、相同在途状态与在线信息下，比较合法供给/dispatch 动作，后续重新执行原生反馈。若候选只利用未来信息则拒绝。资源移除如零 sense/无限带宽仅做模型归因，不能直接当可部署收益或一般上界。
6. **独立验证才升级。** 527/64 已暴露，另封存未参与选参的查询与到达种子，冻结前不看新策略结果。若数据已全暴露，则明确缺 fresh test，不能通过改名恢复独立性。超 GPU 容量 corpus、开放负载与多质量点只在前述小范围出现残余后扩展。

步骤 1 与 2 互为独立准备工作，是否扩展由各自证据决定。IVF 用于建立实际 producer–raw consumer 闭环和反证固定-ready 调度；graph 用于检验选中的动态就绪问题。两者的成本、地址及收益不得拼成一条假想反例。

## 6. 三个角度的判别指标

- **Buffer。** 实际 sense 次数、重复 sense、有效 sector、复制放大、reuse distance、slot/host cache 原因及生命周期；需要同时问省 sense 是否在关键路径上。只有 miss 数不能证明吞吐价值。
- **Bank。** 时间分辨的 ready-demand、最忙 bank/core-channel、空闲但无合法工作、credit 阻塞、争用等待。聚合 skew 和平均忙率只能描述，不能证明或否定瞬时瓶颈。均匀性收益应在重调后普通映射与 admission 上确认。
- **GPU–I/O。** GPU kernel/dispatch/控制真实时间、任务大小分布、每类任务资源代价、数据就绪时刻与消费时刻，配合完成 QPS/P99/积压。100% modeled busy 不是 occupancy 或算力上限，更多 speculative work 也不能当有效利用率。

供给、GPU 服务和 batch 相互影响，分别移除一项资源成本的收益不得相加。GPU 参数变化可能改变地址生成与合法提前量，需要重跑原生搜索或明确受限归因合同。

## 7. 预注册继续与停止规则

固定主质量/SLO/预算后，项目显著性门槛建议为最大稳定 QPS 净改善 10%，该数值不是会议录取标准。开放负载计入队列、拒绝、超时、超期和积压；随机轮换、独立重复并用 run/time-block 置信区间，不把同一527循环当独立新查询。只在区间下限超过门槛后升级，跨线记未决。

若普通联合基线同成本覆盖收益，或已知先例直接重建机制，停止 novelty。若有合法而有效的目标范围吞吐上界低于门槛，停止该范围；固定 DAG 服务时间界、no-HBF greedy replay、未来 oracle witness 均不能冒充一般系统吞吐上界。若只缺硬件/代码/trace，记证据不足，不宣判算法失败。

即使性能改善超过门槛，仍须回答新增了哪项既有组合不能同成本实现的能力。目前没有这样的正证据。建议独立审稿只批准本软件基线与证据计划，不批准新 controller，也不批准 OSDI/VLDB 论文主张。若全部残余被既有方法覆盖，最终结果应为停止该设计与保留适用边界。
