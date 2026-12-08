# Controller 必要性：请求供给、可控动作与性能边界

2026-11-23。本轮新增的是对已冻结真实 CPU/NVMe profiles 的离线事件核算，以及 OCP HBF v0.7.0 原文复核。没有发起新的服务器搜索、GPU 测试、物理 HBF 测试或 HBF 时间模拟。旧实验、原始 evidence、manifest 均未改动。

**结论：继续定位有必要，但目前没有证据支持进入新 base-die controller 或 FTL 的实现。** 这不是没有优化空间；需要区分总空间、普通 host 可实现空间、只有新增设备动作/信息才能获取的空间。目前第三项仍未测得。尤其不能用两个宽松性能上界的差值冒充 controller 的可实现收益。

## 1. 新增的真实 trace 核算

输入为四个独立的 T8/512MiB、32-query native profiles，保持各自配置、缓存与时钟。`analyze_supply.py` 对照原始 timeline hash、逐波时间戳、逻辑页数、已审计实际提交量；导出 `supply.json`，包含脚本与输入 SHA。所有 checks 通过。

| 方法 / recall门槛 | 含 miss 波次数 | 实际 miss 页数 | 页数/含miss波次 | 1–2 miss波次占 host miss-wait | host批次在途页数上包络 max / 时间均值 |
|---|---:|---:|---:|---:|---:|
| Starling .95 | 99 | 520 | 5.253 | 26.33% | 68 / 31.735 |
| Starling .99 | 133 | 964 | 7.248 | 16.07% | 82 / 46.634 |
| Octopus .95 | 251 | 491 | 1.956 | 72.54% | 21 / 11.325 |
| Octopus .99 | 311 | 938 | 3.016 | 62.71% | 41 / 18.982 |

每个波次从 `submit_begin` 至 `wait_end` 都计入其全部 miss 页。这刻意包含尚未提交及可能已完成的请求，是**这次执行的上包络**，不是实际设备 outstanding、ready queue 或 bank 占用。时间平均分母为该 profile 首次提交至最后一次 wait 返回，包含间隙和启动/结束段。没有 query begin，不能计算完整 batch 活跃区间。加速设备后发布时刻会改变，不能把这个包络冻结后外推 HBF 吞吐。

完整1024-query计数支持相似的批次宽度：.99 Starling 约7.03页/含miss波次、Octopus约2.94页；并不外推32-query的时间占比。旧五轮计数及详细报告见 `../bc-native-closedloop-2026-11-23/final-analysis-v1/pagesearch/REPORT.md`。

定位含义：Octopus 有大量窄批次等待；Starling 的大部分等待却不在1–2页批次，不能统一说“只差最后一页”。完成何页能推动下一步、该页是否已返回、GPU/CPU何时消费，现有波次日志没有逐页完成/语义parent信息。**不能据此宣称已经证明了不可消除的依赖、straggler 或 sense瓶颈。** 波次是实现边界，可以被流水线改变。

缓存减少流量不保证同比减少 miss 波次，也不保证需要新的控制器。缓存后为了追求设备利用率而重新读更多页面，甚至可能降低 QPS；目标是质量/预算/SLO下的有效吞吐，不是峰值带宽百分比。

## 2. 必须先澄清 controller 指哪一层

官方原文：[OCP HBF v0.7.0](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)。本轮在线读取核对：

- §§4.3–4.4：Base die 已有协议与 Core 管理、ECC 和数据调度控制器。因此“所有 controller 都需要用户重做”不是该规范的要求。
- §4.6：host 控制 global→channel 地址组织，并可依据配置解释 bank/die 信息。具体映射须按完整产品配置实现；不能直接对 SSD 文件页号取模当真实 HBF bank。
- §5.3：两个 bank page buffers、同bank sense顺序、regular积累调度、batch hint 已属基线能力。§11.3还有产品可选的host-managed scratchpad。
- §5.3.1(1)要求完整4KiB读取组织；64B请求粒度本身不证明可只取所需sector并结束事务。
- §11.4的wear-leveling/zone remap与host活数据管理划分，不等于要求为只读ANNS重建SSD式FTL。

由此必须分别评价：ANNS runtime策略、xPU侧命令生成/完成处理前端、HBF base-die微架构/接口、持久化分配与维护。软件改动、普通前端加速、FTL改变不能都叫同一个controller贡献。

**对旧 A/D 结论的补充边界：** 完整页 drain+compact 的功能构造确实排除了固定final-R路径“必须留住完整页才可避免query内重读”的论点；sector-only assembly 的字节正确性不证明任意产品支持partial-only事务。43.23GB对3.81GB的地址覆盖差距仍可能是协议/布局约束问题，但不是已经测出的11.35倍性能空间。即使允许partial-only读取，冷页sense也未必减少。

## 3. 哪些优化需要哪一层

| 残余类别 | 主机/现有接口可以先做什么 | 新controller还需证明什么 |
|---|---|---|
| 请求尚未产生 | resident codes、page search、算法流水线、合法预取、跨query并发 | 下沉某个具体决策是否减少真实关键反馈环；单纯换读请求顺序不能产生未知地址 |
| 请求已知，提交供给不足 | 批量地址生成、persistent GPU/host提交、分片队列、burst/已有batch hint | 同等预算下前端命令/credit路径仍饱和，且硬件前端净收益越过其他瓶颈 |
| 已知请求分布不均 | 按可见映射布局/分配、bank-aware query调度，必要时计费复制 | 内部瞬态状态或不可表达动作使最强host策略仍有显著损失 |
| 首次冷页sense供给不足 | 压缩/筛选/布局减少冷页，增加合法并发以隐藏延迟 | 调度器不可能消除固定首次sense；必须减少实际物理工作或揭示可恢复的空闲 |
| buffer覆盖与重复sense | 全页drain+compact、命令分组、等预算cache | 在真实因果释放和有限预算下仍重复sense，并且它在关键路径/热点资源上 |
| 页传输放大 | 合法读协议、页布局、压缩、减少无效fetch | partial-return/近数据压紧新增能力能省关键传输，且不被sense/GPU成本盖住 |
| 更新/维护复制 | 索引与host维护协调，计入reserve与refresh | 同record/version的不可避免二次搬运；本次只读profile没有这种证据 |

近邻先例也限定主旨：[PipeANN](https://www.usenix.org/conference/osdi25/presentation/guo) 已改变搜索步骤之间的compute/I/O顺序；[NDSearch](https://arxiv.org/html/2312.03141v2) 已联合NAND LUN布局、动态query分配和推测搜索。因此“按bank聚合query＋异步流水线”本身不足以支撑新颖性。不能把其定制NDP架构免费算入host可执行基线，但必须解释新增机制与它的差别。

## 4. 两个有用的条件性推导

固定一个策略、质量与资源预算，令每query：传输量d、命令数a、CPU/GPU需求w、bank b sense数n_b；资源能力为B、μ、P、σ_b；K为并发query上限，S为该策略不可缩短的语义span，则：

    X ≤ min(B/d, μ/a, P_CPU/w_CPU, P_GPU/w_GPU,
            min_b σ_b/n_b, K/mean(S)).

0需求对应的项省略。σ_b应为匹配产品约束的能力上界，不随意用另一个模型的1/tR。多bank共享channel/功耗/ECC资源还必须加入对应约束。该式是必要约束，不是吞吐预测。观测host wait与已测wrapper都不是S；当前trace也没有提供σ_b。

**(a) 调度不能免费修复累计bank偏斜。** 若固定请求集合、放置及cache/sense行为，batch在bank b上共有N_b次串行sense、每次服务至少τ_b，则任意重排均有 T≥max_b(N_b τ_b)。重排能消除供给间隙、改善tail，但不能改变这个工作量下界。改变N_b需要放置、复制、cache或算法改变，并重新计成本。如果改变顺序使sense数变化，则必须重算N_b，不能沿用固定集合结论。

**(b) Ready供给与映射倾斜是两件事。** 固定时刻的可服务请求集合R，在每bank最多一个sense活跃的模型下，能同时启动的bank数不超过 `min(number_of_banks, number_of_distinct_target_banks(R))`。若请求还未发布，内部scheduler没有可选工作；若请求已知但集中在同bank，换顺序也不能使其在另一个bank执行。尚在执行的sense另计。现有host包络不能还原R，更不能区分这两种原因。

补充：缓存命中/重复fetch的字节差额很小，不等于sense时间或P99差额必然很小。少数请求可能集中于热点或关键路径。上轮32-query约0.1%–0.3%只能约束指定逻辑trace的额外fetch数量，不能直接关闭全部controller latency方向。

## 5. 用动作权限消融，而不是比较两个oracle曲线

设 H 是固定现有接口、语义、预算下所有允许host策略的集合，C 是允许明确新增设备动作的集合，H⊆C。最优吞吐分别X_H*、X_C*。真正问题是 X_C*/X_H*，不是“新策略/旧默认实现”。

- 测得一个host策略 X_H，若对整个C的有效上界U_C满足 U_C/X_H≤1.10，可排除该C范围超过10%的吞吐收益。上界须使用对C所有策略成立的工作下界；固定旧trace的工作量通常不够。
- U_C/U_H很大不证明存在收益；两个松上界之差没有可实现性含义。
- 若能实现一个controller策略X_C，且针对明确host类H证明 X_C>1.10 U_H，才是强的必要性证据。通常做不到全类证明，应诚实称“超过声明过的强host基线”，而不是绝对必要。
- 对固定执行做oracle时，不能把实现barrier当语义依赖，也不能免费提供未来query、全局预载、额外缓存/复制。各策略重新生成请求，保持质量与资源约束。

最小有辨识力的三级对照：

1. **H：** 已有全页/burst/batch hint、等预算缓存、映射感知布局/host排队、算法原生异步推进；同query到达/SLO与内存账本。先补Pipe缓存及page联合缓存的兼容组合，不假装已穷尽。
2. **H+state：** 同一动作集合，只增加理想即时资源状态；给其成本为零是乐观诊断。若仍无收益，状态暴露/遥测不能成为主要机制。该组可能不实际可部署，应标oracle。
3. **C：** 再且仅再开放一个合法新动作，例如缩短指定反馈环或允许协议扩展的partial-return；计入控制、传输、算力、buffer占用与错误恢复。若H+state达到C，先考虑接口/遥测，尚无证据要求完整重设计base die。

不要把三组都独立设置成未来全知后再作因果比较；未来信息应保持相同，只改变声明的权限。

## 6. 下一条证据必须长什么样

每个请求至少关联 `query/version,parent/decision,page,channel/die/bank`，并记录地址就绪、host入队、设备接收、sense起止、buffer命中/驱逐、最后数据到达、score/top-k消费、下一地址就绪；同时记录credit和GPU/CPU运行/阻塞。只有如此才能分开“没有请求”“host未提交”“有请求但被内部规则挡住”“资源确实忙”“数据已到但未消费”。

当前可以继续用原生CPU/GPU路径采集前端事件，查提交与算法反馈成本；**它们不能提供HBF内部事件**。后者需要具体产品/硬件，或经校准且验证过协议的模型。目前 `../anns-hbf-sim/docs/ACCEPTANCE.md` 仍为 `performance_ready=false`；本轮没有绕过该门槛。

最值得保留的controller假设是：在强host策略下，存在足够合法ready工作，但内部buffer/credit/顺序约束加上反馈延迟，使关键资源持续空闲；新增的一个局部动作能恢复这段服务。它目前没有被观察到。另保留完整页协议下稀疏输出的传输下界问题，但须先选定合法产品接口，不能沿用sector-only覆盖量作baseline。

这次能够支持的推进范围是**controller必要性定位与接口消融**；不支持宣布HBF已经bank-bound、sense-bound，或开始实现ANNS专用FTL。

复现：保持旧evidence和分析目录不变，在不含`supply.json`的新副本目录执行`python3 analyze_supply.py`；脚本拒绝覆盖已有输出。没有设备访问或依赖安装。
